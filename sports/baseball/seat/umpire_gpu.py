"""umpire_gpu: the baseball match's umpire (sports/baseball/referee.py Umpire) on the GPU, batched over the field
twin's worlds (field_gpu.FieldTwin). It only reports events (field_gpu.EV; no reward, no score kept): what the match's
umpire judges on the field for one pitch and its play, every control step, from the twin's state and the ball
module's events (seat/ball_gpu.py: "release", "bat", "catch", "ball_ground", "ball_fence", "ball_net", "ball_robot";
its holder, hold_side and bat_slot).

    class Twin(UmpireMixin, BallMixin, FieldTwin): ...      # the umpire first: its _post_control reads the others'
    tw = Twin(num_envs=256)
    tw.place(bases=(6, -1, -1), outs=1)                     # a runner (slot 6) on first, one out
    ... tw.step(rows) ...
    tw.ev[:, EV["force_out"]], tw.ev_who[:, EV["force_out"]] # this control step's force outs and who

What it judges as referee.py does (the constants are referee.py's, read from it in a checkout and checked by
tests/test_gpu_kit.py):
  * the pitch: "pitch" at the pitcher's release (towards the plate faster than SLIP_MPS); crossing the plate's middle
    plane (field.ZONE_X) inside the zone (field.in_zone, the ball's radius) before touching anything; the bat coming
    square (its axis turning through -y) is a swing; the result once the pitch is past the batter (PAST), held by the
    catcher, off the ground or the net behind the plate's plane, or PITCH_S after the release: "strike" (swung at, or
    in the zone), else "ball"; touching the batter: swung or in the zone (where it crossed, or its straight line to
    the plate's plane at the touch) "strike", else "hit_by_pitch"; met by the bat ("bat"): a "foul_tip" if the
    catcher holds it first within FOUL_TIP_S, else "in_play";
  * the batted ball: caught by a fielder before it touched the ground, the fence or the net: "fly_caught" (who);
    off the net or behind the plate "foul"; first landing beyond the bases (field.BASE from the plate), off the fence
    on the fly, past the bases on the ground or stopped (STOPPED) before them, or after a fielder touched it in the
    air and it came down: "fair" or "foul" by where (field.fair); over the fence fair in flight "home_run" (every
    runner and the batter score: "run"), bouncing out fair "ground_rule_double", out untouched in foul territory
    "foul";
  * the runners (the offence slots on the bases at the placing, the batter from a fair ball or a fly): a foot's sole
    point on a bag (BAG_MARGIN; home plate within HOME_R) "base_touched" (who; base in touch_base); advancing from
    its last base to the next one; touching home after third "run";
  * the fielders: the ball's holder with a foot on a bag where a forced runner (rules.py _forced: the batter-runner
    short of first, a runner chained from first on short of its next base while the runners behind it are live) has
    not arrived "force_out"; its holding glove or hand within TAG_M of a runner's body off every bag "tag_out" (the
    distance from the holding boxes to points of the runner's collision surface, every 2nd vertex of its collision
    meshes: tag_dist); three outs end the play (no run after the third out).
Not here (the rules engine's, rules.py, or not judged): the count, walks, strikeouts and the batting order; balks,
the pitch timer, delays, the fielders' and the catcher's stations; tag-ups after a fly, appeals, the overrun of
first, the running lane, interference and obstruction, the infield fly, a thrown ball out of play; time.
"""
from __future__ import annotations

import math

import torch

import field_gpu as FG  # noqa: I001  (first: it puts the sport's and the kit's directories on the path)
import field as F
import robot_model as RM

# referee.py's constants (tests/test_gpu_kit.py checks they are referee.py's)
SLIP_MPS = 2.0
PITCH_S = 2.0
FOUL_TIP_S = 0.3
STOPPED = 0.05
TAG_M = 0.06
NEAR_M = 1.2
BAG_MARGIN = 0.06
HOME_R = 0.3
PAST = -0.3
DT = FG.CONTROL_DT

PRE, PITCH, CONTACT, AIR, PLAY, DEAD = range(6)      # each world's phase of the pitch and its play
KINDS = ("none", "ball", "called_strike", "swinging_strike", "foul_tip", "hbp", "in_play")
K = {k: i for i, k in enumerate(KINDS)}
NO = len(RM.OFFENCE)                                 # the offence slots (the batter, three runners)


def touching(xy: torch.Tensor) -> torch.Tensor:
    """referee.touching on tensors: (..., 2) sole points -> (..., 4) on base 1, 2, 3, home."""
    out = []
    c = math.cos(math.pi / 4)
    h = F.BAG / 2 + BAG_MARGIN
    for b in (1, 2, 3):
        cx, cy = F.base_xy(b)
        dx, dy = xy[..., 0] - cx, xy[..., 1] - cy
        u, v = (dx + dy) * c, (-dx + dy) * c
        out.append((u.abs() <= h) & (v.abs() <= h))
    out.append(torch.hypot(xy[..., 0] - F.PLATE_FRONT / 2, xy[..., 1]) <= HOME_R)
    return torch.stack(out, -1)


def fair(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x >= 0.0) & (y.abs() <= x + 1e-9)


def in_zone(y: torch.Tensor, z: torch.Tensor, r: float) -> torch.Tensor:
    return (y.abs() <= F.ZONE_HALF + r) & (z >= F.ZONE_LO - r) & (z <= F.ZONE_HI + r)


def in_play_area(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """field.in_play_area on tensors."""
    out = ~((x < F.BACKSTOP) | (fair(x, y) & (torch.hypot(x, y) >= F.FENCE)))
    pole = F.FENCE / math.sqrt(2)
    ax, ay, bx, by = F.BACKSTOP, F.NET_HALF, pole, pole
    for s in (1.0, -1.0):                            # the stands' lines: the net's ends to the foul poles
        side = (bx - ax) * (s * y - ay) - (by - ay) * (x - ax)
        out = out & ~((s * y > 0) & ~fair(x, y) & (side > 0))
    return out


class UmpireMixin:
    """The umpire on a FieldTwin (module docstring). place(..., bases=(slot on 1st, 2nd, 3rd; -1 none), outs=n) sets
    the play; after each control step: phase (N,), pitch_kind (N,) the pitch's result (KINDS), zone, swung, cross (N, 2)
    where it crossed the plate's plane (y, z), decided_at (N, 2) where fair / foul was judged, outs (N,), and per
    offence slot (N, 4; OFFENCE order): r_start, r_base (the last base touched; 4 scored), r_live, r_on;
    touch_base (N, 9) the base robot i touched this control step (0 none)."""

    def _setup_physics(self):
        super()._setup_physics()
        N, dev, L = self.n_envs, self.dev, torch.long
        z = lambda dt=L: torch.zeros(N, dtype=dt, device=dev)  # noqa: E731
        self.phase, self.pitch_kind = z(), z()
        self.zone, self.swung, self.caught, self.touched, self.grounded, self.fielded = (z(torch.bool) for _ in range(6))
        self.pitch_touched = z(torch.bool)
        self.k_release, self.k_contact = z(), z()
        self.cross = torch.zeros(N, 2, device=dev)
        self.deflect = torch.full((N, 2), float("nan"), device=dev)
        self.decided_at = torch.full((N, 2), float("nan"), device=dev)
        self.prev_ball = torch.zeros(N, 3, device=dev)
        self.prev_ang = torch.full((N,), float("nan"), device=dev)
        self.outs, self.force = z(), z(torch.bool)
        self.chain = torch.zeros(N, 4, dtype=torch.bool, device=dev)       # start bases 1-3 in the force chain
        zo = lambda dt=L: torch.zeros(N, NO, dtype=dt, device=dev)  # noqa: E731
        self.r_start, self.r_base, self.r_live, self.r_on = zo(), zo(), zo(torch.bool), zo(torch.bool)
        self.touch_prev = torch.zeros(N, FG.NR, 4, dtype=torch.bool, device=dev)
        self.touch_base = torch.zeros(N, FG.NR, dtype=L, device=dev)
        self.forcing = torch.zeros(N, 4, dtype=torch.bool, device=dev)    # the holder's bases while it holds
        self.offence = torch.tensor(RM.OFFENCE, device=dev, dtype=L)
        m = self.m
        self.foot_sites = torch.tensor([[m.site(RM.prefix(i) + s).id for s in ("left_foot", "right_foot")]
                                        for i in range(FG.NR)], device=dev, dtype=L)
        # the runners' collision surface (field_gpu.body_points) and the holders' boxes, for the tag
        import numpy as np
        pts = [FG.body_points(m, i) for i in RM.OFFENCE]
        P = max(len(p[0]) for p in pts)
        pad = lambda a, v: np.concatenate([a, np.full((P - len(a),) + a.shape[1:], v)])  # noqa: E731
        self.pts = torch.tensor(np.stack([pad(p[0], 0.0) for p in pts]), dtype=torch.float32, device=dev)
        self.pts_body = torch.tensor(np.stack([pad(p[1], p[1][0]) for p in pts]), dtype=L, device=dev)
        self.pts_r = torch.tensor(np.stack([pad(p[2], 1e9) for p in pts]), dtype=torch.float32, device=dev)
        hb = torch.full((FG.NR, 2, 4), -1, dtype=L, device=dev)
        for i in RM.DEFENCE:
            for sd, names in ((0, RM.GLOVE_GEOMS), (1, ("hand",))):
                for c, nm in enumerate(names):
                    hb[i, sd, c] = m.geom(RM.prefix(i) + nm).id
        self.hold_boxes = hb
        self.geom_half = torch.tensor(m.geom_size, dtype=torch.float32, device=dev)
        import warp as wp
        self.xmat = wp.to_torch(self.wd.xmat)
        self.geom_xpos, self.geom_xmat = wp.to_torch(self.wd.geom_xpos), wp.to_torch(self.wd.geom_xmat)
        self.tag_dist = torch.full((N, NO), float("inf"), device=dev)

    # ------------------------------------------------------------------ the play
    def place(self, ids=None, pos=None, yaw=None, q=None, parked=None, bases=None, outs=0) -> dict:
        """FieldTwin.place with the runners: bases = (the offence slot on 1st, 2nd, 3rd; -1 none), standing on their
        bags facing the next base (match.py); outs: the outs before the pitch."""
        if not getattr(self, "_ready", False):
            return super().place(ids, pos, yaw, q, parked)
        import numpy as np
        P = FG.placing()
        pos = np.array(P["pos"] if pos is None else pos, float)
        yaw = np.array(P["yaw"] if yaw is None else yaw, float)
        parked = np.array(P["parked"] if parked is None else parked, bool)
        bases = tuple(bases) if bases is not None else (-1, -1, -1)
        if pos.ndim == 2:                                          # one placing for every world
            for b, s in zip((1, 2, 3), bases):
                if s >= 0:
                    (x0, y0), (x1, y1) = F.base_xy(b), F.base_xy(b + 1)
                    pos[s, :2], yaw[s], parked[s] = (x0, y0), math.atan2(y1 - y0, x1 - x0), False
        st = super().place(ids, pos, yaw, q, parked)
        dev = self.dev
        ids = torch.arange(self.n_envs, device=dev) if ids is None else torch.as_tensor(ids, device=dev).long().reshape(-1)
        with self._in():
            start = torch.full((NO,), -1, dtype=torch.long, device=dev)
            start[0] = 0
            for b, s in zip((1, 2, 3), bases):
                if s >= 0:
                    start[RM.OFFENCE.index(s)] = b
            self.r_start[ids] = start
            self.r_base[ids] = start.clamp(min=0)
            self.r_live[ids] = start > 0
            self.r_on[ids] = start > 0
            self.outs[ids] = int(outs)
            for x in (self.phase, self.pitch_kind, self.k_release, self.k_contact):
                x[ids] = 0
            for x in (self.zone, self.swung, self.caught, self.touched, self.grounded, self.fielded,
                      self.pitch_touched, self.force):
                x[ids] = False
            self.chain[ids] = False
            self.deflect[ids] = float("nan")
            self.decided_at[ids] = float("nan")
            self.prev_ang[ids] = float("nan")
            self.prev_ball[ids] = self.qpos[ids][:, self.ball_q[:3]].float()
            self.touch_prev[ids] = self._touches()[ids]
            self.touch_base[ids] = 0
            self.forcing[ids] = False
        self._out()
        return st

    # ------------------------------------------------------------------ helpers
    def _touches(self) -> torch.Tensor:
        """(N, 9, 4): each robot's feet on base 1, 2, 3, home."""
        xy = self.site_xpos[:, self.foot_sites, :2].float()                  # (N, 9, 2, 2)
        return touching(xy).any(2)

    def _ev(self, name):
        return self.ev[:, FG.EV[name]]

    def _who(self, name):
        return self.ev_who[:, FG.EV[name]]

    def _emit_slots(self, name, mask_o):
        """Event name for the offence slots of mask_o (N, 4)."""
        for j, s in enumerate(RM.OFFENCE):
            m = mask_o[:, j]
            self.emit(name, m, torch.full_like(self.phase, s))

    def _result(self, mask, kind):
        self.pitch_kind = torch.where(mask, K[kind], self.pitch_kind)
        if kind in ("ball", "hbp"):
            self.emit("ball" if kind == "ball" else "hit_by_pitch", mask)
        elif kind in ("called_strike", "swinging_strike"):
            self.emit("strike", mask)
        elif kind == "foul_tip":
            self.emit("foul_tip", mask)
        else:
            self.emit("in_play", mask)
        self.phase = torch.where(mask, AIR if kind == "in_play" else DEAD, self.phase)
        if kind == "in_play":
            self.k_contact = torch.where(mask, self.k, self.k_contact)

    def _decide(self, mask, p):
        f = fair(p[:, 0], p[:, 1])
        self.decided_at = torch.where(mask[:, None], p, self.decided_at)
        self.emit("fair", mask & f)
        self.emit("foul", mask & ~f)
        self.phase = torch.where(mask & ~f, DEAD, self.phase)
        bat = mask & f
        self.phase = torch.where(bat, PLAY, self.phase)
        self._batter_runs(bat, force=True)

    def _batter_runs(self, mask, force: bool):
        """The batter becomes a runner (fair: forced to first, the runners chained from first forced; a fly caught:
        the batter out, no force)."""
        live0 = self.r_live.clone()
        live0[:, 0] = live0[:, 0] | (mask if force else torch.zeros_like(mask))
        self.r_live = torch.where(mask[:, None], live0, self.r_live)
        if force:
            self.force = self.force | mask
            occ = torch.zeros_like(self.chain)                     # occ[:, b]: a live runner started on base b
            for b in (1, 2, 3):
                occ[:, b] = ((self.r_start == b) & self.r_live).any(1)
            ch = torch.zeros_like(self.chain)
            run = torch.ones_like(mask)
            for b in (1, 2, 3):
                run = run & occ[:, b]
                ch[:, b] = run
            self.chain = torch.where(mask[:, None], ch, self.chain)

    def _forced(self) -> torch.Tensor:
        """(N, 4) rules.py _forced for each offence slot."""
        out = torch.zeros_like(self.r_live)
        push = torch.zeros(self.n_envs, 4, dtype=torch.bool, device=self.dev)   # push[:, s]: the runner from s pushes
        for s in range(4):
            has = ((self.r_start == s) & self.r_live)
            j = has.float().argmax(1)
            here = has.any(1) & (self.r_base.gather(1, j[:, None])[:, 0] <= s)
            if s == 0:
                push[:, 0] = has.any(1)
                f = here
            else:
                push[:, s] = has.any(1) & self.chain[:, s] & push[:, s - 1]
                f = here & self.chain[:, s] & push[:, s - 1]
            out = out | (has & (f & self.force)[:, None])
        return out

    def _out_slots(self, mask_o, name):
        mask_o = mask_o & self.r_live & (self.outs < 3)[:, None]
        if not bool(mask_o.any()):
            return
        self._emit_slots(name, mask_o)
        self.r_live = self.r_live & ~mask_o
        self.outs = self.outs + mask_o.sum(1)
        self.phase = torch.where(self.outs >= 3, DEAD, self.phase)

    # ------------------------------------------------------------------ each control step
    def _post_control(self):
        super()._post_control()
        N, dev = self.n_envs, self.dev
        p = self.qpos[:, self.ball_q[:3]].float()
        v = self.qvel[:, self.ball_v[:3]].float()
        holder = getattr(self, "holder", torch.full((N,), -1, dtype=torch.long, device=dev))
        bat_slot = getattr(self, "bat_slot", torch.full((N,), RM.BATTER, dtype=torch.long, device=dev))
        batter = torch.where(bat_slot >= 0, bat_slot, RM.BATTER)
        rel, bat, catch = self._ev("release"), self._ev("bat"), self._ev("catch")
        catcher_caught = catch & ((self._who("catch") >> RM.CATCHER) & 1).bool()
        robot_who = self._who("ball_robot")
        t_batter = self._ev("ball_robot") & ((robot_who >> batter) & 1).bool()
        t_robot = self._ev("ball_robot") & ((robot_who & ~(1 << RM.CATCHER)) != 0)       # a robot but the catcher
        t_other = t_robot | self._ev("ball_ground") | self._ev("ball_net") | self._ev("ball_fence")
        # the bat coming square (referee._square)
        bq = self.qpos[:, self.bat_q[3:]].float()
        ax = -FG.qaxis_z(bq)
        ang = torch.atan2(ax[:, 1], ax[:, 0])
        sq = (self.prev_ang < -math.pi / 2) & (ang >= -math.pi / 2) & (ang - self.prev_ang < 1.5) & (bat_slot >= 0)
        self.prev_ang = torch.where(bat_slot >= 0, ang, float("nan"))

        # --- the release
        pre = self.phase == PRE
        go = pre & rel & (((self._who("release") >> RM.PITCHER) & 1).bool()) & (-v[:, 0] >= SLIP_MPS)
        self.emit("pitch", go)
        self.k_release = torch.where(go, self.k, self.k_release)
        self.phase = torch.where(go, PITCH, self.phase)

        # --- the pitch on its way
        on = (self.phase == PITCH) & ~go
        self.swung = self.swung | (on & sq)
        hit = on & bat
        self.phase = torch.where(hit, CONTACT, self.phase)
        self.k_contact = torch.where(hit, self.k, self.k_contact)
        on = on & ~hit
        p0 = self.prev_ball
        cr = on & (p[:, 0] <= F.ZONE_X) & (p0[:, 0] > F.ZONE_X)
        f = (p0[:, 0] - F.ZONE_X) / (p0[:, 0] - p[:, 0]).where(cr, torch.ones_like(p[:, 0]))
        yz = p0[:, 1:] + f[:, None] * (p[:, 1:] - p0[:, 1:])
        self.cross = torch.where(cr[:, None], yz, self.cross)
        self.zone = torch.where(cr, ~self.pitch_touched & in_zone(yz[:, 0], yz[:, 1], self.ball_r), self.zone)
        tb = on & t_batter & ~self.pitch_touched                    # touching the batter: dead at once
        if bool(tb.any()):
            # in the zone where it crossed, or on its straight line to the plate's plane now
            vx = v[:, 0].where(v[:, 0].abs() > 1e-6, torch.full_like(v[:, 0], -1e-6))
            tt = ((F.ZONE_X - p[:, 0]) / vx).clamp(min=0.0)
            yz1 = p[:, 1:] + tt[:, None] * v[:, 1:]
            zn = torch.where(cr | (p[:, 0] <= F.ZONE_X), self.zone, in_zone(yz1[:, 0], yz1[:, 1], self.ball_r))
            st = tb & (self.swung | zn)
            self._result(st & self.swung, "swinging_strike")
            self._result(st & ~self.swung, "called_strike")
            self._result(tb & ~st, "hbp")
            on = on & ~tb
        self.pitch_touched = self.pitch_touched | (on & t_other)
        self.caught = self.caught | (on & catcher_caught & ~self.pitch_touched)
        late = (self.k - self.k_release) * DT > PITCH_S
        past = on & ((p[:, 0] < PAST) | self.caught | (self.pitch_touched & (p[:, 0] < F.ZONE_X)) | late)
        self._result(past & self.swung, "swinging_strike")
        self._result(past & ~self.swung & self.zone, "called_strike")
        self._result(past & ~self.swung & ~self.zone, "ball")

        # --- a contact: a foul tip if the catcher holds it first
        ct = (self.phase == CONTACT) & ~hit
        tip = ct & catcher_caught
        self._result(tip, "foul_tip")
        ip = ct & ~tip & (((self.k - self.k_contact) * DT >= FOUL_TIP_S) | t_other | self._ev("ball_robot") |
                          catch | (holder >= 0))
        self._result(ip, "in_play")
        # (this step's touches are the batted ball's)

        # --- the batted ball
        air = self.phase == AIR
        fly = air & catch & ~self.touched
        if bool(fly.any()):
            self.emit("fly_caught", fly, self._first(self._who("catch")))
            self.outs = self.outs + fly.long()
            self.phase = torch.where(fly, torch.where(self.outs >= 3, DEAD, PLAY), self.phase)
            self._batter_runs(fly, force=False)
            air = air & ~fly
        fld = air & self._ev("ball_robot") & ((robot_who & self._defence_bits()) != 0)
        self.fielded = self.fielded | fld
        first_defl = fld & torch.isnan(self.deflect[:, 0])
        self.deflect = torch.where(first_defl[:, None], p[:, :2], self.deflect)
        low = fld & (p[:, 2] <= self.ball_r + 0.05)
        self._decide(low, self.deflect)
        air = air & ~low
        g, fe, ne = self._ev("ball_ground"), self._ev("ball_fence"), self._ev("ball_net")
        surf = air & (g | fe | ne) & ~fld
        first = surf & ~self.touched
        self.touched = self.touched | surf
        self.grounded = self.grounded | (surf & g)
        dfl = surf & ~torch.isnan(self.deflect[:, 0])
        self._decide(dfl, self.deflect)
        rest = surf & ~dfl
        fl = rest & (ne | (p[:, 0] < 0.0))
        self.emit("foul", fl)
        self.phase = torch.where(fl, DEAD, self.phase)
        rest = rest & ~fl
        r = torch.hypot(p[:, 0], p[:, 1])
        self._decide(rest & ((g & (r >= F.BASE)) | (fe & first)), p[:, :2])
        air = self.phase == AIR
        stop = torch.linalg.vector_norm(v, dim=1) < STOPPED
        self._decide(air & self.touched & ((r >= F.BASE) | stop), p[:, :2])
        air = self.phase == AIR
        self._decide(air & ~torch.isnan(self.deflect[:, 0]) & stop, self.deflect)
        # out of play
        air = self.phase == AIR
        out = air & (holder < 0) & ~in_play_area(p[:, 0], p[:, 1])
        if bool(out.any()):
            fr = fair(p[:, 0], p[:, 1])
            fo = out & ~fr & torch.isnan(self.deflect[:, 0])
            self.emit("foul", fo)
            out = out & ~fo
            hr = out & ~self.grounded & fr & (r >= F.FENCE)
            self.emit("home_run", hr)
            self.emit("ground_rule_double", out & ~hr)
            self.phase = torch.where(fo | out, DEAD, self.phase)
            self._batter_runs(hr, force=False)
            self.r_live[:, 0] = self.r_live[:, 0] | hr
            self._emit_slots("run", self.r_live & hr[:, None])
            self.r_base = torch.where(self.r_live & hr[:, None], 4, self.r_base)
            self.r_live = self.r_live & ~hr[:, None]

        # --- the runners and the fielders
        self._bases(holder)
        self.prev_ball = p

    @staticmethod
    def _first(bits: torch.Tensor) -> torch.Tensor:
        """The lowest robot in a bitmask (-1 none)."""
        low = bits & -bits
        return torch.where(bits > 0, torch.log2(low.clamp(min=1).float()).long(), -1)

    def _defence_bits(self) -> int:
        return sum(1 << i for i in RM.DEFENCE)

    def _bases(self, holder):
        now = self._touches()                                      # (N, 9, 4)
        new = now & ~self.touch_prev
        self.touch_prev = now
        b_new = torch.where(new.any(2), new.float().argmax(2) + 1, 0)   # the first base newly touched (4 home)
        self.touch_base = b_new
        live = self.r_live & (self.phase != DEAD)[:, None]
        play = (self.phase == PLAY) | (self.phase == AIR) | (self.phase == CONTACT) | (self.phase == PITCH)
        nb = b_new[:, self.offence]                                 # (N, 4)
        tch = live & (nb > 0)
        self._emit_slots("base_touched", tch)
        adv = tch & ((nb == self.r_base + 1) | (nb == self.r_base - 1)) & play[:, None]
        self.r_base = torch.where(adv, nb, self.r_base)
        self.r_on = live & now[:, self.offence].any(2)
        scored = adv & (nb == 4) & (self.outs < 3)[:, None]
        if bool(scored.any()):
            self._emit_slots("run", scored)
            self.r_live = self.r_live & ~scored
        # the fielders: the holder forcing a base, tagging a runner
        hold = (holder >= 0) & (self.phase == PLAY)
        h = holder.clamp(min=0)
        hnow = now[torch.arange(self.n_envs, device=self.dev), h] & hold[:, None]   # (N, 4) the holder's bases
        hnew = hnow & ~self.forcing                                 # referee._fielders: once per touch while holding
        self.forcing = hnow
        if not bool(hold.any()):
            return
        forced = self._forced()
        to = (self.r_start.clamp(min=0) + 1)                        # the base each forced runner is forced to
        fo = forced & hnew.gather(1, (to - 1).clamp(0, 3))
        self._out_slots(fo, "force_out")
        tag = hold[:, None] & self._tagged(holder) & ~self.r_on
        self._out_slots(tag, "tag_out")

    def _tagged(self, holder) -> torch.Tensor:
        """(N, 4): the holder's holding glove (its four boxes) or hand (its box), as hold_side says, within TAG_M of
        the offence slot's body (referee._fielders: mj_geomDistance; here the distance from the boxes to the points of
        the runner's collision surface, field_gpu.body_points), for the live runners within NEAR_M of the holder."""
        N, dev = self.n_envs, self.dev
        out = torch.zeros(N, NO, dtype=torch.bool, device=dev)
        side = getattr(self, "hold_side", torch.zeros(N, dtype=torch.long, device=dev))
        h = holder.clamp(min=0)
        pel = self.xpos[:, self.pelvis, :2].float()                               # (N, 9, 2)
        near = (torch.linalg.vector_norm(pel[:, self.offence] - pel[torch.arange(N, device=dev), h][:, None], dim=-1)
                <= NEAR_M) & self.r_live & (holder >= 0)[:, None]
        w, j = torch.nonzero(near, as_tuple=True)
        if len(w) == 0:
            return out
        P = self.pts[j]                                                           # (K, P, 3) body frame
        B = self.pts_body[j]
        xp = self.xpos[w[:, None], B].float()
        xm = self.xmat[w[:, None], B].float().reshape(len(w), -1, 3, 3)
        X = xp + (xm @ P[..., None])[..., 0]                                      # (K, P, 3) world
        d = torch.full((len(w),), float("inf"), device=dev)
        boxes = self.hold_boxes[h[w], side[w]]                                    # (K, 4) geom ids (-1 none)
        for c in range(boxes.shape[1]):
            g = boxes[:, c]
            ok = g >= 0
            gc = g.clamp(min=0)
            cen = self.geom_xpos[w, gc].float()
            Rg = self.geom_xmat[w, gc].float().reshape(-1, 3, 3)
            loc = ((X - cen[:, None]) @ Rg).abs() - self.geom_half[gc][:, None]    # in the box's frame, |.| - half
            dist = torch.linalg.vector_norm(loc.clamp(min=0), dim=-1) + loc.max(-1).values.clamp(max=0)
            dist = (dist - self.pts_r[j]).min(1).values
            d = torch.where(ok, torch.minimum(d, dist), d)
        out[w, j] = d <= TAG_M
        self.tag_dist = torch.full((N, NO), float("inf"), device=dev)
        self.tag_dist[w, j] = d
        return out


__all__ = ["UmpireMixin", "KINDS", "PRE", "PITCH", "CONTACT", "AIR", "PLAY", "DEAD", "touching", "fair",
           "in_zone", "in_play_area"]
