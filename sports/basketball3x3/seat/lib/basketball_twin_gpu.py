"""basketball_twin_gpu: the match's basketball world on the GPU: many copies of the court with its hoop, the ball and
the six G1s (or fewer), every robot driven through the match's execution chain, on the GPU training kit's twin
(bodies/gpu/twin.py GpuTwin, MuJoCo Warp). An optional Engineer tool.

Run it with the kit's Python, /opt/train/bin/python:

    import sys; sys.path[:0] = ["/opt/robot/lib", "/opt/ro/lib"]
    import basketball_twin_gpu as BTG             # imports torch first (the kit's import-order rule)
    tw = BTG.BasketballTwin(num_envs=1024)        # cuda:0; robots A1..A3, B1..B3 in one world (robots=... fewer)
    st = tw.place_check_ball(None, team="A")      # the match's check-ball formation, the ball in A1's right hand
    st = tw.step(rows, grip=g)                    # one 20 ms world step: rows (num_envs, R, 29) for both 10 ms
                                                  # control steps, or (num_envs, 2, R, 29); grip (num_envs, R, 2):
                                                  # -1 no change, 0 open, 1 close -> the state, st["events"]
    tw.place_robots(env_ids, ["A2", "B1"], x, y, yaw)    # world frame, standing at the rest pose
    tw.place_ball(env_ids, pos, vel=None, ang_vel=None)  # a free ball;  tw.place_ball_in_hand(env_ids, "A1", "right")
    snap = tw.get_state(env_ids); tw.set_state(env_ids2, snap)   # every world's full state, read and written

The world (basketball_twin_model.compose): the match world's model: the floor, the ring, the bracket, the backboard
and the stanchion, the ball with its calibrated contacts (the floor's, the board's and the ring's restitution, the
friction rows), the robots with the Dex3-1's mass and the stand-in's collision box in each hand, self-collision, and
every contact between robots, ball, hoop and floor (the match's contact bits). Each physics step (1 ms) as the match
(world.World.advance): the robots' PD (the chain), the hands' scheduled events, the ball's drag, Magnus force,
rolling resistance and the net, the MuJoCo step, the ring-plane test, contacts, catches and slips. Every robot takes
one row of 29 joint targets per 10 ms control step through the match's chain (the seat robot's: the joints command's
rows, saturated at the joint ranges and speed limits, your kp / kd up to the simulator's stability bound, feed-forward,
the PD at 1 ms on the joint sensors' reading, its damping implicit, Unitree's torque-speed curves and URDF torques; no
action delay); the rows of every robot, either team's, are the caller's. A placed robot holds its placed pose by plain
joint PD at the interface's default gains until its next rows, as the match's placement hold.

The hands (sport.toml D18, world.py): each hand is open or closed; a closed hand takes a loose ball whose centre is
within hand.reach_m of its palm point moving at most hand.catch_vrel relative to the palm (the nearest such hand),
and holds it by the match's point constraint (drawn into the palm over hand.grip_settle_s); a held ball ignores every
geom of its holder (MuJoCo Warp's contact filter, as the match's contact bits), and a released ball its thrower (a
stolen one its victim) for hand.exclude_s; the ball slips out when holding it takes more than hand.grip_slip_n; an
opening hand lets go hand.open_s after its command (plus N(0, hand.open_jitter_s), `open_jitter`), with the velocity
the hand gave it; an opening holding hand passes the ball to the other hand if that one is closed and within reach; an
opponent's closed hand takes a dribbled ball (a steal, not within rules.steal_free_s of a steal or before the check
ball is live). grip_at (seconds from the world step's start, 1 ms resolution) times the hands' events within the step
as a joints command's grip list does; a robot's new events replace its events still to come.

state(): torch tensors, num_envs first, robots second (the order of tw.robots):
  joint_pos, joint_vel, measured_pos / measured_vel (the joint sensors' reading), row (num_envs, R, 29); pelvis_pos,
  pelvis_quat (wxyz), pelvis_vel (world), pelvis_ang_vel (pelvis frame), torso_up (the torso's z axis' z),
  palm_pos (R, 2, 3), hands (R, 2: closed), fallen (R); ball_pos, ball_vel, ball_ang_vel (world); holder, ball_hand
  (-1: nobody); and the referee's data as the match keeps it: possession (team 0 / 1, -1), cleared, shot_clock_s,
  live_in_s, last_touch, hold_state (0 none, 1 held, 2 dribbling, 3 dribble ended), score (num_envs, 2), team_fouls
  (num_envs, 2), stopped (a stoppage was called since the last placement of the check ball); step (world steps).
events (st["events"], this world step):
  through_ring (the ball's centre passed down through the ring), basket (points 1 or 2 when the match's referee
  counts it, else 0) and basket_robot; release (0 none, 1 shot, 2 pass, 3 dribble), release_robot, release_speed,
  release_two_point, slip; catch (robot or -1), steal; possession (the team that gained it or -1); rim (first touch
  of the ring since the last catch: the shot clock stops); out_of_bounds (0 none, 1 the ball on the floor out of
  bounds, 2 the stanchion, 3 the ball left the court, 4 the holder stepped out); violation (0 none, 1 shot clock,
  2 travelling, 3 not cleared, 4 from below); held_ball (0 none, 1 loose ball, 2 lodged); dribble, dribble_end;
  foul (0 none, 1 holder, 2 relative, 3 contact, 4 double foul), foul_robot, fouled_robot, foul_approach,
  foul_point (the team awarded a team-foul point or -1); fell, got_up (R); ball_contact (R), robot_contact (R, R),
  approach (R, R: robot i's approach towards robot j before their impact, m/s, D6; nan without contact), stop (any
  stoppage). They follow the match's referee (world.World._after_step, _basket_test, _pushing, ...); the twin itself
  restarts nothing, gives nobody the ball and freezes nothing: after a stoppage it goes on and calls nothing more
  until the next place_check_ball (or reset_referee).

Not in the twin: the cameras and images, the game's schedule of check balls and reviews, the clock's wall time, the
scripted team's program. float32 MuJoCo Warp 3.11 instead of float64 MuJoCo 3.3.7: see the parity numbers in
/opt/ro/toolkit.toml. MuJoCo Warp makes at most one contact for a cylinder against a cylinder, a box or a mesh
(MuJoCo C several).
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _kit_path():
    """bodies.gpu importable: the kit's copy in a seat (/opt/robot/lib/bodies/gpu) or a repository checkout's, also when
    the seat's robot library (/opt/ro/bodies, without gpu/) was imported first as `bodies`."""
    for p in ("/opt/robot/lib", os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))):
        if os.path.isdir(os.path.join(p, "bodies", "gpu")):
            if p not in sys.path:
                sys.path.insert(0, p)
            mod = sys.modules.get("bodies")
            if mod is not None and not any(os.path.isdir(os.path.join(d, "gpu")) for d in getattr(mod, "__path__", [])):
                mod.__path__.append(os.path.join(p, "bodies"))
            return


_kit_path()
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import basketball_twin_model as BTM  # noqa: E402

RULES = BTM.RULES
RU, HD, BL, HP, CT = RULES["rules"], RULES["hand"], RULES["ball"], RULES["hoop"], RULES["court"]
PHYS_DT, WORLD_DT = RULES["physics_dt"], RULES["world_dt"]
CONTROL_STEPS = int(round(WORLD_DT / RULES["control_dt"]))           # 2 control steps (10 ms) per world step
RELEASE = ("none", "shot", "pass", "dribble")
OUT = ("none", "floor", "stanchion", "left_court", "carrier_out")
VIOLATION = ("none", "shot_clock", "travelling", "not_cleared", "from_below")
HELD_BALL = ("none", "loose_ball", "lodged")
FOUL = ("none", "holder", "relative", "contact", "double")
HOLD = ("none", "held", "dribbling", "ended")
NEVER = -(10 ** 9)


def _k(s: float) -> int:
    return int(round(s / WORLD_DT))


PUSH_WINDOW_K, PUSH_PRE_K, PUSH_SETTLE_K = _k(RU["push_window_s"]), _k(RU["push_pre_s"]), _k(RU["push_settle_s"])
EXCLUDE_K, STEAL_FREE_K, LIVE_K = _k(HD["exclude_s"]), _k(RU["steal_free_s"]), _k(RULES["check_ball"]["live_s"])
HIST = _k(RU["dribble_stop_s"]) + 1                                    # world.World hold_hist's length


@wp.kernel
def _ball_filter(nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), worldid: wp.array(dtype=int),
                 ctype: wp.array(dtype=int), owner: wp.array(dtype=int), excl: wp.array(dtype=wp.int32), bg: int):
    """MuJoCo Warp's contact filter: a contact of the ball with a geom of a robot it ignores in that world (bit r of
    excl[world]) is no constraint (the match: the ball's contact bits without that robot's)."""
    c = wp.tid()
    if c >= nacon[0]:
        return
    g = geom[c]
    o = int(-1)
    if g[0] == bg:
        o = owner[g[1]]
    elif g[1] == bg:
        o = owner[g[0]]
    if o < 0:
        return
    if (int(excl[worldid[c]]) >> o) & 1 == 1:
        ctype[c] = ctype[c] & ~1


def _quat_rotate(q, v):
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def two_point(xy):
    """court.is_two_point on tensors (..., 2): outside the arc."""
    x, y = xy[..., 0], xy[..., 1]
    return torch.where(y.abs() >= CT["arc_side_y"], torch.ones_like(x, dtype=torch.bool),
                       torch.where(x <= CT["arc_side_x"], torch.zeros_like(x, dtype=torch.bool),
                                   torch.hypot(x, y) > CT["arc_r"]))


def in_court(xy, margin: float = 0.0):
    """court.in_court on tensors (..., 2)."""
    x, y = xy[..., 0], xy[..., 1]
    return (CT["base_x"] + margin < x) & (x < CT["top_x"] - margin) & (y.abs() < CT["half_w"] - margin)


class BasketballTwin(T.GpuTwin):
    """num_envs basketball worlds (module docstring). robots: the robots fielded (default all six, A1..A3, B1..B3);
    sensing: the joint sensors (True as in the match; False: exact joint state, for comparisons); open_jitter: the
    hand's opening latency jitter (True as in a game); nconmax / njmax: MuJoCo Warp's contact and constraint buffers per
    world (defaults sized for the robots fielded; overflow() tells); seed: the generators (sensing noise, the hands'
    jitter, the check ball's draws)."""

    def __init__(self, robots=None, num_envs: int = 1024, device: str = "cuda:0", sensing: bool = True,
                 open_jitter: bool = True, nconmax: int | None = None, njmax: int | None = None, seed: int = 0,
                 graph: bool = True):
        self.robots = BTM.robot_names(robots)
        R = self.n_robots = len(self.robots)
        chain, one = BTM.chain_of(self.robots, sensing=sensing)
        self.nj = one.n
        self.joints = list(one.joints)
        m = mujoco.MjModel.from_xml_string(BTM.compose(self.robots))
        if nconmax is None:
            nconmax = 64 + 64 * R
        if njmax is None:
            njmax = 3 * nconmax + 64 * R
        super().__init__(m, chain, num_envs=num_envs, device=device, prefix="", nconmax=nconmax, njmax=njmax,
                         seed=seed, graph=False)
        dev, L, N = self.dev, torch.long, self.n_envs
        self.open_jitter = bool(open_jitter)
        self._gen = torch.Generator(device=dev)
        self._gen.manual_seed(int(seed) + 7919)
        self.team = torch.tensor([0 if r[0] == "A" else 1 for r in self.robots], device=dev, dtype=L)
        self._ar = torch.arange(N, device=dev)
        # -------- indices
        rq, rv = [], []
        for r in self.robots:
            j = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                     and m.body(int(m.jnt_bodyid[j])).name == r + "_pelvis")
            rq.append(int(m.jnt_qposadr[j]) + torch.arange(7))
            rv.append(int(m.jnt_dofadr[j]) + torch.arange(6))
        self.r_q7, self.r_v6 = torch.stack(rq).to(dev), torch.stack(rv).to(dev)
        self.r_jq, self.r_jv = self.jq.view(R, self.nj), self.jv.view(R, self.nj)
        bj = m.joint("ball")
        self.b_q7 = int(m.jnt_qposadr[bj.id]) + torch.arange(7, device=dev)
        self.b_v6 = int(m.jnt_dofadr[bj.id]) + torch.arange(6, device=dev)
        self.bg, self.bb = m.geom("ball").id, m.body("ball").id
        self.floor = m.geom("floor").id
        self.torso = torch.tensor([m.body(f"{r}_torso_link").id for r in self.robots], device=dev, dtype=L)
        self.hand_body = torch.tensor([[m.body(f"{r}_{s}_wrist_yaw_link").id for s in ("left", "right")]
                                       for r in self.robots], device=dev, dtype=L)
        self.palm = torch.tensor([[m.site(f"{r}_{s}_palm").id for s in ("left", "right")] for r in self.robots],
                                 device=dev, dtype=L)
        self.grip_eq = torch.tensor([[m.equality(f"{r}_grip_{s}").id for s in ("left", "right")]
                                     for r in self.robots], device=dev, dtype=L)
        self.root_of = torch.as_tensor(m.body_rootid, device=dev, dtype=L)
        pa = np.array([RULES["hand"]["palm"][s] for s in ("left", "right")])
        pn = np.array([RULES["hand"]["palm_normal"][s] for s in ("left", "right")])
        self.hold_anchor = torch.as_tensor(pa + pn * (BTM.BALL_R + HD["hold_gap"]), dtype=torch.float32, device=dev)
        bit = {r: k for k, r in enumerate(BTM.ROBOTS)}
        idx_of_bit = {bit[r]: i for i, r in enumerate(self.robots)}
        pelvis = {m.body(f"{r}_pelvis").id: i for i, r in enumerate(self.robots)}
        fall_bodies = {m.body(f"{r}_{b}").id for r in self.robots for b in RULES["robots"]["fall_bodies"]}
        g_robot = np.full(m.ngeom, -1)
        g_owner = np.full(m.ngeom, -1)
        g_fall = np.full(m.ngeom, -1)
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            top = b
            while top > 0 and top not in pelvis:
                top = int(m.body_parentid[top])
            if top in pelvis and (m.geom_contype[g] or m.geom_conaffinity[g]):
                g_owner[g] = pelvis[top]
            ct = int(m.geom_contype[g])
            if ct and (ct & (ct - 1)) == 0 and ct.bit_length() - 1 in idx_of_bit and ct < (1 << 6):
                g_robot[g] = idx_of_bit[ct.bit_length() - 1]          # world.World.geom_robot: contype == 1 << k
                if b in fall_bodies:
                    g_fall[g] = g_robot[g]
        kind = np.zeros(m.ngeom, dtype=np.int64)                      # 1 floor, 2 ring, 3 stanchion, 4 board/bracket
        kind[self.floor] = 1
        for g in range(m.ngeom):
            n = m.geom(g).name or ""
            if n.startswith("rim") and n[3:].isdigit():
                kind[g] = 2
            elif n in ("pole", "pole_arm"):
                kind[g] = 3
            elif n in ("board", "bracket"):
                kind[g] = 4
        self.g_robot, self.g_fall = torch.as_tensor(g_robot, device=dev), torch.as_tensor(g_fall, device=dev)
        self.g_kind = torch.as_tensor(kind, device=dev)
        self._owner_wp = wp.array(g_owner.astype(np.int32), dtype=int, device=self.wp_device)
        pairs = [(a, b) for a in range(R) for b in range(a + 1, R)]
        self.pairs = torch.tensor(pairs, device=dev, dtype=L).reshape(-1, 2)
        pid = torch.full((R, R), -1, dtype=L)
        for p, (a, b) in enumerate(pairs):
            pid[a, b] = pid[b, a] = p
        self.pid = pid.to(dev)
        # -------- MuJoCo Warp: the grips' anchors per world, the ball's contact filter
        with wp.ScopedDevice(self.wp_device):
            ed = np.tile(m.eq_data[None].astype(np.float32), (N, 1, 1))
            self.wm.eq_data = wp.array(ed, dtype=self.wm.eq_data.dtype)
        self.excl = torch.zeros(N, dtype=torch.int32, device=dev)
        self._excl_wp = wp.from_torch(self.excl, dtype=wp.int32)
        d = self.wd

        def _filter(mw, dw):
            wp.launch(_ball_filter, dim=dw.naconmax, inputs=[dw.nacon, dw.contact.geom, dw.contact.worldid,
                                                             dw.contact.type, self._owner_wp, self._excl_wp, self.bg],
                      device=self.wp_device)
        self.wm.callback.contactfilter = _filter
        t = lambda a: wp.to_torch(a)  # noqa: E731
        self.eq_data, self.eq_active = t(self.wm.eq_data), t(d.eq_active)
        self.xfrc, self.cvel, self.xmat = t(d.xfrc_applied), t(d.cvel), t(d.xmat)
        self.subtree_com = t(d.subtree_com)
        self.c_geom, self.c_world, self.c_type = t(d.contact.geom), t(d.contact.worldid), t(d.contact.type)
        self.efc_type, self.efc_id, self.efc_force, self.nefc = t(d.efc.type), t(d.efc.id), t(d.efc.force), t(d.nefc)
        self.nacon = t(d.nacon)
        self.naconmax = int(self.c_geom.shape[0])
        self._cidx = torch.arange(self.naconmax, device=dev)
        if graph and self.wp_device.is_cuda and wp.is_mempool_enabled(self.wp_device):
            import gc
            was = gc.isenabled()
            gc.disable()
            try:
                with wp.ScopedDevice(self.wp_device):
                    mjw.step(self.wm, self.wd)
                    with wp.ScopedCapture() as cap:
                        mjw.step(self.wm, self.wd)
                    self.graph = cap.graph
            finally:
                if was:
                    gc.enable()
        # -------- the per-world state of the hands and the referee (world.World's fields)
        z, zb, zf = (lambda *s: torch.zeros(*s, dtype=L, device=dev), lambda *s: torch.zeros(*s, dtype=torch.bool,
                     device=dev), lambda *s: torch.zeros(*s, dtype=torch.float32, device=dev))
        P = len(pairs)
        self.WORLD = dict(  # name -> tensor: every per-world tensor of the twin's own (get_state / set_state)
            wk=z(N), hands=zb(N, R, 2), ev_at=torch.full((N, R, 2), NEVER, dtype=L, device=dev), ev_close=zb(N, R, 2),
            holder=torch.full((N,), -1, dtype=L, device=dev), ball_hand=torch.full((N,), -1, dtype=L, device=dev),
            grip_k=z(N), grip_from=zf(N, 3), excl_until=torch.full((N, R), NEVER, dtype=L, device=dev),
            rel_robot=torch.full((N,), -1, dtype=L, device=dev), rel_touched=zb(N),
            lt_robot=torch.full((N,), -1, dtype=L, device=dev), lt_kind=z(N), lt_two=zb(N), lt_cleared=zb(N),
            possession=torch.full((N,), -1, dtype=L, device=dev), cleared=torch.ones(N, dtype=torch.bool, device=dev),
            shot_k=z(N), shot_on=torch.ones(N, dtype=torch.bool, device=dev), rim_touched=zb(N), live_k=z(N),
            steal_free_k=z(N), hold_xy=zf(N, 2), hold_state=z(N), hist=zf(N, HIST, 2), hist_n=z(N), loose_k=z(N),
            lodged_k=z(N), in_net=zb(N), last_touch=torch.full((N,), -1, dtype=L, device=dev), fallen=zb(N, R),
            placed_k=z(N, R), track=zf(N, R, PUSH_PRE_K + 1, 2), track_k=torch.full((N, R, PUSH_PRE_K + 1), NEVER,
                                                                                         dtype=L, device=dev),
            p_last=torch.full((N, P), NEVER, dtype=L, device=dev), p_va=zf(N, P), p_vb=zf(N, P),
            p_rel_a=torch.full((N, P), -1e9, device=dev), p_rel_b=torch.full((N, P), -1e9, device=dev),
            p_held_a=torch.full((N, P), -1e9, device=dev), p_held_b=torch.full((N, P), -1e9, device=dev),
            score=z(N, 2), team_fouls=z(N, 2), stopped=zb(N))
        for k_, v in self.WORLD.items():
            setattr(self, k_, v)
        self.n_phys = 0
        self.events = {}
        self._ready = True
        self.reset()

    # ================================================================== the physics step (world.World.advance's)
    def _excl_mask(self):
        """The robots the ball ignores now (world.World._set_ball_contacts): its holder, and a releaser within its
        window (a window ends at world step excl_until)."""
        R = self.n_robots
        w = (self.excl_until > self.wk[:, None]).long()
        hold = torch.zeros_like(w)
        h = self.holder.clamp(min=0)
        hold[self._ar, h] = (self.holder >= 0).long()
        bits = ((w | hold) << torch.arange(R, device=self.dev)).sum(-1)
        self.excl.copy_(bits.to(torch.int32))

    def _phys(self):
        dev, N = self.dev, self.n_envs
        n = self.n_phys
        # the hands' events due now (world.World._grip_events)
        due = (self.ev_at <= n) & (self.ev_at > NEVER)
        self._hand_events(due)
        # the ball's forces (world.World._ball_forces)
        self._ball_forces()
        bp0 = self.qpos[:, self.b_q7[:3]].float().clone()
        self._excl_mask()
        T.GpuTwin._phys(self)
        self.n_phys = n + 1
        bp1 = self.qpos[:, self.b_q7[:3]].float()
        self._basket_test(bp0, bp1)
        self._contacts()
        self._grip_catch()
        self._slip()

    def _ball_forces(self):
        bv = self.qvel[:, self.b_v6].float()
        v, w = bv[:, :3], bv[:, 3:]
        bz = self.qpos[:, self.b_q7[2]].float()
        sp = torch.linalg.norm(v, dim=-1, keepdim=True)
        f = -self.k_drag * sp * v + self.k_magnus * torch.cross(w, v, dim=-1)
        out = self.in_net & ((bz < HP["rim_z"] - HP["net_depth"]) | (v[:, 2] > 0.0))
        self.in_net &= ~out
        tau = torch.tensor([HP["net_tau_h"], HP["net_tau_h"], HP["net_tau_z"]], device=self.dev)
        f = f - torch.where(self.in_net[:, None], BL["mass"] * v / tau, torch.zeros_like(v))
        vh = torch.linalg.norm(v[:, :2], dim=-1, keepdim=True)
        roll = (bz[:, None] < BL["roll_z"]) & (vh > 1e-6)
        fr = self.rr_force * torch.clamp(vh / BL["roll_ramp_speed"], max=1.0) * v[:, :2] / vh.clamp(min=1e-9)
        f[:, :2] = f[:, :2] - torch.where(roll, fr, torch.zeros_like(fr))
        f = torch.where((self.holder >= 0)[:, None], torch.zeros_like(f), f)
        self.xfrc[:, self.bb, :] = 0.0
        self.xfrc[:, self.bb, :3] = f.to(self.xfrc.dtype)

    def _palm_pos(self):
        return self.site_xpos[:, self.palm].float()                     # (N, R, 2, 3)

    def _palm_vel(self):
        """The palms' linear velocity in the world frame (mj_objectVelocity of the site, flg_local 0)."""
        b = self.hand_body
        cv = self.cvel[:, b].float()                                    # (N, R, 2, 6): angular, linear at the root's com
        c = self.subtree_com[:, self.root_of[b]].float()
        return cv[..., 3:] + torch.cross(cv[..., :3], self._palm_pos() - c, dim=-1)

    def _ball(self):
        return self.qpos[:, self.b_q7[:3]].float(), self.qvel[:, self.b_v6[:3]].float()

    # ------------------------------------------------------------------ the hands
    def _attach(self, m_, r, h, instant: bool = False, ev=None):
        """Worlds m_ (bool): hand h (tensor) of robot r (tensor) takes the ball, anchored where the ball is
        (world.World._attach); instant: drawn into the palm at once (a placement)."""
        if not bool(m_.any()):
            return
        r, h = r.clamp(min=0), h.clamp(min=0)
        ar = self._ar
        hb = self.hand_body[r, h]
        xm = self.xmat[ar, hb].float()
        xp = self.xpos[ar, hb].float()
        c, _ = self._ball()
        anchor = (xm.transpose(-1, -2) @ (c - xp)[..., None])[..., 0]
        if instant:
            anchor = self.hold_anchor[h]
        e_on, e_off = self.grip_eq[r, h], self.grip_eq[r, 1 - h]
        cur = self.eq_data[ar, e_on]
        new = cur.clone()
        new[:, 0:3] = anchor.to(new.dtype)
        new[:, 3:6] = 0.0
        self.eq_data[ar, e_on] = torch.where(m_[:, None], new, cur)
        # the previous holder's grips off (a steal or a hand to hand), this robot's other hand off
        old = self.holder.clamp(min=0)
        for hh in (0, 1):
            eo = self.grip_eq[old, torch.full_like(old, hh)]
            self.eq_active[ar, eo] = torch.where(m_ & (self.holder >= 0), torch.zeros_like(m_), self.eq_active[ar, eo])
        self.eq_active[ar, e_off] = torch.where(m_, torch.zeros_like(m_), self.eq_active[ar, e_off])
        self.eq_active[ar, e_on] = torch.where(m_, torch.ones_like(m_), self.eq_active[ar, e_on])
        regrip = (self.rel_robot == r) & ~self.rel_touched
        same = (self.holder == r) | regrip
        self.holder = torch.where(m_, r, self.holder)
        self.ball_hand = torch.where(m_, h, self.ball_hand)
        self.grip_k = torch.where(m_, self.wk, self.grip_k)
        self.grip_from = torch.where(m_[:, None], anchor, self.grip_from)
        rt = m_ & self.rim_touched
        self.shot_k = torch.where(rt, torch.zeros_like(self.shot_k), self.shot_k)
        self.shot_on |= rt
        self.rim_touched &= ~m_
        tm = self.team[r]
        newp = m_ & (self.possession != tm)
        self._new_possession(newp, tm, r, ev)
        fresh = m_ & (~same | (self.hold_state == 0))
        xy = self.qpos[ar, self.r_q7[r, 0]].float(), self.qpos[ar, self.r_q7[r, 1]].float()
        self.hold_xy = torch.where(fresh[:, None], torch.stack(xy, -1), self.hold_xy)
        self.hold_state = torch.where(fresh, torch.ones_like(self.hold_state), self.hold_state)
        self.hist_n = torch.where(fresh, torch.zeros_like(self.hist_n), self.hist_n)
        self.last_touch = torch.where(m_, r, self.last_touch)
        self.loose_k = torch.where(m_, torch.zeros_like(self.loose_k), self.loose_k)
        self.in_net &= ~m_
        self.rel_robot = torch.where(m_, torch.full_like(r, -1), self.rel_robot)
        if instant:
            hb_pos = xp + (xm @ self.hold_anchor[h][..., None])[..., 0]
            q = self.qpos[:, self.b_q7]
            nq = torch.cat([hb_pos, torch.tensor([1.0, 0, 0, 0], device=self.dev).expand(self.n_envs, 4)], -1)
            self.qpos[:, self.b_q7] = torch.where(m_[:, None], nq.to(q.dtype), q)
            self.qvel[:, self.b_v6] = torch.where(m_[:, None], torch.zeros_like(self.qvel[:, self.b_v6]),
                                                  self.qvel[:, self.b_v6])

    def _new_possession(self, m_, tm, by, ev):
        """world.World._new_possession for worlds m_: team tm gained the ball (by robot `by`)."""
        old = self.possession
        self.possession = torch.where(m_, tm, self.possession)
        self.shot_k = torch.where(m_, torch.zeros_like(self.shot_k), self.shot_k)
        self.shot_on |= m_
        changed = m_ & (old != tm)
        ar = self._ar
        xy = torch.stack([self.qpos[ar, self.r_q7[by, 0]], self.qpos[ar, self.r_q7[by, 1]]], -1).float()
        cl = torch.where(old >= 0, two_point(xy), torch.ones_like(changed))
        self.cleared = torch.where(changed, cl, self.cleared)
        if ev is not None:
            ev["possession"] = torch.where(changed, tm, ev["possession"])

    def _release(self, m_, how: str, ev=None):
        """Worlds m_: the holder lets go (world.World.release): an opening hand ("open"), a slip, a fall; the ball keeps
        the velocity the hand gave it."""
        if not bool(m_.any()):
            return
        ar, R = self._ar, self.n_robots
        r = self.holder.clamp(min=0)
        for hh in (0, 1):
            e = self.grip_eq[r, torch.full_like(r, hh)]
            self.eq_active[ar, e] = torch.where(m_, torch.zeros_like(m_), self.eq_active[ar, e])
        ex = self.excl_until[ar, r]
        self.excl_until[ar, r] = torch.where(m_, self.wk + EXCLUDE_K, ex)
        self.holder = torch.where(m_, torch.full_like(r, -1), self.holder)
        self.ball_hand = torch.where(m_, torch.full_like(r, -1), self.ball_hand)
        self.rel_robot = torch.where(m_, r, self.rel_robot)
        self.rel_touched &= ~m_
        self.loose_k = torch.where(m_, torch.zeros_like(self.loose_k), self.loose_k)
        if how not in ("open", "slip"):
            return
        bp, v = self._ball()
        xy = torch.stack([self.qpos[ar, self.r_q7[r, 0]], self.qpos[ar, self.r_q7[r, 1]]], -1).float()
        vh = torch.hypot(v[:, 0], v[:, 1])
        heading = torch.atan2(v[:, 1], v[:, 0])
        to_ring = torch.atan2(-bp[:, 1], -bp[:, 0])
        dh = torch.remainder(heading - to_ring + math.pi, 2 * math.pi) - math.pi
        shot = (v[:, 2] > 0.3) & (vh > 0.3) & (dh.abs() < math.radians(RU["shot_cone_deg"])) & \
            (torch.hypot(bp[:, 0], bp[:, 1]) < RU["shot_max_d"])
        kind = torch.where(v[:, 2] < -0.3, torch.full_like(r, 3), torch.where(shot, torch.ones_like(r),
                                                                             torch.full_like(r, 2)))
        tp = two_point(xy)
        self.lt_robot = torch.where(m_, r, self.lt_robot)
        self.lt_kind = torch.where(m_, kind, self.lt_kind)
        self.lt_two = torch.where(m_, tp, self.lt_two)
        self.lt_cleared = torch.where(m_, self.cleared, self.lt_cleared)
        self.rim_touched &= ~m_
        if ev is not None:
            ev["release"] = torch.where(m_, kind, ev["release"])
            ev["release_robot"] = torch.where(m_, r, ev["release_robot"])
            ev["release_speed"] = torch.where(m_, torch.linalg.norm(v, dim=-1), ev["release_speed"])
            ev["release_two_point"] = torch.where(m_, tp, ev["release_two_point"])
            if how == "slip":
                ev["slip"] |= m_

    def _hand_events(self, due):
        """The hands' events due in this physics step (world.World._grip_events / _set_hand): a fallen robot's are
        dropped; an opening of the hand holding the check ball before it is live is ignored."""
        if not bool(due.any()):
            return
        ev = self._ev
        ar = self._ar
        close = due & self.ev_close & ~self.fallen[..., None]
        opening = due & ~self.ev_close & ~self.fallen[..., None]
        self.ev_at = torch.where(due, torch.full_like(self.ev_at, NEVER), self.ev_at)
        h_of = torch.zeros_like(opening)
        h_of[ar, self.holder.clamp(min=0), self.ball_hand.clamp(min=0)] = self.holder >= 0
        live = (self.wk >= self.live_k)[:, None, None]
        opening = opening & (live | ~h_of)
        for h in (0, 1):                                       # hand order as the match pops them (both due: left first)
            op = opening[:, :, h]
            hr = self.holder.clamp(min=0)
            # the holding hand opens: to the other hand if that one is closed and within reach, else the ball goes
            hold_open = op[ar, hr] & (self.holder >= 0) & (self.ball_hand == h)
            other = 1 - h
            bp, _ = self._ball()
            pp = self._palm_pos()[ar, hr, other]
            near = torch.linalg.norm(pp - bp, dim=-1) <= HD["reach_m"]
            to_other = hold_open & self.hands[ar, hr, other] & near
            self.hands[:, :, h] &= ~op
            if bool(to_other.any()):
                self._attach(to_other, hr, torch.full_like(hr, other), ev=ev)
                ev["catch"] = torch.where(to_other, hr, ev["catch"])
            self._release(hold_open & ~to_other, "open", ev)
            self.hands[:, :, h] |= close[:, :, h]

    def _grip_catch(self):
        """world.World._grip_catch: a closed hand within reach of a loose ball moving slowly enough relative to the
        palm takes it (the nearest); an opponent's takes a dribbled ball (a steal)."""
        ev, ar, R = self._ev, self._ar, self.n_robots
        if not bool(self.hands.any()):
            return
        steal = self.holder >= 0
        allow = ~steal | ((self.hold_state == 2) & (self.wk >= torch.maximum(self.live_k, self.steal_free_k)))
        bp, bv = self._ball()
        pp = self._palm_pos()
        dist = torch.linalg.norm(pp - bp[:, None, None], dim=-1)          # (N, R, 2)
        vrel = torch.linalg.norm(bv[:, None, None] - self._palm_vel(), dim=-1)
        ok = self.hands & ~self.fallen[..., None] & ~(self.excl_until >= self.wk[:, None])[..., None]
        ok &= (dist <= HD["reach_m"]) & (vrel <= HD["catch_vrel"])
        opp = self.team[None, :] != self.team[self.holder.clamp(min=0)][:, None]   # (N, R)
        ok &= torch.where(steal[:, None], opp, torch.ones_like(opp))[..., None]
        ok &= allow[:, None, None]
        found = ok.flatten(1).any(-1)
        if not bool(found.any()):
            return
        best = torch.where(ok, dist, torch.full_like(dist, float("inf"))).flatten(1).argmin(-1)
        r, h = best // 2, best % 2
        st = found & steal
        if bool(st.any()):
            victim = self.holder.clamp(min=0)
            for hh in (0, 1):
                e = self.grip_eq[victim, torch.full_like(victim, hh)]
                self.eq_active[ar, e] = torch.where(st, torch.zeros_like(st), self.eq_active[ar, e])
            self.rel_robot = torch.where(st, torch.full_like(r, -1), self.rel_robot)
            self.excl_until[ar, victim] = torch.where(st, self.wk + EXCLUDE_K, self.excl_until[ar, victim])
            self.holder = torch.where(st, torch.full_like(r, -1), self.holder)
        self._attach(found, r, h, ev=self._ev)
        self.steal_free_k = torch.where(st, self.wk + STEAL_FREE_K, self.steal_free_k)
        ev["catch"] = torch.where(found, r, ev["catch"])
        ev["steal"] |= st

    def grip_force(self):
        """(num_envs,) the force (N) the holding hand's constraint exerts on the ball now (0 without a holder)."""
        ar = self._ar
        e = self.grip_eq[self.holder.clamp(min=0), self.ball_hand.clamp(min=0)]
        row = torch.arange(self.efc_type.shape[1], device=self.dev)[None]
        sel = (self.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (self.efc_id == e[:, None]) & \
            (row < self.nefc[:, None])
        f = torch.sqrt((self.efc_force.float() ** 2 * sel).sum(-1))
        return torch.where(self.holder >= 0, f, torch.zeros_like(f))

    def _slip(self):
        m_ = (self.holder >= 0) & (self.wk >= self.live_k) & ((self.wk - self.grip_k) * WORLD_DT >= HD["grip_settle_s"]
                                                              - 1e-9)
        if not bool(m_.any()):
            return
        m_ &= self.grip_force() > HD["grip_slip_n"]
        if not bool(m_.any()):
            return
        ar = self._ar
        hr, hh = self.holder.clamp(min=0), self.ball_hand.clamp(min=0)
        self.hands[ar, hr, hh] = torch.where(m_, torch.zeros_like(m_), self.hands[ar, hr, hh])
        self._release(m_, "slip", self._ev)

    # ------------------------------------------------------------------ the ring and the contacts
    def _basket_test(self, p0, p1):
        """world.World._basket_test: the ball's centre through the ring's plane inside the ring (a loose ball)."""
        ev = self._ev
        loose = self.holder < 0
        rz = HP["rim_z"]
        z0, z1 = p0[:, 2], p1[:, 2]
        down = (z0 >= rz) & (rz > z1)
        up = (z0 < rz) & (rz <= z1)
        f = torch.where(z0 != z1, (z0 - rz) / (z0 - z1), torch.zeros_like(z0))
        x, y = p0[:, 0] + f * (p1[:, 0] - p0[:, 0]), p0[:, 1] + f * (p1[:, 1] - p0[:, 1])
        inside = torch.hypot(x, y) < HP["rim_r"]
        live = loose & ~self.stopped
        thr = live & down & inside
        ev["through_ring"] |= loose & down & inside
        self.in_net |= loose & down & inside              # the net is physical: it slows the ball after a stop too
        lt = self.lt_robot >= 0
        nc = thr & lt & ~self.lt_cleared
        pts = torch.where(self.lt_two, 2, 1)
        made = thr & lt & self.lt_cleared
        ev["basket"] = torch.where(made, pts, ev["basket"])
        ev["basket_robot"] = torch.where(made | nc, self.lt_robot, ev["basket_robot"])
        tm = self.team[self.lt_robot.clamp(min=0)]
        self.score[self._ar, tm] += torch.where(made, pts, 0)
        ev["basket_not_counted"] |= nc
        self._stop(made, ev)
        ev["violation"] = torch.where(nc & (ev["violation"] == 0), 3, ev["violation"])
        self._stop(nc, ev)
        fb = live & up & inside
        ev["violation"] = torch.where(fb & (ev["violation"] == 0), 4, ev["violation"])
        self._stop(fb, ev)

    def _stop(self, m_, ev):
        ev["stop"] |= m_ & ~self.stopped
        self.stopped |= m_

    def _contacts(self):
        """This physics step's contacts (the constraint ones: MuJoCo's own contact list in the match) into the world
        step's accumulators."""
        A = self._acc
        R, N = self.n_robots, self.n_envs
        ok = (self._cidx < self.nacon[0]) & ((self.c_type & 1) == 1)
        g = self.c_geom.long().clamp(min=0)
        g1, g2 = g[:, 0], g[:, 1]
        w = self.c_world.long().clamp(0, N - 1)
        isb1, isb2 = g1 == self.bg, g2 == self.bg
        other = torch.where(isb1, g2, g1)
        isb = ok & (isb1 | isb2)
        rb = torch.where(isb, self.g_robot[other], torch.full_like(g1, -1))
        ci = self._cidx
        m_ = rb >= 0
        A["ball_robot"].index_put_((torch.where(m_, w * R + rb.clamp(min=0), N * R + ci),), m_.float(),
                                   accumulate=True)
        kd = torch.where(isb, self.g_kind[other], torch.zeros_like(g1))
        for k_, name in ((1, "ball_floor"), (2, "ball_rim"), (3, "ball_oob")):
            mm = kd == k_
            A[name].index_put_((torch.where(mm, w, N + ci),), mm.float(), accumulate=True)
        # a release touched by anything but the floor (world.World.rel["touched"]): at once
        mm = isb & (kd != 1)
        tch = torch.zeros(N + self.naconmax, device=self.dev)
        tch.index_put_((torch.where(mm, w, N + ci),), mm.float(), accumulate=True)
        self.rel_touched |= (tch[:N] > 0) & (self.rel_robot >= 0)
        r1, r2 = self.g_robot[g1], self.g_robot[g2]
        mm = ok & (r1 >= 0) & (r2 >= 0) & (r1 != r2)
        p = self.pid[r1.clamp(min=0), r2.clamp(min=0)]
        A["robot_robot"].index_put_((torch.where(mm, w * self.pairs.shape[0] + p.clamp(min=0),
                                                 N * self.pairs.shape[0] + ci),), mm.float(), accumulate=True)
        f1, f2 = self.g_fall[g1], self.g_fall[g2]
        for fa, gb in ((f1, g2), (f2, g1)):
            mm = ok & (fa >= 0) & (gb == self.floor)
            A["floor_hit"].index_put_((torch.where(mm, w * R + fa.clamp(min=0), N * R + ci),), mm.float(),
                                      accumulate=True)

    # ================================================================== the world step
    def _new_events(self):
        N, R, dev = self.n_envs, self.n_robots, self.dev
        mone = lambda: torch.full((N,), -1, dtype=torch.long, device=dev)  # noqa: E731
        z = lambda: torch.zeros(N, dtype=torch.long, device=dev)  # noqa: E731
        zb = lambda *s: torch.zeros(N, *s, dtype=torch.bool, device=dev)  # noqa: E731
        return dict(through_ring=zb(), basket=z(), basket_robot=mone(), basket_not_counted=zb(), release=z(),
                    release_robot=mone(), release_speed=torch.zeros(N, device=dev), release_two_point=zb(), slip=zb(),
                    catch=mone(), steal=zb(), possession=mone(), rim=zb(), out_of_bounds=z(), violation=z(),
                    held_ball=z(), dribble=zb(), dribble_end=zb(), foul=z(), foul_robot=mone(), fouled_robot=mone(),
                    foul_approach=torch.zeros(N, device=dev), foul_point=mone(), fell=zb(R), got_up=zb(R),
                    ball_contact=zb(R), robot_contact=zb(R, R),
                    approach=torch.full((N, R, R), float("nan"), device=dev), stop=zb())

    def _rows(self, x, c):
        if x is None:
            return None
        x = torch.as_tensor(x, dtype=torch.float32, device=self.dev)
        R, nj = self.n_robots, self.nj
        if x.dim() == 4:                                           # (N, 2, R, nj): one row per control step
            x = x[:, c]
        elif x.dim() == 3 and x.shape[1] == CONTROL_STEPS and x.shape[2] == R * nj:
            x = x[:, c]
        if x.dim() >= 2 and x.shape[-2:] == (R, nj):
            x = x.reshape(*x.shape[:-2], R * nj)
        return x

    def step(self, rows, grip=None, grip_at=None, qd=None, tau=None, kp=None, kd=None, n: int = 1) -> dict:
        """n world steps (20 ms) with the same commands: rows (num_envs, R, 29) for both control steps, or
        (num_envs, 2, R, 29) one per 10 ms control step (or flattened R * 29); qd / tau / kp / kd alike (only where
        the chain allows them: all of them here, as the joints command); grip (num_envs, R, 2): -1 no change, 0 open,
        1 close, at grip_at seconds from the step's start (default 0; an opening lets go its latency later). Returns
        the state with the step's events (st["events"]; n > 1: the last step's)."""
        for i in range(int(n)):
            self._world_step(rows, grip if i == 0 else None, grip_at, qd, tau, kp, kd)
        return self.state()

    def _world_step(self, rows, grip, grip_at, qd, tau, kp, kd):
        N, R, dev, ar = self.n_envs, self.n_robots, self.dev, self._ar
        self._ev = ev = self._new_events()
        C = len(self.pairs)
        self._buf = {k_: torch.zeros(n_ + self.naconmax, device=dev) for k_, n_ in
                     (("ball_robot", N * R), ("ball_floor", N), ("ball_rim", N), ("ball_oob", N),
                      ("robot_robot", N * C), ("floor_hit", N * R))}
        self._acc = {k_: v for k_, v in self._buf.items()}
        with self._in():
            if grip is not None:
                self._schedule(grip, grip_at)
            # the grip drawn into the palm (world.World._settle_grip)
            u = torch.clamp((self.wk - self.grip_k + 1).float() * WORLD_DT / HD["grip_settle_s"], max=1.0)
            hr, hh = self.holder.clamp(min=0), self.ball_hand.clamp(min=0)
            e = self.grip_eq[hr, hh]
            cur = self.eq_data[ar, e]
            new = cur.clone()
            new[:, 0:3] = (self.grip_from + u[:, None] * (self.hold_anchor[hh] - self.grip_from)).to(new.dtype)
            self.eq_data[ar, e] = torch.where((self.holder >= 0)[:, None], new, cur)
            holder0 = self.holder.clone()
            xy0 = self.qpos[:, self.r_q7[:, :2]].float()
            self.track = torch.cat([self.track[:, :, 1:], xy0[:, :, None]], 2)
            self.track_k = torch.cat([self.track_k[:, :, 1:], self.wk[:, None, None].expand(N, R, 1)], 2)
        self._out()
        for c in range(CONTROL_STEPS):
            self._quiet = True
            try:
                T.GpuTwin.step(self, self._rows(rows, c), n=1, qd=self._rows(qd, c), tau=self._rows(tau, c),
                               kp=self._rows(kp, c), kd=self._rows(kd, c))
            finally:
                self._quiet = False
        with self._in():
            self.wk = self.wk + 1
            self._after_step(holder0)
            self.events = ev
        self._out()

    def _schedule(self, grip, grip_at):
        """The hands' events of this step (world.World._schedule_grip): a robot's new events replace its events still to
        come; an opening lets go its latency later."""
        g = torch.as_tensor(grip, device=self.dev).long().expand(self.n_envs, self.n_robots, 2)
        at = torch.zeros_like(g, dtype=torch.float32) if grip_at is None else \
            torch.as_tensor(grip_at, dtype=torch.float32, device=self.dev).expand(self.n_envs, self.n_robots, 2)
        new = g >= 0
        robot_new = new.any(-1, keepdim=True)
        late = torch.full(g.shape, HD["open_s"], device=self.dev)
        if self.open_jitter:
            late = late + HD["open_jitter_s"] * torch.randn(g.shape, generator=self._gen, device=self.dev)
        late = torch.where(g == 1, torch.zeros_like(late), late.clamp(min=0.0))
        due = self.n_phys + torch.round((at + late) / PHYS_DT).long()
        self.ev_at = torch.where(new, due, torch.where(robot_new, torch.full_like(due, NEVER), self.ev_at))
        self.ev_close = torch.where(new, g == 1, self.ev_close)

    # ------------------------------------------------------------------ the referee (world.World._after_step)
    def _approach(self, a, b):
        """(a's approach towards b, b's towards a) before this step (world.World._approach_before) for pair index
        tensors a, b (P,): (N, P) each."""
        N = self.n_envs
        here = self.track[:, :, -1]                                          # (N, R, 2): the step's start
        d = here[:, b] - here[:, a]
        u = d / torch.linalg.norm(d, dim=-1, keepdim=True).clamp(min=1e-6)
        out = []
        for r, uu in ((a, u), (b, -u)):
            tk = self.track_k[:, r]                                          # (N, P, 6)
            valid = tk >= (self.placed_k[:, r] + PUSH_SETTLE_K)[..., None]
            nv = valid.sum(-1)
            first = valid.float().argmax(-1)
            p0 = torch.gather(self.track[:, r], 2, first[..., None, None].expand(N, len(a), 1, 2))[:, :, 0]
            k0 = torch.gather(tk, 2, first[..., None])[..., 0]
            p1, k1 = self.track[:, r, -1], tk[..., -1]
            v = ((p1 - p0) * uu).sum(-1) / ((k1 - k0).clamp(min=1).float() * WORLD_DT)
            v = torch.where(nv >= 2, v, torch.zeros_like(v))
            v = torch.where(self.fallen[:, r], torch.zeros_like(v), v)
            out.append(v)
        return out

    def _after_step(self, holder0):
        ev, A = self._ev, self._acc
        N, R, ar, k = self.n_envs, self.n_robots, self._ar, self.wk          # the match's self.k (already advanced)
        P = len(self.pairs)
        live = ~self.stopped
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        # D6: this step's robot-robot contacts, each pair's chain and the approaches of its impact
        touch = A["robot_robot"][:N * P].view(N, P) > 0
        va_new, vb_new = self._approach(a, b)
        cont = touch & (k[:, None] - self.p_last <= PUSH_WINDOW_K)
        same_impact = cont & (k[:, None] - self.p_last <= PUSH_PRE_K)
        va = torch.where(same_impact, self.p_va, va_new)
        vb = torch.where(same_impact, self.p_vb, vb_new)
        fresh = touch & ~cont
        neg = torch.full_like(self.p_rel_a, -1e9)
        for nm in ("p_rel_a", "p_rel_b", "p_held_a", "p_held_b"):
            setattr(self, nm, torch.where(fresh, neg, getattr(self, nm)))
        h1 = self.holder
        ha = (holder0[:, None] == a) | (h1[:, None] == a)
        hb = (holder0[:, None] == b) | (h1[:, None] == b)
        self.p_rel_a = torch.where(touch, torch.maximum(self.p_rel_a, vb - va.clamp(min=0)), self.p_rel_a)
        self.p_rel_b = torch.where(touch, torch.maximum(self.p_rel_b, va - vb.clamp(min=0)), self.p_rel_b)
        self.p_held_a = torch.where(touch & ha, torch.maximum(self.p_held_a, vb), self.p_held_a)
        self.p_held_b = torch.where(touch & hb, torch.maximum(self.p_held_b, va), self.p_held_b)
        self.p_va, self.p_vb = torch.where(touch, va, self.p_va), torch.where(touch, vb, self.p_vb)
        self.p_last = torch.where(touch, k[:, None], self.p_last)
        ev["robot_contact"][:, a, b] = touch
        ev["robot_contact"][:, b, a] = touch
        ev["approach"][:, a, b] = torch.where(touch, va, ev["approach"][:, a, b])
        ev["approach"][:, b, a] = torch.where(touch, vb, ev["approach"][:, b, a])
        # falls (rule D: nobody lifts a seat robot; it is up again when upright)
        floor_hit = A["floor_hit"][:N * R].view(N, R) > 0
        z = self.qpos[:, self.r_q7[:, 2]].float()
        fell = ~self.fallen & ((z < RULES["robots"]["fall_z"]) | floor_hit)
        up = self.xmat[:, self.torso].float()[..., 2, 2]
        upright = (z >= RULES["robots"]["up_z"]) & (up >= math.cos(math.radians(RULES["robots"]["up_tilt_deg"]))) & \
            ~floor_hit
        got_up = self.fallen & upright
        ev["fell"], ev["got_up"] = fell, got_up
        self.fallen = (self.fallen | fell) & ~got_up
        self.hands &= ~fell[..., None]
        self.ev_at = torch.where(fell[..., None], torch.full_like(self.ev_at, NEVER), self.ev_at)
        hf = (self.holder >= 0) & fell[ar, self.holder.clamp(min=0)]
        self._release(hf, "fall", ev)
        # D6: fouls (world.World._holder_contacts, _pushing), judged together for the step's falls
        self._fouls(fell, touch, ha, hb, va, vb, k, live)
        live = ~self.stopped
        # the ball's touches
        bt = A["ball_robot"][:N * R].view(N, R) > 0
        ev["ball_contact"] = bt
        rim = (A["ball_rim"][:N] > 0) & live
        new_rim = rim & ~self.rim_touched
        ev["rim"] = new_rim
        self.rim_touched |= rim
        self.shot_on &= ~new_rim
        bp, bv = self._ball()
        oob_pole = (A["ball_oob"][:N] > 0) & live
        oob_floor = (A["ball_floor"][:N] > 0) & ~in_court(bp[:, :2]) & live & ~oob_pole
        out = torch.where(oob_pole, 2, torch.where(oob_floor, 1, 0))
        # the last touch (blocks are statistics only), not by a robot the ball ignores
        btn = bt & ~(self.excl_until >= self.wk[:, None]) & ~((out > 0)[:, None])
        any_t = btn.any(-1)
        last = R - 1 - torch.flip(btn, [-1]).float().argmax(-1)              # the match: sorted names, the last wins
        self.last_touch = torch.where(any_t & live, last, self.last_touch)
        loose = self.holder < 0
        left = loose & ~in_court(bp[:, :2], -RU["out_margin_loose"]) & (bp[:, 2] < RU["out_loose_z"]) & live & (out == 0)
        hxy = self.qpos[ar[:, None], self.r_q7[self.holder.clamp(min=0)][:, :2]].float()
        carrier = (self.holder >= 0) & ~in_court(hxy) & live & (out == 0) & ~left
        self.last_touch = torch.where(carrier, self.holder, self.last_touch)
        out = torch.where(left, 3, torch.where(carrier, 4, out))
        ev["out_of_bounds"] = out
        self._stop(out > 0, ev)
        go = ~self.stopped
        # the holder: clearing, the dribble (walking with the ball: the pelvis moved, D19), travelling
        held = (self.holder >= 0) & go
        cl = held & ~self.cleared & (self.possession == self.team[self.holder.clamp(min=0)]) & two_point(hxy)
        self.cleared |= cl
        self.hist = torch.where(held[:, None, None], torch.cat([self.hist[:, 1:], hxy[:, None]], 1), self.hist)
        self.hist_n = torch.where(held, (self.hist_n + 1).clamp(max=HIST), self.hist_n)
        dxy = torch.linalg.norm(hxy - self.hold_xy, dim=-1)
        st = self.hold_state
        to_drib = held & (st == 1) & (dxy > RU["dribble_start_m"])
        span = torch.linalg.norm(self.hist - hxy[:, None], dim=-1).max(-1).values
        to_end = held & (st == 2) & (self.hist_n * WORLD_DT > RU["dribble_stop_s"] + 1e-9) & \
            (span < RU["dribble_stop_m"])
        travel = held & (st == 3) & (dxy > RU["travel_m"])
        self.hold_state = torch.where(to_drib, 2, torch.where(to_end, 3, st))
        self.hold_xy = torch.where(to_end[:, None], hxy, self.hold_xy)
        ev["dribble"], ev["dribble_end"] = to_drib, to_end
        ev["violation"] = torch.where(travel & (ev["violation"] == 0), 2, ev["violation"])
        self._stop(travel, ev)
        go = ~self.stopped
        self.loose_k = torch.where((self.holder >= 0), torch.zeros_like(self.loose_k), self.loose_k + (go & loose).long())
        lb = go & loose & (self.loose_k * WORLD_DT >= RU["loose_s"] - 1e-9)
        lod = go & loose & (bp[:, 2] > RU["lodged_z"]) & (torch.linalg.norm(bv, dim=-1) < 0.05) & ~lb
        self.lodged_k = torch.where(lod, self.lodged_k + 1, torch.zeros_like(self.lodged_k))
        lg = lod & (self.lodged_k * WORLD_DT >= RU["lodged_s"] - 1e-9)
        ev["held_ball"] = torch.where(lb, 1, torch.where(lg, 2, 0))
        self._stop(lb | lg, ev)
        go = ~self.stopped
        run = go & self.shot_on & (self.possession >= 0) & (self.wk > self.live_k)
        self.shot_k = self.shot_k + run.long()
        sc = run & (RU["shot_clock_s"] - self.shot_k * WORLD_DT <= 1e-9)
        ev["violation"] = torch.where(sc & (ev["violation"] == 0), 1, ev["violation"])
        self._stop(sc, ev)

    def _fouls(self, fell, touch, ha, hb, va, vb, k, live):
        """D6 (world.World._holder_contacts and _pushing): the holder's contacts this step and the step's falls,
        judged together; per fouling team its hardest call; both teams: a double foul."""
        ev, N, R, ar = self._ev, self.n_envs, self.n_robots, self._ar
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        if len(a) == 0:                                                       # one robot: nobody to foul
            return
        k0 = k - PUSH_WINDOW_K
        recent = self.p_last >= k0[:, None]
        opp = self.team[a] != self.team[b]
        # per (pair, the robot that fell): its hardest call ("holder" 1, "relative" 2) and the opponent
        best = torch.full((N, 2), -1e9, device=self.dev)                      # per fouling team: (speed)
        info = torch.full((N, 2, 4), -1, dtype=torch.long, device=self.dev)   # fouler, fouled, rule, order
        for side, (me, other, rel, heldv) in enumerate(((a, b, self.p_rel_a, self.p_held_a),
                                                        (b, a, self.p_rel_b, self.p_held_b))):
            f = fell[:, me] & recent & opp[None] & live[:, None]
            hold_c = torch.where(heldv > RU["push_moving_v"], heldv, torch.full_like(heldv, -1e9))
            use_rel = (rel > RU["push_min_v"]) & (rel > hold_c)
            hard = torch.where(use_rel, rel, hold_c)
            rule = torch.where(use_rel, 2, 1)
            hard = torch.where(f & (hard > -1e8), hard, torch.full_like(hard, -1e9))
            order = me[None] * R + other[None]
            for t in (0, 1):
                ft = hard.masked_fill(self.team[other][None] != t, -1e9)
                # the match's order: the fallen robots in order, each one's opponents in order; ties keep the first
                key = ft - order.float() * 1e-7
                j = key.argmax(-1)
                v = ft[ar, j]
                better = (v > -1e8) & ((v > best[:, t]) | ((v == best[:, t]) & (order[0, j] < info[:, t, 3])))
                best[:, t] = torch.where(better, v, best[:, t])
                for c_, val in enumerate((other[j], me[j], rule[ar, j], order[0, j])):
                    info[:, t, c_] = torch.where(better, val, info[:, t, c_])
        # the holder's contact (rule "contact"): an opponent came at the holder faster than push_moving_v
        for me, other, vf, hm in ((a, b, vb, ha), (b, a, va, hb)):
            c = touch & hm & opp[None] & (vf > RU["push_moving_v"]) & live[:, None]
            for t in (0, 1):
                ct = torch.where(c & (self.team[other][None] == t), vf, torch.full_like(vf, -1e9))
                j = ct.argmax(-1)
                v = ct[ar, j]
                better = (v > -1e8) & (v > best[:, t])
                best[:, t] = torch.where(better, v, best[:, t])
                for c_, val in enumerate((other[j], me[j], torch.full_like(j, 3), torch.full_like(j, 10 ** 6))):
                    info[:, t, c_] = torch.where(better, val, info[:, t, c_])
        has = best > -1e8                                                     # (N, 2): a foul by team t
        self.team_fouls += has.long()
        double = has.all(-1)
        single = has.any(-1) & ~double
        t = has[:, 1].long()                                                  # the fouling team of a single foul
        fouler, fouled, rule = info[ar, t, 0], info[ar, t, 1], info[ar, t, 2]
        pts = single & (self.team_fouls[ar, t] >= RU["team_foul_penalty"])
        self.score[ar, 1 - t] += torch.where(pts, RU["penalty_points"], 0)
        ev["foul"] = torch.where(double, 4, torch.where(single, rule, ev["foul"]))
        ev["foul_robot"] = torch.where(single, fouler, ev["foul_robot"])
        ev["fouled_robot"] = torch.where(single, fouled, ev["fouled_robot"])
        ev["foul_approach"] = torch.where(single, best[ar, t], ev["foul_approach"])
        ev["foul_point"] = torch.where(pts, 1 - t, ev["foul_point"])
        self._stop(single | double, ev)

    # ================================================================== placement
    def _ids(self, env_ids):
        if env_ids is None:
            return torch.arange(self.n_envs, device=self.dev)
        return torch.as_tensor(env_ids, device=self.dev).long().reshape(-1)

    def _ridx(self, robots):
        if robots is None:
            return list(range(self.n_robots))
        return [self.robots.index(r) if isinstance(r, str) else int(r) for r in robots]

    def _place_robots(self, ids, ridx, x, y, yaw, q=None, z=None):
        dev, k, nr = self.dev, len(ids), len(ridx)
        f = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev).expand(k, nr)  # noqa: E731
        pose = torch.cat([torch.stack([f(x), f(y), f(BTM.STAND_Z if z is None else z)], -1),
                          T.yaw_quat(f(yaw))], -1).to(self.qpos.dtype)
        rest = self.rest.view(self.n_robots, self.nj)[ridx]
        qj = rest.expand(k, nr, self.nj) if q is None else \
            torch.as_tensor(q, dtype=torch.float32, device=dev).expand(k, nr, self.nj)
        ri = torch.as_tensor(ridx, device=dev)
        I = ids[:, None]
        self.qpos[I, self.r_q7[ri].reshape(1, -1)] = pose.reshape(k, -1)
        self.qvel[I, self.r_v6[ri].reshape(1, -1)] = 0.0
        self.qpos[I, self.r_jq[ri].reshape(1, -1)] = qj.reshape(k, -1).to(self.qpos.dtype)
        self.qvel[I, self.r_jv[ri].reshape(1, -1)] = 0.0
        cols = (ri[:, None] * self.nj + torch.arange(self.nj, device=dev)).reshape(-1)
        C = cols[None, :]
        self.row[I, C] = qj.reshape(k, -1)
        self.qd_row[I, C] = 0.0
        self.ff_row[I, C] = 0.0
        self.kp_row[I, C] = self.kp0[cols]
        self.kd_row[I, C] = self.kd0[cols]
        pack = self._pack()[ids][:, cols]
        for j in range(self.ring.shape[0]):
            self.ring[j, I, C] = pack
        self.tau[I, C] = 0.0
        self.meas_q[I, C] = qj.reshape(k, -1)
        self.meas_qd[I, C] = 0.0
        self.qacc_warmstart[ids] = 0.0
        R_ = ri[None, :]
        self.hands[I, R_] = False
        self.ev_at[I, R_] = NEVER
        self.fallen[I, R_] = False
        self.placed_k[I, R_] = self.wk[ids][:, None]
        self.track_k[I, R_] = NEVER
        placed = torch.zeros(self.n_envs, self.n_robots, dtype=torch.bool, device=dev)
        placed[I, R_] = True
        pa, pb = placed[:, self.pairs[:, 0]], placed[:, self.pairs[:, 1]]
        self.p_last = torch.where(pa | pb, torch.full_like(self.p_last, NEVER), self.p_last)
        hp = (self.holder >= 0) & placed[self._ar, self.holder.clamp(min=0)]   # a placed holder lets go (silently)
        self._drop(hp)

    def _drop(self, m_):
        """Worlds m_: nobody holds the ball any more (the grips off; no release, no event)."""
        ar = self._ar
        r = self.holder.clamp(min=0)
        for hh in (0, 1):
            e = self.grip_eq[r, torch.full_like(r, hh)]
            self.eq_active[ar, e] = torch.where(m_, torch.zeros_like(m_), self.eq_active[ar, e])
        self.holder = torch.where(m_, torch.full_like(r, -1), self.holder)
        self.ball_hand = torch.where(m_, torch.full_like(r, -1), self.ball_hand)

    def _forward(self):
        with wp.ScopedDevice(self.wp_device):
            mjw.forward(self.wm, self.wd)

    def place_robots(self, env_ids, robots, x, y, yaw, q=None, z=None) -> dict:
        """Put robots (names or indices) of worlds env_ids standing at (x, y, yaw) (world frame; scalars or (k,
        len(robots)) tensors) at the rest pose (or joints q), the pelvis at the match's placement height (or z), at rest; each
        holds that pose by plain joint PD at the default gains until its next rows (the match's placement hold); its
        hands open (a placed holder lets the ball go), its contact record (D6) and fall state afresh."""
        with self._in():
            self._place_robots(self._ids(env_ids), self._ridx(robots), x, y, yaw, q, z)
            self._forward()
        self._out()
        return self.state()

    def place_ball(self, env_ids, pos, vel=None, ang_vel=None) -> dict:
        """Put the ball of worlds env_ids at pos ((k, 3), or (k, 2): on the floor) with velocity vel and angular velocity
        ang_vel (world frame; default at rest), free (a holder lets it go; no thrower: through_ring is reported, no
        basket is counted)."""
        ids = self._ids(env_ids)
        k, dev = len(ids), self.dev
        with self._in():
            m_ = torch.zeros(self.n_envs, dtype=torch.bool, device=dev)
            m_[ids] = True
            self._drop(m_)
            p = torch.as_tensor(pos, dtype=torch.float32, device=dev)
            if p.shape[-1] == 2:
                p = torch.cat([p, torch.full((*p.shape[:-1], 1), BTM.BALL_R, device=dev)], -1)
            p = p.expand(k, 3)
            qb = torch.cat([p, torch.tensor([1.0, 0, 0, 0], device=dev).expand(k, 4)], -1)
            v = torch.zeros(k, 6, device=dev)
            if vel is not None:
                v[:, :3] = torch.as_tensor(vel, dtype=torch.float32, device=dev).expand(k, 3)
            if ang_vel is not None:
                v[:, 3:] = torch.as_tensor(ang_vel, dtype=torch.float32, device=dev).expand(k, 3)
            I = ids[:, None]
            self.qpos[I, self.b_q7[None, :]] = qb.to(self.qpos.dtype)
            self.qvel[I, self.b_v6[None, :]] = v.to(self.qvel.dtype)
            self.qacc_warmstart[ids] = 0.0
            for nm in ("rel_robot", "lt_robot"):
                getattr(self, nm)[ids] = -1
            self.in_net[ids] = False
            self.excl_until[ids] = NEVER
            self._forward()
        self._out()
        return self.state()

    def place_ball_in_hand(self, env_ids, robot, hand: str = "right") -> dict:
        """The ball of worlds env_ids in robot's closed hand (left / right), drawn into its palm (as the referee hands a
        check ball: world.World.hand_ball, the arm's pose as it is)."""
        ids = self._ids(env_ids)
        with self._in():
            self._forward()
            m_ = torch.zeros(self.n_envs, dtype=torch.bool, device=self.dev)
            m_[ids] = True
            r = torch.full((self.n_envs,), self._ridx([robot])[0], dtype=torch.long, device=self.dev)
            h = torch.full_like(r, 0 if hand == "left" else 1)
            self._drop(m_)
            self.hands[self._ar, r, h] |= m_
            self._attach(m_, r, h, instant=True)
            self._forward()
        self._out()
        return self.state()

    def place_check_ball(self, env_ids, team: str = "A", jitter: bool = True) -> dict:
        """Worlds env_ids at the match's check ball of `team` (world.World._check_ball, D5): its robot 1 on a spot
        holder_r from the ring within holder_angle of the top of the arc facing the ring (+- holder_yaw), the ball in
        its closed right hand, the right arm in the carry pose; its mates on the wings, the other team in front (its
        robot 1 guard_ahead from the holder), positions jittered; the ball live live_s later. Draws from the twin's
        generator (jitter False: the centre of each range). The referee's data start afresh (reset_referee)."""
        ids = self._ids(env_ids)
        k, dev = len(ids), self.dev
        cb = RULES["check_ball"]
        g = self._gen

        def u(lo, hi, n=()):
            if not jitter:
                return torch.full((k, *n), (lo + hi) / 2, device=dev)
            return lo + (hi - lo) * torch.rand((k, *n), generator=g, device=dev)
        r0 = u(*cb["holder_r"])
        a0 = u(-cb["holder_angle"], cb["holder_angle"])
        yo = u(-cb["holder_yaw"], cb["holder_yaw"])
        jx = u(-cb["jitter"], cb["jitter"], (5, 2))
        other = "B" if team == "A" else "A"
        hx, hy = r0 * torch.cos(a0), r0 * torch.sin(a0)
        f = (r0 - cb["guard_ahead"]) / r0
        spots = {f"{team}1": (hx, hy, torch.atan2(-hy, -hx) + yo)}
        rel = [(f"{team}2", cb["mates"][0]), (f"{team}3", cb["mates"][1]), (f"{other}1", None),
               (f"{other}2", cb["guards"][0]), (f"{other}3", cb["guards"][1])]
        for i, (r, s) in enumerate(rel):
            x, y = (hx * f, hy * f) if s is None else (torch.full_like(hx, s[0]), torch.full_like(hx, s[1]))
            x, y = x + jx[:, i, 0], y + jx[:, i, 1]
            face = torch.atan2(-y, -x) if r[0] == team else torch.atan2(hy - y, hx - x)
            spots[r] = (x, y, face)
        names = [r for r in self.robots if r in spots]
        ridx = self._ridx(names)
        xs = torch.stack([spots[r][0] for r in names], -1)
        ys = torch.stack([spots[r][1] for r in names], -1)
        yaws = torch.stack([spots[r][2] for r in names], -1)
        self.reset_referee(ids)
        q = self.rest.view(self.n_robots, self.nj)[ridx].expand(k, len(ridx), self.nj).clone()
        holder = f"{team}1"
        if holder in names:
            q[:, names.index(holder), 22:29] = torch.tensor(RULES["robots"]["carry_right_arm"], device=dev)
        self.place_robots(ids, names, xs, ys, yaws, q=q)
        if holder in self.robots:
            self.place_ball_in_hand(ids, holder, "right")
        with self._in():
            self.live_k[ids] = self.wk[ids] + LIVE_K
            self.possession[ids] = 0 if team == "A" else 1
            self.cleared[ids] = True
            self.last_touch[ids] = self.robots.index(holder) if holder in self.robots else -1
        self._out()
        return self.state()

    def reset_referee(self, env_ids=None):
        """The referee's data of worlds env_ids afresh (as at a check ball): no stoppage, the shot clock, possession,
        clearing, the last throw and touch, the dribble, the contact record (D6), the release windows; the score and
        the team fouls kept (reset() clears them)."""
        ids = self._ids(env_ids)
        with self._in():
            for nm, v in (("stopped", False), ("possession", -1), ("cleared", True), ("shot_k", 0), ("shot_on", True),
                          ("rim_touched", False), ("live_k", 0), ("steal_free_k", 0), ("hold_state", 0),
                          ("hist_n", 0), ("loose_k", 0), ("lodged_k", 0), ("in_net", False), ("last_touch", -1),
                          ("rel_robot", -1), ("rel_touched", False), ("lt_robot", -1), ("lt_kind", 0),
                          ("lt_two", False), ("lt_cleared", False), ("p_last", NEVER), ("excl_until", NEVER)):
                getattr(self, nm)[ids] = v
            self.live_k[ids] = self.wk[ids]
        self._out()

    def reset(self, env_ids=None, team: str = "A", jitter: bool = False, **kw) -> dict:
        """Worlds env_ids (default all) at the check ball of `team` (place_check_ball), the score and team fouls 0."""
        if not getattr(self, "_ready", False):
            return T.GpuTwin.reset(self, env_ids=env_ids, **kw)
        ids = self._ids(env_ids)
        self.score[ids] = 0
        self.team_fouls[ids] = 0
        return self.place_check_ball(ids, team=team, jitter=jitter)

    # ================================================================== reading and writing the worlds
    def state(self) -> dict:
        if getattr(self, "_quiet", False) or not getattr(self, "_ready", False):
            return {}
        R, nj, N = self.n_robots, self.nj, self.n_envs
        f = lambda x: x.float()  # noqa: E731
        q7, v6 = f(self.qpos[:, self.r_q7]), f(self.qvel[:, self.r_v6])
        bq, bv = f(self.qpos[:, self.b_q7]), f(self.qvel[:, self.b_v6])
        out = dict(
            robots=self.robots, team=self.team,
            joint_pos=f(self.qpos[:, self.r_jq]), joint_vel=f(self.qvel[:, self.r_jv]), row=self.row.view(N, R, nj),
            pelvis_pos=q7[..., :3], pelvis_quat=q7[..., 3:], pelvis_vel=v6[..., :3], pelvis_ang_vel=v6[..., 3:],
            torso_up=f(self.xmat[:, self.torso][..., 2, 2]), palm_pos=self._palm_pos(), hands=self.hands.clone(),
            fallen=self.fallen.clone(), ball_pos=bq[:, :3], ball_vel=bv[:, :3],
            ball_ang_vel=_quat_rotate(bq[:, 3:], bv[:, 3:]), holder=self.holder.clone(),
            ball_hand=self.ball_hand.clone(), possession=self.possession.clone(), cleared=self.cleared.clone(),
            shot_clock_s=(RU["shot_clock_s"] - self.shot_k * WORLD_DT).clamp(min=0.0),
            live_in_s=((self.live_k - self.wk).clamp(min=0) * WORLD_DT).float(), last_touch=self.last_touch.clone(),
            hold_state=self.hold_state.clone(), score=self.score.clone(), team_fouls=self.team_fouls.clone(),
            stopped=self.stopped.clone(), step=self.wk.clone(), events=self.events)
        if self.sense is not None:
            out.update(measured_pos=self.meas_q.view(N, R, nj), measured_vel=self.meas_qd.view(N, R, nj))
        return out

    MJ_FIELDS = ("qpos", "qvel", "qacc_warmstart", "eq_active", "eq_data", "row", "qd_row", "ff_row", "kp_row",
                 "kd_row", "tau", "meas_q", "meas_qd", "k")

    def get_state(self, env_ids=None) -> dict:
        """A copy of worlds env_ids' whole state: MuJoCo's (positions, velocities, the solver's warm start, the grips),
        the chain's (the rows, gains, latency queue, last torques, sensor readings) and the hands' and the referee's
        (every per-world tensor of the twin): set_state writes it into any worlds."""
        ids = self._ids(env_ids)
        out = {nm: getattr(self, nm)[ids].clone() for nm in self.MJ_FIELDS}
        out["ring"] = self.ring[:, ids].clone()
        out.update({nm: getattr(self, nm)[ids].clone() for nm in self.WORLD})
        out["n_phys"] = self.n_phys
        return out

    def set_state(self, env_ids, st: dict) -> dict:
        """Write a get_state copy into worlds env_ids (as many as the copy holds, or one copy broadcast); the hands'
        events still to come keep their timing relative to the copy's physics step."""
        ids = self._ids(env_ids)
        with self._in():
            for nm in self.MJ_FIELDS:
                getattr(self, nm)[ids] = st[nm].to(getattr(self, nm).dtype)
            self.ring[:, ids] = st["ring"]
            for nm in self.WORLD:
                v = st[nm]
                if nm == "ev_at":
                    v = torch.where(v == NEVER, v, v - int(st["n_phys"]) + self.n_phys)
                getattr(self, nm)[ids] = v.to(getattr(self, nm).dtype)
            self._forward()
        self._out()
        return self.state()

    def info(self) -> dict:
        out = super().info()
        out.update(robots=self.robots, nconmax=int(self.naconmax // self.n_envs), njmax=int(self.wd.njmax))
        return out

    def overflow(self) -> dict:
        """MuJoCo Warp's buffers in use now: contacts (all worlds) against their capacity, the most constraints of a
        world against njmax (raise nconmax / njmax when either is full: contacts beyond them are dropped)."""
        return {"contacts": int(self.nacon[0]), "naconmax": self.naconmax,
                "nefc_max": int(self.nefc.max()), "njmax": int(self.wd.njmax)}

    @property
    def k_drag(self):
        return 0.5 * BL["air_rho"] * BL["cd"] * math.pi * BTM.BALL_R ** 2

    @property
    def k_magnus(self):
        return BL["magnus_k"] * 0.5 * BL["air_rho"] * math.pi * BTM.BALL_R ** 2 * BTM.BALL_R

    @property
    def rr_force(self):
        return BL["mass"] * BL["roll_decel"] * 5.0 / 3.0


# ====================================================================== neutral tools (layer 3)
def mirror_joints(x):
    """Joint vectors (..., 29) under the court's mirror y -> -y (left and right swapped; roll and yaw joints
    negated)."""
    perm = torch.as_tensor(BTM.MIRROR_PERM, device=x.device)
    sign = torch.as_tensor(BTM.MIRROR_SIGN, dtype=x.dtype, device=x.device)
    return x[..., perm] * sign


def mirror_pose(pos=None, quat=None, vel=None, ang_vel=None, frame: str = "world"):
    """Positions, quaternions (wxyz), velocities and angular velocities under the court's mirror y -> -y (a
    reflection: an angular velocity in the world frame becomes (-wx, wy, -wz), and so does one in a body's own frame
    since the frame is mirrored with it). Returns the mirrored tensors in the order given (None stays None)."""
    out = []
    if pos is not None:
        out.append(pos * torch.tensor([1.0, -1.0, 1.0], device=pos.device, dtype=pos.dtype))
    if quat is not None:
        out.append(quat * torch.tensor([1.0, -1.0, 1.0, -1.0], device=quat.device, dtype=quat.dtype))
    if vel is not None:
        out.append(vel * torch.tensor([1.0, -1.0, 1.0], device=vel.device, dtype=vel.dtype))
    if ang_vel is not None:
        out.append(ang_vel * torch.tensor([-1.0, 1.0, -1.0], device=ang_vel.device, dtype=ang_vel.dtype))
    return out


class LayoutSampler:
    """Legal states of the court, uniform within the ranges given (no other distribution): every robot standing at the
    rest pose at (x, y) in x_range x y_range (default: inside the court's lines), at least min_sep from every other
    robot (the robots' bodies apart), facing yaw_range; the ball held in a closed hand of a robot of `holders` (hand
    left / right / either), or free at ball_pos ranges (inside the court, above the floor) with ball_vel ranges.

        S = LayoutSampler(tw, x_range=(-1.0, 9.0), y_range=(-7.0, 7.0), yaw_range=(-3.1416, 3.1416), min_sep=0.6)
        S.apply(env_ids)                                   # draw and place (holders=("A1",) or ball_pos=...)
    """

    def __init__(self, tw: BasketballTwin, x_range=None, y_range=None, yaw_range=(-math.pi, math.pi),
                 min_sep: float = 0.6, holders=None, hand: str = "either", ball_pos=None, ball_vel=None,
                 seed: int = 0):
        m = 0.3
        self.tw = tw
        self.x = x_range or (CT["base_x"] + m, CT["top_x"] - m)
        self.y = y_range or (-CT["half_w"] + m, CT["half_w"] - m)
        self.yaw, self.min_sep = yaw_range, float(min_sep)
        self.holders, self.hand = holders, hand
        self.ball_pos, self.ball_vel = ball_pos, ball_vel
        self.gen = torch.Generator(device=tw.dev)
        self.gen.manual_seed(int(seed))

    def _u(self, rng, shape):
        lo, hi = rng
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen, device=self.tw.dev)

    def sample(self, k: int) -> dict:
        """k layouts: x, y, yaw (k, R) by rejection (redrawn until every pair is min_sep apart, at most 200 rounds)."""
        R = self.tw.n_robots
        x, y = self._u(self.x, (k, R)), self._u(self.y, (k, R))
        for _ in range(200):
            d = torch.cdist(torch.stack([x, y], -1), torch.stack([x, y], -1))
            d = d + torch.eye(R, device=d.device) * 1e9
            bad = (d < self.min_sep).any(-1)
            if not bool(bad.any()):
                break
            x = torch.where(bad, self._u(self.x, (k, R)), x)
            y = torch.where(bad, self._u(self.y, (k, R)), y)
        else:
            raise RuntimeError("no legal layout found within the ranges (min_sep too large for the area?)")
        return dict(x=x, y=y, yaw=self._u(self.yaw, (k, R)))

    def apply(self, env_ids=None) -> dict:
        tw = self.tw
        ids = tw._ids(env_ids)
        L = self.sample(len(ids))
        tw.reset_referee(ids)
        tw.place_robots(ids, None, L["x"], L["y"], L["yaw"])
        if self.holders:
            hs = [tw.robots.index(h) for h in self.holders]
            pick = torch.as_tensor(hs, device=tw.dev)[torch.randint(len(hs), (len(ids),), generator=self.gen,
                                                                     device=tw.dev)]
            hand = torch.randint(2, (len(ids),), generator=self.gen, device=tw.dev) if self.hand == "either" else \
                torch.full((len(ids),), 0 if self.hand == "left" else 1, device=tw.dev)
            for r in set(pick.tolist()):
                for h in (0, 1):
                    sel = ids[(pick == r) & (hand == h)]
                    if len(sel):
                        tw.place_ball_in_hand(sel, r, ("left", "right")[h])
            for nm, v in (("possession", tw.team[pick]),):
                getattr(tw, nm)[ids] = v
        elif self.ball_pos is not None:
            p = torch.stack([self._u(r, (len(ids),)) for r in self.ball_pos], -1)
            v = None if self.ball_vel is None else torch.stack([self._u(r, (len(ids),)) for r in self.ball_vel], -1)
            tw.place_ball(ids, p, vel=v)
        return tw.state()


def throughput(tw: BasketballTwin, seconds: float = 5.0, rows=None) -> dict:
    """World steps per second x worlds holding rows (default: the rows in force)."""
    import time
    r = tw.row.view(tw.n_envs, tw.n_robots, tw.nj).clone() if rows is None else rows
    tw.step(r)
    if tw.dev.type == "cuda":
        torch.cuda.synchronize(tw.dev)
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        tw.step(r, n=5)
        n += 5
    if tw.dev.type == "cuda":
        torch.cuda.synchronize(tw.dev)
    dt = time.time() - t0
    return {"num_envs": tw.n_envs, "robots": tw.n_robots, "world_steps_per_s": n * tw.n_envs / dt,
            "robot_steps_per_s": n * tw.n_envs * tw.n_robots / dt, "sim_seconds_per_s": n * WORLD_DT * tw.n_envs / dt,
            "seconds": round(dt, 2)}


def bench(configs=(("A1",), ("A1", "B1"), None), envs=(256, 1024, 4096), seconds=8.0, warm_s=1.0,
          device="cuda:0") -> list:
    """Throughput on this GPU: the check-ball formation (or the robots given), every robot on rows near its placed
    pose (no balance: most robots fall within 1-2 s and lie), timed after warm_s simulated seconds; GPU memory the
    twin took."""
    import json
    out = []
    for cfg in configs:
        for n in envs:
            torch.cuda.empty_cache()
            free0 = torch.cuda.mem_get_info(device)[0]
            try:
                tw = BasketballTwin(cfg, num_envs=n, device=device)
                st = tw.reset(jitter=True)
                g = torch.Generator(device=tw.dev).manual_seed(0)
                rows = st["joint_pos"] + 0.05 * torch.randn(st["joint_pos"].shape, generator=g, device=tw.dev)
                tw.step(rows, n=int(round(warm_s / WORLD_DT)))
                torch.cuda.synchronize(tw.dev)
                used = (free0 - torch.cuda.mem_get_info(device)[0]) / 2 ** 30
                r = throughput(tw, seconds=seconds, rows=rows)
            except Exception as e:  # noqa: BLE001  (out of memory: the largest that fits is reported)
                out.append({"robots": cfg, "num_envs": n, "error": f"{type(e).__name__}: {e}"[:200]})
                print(json.dumps(out[-1]), flush=True)
                tw = st = rows = None
                torch.cuda.empty_cache()
                continue
            r.update(gpu=torch.cuda.get_device_name(tw.dev), gpu_mem_gb=round(used, 2),
                     fallen_frac=round(float(tw.fallen.float().mean()), 3), buffers=tw.overflow())
            out.append(r)
            print(json.dumps(r), flush=True)
            del tw, st, rows
    return out


__all__ = ["BasketballTwin", "LayoutSampler", "mirror_joints", "mirror_pose", "two_point", "in_court", "throughput",
           "bench", "RULES", "BTM", "RELEASE", "OUT", "VIOLATION", "HELD_BALL", "FOUL", "HOLD"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="the basketball twin's throughput on this GPU")
    ap.add_argument("--configs", default="A1;A1,B1;all", help="robot sets separated by ';' (all: the six)")
    ap.add_argument("--envs", default="256,1024,4096")
    ap.add_argument("--seconds", type=float, default=8.0)
    a = ap.parse_args()
    cf = [None if c == "all" else tuple(c.split(",")) for c in a.configs.split(";")]
    bench(cf, [int(x) for x in a.envs.split(",")], a.seconds)
