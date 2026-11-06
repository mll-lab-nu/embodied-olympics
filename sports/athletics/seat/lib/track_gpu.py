"""track_gpu: the athletics match on the GPU, batched with the official twin of your G1 (bodies/gpu/twin.py). An
optional Engineer tool: the robot-only twin is your robot on a flat floor; this one is the match's world, the track
(the 100 m or the 110 m hurdles) with its hurdles, the starter, the referee and the format's robots (one alone, two
in a duel), every number read from the simulator's own files (/opt/robot/track_twin.json, written from the
simulator's track, starter and referee code and the sport's declaration; the world model:
/opt/robot/lib/track_twin_model.py).

Run it with the kit's Python (/opt/train/bin/python):

    import sys; sys.path.insert(0, "/opt/robot/lib")
    import track_gpu as TG                          # torch first (the kit's import-order rule), then the twin
    tw = TG.TrackTwin(fmt="110mh", num_envs=4096)    # default the 100m; the match's lanes, track, hurdles and robots
    tw.place()                                      # every robot at its start (toes 2 cm behind the line)
    st = tw.step(rows)                              # rows (num_envs, robots, 29): one 10 ms control step of the
                                                    # robots, the hurdles and the referee
    st["status"], st["clock"], st["events"]         # the race per robot (MARKS / RUNNING / FINISHED / DQ / DNF), ...

The robots of a world are tw.robots: ("A",) for 100m / 110mh, ("A", "B") for the duels 100m-duel / 110mh-duel (both
in one world: their bodies touch as in the match; in the composed model the duel's names are prefixed "A_" / "B_").
Every per-robot tensor has the robots on its second axis, in this order; rows, kp, kd, qd and tau take
(num_envs, robots, 29) or (num_envs, robots * 29). A robot whose rows are NaN keeps what it has (its plan, or the
stand before its first rows), so a duel's other robot can be left standing, or driven by the caller.

What runs as in the match (track.World: advance, _contacts, _finish_line, _referee, _hurdles), per world:
  * the world: the robots (all 29 joints under the match's execution chain, seat/g1_chain.json, once per robot) on
    the match's floor, the track surface and lane lines, the start and finish lines (drawn only, as in the match), and
    the hurdles of the format's lanes (110 m hurdles: ten at 13.72 m + 9.14 m steps, 0.08 m high) as the match's hinged
    bodies: the same bar, uprights, feet and counterweights, the hinge at the feet's front ends with its limits,
    damping and armature, the knock-over force at the bar's top centre (rules()["hurdle"]["toppling_force"], 17.41 N),
    contacts with the robots only;
  * before a robot's first rows, the match's stand: every joint group (legs, waist, arms) that has had no finite rows
    since the place holds the placed pose on the stand gains, the legs carrying the weight (the arbiter's support
    torques), the waist and arms with gravity compensation (track.hold_legs and the arbiter's hold);
  * the starter: "on your marks" at the place, "set" 2.0 s later, the gun a seeded 1.2-2.2 s after "set" (in whole
    control steps, as plugin.py draws it); place(gun="now") fires it at the next step (the practice world's /set);
  * the referee every control step, for each robot, from the twin's own state, in the match's order: a start movement
    after "set" (the pelvis 0.05 m from its place at "set", or a toe on the start line) earlier than 0.100 s after the
    gun is a false start (TR 16.8); the pelvis more than half a lane from the lane's centre line (TR 17.3.1); down
    (pelvis below 0.40 m) for 10 s does not finish; at the next standing hurdle a leg beside it below its top
    (TR 22.6.1), else the pelvis past it clears it; a hurdle of its lane tilted beyond 45 degrees is down (knocking
    hurdles over is allowed); the time limit; and every physics step (1 ms): a forearm or hand touching a hurdle
    (TR 22.6.2), the robot touching another lane's hurdle (TR 22.6.3), the finish: the torso's front (the leading point
    of the torso's collision mesh, the match's hull points) reaching the finish line, the time interpolated inside the
    physics step and rounded to 0.001 s, from the gun.

Rule events as data (each control step; cleared at the start of step()):
  ev (N, robots, len(EVENTS)) bool: the events raised in this step, the match's names: set, gun (on every robot of the
    world), reaction, disqualified, down, up, dnf, hurdle_passed, hurdle_down, finish; ev_hurdle (N, robots) the
    hurdle (1-based) of this step's hurdle_passed / hurdle_down; reason (N, robots) the rule of a disqualification or
    did-not-finish (REASONS: TR16.8, TR17.3.1, TR22.6.1, TR22.6.2, TR22.6.3, down, time limit, withdrew);
  status (N, robots) MARKS / RUNNING / FINISHED / DQ / DNF, time (N, robots) the finish time (s, nan before),
    reaction_s, cleared (hurdles passed), knocked (N, robots, H: its lane's hurdles down), progress (metres: the
    torso's front, the match's progress of a robot that does not finish), lane; clock() (N,: s since the gun, nan
    before), phase() (N,: MARKS_PHASE / SET_PHASE / RUNNING_PHASE: on your marks, set, running);
  log=True keeps every event as the match's World.events entries ({"ev", "k" (control steps since the place), "t",
    "world", "robot", ...}) in tw.log (one host transfer per step with an event).

Placement and reset (place(ids, lanes, x, gun, q)): every robot of worlds ids standing (the chain's rest pose or q,
the stand height) in its lane facing the finish; lanes: one lane per robot (default the world's now; the format's at
construction: A in lane 4, B in lane 5; [5, 4] swaps them, as race 2 of a duel); x None: the start (the toes 2 cm
behind the start line, as the match places them); x a number (or one per robot): the pelvis x metres from the start
line, the hurdles behind it counted as passed (the practice world's /set); every hurdle up; the race state of the
start ("on your marks" now, "set" and the gun to come; gun = "now", a hold in seconds from "set", or None: seeded).
reset(ids) is place(ids).

Cross-world state transfer: snapshot(ids) is a world's race (each robot, its lane's hurdles, the chain's rows and
gains, its race state, the starter's steps counted from now); load(ids, snap, lanes=None, at_step=None) puts it into
worlds ids (in other lanes: each robot shifted across, its hurdles into its new lane's), now or at the beginning of
their control step at_step. track_twin_model.match_snapshot(world, sides) takes the same from a match world (the
simulator's track.World), so a state of a match step runs on in the twin.

What is not the match (the parity with the match world is in your task's instructions):
  * float32 MuJoCo Warp instead of float64 MuJoCo C: single trajectories drift apart after impacts (a foot strike, a
    hurdle hit), their statistics agree; the referee reads the same quantities and agrees exactly on the same states;
  * no camera and no observation delay (the camera's 20 ms is the observation's, not the twin's), no withdraw
    command, no race series (the caller places the next race).
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, "/opt/robot/lib", os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))):
    # the seat: track_twin_model.py next to this file, bodies.gpu in /opt/robot/lib; a checkout: the repository root
    if (os.path.isfile(os.path.join(_p, "track_twin_model.py")) or os.path.isdir(os.path.join(_p, "bodies", "gpu"))) \
            and _p not in sys.path:
        sys.path.append(_p)

from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import track_twin_model as TM  # noqa: E402

MARKS, RUNNING, FINISHED, DQ, DNF = range(5)
STATUS = TM.STATUS                                   # ("marks", "running", "finished", "dq", "dnf")
MARKS_PHASE, SET_PHASE, RUNNING_PHASE = range(3)
EVENTS = ("set", "gun", "reaction", "disqualified", "down", "up", "dnf", "hurdle_passed", "hurdle_down", "finish")
E = {k: i for i, k in enumerate(EVENTS)}
WORLD_EVENTS = ("set", "gun")                        # the starter's: one per world (on every robot of it in ev)
REASONS = ("", "TR16.8", "TR17.3.1", "TR22.6.1", "TR22.6.2", "TR22.6.3", "down", "time limit", "withdrew")
RS = {k: i for i, k in enumerate(REASONS)}
NJ = 29                                              # the G1's joints per robot (Unitree's order)


class TrackTwin(T.GpuTwin):
    """GpuTwin with the match's track, hurdles, starter, referee and robots (module docstring). fmt: the match format
    (default 100m; 110mh; the duels 100m-duel / 110mh-duel with two robots; rules()["formats"]); lanes: the lanes with
    hurdle bodies (default the format's); model / chain: the robot-only twin's files (default the seat's); seed: the
    starter's gun holds (and the chain's sensing); log: keep every event in tw.log."""

    def __init__(self, fmt: str = "100m", num_envs: int = 1024, device: str = "cuda:0", model: str | None = None,
                 chain: str | None = None, lanes=None, seed: int = 0, log: bool = False, **kw):
        self._ready = False
        R = self.R = TM.rules()
        f = TM.fmt_of(fmt, R)
        self.fmt, self.event_name = fmt, f["event"]
        self.robots = TM.robot_names(fmt, R)
        RB = self.n_robots = len(self.robots)
        self.lanes = tuple(int(n) for n in (f["lanes"] if lanes is None else lanes))
        if any(n not in self.lanes for n in f["lanes"]):
            raise ValueError(f"lanes {self.lanes} must hold the format's lanes {f['lanes']}")
        ev = self.ev_decl = R["events"][self.event_name]
        xml = TM.compose(fmt, model=model, lanes=self.lanes, R=R)
        super().__init__(xml, TM.chain_of(fmt, chain, R), num_envs=num_envs, device=device, prefix="", seed=seed, **kw)
        m, dev, N = self.m, self.dev, self.n_envs
        if abs(self.c.control_dt - R["control_dt"]) > 1e-12 or abs(self.c.physics_dt - R["physics_dt"]) > 1e-12:
            raise ValueError("the chain's steps are not the match's")
        if self.c.n != RB * NJ:
            raise ValueError(f"the chain has {self.c.n} joints, not {RB} x {NJ}")
        self.C, self.P = float(R["control_dt"]), float(R["physics_dt"])
        self.dist = float(ev["distance"])
        self.limit_s = float(ev["limit_s"])
        self.hx = torch.as_tensor(ev["hurdles"], dtype=torch.float32, device=dev)
        self.H = len(ev["hurdles"])
        rf, hd, tr, rb = R["referee"], R["hurdle"], R["track"], R["robot"]
        self.set_steps = int(round(rf["set_at_s"] / self.C))
        self.gun_hold = tuple(rf["gun_hold_s"])
        self.react_min, self.move_m = float(rf["reaction_min_s"]), float(rf["start_move_m"])
        self.fall_z, self.down_s = float(rf["fall_z"]), float(rf["down_limit_s"])
        self.lane_half = float(tr["lane_w"]) / 2
        self.start_w = float(tr["start_w"])
        self.bar_half_w, self.bar_d = float(hd["bar"]["width"]) / 2, float(hd["bar"]["depth"])
        self.h_top, self.beside = float(hd["height"]), float(hd["beside_m"])
        self.down_rad = math.radians(float(hd["down_deg"]))
        self.start_x, self.stand_z = float(rb["start_x"]), float(rb["stand_z"])
        self.lane_y = {n: TM.lane_y(n, R) for n in range(1, int(tr["n_lanes"]) + 1)}
        L = torch.long
        pre = self.prefixes = [TM.robot_prefix(fmt, r, R) for r in self.robots]
        gid = lambda p, nm: m.geom(p + nm).id  # noqa: E731
        # per robot: its root, joints and the geoms the rules read
        rq, rv = [], []
        for p in pre:
            j = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                     and m.body(int(m.jnt_bodyid[j])).name == p + rb["stand"]["base_body"])
            rq.append(int(m.jnt_qposadr[j]) + torch.arange(7))
            rv.append(int(m.jnt_dofadr[j]) + torch.arange(6))
        self.r_q7, self.r_v6 = torch.stack(rq).to(dev), torch.stack(rv).to(dev)          # (robots, 7), (robots, 6)
        self.r_jq, self.r_jv = self.jq.view(RB, NJ), self.jv.view(RB, NJ)
        self.torso_g = torch.as_tensor([gid(p, rb["torso_geom"]) for p in pre], dtype=L, device=dev)
        self.torso_pts = torch.as_tensor(rb["torso_points"], dtype=torch.float32, device=dev)   # (K, 3), geom frame
        self.toe_g = torch.as_tensor([[gid(p, g) for g in rb["toe_geoms"]] for p in pre], dtype=L, device=dev)
        self.toe_r = torch.as_tensor(m.geom_size[self.toe_g.cpu().numpy(), 0], dtype=torch.float32, device=dev)
        self.leg_g = torch.as_tensor([[gid(p, g) for g in rb["leg_geoms"]] for p in pre], dtype=L, device=dev)
        is_arm = np.zeros(m.ngeom, bool)
        g_rob = np.full(m.ngeom, -1, np.int64)
        for i, p in enumerate(pre):
            is_arm[[gid(p, g) for g in rb["arm_geoms"]]] = True
            g_rob[[gid(p, g) for g in rb["robot_geoms"]]] = i
        h_lane = np.full(m.ngeom, -1, np.int64)
        hq, hv = [], []
        for n in self.lanes:
            q_, v_ = [], []
            for i in range(self.H):
                b = m.body(TM.hurdle_name(n, i)).id
                h_lane[np.flatnonzero(m.geom_bodyid == b)] = n
                j = m.joint(TM.hurdle_name(n, i)).id
                q_.append(int(m.jnt_qposadr[j]))
                v_.append(int(m.jnt_dofadr[j]))
            hq.append(q_)
            hv.append(v_)
        self.g_arm = torch.as_tensor(is_arm, device=dev)
        self.g_rob = torch.as_tensor(g_rob, device=dev)
        self.g_hlane = torch.as_tensor(h_lane, device=dev)
        self.hq = torch.as_tensor(hq, dtype=L, device=dev).reshape(len(self.lanes), self.H)
        self.hv = torch.as_tensor(hv, dtype=L, device=dev).reshape(len(self.lanes), self.H)
        # the match's stand before a group's first rows (rules()["robot"]["stand"]: track.hold_legs, the arbiter's
        # hold), per robot; the columns of the chain are robot-major (A's 29 joints, then B's)
        sd = rb["stand"]
        tt = lambda a, dt=torch.float32: torch.as_tensor(np.tile(np.asarray(a), RB), dtype=dt, device=dev)  # noqa
        self.stand_kp, self.stand_kd = tt(sd["kp"]), tt(sd["kd"])
        self.stand_bias, self.stand_ff = tt(sd["bias"], torch.bool), tt(sd["support_ff"], torch.bool)
        self.group_names = tuple(rb["groups"])
        col = np.zeros(NJ, np.int64)
        for gi, g in enumerate(self.group_names):
            col[rb["groups"][g]] = gi
        self.col_group = torch.as_tensor(np.tile(col, RB), device=dev)
        self.col_robot = torch.as_tensor(np.repeat(np.arange(RB), NJ), device=dev)
        legs29 = np.asarray(sd["support_ff"], bool)
        self.support = []                              # per robot: base body, weight, the two feet, the legs' dofs
        for i, p in enumerate(pre):
            base = m.body(p + sd["base_body"]).id
            feet = []
            for side in ("left", "right"):
                sid = m.site(p + sd["foot_sites"][side]).id
                b, chain_b = int(m.site_bodyid[sid]), set()
                bb = b
                while bb > 0:
                    chain_b.add(bb)
                    bb = int(m.body_parentid[bb])
                mask = torch.as_tensor([int(m.dof_bodyid[j]) in chain_b for j in range(m.nv)], device=dev)
                feet.append((sid, mask, int(m.body_rootid[b])))
            self.support.append((base, float(m.body_subtreemass[base]) * 9.81, feet,
                                 self.r_jv[i][torch.as_tensor(legs29, device=dev)]))
        self.standing = torch.zeros(N, RB, len(self.group_names), dtype=torch.bool, device=dev)
        self.hold_tgt = self.rest.repeat(N, 1)
        self._plan_kp, self._plan_kd = self.kp0.repeat(N, 1), self.kd0.repeat(N, 1)
        self.grav = torch.zeros(N, self.c.n, dtype=torch.bool, device=dev)    # per world (the stand's bias)
        self.any_grav = True
        t = wp.to_torch
        d = self.wd
        self.cdof, self.subtree_com = t(d.cdof), t(d.subtree_com)
        self.geom_xpos, self.geom_xmat = t(d.geom_xpos), t(d.geom_xmat)
        self.xfrc_applied = t(d.xfrc_applied)
        self.con_geom, self.con_world, self.nacon = t(d.contact.geom), t(d.contact.worldid), t(d.nacon)
        self.race_gen = torch.Generator(device="cpu")
        self.race_gen.manual_seed(int(seed) + 7919)
        f32, f64 = torch.float32, torch.float64
        zw = lambda v=0: torch.full((N,), v, dtype=L, device=dev)  # noqa: E731
        zr = lambda v=0, dt=L: torch.full((N, RB), v, dtype=dt, device=dev)  # noqa: E731
        self.race_k0, self.set_k, self.gun_k = zw(), zw(), zw()
        self.lane = torch.as_tensor(f["lanes"], dtype=L, device=dev).repeat(N, 1)
        self.y0 = torch.as_tensor([self.lane_y[n] for n in f["lanes"]], dtype=f32, device=dev).repeat(N, 1)
        self.status, self.reason = zr(MARKS), zr(0)
        self.set_xy = torch.zeros(N, RB, 2, dtype=f32, device=dev)
        self.has_set = zr(False, torch.bool)
        self.start_move, self.down_since, self.finish_k = zr(-1), zr(-1), zr(-1)
        self.cleared = zr()
        self.knocked = torch.zeros(N, RB, self.H, dtype=torch.bool, device=dev)
        self.progress, self.front = zr(0.0, f32), zr(0.0, f32)
        self.time, self.reaction_s = zr(float("nan"), f64), zr(float("nan"), f64)
        self.ev = torch.zeros(N, RB, len(EVENTS), dtype=torch.bool, device=dev)
        self.ev_hurdle = zr()
        self._pend = torch.zeros(N, dtype=torch.bool, device=dev)
        self._pend_k = zw()
        self._pend_snap = [None] * N
        self.log_on = bool(log)
        self.log: list[dict] = []
        self._sub_i = 0
        self._ready = True
        self.place()

    # ------------------------------------------------------------------ helpers
    def _ids(self, ids):
        return torch.arange(self.n_envs, device=self.dev) if ids is None else \
            torch.as_tensor(ids, device=self.dev).long().reshape(-1)

    def _cols(self, x):
        """(N, robots, 29) -> (N, robots * 29); anything else as it is."""
        if x is None:
            return None
        x = torch.as_tensor(x, dtype=torch.float32, device=self.dev)
        if x.dim() >= 2 and tuple(x.shape[-2:]) == (self.n_robots, NJ):
            x = x.reshape(*x.shape[:-2], self.n_robots * NJ)
        return x

    def _forward(self, ids):
        """mjw.forward after worlds ids were set (it runs in every world, as GpuTwin.reset's: the other worlds' next
        step then starts from kinematics computed at their present state instead of their last physics step's, a
        difference of the order of 1e-7 m in the stand's support torques)."""
        with wp.ScopedDevice(self.wp_device):
            mjw.forward(self.wm, self.wd)

    def _per_robot(self, v, k, *tail):
        """A value for every robot of k worlds: one, one per robot, or one per robot of each world -> (k, robots,
        *tail)."""
        RB = self.n_robots
        t = torch.as_tensor(v, dtype=torch.float32, device=self.dev)
        n = int(np.prod(tail)) if tail else 1
        if t.numel() == n:
            return t.reshape(1, 1, *tail).expand(k, RB, *tail).clone()
        if t.numel() == RB * n:
            return t.reshape(1, RB, *tail).expand(k, RB, *tail).clone()
        return t.reshape(k, RB, *tail).clone()

    def lane_index(self, lane):
        """Index of each lane in self.lanes (the hurdle tables' rows)."""
        lanes = torch.as_tensor(self.lanes, device=self.dev)
        return (torch.as_tensor(lane, device=self.dev)[..., None] == lanes).long().argmax(-1)

    def own_hurdle_q(self) -> torch.Tensor:
        """(N, robots, H) the angles of each robot's own lane's hurdles (rad; 0 standing, pi / 2 flat)."""
        N, RB = self.n_envs, self.n_robots
        if self.H == 0:
            return torch.zeros(N, RB, 0, device=self.dev)
        idx = self.hq[self.lane_index(self.lane)]                              # (N, robots, H)
        return torch.gather(self.qpos, 1, idx.reshape(N, -1)).reshape(N, RB, self.H).float()

    def root(self) -> torch.Tensor:
        """(N, robots, 7) each robot's root: position, quaternion (wxyz)."""
        return self.qpos[:, self.r_q7]

    def torso_front(self) -> torch.Tensor:
        """(N, robots) the torso's leading x: the max over the torso collision mesh's hull points
        (track.World.torso_front)."""
        N, RB = self.n_envs, self.n_robots
        R = self.geom_xmat[:, self.torso_g].reshape(N, RB, 3, 3).float()
        return self.geom_xpos[:, self.torso_g, 0].float() + \
            torch.einsum("kj,nrj->nrk", self.torso_pts, R[:, :, 0, :]).max(-1).values

    def toes(self) -> torch.Tensor:
        """(N, robots) the front of the toes' contact spheres (track.World.toes)."""
        return (self.geom_xpos[:, self.toe_g, 0].float() + self.toe_r).max(-1).values

    def clock(self) -> torch.Tensor:
        """(N,) seconds since the gun (nan before)."""
        c = (self.k - self.gun_k).double() * self.C
        return torch.where(self.k >= self.gun_k, c, torch.full_like(c, float("nan")))

    def phase(self) -> torch.Tensor:
        return torch.where(self.k < self.set_k, MARKS_PHASE, torch.where(self.k < self.gun_k, SET_PHASE, RUNNING_PHASE))

    def _event(self, mask, kind, k=None, **extra):
        """mask (N,) for the starter's events, (N, robots) for a robot's."""
        world = mask.dim() == 1
        self.ev[:, :, E[kind]] |= mask[:, None] if world else mask
        if self.log_on and bool(mask.any()):
            kk = self.k if k is None else k
            for w, *r in mask.nonzero().tolist():
                e = {"ev": kind, "world": w, "k": int(kk[w] - self.race_k0[w]),
                     "t": round(float(kk[w] - self.race_k0[w]) * self.C, 3)}
                if not world:
                    e["robot"] = self.robots[r[0]]
                for key, v in extra.items():
                    e[key] = (v[w] if world else v[w, r[0]]).item() if torch.is_tensor(v) else v
                self.log.append(e)

    def _stop(self, mask, status, reason, k=None):
        """disqualify / did not finish (track.World.disqualify: a finished, disqualified or retired robot stays so)."""
        mask = mask & ((self.status == MARKS) | (self.status == RUNNING))
        self.status = torch.where(mask, torch.full_like(self.status, status), self.status)
        self.reason = torch.where(mask, torch.full_like(self.reason, RS[reason]), self.reason)
        self._event(mask, "disqualified" if status == DQ else "dnf", k=k, rule=reason)
        return mask

    # ------------------------------------------------------------------ placement
    def reset(self, env_ids=None, **kw) -> dict:
        if not getattr(self, "_ready", False) or kw:
            return super().reset(env_ids=env_ids, **kw)
        return self.place(env_ids)

    def place(self, ids=None, lanes=None, x=None, gun=None, q=None) -> dict:
        """Worlds ids (default all) placed for a race (module docstring): lanes (one per robot; default the world's),
        x (None: the start; else the pelvis x from the start line, one or one per robot), gun (None: a seeded hold
        after 'set'; a hold in s; "now": the gun at the next control step, the robots exempt from the start rule), q
        (joint angles, (29,) or one row per robot; default the rest pose)."""
        dev, RB = self.dev, self.n_robots
        ids = self._ids(ids)
        k = len(ids)
        if k == 0:
            return self.state()
        ln = self.lane[ids].clone() if lanes is None else \
            torch.as_tensor(lanes, device=dev).long().reshape(-1, RB).expand(k, RB).clone()
        bad = set(ln.unique().tolist()) - set(self.lanes)
        if bad:
            raise ValueError(f"lanes {sorted(bad)} have no hurdles in this twin (lanes {self.lanes})")
        if RB > 1 and bool((ln[:, :, None] == ln[:, None, :]).sum((1, 2)).gt(RB).any()):
            raise ValueError("two robots in one lane")
        y = torch.as_tensor([[self.lane_y[int(n)] for n in row] for row in ln.tolist()], dtype=torch.float32,
                            device=dev)
        xs = self._per_robot(self.start_x if x is None else x, k)               # (k, robots)
        qf = None if q is None else self._per_robot(q, k, NJ).reshape(k, RB * NJ)
        super().reset(env_ids=ids, q=qf)                # every hurdle of these worlds up (qpos0), at rest
        with self._in():
            pose = torch.zeros(k, RB, 7, dtype=self.qpos.dtype, device=dev)
            pose[..., 0], pose[..., 1], pose[..., 2], pose[..., 3] = xs.double(), y.double(), self.stand_z, 1.0
            qp = self.qpos[ids]
            qp[:, self.r_q7] = pose
            self.qpos[ids] = qp
            self._forward(ids)
            self.xfrc_applied[ids] = 0.0
            self.standing[ids] = True                  # every group on the stand until its first rows
            self.hold_tgt[ids] = self.qpos[ids][:, self.jq].float()
            self._plan_kp[ids], self._plan_kd[ids] = self.kp0, self.kd0
            self.lane[ids], self.y0[ids] = ln, y
            k0 = self.k[ids]
            self.race_k0[ids] = k0
            if gun == "now":
                self.set_k[ids], self.gun_k[ids] = k0, k0 + 1
            else:
                if gun is None:
                    lo, hi = self.gun_hold
                    u = lo + (hi - lo) * torch.rand(k, generator=self.race_gen, dtype=torch.float64)
                    hold = torch.as_tensor([TM.gun_hold_steps(float(v), self.R) for v in u], device=dev)
                else:
                    hold = torch.full((k,), TM.gun_hold_steps(float(gun), self.R), device=dev)
                self.set_k[ids] = k0 + self.set_steps
                self.gun_k[ids] = k0 + self.set_steps + hold
            self.status[ids], self.reason[ids] = MARKS, 0
            self.has_set[ids] = gun == "now"
            self.set_xy[ids] = torch.stack([xs, y], -1)
            self.start_move[ids] = k0[:, None].expand(k, RB) if gun == "now" else -1
            self.down_since[ids], self.finish_k[ids] = -1, -1
            self.cleared[ids] = (xs[..., None] > self.hx + self.bar_d).sum(-1) if self.H else 0
            self.knocked[ids] = False
            self.time[ids] = float("nan")
            self.reaction_s[ids] = float("nan")
            self.ev[ids] = False
            self.ev_hurdle[ids] = 0
            self._pend[ids] = False
            f = self.torso_front()
            self.front[ids] = f[ids]
            self.progress[ids] = torch.clamp(f[ids], 0.0, self.dist) if x is not None else 0.0
        self._out()
        return self.state()

    # ------------------------------------------------------------------ cross-world state transfer
    def snapshot(self, ids) -> list[dict]:
        """Each world's race (module docstring), its steps counted from now: the form of load()."""
        out = []
        hq = self.own_hurdle_q()
        for w in self._ids(ids).tolist():
            k = int(self.k[w])
            rel = lambda v: None if int(v) < 0 else int(v) - k  # noqa: E731
            robots = []
            for i in range(self.n_robots):
                li = int(self.lane_index(self.lane[w, i]))
                c = slice(i * NJ, (i + 1) * NJ)
                robots.append({
                    "lane": int(self.lane[w, i]),
                    "root_qpos": self.qpos[w, self.r_q7[i]].double().tolist(),
                    "root_qvel": self.qvel[w, self.r_v6[i]].double().tolist(),
                    "joint_q": self.qpos[w, self.r_jq[i]].double().tolist(),
                    "joint_qd": self.qvel[w, self.r_jv[i]].double().tolist(),
                    "hurdle_q": hq[w, i].double().tolist(),
                    "hurdle_qd": self.qvel[w, self.hv[li]].double().tolist() if self.H else [],
                    "row": self.row[w, c].double().tolist(), "kp": self._plan_kp[w, c].double().tolist(),
                    "kd": self._plan_kd[w, c].double().tolist(),
                    "standing": self.standing[w, i].tolist(), "hold": self.hold_tgt[w, c].double().tolist(),
                    "race": {"status": int(self.status[w, i]), "reason": REASONS[int(self.reason[w, i])],
                             "set_xy": self.set_xy[w, i].double().tolist() if bool(self.has_set[w, i]) else None,
                             "start_move": rel(self.start_move[w, i]), "down_since": rel(self.down_since[w, i]),
                             "cleared": int(self.cleared[w, i]),
                             "knocked": self.knocked[w, i].nonzero().flatten().tolist(),
                             "progress": float(self.progress[w, i]), "front": float(self.front[w, i]),
                             "time": None if math.isnan(float(self.time[w, i])) else float(self.time[w, i]),
                             "finish_k": rel(self.finish_k[w, i])}})
            out.append({"robots": robots,
                        "race": {"race_k0": int(self.race_k0[w]) - k, "set_k": int(self.set_k[w]) - k,
                                 "gun_k": int(self.gun_k[w]) - k},
                        "twin": {"qpos": self.qpos[w].clone(), "qvel": self.qvel[w].clone(),
                                 "qacc_warmstart": self.qacc_warmstart[w].clone(), "qd_row": self.qd_row[w].clone(),
                                 "ff_row": self.ff_row[w].clone(), "tau": self.tau[w].clone(),
                                 "ring": self.ring[:, w].clone(), "lanes": self.lanes, "fmt": self.fmt}})
        return out

    def load(self, ids, snap, lanes=None, at_step=None):
        """Worlds ids take the race snap (one dict, or one per world: snapshot() or
        track_twin_model.match_snapshot(); as many robots as this twin's): in its lanes or `lanes` (one per robot;
        each robot shifted across, its hurdles into its new lane's), now or at the beginning of control step at_step
        of those worlds (an int or one per world)."""
        ids = self._ids(ids)
        snaps = snap if isinstance(snap, (list, tuple)) else [snap] * len(ids)
        for s in snaps:
            if len(s["robots"]) != self.n_robots:
                raise ValueError(f"the snapshot has {len(s['robots'])} robots, this twin {self.n_robots}")
        if at_step is not None:
            ks = torch.as_tensor(at_step, device=self.dev).long().expand(len(ids))
            for w, s, kk in zip(ids.tolist(), snaps, ks.tolist()):
                self._pend[w], self._pend_k[w] = True, kk
                self._pend_snap[w] = (s, lanes)
            return
        with self._in():
            for w, s in zip(ids.tolist(), snaps):
                self._load_one(w, s, lanes)
            self._forward(ids)
        self._out()

    def _load_one(self, w, s, lanes):
        dev, f64, f32 = self.dev, self.qpos.dtype, torch.float32
        src = [int(r["lane"]) for r in s["robots"]]
        dst = src if lanes is None else [int(n) for n in lanes]
        for n in dst:
            if n not in self.lanes:
                raise ValueError(f"lane {n} has no hurdles in this twin (lanes {self.lanes})")
        tw = s.get("twin")
        same = tw is not None and tuple(tw["lanes"]) == self.lanes and tw.get("fmt") == self.fmt and dst == src
        if same:                                       # a world of a twin like this one: everything as it was
            self.qpos[w], self.qvel[w] = tw["qpos"], tw["qvel"]
            self.qacc_warmstart[w] = tw["qacc_warmstart"]
            self.qd_row[w], self.ff_row[w], self.tau[w] = tw["qd_row"], tw["ff_row"], tw["tau"]
            self.ring[:, w] = tw["ring"]
        else:                                          # every hurdle up, then each robot's lane's from the snapshot
            self.qpos[w] = self.qpos0
            self.qvel[w] = 0.0
            self.qacc_warmstart[w] = 0.0
            self.qd_row[w], self.ff_row[w], self.tau[w] = 0.0, 0.0, 0.0
        k = int(self.k[w])
        ab = lambda v: -1 if v is None else k + int(v)  # noqa: E731
        for i, (r, a, b) in enumerate(zip(s["robots"], src, dst)):
            c = slice(i * NJ, (i + 1) * NJ)
            dy = self.lane_y[b] - self.lane_y[a]
            rq = torch.as_tensor(r["root_qpos"], dtype=f64, device=dev)
            rq[1] += dy
            self.qpos[w, self.r_q7[i]] = rq
            self.qvel[w, self.r_v6[i]] = torch.as_tensor(r["root_qvel"], dtype=f64, device=dev)
            self.qpos[w, self.r_jq[i]] = torch.as_tensor(r["joint_q"], dtype=f64, device=dev)
            self.qvel[w, self.r_jv[i]] = torch.as_tensor(r["joint_qd"], dtype=f64, device=dev)
            if self.H:
                li = int(self.lane_index(b))
                self.qpos[w, self.hq[li]] = torch.as_tensor(r["hurdle_q"], dtype=f64, device=dev)
                self.qvel[w, self.hv[li]] = torch.as_tensor(r["hurdle_qd"], dtype=f64, device=dev)
            self.row[w, c] = torch.as_tensor(r["row"], dtype=f32, device=dev)
            self.standing[w, i] = torch.as_tensor(r["standing"], dtype=torch.bool, device=dev)
            self.hold_tgt[w, c] = torch.as_tensor(r["hold"], dtype=f32, device=dev)
            sc = self.standing[w, i][self.col_group[c]]        # a held group's plan gains: the defaults
            self._plan_kp[w, c] = torch.where(sc, self.kp0[c], torch.as_tensor(r["kp"], dtype=f32, device=dev))
            self._plan_kd[w, c] = torch.where(sc, self.kd0[c], torch.as_tensor(r["kd"], dtype=f32, device=dev))
            self.kp_row[w, c] = torch.where(sc, self.stand_kp[c], self._plan_kp[w, c])
            self.kd_row[w, c] = torch.where(sc, self.stand_kd[c], self._plan_kd[w, c])
            q = r["race"]
            self.lane[w, i], self.y0[w, i] = b, self.lane_y[b]
            self.status[w, i], self.reason[w, i] = int(q["status"]), RS.get(q["reason"] or "", 0)
            self.has_set[w, i] = q["set_xy"] is not None
            if q["set_xy"] is not None:
                self.set_xy[w, i] = torch.as_tensor([q["set_xy"][0], q["set_xy"][1] + dy], dtype=f32, device=dev)
            self.start_move[w, i], self.down_since[w, i] = ab(q["start_move"]), ab(q["down_since"])
            self.finish_k[w, i] = ab(q["finish_k"])
            self.cleared[w, i] = int(q["cleared"])
            self.knocked[w, i] = False
            for h in q["knocked"]:
                self.knocked[w, i, int(h)] = True
            self.progress[w, i], self.front[w, i] = float(q["progress"]), float(q["front"])
            self.time[w, i] = float("nan") if q["time"] is None else float(q["time"])
        if not same:
            self.ring[:, w] = self._pack()[w]
        self.held_until[w] = self.k[w]
        self.xfrc_applied[w] = 0.0
        q = s["race"]
        self.race_k0[w], self.set_k[w], self.gun_k[w] = k + int(q["race_k0"]), k + int(q["set_k"]), k + int(q["gun_k"])
        self.ev[w] = False
        self.ev_hurdle[w] = 0

    # ------------------------------------------------------------------ one control step
    def step(self, rows, n: int = 1, qd=None, tau=None, kp=None, kd=None) -> dict:
        """n control steps with the same rows ((N, robots, 29) or (N, robots * 29); NaN entries keep the rows in
        force, a group without finite rows since the place stays on the stand); returns the state."""
        rows, qd, tau, kp, kd = (self._cols(a) for a in (rows, qd, tau, kp, kd))
        for _ in range(int(n)):
            if bool(self._pend.any()):
                due = self._pend & (self._pend_k <= self.k)
                if bool(due.any()):
                    with self._in():
                        for w in due.nonzero().flatten().tolist():
                            s, ln = self._pend_snap[w]
                            self._load_one(w, s, ln)
                            self._pend[w] = False
                            self._pend_snap[w] = None
                        self._forward(due.nonzero().flatten())
                    self._out()
            self.ev.zero_()
            self.ev_hurdle.zero_()
            self._sub_i = 0
            with self._in():                           # a group's finite rows end its stand (its first rows)
                r = rows if rows.dim() > 1 else rows.expand(self.n_envs, -1)
                r = self._full(r, torch.full_like(self.row, float("nan")))
                fin = torch.isfinite(r)
                for i in range(self.n_robots):
                    for gi in range(len(self.group_names)):
                        cols = (self.col_robot == i) & (self.col_group == gi)
                        self.standing[:, i, gi] &= ~fin[:, cols].all(-1)
            self._out()
            super().step(rows, n=1, qd=qd, tau=tau, kp=kp, kd=kd)
            with self._in():
                self._referee()
            self._out()
        return self.state()

    def limit(self, rows, qd=None, tau=None, kp=None, kd=None):
        """GpuTwin.limit (the row limiter: non-finite entries keep the row in force), then the stand of the groups that
        have had no rows since the place: the match's hold (targets the placed pose, the stand gains, the legs' weight
        support computed at the step's start, the waist's and arms' gravity compensation every physics step)."""
        if not getattr(self, "_ready", False):
            return super().limit(rows, qd, tau, kp, kd)
        self.kp_row, self.kd_row = self._plan_kp, self._plan_kd          # the plan gains in force
        super().limit(rows, qd, tau, kp, kd)
        self._plan_kp, self._plan_kd = self.kp_row.clone(), self.kd_row.clone()
        sc = self.standing[:, self.col_robot, self.col_group]            # (N, columns) on the stand
        self.row = torch.where(sc, self.hold_tgt, self.row)
        self.kp_row = torch.where(sc, self.stand_kp, self.kp_row)
        self.kd_row = torch.where(sc, self.stand_kd, self.kd_row)
        self.qd_row = torch.where(sc, torch.zeros_like(self.qd_row), self.qd_row)
        ff = torch.zeros_like(self.ff_row)
        ff[:, self.stand_ff] = self._support_ff()
        self.ff_row = torch.where(sc, torch.where(self.stand_ff, ff, torch.zeros_like(ff)), self.ff_row)
        self.grav = sc & self.stand_bias

    def _support_ff(self) -> torch.Tensor:
        """Arbiter._support_ff on tensors, per robot: the legs' torques that carry the weight on both feet, shared by
        where the centre of mass is between them: the bias forces minus J' F at the two foot sites (N, robots x
        legs)."""
        out = []
        cd = self.cdof.float()
        for base, weight, ((sl, ml, rl), (sr, mr, rr)), legs_v in self.support:
            com = self.subtree_com[:, base].float()
            pl, pr = self.site_xpos[:, sl].float(), self.site_xpos[:, sr].float()
            ax = (pl - pr)[:, :2]
            t = torch.clamp(((com[:, :2] - pr[:, :2]) * ax).sum(-1) / (ax * ax).sum(-1).clamp_min(1e-9), 0.0, 1.0)
            gen = torch.zeros(self.n_envs, self.m.nv, device=self.dev)
            for (sid, mask, root), w in (((sl, ml, rl), t), ((sr, mr, rr), 1.0 - t)):
                p = self.site_xpos[:, sid].float()
                fz = w * weight
                r = com - p
                torque = torch.stack([r[:, 1] * fz, -r[:, 0] * fz, torch.zeros_like(fz)], -1)     # r x (0, 0, fz)
                off = p - self.subtree_com[:, root].float()
                jp = cd[..., 3:] + torch.cross(cd[..., :3], off[:, None, :].expand_as(cd[..., :3]), dim=-1)
                gen = gen + (jp[..., 2] * fz[:, None] + (cd[..., :3] * torque[:, None, :]).sum(-1)) * mask
            out.append(self.qfrc_bias[:, legs_v].float() - gen[:, legs_v])
        return torch.cat(out, -1)

    def _phys(self):
        super()._phys()
        self._sub_i += 1
        if self._ready:                                # (inside GpuTwin.step's stream context)
            self._judge_physics(self._sub_i)

    def _judge_physics(self, j: int):
        """After physics step j (1-based) of this control step: track.World._contacts and _finish_line."""
        N, RB, dev = self.n_envs, self.n_robots, self.dev
        running = self.status == RUNNING
        # hurdles touched (TR 22.6.2 by a forearm or hand, TR 22.6.3 another lane's): the first contact in the
        # match's order decides when a robot has both in one physics step
        if self.H:
            cg = self.con_geom.long()
            n_c = cg.shape[0]
            idx = torch.arange(n_c, device=dev)
            valid = idx < self.nacon.long()[0]
            wid = self.con_world.long().clamp(0, N - 1)
            big = torch.full((N * RB,), n_c, dtype=torch.long, device=dev)
            first = {"TR22.6.2": big.clone(), "TR22.6.3": big.clone()}
            for a, b in ((cg[:, 0], cg[:, 1]), (cg[:, 1], cg[:, 0])):
                hl = self.g_hlane[a.clamp(min=0)]
                rb = self.g_rob[b.clamp(min=0)]
                ri = rb.clamp(min=0)
                hit = valid & (a >= 0) & (b >= 0) & (hl >= 0) & (rb >= 0) & running[wid, ri]
                arm = hit & self.g_arm[b.clamp(min=0)]
                other = hit & ~self.g_arm[b.clamp(min=0)] & (hl != self.lane[wid, ri])
                slot = wid * RB + ri
                for rule, msk in (("TR22.6.2", arm), ("TR22.6.3", other)):   # no host sync: masked entries -> n_c
                    first[rule] = first[rule].scatter_reduce(0, slot, torch.where(msk, idx, n_c), reduce="amin")
            a62, a63 = first["TR22.6.2"].view(N, RB), first["TR22.6.3"].view(N, RB)
            self._stop((a62 < n_c) & (a62 <= a63), DQ, "TR22.6.2")
            self._stop((a63 < n_c) & (a63 < a62), DQ, "TR22.6.3")
        # the finish (TR 19.2): the torso's front reaching the line, interpolated inside the physics step
        running = self.status == RUNNING
        f0, f1 = self.front, self.torso_front()
        self.front = torch.where(running, f1, self.front)
        cross = running & (f0 < self.dist) & (self.dist <= f1)
        df = (f1 - f0).double()
        frac = torch.where(f1 > f0, (self.dist - f0.double()) / torch.where(df > 0, df, torch.ones_like(df)),
                           torch.ones_like(df))
        t_state = (self.k - self.race_k0).double() * self.C + (j - 1) * self.P     # mj_step's positions: before
        t = (t_state - self.P - (self.gun_k - self.race_k0).double() * self.C)[:, None] + frac * self.P
        t = torch.round(t * 1000.0) / 1000.0                                       # (its integration)
        self.status = torch.where(cross, torch.full_like(self.status, FINISHED), self.status)
        self.time = torch.where(cross, t, self.time)
        self.finish_k = torch.where(cross, self.k[:, None].expand_as(self.finish_k), self.finish_k)
        self._event(cross, "finish", time=self.time)

    def _referee(self):
        """After the control step (k counted): track.World._referee for every robot of every world."""
        k, kr = self.k, self.k[:, None]
        C = self.C
        self._event(k == self.set_k, "set")
        self._event(k == self.gun_k, "gun")
        root = self.qpos[:, self.r_q7[:, :3]].float()                       # (N, robots, 3)
        x, y, z = root[..., 0], root[..., 1], root[..., 2]
        at_set = (k == self.set_k)[:, None]
        self.set_xy = torch.where(at_set[..., None], root[..., :2], self.set_xy)
        self.has_set = self.has_set | at_set
        self.status = torch.where((self.status == MARKS) & (kr >= self.gun_k[:, None]),
                                  torch.full_like(self.status, RUNNING), self.status)
        # false start (TR 16.6-16.8)
        live = (self.status == MARKS) | (self.status == RUNNING)
        moved = torch.linalg.vector_norm(root[..., :2] - self.set_xy, dim=-1) > self.move_m
        moves = self.has_set & (self.start_move < 0) & live & (moved | (self.toes() > -self.start_w))
        self.start_move = torch.where(moves, kr, self.start_move)
        react = ((k - self.gun_k).double() * C)[:, None].expand_as(self.reaction_s)
        false = moves & (react < self.react_min - 1e-9)
        self._stop(false, DQ, "TR16.8")
        ok = moves & ~false
        self.reaction_s = torch.where(ok, torch.round(react * 1000.0) / 1000.0, self.reaction_s)
        self._event(ok, "reaction", s=self.reaction_s)
        run = self.status == RUNNING
        self.progress = torch.where(run, torch.maximum(self.progress, torch.clamp(self.front, max=self.dist)),
                                    self.progress)
        # the lane (TR 17.3.1)
        out = run & ((y - self.y0).abs() > self.lane_half)
        self._stop(out, DQ, "TR17.3.1")
        run = run & ~out
        # down
        low = run & (z < self.fall_z)
        first_down = low & (self.down_since < 0)
        self.down_since = torch.where(first_down, kr, self.down_since)
        self._event(first_down, "down")
        long_down = low & ~first_down & ((kr - self.down_since).double() * C >= self.down_s)
        self._stop(long_down, DNF, "down")
        run = run & ~long_down
        up = run & ~low & (self.down_since >= 0)
        self.down_since = torch.where(up, torch.full_like(self.down_since, -1), self.down_since)
        self._event(up, "up")
        # the next standing hurdle (TR 22.6.1)
        if self.H:
            hr = run & (kr >= self.gun_k[:, None]) & (self.cleared < self.H)
            hx = self.hx[self.cleared.clamp(max=self.H - 1)]                    # (N, robots)
            g = self.geom_xpos[:, self.leg_g].float()                           # (N, robots, legs, 3)
            beside = ((g[..., 0] - hx[..., None]).abs() < self.beside) & \
                ((g[..., 1] - self.y0[..., None]).abs() > self.bar_half_w) & (g[..., 2] < self.h_top)
            bad = hr & beside.any(-1)
            self._stop(bad, DQ, "TR22.6.1")
            passed = hr & ~bad & (x > hx + self.bar_d)
            self.cleared = torch.where(passed, self.cleared + 1, self.cleared)
            self.ev_hurdle = torch.where(passed, self.cleared, self.ev_hurdle)
            self._event(passed, "hurdle_passed", hurdle=self.cleared)
            # hurdles down (any status: the match checks every hurdle every step)
            new = (self.own_hurdle_q() > self.down_rad) & ~self.knocked
            self.knocked |= new
            for i in range(self.H):
                m_ = new[..., i]
                self.ev_hurdle = torch.where(m_, torch.full_like(self.ev_hurdle, i + 1), self.ev_hurdle)
                self._event(m_, "hurdle_down", hurdle=i + 1)
        # the time limit
        late = ((k >= self.gun_k) & ((k - self.gun_k).double() * C >= self.limit_s))[:, None].expand_as(self.status)
        self._stop(late, DNF, "time limit")

    # ------------------------------------------------------------------ reading the worlds
    def state(self) -> dict:
        """GpuTwin.state with the robots on the second axis (joint_pos, joint_vel, row, tau: (N, robots, 29);
        root_pos, root_quat (wxyz), root_lin_vel, root_ang_vel: (N, robots, 3 / 4)) and the race (module docstring)."""
        st = dict(super().state())
        if not getattr(self, "_ready", False):
            return st
        N, RB = self.n_envs, self.n_robots
        for key in ("joint_pos", "joint_vel", "row", "tau", "measured_pos", "measured_vel"):
            if key in st:
                st[key] = st[key].reshape(N, RB, NJ)
        q, v = self.qpos[:, self.r_q7].float(), self.qvel[:, self.r_v6].float()
        st.update(root_pos=q[..., :3], root_quat=q[..., 3:], root_lin_vel=v[..., :3], root_ang_vel=v[..., 3:],
                  status=self.status, reason=self.reason, lane=self.lane, phase=self.phase(), clock=self.clock(),
                  time=self.time, progress=self.progress, front=self.front, cleared=self.cleared,
                  knocked=self.knocked, hurdle_q=self.own_hurdle_q(), events=self.ev, ev_hurdle=self.ev_hurdle,
                  reaction_s=self.reaction_s)
        return st

    def done(self) -> torch.Tensor:
        """(N, robots) the race is over for the robot (finished, disqualified or did not finish)."""
        return self.status >= FINISHED

    def race_over(self) -> torch.Tensor:
        """(N,) the race is over for every robot of the world (track.World: the race ends)."""
        return self.done().all(-1)

    def results(self, ids=None) -> list[list[dict]]:
        """The match's race result of each robot of each world (track.World._end_race's fields)."""
        out = []
        for w in self._ids(ids).tolist():
            res = []
            for i, name in enumerate(self.robots):
                st, tm = int(self.status[w, i]), float(self.time[w, i])
                res.append({"robot": name, "lane": int(self.lane[w, i]), "status": STATUS[st],
                            "time": None if math.isnan(tm) else tm,
                            "reason": REASONS[int(self.reason[w, i])] or None,
                            "progress_m": round(float(self.progress[w, i]), 3),
                            "hurdles_down": int(self.knocked[w, i].sum()),
                            "reaction_s": None if int(self.start_move[w, i]) < 0 else
                            round((int(self.start_move[w, i]) - int(self.gun_k[w])) * self.C, 3)})
            out.append(res)
        return out

    def info(self) -> dict:
        out = super().info()
        R = self.R
        out["track"] = {"format": self.fmt, "event": self.event_name, "robots": self.robots, "lanes": self.lanes,
                        "distance": self.dist, "hurdles": R["events"][self.event_name]["hurdles"],
                        "limit_s": self.limit_s,
                        "hurdle": {k: R["hurdle"][k] for k in ("height", "toppling_force", "down_deg", "beside_m")},
                        "referee": R["referee"], "rules_revision": R["revision"]}
        return out


__all__ = ["TrackTwin", "EVENTS", "WORLD_EVENTS", "REASONS", "STATUS", "MARKS", "RUNNING", "FINISHED", "DQ", "DNF",
           "MARKS_PHASE", "SET_PHASE", "RUNNING_PHASE", "NJ"]
