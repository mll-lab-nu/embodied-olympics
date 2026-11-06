"""table_twin: the GPU twin of the table tennis match. Thousands of copies of the match's world with your robot, batched
with MuJoCo Warp (the kit's official twin, bodies/gpu/twin.py GpuTwin), each holding what physically exists in the
match: your G1 with its racket, the ball, the table, the net and the floor, plus the referee's rules as data.

Run it with the kit's Python (/opt/train/bin/python); on a seat without a GPU the same code runs on the CPU
(device="cpu", slowly):

    import sys; sys.path[:0] = ["/opt/robot/lib", "/opt/ro/lib"]
    import table_twin as TT                           # torch first (the kit's import-order rule), then the sport
    tw = TT.TableTwin(num_envs=4096)                  # the match world, robot A at its home in the ready pose
    shots = TT.ShotSampler(seed=0).rally(4096)        # legal incoming shots (the opponent's hits), your frame
    tw.launch(torch.arange(4096), shots["p"], shots["v"], shots["w"])
    st = tw.step(rows, kp=kp, kd=kd)                  # one 10 ms control step: robot, ball, contacts, referee
    tw.over, tw.winner, tw.code                       # the point: decided, who won it (0 you, 1 the opponent, -1 let),
                                                      # why (CODES[code], the referee's reason)
    tw.serve(ids, pos, height)                        # or you serve: the match's toss (serve.py) and service judge

The world is the match's own model, generated from the simulator's code (seat/make_twin.py: sim/g1world.py
scene_xml(("A",)) as seat/g1_tt_match_twin.xml, /opt/ro/g1_tt_match_twin.xml in a seat): the ball (2.7 g, 20 mm, the
venue's ellipsoid fluid model: quadratic drag, viscous drag and the Magnus lift of its spin), the table and its
system-identified ball-table contact (restitution and friction, so the spin changes at the bounce as in the match), the
net, the floor, the robot with the racket re-weighed to a real one and the match's ball-blade contact pair
(g1world.BLADE_PAIR). The robot runs through the match's execution chain (seat/g1_tt_chain.json, as GpuTwin). One robot
per world (the sport is coupled only by the ball over the net): the opponent is a launch state, from ShotSampler or from
another world's shot (cross-world state transfer, below).

What runs as in the match, every 1 ms physics step, read from the simulator's own files (sim/g1world.py, sim/g1duel.py,
sim/serve.py):
  * the ball contacts as the referee scans them (g1world.World._contacts): table top of your half / the opponent's half,
    table side, your blade, your robot's other links, net, floor; contacts of the same kind closer than
    g1world.MERGE_GAP_S in time count as one; several kinds in one step in the referee's order (g1duel.Game._scan);
  * the rally rules of g1duel.Game._on_event / _referee_time: the bounce on the half that must receive, two bounces,
    the shot on its own half, the volley, the double touch, the ball on your robot (out or not by _towards_half), a
    missed ball, a shot out (the ball beyond |y| 3 m, |x| 2.5 m or z < -0.5 m, or DEAD_STEPS without an event), the
    expedite rule (13 returns of the receiver) and the point's time limit (POINT_LIMIT_S);
  * the service (serve.py, ITTF 2.6): serve() is the match's toss (toss_problem, the rest on the toss device for
    TOSS_REST_STEPS, then straight up at vz_for_height(height)), ServeJudge's verdicts (the toss touching anything, a
    strike before the projection or while rising, Law 2.6.4 at every physics step, the server's court then the
    receiver's, D13 depth, D14 width, the net let and the LET_LIMIT-th let a fault, the double hit, obstruction,
    undecided within SERVE_STEPS); an incoming service of the opponent is launch(kind="serve");
  * your robot touching the net assembly loses the point (Law 2.10.1.10);
  * the real-limit rules of g1world.Robot.after_substep: the joint-velocity reflex (a joint faster than REFLEX x its
    speed limit) and the collision reflex (the robot pressing on the table with more than COLLISION_REFLEX_N) hold the
    pose of the trigger for REFLEX_RECOVER_S, then that pose until the next step's rows; a fall (pelvis below FALL_Z
    above the floor or tilted more than 60 degrees) holds the joints until reset().
  Every decided point: over, winner, code, over_step, score; every control step: events (the kinds that started in it,
  a bit mask over KINDS), hit_now (your valid hit), bounce (the ball's last table contact: half, position, step).

What is not the match (parity: seat/table_parity.py, the numbers are in your task's instructions):
  * float32 and MuJoCo Warp instead of float64 MuJoCo C 3.3.7 (the match's). The ball's flight agrees to float32
    precision: both integrate the fluid force implicitly with the diagonal of its velocity derivative (the kit's own
    MuJoCo C 3.11 takes the symmetrised 6 x 6 block instead and differs by about 0.3 mm after 0.36 s of a spinning
    flight: do not use it as a model of the match's ball). Bounces and blade contacts differ slightly (contact solver
    in float32): single trajectories drift apart after many contacts, statistics agree;
  * the reflex hold starts at the next control step (the match: at the physics step of the trigger) and is held by the
    chain's PD (the match: the PD on the true joint state);
  * no opponent robot, no score sequence or change of service, no serve clock (you call serve() when you like), no
    camera image (your match program sees the ball through its cameras), no review window.

Cross-world state transfer: after your valid hit (or any blade contact of a kind="free" ball), shot holds the ball's
state (p, v, w: position, velocity, spin, world frame) at the end of the first control step that ends with the ball off
the blade (the hit's own step, or a later one while the contact lasts) and shot_step the control step it starts;
mirror(x) turns a point, velocity or spin to the other side's frame; launch(ids, p, v, w, kind, at_step=k) starts it in
worlds ids at the beginning of their control step k. So your return in one world is the incoming ball of any other
world, from the time it left your racket; launch(..., at_step=k) also takes a state read from the match world at its
step k (seat/table_parity.py does).
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_SPORT = os.path.abspath(os.path.join(HERE, "..", ".."))
_ROOT = os.path.abspath(os.path.join(_SPORT, "..", ".."))
for _p in (HERE, os.path.join(_SPORT, "sim"), "/opt/robot/lib", _ROOT):
    # the seat: g1world.py / g1duel.py / serve.py / ballmodel.py next to this file (/opt/ro/lib), bodies.gpu in
    # /opt/robot/lib; a checkout: the sport's sim/ and the repository root (bodies/gpu)
    if (os.path.isfile(os.path.join(_p, "g1world.py")) or os.path.isdir(os.path.join(_p, "bodies", "gpu"))) \
            and _p not in sys.path:
        sys.path.append(_p)
if "bodies" in sys.modules and os.path.isdir("/opt/robot/lib/bodies/gpu"):     # a seat program imported the robot
    _b = sys.modules["bodies"]                                                  # library (/opt/ro/bodies) first: let
    if not any(os.path.isdir(os.path.join(p, "gpu")) for p in getattr(_b, "__path__", [])):   # its package find the
        _b.__path__.append("/opt/robot/lib/bodies")                                         # kit's bodies.gpu

from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import g1duel as GD  # noqa: E402   (the referee's constants)
import g1world as GW  # noqa: E402  (the world's constants)
import serve as SV  # noqa: E402    (the service's rules)

wp.init()

_SEAT = os.path.dirname(HERE)           # seat/ in a checkout, /opt/ro in a seat
MODEL = os.path.join(_SEAT, "g1_tt_match_twin.xml")
CHAIN = os.path.join(_SEAT, "g1_tt_chain.json")
PREFIX = GW.PREFIX["A"]                 # your robot is the match's robot A (own frame = the world)
FACE = GW.yaw_of("A")                   # your robot faces the net (+y) at this yaw
HOME = GW.HOME                          # every point starts with the pelvis here (own frame)
READY_Q = GW.READY_Q

# the ball's contact kinds, in the referee's order within one physics step (g1duel.Game._scan: robot, table, paddle,
# then the rest by name); "A" is you, "B" the opponent's half
KINDS = ("robot_A", "table_A", "table_B", "paddle_A", "floor", "net", "other", "table_side")
K_ROBOT, K_TABLE_A, K_TABLE_B, K_PADDLE, K_FLOOR, K_NET, K_OTHER, K_SIDE = range(len(KINDS))
IDLE, REST, LIVE = 0, 1, 2              # the ball: parked out of view, resting on the toss device, in play
RALLY, SERVE, FREE = 0, 1, 2            # launch kinds: the opponent's rally hit, its service just struck, no referee
YOU, OPP, NOBODY = 0, 1, -1
# why a point ended (the referee's reasons; g1duel / serve.py ServeJudge codes)
CODES = ("none", "double_bounce", "expedite", "own_half", "volley", "double_touch", "out_hit_robot", "hit_robot",
         "missed", "out", "net_touch", "time_limit", "let", "obstruction", "repeated_let",
         "serve_fault:toss_touched", "serve_fault:not_projected", "serve_fault:rising", "serve_fault:double_hit",
         "serve_fault:out", "serve_fault:not_own_court", "serve_fault:short", "serve_fault:wide",
         "serve_fault:dropped", "serve_fault:in_front", "serve_fault:undecided")
C = {c: i for i, c in enumerate(CODES)}
# geom classes
G_OTHER, G_TABLE, G_NET, G_FLOOR, G_BLADE, G_ROBOT, G_BALL = range(7)
_TT = torch.linspace(0.0, 0.5, 26, dtype=torch.float64)      # g1duel._towards_half / serve.towards_court sample times


def mirror(x: torch.Tensor) -> torch.Tensor:
    """g1world.own for side B on tensors (..., 3): a point, velocity or spin to the other side's frame (180 degrees
    about z; its own inverse)."""
    return torch.cat([-x[..., :2], x[..., 2:]], -1)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _quat_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                       -1).reshape(*q.shape[:-1], 3, 3)




def _wp_device(dev: torch.device) -> str:
    return "cpu" if dev.type == "cpu" else f"cuda:{dev.index or 0}"


def geom_classes(m: mujoco.MjModel, prefix: str | None) -> tuple[np.ndarray, int, int]:
    """Each geom's class for the referee's contact scan (G_*), the ball's geom and the blade's (-1 without a robot)."""
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
    cat = np.full(m.ngeom, G_OTHER, np.int64)
    ball, blade = gid("geom_ball"), -1
    cat[ball], cat[gid("geom_table")], cat[gid("geom_net")], cat[gid("floor")] = G_BALL, G_TABLE, G_NET, G_FLOOR
    if prefix is not None:
        pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "pelvis")
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            while b > 0 and b != pelvis:
                b = int(m.body_parentid[b])
            if b == pelvis:
                cat[g] = G_ROBOT
        blade = gid(prefix + "hand_blade")
        cat[blade] = G_BLADE
    return cat, ball, blade


class _Contacts:
    """MuJoCo Warp's contact list read as g1world.World._contacts does, per world: the ball's contact kinds (KINDS),
    your robot touching the net, its pressure on the table (the normal forces of robot-table contacts)."""

    def __init__(self, wm, wd, m, cat, n_envs, dev, table, forces=True):
        t = wp.to_torch
        c = wd.contact
        self.wm, self.wd, self.N, self.dev = wm, wd, n_envs, dev
        self.geom, self.world = t(c.geom), t(c.worldid)           # views (a .long() here would be a stale copy)
        self.pos, self.frame = t(c.pos), t(c.frame)
        self.nacon = t(wd.nacon)
        self.cat = torch.as_tensor(cat, device=dev)
        self.table = int(table)
        self.n = self.geom.shape[0]
        self.ids = torch.arange(self.n, device=dev)
        self.forces = forces
        if forces:
            with wp.ScopedDevice(_wp_device(dev)):
                self._fid = wp.array(np.arange(self.n, dtype=np.int32), dtype=wp.int32)
                self._f = wp.zeros(self.n, dtype=wp.spatial_vectorf)
            self.f = t(self._f).view(self.n, 6)

    def scan(self):
        """(present (N, len(KINDS)) bool, net_touch (N,) bool, f_table (N,) float) of the last physics step."""
        N, dev = self.N, self.dev
        valid = self.ids < self.nacon[0].long()
        g1, g2 = self.geom[:, 0].long().clamp_min(0), self.geom[:, 1].long().clamp_min(0)
        c1, c2 = self.cat[g1], self.cat[g2]
        w = self.world.long().clamp(0, N - 1)
        isb = valid & ((c1 == G_BALL) | (c2 == G_BALL))
        oc = torch.where(c1 == G_BALL, c2, c1)
        nz = self.frame[:, 0, 2] * torch.where(g1 == self.table, 1.0, -1.0)
        top = (nz > 1e-6) & (self.pos[:, 0].abs() <= GW.TABLE_X + 0.001) & (self.pos[:, 1].abs() <= GW.TABLE_Y + 0.001)
        kind = torch.full_like(oc, K_OTHER)
        half = torch.where(self.pos[:, 1] < 0, K_TABLE_A, K_TABLE_B)
        kind = torch.where(oc == G_TABLE, torch.where(top, half, K_SIDE),
                           kind)
        kind = torch.where(oc == G_BLADE, K_PADDLE, kind)
        kind = torch.where(oc == G_NET, K_NET, kind)
        kind = torch.where(oc == G_FLOOR, K_FLOOR, kind)
        kind = torch.where(oc == G_ROBOT, K_ROBOT, kind)
        present = torch.zeros(N * len(KINDS), device=dev)
        present.index_put_((w * len(KINDS) + kind,), isb.float(), accumulate=True)
        present = present.view(N, len(KINDS)) > 0
        r1, r2 = (c1 == G_ROBOT) | (c1 == G_BLADE), (c2 == G_ROBOT) | (c2 == G_BLADE)
        one = valid & (r1 != r2)
        other = torch.where(r1, c2, c1)
        net = torch.zeros(N, device=dev).index_put_((w,), (one & (other == G_NET)).float(), accumulate=True) > 0
        ftab = torch.zeros(N, device=dev)
        rt = one & (other == G_TABLE)
        if self.forces:
            with wp.ScopedDevice(_wp_device(self.dev)):
                mjw.contact_force(self.wm, self.wd, self._fid, False, self._f)
            ftab.index_put_((w,), torch.where(rt, self.f[:, 0].abs(), 0.0), accumulate=True)
        return present, net, ftab


# ---------------------------------------------------------------------------------------------- the twin
class TableTwin(T.GpuTwin):
    """GpuTwin of the match world (module docstring): model = the match world with robot A (seat/g1_tt_match_twin.xml),
    chain = the match's execution chain (seat/g1_tt_chain.json). Extra arguments: log (a list: every ball event and
    decided point is appended as (world, step, kind) / (world, step, "point", winner, code); small batches only, it
    reads the GPU every physics step), forces (False skips the robot-table contact forces: no collision reflex).

    reset(...) puts worlds' robots back (GpuTwin.reset; default: at home, facing the net, in the ready pose) and parks
    their balls; launch(ids, p, v, w, kind, at_step) starts an incoming ball; serve(ids, pos, height) your service.
    After each step(): the ball (ball_pos, ball_vel, ball_spin: world frame), phase (IDLE / REST / LIVE), events,
    hit_now, landed (your last shot reached the opponent's court legally), bounce_pos / bounce_half / bounce_step, the
    point (over, winner, code, over_step, score), the robot's rules (hold, fallen, reflexes, falls, reflex_kind:
    0 none, 1 speed, 2 table), shot / shot_step / shot_kind for cross-world transfer."""

    def __init__(self, model=MODEL, chain=CHAIN, num_envs: int = 1024, device: str = "cuda:0", prefix: str = PREFIX,
                 log: list | None = None, forces: bool = True, **kw):
        self._ready = False
        super().__init__(model, chain, num_envs=num_envs, device=device, prefix=prefix, **kw)
        m, dev, N = self.m, self.dev, self.n_envs
        bj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball")
        if m.jnt_qposadr[bj] != 0 or m.jnt_dofadr[bj] != 0:
            raise ValueError("the ball's free joint must be qpos[0:7] (as sim/g1world.py)")
        pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "pelvis")
        rj = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.jnt_bodyid[j] == pelvis][0]
        self.rq7 = int(m.jnt_qposadr[rj]) + torch.arange(7, device=dev)          # the robot's root, not the ball's
        self.rv6 = int(m.jnt_dofadr[rj]) + torch.arange(6, device=dev)
        cat, self.g_ball, self.g_blade = geom_classes(m, prefix)
        self.g_table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "geom_table")
        self.site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, prefix + "hand_center")
        self.site_xmat = wp.to_torch(self.wd.site_xmat)
        self.cont = _Contacts(self.wm, self.wd, m, cat, N, dev, self.g_table, forces=forces)
        self.log = log
        self.dt = float(m.opt.timestep)
        self.vlim = torch.as_tensor(np.asarray(self.c.rate_limit_rad_s, float), dtype=torch.float32, device=dev)
        L, B, F, D = torch.long, torch.bool, torch.float32, torch.float64
        z = lambda dt=L, *s: torch.zeros(N, *s, dtype=dt, device=dev)  # noqa: E731
        self.tphys = z(D)                                    # physics time of each world (s)
        self.phase, self.server, self.free = z(), z(), z(B)
        self.serve_phase, self.j_proj, self.j_struck, self.j_stage, self.j_net = z(B), z(B), z(B), z(), z(B)
        self.strike_k = z()
        self.expect, self.hitter = z(), torch.full((N,), NOBODY, dtype=L, device=dev)
        self.bounces = z(L, 2)
        self.recv_returns, self.hits, self.net_touches = z(), z(), z()
        self.open_k, self.last_event_k, self.toss_k = z(), z(), z()
        self.toss_pos, self.toss_vz = z(F, 3), z(F)
        self.last_touch = torch.full((N, len(KINDS)), -1e9, dtype=D, device=dev)
        self.pending, self.p_winner, self.p_code = z(B), z(), z()
        self.over, self.winner, self.code, self.over_step = z(B), z(), z(), z()
        self.score, self.serve_lets = z(L, 2), z()
        self.events, self.hit_now, self.landed = z(), z(B), z(B)
        self.bounce_pos, self.bounce_step = z(F, 3), z()
        self.bounce_half = torch.full((N,), NOBODY, dtype=L, device=dev)
        self.shot = {"p": z(F, 3), "v": z(F, 3), "w": z(F, 3)}
        self.shot_step, self.shot_kind, self._shot_pend, self._on_blade = z(), z(), z(B), z(B)
        self.hold, self.fallen, self.hold_pose, self.hold_until = z(B), z(B), z(F, self.c.n), z(D)
        self.reflexes, self.falls, self.reflex_kind, self.f_table = z(), z(), z(), z(F)
        self._pend = z(B)                                    # launches waiting for their control step
        self._pend_k, self._pend_kind, self._pend_srv = z(), z(), z()
        self._pend_p, self._pend_v, self._pend_w = z(F, 3), z(F, 3), z(F, 3)
        self._sub_i = 0
        self._vpre = z(F, 3)
        self._ready = True
        self.reset()

    # ------------------------------------------------------------------ the ball
    @property
    def ball_pos(self):
        return self.qpos[:, 0:3].float()

    @property
    def ball_vel(self):
        return self.qvel[:, 0:3].float()

    @property
    def ball_spin(self):
        """The ball's angular velocity in the world (rad/s; the free joint's is in the ball's frame)."""
        return (_quat_mat(self.qpos[:, 3:7].float()) @ self.qvel[:, 3:6].float().unsqueeze(-1)).squeeze(-1)

    def _set_ball(self, mask, p, v, w):
        """g1world.World.set_ball for the worlds in mask: position, identity orientation, velocity, spin (world)."""
        mk = mask[:, None]
        one = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)
        self.qpos[:, 0:3] = torch.where(mk, p.to(self.qpos.dtype), self.qpos[:, 0:3])
        self.qpos[:, 3:7] = torch.where(mk, one.to(self.qpos.dtype).expand(self.n_envs, 4), self.qpos[:, 3:7])
        self.qvel[:, 0:3] = torch.where(mk, v.to(self.qvel.dtype), self.qvel[:, 0:3])
        self.qvel[:, 3:6] = torch.where(mk, w.to(self.qvel.dtype), self.qvel[:, 3:6])

    def _park(self, mask):
        """g1duel.Game._park: out of view (HIDE in the server's frame) before the toss, at rest on the toss device
        after."""
        hide = torch.as_tensor(GD.HIDE, dtype=torch.float32, device=self.dev).expand(self.n_envs, 3)
        hide = torch.where((self.server == OPP)[:, None], mirror(hide), hide)
        p = torch.where((self.phase == REST)[:, None], self.toss_pos, hide)
        zero = torch.zeros(self.n_envs, 3, device=self.dev)
        self._set_ball(mask, p, zero, zero)

    def _ids(self, ids):
        return torch.arange(self.n_envs, device=self.dev) if ids is None else \
            torch.as_tensor(ids, device=self.dev).long().reshape(-1)

    def _mask(self, ids):
        m = torch.zeros(self.n_envs, dtype=torch.bool, device=self.dev)
        m[self._ids(ids)] = True
        return m

    def _new_point(self, mask, server, k):
        """g1duel.Game._start_point's record for the worlds in mask (server: YOU / OPP per world)."""
        s = torch.as_tensor(server, device=self.dev).long().expand(self.n_envs)
        w = lambda new, old: torch.where(mask, new, old)  # noqa: E731
        self.server = w(s, self.server)
        self.expect = w(1 - s, self.expect)
        self.hitter = w(torch.full_like(self.hitter, NOBODY), self.hitter)
        self.bounces = torch.where(mask[:, None], 0, self.bounces)
        for a in ("recv_returns", "hits", "net_touches", "strike_k"):
            setattr(self, a, w(torch.zeros_like(getattr(self, a)), getattr(self, a)))
        for a in ("serve_phase", "j_proj", "j_struck", "j_net", "pending", "over", "landed", "free", "hit_now",
                  "_shot_pend"):
            setattr(self, a, getattr(self, a) & ~mask)
        self.j_stage = w(torch.zeros_like(self.j_stage), self.j_stage)
        self.winner = w(torch.full_like(self.winner, NOBODY), self.winner)
        self.code = w(torch.zeros_like(self.code), self.code)
        self.open_k = w(k, self.open_k)
        self.last_event_k = w(k, self.last_event_k)
        self.last_touch = torch.where(mask[:, None], -1e9, self.last_touch)

    def launch(self, ids, p, v, w=None, kind: int = RALLY, at_step=None):
        """A ball in flight in worlds ids from p, v, w ((k, 3) or (3,): position, velocity, spin in the world = your
        frame), now or at the beginning of control step at_step of those worlds (an int or one per world). kind: RALLY
        (the opponent's rally hit: the ball must bounce once on your half, then you return it), SERVE (the opponent's
        service just struck: its court first, then yours, ServeJudge's rules), FREE (no referee: only the ball and its
        events; a blade contact still gives a shot)."""
        ids = self._ids(ids)
        k = len(ids)
        f32 = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.dev).expand(k, 3)  # noqa: E731
        w = torch.zeros(3) if w is None else w
        with self._in():
            if at_step is not None:
                self._pend[ids] = True
                self._pend_k[ids] = torch.as_tensor(at_step, device=self.dev).long().expand(k)
                self._pend_p[ids], self._pend_v[ids], self._pend_w[ids] = f32(p), f32(v), f32(w)
                self._pend_kind[ids] = torch.as_tensor(kind, device=self.dev).long().expand(k)
            else:
                mask = self._mask(ids)
                P = torch.zeros(self.n_envs, 3, device=self.dev)
                V, W = P.clone(), P.clone()
                P[ids], V[ids], W[ids] = f32(p), f32(v), f32(w)
                K = torch.zeros(self.n_envs, dtype=torch.long, device=self.dev)
                K[ids] = torch.as_tensor(kind, device=self.dev).long().expand(k)
                self._launch(mask, P, V, W, K)
        self._out()

    def _launch(self, mask, P, V, W, K):
        self._pend = self._pend & ~mask
        self._new_point(mask, OPP, self.k)
        self.phase = torch.where(mask, LIVE, self.phase)
        self.free = self.free | (mask & (K == FREE))
        srv = mask & (K == SERVE)                           # the service struck: ServeJudge after the strike
        self.serve_phase = self.serve_phase | srv
        self.j_proj, self.j_struck = self.j_proj | srv, self.j_struck | srv
        self.strike_k = torch.where(srv, self.k, self.strike_k)
        self.hitter = torch.where(mask, OPP, self.hitter)   # the opponent hit last; you are to receive
        self.expect = torch.where(mask, YOU, self.expect)
        self._set_ball(mask, P, V, W)

    def serve(self, ids, pos, height) -> list:
        """Your service in worlds ids (g1duel.Game.toss): the toss device at pos (your frame; (k, 3) or (3,)) projects
        the ball straight up to rise `height` m (one per world or one for all) after TOSS_REST_STEPS; refused where
        serve.toss_problem says so (returns [(world, why)] of the refused). The ball must then be struck as it falls,
        touch your court and then the opponent's (ServeJudge)."""
        ids = self._ids(ids)
        k = len(ids)
        P = torch.as_tensor(pos, dtype=torch.float64).expand(k, 3).cpu().numpy()
        H = torch.as_tensor(height, dtype=torch.float64).expand(k).cpu().numpy()
        pel = self.qpos[ids][:, self.rq7[:2]].double().cpu().numpy()
        bad, ok = [], []
        for i in range(k):
            why = SV.toss_problem(P[i], float(H[i]), pel[i])
            (bad.append((int(ids[i]), why)) if why else ok.append(i))
        if not ok:
            return bad
        okt = torch.as_tensor(ok, device=self.dev)
        vz = toss_speeds(H[ok])
        with self._in():
            mask = self._mask(ids[okt])
            self._new_point(mask, YOU, self.k)
            self.phase = torch.where(mask, REST, self.phase)
            self.serve_phase = self.serve_phase | mask
            self.toss_k = torch.where(mask, self.k, self.toss_k)
            self.toss_pos[ids[okt]] = torch.as_tensor(P[ok], dtype=torch.float32, device=self.dev)
            self.toss_vz[ids[okt]] = torch.as_tensor(vz, dtype=torch.float32, device=self.dev)
            self._park(mask)
            with wp.ScopedDevice(self.wp_device):
                mjw.kinematics(self.wm, self.wd)
        self._out()
        return bad

    def clear(self, ids=None):
        """No ball in play in worlds ids (default all): parked out of view, no point."""
        with self._in():
            mask = self._mask(ids)
            self._new_point(mask, YOU, self.k)
            self._pend = self._pend & ~mask
            self.phase = torch.where(mask, IDLE, self.phase)
            self._park(mask)
        self._out()

    def reset(self, env_ids=None, q=None, pos=None, yaw=None, quat=None, hold_root_s: float = 0.0) -> dict:
        """GpuTwin.reset with the match's start of a point as the default (sim/g1world.py Robot.place: at home, facing
        the net, in the ready pose); the robot's rule state cleared and the ball parked."""
        if not getattr(self, "_ready", False):
            return super().reset(env_ids=env_ids, q=q, pos=pos, yaw=yaw, quat=quat, hold_root_s=hold_root_s)
        if pos is None:
            pos = torch.tensor([float(HOME[0]), float(HOME[1]), float(self.base_z)], device=self.dev)
        if yaw is None and quat is None:
            yaw = FACE
        if q is None:
            q = torch.as_tensor(READY_Q, dtype=torch.float32, device=self.dev)
        super().reset(env_ids=env_ids, q=q, pos=pos, yaw=yaw, quat=quat, hold_root_s=hold_root_s)
        with self._in():
            mask = self._mask(env_ids)
            for a in ("hold", "fallen"):
                setattr(self, a, getattr(self, a) & ~mask)
            self.reflex_kind = torch.where(mask, 0, self.reflex_kind)
            self._pend = self._pend & ~mask
            self._new_point(mask, YOU, self.k)
            self.phase = torch.where(mask, IDLE, self.phase)
            self._park(mask)
            with wp.ScopedDevice(self.wp_device):
                mjw.forward(self.wm, self.wd)
            st = self.state()
        self._out()
        return st

    # ------------------------------------------------------------------ the chain with the robot's rules
    def limit(self, rows, qd=None, tau=None, kp=None, kd=None):
        """GpuTwin.limit, then g1world.Robot's holds: a reflex or a fall holds its pose (the rows are refused); at a
        reflex's end the robot holds the pose of that moment for this control step (Robot.begin_step)."""
        if not getattr(self, "_ready", False):
            return super().limit(rows, qd, tau, kp, kd)
        pk, pd = self.kp_row.clone(), self.kd_row.clone()
        super().limit(rows, qd, tau, kp, kd)
        end = self.hold & ~self.fallen & (self.tphys >= self.hold_until - 1e-9)
        self.hold = self.hold & ~end
        keep = (self.hold | end)[:, None]
        qnow = self.qpos[:, self.jq].float()
        self.row = torch.where(self.hold[:, None], self.hold_pose, torch.where(end[:, None], qnow, self.row))
        self.kp_row, self.kd_row = torch.where(keep, pk, self.kp_row), torch.where(keep, pd, self.kd_row)
        self.qd_row = torch.where(keep, 0.0, self.qd_row)
        self.ff_row = torch.where(keep, 0.0, self.ff_row)

    # ------------------------------------------------------------------ the physics step
    def _phys(self):
        if not self._ready:
            return super()._phys()
        if self._sub_i == 0:
            self._begin_control_step()
        self._vpre = self.qvel[:, 0:3].float().clone()        # g1world.World.v_pre
        super()._phys()
        self.tphys = self.tphys + self.dt
        self._after_physics()
        self._sub_i += 1
        if self._sub_i == self.sub:
            self._sub_i = 0
            self._end_control_step()

    def _begin_control_step(self):
        self.events = torch.zeros_like(self.events)
        self.hit_now = torch.zeros_like(self.hit_now)
        due = self._pend & (self._pend_k <= self.k)              # launches due at this control step
        if bool(due.any()):
            self._launch(due, self._pend_p, self._pend_v, self._pend_w, self._pend_kind)
        proj = (self.phase == REST) & (self.k - self.toss_k >= SV.TOSS_REST_STEPS)   # g1duel.Game.step: the toss
        if bool(proj.any()):
            z = torch.zeros(self.n_envs, 3, device=self.dev)
            v = torch.cat([z[:, :2], self.toss_vz[:, None]], -1)
            self._set_ball(proj, self.toss_pos, v, z)
            self.phase = torch.where(proj, LIVE, self.phase)
            self.j_proj = self.j_proj | proj

    def _after_physics(self):
        present, net, ftab = self.cont.scan()
        self.f_table = ftab
        self._robot_rules(ftab)
        self._scan(present, net)
        jl = (self.phase == LIVE) & self.serve_phase & ~self.j_struck & ~self.pending & ~self.free
        if bool(jl.any()):                                  # Law 2.6.4 at every physics step (ServeJudge.position)
            ps = self._srv(self.ball_pos.double())
            dropped = ps[:, 2] < SV.BALL_R
            front = ps[:, 1] > -(SV.END_Y + SV.BALL_R)
            bad = jl & (dropped | front)
            self._end_point(bad & dropped, self.server, C["serve_fault:dropped"])
            self._end_point(bad & ~dropped & front, self.server, C["serve_fault:in_front"])

    def _robot_rules(self, ftab):
        """g1world.Robot.after_substep: the joint-velocity and collision reflexes, the fall."""
        qd = self.qvel[:, self.jv].float()
        free = ~self.hold & ~self.fallen
        vr = (qd.abs() / self.vlim).amax(-1)
        speed = vr > GW.REFLEX
        table = ftab > GW.COLLISION_REFLEX_N
        trig = free & (speed | table)
        q = self.qpos[:, self.jq].float()
        self.reflex_kind = torch.where(trig, torch.where(speed, 1, 2), self.reflex_kind)
        self.reflexes = self.reflexes + trig.long()
        self.hold = self.hold | trig
        self.hold_pose = torch.where(trig[:, None], q, self.hold_pose)
        self.hold_until = torch.where(trig, self.tphys + GW.REFLEX_RECOVER_S, self.hold_until)
        r = self.qpos[:, self.rq7].double()
        up = 1.0 - 2.0 * (r[:, 4] ** 2 + r[:, 5] ** 2)
        fall = ~self.fallen & ((r[:, 2] < GW.FLOOR_Z + GW.FALL_Z) | (up < GW.FALL_UP))
        self.fallen = self.fallen | fall
        self.falls = self.falls + fall.long()
        self.hold = self.hold | fall
        self.hold_pose = torch.where(fall[:, None], q, self.hold_pose)
        self.hold_until = torch.where(fall, torch.full_like(self.hold_until, math.inf), self.hold_until)

    # ------------------------------------------------------------------ the referee (g1duel.Game, serve.ServeJudge)
    def _srv(self, x):
        """A world point or vector in the server's frame (g1world.own)."""
        return torch.where((self.server == OPP)[:, None], mirror(x), x)

    def _end_point(self, mask, loser, code):
        """g1duel.Game._end_point: the first decision of the point stands."""
        m = mask & ~self.pending
        lo = torch.as_tensor(loser, device=self.dev).long().expand(self.n_envs)
        self.pending = self.pending | m
        self.p_winner = torch.where(m, torch.where(lo == NOBODY, NOBODY, 1 - lo), self.p_winner)
        self.p_code = torch.where(m, torch.as_tensor(code, device=self.dev).long().expand(self.n_envs), self.p_code)

    def _scan(self, present, net):
        """g1duel.Game._scan: a robot touching the net, then the ball's new contacts in the referee's order."""
        k = self.k
        t = self.tphys
        play = (self.phase == REST) | (self.phase == LIVE)
        act = play & ~self.free & ~self.pending
        nt = act & net                                          # a robot touching the net assembly (2.10.1.10)
        self._end_point(nt, YOU, C["net_touch"])
        act = act & ~nt
        upd = act | (self.free & play)                          # (the match skips the scan in these cases)
        present = present & upd[:, None]
        self._on_blade = present[:, K_PADDLE]
        new = present & ((t[:, None] - self.last_touch) > GW.MERGE_GAP_S + 1e-9)
        self.last_touch = torch.where(present, t[:, None], self.last_touch)
        bits = (new.long() << torch.arange(len(KINDS), device=self.dev)).sum(-1)
        self.events = self.events | bits
        p = self.ball_pos.double()
        top = new[:, K_TABLE_A] | new[:, K_TABLE_B]
        self.bounce_pos = torch.where(top[:, None], p.float(), self.bounce_pos)
        self.bounce_half = torch.where(new[:, K_TABLE_A], YOU, torch.where(new[:, K_TABLE_B], OPP, self.bounce_half))
        self.bounce_step = torch.where(top, k, self.bounce_step)
        fr = self.free & play                                  # a free ball: any blade contact gives a shot
        fh = fr & new[:, K_PADDLE] & ~self._shot_pend
        self._shot_pend = self._shot_pend | fh
        self.shot_kind = torch.where(fh, FREE, self.shot_kind)
        self.hit_now = self.hit_now | fh
        if self.log is not None:
            for wi, ki in new.nonzero().tolist():
                self.log.append((wi, int(k[wi]), KINDS[ki]))
        if not bool((act & new.any(-1)).any()):
            return
        v = self._vpre.double()
        for kk in range(len(KINDS)):
            m = act & new[:, kk] & ~self.pending
            if not bool(m.any()):
                continue
            self.last_event_k = torch.where(m, k, self.last_event_k)
            sv = m & self.serve_phase
            if bool(sv.any()):
                self._serve_event(sv, kk, p, v)
            ra = m & ~sv
            if bool(ra.any()):
                self._rally_event(ra, kk, p, v)

    def _serve_event(self, m, kk, p, v):
        """ServeJudge.contact for the worlds in m, then g1duel.Game._serve_event's strike and _serve_decided."""
        srv = self.server
        side = {K_ROBOT: YOU, K_TABLE_A: YOU, K_TABLE_B: OPP, K_PADDLE: YOU}.get(kk)
        ps, vs = self._srv(p), self._srv(v)
        verdict = torch.zeros(self.n_envs, dtype=torch.long, device=self.dev)      # 0 pending, 1 good, 2 let, 3 obstr.
        fault = torch.zeros_like(verdict)                                         # a CODES index
        was = self.j_struck.clone()
        ns = m & ~was
        is_srv = (side == srv) if side is not None else torch.zeros_like(m)
        pad_srv = is_srv & (kk == K_PADDLE)
        fault = torch.where(ns & ~pad_srv, C["serve_fault:toss_touched"], fault)
        fault = torch.where(ns & pad_srv & ~self.j_proj, C["serve_fault:not_projected"], fault)
        fault = torch.where(ns & pad_srv & self.j_proj & (vs[:, 2] >= 0), C["serve_fault:rising"], fault)
        strike = ns & pad_srv & self.j_proj & (vs[:, 2] < 0)
        self.j_struck = self.j_struck | strike
        self.strike_k = torch.where(strike, self.k, self.strike_k)
        st = m & was
        if kk == K_NET:
            self.j_net = self.j_net | st
        elif kk == K_PADDLE:
            fault = torch.where(st & is_srv, C["serve_fault:double_hit"], fault)
            rcv = st & ~is_srv
            tc = self._towards(ps, vs, 0.0, SV.END_Y, SV.HALF_X)
            ok = rcv & (self.j_stage == 1) & tc
            verdict = torch.where(ok, torch.where(self.j_net, 2, 3), verdict)
            fault = torch.where(rcv & ~ok, C["serve_fault:out"], fault)
        elif kk == K_ROBOT:
            rcv = st & ~is_srv                                   # the receiver's robot (yours: the opponent serves)
            tc = self._towards(ps, vs, 0.0, SV.END_Y, SV.HALF_X)
            ok = rcv & (self.j_stage == 1) & tc
            verdict = torch.where(ok, torch.where(self.j_net, 2, 3), verdict)
            fault = torch.where(rcv & ~ok, C["serve_fault:out"], fault)
            s0 = st & is_srv                                     # the server's own robot: not its court
            fault = torch.where(s0 & (self.j_stage == 0), C["serve_fault:not_own_court"], fault)
            fault = torch.where(s0 & (self.j_stage == 1), C["serve_fault:out"], fault)
        else:
            tab_srv = is_srv & (kk in (K_TABLE_A, K_TABLE_B))
            tab_rcv = (~is_srv) & (kk in (K_TABLE_A, K_TABLE_B))
            s0 = st & (self.j_stage == 0)
            fault = torch.where(s0 & ~tab_srv, C["serve_fault:not_own_court"], fault)
            s1 = st & (self.j_stage == 1)
            short = ps[:, 1] < SV.SERVE_MIN_DEPTH
            wide = ps[:, 0].abs() > SV.SERVE_MAX_X
            fault = torch.where(s1 & tab_rcv & short, C["serve_fault:short"], fault)
            fault = torch.where(s1 & tab_rcv & ~short & wide, C["serve_fault:wide"], fault)
            verdict = torch.where(s1 & tab_rcv & ~short & ~wide, torch.where(self.j_net, 2, 1), verdict)
            fault = torch.where(s1 & ~tab_rcv, C["serve_fault:out"], fault)
            self.j_stage = torch.where(s0 & tab_srv, 1, self.j_stage)
        # the strike (Game._serve_event)
        self.hitter = torch.where(strike, srv, self.hitter)
        self.expect = torch.where(strike, 1 - srv, self.expect)
        self.bounces = torch.where(strike[:, None], 0, self.bounces)
        self.hits = self.hits + strike.long()
        mine = strike & (srv == YOU)
        self._shot_pend = self._shot_pend | mine
        self.shot_kind = torch.where(mine, SERVE, self.shot_kind)
        self.hit_now = self.hit_now | mine
        self.landed = self.landed & ~mine
        # the verdict (Game._serve_decided)
        good = m & (verdict == 1)
        self.serve_phase = self.serve_phase & ~good
        self.bounces = torch.where(good[:, None], torch.stack([(srv == OPP).long(), (srv == YOU).long()], -1),
                                   self.bounces)                 # {server: 0, receiver: 1}
        self.net_touches = self.net_touches + (good & self.j_net).long()
        self.landed = self.landed | (good & (srv == YOU))
        let = m & (verdict == 2)
        self.serve_lets = self.serve_lets + let.long()
        rep = let & (self.serve_lets >= SV.LET_LIMIT)
        self._end_point(let & ~rep, NOBODY, C["let"])
        self._end_point(rep, srv, C["repeated_let"])
        self._end_point(m & (verdict == 3), 1 - srv, C["obstruction"])
        self._end_point(m & (fault > 0), srv, fault)

    def _towards(self, p, v, y0, y1, half_x):
        """serve.towards_court / g1duel._towards_half on tensors: the straight path within 0.5 s over |x| <= half_x,
        y0 <= y <= y1 (frame of p, v)."""
        tt = _TT.to(self.dev)
        x = p[:, None, 0] + v[:, None, 0] * tt
        y = p[:, None, 1] + v[:, None, 1] * tt
        return ((x.abs() <= half_x) & (y >= y0) & (y <= y1)).any(-1)

    def _rally_event(self, m, kk, p, v):
        """g1duel.Game._on_event for the worlds in m (after the service)."""
        exp, hit = self.expect, self.hitter
        b_exp = self.bounces.gather(1, exp[:, None]).squeeze(1)
        if kk in (K_TABLE_A, K_TABLE_B):
            half = YOU if kk == K_TABLE_A else OPP
            on = m & (exp == half)
            nb = b_exp + on.long()
            self.bounces = torch.where(on[:, None], self.bounces.scatter(1, exp[:, None], nb[:, None]), self.bounces)
            two = on & (nb >= 2)
            self._end_point(two, exp, C["double_bounce"])
            first = on & (nb == 1)
            self.landed = self.landed | (first & (hit == YOU) & (half == OPP))
            ret = on & ~two & (hit != self.server) & (hit != NOBODY)        # the receiver's good return
            self.recv_returns = self.recv_returns + ret.long()
            self._end_point(ret & (self.recv_returns >= GD.EXPEDITE_RETURNS), 1 - hit, C["expedite"])
            self._end_point(m & (exp != half), hit, C["own_half"])
            return
        if kk == K_PADDLE:                                    # your blade
            mine = m & (exp == YOU)
            self._end_point(mine & (b_exp != 1), YOU, C["volley"])
            ok = mine & (b_exp == 1)
            self.hitter = torch.where(ok, YOU, self.hitter)
            self.expect = torch.where(ok, OPP, self.expect)
            self.bounces = torch.where(ok[:, None], 0, self.bounces)
            self.hits = self.hits + ok.long()
            self.landed = self.landed & ~ok
            self._shot_pend = self._shot_pend | ok
            self.shot_kind = torch.where(ok, RALLY, self.shot_kind)
            self.hit_now = self.hit_now | ok
            self._end_point(m & (exp != YOU), YOU, C["double_touch"])
            return
        if kk == K_NET:
            self.net_touches = self.net_touches + m.long()
            return
        if kk == K_ROBOT:                                     # your robot (not the blade)
            b_you = self.bounces[:, YOU]
            tw = self._towards(p, v, -GW.TABLE_Y, 0.0, GW.TABLE_X)
            out = m & (hit != NOBODY) & (exp == YOU) & (b_you == 0) & ~tw
            self._end_point(out, hit, C["out_hit_robot"])
            self._end_point(m & ~out, YOU, C["hit_robot"])
            return
        missed = m & (b_exp >= 1)                             # floor, table side, anything else
        self._end_point(missed, exp, C["missed"])
        self._end_point(m & ~missed, hit, C["out"])

    def _end_control_step(self):
        k1 = self.k + 1                                       # g1duel.Game.step: self.k += 1 after the world's step
        live = (self.phase == LIVE) & ~self.pending & ~self.free
        if bool(live.any()):                                  # Game._referee_time
            tl = live & (k1 - self.open_k >= int(round(GD.POINT_LIMIT_S / GW.CONTROL_DT)))
            self._end_point(tl, self.server, C["time_limit"])
            und = live & ~tl & self.serve_phase & self.j_struck & (k1 - self.strike_k >= SV.SERVE_STEPS)
            self._end_point(und, self.server, C["serve_fault:undecided"])
            p = self.ball_pos
            out = (p[:, 1].abs() > 3.0) | (p[:, 0].abs() > 2.5) | (p[:, 2] < -0.5)
            out = out & ~(self.serve_phase & ~self.j_struck)
            dead = live & ~self.pending & (out | (k1 - self.last_event_k > GD.DEAD_STEPS))
            b_exp = self.bounces.gather(1, self.expect[:, None]).squeeze(1)
            miss = dead & ((self.hitter == NOBODY) | (b_exp >= 1))
            self._end_point(miss, self.expect, C["missed"])
            self._end_point(dead & ~miss, self.hitter, C["out"])
        sp = self._shot_pend & ~self._on_blade                # the shot: the ball at the end of the first control
                                                              # step (from the hit's) that ends with it off the blade
        if bool(sp.any()):
            for key, val in (("p", self.ball_pos), ("v", self.ball_vel), ("w", self.ball_spin)):
                self.shot[key] = torch.where(sp[:, None], val, self.shot[key])
            self.shot_step = torch.where(sp, k1, self.shot_step)
            self._shot_pend = self._shot_pend & ~sp
        pe = self.pending                                     # Game._commit_point
        if bool(pe.any()):
            self.over = self.over | pe
            self.winner = torch.where(pe, self.p_winner, self.winner)
            self.code = torch.where(pe, self.p_code, self.code)
            self.over_step = torch.where(pe, k1, self.over_step)
            for s in (YOU, OPP):
                self.score[:, s] += (pe & (self.p_winner == s)).long()
            self.serve_lets = torch.where(pe & (self.p_winner != NOBODY), 0, self.serve_lets)
            self.phase = torch.where(pe, IDLE, self.phase)
            self.pending = self.pending & ~pe
            if self.log is not None:
                for wi in pe.nonzero().flatten().tolist():
                    self.log.append((wi, int(k1[wi]), "point", int(self.winner[wi]), CODES[int(self.code[wi])]))
        self._park((self.phase == IDLE) | (self.phase == REST))

    # ------------------------------------------------------------------ reading the worlds
    def state(self) -> dict:
        st = super().state()
        if getattr(self, "_ready", False):
            st.update(ball_pos=self.ball_pos, ball_vel=self.ball_vel, ball_spin=self.ball_spin, phase=self.phase,
                      events=self.events, hit_now=self.hit_now, over=self.over, winner=self.winner, code=self.code,
                      paddle_pos=self.site_xpos[:, self.site_id].float(),
                      paddle_normal=self.site_xmat[:, self.site_id].reshape(self.n_envs, 3, 3)[:, :, 0].float(),
                      hold=self.hold, fallen=self.fallen)
        return st

    def racket(self):
        """(head centre, face normal) per world: the site hand_center and its x axis (sim/g1world.py Robot.state)."""
        c = self.site_xpos[:, self.site_id].float().clone()
        n = self.site_xmat[:, self.site_id].reshape(self.n_envs, 3, 3)[:, :, 0].float().clone()
        return c, n

    def info(self) -> dict:
        out = super().info()
        out["table"] = {"model": "sim/g1world.py scene_xml((\"A\",))", "revision": GD.REVISION,
                        "ball": {"mass": float(self.m.body_mass[1]), "radius": float(self.m.geom_size[self.g_ball][0]),
                                 "fluidcoef": [float(x) for x in self.m.geom_fluid[self.g_ball][1:6]]},
                        "kinds": list(KINDS), "codes": list(CODES), "merge_gap_s": GW.MERGE_GAP_S}
        return out


def toss_speeds(heights) -> np.ndarray:
    """serve.vz_for_height for every height (cached per height, as the match): the speed that makes the toss rise it."""
    return np.array([SV.vz_for_height(float(h)) for h in np.asarray(heights, float).reshape(-1)])


class _on_torch_stream:
    """Warp's launches on torch's current CUDA stream (nothing on the CPU)."""

    def __init__(self, dev):
        self.s = wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev))) if dev.type == "cuda" else None

    def __enter__(self):
        return self.s.__enter__() if self.s is not None else self

    def __exit__(self, *a):
        return self.s.__exit__(*a) if self.s is not None else False


# ---------------------------------------------------------------------------------------------- incoming shots
class BallFlight:
    """The venue without a robot (sim/scene/tt_venue.xml: the ball, table, net and floor with the match's ball-table
    pair) batched on MuJoCo Warp, the twin's ball physics: fly(p, v, w) gives each ball's first contact events (the
    referee's kinds, merged as the referee merges them), where and when."""

    def __init__(self, n: int, device="cuda:0"):
        import ballmodel
        self.m = m = mujoco.MjModel.from_xml_path(str(ballmodel.VENUE))
        self.n, self.dev = int(n), torch.device(device)
        cat, self.g_ball, _ = geom_classes(m, None)
        with wp.ScopedDevice(_wp_device(self.dev)):
            self.wm = mjw.put_model(m)
            self.wd = mjw.put_data(m, mujoco.MjData(m), nworld=self.n, nconmax=16, njmax=96)
        self.qpos, self.qvel = wp.to_torch(self.wd.qpos), wp.to_torch(self.wd.qvel)
        self.cont = _Contacts(self.wm, self.wd, m, cat, self.n, self.dev,
                              mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "geom_table"), forces=False)
        self.graph = None                                   # the physics step as one CUDA graph (as GpuTwin's)
        wdev = wp.get_device(_wp_device(self.dev))
        if wdev.is_cuda and wp.is_mempool_enabled(wdev):
            import gc
            was = gc.isenabled()
            gc.disable()
            try:
                with wp.ScopedDevice(wdev):
                    mjw.step(self.wm, self.wd)              # compile the kernels before the capture
                    with wp.ScopedCapture() as cap:
                        mjw.step(self.wm, self.wd)
                    self.graph = cap.graph
                    self.wd.qacc_warmstart.zero_()          # as a fresh data's
                    self.wd.time.zero_()
            finally:
                if was:
                    gc.enable()

    def fly(self, p, v, w=None, max_s: float = 1.5, events: int = 2) -> dict:
        """Up to `events` contact events of each ball (n, 3 each, world frame): kind (n, events; KINDS index, -1 none),
        pos (n, events, 3; the ball's centre after the step, as the referee records it), t (n, events; s)."""
        n, dev = self.n, self.dev
        if p.shape[0] != n:
            raise ValueError(f"BallFlight takes batches of {n}")
        with wp.ScopedDevice(_wp_device(dev)), _on_torch_stream(dev):
            self.qpos[:, 0:3] = torch.as_tensor(p, device=dev).to(self.qpos.dtype)
            self.qpos[:, 3:7] = torch.tensor([1.0, 0, 0, 0], device=dev).to(self.qpos.dtype)
            self.qvel[:, 0:3] = torch.as_tensor(v, device=dev).to(self.qvel.dtype)
            self.qvel[:, 3:6] = (torch.zeros_like(self.qvel[:, 3:6]) if w is None else
                                 torch.as_tensor(w, device=dev).to(self.qvel.dtype))
            mjw.forward(self.wm, self.wd)
            kind = torch.full((n, events), -1, dtype=torch.long, device=dev)
            pos = torch.zeros(n, events, 3, device=dev)
            tt = torch.zeros(n, events, dtype=torch.float64, device=dev)
            cnt = torch.zeros(n, dtype=torch.long, device=dev)
            last = torch.full((n, len(KINDS)), -1e9, dtype=torch.float64, device=dev)
            dt = float(self.m.opt.timestep)
            ar = torch.arange(n, device=dev)
            for i in range(int(round(max_s / dt))):
                if self.graph is not None:
                    wp.capture_launch(self.graph)
                else:
                    mjw.step(self.wm, self.wd)
                t = (i + 1) * dt
                present, _, _ = self.cont.scan()
                new = present & ((t - last) > GW.MERGE_GAP_S + 1e-9)
                last = torch.where(present, t, last)
                q = self.qpos[:, 0:3].float()
                for kk in range(len(KINDS)):                    # the referee's order; no host sync per step
                    m = new[:, kk] & (cnt < events)
                    ix = cnt.clamp(max=events - 1)
                    kind[ar, ix] = torch.where(m, kk, kind[ar, ix])
                    pos[ar, ix] = torch.where(m[:, None], q, pos[ar, ix])
                    tt[ar, ix] = torch.where(m, t, tt[ar, ix])
                    cnt = cnt + m.long()
                if i % 50 == 49 and bool((cnt >= events).all()):
                    break
        return {"kind": kind, "pos": pos, "t": tt}


class ShotSampler:
    """Incoming balls in your frame (your half y < 0): the opponent's legal shots, flown with BallFlight (the twin's
    ball) and kept when the referee would let them reach you. Ranges are keyword arguments."""

    def __init__(self, device="cpu", seed: int = 0, batch: int = 512):
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))
        self.fl = BallFlight(batch, device)
        self.B = int(batch)

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.dev, dtype=torch.float64)

    def _spin(self, n, spin):
        a = torch.randn(n, 3, generator=self.gen, device=self.dev, dtype=torch.float64)
        return a / torch.linalg.vector_norm(a, dim=-1, keepdim=True) * self._u(n, *spin)[:, None]

    def _aim(self, p, tx, ty, el_deg, speed):
        az = torch.atan2(ty - p[:, 1], tx - p[:, 0])
        el = torch.deg2rad(el_deg)
        return torch.stack([speed * torch.cos(el) * torch.cos(az), speed * torch.cos(el) * torch.sin(az),
                            speed * torch.sin(el)], -1)

    def _keep(self, n, draw, max_rounds=200):
        out, got = [], 0
        for _ in range(max_rounds):
            p, v, w, ok, extra = draw(self.B)
            if ok.any():
                out.append((p[ok], v[ok], w[ok], {k: x[ok] for k, x in extra.items()}))
                got += int(ok.sum())
            if got >= n:
                break
        if got < n:
            raise RuntimeError(f"ShotSampler: only {got} of {n} shots in {max_rounds} rounds; widen the ranges")
        cat = lambda i: torch.cat([o[i] for o in out])[:n].float()  # noqa: E731
        return {"p": cat(0), "v": cat(1), "w": cat(2),
                **{k: torch.cat([o[3][k] for o in out])[:n] for k in out[0][3]}}

    def rally(self, n: int, hit_x=(-0.9, 0.9), hit_y=(0.2, 2.2), hit_z=(0.0, 0.5), land_x=None, land_y=None,
              speed=(3.0, 12.0), elevation_deg=(-10.0, 35.0), spin=(0.0, 150.0)) -> dict:
        """n rally shots of the opponent: hit from (hit_x, hit_y, hit_z) (table top at z = 0), aimed at your half
        (land_x, land_y; default the whole half), any spin up to spin rad/s; kept when the first event is a bounce on
        your half (over the net, onto the top). Returns p, v, w (n, 3) and land (where it bounces), t (s)."""
        lx = (-GW.TABLE_X, GW.TABLE_X) if land_x is None else land_x
        ly = (-GW.TABLE_Y, -0.05) if land_y is None else land_y

        def draw(B):
            p = torch.stack([self._u(B, *hit_x), self._u(B, *hit_y), self._u(B, *hit_z)], -1)
            v = self._aim(p, self._u(B, *lx), self._u(B, *ly), self._u(B, *elevation_deg), self._u(B, *speed))
            w = self._spin(B, spin)
            f = self.fl.fly(p, v, w, events=1)
            ok = f["kind"][:, 0] == K_TABLE_A
            return p, v, w, ok, {"land": f["pos"][:, 0], "t": f["t"][:, 0]}
        return self._keep(n, draw)

    def serves(self, n: int, hit_x=(-0.6, 0.6), hit_y=(1.4, 1.9), hit_z=(0.02, 0.35), speed=(2.0, 7.0),
               elevation_deg=(-40.0, 5.0), spin=(0.0, 150.0)) -> dict:
        """n services of the opponent just struck behind its end line (Law 2.6.4 in its frame: y >= 1.39, z >= 0.02):
        kept when the ball bounces first on the opponent's court, then on yours at least serve.SERVE_MIN_DEPTH from the
        net and at most SERVE_MAX_X from the centre line (D13, D14), without touching the net. launch(kind=SERVE)."""
        def draw(B):
            p = torch.stack([self._u(B, *hit_x), self._u(B, *hit_y), self._u(B, *hit_z)], -1)
            v = self._aim(p, self._u(B, -0.6, 0.6), self._u(B, 0.2, 1.2), self._u(B, *elevation_deg),
                          self._u(B, *speed))
            w = self._spin(B, spin)
            f = self.fl.fly(p, v, w, events=2)
            k, q = f["kind"], f["pos"]
            ok = (k[:, 0] == K_TABLE_B) & (k[:, 1] == K_TABLE_A) & (-q[:, 1, 1] >= SV.SERVE_MIN_DEPTH) & \
                (q[:, 1, 0].abs() <= SV.SERVE_MAX_X)
            return p, v, w, ok, {"land": q[:, 1], "t": f["t"][:, 1]}
        return self._keep(n, draw)


__all__ = ["TableTwin", "BallFlight", "ShotSampler", "mirror", "toss_speeds", "KINDS", "CODES", "IDLE", "REST",
           "LIVE", "RALLY", "SERVE", "FREE", "YOU", "OPP", "NOBODY", "FACE", "HOME", "READY_Q", "MODEL", "CHAIN"]
