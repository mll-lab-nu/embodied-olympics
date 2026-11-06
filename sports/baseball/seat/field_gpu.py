"""field_gpu: the baseball match's world on the GPU, batched: in every world the match's nine G1s (five defence robots,
four offence slots), the ball, the bat, the ground, the outfield fence and the backstop net (scene.scene_xml), each
robot under the match's execution chain of its role (bodies/gpu/twin.py; seat/g1_<role>_chain.json). An optional
Engineer tool: the official twins (g1_batter_twin.xml, g1_fielder_twin.xml) are one robot alone; this one is the
match's field. Its model is seat/g1_field_twin.xml (seat/make_twin.py: the match's MJCF and contact bits).

Run it with the kit's Python (/opt/train/bin/python):

    import sys; sys.path[:0] = ["/opt/ro/lib", "/opt/ro/sim", "/opt/robot/lib"]
    import field_gpu as FG                       # torch first (the kit's import-order rule)
    tw = FG.FieldTwin(num_envs=256)              # the model and the two role chains next to this file (/opt/ro)
    tw.place()                                   # every world placed as the match places a pitch (FG.placing)
    st = tw.step(rows)                           # rows (N, 9, 29) or (N, 261): one 20 ms control step of all robots
    tw.ev[:, FG.EV["fall"]], tw.fallen           # what happened in that control step, per world

What runs as in the match (sports/baseball/world.py World.step), per world and per 2 ms physics step:
  * each robot's chain (the twin's: limiter, PD, motors, implicit damping), the robot's role chain's numbers;
  * MuJoCo Warp's step of the whole world (the robots touch each other, the ground, the fence, the net, the ball);
  * parked offence slots (World.park: not in the game) frozen, off the field; they touch nothing (the match parks
    them under the ground with their contacts off; MuJoCo Warp cannot change contact bits at run time, so the twin
    parks them in the air off the field instead);
  * falls (World.down: the pelvis below robots.FALL_Z or tilted beyond robots.FALL_TILT, or a part other than the feet
    and the glove bearing weight on the ground, its ground forces averaging more than robots.SUPPORT_N over the last
    robots.SUPPORT_S, 50 physics steps; World._falls): the fallen
    robot's motors in the damping state (sport.toml [falls]: kp 0, kd 8 on all 29 motors) until it is stood up
    where it is, GETUP_S later.
Hooks for the sport's other physics (subclasses or mixins; each is a no-op here):
  * _setup_physics(): once, before the CUDA graph is captured (batch model fields per world: eq_data, ...);
  * _pre_physics(): before each physics step (forces into xfrc_applied / qfrc_applied);
  * _post_physics(): after each physics step (impulses, welds, contact events: emit());
  * _post_control(): after each control step (the umpire's calls);
  * _placed(ids): after place() put worlds ids in their places (the parts' own state of those worlds).
Events: ev (N, NEV) bool, this control step's events of each world (EV names them); ev_n (N, NEV) the world's
physics step of the first one; ev_who (N, NEV) a bitmask of the robots in them (bit i: robot i). emit() sets them.

What is not the match: float32 for the robots and MuJoCo Warp instead of MuJoCo C (the official twin's parity);
the condim-6 pairs of the ball with the fence and the net get a rolling friction of 1e-5 (0 in the match: MuJoCo
Warp's NaN risk, docs/gpu_training_kit.md section 7); no walking policy (the match's players have none either),
no camera images.
"""
from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.dirname(HERE), "/opt/ro/sim", "/opt/robot/lib",
           os.path.abspath(os.path.join(HERE, "..", "..", ".."))):
    # the seat: field.py / robot_model.py in /opt/ro/sim, bodies.gpu in /opt/robot/lib; a checkout: the sport
    # directory and the repository root
    if (os.path.isfile(os.path.join(_p, "field.py")) or os.path.isdir(os.path.join(_p, "bodies", "gpu"))) \
            and _p not in sys.path:
        sys.path.append(_p)

from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)
from bodies.gpu.chain import Chain  # noqa: E402

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import bodies  # noqa: E402
_LIBRARY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(bodies.__file__)))), "bodies")
if os.path.isdir(_LIBRARY) and _LIBRARY not in bodies.__path__:   # the seat: the kit is /opt/robot/lib/bodies, the
    bodies.__path__.append(_LIBRARY)                             # robot library robot_model.py loads /opt/robot/bodies

import field as F  # noqa: E402
import robot_model as RM  # noqa: E402

SEAT = HERE if os.path.isfile(os.path.join(HERE, "g1_field_twin.xml")) else os.path.dirname(HERE)   # the seat: /opt/ro
MODEL = os.path.join(SEAT, "g1_field_twin.xml")
CHAINS = {"batter": os.path.join(SEAT, "g1_batter_chain.json"), "fielder": os.path.join(SEAT, "g1_fielder_chain.json")}
NR = RM.N                                            # robots per world (9)
NJ = 29                                              # joints per robot (Unitree's order)
ROLE = ["batter" if RM.role(i) == RM.BATTER else "fielder" for i in range(NR)]
CONTROL_DT = 0.02
FALL_Z, FALL_TILT = 0.20, math.radians(60)           # robots.FALL_Z, FALL_TILT (robots.py: World.down)
SUPPORT_N, SUPPORT_S = 0.25 * 9.81 * 33.3, 0.1       # N, s: robots.SUPPORT_N, SUPPORT_S (World.down)
GETUP_S = 3.0                                        # world.GETUP_S
DAMP_KD = 8.0                                        # sport.toml [falls] kd_n_m_s_rad
PARK = (-40.0, -20.0, 3.0, 3.0)                      # m: parked slot k at (x, y0 + k dy), z above its stand height
BALL_AWAY = (F.BACKSTOP - 1.0, 0.0)                  # m: the ball at rest behind the backstop net (out of play)
BAT_AWAY = (F.BACKSTOP - 1.0, 1.5, RM.BAT["r"]["barrel"] + 0.005)   # world.World.drop_bat: laid behind the backstop
BAT_DOWN = (0.7071068, 0.7071068, 0.0, 0.0)          # world.BAT_DOWN: lying, its axis along y

# the events (ev columns). B (seat/ball_gpu.py) emits the ball's; A (this file, seat/umpire_gpu.py) the rest
EVENTS = (
    # the ball's physics (ball_gpu): who: the robot (bat: the batter's slot)
    "bat",            # the ball off the bat (ball.impact)
    "catch",          # into a glove or a throwing hand (hands.py)
    "transfer",       # glove to throwing hand
    "release",        # out of the hand (a throw or a pitch)
    "slip",           # out of a hold by itself
    "drop",           # dropped (the holder fell)
    "ball_ground", "ball_fence", "ball_net", "ball_robot",   # the ball touching it (ball_robot: who)
    # the robots (this file)
    "fall", "up", "bump",
    # the umpire (umpire_gpu): calls
    "pitch", "strike", "ball", "foul_tip", "hit_by_pitch", "in_play", "fair", "foul", "fly_caught", "home_run",
    "ground_rule_double", "base_touched", "force_out", "tag_out", "run",
)
EV = {k: i for i, k in enumerate(EVENTS)}
NEV = len(EVENTS)


def merge_chains(chains: list, prefixes: list) -> Chain:
    """One chain of several robots in one model: the joints and actuators of robot i named prefixes[i] + name, every
    per-joint number concatenated in that order (the twin's chain is element-wise per joint, so each robot runs its
    own role's chain). The scalar settings must agree."""
    c0 = chains[0]
    for c in chains[1:]:
        for f in ("control_dt", "physics_dt", "latency_physics_steps", "gains", "feedforward", "velocity_targets",
                  "damping"):
            if getattr(c, f) != getattr(c0, f):
                raise ValueError(f"chains differ in {f}")

    def cat(f):
        xs = [getattr(c, f) for c in chains]
        if all(x is None for x in xs):
            return None
        if any(x is None for x in xs):
            raise ValueError(f"{f} set in some chains only")
        return np.concatenate([np.asarray(x) for x in xs])

    def catd(f):
        xs = [getattr(c, f) for c in chains]
        if all(x is None for x in xs):
            return None
        return {k: np.concatenate([np.asarray(x[k]) for x in xs]) for k in xs[0]}

    out = Chain(body=c0.body, revision=c0.revision,
                joints=[p + j for c, p in zip(chains, prefixes) for j in c.joints],
                actuators=[p + a for c, p in zip(chains, prefixes) for a in c.actuators],
                control_dt=c0.control_dt, physics_dt=c0.physics_dt, latency_physics_steps=c0.latency_physics_steps,
                lo=cat("lo"), hi=cat("hi"), kp=cat("kp"), kd=cat("kd"), tau_max=cat("tau_max"),
                envelope=catd("envelope"), agent=[a for c in chains for a in c.agent],
                rate_limit_rad_s=cat("rate_limit_rad_s"), gains=c0.gains, kp_max=cat("kp_max"), kd_max=cat("kd_max"),
                feedforward=c0.feedforward, velocity_targets=c0.velocity_targets,
                gravity_comp=[g for c in chains for g in c.gravity_comp], hold_q=cat("hold_q"),
                hold_kp=cat("hold_kp"), hold_kd=cat("hold_kd"), torque_rate_nm_s=cat("torque_rate_nm_s"),
                sensing=catd("sensing"), rest_q=cat("rest_q"), base_z=c0.base_z, damping=c0.damping,
                inertia=cat("inertia"), source=c0.source, prefix="")
    return out


def field_chain(chains: dict | None = None, sensing: bool = True) -> tuple[Chain, list]:
    """The nine robots' chain (merge_chains of each slot's role chain) and the role chains in slot order; sensing
    False: the joint sensing off (the strict parity trials)."""
    paths = chains or CHAINS
    role = {r: Chain.from_json(p) for r, p in paths.items()}
    if not sensing:
        for c in role.values():
            c.sensing = None
    per = [role[ROLE[i]] for i in range(NR)]
    return merge_chains(per, [RM.prefix(i) for i in range(NR)]), per


def placing() -> dict:
    """The match's placing of a pitch with the bases empty (match.py; field.py): the batter at field.BATTER_SPOT, the
    pitcher at field.MOUND, the fielders at field.default_stations() (first, short, centre) facing home, the catcher
    at field.CATCHER; the runners' slots parked. pos (9, 3) (z: nan, the role's stand height), yaw (9,), parked (9,)."""
    pos = np.full((NR, 3), np.nan)
    yaw = np.zeros(NR)
    parked = np.zeros(NR, bool)
    x, y, a = F.BATTER_SPOT
    pos[RM.BATTER, :2], yaw[RM.BATTER] = (x, y), a
    x, y, a = F.MOUND
    pos[RM.PITCHER, :2], yaw[RM.PITCHER] = (x, y), a
    for i, (x, y) in zip(RM.FIELDERS, F.default_stations()):
        pos[i, :2], yaw[i] = (x, y), math.atan2(-y, -x)
    x, y, a = F.CATCHER
    pos[RM.CATCHER, :2], yaw[RM.CATCHER] = (x, y), a
    for i in RM.OFFENCE[1:]:
        parked[i] = True
    return {"pos": pos, "yaw": yaw, "parked": parked}


def qaxis_z(q: torch.Tensor) -> torch.Tensor:
    """The z axis (..., 3) of quaternions q (..., 4) wxyz."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def hand_geoms(m) -> dict:
    """{geom: (robot, side)} of the defence robots' holding geoms: the glove's leather (side 0) and the throwing
    hand's box (side 1)."""
    out = {}
    for i in RM.DEFENCE:
        for side, names in ((0, RM.GLOVE_GEOMS), (1, ("hand",))):
            for n in names:
                out[m.geom(RM.prefix(i) + n).id] = (i, side)
    return out


def body_points(m, i: int, stride: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robot i's collision surface as points in their bodies' frames: every stride-th vertex of its collision meshes,
    points on its cylinders' surfaces and its boxes' corners (radius 0), its spheres' centres and its capsules' axes
    (their radius). (points (P, 3), bodies (P,),
    radii (P,))."""
    T_ = mujoco.mjtGeom
    pts, bod, rad = [], [], []
    root = m.body(RM.prefix(i) + "pelvis").id
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        a = b
        while a not in (0, root):
            a = int(m.body_parentid[a])
        if a != root or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        t = int(m.geom_type[g])
        if t == T_.mjGEOM_MESH:
            k = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]][::stride]
            r = np.zeros(len(v))
        elif t == T_.mjGEOM_SPHERE:
            v, r = np.zeros((1, 3)), np.array([m.geom_size[g][0]])
        elif t == T_.mjGEOM_CAPSULE:                     # a swept sphere: its axis with the radius
            h = m.geom_size[g][1]
            v = np.stack([np.zeros(9), np.zeros(9), np.linspace(-h, h, 9)], 1)
            r = np.full(9, m.geom_size[g][0])
        elif t == T_.mjGEOM_CYLINDER:                    # its surface: the side and the two end discs
            rr, h = m.geom_size[g][0], m.geom_size[g][1]
            a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            side = [(rr * np.cos(x), rr * np.sin(x), z) for x in a for z in np.linspace(-h, h, 5)]
            ends = [(f * rr * np.cos(x), f * rr * np.sin(x), z) for x in a for f in (0.33, 0.67) for z in (-h, h)]
            v = np.array(side + ends + [(0, 0, -h), (0, 0, h)])
            r = np.zeros(len(v))
        elif t == T_.mjGEOM_BOX:
            v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
            r = np.zeros(8)
        else:
            continue
        pts.append(m.geom_pos[g] + v @ R.T)
        bod.append(np.full(len(v), b))
        rad.append(r)
    return np.concatenate(pts), np.concatenate(bod), np.concatenate(rad)


def placed_qpos(m, role_chains: list) -> np.ndarray:
    """A qpos of the field model as placing() places it (numpy): each robot at its role chain's rest pose and stand
    height, the parked ones PARK[2] above the ground off the field, the ball at rest out of play (BALL_AWAY)."""
    q = m.qpos0.copy()
    P = placing()
    for i, c in enumerate(role_chains):
        jn = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, RM.prefix(i) + "pelvis")
        a = int(m.jnt_qposadr[m.body_jntadr[jn]])
        x, y = P["pos"][i, :2]
        z = c.base_z
        if P["parked"][i]:
            x, y, z = PARK[0], PARK[1] + i * PARK[3], z + PARK[2]
        h = 0.5 * P["yaw"][i]
        q[a:a + 7] = (x, y, z, math.cos(h), 0.0, 0.0, math.sin(h))
        for j, v in zip(c.joints, c.rest_q):
            q[m.jnt_qposadr[m.joint(RM.prefix(i) + j).id]] = v
    b = int(m.jnt_qposadr[m.body_jntadr[m.body("ball").id]])
    q[b:b + 7] = (BALL_AWAY[0], BALL_AWAY[1], float(m.geom_size[m.geom("ball").id][0]), 1.0, 0.0, 0.0, 0.0)
    b = int(m.jnt_qposadr[m.body_jntadr[m.body(RM.BAT_P + "bat").id]])
    q[b:b + 7] = (*BAT_AWAY, *BAT_DOWN)
    return q


class FieldTwin(T.GpuTwin):
    """num_envs copies of the match's field (module docstring). model: seat/g1_field_twin.xml; chains: {"batter":
    path, "fielder": path} (the role chains). Robot i's rows are columns i*29 .. i*29+28 of the merged chain (its
    role's numbers); rows, qd, tau, kp and kd may be (N, 9, 29) or (N, 261).

    State per world: root_pos / root_quat / root_lin_vel / root_ang_vel (N, 9, ...), joint_pos / joint_vel (N, 9, 29),
    ball_pos / ball_vel / ball_spin (N, 3), parked (N, 9), fallen (N, 9), n_phys (N,) physics steps since the
    world's placing, k (N,) control steps (the twin's)."""

    def __init__(self, model=MODEL, chains: dict | None = None, num_envs: int = 256, device: str = "cuda:0",
                 nconmax: int | None = None, njmax: int | None = None, seed: int = 0, graph: bool = True,
                 sensing: bool = True):
        self._ready = False
        m = T.load_model(model)
        chain, self.role_chains = field_chain(chains, sensing)
        q_ref = m.qpos0.copy()                        # the compiled reference (hinges turn by qpos - qpos0)
        m.qpos0[:] = placed_qpos(m, self.role_chains)  # the model's qpos0 stacks the robots on each other (1900
        # contacts): the base sizes its buffers from this pose (and self.qpos0, a placing's start, is it); the models'
        # reference is restored right after
        if nconmax is None:
            nconmax = 48 * NR                         # standing robots: about 8 contacts each; generous
        if njmax is None:
            njmax = 6 * nconmax
        super().__init__(m, chain, num_envs=num_envs, device=device, prefix="", nconmax=nconmax, njmax=njmax,
                         seed=seed, graph=False)
        m, dev, N = self.m, self.dev, self.n_envs
        m.qpos0[:] = q_ref
        self.wm.qpos0.assign(wp.array(np.broadcast_to(q_ref, self.wm.qpos0.shape).astype(np.float32),
                                      dtype=self.wm.qpos0.dtype, device=self.wp_device))
        self.has_root = False                         # the base's single-root paths off: nine roots here
        L = torch.long
        free = {int(m.jnt_bodyid[j]): j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}

        def q7v6(body):
            j = free[m.body(body).id]
            return (int(m.jnt_qposadr[j]) + torch.arange(7, device=dev), int(m.jnt_dofadr[j]) + torch.arange(6, device=dev))

        rq, rv = zip(*[q7v6(RM.prefix(i) + "pelvis") for i in range(NR)])
        self.root_q, self.root_v = torch.stack(rq), torch.stack(rv)            # (9, 7), (9, 6)
        self.ball_body = m.body("ball").id
        self.ball_geom = m.geom("ball").id
        self.ball_q, self.ball_v = q7v6("ball")
        self.ball_r = float(m.geom_size[self.ball_geom][0])
        self.bat_body = m.body(RM.BAT_P + "bat").id
        self.bat_q, self.bat_v = q7v6(RM.BAT_P + "bat")
        self.bat_eqs = torch.tensor([m.equality(RM.prefix(i) + s).id for i in RM.OFFENCE for s in ("bat_left", "bat_right")],
                                    device=dev, dtype=L)        # the offence slots' bat equalities (ball_gpu: arm_bat)
        self.pelvis = torch.tensor([m.body(RM.prefix(i) + "pelvis").id for i in range(NR)], device=dev, dtype=L)
        self.jq9, self.jv9 = self.jq.view(NR, NJ), self.jv.view(NR, NJ)
        self.robot_dofs = torch.cat([self.root_v, self.jv9], 1)                # (9, 35)
        self.robot_qs = torch.cat([self.root_q, self.jq9], 1)                  # (9, 36)
        self.rest9 = self.rest.view(NR, NJ)
        self.base_z9 = torch.tensor([c.base_z for c in self.role_chains], device=dev)
        self.robot_of_body = torch.full((m.nbody,), -1, dtype=L, device=dev)  # body -> its robot (-1: none)
        for i in range(NR):
            r = m.body(RM.prefix(i) + "pelvis").id
            for b in range(m.nbody):
                a = b
                while a not in (0, r):
                    a = int(m.body_parentid[a])
                if a == r:
                    self.robot_of_body[b] = i
        self.robot_of_geom = self.robot_of_body[torch.as_tensor(m.geom_bodyid, device=dev, dtype=L)]
        self.hand_owner = torch.full((m.ngeom,), -1, dtype=L, device=dev)   # holding geoms: robot, side (hand_geoms)
        self.hand_side = torch.full((m.ngeom,), -1, dtype=L, device=dev)
        for g, (i, sd) in hand_geoms(m).items():
            self.hand_owner[g], self.hand_side[g] = i, sd
        t = wp.to_torch
        self.xquat = t(self.wd.xquat)
        self.xfrc_applied, self.qfrc_applied = t(self.wd.xfrc_applied), t(self.wd.qfrc_applied)
        self.eq_active = t(self.wd.eq_active)
        z9 = lambda dt=torch.bool: torch.zeros(N, NR, dtype=dt, device=dev)  # noqa: E731
        self.parked, self.fallen = z9(), z9()
        self._any_parked = False
        self.fell_at = z9(L)                          # the physics step of each robot's fall
        self.park_pose = torch.zeros(N, NR, 36, dtype=self.qpos.dtype, device=dev)
        self.n_phys = torch.zeros(N, dtype=L, device=dev)
        self.sub_i = 0                                # physics steps done in this control step
        self.ev = torch.zeros(N, NEV, dtype=torch.bool, device=dev)
        self.ev_n = torch.full((N, NEV), -1, dtype=L, device=dev)
        self.ev_who = torch.zeros(N, NEV, dtype=L, device=dev)
        self.bit = 1 << torch.arange(NR, device=dev, dtype=L)                  # robot i's bit in ev_who
        self.cos_tilt = math.cos(FALL_TILT)
        # the support rule (World.down, World._ground_support): per geom the robot whose part other than its feet and
        # its glove it is (World.kind_nf), else -1; the ground forces on those parts per control step, 0.1 s of them
        foot = torch.zeros(m.nbody, dtype=torch.bool, device=dev)
        for i in range(NR):
            for s in ("left", "right"):
                foot[m.body(f"{RM.prefix(i)}{s}_ankle_roll_link").id] = True
        nf = self.robot_of_geom.clone()
        nf[foot[torch.as_tensor(m.geom_bodyid, device=dev, dtype=L)]] = -1
        nf[torch.as_tensor(m.geom_contype, device=dev) == 0] = -1
        nf[self.hand_side == 0] = -1                  # the glove's; the throwing hand counts
        self.not_feet_of = nf
        self.ground = m.geom("ground").id
        self.con_geom, self.con_wid = t(self.wd.contact.geom).view(-1, 2), t(self.wd.contact.worldid)
        self.con_efc, self.efc_force, self.nacon = t(self.wd.contact.efc_address), t(self.wd.efc.force), t(self.wd.nacon)
        self.support_acc = z9(torch.float32)          # this control step's sum over its physics steps
        self.support = torch.zeros(N, NR, int(round(SUPPORT_S / self.c.control_dt)), device=dev)  # the mean of each step
        self._setup_physics()
        if graph:
            self._capture()
        self._ready = True
        self.place()

    # ------------------------------------------------------------------ hooks (module docstring)
    def _setup_physics(self):
        pass

    def _pre_physics(self):
        pass

    def _post_physics(self):
        pass

    def _post_control(self):
        pass

    def _placed(self, ids):
        pass

    def _capture(self):
        """(Re)capture MuJoCo Warp's step as a CUDA graph (after the model's batched fields are in place)."""
        self.graph = None
        if not (self.wp_device.is_cuda and wp.is_mempool_enabled(self.wp_device)):
            return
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

    def emit(self, name: str, mask: torch.Tensor, who: torch.Tensor | None = None):
        """Event `name` in the worlds of mask (N,) bool this physics step; who: (N,) the robot in it (-1: none), OR'ed
        into ev_who as its bit. ev_n keeps the physics step of the first one in this control step."""
        c = EV[name]
        new = mask & ~self.ev[:, c]
        self.ev_n[:, c] = torch.where(new, self.n_phys, self.ev_n[:, c])
        self.ev[:, c] |= mask
        if who is not None:
            w = torch.where(mask & (who >= 0), self.bit[who.clamp(0, NR - 1)], 0)
            self.ev_who[:, c] |= w

    # ------------------------------------------------------------------ rows of nine robots
    def _flat(self, x):
        if x is None:
            return None
        x = torch.as_tensor(x, dtype=torch.float32, device=self.dev)
        return x.reshape(*x.shape[:-2], NR * NJ) if x.dim() >= 2 and tuple(x.shape[-2:]) == (NR, NJ) else x

    def limit(self, rows, qd=None, tau=None, kp=None, kd=None):
        super().limit(rows, qd, tau, kp, kd)
        f = self.fallen.repeat_interleave(NJ, 1)                     # D15: the damping state while down
        if bool(f.any()):
            self.kp_row = torch.where(f, 0.0, self.kp_row)
            self.kd_row = torch.where(f, DAMP_KD, self.kd_row)
            self.qd_row = torch.where(f, 0.0, self.qd_row)
            self.ff_row = torch.where(f, 0.0, self.ff_row)

    def step(self, rows, n: int = 1, qd=None, tau=None, kp=None, kd=None) -> dict:
        rows, qd, tau, kp, kd = (self._flat(x) for x in (rows, qd, tau, kp, kd))
        for _ in range(int(n)):
            with self._in():
                self.ev.zero_()
                self.ev_n.fill_(-1)
                self.ev_who.zero_()
                self.sub_i = 0
            super().step(rows, 1, qd, tau, kp, kd)
            with self._in():
                self._falls()
                self._post_control()
            self._out()
        return self.state()

    def _phys(self):
        with self._in():
            self._pre_physics()
        super()._phys()
        with self._in():
            self.n_phys += 1
            self._ground_support()
            self._freeze()
            self._post_physics()
            self.sub_i += 1

    def _freeze(self):
        """The parked robots back where they were put, still (g1team.Players.freeze; no host sync)."""
        if self._any_parked:
            p = self.parked[..., None]
            self.qpos[:, self.robot_qs] = torch.where(p, self.park_pose, self.qpos[:, self.robot_qs])
            self.qvel[:, self.robot_dofs] = torch.where(p, 0.0, self.qvel[:, self.robot_dofs])

    def _ground_support(self):
        """World._ground_support: this physics step's ground forces (the contacts' normal forces: the first row of the
        elliptic cone's) on each robot's parts other than its feet and its glove, added to support_acc."""
        n = min(int(self.nacon[0]), self.con_geom.shape[0])
        g = self.con_geom[:n].long()
        other = torch.where(g[:, 0] == self.ground, g[:, 1], torch.where(g[:, 1] == self.ground, g[:, 0], -1))
        who = self.not_feet_of[other.clamp_min(0)]
        adr = self.con_efc[:n, 0].long()
        hit = (other >= 0) & (who >= 0) & (adr >= 0)              # adr -1: a contact outside its margin, no force
        if bool(hit.any()):
            w = self.con_wid[:n][hit].long()
            self.support_acc.index_put_((w, who[hit]), self.efc_force[w, adr[hit]].float().abs(), accumulate=True)

    def _falls(self):
        """World._falls: a robot down (World.down) has fallen (event fall; its motors damped from the next control step),
        stood up where it is GETUP_S later (event up)."""
        pz = self.xpos[:, self.pelvis, 2].float()
        qw = self.xquat[:, self.pelvis].float()
        up = 1 - 2 * (qw[..., 1] ** 2 + qw[..., 2] ** 2)                       # the pelvis's z axis, its z
        self.support = self.support.roll(1, dims=-1)
        self.support[..., 0] = self.support_acc / self.sub
        self.support_acc.zero_()
        down = ((pz < FALL_Z) | (up < self.cos_tilt) | (self.support.mean(-1) > SUPPORT_N)) & ~self.parked
        new = down & ~self.fallen
        if bool(new.any()):
            self.fell_at = torch.where(new, self.n_phys[:, None], self.fell_at)
            self.fallen |= new
            for i in torch.nonzero(new.any(0)).flatten().tolist():
                self.emit("fall", new[:, i], torch.full_like(self.n_phys, i))
        h = self.c.physics_dt
        rise = self.fallen & ((self.n_phys[:, None] - self.fell_at) * h >= GETUP_S - 1e-9)
        if bool(rise.any()):
            ids = torch.nonzero(rise.any(1)).flatten()
            for w in ids.tolist():
                rs = torch.nonzero(rise[w]).flatten()
                rp = self.qpos[w][self.root_q[rs]].float()
                qw = rp[:, 3:]
                yaw = torch.atan2(2 * (qw[:, 0] * qw[:, 3] + qw[:, 1] * qw[:, 2]), 1 - 2 * (qw[:, 2] ** 2 + qw[:, 3] ** 2))
                self._put(torch.tensor([w], device=self.dev), rs, rp[None, :, :2], yaw[None], None)
                self.fallen[w, rs] = False
                self.support[w, rs] = 0.0
                for i in rs.tolist():
                    self.emit("up", torch.arange(self.n_envs, device=self.dev) == w,
                              torch.full_like(self.n_phys, i))

    # ------------------------------------------------------------------ placing
    def _put(self, ids, robots, xy, yaw, q):
        """Robots `robots` (r,) of worlds ids (k,) standing at xy (k, r, 2) facing yaw (k, r), joints q (k, r, 29) or
        their role's rest, at rest, the soles at the role's stand height; their rows at that pose, the platform's
        gains, no feed-forward."""
        k, r = len(ids), len(robots)
        qj = self.rest9[robots].expand(k, r, NJ) if q is None else q
        pose = torch.zeros(k, r, 7, device=self.dev)
        pose[..., :2] = xy
        pose[..., 2] = self.base_z9[robots]
        pose[..., 3:] = T.yaw_quat(yaw.reshape(-1)).reshape(k, r, 4)
        W = ids[:, None, None]
        self.qpos[W, self.root_q[robots][None]] = pose.to(self.qpos.dtype)
        self.qpos[W, self.jq9[robots][None]] = qj.to(self.qpos.dtype)
        self.qvel[W, self.robot_dofs[robots][None]] = 0.0
        cols = (robots[:, None] * NJ + torch.arange(NJ, device=self.dev)).reshape(-1)
        Wc = ids[:, None]
        self.row[Wc, cols] = qj.reshape(k, -1).float()
        self.qd_row[Wc, cols] = 0.0
        self.ff_row[Wc, cols] = 0.0
        self.kp_row[Wc, cols] = self.kp0[cols]
        self.kd_row[Wc, cols] = self.kd0[cols]
        self.tau[Wc, cols] = 0.0
        self.meas_q[Wc, cols] = qj.reshape(k, -1).float()
        self.meas_qd[Wc, cols] = 0.0
        self.ring[:, Wc, cols] = self._pack()[Wc, cols]

    def place(self, ids=None, pos=None, yaw=None, q=None, parked=None) -> dict:
        """Worlds ids (default all) placed: robot i's pelvis at pos[..., i, :2] (k, 9, 3) or (9, 3), z the role's
        stand height, facing yaw (k, 9) or (9,), joints q (k, 9, 29) or (9, 29) (default the role's rest pose), at
        rest; parked (k, 9) or (9,) bool: those robots parked off the field (World.park); defaults: placing(). The
        ball at rest out of play (BALL_AWAY), the bat laid behind the backstop with its equalities off (BAT_AWAY: the
        bat module's _placed arms it, ball_gpu.arm_bat), the events, falls and physics step counts cleared."""
        dev = self.dev
        if not self._ready:                           # the base's __init__: placed once everything is set up
            return {}
        ids = torch.arange(self.n_envs, device=dev) if ids is None else torch.as_tensor(ids, device=dev).long().reshape(-1)
        k = len(ids)
        P = placing()
        tt = lambda x, d=torch.float32: torch.as_tensor(x, dtype=d, device=dev)  # noqa: E731
        pos = tt(P["pos"] if pos is None else pos).expand(k, NR, 3)
        yaw = tt(P["yaw"] if yaw is None else yaw).expand(k, NR)
        park = tt(P["parked"] if parked is None else parked, torch.bool).expand(k, NR)
        qj = None if q is None else tt(q).expand(k, NR, NJ)
        with self._in():
            self.qpos[ids] = self.qpos0.expand(k, -1)
            self.qvel[ids] = 0.0
            self.qacc_warmstart[ids] = 0.0
            self.ctrl[ids] = 0.0
            self.xfrc_applied[ids] = 0.0
            self.qfrc_applied[ids] = 0.0
            allr = torch.arange(NR, device=dev)
            self._put(ids, allr, pos[..., :2], yaw, qj)
            # parked: the same pose, PARK[2] above the ground off the field, frozen (no contacts there)
            kk = torch.arange(NR, device=dev, dtype=torch.float32)
            pk = torch.stack([torch.full_like(kk, PARK[0]), PARK[1] + kk * PARK[3], self.base_z9 + PARK[2]], -1)
            rq = self.root_q
            cur = self.qpos[ids][:, rq[:, :3]]
            self.qpos[ids[:, None, None], rq[None, :, :3]] = torch.where(park[..., None], pk.to(cur.dtype), cur)
            self.parked[ids] = park
            self._any_parked = bool(self.parked.any())
            self.park_pose[ids] = self.qpos[ids][:, self.robot_qs]
            self.fallen[ids] = False
            self.fell_at[ids] = 0
            self.support[ids], self.support_acc[ids] = 0.0, 0.0
            self.held_until[ids] = self.k[ids]
            self.n_phys[ids] = 0
            self.ev[ids] = False
            self.ev_n[ids] = -1
            self.ev_who[ids] = 0
            self.put_ball(ids, (BALL_AWAY[0], BALL_AWAY[1], self.ball_r))
            self.eq_active[ids[:, None], self.bat_eqs[None]] = False
            self.qpos[ids[:, None], self.bat_q[None, :3]] = torch.tensor(BAT_AWAY, dtype=self.qpos.dtype, device=dev)
            self.qpos[ids[:, None], self.bat_q[None, 3:]] = torch.tensor(BAT_DOWN, dtype=self.qpos.dtype, device=dev)
            self.qvel[ids[:, None], self.bat_v[None]] = 0.0
            self._placed(ids)
            with wp.ScopedDevice(self.wp_device):
                mjw.forward(self.wm, self.wd)
            st = self.state()
        self._out()
        return st

    def put_state(self, ids, qpos, qvel=None, eq_active=None, parked=None):
        """Worlds ids set to a full state (state transfer: e.g. the match world's, or another world's): qpos (k, nq),
        qvel (k, nv) (default 0), eq_active (k, neq) (default as they are), parked (k, 9) (default none: a parked
        robot is frozen where qpos has it, which must be clear of everything); each robot's rows its joints now, the
        platform's gains, no feed-forward; the events, falls and physics step counts cleared. The other modules' own
        state (a hold, the bat's slot) is theirs to set (eq_active carries the bat's and the holds' equalities)."""
        dev = self.dev
        ids = torch.as_tensor(ids, device=dev).long().reshape(-1)
        k = len(ids)
        with self._in():
            self.qpos[ids] = torch.as_tensor(qpos, dtype=self.qpos.dtype, device=dev).expand(k, -1)
            self.qvel[ids] = 0.0 if qvel is None else torch.as_tensor(qvel, dtype=self.qvel.dtype, device=dev).expand(k, -1)
            if eq_active is not None:
                self.eq_active[ids] = torch.as_tensor(eq_active, device=dev).to(self.eq_active.dtype).expand(k, -1)
            self.qacc_warmstart[ids] = 0.0
            self.xfrc_applied[ids] = 0.0
            self.qfrc_applied[ids] = 0.0
            qj = self.qpos[ids][:, self.jq].float()
            cols = torch.arange(NR * NJ, device=dev)
            self.row[ids] = qj
            self.qd_row[ids], self.ff_row[ids], self.tau[ids] = 0.0, 0.0, 0.0
            self.kp_row[ids], self.kd_row[ids] = self.kp0, self.kd0
            self.meas_q[ids], self.meas_qd[ids] = qj, 0.0
            self.ring[:, ids[:, None], cols[None]] = self._pack()[ids]
            self.parked[ids] = False if parked is None else torch.as_tensor(parked, device=dev).bool().expand(k, NR)
            self._any_parked = bool(self.parked.any())
            self.park_pose[ids] = self.qpos[ids][:, self.robot_qs]
            self.fallen[ids] = False
            self.fell_at[ids] = 0
            self.support[ids], self.support_acc[ids] = 0.0, 0.0
            self.n_phys[ids] = 0
            self.ev[ids], self.ev_n[ids], self.ev_who[ids] = False, -1, 0
            with wp.ScopedDevice(self.wp_device):
                mjw.forward(self.wm, self.wd)
        self._out()

    def reset(self, env_ids=None, **kw) -> dict:
        return self.place(env_ids, **kw)

    def put_ball(self, ids, pos, vel=(0.0, 0.0, 0.0), spin=(0.0, 0.0, 0.0)):
        """The ball of worlds ids free at pos (k, 3) or (3,), velocity vel, spin (rad/s, world frame) (World.put_ball;
        a hold's release is the ball module's)."""
        ids = torch.as_tensor(ids, device=self.dev).long().reshape(-1)
        k = len(ids)
        tt = lambda x: torch.as_tensor(x, dtype=self.qpos.dtype, device=self.dev).expand(k, 3)  # noqa: E731
        self.qpos[ids[:, None], self.ball_q[None, :3]] = tt(pos)
        self.qpos[ids[:, None], self.ball_q[None, 3:]] = torch.tensor([1.0, 0, 0, 0], dtype=self.qpos.dtype,
                                                                      device=self.dev)
        self.qvel[ids[:, None], self.ball_v[None, :3]] = tt(vel)
        self.qvel[ids[:, None], self.ball_v[None, 3:]] = tt(spin)

    # ------------------------------------------------------------------ reading the worlds
    def state(self) -> dict:
        N = self.n_envs
        q, v = self.qpos, self.qvel
        rq, rv = self.root_q, self.root_v
        return dict(joint_pos=q[:, self.jq9].float(), joint_vel=v[:, self.jv9].float(), row=self.row.view(N, NR, NJ),
                    tau=self.tau.view(N, NR, NJ), step=self.k, saturated=self.saturated,
                    root_pos=q[:, rq[:, :3]].float(), root_quat=q[:, rq[:, 3:]].float(),
                    root_lin_vel=v[:, rv[:, :3]].float(), root_ang_vel=v[:, rv[:, 3:]].float(),
                    ball_pos=q[:, self.ball_q[:3]].float(), ball_vel=v[:, self.ball_v[:3]].float(),
                    ball_spin=v[:, self.ball_v[3:]].float(), parked=self.parked, fallen=self.fallen,
                    n_phys=self.n_phys, ev=self.ev)

    def robot_site(self, i: int, name: str) -> torch.Tensor:
        return self.site_pos(RM.prefix(i) + name)

    def robot_body(self, i: int, name: str) -> torch.Tensor:
        return self.body_pos(RM.prefix(i) + name)

    def info(self) -> dict:
        out = super().info()
        out.update(robots=NR, nv=int(self.m.nv), ngeom=int(self.m.ngeom))
        return out


__all__ = ["FieldTwin", "EVENTS", "EV", "NEV", "merge_chains", "field_chain", "placing", "MODEL", "CHAINS",
           "hand_geoms", "qaxis_z", "body_points"]
