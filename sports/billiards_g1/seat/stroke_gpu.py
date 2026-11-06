"""stroke_gpu: the match's stroke stage, batched with the official twin of your G1 (bodies/gpu/twin.py), on the GPU if
the machine has one, else on Warp's CPU device (much slower). An optional Engineer tool: the twin alone is your robot without a cue; this module adds everything of the stroke scene,
built by the stroke stage's own code (stage.py: world_xml, the holds, the checks), so the model and the numbers are the
match's: the cue in the right hand, the bridge (the hand's V block or the rest) in the left, the pool table (its bed
down to the floor and the four rails: the robot can lean on them and bump into them) and the 16 balls. A world ends
where the cue tip meets the cue ball; the table after that is pooltool's (CPU): table_batch.py plays it.

Run it with the kit's Python (/opt/train/bin/python):

    import sys; sys.path.insert(0, "/opt/robot")
    import stroke_gpu as SG                          # torch first (the kit's import-order rule), then the stage
    tw = SG.StrokeTwin("cloth", num_envs=4096)       # one bridge (and cue extender) per twin: one model (no GPU: few worlds)
    tw.place(ids, stance, pos, grip_m=None)          # the robot in CARRY at stance (x, y, yaw rad), the balls at pos
    st = tw.step(rows, qd=qd, tau=tau, kp=kp, kd=kd) # one 10 ms control step of the stroke (the stage's plan columns)
    tw.end, tw.measure, tw.touch, tw.fault           # how each world's stroke ended, the cue at contact, the fouls
    tw.result(i)                                     # world i's stroke as stage.run returns it (for table_batch.py)

What runs as in the match (stage.World.place and World.run), per world:
  * the scene: stage.world_xml(bridge, ext_m) compiled as the match compiles it (the table, the rails, the cue, the
    bridge, the groove's and the held tools' contact pairs, the welds and the pivot); the chain of g1_chain.json drives
    the robot's 29 joints (bodies/gpu/chain.py: the match's arbiter and servo);
  * place(): the robot standing ready in CARRY (the stage's settled pose for the bridge and the grip: stage.World.ready,
    on the CPU in this process) carried to the stance as World.place carries it, the cue and the bridge put in the hands
    by their welds (kit.grip.place), the right hand's grip loosened to the pivot inside the sleeve's ring
    (World.loosen), the finger of the hand bridges open; then the arbiter holds CARRY at stage.READY_GAINS for its plan
    interval (World._ready_up: those control steps are the twin's, your rows start after them);
  * every control step: the cue seated in the V (World.seated) closes the finger over it and opens the sleeve's ring
    (World.loosen); your row through the chain; every 1 ms physics step after it: the bridge's normal force on the table
    (World._bridge_load), the dome meeting the cue ball (|dome centre - ball centre| = R + TIP_R, interpolated inside
    the step: World._measure; the stroke ends there with in_groove and bridge_load_n), a robot / cue / bridge part
    touching a ball (World._touches, MuJoCo Warp's own collision of the parts with the balls in a copy of the scene
    where nothing else collides), a fall (World._fallen: the pelvis below FALL_Z, the trunk tilted past 60 deg, or
    more than FALL_N borne where D16 allows none, over FALL_S);
  * the fouls of the stroke (eightball.stroke_fault, in the same order): a touched ball, no contact (a fall, or none
    within cap_s), the cue not in the V at contact, the bridge not bearing on the table (BRIDGE_LOAD_MIN_N).

What is not the match (parity: stroke_parity.py; the numbers are in your task's instructions):
  * float32 and MuJoCo Warp 3.11 instead of float64 MuJoCo 3.3.7: the stroke's path agrees closely, contact times and
    the cue's state at contact within the parity's tolerances; single strokes near a limit (a graze, a fall) can come
    out differently;
  * the ready pose is settled by this process's MuJoCo (the kit's), not the match's: pass ready= to start from the
    match's own (stage.World.ready of the match's Python);
  * no plan checks: a row the arbiter would refuse (stage.check_plan) is saturated here (state()["saturated"]);
  * no table rules, no camera image, no opponent: the balls stand still (mocap bodies, as in the match's stroke).

Events (no rewards): end (N,) NONE while the stroke runs, CONTACT, FELL, TIMEOUT (no contact within cap_s), UNSTABLE
(MuJoCo Warp's state went non-finite: reset that world); measure: dict of (N,) tensors (t_contact_s, V0, phi, theta,
a, b, v_lateral, in_groove, bridge_load_n, as stage.run); touch: first touch (part index into PARTS, ball index into
stage.BALLS, its time), fault (N,) the stroke's foul (FAULTS, eightball.stroke_fault's order), loose_s / loop_closed_s.
"""
from __future__ import annotations

import ast
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def _setup_paths() -> str:
    """The stroke stage and the robot library on sys.path, the kit's bodies.gpu beside the library's bodies (the seat:
    /opt/robot with stage.py, bodies/ and kit/, the kit in /opt/robot/lib/bodies/gpu; a checkout: the sport's directory,
    the repository root, sports/_kit as kit). Returns the directory of stage.py."""
    seat = os.path.isfile(os.path.join(HERE, "stage.py"))
    sport = HERE if seat else os.path.dirname(HERE)
    root = HERE if seat else os.path.abspath(os.path.join(sport, "..", ".."))
    for p in (sport, root):
        if p not in sys.path:
            sys.path.insert(0, p)
    if not seat:
        try:
            import kit  # noqa: F401
        except ImportError:
            links = tempfile.mkdtemp(prefix="billiards-kit-")
            os.symlink(os.path.join(root, "sports", "_kit"), os.path.join(links, "kit"))
            sys.path.insert(0, links)
    import bodies
    for p in (os.path.join(root, "bodies"), os.path.join(root, "lib", "bodies")):
        if os.path.isdir(p) and p not in bodies.__path__:
            bodies.__path__.append(p)
    return sport


SPORT = _setup_paths()

from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import stage as ST  # noqa: E402  (the match's stroke stage)

CHAIN = os.path.join(HERE, "g1_chain.json")
NONE, CONTACT, FELL, TIMEOUT, UNSTABLE = 0, 1, 2, 3, 4
ENDS = ("none", "contact", "fell", "timeout", "unstable")
OK, TOUCHED, NO_CONTACT, NO_GROOVE, BRIDGE_FLOAT = 0, 1, 2, 3, 4
FAULTS = ("none", "touched ball (WPA 3.6)", "no contact: fell or out of time (WPA 3.14)",
          "no bridge: the cue not in the V at contact (D21)", "no bridge: the bridge did not bear on the table (D21)")
TOUCH_BIT = 16                                       # the detection copy's collision bit (parts x balls only)


def match_constant(name: str, module: str = "eightball.py"):
    """A module-level constant of one of the match's files, read from its source (eightball.py needs pooltool, which
    the kit's Python does not have)."""
    path = os.path.join(SPORT, module)
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not in {path}")


BRIDGE_LOAD_MIN_N = float(match_constant("BRIDGE_LOAD_MIN_N"))


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Quaternion products (..., 4) wxyz (mju_mulQuat)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _qx(q: torch.Tensor) -> torch.Tensor:
    """The x axis (..., 3) of quaternions (..., 4) wxyz (the first column of mju_quat2Mat)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)


def detection_model(m: mujoco.MjModel, xml: str, parts, balls) -> mujoco.MjModel:
    """The scene with nothing colliding but the parts (robot, cue, bridge) with the balls: no contact pairs, the parts
    of type TOUCH_BIT, the balls of affinity TOUCH_BIT (World._touches: MuJoCo's distance of a part to a ball <= 0)."""
    spec = mujoco.MjSpec.from_string(xml)
    for p in list(spec.pairs):
        spec.delete(p)
    for e in list(spec.excludes):
        spec.delete(e)
    m2 = spec.compile()
    if m2.ngeom != m.ngeom or any(m2.geom(i).name != m.geom(i).name for i in range(m.ngeom)):
        raise RuntimeError("the detection copy's geoms differ from the scene's")
    m2.geom_contype[:] = 0
    m2.geom_conaffinity[:] = 0
    m2.geom_contype[np.asarray(parts)] = TOUCH_BIT
    m2.geom_conaffinity[np.asarray(balls)] = TOUCH_BIT
    m2.geom_margin[:] = 0.0
    m2.geom_gap[:] = 0.0
    return m2


def default_device() -> str:
    """The device when none is named: the GPU if the machine has one, else the CPU (Warp's CPU device, much slower)."""
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class StrokeTwin(T.GpuTwin):
    """GpuTwin of the stroke scene (module docstring): one bridge ("cloth", "hand", "rest") and cue extender (ext_m,
    stage.EXTENDERS) per twin; device: default_device() when none is named; touch: detect the parts touching the balls
    (default True); cap_s: the stroke's time (the match's 15 s)."""

    def __init__(self, bridge: str = "hand", ext_m: float = 0.0, num_envs: int = 1024, device: str | None = None,
                 chain=CHAIN, touch: bool = True, cap_s: float = 15.0, nconmax: int | None = None,
                 njmax: int | None = None, seed: int = 0, graph: bool = True):
        if bridge not in ST.BRIDGES:
            raise ValueError(f"bridge must be one of {ST.BRIDGES}")
        self.bridge, self.ext = bridge, float(ext_m)
        self.xml = ST.world_xml(bridge, self.ext)
        m = mujoco.MjModel.from_xml_string(self.xml)
        self._ready_flag = False
        super().__init__(m, chain, num_envs=num_envs, device=device or default_device(), prefix="", nconmax=nconmax or 160,
                         njmax=njmax or 1600, seed=seed, graph=False)
        m, dev, N = self.m, self.dev, self.n_envs
        L, f32 = torch.long, torch.float32
        t = wp.to_torch
        # the robot's root (the scene's first free joints are the cue's and the bridge's)
        pelvis = m.body("pelvis").id
        rj = int(m.body_jntadr[pelvis])
        self.rq7 = int(m.jnt_qposadr[rj]) + torch.arange(7, device=dev)
        self.rv6 = int(m.jnt_dofadr[rj]) + torch.arange(6, device=dev)
        # per-world model fields: the geoms the stage moves (the finger, the sleeve's ring) and the holds' data
        with wp.ScopedDevice(self.wp_device):
            self.wm.geom_pos = wp.array(np.tile(m.geom_pos[None].astype(np.float32), (N, 1, 1)), dtype=wp.vec3f)
            self.wm.eq_data = wp.array(np.tile(m.eq_data[None].astype(np.float32), (N, 1, 1)),
                                       dtype=self.wm.eq_data.dtype)
        self.geom_pos, self.eq_data = t(self.wm.geom_pos), t(self.wm.eq_data)
        self.eq_active = t(self.wd.eq_active)
        self.mocap_pos = t(self.wd.mocap_pos)
        self.xquat, self.xmat = t(self.wd.xquat), t(self.wd.xmat)
        self.geom_xpos, self.geom_xmat = t(self.wd.geom_xpos), t(self.wd.geom_xmat)
        # the stage's objects
        cue, self.bridge_id = m.body("cue").id, m.body("bridge").id
        self.cq, self.cv = int(m.jnt_qposadr[m.body_jntadr[cue]]), int(m.jnt_dofadr[m.body_jntadr[cue]])
        bj = int(m.body_jntadr[self.bridge_id])
        self.bq, self.bv = int(m.jnt_qposadr[bj]), int(m.jnt_dofadr[bj])
        self.eq_cue, self.eq_bridge = m.equality("cue_grip").id, m.equality("bridge_grip").id
        self.eq_pivot = m.equality(ST.PIVOT).id
        self.hand_r, self.hand_l = m.body("right_wrist_yaw_link").id, m.body("left_wrist_yaw_link").id
        self.loop = m.geom("bridge_loop").id if bridge in ST.HANDS else None
        self.sleeve = torch.as_tensor([m.geom(f"sleeve_{k}").id for k in range(ST.SLEEVE_N)], device=dev, dtype=L)
        self.ball_mocap = torch.as_tensor([int(m.body_mocapid[m.body("ball_" + b).id]) for b in ST.BALLS], device=dev)
        self.torso = m.body("torso_link").id
        # what World.__init__ classifies: the parts that may touch a ball, the weight D16 allows nowhere, the bridge's
        # contacts with the table (from the CPU stage's own world: the same model)
        self.W = W = ST.world(bridge, self.ext)
        self.parts = list(W.parts)
        self.part_gid = np.asarray(W.gid)
        self.bad = torch.as_tensor(W.bad, device=dev)
        self.on_table = torch.as_tensor(W.on_table, device=dev)
        rank = {p: i for i, p in enumerate(sorted(set(self.parts)))}
        self.part_rank = torch.full((m.ngeom,), 10 ** 6, dtype=L, device=dev)
        self.part_of = torch.full((m.ngeom,), -1, dtype=L, device=dev)
        for i, g in enumerate(self.part_gid):
            self.part_rank[int(g)] = rank[self.parts[i]]
            self.part_of[int(g)] = i
        ball_gid = [m.geom("ball_" + b).id for b in ST.BALLS]
        brank = {b: i for i, b in enumerate(sorted(ST.BALLS))}
        self.ball_of = torch.full((m.ngeom,), -1, dtype=L, device=dev)
        self.ball_rank = torch.full((m.ngeom,), 10 ** 6, dtype=L, device=dev)
        for i, g in enumerate(ball_gid):
            self.ball_of[g] = i
            self.ball_rank[g] = brank[ST.BALLS[i]]
        self.n_rank_b = len(ST.BALLS)
        # contact forces of the scene's contacts (the bridge's load, the weight borne where none is allowed)
        nac = self.wd.contact.geom.shape[0]
        with wp.ScopedDevice(self.wp_device):
            self._cids = wp.array(np.arange(nac, dtype=np.int32), dtype=wp.int32)
            self._cf = wp.zeros(nac, dtype=wp.spatial_vector)
        self.c_geom, self.c_world = t(self.wd.contact.geom), t(self.wd.contact.worldid)
        self.nacon = t(self.wd.nacon)
        self.c_force = t(self._cf).view(nac, 6)
        self.c_idx = torch.arange(nac, device=dev)
        # the touch detection copy
        self.touch_on = bool(touch)
        if self.touch_on:
            self.m2 = detection_model(m, self.xml, self.part_gid, ball_gid)
            d2 = mujoco.MjData(self.m2)
            mujoco.mj_forward(self.m2, d2)
            with wp.ScopedDevice(self.wp_device):
                self.wm2 = mjw.put_model(self.m2)
                self.wd2 = mjw.put_data(self.m2, d2, nworld=N, nconmax=32, njmax=64)
            self.gx2, self.gm2 = t(self.wd2.geom_xpos), t(self.wd2.geom_xmat)
            self.c2_geom, self.c2_world = t(self.wd2.contact.geom), t(self.wd2.contact.worldid)
            self.c2_dist, self.nacon2 = t(self.wd2.contact.dist), t(self.wd2.nacon)
            self.c2_idx = torch.arange(self.c2_geom.shape[0], device=dev)
        # the stage's constants
        self.rr = ST.R + ST.TIP_R
        self.gap = int(ST.LL["min_plan_interval_steps"])
        self.cap = int(round(cap_s / ST.BODY.dt))
        self.n_load, self.n_borne = int(round(ST.BRIDGE_LOAD_S / ST.DT)), int(round(ST.FALL_S / ST.DT))
        self.carry_row = torch.as_tensor(ST.carry(bridge), dtype=f32, device=dev)
        self.kp_ready = torch.as_tensor(ST.READY_GAINS[0], dtype=f32, device=dev)
        self.kd_ready = torch.as_tensor(ST.READY_GAINS[1], dtype=f32, device=dev)
        self._grips: dict = {}
        # per-world state of the stroke
        z = lambda dt=f32: torch.zeros(N, dtype=dt, device=dev)  # noqa: E731
        self.ks = z(L)                                    # the stroke's control step (World.run's k)
        self.ready_left = z(L)                            # control steps of the ready hold still to run
        self.live = z(torch.bool)
        self.end, self.end_step = z(torch.int32), z(L)
        self.fault = z(torch.int32)
        self.loose_s, self.loop_closed_s = torch.full((N,), -1.0, device=dev), torch.full((N,), -1.0, device=dev)
        self.balls = torch.zeros(N, len(ST.BALLS), 3, device=dev)
        self.ball_on = torch.zeros(N, len(ST.BALLS), dtype=torch.bool, device=dev)
        self.load = torch.zeros(N, self.n_load, device=dev)
        self.borne = torch.zeros(N, self.n_borne, device=dev)
        self.fell_s = torch.full((N,), -1.0, device=dev)
        self.measure = {k: torch.zeros(N, device=dev, dtype=torch.float64)
                        for k in ("t_contact_s", "V0", "phi", "theta", "a", "b", "v_lateral", "bridge_load_n")}
        self.measure["in_groove"] = z(torch.bool)
        self.touch = {"any": z(torch.bool), "part": z(L), "ball": z(L), "t": torch.full((N,), -1.0, device=dev)}
        self.contact_now, self.ended_now = z(torch.bool), z(torch.bool)
        self._sub_j = 0
        self._c0 = torch.zeros(N, 3, device=dev, dtype=torch.float64)
        self._v0 = torch.zeros(N, 3, device=dev, dtype=torch.float64)
        self._q0 = torch.zeros(N, 4, device=dev, dtype=torch.float64)
        if graph and self.wp_device.is_cuda and wp.is_mempool_enabled(self.wp_device):
            self._capture()
        self._ready_flag = True
        self.place(None, ST.match_stance((ST.SETTLE_AT[0], ST.SETTLE_AT[1], 0.0)), {}, rounded=False)

    def _extra(self):
        """After each physics step: the contact forces of the scene's contacts, and the detection copy's collision at
        the scene's geom poses (part in the CUDA graph of the step)."""
        mjw.contact_force(self.wm, self.wd, self._cids, False, self._cf)
        if self.touch_on:
            wp.copy(self.wd2.geom_xpos, self.wd.geom_xpos)
            wp.copy(self.wd2.geom_xmat, self.wd.geom_xmat)
            mjw.collision(self.wm2, self.wd2)

    def _capture(self):
        """The CUDA graph of one physics step and its _extra (after the per-world fields: the graph keeps their
        addresses)."""
        import gc
        was = gc.isenabled()
        gc.disable()
        try:
            with wp.ScopedDevice(self.wp_device):
                mjw.step(self.wm, self.wd)
                self._extra()
                with wp.ScopedCapture() as cap:
                    mjw.step(self.wm, self.wd)
                    self._extra()
                self.graph = cap.graph
        finally:
            if was:
                gc.enable()

    # ------------------------------------------------------------------ the ready pose
    def grip_data(self, grip_m: float | None, ready=None) -> dict:
        """The stage's data of one grip (World.set_grip): the settled CARRY qpos (World.ready; this process's MuJoCo,
        or `ready`), the weld's relative pose, the pivot's anchor in the cue's frame, the sleeve ring's capsules."""
        g = round(float(ST.GRIP[self.bridge] if grip_m is None else grip_m), 6)
        if g in self._grips and ready is None:
            return self._grips[g]
        if ready is None:
            self.W.set_grip(g)
            ready = self.W.ready
        p, q = ST.cue_hold(self.bridge, g)
        Rr = np.zeros(9)
        mujoco.mju_quat2Mat(Rr, q)
        anchor = Rr.reshape(3, 3).T @ (np.asarray(ST.PALM) - p)       # World.loosen at the weld's pose
        dev = self.dev
        out = {"grip": g, "ready": torch.as_tensor(np.asarray(ready, float), device=dev),
               "rel": torch.as_tensor(np.r_[p, q], dtype=torch.float32, device=dev),
               "anchor": torch.as_tensor(anchor, dtype=torch.float32, device=dev),
               "ring": torch.as_tensor(ST.sleeve_ring(g), dtype=torch.float32, device=dev)}
        self._grips[g] = out
        return out

    def place(self, env_ids, stance, pos=None, grip_m=None, ready=None, rounded: bool = True) -> dict:
        """Worlds env_ids (default all) ready for a stroke (World.place, then World._ready_up's hold): stance (x, y, yaw
        rad; (3,) or (k, 3); rounded as the match rounds a command's: stage.match_stance), the balls at pos ({ball: (x,
        y)}, one dict for all or a list of k; absent balls parked), the cue held grip_m behind the dome (one grip per
        call; default stage.GRIP), ready: the settled qpos to start from (default this process's stage)."""
        dev = self.dev
        ids = torch.arange(self.n_envs, device=dev) if env_ids is None else \
            torch.as_tensor(env_ids, device=dev).long().reshape(-1)
        k = len(ids)
        G = self.grip_data(grip_m, ready)
        st = np.atleast_2d(np.asarray(stance, float))
        if rounded:
            st = np.array([ST.match_stance(s) for s in st])
        st = torch.as_tensor(np.broadcast_to(st, (k, 3)).copy(), dtype=torch.float64, device=dev)
        super().reset(ids, q=self.carry_row)              # the chain: rows, gains, queue at CARRY's targets
        with self._in():
            qp = G["ready"].expand(k, -1).clone()
            r = int(self.rq7[0])
            c, s = torch.cos(st[:, 2]), torch.sin(st[:, 2])
            px, py = qp[:, r] - ST.SETTLE_AT[0], qp[:, r + 1] - ST.SETTLE_AT[1]
            qp[:, r], qp[:, r + 1] = st[:, 0] + c * px - s * py, st[:, 1] + s * px + c * py
            yq = torch.stack([torch.cos(st[:, 2] / 2), 0 * c, 0 * c, torch.sin(st[:, 2] / 2)], -1)
            qp[:, r + 3:r + 7] = _qmul(yq, qp[:, r + 3:r + 7])
            self.qpos[ids] = qp.to(self.qpos.dtype)
            self.qvel[ids] = 0.0
            self.qacc_warmstart[ids] = 0.0
            self.eq_data[ids, self.eq_cue, 3:10] = G["rel"]
            self.eq_data[ids, self.eq_pivot, 3:6] = G["anchor"]
            self.eq_active[ids] = True
            self.eq_active[ids, self.eq_pivot] = False
        self._out()
        with wp.ScopedDevice(self.wp_device):
            mjw.kinematics(self.wm, self.wd)
        with self._in():
            for eq, body, hand in ((self.eq_cue, None, self.hand_r), (self.eq_bridge, None, self.hand_l)):
                rel = self.eq_data[ids, eq, 3:10].double()            # kit.grip.place: the implement at the hold
                hp, hq = self.xpos[ids, hand].double(), self.xquat[ids, hand].double()
                R = self.xmat[ids, hand].double().reshape(k, 3, 3)
                a = self.cq if eq == self.eq_cue else self.bq
                v = self.cv if eq == self.eq_cue else self.bv
                self.qpos[ids, a:a + 3] = (hp + (R @ rel[:, :3, None])[..., 0]).to(self.qpos.dtype)
                self.qpos[ids, a + 3:a + 7] = _qmul(hq, rel[:, 3:7]).to(self.qpos.dtype)
                self.qvel[ids, v:v + 6] = 0.0
            # World.loosen at place: the pivot at the grip point, the weld off, the sleeve's ring round the cue
            self.eq_active[ids, self.eq_cue] = False
            self.eq_active[ids, self.eq_pivot] = True
            self.geom_pos[ids[:, None], self.sleeve[None, :]] = G["ring"]
            if self.loop is not None:
                self.geom_pos[ids, self.loop] = torch.tensor([0.0, 0.0, ST.HAND_BASE_Z], device=dev)
            # the balls
            P = pos if isinstance(pos, (list, tuple)) else [pos or {}] * k
            xyz = np.tile(ST.PARK, (k, len(ST.BALLS), 1))
            on = np.zeros((k, len(ST.BALLS)), bool)
            for i, pi in enumerate(P):
                for j, b in enumerate(ST.BALLS):
                    if pi and b in pi and pi[b] is not None:
                        xyz[i, j] = (float(pi[b][0]), float(pi[b][1]), ST.BALL_Z)
                        on[i, j] = True
            X = torch.as_tensor(xyz, dtype=torch.float32, device=dev)
            self.balls[ids] = X
            self.ball_on[ids] = torch.as_tensor(on, device=dev)
            self.mocap_pos[ids[:, None], self.ball_mocap[None, :]] = X
            # the stroke's bookkeeping
            self.ready_left[ids] = self.gap
            self.ks[ids] = 0
            self.live[ids] = True
            self.end[ids] = NONE
            self.end_step[ids] = 0
            self.fault[ids] = OK
            self.loose_s[ids] = -1.0
            self.loop_closed_s[ids] = -1.0
            self.load[ids] = 0.0
            self.borne[ids] = 0.0
            self.fell_s[ids] = -1.0
            for v in self.measure.values():
                v[ids] = 0
            self.touch["any"][ids] = False
            self.touch["t"][ids] = -1.0
        self._out()
        with wp.ScopedDevice(self.wp_device):
            mjw.forward(self.wm, self.wd)
        return self.state()

    # ------------------------------------------------------------------ a stroke
    def step(self, rows, n: int = 1, qd=None, tau=None, kp=None, kd=None) -> dict:
        """n control steps of the stroke with the same rows (num_envs, 29) and the plan's other columns (the stage's
        qd, tau, kp, kd); worlds still in their ready hold take CARRY at READY_GAINS instead."""
        st = None
        for _ in range(int(n)):
            self.contact_now.zero_()
            self.ended_now.zero_()
            with self._in():
                hold = self.ready_left > 0
                stroke = self.live & ~hold
                self._top(stroke)
                R = self._full(rows, self.row)
                R = torch.where(hold[:, None], self.carry_row, R)
                Kp = torch.where(hold[:, None], self.kp_ready, self._full(kp, self.kp_row) if kp is not None
                                 else self.kp_row)
                Kd = torch.where(hold[:, None], self.kd_ready, self._full(kd, self.kd_row) if kd is not None
                                 else self.kd_row)
                Qd = None if qd is None else torch.where(hold[:, None], 0.0, self._full(qd, torch.zeros_like(R)))
                Tq = None if tau is None else torch.where(hold[:, None], 0.0, self._full(tau, torch.zeros_like(R)))
                self._stroke = stroke
            self._out()
            st = super().step(R, 1, Qd, Tq, Kp, Kd)
            with self._in():
                self.ready_left = torch.clamp(self.ready_left - 1, min=0)
                self.ks = self.ks + stroke.long()
                fell = stroke & self.live & (self.fell_s >= 0)
                self._finish(fell, FELL)
                late = stroke & self.live & (self.ks >= self.cap)
                self._finish(late, TIMEOUT)
                bad = self.live & ~torch.isfinite(self.qpos).all(-1)
                self._finish(bad, UNSTABLE)
                self.fault = torch.where(self.ended_now, self._faults(), self.fault)
            self._out()
        st = dict(st)
        st.update(live=self.live, end=self.end, cue_pos=self.qpos[:, self.cq:self.cq + 3].float())
        return st

    def _top(self, stroke):
        """The top of World.run's control step: the cue seated in the V closes the finger over it and opens the ring."""
        seat = stroke & (self.loose_s < 0) & self.seated(SEATED=ST.SEATED)
        tk = self.ks.double() * ST.BODY.dt
        if self.loop is not None:
            z = torch.where(seat, ST.LOOP_Z, self.geom_pos[:, self.loop, 2].double())
            self.geom_pos[:, self.loop, 2] = z.float()
            self.loop_closed_s = torch.where(seat, tk.float(), self.loop_closed_s)
        off = torch.tensor(ST.SLEEVE_OFF, device=self.dev)
        self.geom_pos[:, self.sleeve] = torch.where(seat[:, None, None], off, self.geom_pos[:, self.sleeve])
        self.loose_s = torch.where(seat, tk.float(), self.loose_s)

    def seated(self, SEATED: float = ST.SEATED) -> torch.Tensor:
        """World.seated / World.in_groove (SEATED=stage.GROOVE_TOL): the cue's axis within SEATED of the V's seat
        where it crosses the bridge's frame, per world."""
        Rb = self.xmat[:, self.bridge_id].double().reshape(-1, 3, 3)
        o = (Rb.transpose(1, 2) @ (self.qpos[:, self.cq:self.cq + 3].double() - self.xpos[:, self.bridge_id].double()
                                   )[..., None])[..., 0]
        w = (Rb.transpose(1, 2) @ _qx(self.qpos[:, self.cq + 3:self.cq + 7].double())[..., None])[..., 0]
        p = o - (o[:, :1] / w[:, :1]) * w
        return (p[:, 1].abs() < SEATED) & (p[:, 2].abs() < SEATED)

    def _phys(self):
        if not getattr(self, "_ready_flag", False):
            return super()._phys()
        self._c0 = self.qpos[:, self.cq:self.cq + 3].double().clone()
        self._v0 = self.qvel[:, self.cv:self.cv + 3].double().clone()
        self._q0 = self.qpos[:, self.cq + 3:self.cq + 7].double().clone()
        super()._phys()
        if self.graph is None:
            with wp.ScopedDevice(self.wp_device):
                self._extra()
        self._sub_j = self._sub_j % self.sub + 1
        self._after(self._sub_j)

    def _forces(self):
        """The scene's contacts after the physics step: (geom1, geom2, world, normal force, valid) of every slot."""
        valid = self.c_idx < self.nacon[0]
        return self.c_geom[:, 0].long(), self.c_geom[:, 1].long(), self.c_world.long(), self.c_force[:, 0], valid

    def _after(self, j: int):
        """World.run after each mj_step: the bridge's load, the dome on the cue ball, touches, a fall."""
        stroke = self._stroke & self.live
        i = self.ks * self.sub + j                                         # the stroke's physics step
        g1, g2, w, fn, valid = self._forces()
        z = torch.zeros(self.n_envs, device=self.dev)
        on = torch.where(valid & self.on_table[g1, g2], fn, 0.0)
        bad = torch.where(valid & self.bad[g1, g2], fn, 0.0)
        load = z.index_add(0, w.clamp(min=0), on)
        borne = z.clone().index_add(0, w.clamp(min=0), bad)
        rows = torch.arange(self.n_envs, device=self.dev)
        li = i % self.n_load
        self.load[rows, li] = torch.where(stroke, load, self.load[rows, li])
        # the dome meeting the cue ball (World.run, then World._measure)
        c1 = self.qpos[:, self.cq:self.cq + 3].double()
        cue = self.balls[:, 0].double()
        hit = stroke & self.ball_on[:, 0] & (torch.linalg.vector_norm(c1 - cue, dim=-1) <= self.rr)
        t = i.double() * ST.DT
        self._contact(hit, c1, cue, t)
        stroke = stroke & ~hit
        # touches (World._touches: a part's distance to a ball <= 0)
        if self.touch_on:
            self._touches(stroke, t)
        # a fall (World._fallen)
        bi = i % self.n_borne
        self.borne[rows, bi] = torch.where(stroke, borne, self.borne[rows, bi])
        r = int(self.rq7[2])
        fallen = (self.qpos[:, r].double() < ST.FALL_Z) | (self.xmat[:, self.torso, 2, 2].double() < ST.FALL_TILT_COS) | \
            (self.borne.mean(-1).double() > ST.FALL_N)
        self.fell_s = torch.where(stroke & fallen & (self.fell_s < 0), t.float(), self.fell_s)

    def _contact(self, hit, c1, ball, t):
        """World._measure for the worlds whose dome met the cue ball in this physics step; their strokes end."""
        c0, v0, q0 = self._c0, self._v0, self._q0
        v1, q1 = self.qvel[:, self.cv:self.cv + 3].double(), self.qpos[:, self.cq + 3:self.cq + 7].double()
        dd, e0 = c1 - c0, c0 - ball
        A, B = (dd * dd).sum(-1), (e0 * dd).sum(-1)
        C = (e0 * e0).sum(-1) - self.rr ** 2
        root = torch.sqrt(torch.clamp(B * B - A * C, min=0.0))
        s = torch.where((C <= 0) | (A <= 0), torch.zeros_like(A),
                        torch.clamp((-B - root) / torch.where(A > 0, A, torch.ones_like(A)), 0.0, 1.0))
        x0, x1 = _qx(q0), _qx(q1)
        u = x0 + s[:, None] * (x1 - x0)
        u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True)
        c = c0 + s[:, None] * dd
        v = v0 + s[:, None] * (v1 - v0)
        zax = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=self.dev).expand_as(u)
        right = torch.cross(u, zax, dim=-1)
        right = right / torch.linalg.vector_norm(right, dim=-1, keepdim=True)
        up = torch.cross(right, u, dim=-1)
        e = c - ball
        vu = (v * u).sum(-1)
        Mx = self.measure
        vals = {"t_contact_s": t - (1.0 - s) * ST.DT, "V0": vu,
                "phi": torch.rad2deg(torch.atan2(u[:, 1], u[:, 0])) % 360.0,
                "theta": torch.rad2deg(torch.asin(torch.clamp(-u[:, 2], -1.0, 1.0))),
                "a": (e * right).sum(-1) / ST.R, "b": (e * up).sum(-1) / ST.R,
                "v_lateral": torch.linalg.vector_norm(v - vu[:, None] * u, dim=-1),
                "bridge_load_n": self.load.double().mean(-1)}
        for k, x in vals.items():
            Mx[k] = torch.where(hit, x, Mx[k])
        Mx["in_groove"] = torch.where(hit, (self.loose_s >= 0) & self.seated(ST.GROOVE_TOL), Mx["in_groove"])
        self.contact_now = self.contact_now | hit
        self._finish(hit, CONTACT)

    def _touches(self, stroke, t):
        """World._touches: the parts touching a ball in this physics step (MuJoCo Warp's collision of the detection
        copy, the scene's geom poses), the first one per world kept (the stage's order: time, part, ball)."""
        valid = (self.c2_idx < self.nacon2[0]) & (self.c2_dist <= 0.0)
        a, b = self.c2_geom[:, 0].long(), self.c2_geom[:, 1].long()
        part = torch.where(self.part_of[a] >= 0, a, b)
        ball = torch.where(self.part_of[a] >= 0, b, a)
        w = self.c2_world.long().clamp(min=0)
        ok = valid & (self.part_of[part] >= 0) & (self.ball_of[ball] >= 0)
        key = torch.where(ok, self.part_rank[part] * self.n_rank_b + self.ball_rank[ball],
                          torch.full_like(part, 2 ** 40))
        best = torch.full((self.n_envs,), 2 ** 40, dtype=torch.long, device=self.dev)
        best = best.scatter_reduce(0, w, key, reduce="amin")
        first = stroke & ~self.touch["any"] & (best < 2 ** 40)
        # the slot of each world's best key: its part and ball
        slot = torch.full((self.n_envs,), -1, dtype=torch.long, device=self.dev)
        is_best = ok & (key == best[w])
        slot = slot.scatter_reduce(0, w, torch.where(is_best, self.c2_idx, torch.full_like(self.c2_idx, -1)),
                                   reduce="amax")
        sl = slot.clamp(min=0)
        T = self.touch
        T["part"] = torch.where(first, self.part_of[part[sl]], T["part"])
        T["ball"] = torch.where(first, self.ball_of[ball[sl]], T["ball"])
        T["t"] = torch.where(first, t.float(), T["t"])
        T["any"] = T["any"] | first

    def _finish(self, mask, code: int):
        self.end = torch.where(mask & self.live, torch.full_like(self.end, code), self.end)
        self.end_step = torch.where(mask & self.live, self.ks, self.end_step)
        self.ended_now = self.ended_now | (mask & self.live)
        self.live = self.live & ~mask

    def _faults(self) -> torch.Tensor:
        """eightball.stroke_fault's order: a touched ball, no contact, the cue not in the V, the bridge floating."""
        M = self.measure
        f = torch.full_like(self.fault, OK)
        f = torch.where(M["bridge_load_n"] < BRIDGE_LOAD_MIN_N, BRIDGE_FLOAT, f)
        f = torch.where(~M["in_groove"], NO_GROOVE, f)
        f = torch.where(self.end != CONTACT, NO_CONTACT, f)
        f = torch.where(self.touch["any"], TOUCHED, f)
        return f.to(self.fault.dtype)

    # ------------------------------------------------------------------ reading the worlds
    def results(self, ids=None) -> list[dict]:
        """Worlds' strokes as stage.run returns them (the keys eightball.stroke_fault and Game.shoot read)."""
        ids = list(range(self.n_envs)) if ids is None else [int(i) for i in ids]
        ix = torch.as_tensor(ids, device=self.dev, dtype=torch.long)
        c = lambda x: x[ix].cpu().numpy()  # noqa: E731
        M = {k: c(v) for k, v in self.measure.items()}
        end, fell, ta, tp, tb, tt = c(self.end), c(self.fell_s), c(self.touch["any"]), c(self.touch["part"]), \
            c(self.touch["ball"]), c(self.touch["t"])
        loose, loop = c(self.loose_s), c(self.loop_closed_s)
        out = []
        for j in range(len(ids)):
            e = int(end[j])
            r = {"contact": e == CONTACT, "t_contact_s": None, "V0": None, "phi": None, "theta": None, "a": None,
                 "b": None, "v_lateral": None, "touched": [], "fell": None, "refused": None, "replans": 0,
                 "loop_closed_s": None if loop[j] < 0 else round(float(loop[j]), 4),
                 "loose_s": None if loose[j] < 0 else round(float(loose[j]), 4), "end": ENDS[e]}
            if e == CONTACT:
                r.update(t_contact_s=round(float(M["t_contact_s"][j]), 6),
                         **{k: float(M[k][j]) for k in ("V0", "phi", "theta", "a", "b", "v_lateral")},
                         in_groove=bool(M["in_groove"][j]), bridge_load_n=round(float(M["bridge_load_n"][j]), 3))
            if ta[j]:
                r["touched"] = [{"by": self.parts[int(tp[j])], "ball": ST.BALLS[int(tb[j])], "t": round(float(tt[j]), 4)}]
            if fell[j] >= 0:
                r["fell"] = round(float(fell[j]), 4)
            out.append(r)
        return out

    def result(self, i: int) -> dict:
        return self.results([i])[0]

    def cue_axis(self) -> torch.Tensor:
        """The cue's axis (to the tip) per world."""
        return _qx(self.qpos[:, self.cq + 3:self.cq + 7].float())

    def info(self) -> dict:
        out = super().info()
        out["stroke"] = {"bridge": self.bridge, "ext_m": self.ext, "touch": self.touch_on, "cap_steps": self.cap,
                         "ready_hold_steps": self.gap, "bridge_load_min_n": BRIDGE_LOAD_MIN_N}
        return out


__all__ = ["StrokeTwin", "match_constant", "detection_model", "NONE", "CONTACT", "FELL", "TIMEOUT", "UNSTABLE", "ENDS",
           "OK", "TOUCHED", "NO_CONTACT", "NO_GROOVE", "BRIDGE_FLOAT", "FAULTS", "CHAIN"]
