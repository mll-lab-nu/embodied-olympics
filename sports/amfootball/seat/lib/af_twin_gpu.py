"""af_twin_gpu: the match's American football world on the GPU: thousands of copies of the field with the ball and the
robots of both teams (by default the match's 8 v 8; the robots per team can be set), every robot driven through the
match's execution chain, on the GPU training kit's official twin (bodies/gpu/twin.py GpuTwin, MuJoCo Warp). An
optional Engineer tool.

Run it with the kit's Python, /opt/train/bin/python:

    import sys; sys.path.insert(0, "/opt/robot/lib")
    import af_twin_gpu as FTG                       # imports torch first (the kit's import-order rule)
    tw = FTG.AmFootballTwin("booster_t1_23dof", num_envs=1024)   # cuda:0; the match's 8 v 8 (team_a=, team_b=
                                                    # set the robots per team: 0-8 each, at least one robot)
    st = tw.reset(offense="A")                      # a period's start formation, the ball at the offence's spot
    st = tw.step(rows)                              # rows (num_envs, robots, n_joints): one 20 ms control step for
                                                    # every robot of both teams -> the state (st["events"]: this step)
    tw.place_robots(env_ids, ["A2", "B1"], x, y, yaw)        # world frame; held 1 s like after a referee's placement
    tw.place_ball(env_ids, pos, vel=None, ang_vel=None, quat=None)
    tw.snap(env_ids, "A1", "A2"); tw.handoff(env_ids, "A2", "A3"); tw.release(env_ids, "A3")   # the act fields
    tw.grip_hands(env_ids, "A4", left="close", right="close")  # the act fields grip_left / grip_right
    tw.give_ball(env_ids, "A2")                     # the ball into a hand, as after a snap
    tw.robots, tw.team                              # the robot names (A1.., B1..) and their teams (0 = A, 1 = B)

The world (af_twin_model.compose): the match world's model (af_scene.build_spec: the turf and its contact, the
ball with its own contact, each robot's contact bits, self-collision pairs and foot contact, its visible shells (the
visual meshes as their convex hulls: they touch only the ball), the hand sites,
the hold welds) with the robots this twin fields; the ball's air drag as the match
applies it in flight every physics step (kit.aero.Ball through af_world.World._physics_tick). Every robot (team A
attacks +x, team B -x; world frame) takes one row of joint targets per 20 ms control step through the match's chain
(the robot's chain JSON, once per robot): the row limiter, the 20 ms action latency, the platform's PD every 5 ms, the
vendor's torque-speed curves and torque limits. The rows of team B's robots are the caller's, as are team A's.

The ball in the hands (flagfootball FF-D5 rc-13 as the match has it, af_world.World._grip_points / _catch / _hold / _hold_soft / _settle_step /
_set_hand / _hand_events / _slip_test, the same welds per world; the numbers in af_twin_rules.json "catch" and "grip",
read from the match's af_world.py by seat/make_af_twin.py): each hand is open or closed (grip_hands(); hands start
closed and a placed robot's hands close, the holder's stay; a snap or a hand-off closes the receiver's right hand). A ball in flight (thrown by
release(), or placed in the air) is caught by the nearest robot but its thrower whose closed arm reaches it: within the
catch radius of the hand or of two points along the forearm (the cradle with both hands closed and near it), or the
ball touching that forearm link (its shell or geoms), the ball within the catch speed of that point, the robot upright,
in bounds and facing it, tested after every physics step; it is welded where it is, softly,
to that hand, turned along the forearm while it swings out around it and drawn onto the forearm's inner side over the
settling time. snap() and handoff() put it into the receiver's right hand at the hold. At the start of each control
step the hold is classified (hold_kind(), st["hold_kind"] indexes KINDS): tuck (the ball within the tuck gap of the
holder's trunk or waist), two_hands (the other hand closed, its forearm within the two-hand gap), else one_arm; a
settled hold whose grip (the weld's force on the ball less what presses it onto the forearm) averages more than its
kind's limit over a control step lets the ball slip out: loose (st["loose"], the event fumble). A loose ball is live:
in the air or on the turf an upright robot's closed arm picks it up by the catch test (the robot it slipped from only
after fumble_exclude_s), and a downed robot whose trunk, waist or forearm touches it covers it (the event cover: the match's recovery, dead
there; the twin leaves it loose). release() (or opening the holding hand) lets the ball go hand_open_s later at a physics step, with the
velocity the hand gave it (plus a seeded jitter, as the match's; jitter=False drops it). The ball collides with every
robot, its holder and its thrower too, as in the match. A ball that touches the turf is no longer in flight (the
match's ball is dead then; the twin leaves it on the turf, not catchable, until the caller places it or a robot is
given it). A falling runner's ball stays held (the match's referee kills the play then). The scrimmage line, the downs,
the clocks and the fouls are the referee's: snap() and handoff() check only the distances, the teams and that nobody
is down.

state(): torch tensors, num_envs first, robots second (the order of tw.robots):
  joint_pos, joint_vel, row (num_envs, R, n_joints); trunk_pos, trunk_quat (wxyz), trunk_vel (world), trunk_ang_vel
  (trunk frame), gyro, accelerometer (R, 3), trunk_height (the imu site), yaw (R), foot_pos (R, 2, 3: the soles'
  centres, left, right), hand_pos (R, 2, 3: the hand sites), fallen (the
  match's fall state: down by the fall rule until up again for up_hold_s), held (R), in_bounds (R: both soles inside
  the side and end lines); ball_pos, ball_vel (world), ball_quat (wxyz), ball_ang_vel (world) (num_envs, 3 / 4);
  ball_zone (+1: the ball's centre beyond x = +half_l, in team B's end zone or behind it; -1 beyond -half_l; 0 the
  field of play), ball_out (the ball's centre beyond a side line or an end line); holder (-1: none), hold_side (0 left,
  1 right), in_flight, loose (slipped out, in the air), thrower (-1: none; after a slip the robot it slipped from)
  (num_envs); grip, grip_opening (R, 2: each hand closed / its opening pending); step.
events (st["events"], this control step or, with n > 1, these n control steps):
  ball_contact (R: any contact of a robot with the ball), ball_impulse (R: the normal impulse of the robot's contacts
  on the ball, N s), ball_ground (the ball touched the turf), robot_impulse (R, R: the normal impulse between two opponents
  over the control step's physics steps, N s; the match's contact digest af_contact.digest opp_imp), head_impulse
  (R, R: [victim, hitter] the normal impulse of the hitter's geoms on the victim's head geoms, N s; head_imp), touch
  (R, R: the two opponents touched in any physics step of the control step; team-mates' contacts are not read), runner_contact (the holder touches an
  opponent), progress_m (the holder's forward progress over the last progress_window_s while in contact, its own
  attacking direction; NaN while the contact is younger), progress_stopped (in contact and progress_m below
  progress_min_m: the match's forward-progress dead ball), cover (R: a downed robot's trunk, waist or forearm touches a loose
  ball: the match's recovery by covering), down
  (R: the match's runner-down reading: fallen, or a geom other than the feet and hands on the turf, IFAF 4-1-2c),
  fell (R: fallen this step), got_up (R), catch_zone (R: the ball within the catch radius of one of the catch points of this robot's closed arms and
  within the catch speed of it while the robot is upright, in bounds and faces the ball within the catch angle,
  af_world.World._catch), caught (the robot that caught the ball in flight or picked up a loose ball, -1 none), fumble (the ball slipped out of
  a hand), released (an opening hand let it go), ball_zone_entered (+1 / -1: the ball's centre crossed a goal line
  into an end zone).
These follow the match's referee (af_world.World._referee and its helpers); the twin has no referee of its own: no
downs, no clock, nothing restarts, nobody scores; the caller resets what it wants.

Not in the twin: the referee and the game states, the clock, the cameras and images, the other robots' skill layer (an
Athlete robot). float32 MuJoCo Warp instead of float64 MuJoCo C: see the parity numbers in /opt/robot/toolkit.toml.
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))):   # the seat; a repository checkout
    if os.path.isdir(os.path.join(_p, "bodies", "gpu")) and _p not in sys.path:
        sys.path.insert(0, _p)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

import af_twin_model as FTM  # noqa: E402

RULES = FTM.RULES
CONTROL_DT = RULES["control_dt"]
KINDS = ("one_arm", "two_hands", "tuck")       # the hold's kinds (af_world.World._hold_kind), state["hold_kind"] indexes


def _quat_rotate(q, v):
    """Rotate vectors v (..., 3) by unit quaternions q (..., 4, wxyz)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _yaw(q):
    """The heading of unit quaternions q (..., 4, wxyz) (af_world.yaw_of)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _quat_mul(a, b):
    """Hamilton products a b of quaternions (..., 4, wxyz) (mju_mulQuat)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _box_dist(p, c, R, half):
    """Distance from points p (..., 3) to boxes (centre c, rotation R (..., 3, 3), half sizes half (3,))
    (af_world._dist_point_box)."""
    loc = torch.einsum("...ji,...j->...i", R, p - c)
    out = torch.clamp(loc.abs() - half, min=0.0)
    return torch.linalg.norm(out, dim=-1)


class AmFootballTwin(T.GpuTwin):
    """num_envs American football worlds (module docstring). body: booster_t1_23dof (the match's); team_a, team_b: the
    robots per team, by default the match's 8 v 8 (0-8 each can be set, at least one robot); nconmax / njmax: MuJoCo
    Warp's contact and constraint buffers per world (defaults sized for the robots fielded); seed: the sensing noise
    and the hands' opening jitter; jitter: the opening jitter of a hand that lets go of the ball (the match's, on by
    default; the twin draws it from its own generator, not the match's per-team streams)."""

    def __init__(self, body: str = "booster_t1_23dof", team_a: int = FTM.MAX_PER_TEAM,
                 team_b: int = FTM.MAX_PER_TEAM, num_envs: int = 1024, device: str = "cuda:0",
                 nconmax: int | None = None, njmax: int | None = None, seed: int = 0, graph: bool = True,
                 jitter: bool = True):
        self.body = body
        self.robots = FTM.robot_names(team_a, team_b)
        R = self.n_robots = len(self.robots)
        chain, one = FTM.chain_of(body, self.robots)
        self.nj = one.n
        self.joints = list(one.joints)
        m = mujoco.MjModel.from_xml_string(FTM.compose(body, team_a, team_b))
        if nconmax is None:
            nconmax = 48 + 40 * R
        if njmax is None:
            njmax = 3 * nconmax + 16 * R
        super().__init__(m, chain, num_envs=num_envs, device=device, prefix="", nconmax=nconmax, njmax=njmax,
                         seed=seed, graph=False)
        dev, L, N = self.dev, torch.long, self.n_envs
        f32 = torch.float32
        # per world: the hold welds' data and stiffness (a catch's settling); batched before the CUDA graph is
        # captured (the graph keeps these arrays). rc-13: the ball's contacts are always on (the match's ball collides
        # with every robot, its holder and its thrower too)
        import numpy as np
        with wp.ScopedDevice(self.wp_device):
            for f in ("eq_data", "eq_solref"):
                a = getattr(self.wm, f)
                v = np.repeat(a.numpy()[:1], N, axis=0)             # (N, ...): one row per world
                setattr(self.wm, f, wp.array(v, dtype=a.dtype))
        self.eq_data_t = wp.to_torch(self.wm.eq_data)            # (N, neq, 11)
        self.eq_solref_t = wp.to_torch(self.wm.eq_solref)        # (N, neq, 2)
        self.eq_active_t = wp.to_torch(self.wd.eq_active)        # (N, neq)
        if graph and self.wp_device.is_cuda and wp.is_mempool_enabled(self.wp_device):
            import gc
            was = gc.isenabled()
            gc.disable()
            try:
                with wp.ScopedDevice(self.wp_device):
                    mjw.step(self.wm, self.wd)          # compile the kernels before the capture
                    with wp.ScopedCapture() as cap:
                        mjw.step(self.wm, self.wd)
                    self.graph = cap.graph
            finally:
                if was:
                    gc.enable()
        self.team = torch.tensor([0 if r[0] == "A" else 1 for r in self.robots], device=dev, dtype=L)
        # indices
        rq, rv = [], []
        for r in self.robots:
            j = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                     and m.body(int(m.jnt_bodyid[j])).name == r + ":trunk")
            rq.append(int(m.jnt_qposadr[j]) + torch.arange(7))
            rv.append(int(m.jnt_dofadr[j]) + torch.arange(6))
        self.r_q7 = torch.stack(rq).to(dev)                     # (R, 7)
        self.r_v6 = torch.stack(rv).to(dev)                     # (R, 6)
        self.r_jq = self.jq.view(R, self.nj)
        self.r_jv = self.jv.view(R, self.nj)
        bj = m.joint("ball")
        self.b_q7 = int(m.jnt_qposadr[bj.id]) + torch.arange(7, device=dev)
        self.b_v6 = int(m.jnt_dofadr[bj.id]) + torch.arange(6, device=dev)
        self.b_x = int(m.jnt_qposadr[bj.id])                    # the ball's x column (a Python int: no host sync)
        self.ball_geom = m.geom("ball").id
        self.ball_body = int(m.geom_bodyid[self.ball_geom])
        self.floor_geom = m.geom("floor").id
        sid = lambda n: m.site(n).id  # noqa: E731
        bid = lambda n: m.body(n).id  # noqa: E731
        sides = ("left", "right")
        hl = RULES["robots"]["hand_link"]
        self.imu = torch.tensor([sid(r + ":imu") for r in self.robots], device=dev, dtype=L)
        self.feet = torch.tensor([[sid(f"{r}:{s}_foot") for s in sides] for r in self.robots], device=dev, dtype=L)
        self.hands = torch.tensor([[sid(f"{r}:{s}_hand") for s in sides] for r in self.robots], device=dev, dtype=L)
        self.hand_body = torch.tensor([[bid(f"{r}:{hl[s]}") for s in sides] for r in self.robots], device=dev,
                                      dtype=L)
        self.elbow_body = torch.tensor([[int(m.body_parentid[bid(f"{r}:{hl[s]}")]) for s in sides]
                                        for r in self.robots], device=dev, dtype=L)
        self.trunk_body = torch.tensor([bid(r + ":trunk") for r in self.robots], device=dev, dtype=L)
        self.eq_id = torch.tensor([[m.equality(f"hold_{r}_{s}").id for s in sides] for r in self.robots], device=dev,
                                  dtype=L)

        def sens(name):
            return torch.stack([int(m.sensor_adr[m.sensor(f"{r}:{name}").id]) + torch.arange(3)
                                for r in self.robots]).to(dev)
        self.s_gyro, self.s_acc = sens("torso_gyro"), sens("accelerometer")
        g_robot = torch.full((m.ngeom,), -1, dtype=L)
        g_free = torch.zeros(m.ngeom, dtype=torch.bool)         # a robot's geoms allowed on the turf (feet, hands)
        ok_bodies = set()
        for r in self.robots:
            ok_bodies |= {bid(f"{r}:{s}_ankle_roll_link") for s in sides} | {bid(f"{r}:{hl[s]}") for s in sides}
        for g in range(m.ngeom):
            bname = m.body(int(m.geom_bodyid[g])).name
            if ":" in bname and bname.split(":")[0] in self.robots and m.geom_contype[g]:
                g_robot[g] = self.robots.index(bname.split(":")[0])
                g_free[g] = int(m.geom_bodyid[g]) in ok_bodies
        self.g_robot, self.g_free = g_robot.to(dev), g_free.to(dev)
        # the head geoms (head_imp's victims: af_contact, a robot's bodies named ...head...)
        # and the geoms that cover a loose ball (af_contact: a downed robot's trunk, waist or forearms)
        heads = set(RULES["robots"]["head_links"])
        covers = set(RULES["robots"]["cover_links"])
        g_head = torch.zeros(m.ngeom, dtype=torch.bool)
        g_cover = torch.zeros(m.ngeom, dtype=torch.bool)
        for g in range(m.ngeom):
            bname = m.body(int(m.geom_bodyid[g])).name
            if ":" in bname and bname.split(":")[0] in self.robots:
                g_head[g] = bool(m.geom_contype[g]) and bname.split(":", 1)[1] in heads
                g_cover[g] = bname.split(":", 1)[1] in covers
        self.g_head, self.g_cover = g_head.to(dev), g_cover.to(dev)
        self.g_body = torch.as_tensor(m.geom_bodyid, device=dev, dtype=L)
        # the match's numbers
        Rr, Cr = RULES["robots"], RULES["catch"]
        br = RULES["body_rules"][body]
        self.fall_z, self.fall_tilt = br["fall_z"], math.radians(Rr["fall_tilt_deg"])
        self.up_z, self.up_tilt = br["up_z"], math.radians(Rr["up_tilt_deg"])
        self.up_hold = int(round(Rr["up_hold_s"] / CONTROL_DT))
        self.place_hold_s = Rr["place_hold_s"]
        self.catch_r = Cr["radius"]
        self.cradle = torch.tensor(Cr["cradle"], device=dev, dtype=f32)
        self.cradle_hands_m = float(Cr.get("cradle_hands_m", float("inf")))
        self.catch_facing = math.radians(Cr["facing_deg"])
        self.catch_vrel = Cr["vrel_max"]
        B = RULES["ball"]
        self.drag_k = 0.5 * B["air_density"] * B["drag_cd"] * math.pi * B["drag_diameter"] ** 2 / 4
        self.w_max = float(B.get("w_max", float("inf")))   # the match's spin hold (AF-D15)
        FD = RULES["field"]
        self.half_l, self.end_x, self.half_w = FD["half_l"], FD["end_x"], FD["half_w"]
        # the hold: HOLD_POS / HOLD_QUAT in the hand link, the weld's stiffness, the settling
        self.hold_pos = torch.tensor([Cr["hold_pos"][s] for s in sides], device=dev, dtype=f32)     # (2, 3)
        self.hold_quat = torch.tensor(Cr["hold_quat"], device=dev, dtype=f32)
        self.hold_off, self.swing_m = Cr["hold_off"], Cr["settle_swing_m"]
        self.soft_solref, self.hold_solref = Cr["soft_solref"], Cr["hold_solref"]
        self.settle_s = Cr["settle_s"]
        # the grip: the slip, the hand's opening latency and jitter
        G = RULES["grip"]
        lim = G["limit_n"]                                       # rc-13: by the hold's kind (KINDS: 0 1 2)
        self.slip_limit = torch.tensor([lim[k] for k in KINDS], device=dev, dtype=f32)
        self.slip_n = None                                       # a number overrides the kinds' limits (tests)
        self.tuck_gap, self.twohand_gap = G["tuck_gap"], G["twohand_gap"]
        self.slip_grace_s = G["slip_grace_s"]
        self.catch_every = bool(Cr.get("every_physics_step", False))
        self.hand_open_s, self.jitter_s = G["hand_open_s"], (G["release_jitter_s"] if jitter else 0.0)
        self.phys_dt = RULES["physics_dt"]
        self.jgen = torch.Generator(device=dev).manual_seed(int(seed) * 7919 + 7103)
        Pr = RULES["progress"]                                   # forward progress (the dead ball)
        self.fp_w = int(round(Pr["window_s"] / CONTROL_DT))
        self.fp_min = float(Pr["min_m"])
        self.fp_gap = float(Pr["contact_gap_s"])
        self.fumble_exclude = int(round(float(RULES["ball_rules"].get("fumble_exclude_s", 0.0)) / CONTROL_DT))
        Bl = RULES["ball_rules"]
        self.snap_r, self.snap_to_m, self.handoff_m = Bl["snap_r"], Bl["snap_to_m"], Bl["handoff_m"]
        self.body_root = torch.as_tensor(m.body_rootid, device=dev, dtype=L)
        # rc-13: the hold's kind (af_world.World._hold_kind) from the holder's trunk / waist geoms and each forearm
        # link's geoms (collision geoms and shells: contype != 0), each as points plus a radius (a mesh's hull
        # vertices, a box's corners, a capsule's segment ends, a sphere's centre) for the distance to the ball
        self.ball_semi = torch.tensor(m.geom_size[self.ball_geom], device=dev, dtype=f32)
        self.torso_gid, self.torso_pts, self.torso_rad = self._geom_clouds(
            m, [[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(int(m.geom_bodyid[g])).name in
                 (f"{r}:trunk", f"{r}:waist_yaw_link")] for r in self.robots])
        arm = [self._geom_clouds(m, [[g for g in range(m.ngeom) if m.geom_contype[g] and
                                      m.body(int(m.geom_bodyid[g])).name == f"{r}:{hl[s_]}"] for r in self.robots])
               for s_ in sides]
        self.arm_gid = torch.stack([a[0] for a in arm], 1)               # (R, 2, G)
        V = max(a[1].shape[1] for a in arm)                               # the two arms' clouds padded alike
        self.arm_pts = torch.stack([torch.cat([a[1], a[1][:, :1].expand(-1, V - a[1].shape[1], -1)], 1)
                                    for a in arm], 0)                    # (2, G, V, 3)
        self.arm_rad = torch.stack([a[2] for a in arm], 0)               # (2, G)
        hand_of = torch.full((m.nbody,), -1, dtype=L)                    # a hand link -> robot * 2 + side
        for i, r in enumerate(self.robots):
            for j, s_ in enumerate(sides):
                hand_of[bid(f"{r}:{hl[s_]}")] = 2 * i + j
        self.hand_of = hand_of.to(dev)
        # Warp views
        t = lambda a: wp.to_torch(a)  # noqa: E731
        d = self.wd
        self.xfrc, self.xmat = t(d.xfrc_applied), t(d.xmat)
        self.geom_xpos, self.geom_xmat = t(d.geom_xpos), t(d.geom_xmat)
        self.c_geom, self.c_world = t(d.contact.geom), t(d.contact.worldid)
        self.c_efc = t(d.contact.efc_address)
        self.efc_force = t(d.efc.force)
        self.efc_type, self.efc_id = t(d.efc.type), t(d.efc.id)
        self.nacon = t(d.nacon)
        self.naconmax = int(self.c_geom.shape[0])
        self._cidx = torch.arange(self.naconmax, device=dev)
        # per robot: the referee's hold, the fall state
        self.r_held_until = torch.zeros(N, R, dtype=L, device=dev)
        self.r_held_pose = torch.zeros(N, R, 7, dtype=self.qpos.dtype, device=dev)
        self.fall_state = torch.zeros(N, R, dtype=torch.bool, device=dev)
        self.up_since = torch.full((N, R), -1, dtype=L, device=dev)
        # the accumulators: flat, each followed by one spare slot per contact buffer entry (a contact that does not
        # count adds 0 to its own spare slot: no atomic contention on one address)
        C = self.naconmax
        self._buf = {k: torch.zeros(n + C, dtype=f32, device=dev) for k, n in
                     (("ball_contact", N * R), ("ball_impulse", N * R), ("robot_imp", N * R * R),
                      ("robot_imp_t", N * R * R), ("head_imp", N * R * R), ("touch", N * R * R),
                      ("down_contact", N * R), ("ball_ground", N), ("cover", N * R))}
        self._acc = dict(ball_contact=self._buf["ball_contact"][:N * R].view(N, R),
                         ball_impulse=self._buf["ball_impulse"][:N * R].view(N, R),
                         robot_imp=self._buf["robot_imp"][:N * R * R].view(N, R * R),
                         robot_imp_t=self._buf["robot_imp_t"][:N * R * R].view(N, R * R),
                         head_imp=self._buf["head_imp"][:N * R * R].view(N, R * R),
                         touch=self._buf["touch"][:N * R * R].view(N, R * R),
                         cover=self._buf["cover"][:N * R].view(N, R),
                         down_contact=self._buf["down_contact"][:N * R].view(N, R),
                         ball_ground=self._buf["ball_ground"][:N])
        self._sub_i = 0
        self._prev_zone = torch.zeros(N, dtype=L, device=dev)
        # the ball's possession (the match's ball_state held / air, without the referee's dead ball)
        self.holder = torch.full((N,), -1, dtype=L, device=dev)
        self.hold_side = torch.ones(N, dtype=L, device=dev)
        self.in_flight = torch.zeros(N, dtype=torch.bool, device=dev)
        self.thrower = torch.full((N,), -1, dtype=L, device=dev)
        self.release_k = torch.full((N,), -10 ** 6, dtype=L, device=dev)
        self.settle_k0 = torch.full((N,), -1, dtype=L, device=dev)
        self.settle_eq = torch.zeros(N, dtype=L, device=dev)
        self.settle_p0 = torch.zeros(N, 3, dtype=f32, device=dev)
        self.settle_q0 = torch.zeros(N, 4, dtype=f32, device=dev)
        self.settle_p1 = torch.zeros(N, 3, dtype=f32, device=dev)
        self.settle_q1 = torch.zeros(N, 4, dtype=f32, device=dev)
        self.settle_rout = torch.zeros(N, dtype=f32, device=dev)
        # the grip (rc-13): each hand closed?, a pending opening's physics step (-1 none), a slipped ball (loose: in
        # the air, not catchable), the step a hold began (the slip's grace), the slip's control-step accumulator
        self.grip = torch.ones(N, R, 2, dtype=torch.bool, device=dev)    # rc-13: closed until opened
        self.open_due = torch.full((N, R, 2), -1, dtype=L, device=dev)
        self.loose = torch.zeros(N, dtype=torch.bool, device=dev)
        self.hold_k0 = torch.zeros(N, dtype=L, device=dev)
        self.slip_acc = torch.zeros(N, dtype=f32, device=dev)
        self.slip_cnt = torch.zeros(N, dtype=L, device=dev)
        self._fumble = torch.zeros(N, dtype=torch.bool, device=dev)
        self.kind = torch.full((N,), -1, dtype=L, device=dev)          # the hold's kind (KINDS index, -1: none)
        self.fumble_kind = torch.full((N,), -1, dtype=L, device=dev)   # the kind of the hold the ball slipped from
        self._touch = torch.zeros(N * R * 2 + self.c_geom.shape[0], dtype=f32, device=dev)
        self._caught = torch.full((N,), -1, dtype=L, device=dev)        # the control step's catch (the event)
        # forward progress (af_referee's carrier step): the runner's contact window (its first and last step in
        # contact with an opponent; a gap of at most contact_gap_s keeps it), the ball's x in the runner's attacking
        # direction over the last progress window (a ring), how many entries it holds
        self.fp_runner = torch.full((N,), -1, dtype=L, device=dev)
        self.fp_k0 = torch.full((N,), -1, dtype=L, device=dev)
        self.fp_last = torch.full((N,), -1, dtype=L, device=dev)
        self.fp_ring = torch.zeros(N, self.fp_w + 1, dtype=f32, device=dev)
        self.fp_n = torch.zeros(N, dtype=L, device=dev)
        self.loose_k = torch.full((N,), -10 ** 6, dtype=L, device=dev)  # the control step the ball came loose
        self._released = torch.zeros(N, dtype=torch.bool, device=dev)
        t2 = lambda a: wp.to_torch(a)  # noqa: E731
        self.xquat, self.cvel, self.subtree_com = t2(d.xquat), t2(d.cvel), t2(d.subtree_com)
        self.events = {}
        self._ready = True
        self.reset()

    # ------------------------------------------------------------------ the physics step (the match's tick)
    def _ball_load(self):
        """The ball's air drag for the next physics step (kit.aero.Ball: -0.5 rho cd A |v| v at the centre of mass)
        and its spin held to w_max (AF-D15), as af_world.World._physics_tick before every physics step."""
        v = self.qvel[:, self.b_v6[:3]].float()
        f = -self.drag_k * torch.linalg.norm(v, dim=-1, keepdim=True) * v * (self.in_flight | self.loose)[:, None]
        self.xfrc[:, self.ball_body, :] = 0.0
        self.xfrc[:, self.ball_body, :3] = f.to(self.xfrc.dtype)
        w = self.qvel[:, self.b_v6[3:]]                               # AF-D15: the ball's spin held to w_max
        sw = torch.linalg.norm(w.float(), dim=-1, keepdim=True)
        self.qvel[:, self.b_v6[3:]] = (w.float() * torch.clamp(self.w_max / sw.clamp_min(1e-9), max=1.0)).to(w.dtype)

    def _phys(self):
        self._hand_events()
        self._ball_load()
        super()._phys()
        self._slip_test()
        self._sub_i += 1
        held = (self.k[:, None] < self.r_held_until)[..., None]          # (N, R, 1)
        q = self.qpos[:, self.r_q7]
        self.qpos[:, self.r_q7] = torch.where(held, self.r_held_pose, q)
        qv = self.qvel[:, self.r_v6]
        self.qvel[:, self.r_v6] = torch.where(held, torch.zeros_like(qv), qv)
        self._contacts(last=self._sub_i == self.sub)
        if self.catch_every:                       # rc-13: the catch test after every physics step in the air
            self._catch_step()

    def _geom_clouds(self, m, per_robot):
        """Per robot the same list of geoms (index (R, G)) as points in the geom's frame plus a radius: (gid (R, G),
        pts (G, V, 3), rad (G,)); a mesh: its hull's vertices (the twin's mesh is the hull), a box: its corners, a
        capsule: its segment's ends, a cylinder: its rims (64 points each: within 0.1 mm), a sphere: its centre;
        padded with the first point."""
        import numpy as np
        G = len(per_robot[0])
        if any(len(x) != G for x in per_robot):
            raise RuntimeError("the robots' geoms differ")
        clouds, rad = [], []
        for g in per_robot[0]:
            t, sz = int(m.geom_type[g]), m.geom_size[g]
            if t == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(m.geom_dataid[g])
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
                r = 0.0
            elif t == int(mujoco.mjtGeom.mjGEOM_BOX):
                v = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * sz[:3]
                r = 0.0
            elif t == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                v, r = np.array([[0, 0, -sz[1]], [0, 0, sz[1]]]), float(sz[0])
            elif t == int(mujoco.mjtGeom.mjGEOM_CYLINDER):           # its two rims, 64 points each
                a = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
                ring = np.stack([sz[0] * np.cos(a), sz[0] * np.sin(a), np.zeros_like(a)], -1)
                v, r = np.concatenate([ring + [0, 0, -sz[1]], ring + [0, 0, sz[1]]]), 0.0
            elif t == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                v, r = np.zeros((1, 3)), float(sz[0])
            else:
                raise RuntimeError(f"geom type {t} not supported for the hold's kind")
            clouds.append(v)
            rad.append(r)
        V = max(len(c) for c in clouds)
        pts = np.stack([np.concatenate([c, np.repeat(c[:1], V - len(c), 0)]) for c in clouds])
        gid = torch.tensor(per_robot, device=self.dev, dtype=torch.long)
        return gid, torch.tensor(pts, device=self.dev, dtype=torch.float32), torch.tensor(rad, device=self.dev,
                                                                                            dtype=torch.float32)

    def _ball_dist(self, gid, pts, rad, iters: int = 48):
        """(N, G): the distance from the ball (an ellipsoid) to geoms gid (N, G) given as points pts (N or 1, G, V, 3)
        in their frames plus radii rad (N or 1, G) (mj_geomDistance's; 0 where they overlap): Frank-Wolfe on the
        Minkowski difference geom - ball from their support functions (the upper bound |x|, the lower bound
        x.s / |x|; the estimate is their mean once they meet within 0.5 mm)."""
        n = torch.arange(self.n_envs, device=self.dev)[:, None]
        gp = self.geom_xpos[n, gid].float()                                    # (N, G, 3)
        gR = self.geom_xmat[n, gid].float().reshape(*gid.shape, 3, 3)
        P = gp[:, :, None, :] + torch.einsum("ngij,ngvj->ngvi", gR, pts.expand(gid.shape[0], *pts.shape[1:]))
        c = self.geom_xpos[:, self.ball_geom].float()[:, None, :]              # (N, 1, 3)
        Rb = self.geom_xmat[:, self.ball_geom].float().reshape(-1, 3, 3)[:, None]   # (N, 1, 3, 3)
        S = self.ball_semi
        r = rad[..., None]

        def sup_ball(u):                                  # the ball's farthest point along u (N, G, 3)
            loc = torch.einsum("nkji,ngj->ngi", Rb, u)
            sl = S * S * loc / (S * loc).norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return c + torch.einsum("nkij,ngj->ngi", Rb, sl)

        def sup_geom(u):                                  # the geom's farthest point along u
            un = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            idx = torch.einsum("ngvi,ngi->ngv", P, un).argmax(-1)
            return torch.gather(P, 2, idx[..., None, None].expand(-1, -1, 1, 3))[:, :, 0] + r * un

        i0 = (P - c[:, :, None, :]).norm(dim=-1).argmin(-1)
        b0 = torch.gather(P, 2, i0[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
        x = b0 - sup_ball(b0 - c)                                               # a point of the difference
        up = torch.full(gid.shape, float("inf"), device=self.dev)
        lo = torch.full(gid.shape, -float("inf"), device=self.dev)
        for _ in range(iters):
            nx = x.norm(dim=-1)
            up = torch.minimum(up, nx)
            sd = sup_geom(-x) - sup_ball(x)                                     # argmin over the difference of d.x
            lo = torch.maximum(lo, (sd * x).sum(-1) / nx.clamp(min=1e-12))
            dd = sd - x
            gam = torch.clamp(-(x * dd).sum(-1) / (dd * dd).sum(-1).clamp(min=1e-18), 0.0, 1.0)
            x = x + gam[..., None] * dd
        up = torch.minimum(up, x.norm(dim=-1))
        return torch.where(lo > up - 5e-4, 0.5 * (lo + up), up).clamp(min=0.0)

    def hold_kind(self):
        """(N,): the hold's kind now (af_world.World._hold_kind; KINDS index, -1 where nobody holds the ball): tuck (the
        ball within tuck_gap of the holder's trunk or waist geoms), else two_hands (the other hand closed, the ball
        within twohand_gap of that forearm link's geoms), else one_arm."""
        h = self.holder.clamp(min=0)
        n = torch.arange(self.n_envs, device=self.dev)
        dt = self._ball_dist(self.torso_gid[h], self.torso_pts[None], self.torso_rad[None])
        tuck = (dt <= self.tuck_gap).any(-1)
        other = 1 - self.hold_side
        da = self._ball_dist(self.arm_gid[h, other], self.arm_pts[other], self.arm_rad[other])
        two = self.grip[n, h, other] & (da <= self.twohand_gap).any(-1)
        k = torch.where(tuck, 2, torch.where(two, 1, 0))
        return torch.where(self.holder >= 0, k, torch.full_like(k, -1))

    def _hand_events(self):
        """Before each physics step (af_world.World._hand_events): the hands whose opening is due open; the one that
        holds the ball lets it go, the ball keeping the velocity the hand gave it (no host sync)."""
        cur = (self.k * self.sub + self._sub_i)[:, None, None]
        due = (self.open_due >= 0) & (self.open_due <= cur)                    # (N, R, 2)
        self.grip = self.grip & ~due
        self.open_due = torch.where(due, torch.full_like(self.open_due, -1), self.open_due)
        n = torch.arange(self.n_envs, device=self.dev)
        h = self.holder.clamp(min=0)
        rel = (self.holder >= 0) & due[n, h, self.hold_side]
        self.eq_active_t[:] = torch.where(rel[:, None], torch.zeros_like(self.eq_active_t), self.eq_active_t)
        self.in_flight = self.in_flight | rel
        self.thrower = torch.where(rel, self.holder, self.thrower)
        self.release_k = torch.where(rel, self.k, self.release_k)
        self.settle_k0 = torch.where(rel, torch.full_like(self.settle_k0, -1), self.settle_k0)
        self._released = self._released | rel
        self.holder = torch.where(rel, torch.full_like(self.holder, -1), self.holder)

    def grip_force(self):
        """(N,): the grip the hold takes now (af_world.World.grip_force): the weld's translational force on the ball
        less what presses the ball onto the forearm (the hand link's +x); 0 where nobody holds it."""
        N = self.n_envs
        n = torch.arange(N, device=self.dev)
        h = self.holder.clamp(min=0)
        e = self.eq_id[h, self.hold_side]                                       # (N,)
        sel = (self.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (self.efc_id == e[:, None])
        rank = torch.cumsum(sel.long(), -1) - 1
        pick = sel & (rank < 3)
        fr = torch.zeros(N, 3, dtype=torch.float32, device=self.dev)
        wi, ci = torch.nonzero(pick, as_tuple=True)
        fr[wi, rank[wi, ci]] = -self.efc_force[wi, ci].float()                  # on the ball
        hb = self.hand_body[h, self.hold_side]
        nx = self.xmat[n, hb].float().reshape(N, 3, 3)[:, :, 0]
        fn = (fr * nx).sum(-1)
        g = torch.sqrt(torch.clamp((fr * fr).sum(-1) - fn * fn, min=0.0) + torch.clamp(fn, max=0.0) ** 2)
        return torch.where(self.holder >= 0, g, torch.zeros_like(g))

    def _slip_test(self):
        """After each physics step (af_world.World._slip_test): a settled hold's grip summed over the control step;
        after its last physics step a hold that took more than slip_n on average lets the ball slip out (loose)."""
        el = (self.holder >= 0) & (self.settle_k0 < 0) & \
            ((self.k - self.hold_k0).float() * CONTROL_DT >= self.slip_grace_s - 1e-9)
        g = self.grip_force()
        self.slip_acc = torch.where(el, self.slip_acc + g, torch.zeros_like(self.slip_acc))
        self.slip_cnt = torch.where(el, self.slip_cnt + 1, torch.zeros_like(self.slip_cnt))
        if self._sub_i + 1 == self.sub:
            lim = self.slip_limit[self.kind.clamp(min=0)] if self.slip_n is None else \
                torch.full_like(self.slip_acc, float(self.slip_n))
            slip = el & (self.kind >= 0) & (self.slip_cnt == self.sub) & (self.slip_acc / self.sub > lim)
            self.eq_active_t[:] = torch.where(slip[:, None], torch.zeros_like(self.eq_active_t), self.eq_active_t)
            self.loose = self.loose | slip
            self.loose_k = torch.where(slip, self.k, self.loose_k)
            self.thrower = torch.where(slip, self.holder, self.thrower)
            self._fumble = self._fumble | slip
            self.fumble_kind = torch.where(slip, self.kind, self.fumble_kind)
            self.holder = torch.where(slip, torch.full_like(self.holder, -1), self.holder)
            self.slip_acc.zero_()
            self.slip_cnt.zero_()

    def _contacts(self, last: bool):
        """This physics step's contacts into the control step's accumulators (no host sync)."""
        R, N, dt = self.n_robots, self.n_envs, self.c.physics_dt
        ok = self._cidx < self.nacon[0]
        g = self.c_geom.long().clamp(min=0)
        g1, g2 = g[:, 0], g[:, 1]
        w = self.c_world.long().clamp(0, N - 1)
        r1, r2 = self.g_robot[g1], self.g_robot[g2]
        adr = self.c_efc[:, 0].long()
        fn = self.efc_force[w, adr.clamp(min=0)].float() * ((adr >= 0) & ok)
        B, ci = self._buf, self._cidx
        isb1, isb2 = g1 == self.ball_geom, g2 == self.ball_geom
        rb = torch.where(isb1, r2, torch.where(isb2, r1, torch.full_like(r1, -1)))
        act = ok & (adr >= 0)
        m = act & (rb >= 0)                                     # every robot, its holder too (rc-13)
        idx = torch.where(m, w * R + rb.clamp(min=0), N * R + ci)
        B["ball_contact"].index_put_((idx,), m.float(), accumulate=True)
        go = torch.where(isb1, g2, g1)                          # the ball's other geom -> a hand link (robot, side)
        ho = self.hand_of[self.g_body[go]]
        mt = ok & (isb1 | isb2) & (ho >= 0)
        self._touch.zero_()
        self._touch.index_put_((torch.where(mt, w * 2 * R + ho.clamp(min=0), N * 2 * R + ci),), mt.float(),
                               accumulate=True)
        B["ball_impulse"].index_put_((idx,), fn * dt * m, accumulate=True)
        gb = torch.where(isb1, g2, g1)                          # the ball against a robot's covering geoms
        m = ok & (isb1 | isb2) & (rb >= 0) & self.g_cover[gb]
        B["cover"].index_put_((torch.where(m, w * R + rb.clamp(min=0), N * R + ci),), m.float(), accumulate=True)
        isf1, isf2 = g1 == self.floor_geom, g2 == self.floor_geom
        m = act & ((isb1 & isf2) | (isb2 & isf1))
        B["ball_ground"].index_put_((torch.where(m, w, N + ci),), m.float(), accumulate=True)
        rf = torch.where(isf1, r2, torch.where(isf2, r1, torch.full_like(r1, -1)))
        gf = torch.where(isf1, g2, g1)
        m = ok & (rf >= 0) & ~self.g_free[gf]
        idx = torch.where(m, w * R + rf.clamp(min=0), N * R + ci)
        B["down_contact"].index_put_((idx,), m.float(), accumulate=True)
        # opponents' contacts of every physics step (af_contact.digest: opp_imp, head_imp, touch; team-mates' contacts
        # are not read, as the referee's)
        m = ok & (r1 >= 0) & (r2 >= 0) & (r1 != r2)
        m = m & (self.team[r1.clamp(min=0)] != self.team[r2.clamp(min=0)])
        i12 = torch.where(m, w * R * R + r1.clamp(min=0) * R + r2.clamp(min=0), N * R * R + ci)
        i21 = torch.where(m, w * R * R + r2.clamp(min=0) * R + r1.clamp(min=0), N * R * R + ci)
        imp = fn.abs() * dt
        B["robot_imp"].index_put_((i12,), imp * m, accumulate=True)
        B["robot_imp_t"].index_put_((i21,), imp * m, accumulate=True)
        B["touch"].index_put_((i12,), m.float(), accumulate=True)
        B["touch"].index_put_((i21,), m.float(), accumulate=True)
        h1, h2 = m & self.g_head[g1], m & self.g_head[g2]      # [victim, hitter]
        B["head_imp"].index_put_((torch.where(h1, i12, N * R * R + ci),), imp * h1, accumulate=True)
        B["head_imp"].index_put_((torch.where(h2, i21, N * R * R + ci),), imp * h2, accumulate=True)

    # ------------------------------------------------------------------ control steps
    def _rows(self, rows):
        r = torch.as_tensor(rows, dtype=torch.float32, device=self.dev)
        if r.dim() >= 2 and r.shape[-2:] == (self.n_robots, self.nj):
            r = r.reshape(*r.shape[:-2], self.n_robots * self.nj)
        return r

    def step(self, rows, n: int = 1) -> dict:
        """n control steps with the same rows (num_envs, R, n_joints) (or (num_envs, R * n_joints)) for every robot of
        both teams; returns the state with this step's events (st["events"]; n > 1: over the n steps)."""
        rows = self._rows(rows)
        ev = None
        for _ in range(int(n)):
            for a in self._buf.values():
                a.zero_()
            with self._in():
                self._pre_step()
            self._out()
            self._sub_i = 0
            self._quiet = True
            try:
                T.GpuTwin.step(self, rows, n=1)
            finally:
                self._quiet = False
            e = self._events()
            ev = e if ev is None else self._merge(ev, e)
        self.events = ev
        return self.state()

    def _pre_step(self):
        """The start of a control step (af_world.World._physics_tick): a catch's settling (_settle_step, rc-13: the
        ball's long axis turned onto the forearm's by half the settling while it swings out around the forearm, then in
        to the hold)."""
        st = self.settle_k0 >= 0
        f = torch.clamp((self.k - self.settle_k0 + 1).float() * CONTROL_DT / self.settle_s, max=1.0)
        fo = torch.clamp(2.0 * f, max=1.0)
        p0, p1 = self.settle_p0, self.settle_p1
        r0, r1 = torch.hypot(p0[:, 0], p0[:, 2]), torch.hypot(p1[:, 0], p1[:, 2])
        a0, a1 = torch.atan2(p0[:, 2], p0[:, 0]), torch.atan2(p1[:, 2], p1[:, 0])
        rout = torch.maximum(r0, self.settle_rout)
        rr = torch.where(f < 0.5, r0 + (rout - r0) * fo, rout + (r1 - rout) * (2.0 * f - 1.0))
        da = a1 - a0
        da = torch.atan2(torch.sin(da), torch.cos(da))
        aa = a0 + f * da
        p = torch.stack([rr * torch.cos(aa), (1 - f) * p0[:, 1] + f * p1[:, 1], rr * torch.sin(aa)], -1)
        qa, qb = self.settle_q0, self.settle_q1
        dot = (qa * qb).sum(-1)
        qa = torch.where((dot < 0)[:, None], -qa, qa)
        dot = dot.abs()
        th = torch.acos(torch.clamp(dot, max=1.0))
        sth = torch.sin(th).clamp(min=1e-12)[:, None]
        q = torch.where((th < 1e-6)[:, None], qb,
                        (torch.sin((1 - fo) * th)[:, None] * qa + torch.sin(fo * th)[:, None] * qb) / sth)
        q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        w = torch.nonzero(st).flatten()
        if w.numel():
            e = self.settle_eq[w]
            self.eq_data_t[w, e, 3:6] = p[w].to(self.eq_data_t.dtype)
            self.eq_data_t[w, e, 6:10] = q[w].to(self.eq_data_t.dtype)
            self.eq_solref_t[w, e, 0] = (self.soft_solref + f[w] * (self.hold_solref - self.soft_solref)).to(
                self.eq_solref_t.dtype)
        self.settle_k0 = torch.where(st & (f >= 1.0), torch.full_like(self.settle_k0, -1), self.settle_k0)
        self.kind = self.hold_kind()                       # rc-13: classified at the start of each control step

    def _settle_target(self, q0):
        """af_world.World._settle_target: the hold's orientation nearest q0 (k, 4) (the ball's long axis, its x, turned
        onto the link's y, either end, by the least rotation) and how far out the ball swings while it turns."""
        q0 = q0 / q0.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        u = _quat_rotate(q0, torch.tensor([1.0, 0.0, 0.0], device=self.dev).expand_as(q0[:, 1:]))
        t = torch.zeros_like(u)
        t[:, 1] = torch.where(u[:, 1] >= 0, 1.0, -1.0)
        c = (u * t).sum(-1).clamp(-1.0, 1.0)
        ax = torch.cross(u, t, dim=-1)
        sn = ax.norm(dim=-1)
        ang = torch.atan2(sn, c)
        qs = torch.cat([torch.cos(ang / 2)[:, None], torch.sin(ang / 2)[:, None] * ax / sn.clamp(min=1e-12)[:, None]],
                       -1)
        q1 = torch.where((sn < 1e-9)[:, None], q0, _quat_mul(qs, q0))
        return q1, self.hold_off + (self.swing_m - self.hold_off) * sn

    @staticmethod
    def _merge(a, b):
        out = {}
        for k, v in a.items():
            if k in ("ball_zone_entered", "caught", "fumble_hold"):
                out[k] = torch.where(v != (0 if k == "ball_zone_entered" else -1), v, b[k])
            elif k == "progress_m":
                out[k] = b[k]
            elif v.dtype == torch.bool:
                out[k] = v | b[k]
            else:
                out[k] = v + b[k]
        return out

    # ------------------------------------------------------------------ the rules' readings (the match's)
    def down_now(self):
        """(N, R): the match's fall rule now (af_world.World._down: the imu site below fall_z or the trunk tilted
        beyond 60 degrees)."""
        z = self.site_xpos[:, self.imu, 2].float()
        return (z < self.fall_z) | (self._tilt() > self.fall_tilt)

    def _tilt(self):
        q = self.qpos[:, self.r_q7[:, 3:]].float()
        up = 1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)
        return torch.arccos(torch.clamp(up, -1.0, 1.0))

    def in_bounds(self):
        """(N, R): both soles' centres inside the side lines and the end lines (af_world.World._in_bounds_runner)."""
        f = self.site_xpos[:, self.feet, :2].float()                       # (N, R, 2, 2)
        return ((f[..., 1].abs() < self.half_w) & (f[..., 0].abs() < self.end_x)).all(-1)

    def ball_zone(self, bp):
        """+1 where the ball's centre is beyond x = +half_l, -1 beyond -half_l, else 0 (bp (N, 3))."""
        return torch.where(bp[:, 0].abs() > self.half_l, torch.sign(bp[:, 0]).long(),
                           torch.zeros_like(bp[:, 0], dtype=torch.long))

    def ball_out(self, bp):
        """The ball's centre beyond a side line or an end line."""
        return (bp[:, 1].abs() > self.half_w) | (bp[:, 0].abs() > self.end_x)

    def catch_points(self):
        """(N, R, 7, 3): each robot's catch points (af_world.World._catch_points: the cradle in the trunk frame, then
        per side the hand site and two points along the forearm from the elbow link's origin to the hand site)."""
        tp = self.xpos[:, self.trunk_body].float()                          # (N, R, 3)
        tR = self.xmat[:, self.trunk_body].float().reshape(*tp.shape[:2], 3, 3)
        pts = [tp + torch.einsum("nrij,j->nri", tR, self.cradle)]
        h = self.site_xpos[:, self.hands].float()                           # (N, R, 2, 3)
        e = self.xpos[:, self.elbow_body].float()
        for s in range(2):
            pts += [h[:, :, s], e[:, :, s] + (h[:, :, s] - e[:, :, s]) / 3.0,
                    e[:, :, s] + 2.0 * (h[:, :, s] - e[:, :, s]) / 3.0]
        return torch.stack(pts, 2)

    def _point_vel(self, b, p):
        """(..., 3): the world velocity of points p (..., 3) moving with bodies b (index tensor (...,)) of every world
        (mj_objectVelocity from the last step's cvel)."""
        cv = self.cvel[:, b].float()                                           # (N, ..., 6)
        c = self.subtree_com[:, self.body_root[b]].float()
        return cv[..., 3:] + torch.cross(cv[..., :3], p - c, dim=-1)

    def _catch_zone(self, upright, inb, bp, bv):
        """af_world.World._catch's test for every robot (the thrower's exclusion is the caller's): (qualifies (N, R),
        the distance of its nearest qualifying point (N, R), the hand that takes the ball (N, R)). rc-13: only closed
        arms: the hand site and two forearm points of a closed arm, the ball within catch_r and within catch_vrel of
        that point's velocity; the cradle (point 0) with both hands closed and both hand sites within cradle_hands_m of
        it, the ball within catch_vrel of the hand sites' mean velocity (the hand nearer the ball takes it)."""
        pts = self.catch_points()                                              # (N, R, 7, 3)
        dd = torch.linalg.norm(pts - bp[:, None, None, :], dim=-1)             # (N, R, 7)
        hb = self.hand_body                                                    # (R, 2)
        vel = [None] * 7
        hv = [self._point_vel(hb[:, s], pts[:, :, 1 + 3 * s]) for s in range(2)]
        for s in range(2):
            vel[1 + 3 * s] = hv[s]
            vel[2 + 3 * s] = self._point_vel(hb[:, s], pts[:, :, 2 + 3 * s])
            vel[3 + 3 * s] = self._point_vel(hb[:, s], pts[:, :, 3 + 3 * s])
        vel[0] = 0.5 * (hv[0] + hv[1])
        vr = torch.linalg.norm(torch.stack(vel, 2) - bv[:, None, None, :], dim=-1)   # (N, R, 7)
        g = self.grip                                                          # (N, R, 2)
        closed = torch.stack([g[..., 0] & g[..., 1]] + [g[..., 0]] * 3 + [g[..., 1]] * 3, -1)
        hands = torch.linalg.norm(pts[:, :, [1, 4]] - pts[:, :, :1], dim=-1).amax(-1)    # (N, R)
        near_side = (dd[..., 4] < dd[..., 1]).long()                           # the cradle: the hand nearer the ball
        # rc-13: the ball touching a solid geom of a hand link: that arm's points (and the cradle of its side) at 0
        tch = self._touch[:self.n_envs * self.n_robots * 2].view(self.n_envs, self.n_robots, 2) > 0
        tsd = torch.cat([tch.gather(2, near_side[..., None]), tch[..., :1].expand(-1, -1, 3),
                         tch[..., 1:].expand(-1, -1, 3)], -1)
        dd = torch.where(tsd, torch.zeros_like(dd), dd)
        ok = closed & (dd <= self.catch_r) & (vr <= self.catch_vrel)
        ok[..., 0] = ok[..., 0] & (hands <= self.cradle_hands_m)
        d2 = torch.where(ok, dd, torch.full_like(dd, float("inf")))
        dist, which = d2.min(-1)                                               # (N, R)
        side = torch.where(which == 0, near_side, (which >= 4).long())
        q7 = self.qpos[:, self.r_q7].float()
        rel = bp[:, None, :2] - q7[..., :2]
        ang = torch.atan2(rel[..., 1], rel[..., 0]) - _yaw(q7[..., 3:])
        ang = torch.atan2(torch.sin(ang), torch.cos(ang)).abs()
        facing = (ang <= self.catch_facing) | (torch.linalg.norm(rel, dim=-1) <= 1e-6)
        return upright & inb & torch.isfinite(dist) & facing, dist, side

    def _catch_step(self):
        """After a physics step (af_world.World._physics_tick): the catch test while the ball is in the air or loose."""
        upright = ~self.fall_state
        bq = self.qpos[:, self.b_q7].float()
        cz, cdist, cside = self._catch_zone(upright, self.in_bounds(), bq[:, :3], self.qvel[:, self.b_v6[:3]].float())
        self._catch_now(cz, cdist, cside)

    def _catch_now(self, cz, cdist, cside):
        """The nearest robot whose catch test passes takes the ball in flight (not its thrower) or picks up a loose
        ball (the robot it slipped from only fumble_exclude_s after the slip) (no host sync)."""
        R = self.n_robots
        ridx = torch.arange(R, device=self.dev)
        own = ridx[None, :] == self.thrower[:, None]
        free = ~own | (self.loose & ((self.k - self.loose_k) >= self.fumble_exclude))[:, None]
        cand = cz & (self.in_flight | self.loose)[:, None] & (self.holder < 0)[:, None] & free
        cd = torch.where(cand, cdist, torch.full_like(cdist, float("inf")))
        best, who = cd.min(-1)
        got = torch.isfinite(best)
        self._catch_hold_masked(got, who, cside.gather(1, who[:, None])[:, 0])
        self._caught = torch.where(got & (self._caught < 0), who, self._caught)
        self.in_flight = self.in_flight & ~got

    def _events(self) -> dict:
        """The referee's readings of the control step that just ended (af_world.World._referee and its helpers),
        from the same fields the match reads."""
        R, N = self.n_robots, self.n_envs
        A = self._acc
        k = self.k - 1                                            # the step that just ended (the match's k)
        # the fall state (af_world.World._fall_step: down by the fall rule; up again after up_hold_s standing)
        down = self.down_now()
        z = self.site_xpos[:, self.imu, 2].float()
        standing = (z >= self.up_z) & (self._tilt() <= self.up_tilt)
        was = self.fall_state
        fell = ~was & down
        self.up_since = torch.where(was & standing & (self.up_since < 0), k[:, None], self.up_since)
        self.up_since = torch.where(was & ~standing, torch.full_like(self.up_since, -1), self.up_since)
        got_up = was & (self.up_since >= 0) & ((k[:, None] - self.up_since) >= self.up_hold)
        self.fall_state = (was & ~got_up) | fell
        self.up_since = torch.where(got_up | fell, torch.full_like(self.up_since, -1), self.up_since)
        upright = ~self.fall_state
        inb = self.in_bounds()
        bq = self.qpos[:, self.b_q7].float()
        bp, bv = bq[:, :3], self.qvel[:, self.b_v6[:3]].float()
        zone = self.ball_zone(bp)
        cz, cdist, cside = self._catch_zone(upright, inb, bp, bv)
        ridx = torch.arange(R, device=self.dev)               # the referee's step (k already advanced, as the match's)
        free = (ridx[None, :] != self.thrower[:, None]) | ((self.k - self.loose_k) >= self.fumble_exclude)[:, None]
        cover = self.loose[:, None] & (self.fall_state | (A["down_contact"] > 0)) & (A["cover"] > 0) & free
        self._catch_now(cz & ~cover.any(-1, keepdim=True), cdist, cside)   # af_referee: a cover first, then the catch
        caught = self._caught.clone()
        self._caught.fill_(-1)
        ground = A["ball_ground"] > 0
        self.in_flight = self.in_flight & ~ground                 # a pass on the turf is dead; a loose ball stays live
        touch = (A["touch"] > 0).view(N, R, R)
        rc, prog, stopped = self._progress(k, touch)
        ev = dict(ball_contact=A["ball_contact"] > 0, ball_impulse=A["ball_impulse"].clone(),
                  ball_ground=A["ball_ground"] > 0,
                  robot_impulse=(A["robot_imp"] + A["robot_imp_t"]).view(N, R, R),
                  head_impulse=A["head_imp"].view(N, R, R).clone(), touch=touch,
                  runner_contact=rc, progress_m=prog, progress_stopped=stopped, cover=cover,
                  down=self.fall_state | (A["down_contact"] > 0), fell=fell, got_up=got_up,
                  catch_zone=cz, caught=caught, fumble=self._fumble.clone(),
                  released=self._released.clone(), fumble_hold=torch.where(self._fumble, self.fumble_kind,
                                                                           torch.full_like(self.fumble_kind, -1)),
                  ball_zone_entered=torch.where((zone != 0) & (self._prev_zone == 0), zone, torch.zeros_like(zone)))
        self._prev_zone = zone
        self._fumble.zero_()
        self._released.zero_()
        return ev

    def _progress(self, k, touch):
        """The forward-progress reading (af_referee's carrier step, as data): (runner_contact (N,), progress_m (N,),
        stopped (N,)). While the holder touches an opponent (a gap of at most contact_gap_s keeps the window), the
        ball's x in the holder's attacking direction is kept over the last progress window; progress_m: the most of it
        less its oldest (NaN until the window is full); stopped: the window full and progress_m below progress_min_m
        (the match ends the play there, at the best x)."""
        N = self.n_envs
        n = torch.arange(N, device=self.dev)
        h = self.holder.clamp(min=0)
        held = self.holder >= 0
        sgn = torch.where(self.team[h] == 0, 1.0, -1.0)
        x = sgn * self.qpos[:, self.b_x].float()
        opp = self.team[None, :] != self.team[h][:, None]                       # (N, R)
        rc = held & (touch[n, h] & opp).any(-1)
        W, gap = self.fp_w, int(round(self.fp_gap / CONTROL_DT))
        active = (self.fp_k0 >= 0) & (self.fp_runner == self.holder) & held
        start = rc & ~active
        self.fp_k0 = torch.where(start, k, self.fp_k0)
        self.fp_n = torch.where(start, torch.zeros_like(self.fp_n), self.fp_n)
        self.fp_runner = torch.where(start, self.holder, self.fp_runner)
        self.fp_last = torch.where(rc, k, self.fp_last)
        active = (active | start) & ((k - self.fp_last) <= gap)
        self.fp_k0 = torch.where(active, self.fp_k0, torch.full_like(self.fp_k0, -1))
        self.fp_runner = torch.where(active, self.fp_runner, torch.full_like(self.fp_runner, -1))
        slot = self.fp_n % (W + 1)
        self.fp_ring[n, slot] = torch.where(active, x, self.fp_ring[n, slot])
        self.fp_n = torch.where(active, self.fp_n + 1, torch.zeros_like(self.fp_n))
        full = active & (self.fp_n >= W + 1) & ((k - self.fp_k0) >= W)
        oldest = self.fp_ring[n, self.fp_n % (W + 1)]
        prog = torch.where(full, self.fp_ring.amax(-1) - oldest, torch.full_like(oldest, float("nan")))
        return rc, prog, full & rc & (prog < self.fp_min)          # af_referee: in contact this step

    # ------------------------------------------------------------------ the ball in a hand (the match's welds)
    def _body_point_vel(self, w, b, p):
        """(k, 3), (k, 3): the world velocity of points p[i] moving with body b[i] of world w[i] and that body's angular
        velocity (mj_objectVelocity from the last step's cvel)."""
        cv = self.cvel[w, b].float()
        c = self.subtree_com[w, self.body_root[b]].float()
        return cv[:, 3:] + torch.cross(cv[:, :3], p - c, dim=-1), cv[:, :3]

    def _weld(self, w, r, side, rel_p, rel_q, solref):
        """Worlds w: robot r's hand `side` holds the ball at rel_p, rel_q (the hand link's frame) with solref."""
        self.eq_active_t[w] = False
        e = self.eq_id[r, side]
        self.eq_active_t[w, e] = True
        self.eq_data_t[w, e] = 0.0
        self.eq_data_t[w, e, 3:6] = rel_p.to(self.eq_data_t.dtype)
        self.eq_data_t[w, e, 6:10] = rel_q.to(self.eq_data_t.dtype)
        self.eq_data_t[w, e, 10] = 1.0
        self.eq_solref_t[w, e, 0] = float(solref)
        self.eq_solref_t[w, e, 1] = 1.0
        self.holder[w], self.hold_side[w] = r, side
        self.in_flight[w] = False
        self.loose[w] = False
        self.thrower[w] = -1
        self.hold_k0[w] = self.k[w]
        self.slip_acc[w] = 0.0
        self.slip_cnt[w] = 0
        return e

    def _unhold(self, w):
        self.eq_active_t[w] = False
        self.holder[w] = -1
        self.settle_k0[w] = -1

    def _catch_hold_masked(self, got, r, side):
        """af_world.World._caught / _hold_soft in the worlds `got` (N,): welded where it is, softly, to robot r's hand
        `side` (N,), then settled into the hold over settle_s (_pre_step); no host sync."""
        N = self.n_envs
        n = torch.arange(N, device=self.dev)
        bq = self.qpos[:, self.b_q7].float()
        hb = self.hand_body[r, side]
        Rh = self.xmat[n, hb].float().reshape(N, 3, 3)
        rel_p = torch.einsum("kji,kj->ki", Rh, bq[:, :3] - self.xpos[n, hb].float())
        qh = self.xquat[n, hb].float()
        rel_q = _quat_mul(qh * torch.tensor([1.0, -1, -1, -1], device=self.dev), bq[:, 3:])
        q0 = rel_q / rel_q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        q1, rout = self._settle_target(q0)
        e = self.eq_id[r, side]
        g = got[:, None]
        onehot = torch.zeros_like(self.eq_active_t, dtype=torch.bool)
        onehot[n, e] = True
        self.eq_active_t[:] = torch.where(g, onehot.to(self.eq_active_t.dtype), self.eq_active_t)
        row = torch.zeros(N, self.eq_data_t.shape[-1], device=self.dev, dtype=self.eq_data_t.dtype)
        row[:, 3:6], row[:, 6:10], row[:, 10] = rel_p.to(row.dtype), rel_q.to(row.dtype), 1.0
        self.eq_data_t[n, e] = torch.where(g, row, self.eq_data_t[n, e])
        sr = torch.tensor([self.soft_solref, 1.0], device=self.dev, dtype=self.eq_solref_t.dtype).expand(N, 2)
        self.eq_solref_t[n, e] = torch.where(g, sr, self.eq_solref_t[n, e])
        w = lambda new, old: torch.where(got if old.dim() == 1 else g, new, old)  # noqa: E731
        self.holder, self.hold_side = w(r, self.holder), w(side, self.hold_side)
        self.in_flight, self.loose = self.in_flight & ~got, self.loose & ~got
        self.thrower = w(torch.full_like(self.thrower, -1), self.thrower)
        self.hold_k0 = w(self.k, self.hold_k0)
        self.slip_acc = w(torch.zeros_like(self.slip_acc), self.slip_acc)
        self.slip_cnt = w(torch.zeros_like(self.slip_cnt), self.slip_cnt)
        self.settle_k0 = w(self.k, self.settle_k0)
        self.settle_eq = w(e, self.settle_eq)
        self.settle_p0, self.settle_q0 = w(rel_p, self.settle_p0), w(q0, self.settle_q0)
        self.settle_q1, self.settle_rout = w(q1, self.settle_q1), w(rout, self.settle_rout)
        self.settle_p1 = w(self.hold_pos[side], self.settle_p1)

    def _give(self, w, r, side):
        """af_world.World._hold: the ball into robot r's hand `side` at the hold (HOLD_POS, HOLD_QUAT; kinematics
        first), moving with the hand; that hand closes; the weld at the hold's stiffness."""
        with wp.ScopedDevice(self.wp_device):
            mjw.kinematics(self.wm, self.wd)
        side = torch.as_tensor(side, device=self.dev).long().expand(len(w))
        hb = self.hand_body[r, side]
        Rh = self.xmat[w, hb].float().reshape(-1, 3, 3)
        pos = self.xpos[w, hb].float() + torch.einsum("kij,kj->ki", Rh, self.hold_pos[side])
        qb = _quat_mul(self.xquat[w, hb].float(), self.hold_quat.expand(len(w), 4))
        vlin, om = self._body_point_vel(w, hb, pos)
        v = torch.zeros(len(w), 6, device=self.dev)
        v[:, :3] = vlin
        v[:, 3:] = _quat_rotate(qb * torch.tensor([1.0, -1, -1, -1], device=self.dev), om)   # the free joint's spin
        q = torch.cat([pos, qb], -1)                                                         # is in its own frame
        self.qpos[w[:, None], self.b_q7[None, :]] = q.to(self.qpos.dtype)
        self.qvel[w[:, None], self.b_v6[None, :]] = v.to(self.qvel.dtype)
        self._weld(w, r, side, self.hold_pos[side], self.hold_quat.expand(len(w), 4), self.hold_solref)
        self.settle_k0[w] = -1
        self._fp_clear(w)
        self.grip[w, r, side] = True
        self.open_due[w, r, side] = -1

    def _fp_clear(self, ids):
        """A new carry or placement: no forward-progress window (the match's starts with each run)."""
        self.fp_runner[ids] = -1
        self.fp_k0[ids] = -1
        self.fp_last[ids] = -1
        self.fp_n[ids] = 0

    def _robot_idx(self, ids, robot):
        if isinstance(robot, str):
            robot = self.robots.index(robot)
        return torch.as_tensor(robot, device=self.dev).long().expand(len(ids)).clone()

    def give_ball(self, env_ids, robot, side: str = "right") -> dict:
        """Put the ball into robot's hand (side) in worlds env_ids, as the match does after a snap or a hand-off
        (af_world.World._hold). Returns the state."""
        with self._in():
            ids = self._ids(env_ids)
            self._give(ids, self._robot_idx(ids, robot), 0 if side == "left" else 1)
            self._forward()
        self._out()
        return self.state()

    def snap(self, env_ids, snapper, to) -> torch.Tensor:
        """The act field `snap`: in worlds env_ids where the ball is loose on the turf (not held), `snapper` stands
        within the snap distance of the ball, `to` (a team-mate) behind the ball within the snap range and neither is
        down, the ball goes into `to`'s right hand (af_world.World._snap / _do_snap). The line, the downs and the
        fouls at the snap are the referee's, not the twin's. Returns which worlds snapped."""
        with self._in():
            ids = self._ids(env_ids)
            a, b = self._robot_idx(ids, snapper), self._robot_idx(ids, to)
            xy = self.qpos[ids[:, None], self.r_q7[:, :2].reshape(1, -1)].float().view(len(ids), -1, 2)
            k = torch.arange(len(ids), device=self.dev)
            spot = self.qpos[ids][:, self.b_q7[:2]].float()
            sgn = torch.where(self.team[a] == 0, 1.0, -1.0)
            ok = (self.holder[ids] < 0) & ~self.in_flight[ids] & (self.team[a] == self.team[b]) & (a != b) & \
                ~self.fall_state[ids, a] & ~self.fall_state[ids, b] & \
                (torch.linalg.norm(xy[k, a] - spot, dim=-1) <= self.snap_r) & \
                (torch.linalg.norm(xy[k, b] - spot, dim=-1) <= self.snap_to_m) & \
                (sgn * (xy[k, b, 0] - spot[:, 0]) < 0)
            w = ids[ok]
            if w.numel():
                self._give(w, b[ok], 1)
                self._forward()
        self._out()
        return ok

    def handoff(self, env_ids, frm, to) -> torch.Tensor:
        """The act field `handoff`: in worlds env_ids where `frm` holds the ball and `to` (a team-mate, not down)
        stands within the hand-off distance, the ball goes into `to`'s right hand (af_world.World._handoff; the line
        and pass conditions are the referee's). Returns which worlds handed off."""
        with self._in():
            ids = self._ids(env_ids)
            a, b = self._robot_idx(ids, frm), self._robot_idx(ids, to)
            xy = self.qpos[ids[:, None], self.r_q7[:, :2].reshape(1, -1)].float().view(len(ids), -1, 2)
            k = torch.arange(len(ids), device=self.dev)
            ok = (self.holder[ids] == a) & (self.team[a] == self.team[b]) & (a != b) & ~self.fall_state[ids, b] & \
                (torch.linalg.norm(xy[k, a] - xy[k, b], dim=-1) <= self.handoff_m)
            w = ids[ok]
            if w.numel():
                self._give(w, b[ok], 1)
                self._forward()
        self._out()
        return ok

    def _set_hands(self, ids, r, side, closed: bool):
        """af_world.World._set_hand for robot r[i]'s hand `side` (0 left, 1 right) in worlds ids: a closing hand closes
        at once and cancels its pending opening; an opening hand that holds the ball lets it go hand_open_s later (the
        jitter added), an empty one opens at once. Returns which worlds scheduled a release."""
        side = torch.as_tensor(side, device=self.dev).long().expand(len(ids))
        if closed:
            self.grip[ids, r, side] = True
            self.open_due[ids, r, side] = -1
            return torch.zeros(len(ids), dtype=torch.bool, device=self.dev)
        g = self.grip[ids, r, side]
        pending = self.open_due[ids, r, side] >= 0
        holding = (self.holder[ids] == r) & (self.hold_side[ids] == side)
        act = g & ~pending
        late = self.hand_open_s + self.jitter_s * torch.randn(len(ids), generator=self.jgen, device=self.dev)
        steps = torch.clamp(torch.round(torch.clamp(late, min=0.0) / self.phys_dt).long(), min=1)
        sched = act & holding
        self.open_due[ids, r, side] = torch.where(sched, self.k[ids] * self.sub + steps, self.open_due[ids, r, side])
        self.grip[ids, r, side] = torch.where(act & ~holding, torch.zeros_like(g), g)
        return sched

    def grip_hands(self, env_ids, robot, left=None, right=None) -> torch.Tensor:
        """The act fields grip_left / grip_right: "close" (or True) closes the hand at once, "open" (or False) opens
        it (the hand holding the ball lets it go hand_open_s later: af_world.World._set_hand); None leaves it.
        Returns which worlds scheduled a release."""
        out = None
        with self._in():
            ids = self._ids(env_ids)
            r = self._robot_idx(ids, robot)
            for s_, v in ((0, left), (1, right)):
                if v is None:
                    continue
                closed = v in (True, "close", "closed")
                sch = self._set_hands(ids, r, s_, closed)
                out = sch if out is None else out | sch
        self._out()
        return torch.zeros(len(self._ids(env_ids)), dtype=torch.bool, device=self.dev) if out is None else out

    def release(self, env_ids, robot) -> torch.Tensor:
        """The act field `release` (rc-13): in worlds env_ids where `robot` holds the ball its holding hand opens: the
        ball leaves hand_open_s later (a physics step; plus the jitter) with the velocity the hand gave it
        (af_world.World._set_hand / _hand_events); it collides with its thrower at once. Returns which worlds
        scheduled the release."""
        with self._in():
            ids = self._ids(env_ids)
            a = self._robot_idx(ids, robot)
            ok = self.holder[ids] == a
            sch = torch.zeros(len(ids), dtype=torch.bool, device=self.dev)
            if bool(ok.any()):
                w = ids[ok]
                sch[ok] = self._set_hands(w, a[ok], self.hold_side[w], False)
        self._out()
        return sch

    # ------------------------------------------------------------------ placement
    def _ids(self, env_ids):
        if env_ids is None:
            return torch.arange(self.n_envs, device=self.dev)
        return torch.as_tensor(env_ids, device=self.dev).long().reshape(-1)

    def _ridx(self, robots):
        if robots is None:
            return list(range(self.n_robots))
        return [self.robots.index(r) if isinstance(r, str) else int(r) for r in robots]

    def _place_robots(self, ids, ridx, x, y, yaw, q=None, hold_s=None):
        dev, k, nr = self.dev, len(ids), len(ridx)
        hold_s = self.place_hold_s if hold_s is None else float(hold_s)
        def f(v):
            t = torch.as_tensor(v, dtype=torch.float32, device=dev)
            if t.dim() == 1 and nr == 1 and t.shape[0] == k:               # one robot: a value per world
                t = t[:, None]
            return t.expand(k, nr)
        pose = torch.cat([torch.stack([f(x), f(y), torch.full((k, nr), float(self.base_z), device=dev)], -1),
                          T.yaw_quat(f(yaw))], -1).to(self.qpos.dtype)       # (k, nr, 7)
        rest = self.rest.view(self.n_robots, self.nj)[ridx]
        if q is None:
            qj = rest.expand(k, nr, self.nj)
        else:
            qt = torch.as_tensor(q, dtype=torch.float32, device=dev)
            if qt.dim() == 2 and nr == 1 and qt.shape[0] == k:              # one robot: a row per world
                qt = qt[:, None]
            qj = qt.expand(k, nr, self.nj)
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
        pack = self._pack()[ids][:, cols]                                   # (k, ncols, 5)
        for j in range(self.ring.shape[0]):
            self.ring[j, I, C] = pack
        self.tau[I, C] = 0.0
        self.meas_q[I, C] = qj.reshape(k, -1)
        self.meas_qd[I, C] = 0.0
        self.qacc_warmstart[ids] = 0.0
        self.r_held_until[I, ri[None, :]] = (self.k[ids] + int(round(hold_s / CONTROL_DT)))[:, None]
        self.r_held_pose[I, ri[None, :]] = pose
        self.fall_state[I, ri[None, :]] = False
        self.up_since[I, ri[None, :]] = -1
        keep = (self.holder[ids][:, None] == ri[None, :])[..., None]            # a placed robot's hands are closed
        self.grip[I, ri[None, :]] = self.grip[I, ri[None, :]] | ~keep            # (its holder's stay as they are)
        self.open_due[I, ri[None, :]] = torch.where(keep, self.open_due[I, ri[None, :]],
                                                    torch.full_like(self.open_due[I, ri[None, :]], -1))

    def _place_ball(self, ids, pos, vel=None, ang_vel=None, quat=None, in_flight=None, loose=False):
        k, dev = len(ids), self.dev
        self._unhold(ids)
        self.thrower[ids] = -1
        self.loose[ids] = bool(loose)
        self.loose_k[ids] = self.k[ids] - 10 ** 6
        self._fp_clear(ids)
        p = torch.as_tensor(pos, dtype=torch.float32, device=dev)
        if p.shape[-1] == 2:
            p = torch.cat([p, torch.full((*p.shape[:-1], 1), FTM.BALL_R, device=dev)], -1)
        p = p.expand(k, 3)
        qq = torch.tensor([1.0, 0, 0, 0], device=dev) if quat is None else \
            torch.as_tensor(quat, dtype=torch.float32, device=dev)
        qb = torch.cat([p, qq.expand(k, 4)], -1)
        v = torch.zeros(k, 6, device=dev)
        if vel is not None:
            v[:, :3] = torch.as_tensor(vel, dtype=torch.float32, device=dev).expand(k, 3)
        if ang_vel is not None:                    # world frame in; the free joint's angular velocity is local
            w = torch.as_tensor(ang_vel, dtype=torch.float32, device=dev).expand(k, 3)
            qc = qb[:, 3:] * torch.tensor([1.0, -1, -1, -1], device=dev)
            v[:, 3:] = _quat_rotate(qc, w)
        I = ids[:, None]
        self.qpos[I, self.b_q7[None, :]] = qb.to(self.qpos.dtype)
        self.qvel[I, self.b_v6[None, :]] = v.to(self.qvel.dtype)
        self.qacc_warmstart[ids] = 0.0
        self._prev_zone[ids] = self.ball_zone(p)
        if in_flight is None:
            fl = (p[:, 2] > FTM.BALL_R + 0.01) | (v[:, :3].norm(dim=-1) > 1e-6)
        else:
            fl = torch.as_tensor(in_flight, device=dev).bool().expand(k)
        self.in_flight[ids] = fl & ~torch.as_tensor(bool(loose), device=dev)

    def _forward(self):
        with wp.ScopedDevice(self.wp_device):
            mjw.forward(self.wm, self.wd)

    def place_robots(self, env_ids, robots, x, y, yaw, q=None, hold_s: float | None = None) -> dict:
        """Put robots (names or indices) of worlds env_ids upright at (x, y, yaw) (world frame; scalars or (k, len(
        robots)) tensors) at the rest pose (or joints q) and the stand height, at rest; their trunks held hold_s
        (default the match's 1 s after a placement). Returns the state."""
        with self._in():
            self._place_robots(self._ids(env_ids), self._ridx(robots), x, y, yaw, q, hold_s)
            self._forward()
        self._out()
        return self.state()

    def place_ball(self, env_ids, pos, vel=None, ang_vel=None, quat=None, in_flight=None, loose: bool = False) -> dict:
        """Put the ball of worlds env_ids at pos ((k, 3) or (k, 2): lying on the turf) with velocity vel and angular
        velocity ang_vel (world frame; default at rest) and orientation quat (wxyz; default the identity: the long
        axis along x, lying on its side), out of any hand. in_flight: catchable until it touches the turf (the match's
        ball in the air); default: unless placed at rest on the turf. loose: a live loose ball (as after a fumble;
        picked up by an upright robot's closed arm, covered by a downed robot). Returns the state."""
        with self._in():
            self._place_ball(self._ids(env_ids), pos, vel, ang_vel, quat, in_flight, loose)
            self._forward()
        self._out()
        return self.state()

    def reset(self, env_ids=None, offense: str = "A", **kw) -> dict:
        """Worlds env_ids (default all) at the match's formation (af_world.World's formation after a kickoff):
        `offense` in possession at its own 25-yard line, every robot at its formation spot, held 1 s; the ball at rest
        on the offence's spot."""
        if not getattr(self, "_ready", False):
            return T.GpuTwin.reset(self, env_ids=env_ids, **kw)
        ids = self._ids(env_ids)
        k = len(ids)
        spots = FTM.formation(offense)
        with self._in():
            xs = torch.tensor([[spots[r][0] for r in self.robots]], device=self.dev).expand(k, -1)
            ys = torch.tensor([[spots[r][1] for r in self.robots]], device=self.dev).expand(k, -1)
            yaws = torch.tensor([[spots[r][2] for r in self.robots]], device=self.dev).expand(k, -1)
            self._place_robots(ids, list(range(self.n_robots)), xs, ys, yaws)
            bx, by = FTM.ball_spot(offense)
            self._place_ball(ids, (bx, by, FTM.BALL_R))
            self._forward()
        self._out()
        return self.state()

    # ------------------------------------------------------------------ reading the worlds
    def state(self) -> dict:
        if getattr(self, "_quiet", False) or not getattr(self, "_ready", False):
            return {}
        R, nj = self.n_robots, self.nj
        N = self.n_envs
        f = lambda x: x.float()  # noqa: E731
        q7 = f(self.qpos[:, self.r_q7])
        v6 = f(self.qvel[:, self.r_v6])
        bq, bv = f(self.qpos[:, self.b_q7]), f(self.qvel[:, self.b_v6])
        bp = bq[:, :3]
        return dict(
            robots=self.robots, team=self.team,
            joint_pos=f(self.qpos[:, self.r_jq]), joint_vel=f(self.qvel[:, self.r_jv]), row=self.row.view(N, R, nj),
            trunk_pos=q7[..., :3], trunk_quat=q7[..., 3:], trunk_vel=v6[..., :3], trunk_ang_vel=v6[..., 3:],
            gyro=f(self.sensordata[:, self.s_gyro]), accelerometer=f(self.sensordata[:, self.s_acc]),
            trunk_height=f(self.site_xpos[:, self.imu, 2]), yaw=_yaw(q7[..., 3:]),
            foot_pos=f(self.site_xpos[:, self.feet]), hand_pos=f(self.site_xpos[:, self.hands]),
            fallen=self.fall_state.clone(), held=self.k[:, None] < self.r_held_until, in_bounds=self.in_bounds(),
            ball_pos=bp, ball_vel=bv[:, :3], ball_quat=bq[:, 3:], ball_ang_vel=_quat_rotate(bq[:, 3:], bv[:, 3:]),
            ball_zone=self.ball_zone(bp), ball_out=self.ball_out(bp), holder=self.holder.clone(),
            hold_side=self.hold_side.clone(), in_flight=self.in_flight.clone(), thrower=self.thrower.clone(),
            grip=self.grip.clone(), grip_opening=self.open_due >= 0, loose=self.loose.clone(), hold_kind=self.kind.clone(),
            step=self.k, events=self.events)

    def info(self) -> dict:
        out = super().info()
        out.update(robots=self.robots, body=self.body, nconmax=int(self.naconmax // self.n_envs),
                   njmax=int(self.wd.njmax))
        return out

    def overflow(self) -> dict:
        """MuJoCo Warp's buffers in use now: contacts (all worlds) against their capacity, the most constraints of a
        world against njmax (raise nconmax / njmax when either is full: contacts beyond them are dropped)."""
        return {"contacts": int(self.nacon[0]), "naconmax": self.naconmax,
                "nefc_max": int(wp.to_torch(self.wd.nefc).max()), "njmax": int(self.wd.njmax)}


def throughput(tw: AmFootballTwin, seconds: float = 5.0, rows=None) -> dict:
    """Worlds' control steps per second (env steps / s) holding rows (default: the rows in force)."""
    import time
    r = tw.row.clone() if rows is None else rows
    tw.step(r)
    torch.cuda.synchronize(tw.dev) if tw.dev.type == "cuda" else None
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        tw.step(r, n=10)
        n += 10
    torch.cuda.synchronize(tw.dev) if tw.dev.type == "cuda" else None
    dt = time.time() - t0
    return {"num_envs": tw.n_envs, "robots": len(tw.robots), "env_steps_per_s": n * tw.n_envs / dt,
            "robot_steps_per_s": n * tw.n_envs * len(tw.robots) / dt, "seconds": round(dt, 2),
            "sim_seconds_per_s": n * CONTROL_DT * tw.n_envs / dt}


def bench(configs=((8, 8), (1, 1), (1, 0)), envs=(256, 1024, 4096), body="booster_t1_23dof", seconds=8.0,
          warm_s=2.0, device="cuda:0") -> list:
    """Throughput of the twin on this GPU: every robot on rows near its rest pose (0.1 rad of noise per world; no
    balance: after the 1 s hold most robots fall and lie), the ball thrown at 4 m/s from the offence's spot; timed
    after warm_s simulated seconds. GPU memory: what the twin took from the free memory."""
    out = []
    for a, b in configs:
        for n in envs:
            torch.cuda.empty_cache()
            free0 = torch.cuda.mem_get_info(device)[0]
            try:
                tw = AmFootballTwin(body, a, b, num_envs=n, device=device)
                st = tw.reset()
                bx, by = FTM.ball_spot("A")
                tw.place_ball(None, torch.tensor([bx, by, 1.0]), vel=torch.tensor([4.0, 0.5, 2.0]))
                g = torch.Generator(device=tw.dev).manual_seed(0)
                rows = st["joint_pos"] + 0.1 * torch.randn(st["joint_pos"].shape, generator=g, device=tw.dev)
                tw.step(rows, n=int(round(warm_s / CONTROL_DT)))
                torch.cuda.synchronize(tw.dev)
                used = (free0 - torch.cuda.mem_get_info(device)[0]) / 2 ** 30
                r = throughput(tw, seconds=seconds, rows=rows)
            except Exception as e:  # noqa: BLE001  (out of memory: the largest that fits is reported)
                out.append({"team_a": a, "team_b": b, "num_envs": n, "error": f"{type(e).__name__}: {e}"[:200]})
                print(json.dumps(out[-1]), flush=True)
                tw = st = rows = None
                torch.cuda.empty_cache()
                continue
            r.update(team_a=a, team_b=b, body=body, gpu=torch.cuda.get_device_name(tw.dev), gpu_mem_gb=round(used, 2),
                     fallen_frac=round(float(tw.state()["fallen"].float().mean()), 3), buffers=tw.overflow())
            out.append(r)
            print(json.dumps(r), flush=True)
            del tw, st, rows
    return out


__all__ = ["AmFootballTwin", "throughput", "bench", "RULES", "FTM"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="the American football twin's throughput on this GPU")
    ap.add_argument("--body", default="booster_t1_23dof")
    ap.add_argument("--configs", default="8v8,1v1,1v0")
    ap.add_argument("--envs", default="256,1024,4096")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--warm", type=float, default=2.0, help="simulated seconds before timing")
    a = ap.parse_args()
    cf = [tuple(int(x) for x in c.split("v")) for c in a.configs.split(",")]
    bench(cf, [int(x) for x in a.envs.split(",")], a.body, a.seconds, a.warm)
