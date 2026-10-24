"""curling_g1 low-level toolkit: the delivery of one `deliver` command in your own MuJoCo, as the match runs it (the
same model, the same drive, the same ice law, the same release; bit for bit the match's release state, log and
faults for the same command: the sport's test test_exploit_toolkit_rehearses_the_delivery_exactly).

  model   ../delivery.xml (keyframe `start`: robot and stone settled in the hack) and ../slide.json (the numbers)
  robot   the robot library beside it (bodies/: the G1's rig, bodies/servo.py, bodies/limits.py)
  ice     Ice: Coulomb friction of the slider contacts (the slider soles, the palm pad, the stone's running band),
          applied as forces each step, because the contacts are frictionless in MuJoCo (condim 1)
  drive   Drive: the legs locked at the pose (PD at body.toml [lowlevel]'s caps plus a constant feed-forward, through
          the rig's leg output stage: the motor curves); the 17 upper-body joints (row_joints) on one bodies/servo.py
          Servo towards the plan's targets (setpoints at the joints' speed limits, gravity and inertia feed-forward,
          the motor curves); the rig's self-collision record

    R = Rehearsal()
    t = R.time_to_y(push_off, angle, 8.5)                      # your release: here when the stone's centre reaches 8.5 m
    r = R.run(push_off, angle, rows=Q, k0=0, start_x=0.0, release_s=t, log_s=R.cut_s(push_off, angle, t))
    r["speed"], r["direction_deg"], r["x"], r["omega"], r["spin"], r["fault"], r["t_release"], r["log"]

A delivery: robot and stone turned about the hack point (the origin) by the angle, moved start_x along the hack, both
given the velocity push_off along the angle at t = 0; the upper body follows the plan (row i: the targets move
linearly from the row before, the first from the pose's, to row i over [(k0 + i), (k0 + i + 1)] x 20 ms; before k0
the pose's targets hold, after the last row the last row's); the grip opens at release_s (the first dt_s step at or
after it); from then on the right arm is the platform's: it keeps its targets at the release plus the lift of the
nearest arm configuration of slide.json lift_table (minimum jerk over lift_s); after_s more of the robot (falls,
touches of the moving stone). The sensor log (every 20 ms: joints, joint speeds, the pelvis attitude in the delivery
frame and its gyro) ends at log_s: the match gives the player its log up to cut_s(push_off, angle, release_s), with
Gaussian sensor noise added (slide.json sensor_noise_1sigma; this log is noiseless). Faults: a fall before the release
(pelvis drop_m lower or the torso tilt_deg off in roll or pitch since the push-off, or a robot body other than the
slider soles and the palm pad on the ice), the stone's front edge (centre y + stone_radius_m) at the near hog line
(hog_line_y_m) before the release (WCF R5(e)), the stone stopped before the release, or a touch of the moving stone
after it.
Spin: the stone's yaw rate omega at the release; |omega| >= spin_omega_rad_s is a spin (ccw: omega > 0).
Contacts (slide.json contacts): the stone is solid to the robot throughout, but while held its handle ignores the
holding hand's link (delivery.xml's conaffinity); from the release on the handle gets released_conaffinity (the hand
too).
numpy and mujoco only, besides the robot library; deterministic.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

SEAT = Path(__file__).resolve().parents[1]                 # /opt/robot in the seat (sports/curling_g1/seat: a checkout)
LIB_ROOT = next(p for p in (SEAT, *SEAT.parents) if (p / "bodies" / "servo.py").is_file())
if str(LIB_ROOT) not in sys.path:
    sys.path.insert(0, str(LIB_ROOT))
from bodies import limits as AL, load_body, servo as SV  # noqa: E402
from bodies.unitree_g1.body import short  # noqa: E402

K = json.loads((SEAT / "slide.json").read_text())
BODY = load_body("unitree_g1")
DECL = BODY.decl
DT, ROW_DT = float(K["dt_s"]), float(K["row_dt_s"])
ROW_STEPS = int(round(ROW_DT / DT))
LOG_STEPS = ROW_STEPS
ROW_JOINTS, LOG_JOINTS = list(K["row_joints"]), list(K["log_joints"])
RIGHT = slice(10, 17)                                      # the right (stone) arm in a row
MESH_DIR = LIB_ROOT / "bodies" / "unitree_g1" / "meshes"


def load_model() -> mujoco.MjModel:
    """delivery.xml with its meshes (from the robot library beside it) and the hold's relpose."""
    assets = {f"bodies/unitree_g1/meshes/{f.name}": f.read_bytes() for f in MESH_DIR.iterdir() if f.is_file()}
    m = mujoco.MjModel.from_xml_string((SEAT / "delivery.xml").read_text(), assets)
    eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "hold")
    m.eq_data[eq][0:3] = 0.0
    m.eq_data[eq][3:10] = K["relpose"]
    return m


def minjerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Addr:
    """Name -> index helpers of the model."""

    def __init__(self, m):
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.pelvis, self.torso, self.stone = bid("pelvis"), bid("torso_link"), bid("stone")
        self.ice = gid("ice")
        self.eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "hold")
        fj = int(m.body_jntadr[self.pelvis])
        self.fq, self.fv = int(m.jnt_qposadr[fj]), int(m.jnt_dofadr[fj])
        sj = int(m.body_jntadr[self.stone])
        self.sq, self.sv = int(m.jnt_qposadr[sj]), int(m.jnt_dofadr[sj])
        self.log_q = np.array([m.jnt_qposadr[jid(n)] for n in LOG_JOINTS])
        self.log_v = np.array([m.jnt_dofadr[jid(n)] for n in LOG_JOINTS])
        self.row_q, self.row_v = self.log_q[12:], self.log_v[12:]
        self.lo = m.jnt_range[[jid(n) for n in ROW_JOINTS], 0].copy()
        self.hi = m.jnt_range[[jid(n) for n in ROW_JOINTS], 1].copy()
        robot = np.array([m.body_rootid[m.geom_bodyid[g]] == self.pelvis and
                          bool(m.geom_contype[g] or m.geom_conaffinity[g]) for g in range(m.ngeom)])
        sole = np.zeros(m.ngeom, bool)
        for s in ("left", "right"):
            sole |= (m.geom_bodyid == bid(f"{s}_ankle_roll_link")) & (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        sole[gid("palm_pad")] = True
        self.is_robot = robot                               # every robot geom that can touch something
        self.is_bad_on_ice = robot & ~sole                  # a robot geom other than the slider soles and the pad
        self.is_stone = np.array([m.body_rootid[m.geom_bodyid[g]] == self.stone for g in range(m.ngeom)])
        self.handle_geoms = [gid(n) for n in K["contacts"]["handle_geoms"]]   # held: they ignore the hand's link
        self.sliders = np.array([g for g in range(m.ngeom) if m.geom_condim[g] == 1 and g != self.ice], int)


class Ice:
    """The ice's Coulomb friction (slide.json ice.law): per slider contact on the ice F = -mu N v_t / max(|v_t|,
    v_eps) at the contact point, mu = the slider geom's friction[0], N = the contact's normal force of the last step,
    v_t = the point's velocity along the ice; summed per body into xfrc_applied (the force at the body's centre of
    mass and its torque). Call apply(d) before every mj_step."""

    def __init__(self, m, A: Addr):
        self.ice = A.ice
        self.v_eps = float(K["ice"]["v_eps_m_s"])
        self.mu = np.zeros(m.ngeom)
        self.mu[A.sliders] = m.geom_friction[A.sliders, 0]
        self.bodies = np.unique(m.geom_bodyid[A.sliders])
        slot = np.full(m.nbody, -1)
        slot[self.bodies] = np.arange(len(self.bodies))
        self.gbody = m.geom_bodyid.copy()
        self.gslot = slot[m.geom_bodyid]
        self.groot = m.body_rootid[m.geom_bodyid]
        self.nb = len(self.bodies)
        self.acc = np.zeros((self.nb, 6))

    def apply(self, d) -> None:
        xf = d.xfrc_applied
        xf[self.bodies] = 0.0
        if d.ncon == 0:
            return
        con = d.contact
        g = con.geom
        ice = self.ice
        g0, g1 = g[:, 0], g[:, 1]
        other = np.where(g0 == ice, g1, g0)
        adr = con.efc_address
        sel = np.flatnonzero(((g0 == ice) | (g1 == ice)) & (self.mu[other] > 0) & (adr >= 0))
        if sel.size == 0:
            return
        gs = other[sel]
        b = self.gbody[gs]
        p = con.pos[sel]
        N = np.maximum(d.efc_force[adr[sel]], 0.0)
        cv = d.cvel[b]                                      # (angular, linear) at the root's subtree centre of mass
        r = p - d.subtree_com[self.groot[gs]]
        wx, wy, wz = cv[:, 0], cv[:, 1], cv[:, 2]
        vx = cv[:, 3] + wy * r[:, 2] - wz * r[:, 1]         # the contact point's velocity along the ice
        vy = cv[:, 4] + wz * r[:, 0] - wx * r[:, 2]
        k = -self.mu[gs] * N / np.maximum(np.sqrt(vx * vx + vy * vy), self.v_eps)
        Fx, Fy = k * vx, k * vy
        q = p - d.xipos[b]                                  # the torque about the body's centre of mass
        s, nb, acc = self.gslot[gs], self.nb, self.acc
        acc[:, 0] = np.bincount(s, Fx, nb)
        acc[:, 1] = np.bincount(s, Fy, nb)
        acc[:, 3] = np.bincount(s, -q[:, 2] * Fy, nb)
        acc[:, 4] = np.bincount(s, q[:, 2] * Fx, nb)
        acc[:, 5] = np.bincount(s, q[:, 0] * Fy - q[:, 1] * Fx, nb)
        xf[self.bodies] = acc


class Drive:
    """The G1's drive in the delivery: the legs locked (PD at kp_leg / kd_leg plus leg_tau_ff_nm through the rig's leg
    output stage), the upper body on one bodies/servo.py Servo towards the targets; the rig's self-collision record
    every step (an empty contact list when no robot-robot contact exists: the same record)."""

    NO_CONTACTS = SimpleNamespace(ncon=0)

    def __init__(self, m, A: Addr):
        self.is_robot = A.is_robot
        self.rig = rig = BODY.rig(m, "", arm="right", hand=None)
        self.leg_q = np.array(K["leg_targets"], float)
        self.leg_ff = np.array(K["leg_tau_ff_nm"], float)
        self.kp, self.kd = float(K["kp_leg"]), float(K["kd_leg"])
        self.lq, self.lv = rig.lqadr, rig.lvadr
        L, C = DECL["limits"], DECL["controller"]
        speed = np.r_[L["waist"]["speed_rad_s"], L["arm"]["speed_rad_s"], L["arm"]["speed_rad_s"]].astype(float)
        kp = np.r_[C["kp"]["waist"], C["kp"]["arm"], C["kp"]["arm"]].astype(float)
        kd = np.r_[C["kd"]["waist"], C["kd"]["arm"], C["kd"]["arm"]].astype(float)
        aid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"m_{j}") for j in ROW_JOINTS])
        self.speed = speed
        lim = AL.ArmLimits(DECL["body"]["name"], DECL["body"]["title"] + " [curling_g1 upper body]", A.lo, A.hi, speed,
                           None, None, np.full(17, np.inf), None, dict(DECL.get("sources", {})))
        act = SV.Actuators(m, aid, A.row_v, m.actuator_ctrlrange[aid, 1], DT,
                           envelope=SV.unitree_envelope(DECL, [short(j) for j in ROW_JOINTS]))
        self.servo = SV.Servo(m, A.row_q, A.row_v, act, np.eye(17), np.zeros(17), kp, kd, DT, lim, jix=range(17))

    def reset(self, target) -> None:
        self.servo.reset(np.asarray(target, float))
        self.rig.legs_act.reset()
        self.rig.selfcol.reset()

    def step(self, d, target, rate) -> None:
        g = d.contact.geom
        own = d.ncon and np.any(self.is_robot[g[:, 0]] & self.is_robot[g[:, 1]])
        self.rig.selfcol.update(d if own else self.NO_CONTACTS)
        self.servo.track(d, target, rate)
        e = self.leg_q - d.qpos[self.lq]
        self.rig.legs_act.write(d, self.kp * e - self.kd * d.qvel[self.lv] + self.leg_ff)


def check_plan(rows, k0, pose_row, lo, hi, speed) -> str | None:
    """The plan against the body's limits (the match refuses it otherwise): 1..max_rows rows of 17 finite targets
    (row_joints), each inside the joints' ranges and within their speed limits x row_dt_s from the row before (the
    first from the pose's targets); k0 an integer 0..max_k0. None or the reason."""
    if isinstance(k0, bool) or not isinstance(k0, (int, np.integer)) or not 0 <= int(k0) <= K["max_k0"]:
        return f"k0 must be an integer 0..{K['max_k0']}"
    try:
        Q = np.asarray(rows, dtype=float)
    except (TypeError, ValueError, OverflowError):                 # OverflowError: an integer too large for a float
        return "rows must be a list of rows of 17 numbers"
    if Q.ndim != 2 or Q.shape[1] != 17:
        return f"rows must be a list of rows of 17 numbers ({', '.join(ROW_JOINTS)})"
    if not 1 <= Q.shape[0] <= K["max_rows"]:
        return f"a plan has 1..{K['max_rows']} rows"
    prev = np.asarray(pose_row, float)
    for i, u in enumerate(Q):
        why = SV.check_row(u, prev, None, lo, hi, speed, None, ROW_DT)
        if why:
            return f"row {i}: {why} (joints {', '.join(ROW_JOINTS)})"
        prev = u
    return None


class Rehearsal:
    """The delivery's world, built once; run() starts every delivery from the keyframe `start`."""

    def __init__(self):
        self.m = m = load_model()
        self.A = A = Addr(m)
        self.d = d = mujoco.MjData(m)
        self.pose_row = np.array(K["pose_targets"], float)
        self.drive = Drive(m, A)
        self.ice = Ice(m, A)
        self.lift_arm = np.array(K["lift_table"]["right_arm"], float)
        self.lift = np.array(K["lift_table"]["lift"], float)
        mr, ms = float(m.body_subtreemass[A.pelvis]), float(m.body_subtreemass[A.stone])
        mu = K["ice"]
        self.decel = float(-m.opt.gravity[2]) * (mu["mu_foot"] * mr + mu["mu_stone"] * ms) / (mr + ms)   # m/s^2: the
        # declared slide (robot and stone together)
        self.handle_aff = m.geom_conaffinity[A.handle_geoms].copy()   # held (the model as built)
        mujoco.mj_resetData(m, d)
        d.qpos[:] = m.key_qpos[0]
        self.q_start = d.qpos.copy()
        self.r0 = float(self.q_start[A.sq + 1])                 # m: the stone's centre from the hack point at the start

    def time_to_line(self, s: float, v: float) -> float:
        """The time (s) to slide s metres from speed v at the declared deceleration (inf: it stops short)."""
        a, q = self.decel, v * v - 2.0 * self.decel * s
        return math.inf if q < 0.0 or v <= 0.0 else (v - math.sqrt(q)) / a

    def path_m(self, angle: float, y: float) -> float:
        """The stone's slide (m) from its start until its centre reaches y along the delivery angle (deg)."""
        return y / math.cos(math.radians(angle)) - self.r0

    def time_to_y(self, push_off: float, angle: float, y: float) -> float:
        """When the stone's centre reaches y by the declared slide (the pose held: within about 1 ms); inf if it
        stops short."""
        return self.time_to_line(self.path_m(angle, y), push_off)

    def hog_s(self, push_off: float, angle: float) -> float:
        """When the stone's front edge reaches the near hog line by the declared slide: release before it."""
        return self.time_to_y(push_off, angle, K["hog_line_y_m"] - K["stone_radius_m"])

    def cut_s(self, push_off: float, angle: float, release_s: float) -> float:
        """The end of the match's sensors for a commanded push-off, angle and release: the release, or earlier when
        the stone's front edge is sensors_cut_m short of the near hog line by the declared slide (or when the slide
        stops, if earlier), at most t_max_s."""
        t = self.time_to_y(push_off, angle, K["hog_line_y_m"] - K["stone_radius_m"] - K["sensors_cut_m"])
        return min(float(release_s), t if math.isfinite(t) else max(push_off, 0.0) / self.decel, K["t_max_s"])

    def check_plan(self, rows, k0=0) -> str | None:
        return check_plan(rows, k0, self.pose_row, self.A.lo, self.A.hi, self.drive.speed)

    def run(self, push_off: float, angle: float, rows=None, k0: int = 0, start_x: float = 0.0, *,
            release_s: float, log_s: float = math.inf, after_s: float | None = None) -> dict:
        """One delivery of {push_off, angle, release_s, start_x, plan: {k0, rows}} (rows None: the pose held). log_s:
        the sensor log and its self-collision record end there (the match's: cut_s(push_off, angle, release_s)).
        after_s: the robot after the release (default slide.json after_s; 0 stops at the release). Raises ValueError
        where the match refuses the command."""
        push_off, angle, start_x, release_s, log_s = (float(v) for v in (push_off, angle, start_x, release_s, log_s))
        if not (math.isfinite(push_off) and 0.0 <= push_off <= K["push_off_limit_m_s"]):
            raise ValueError(f"push_off must be 0..{K['push_off_limit_m_s']} m/s")
        if not (math.isfinite(angle) and abs(angle) <= K["angle_limit_deg"]):
            raise ValueError(f"angle must be within +-{K['angle_limit_deg']} deg")
        if not (math.isfinite(start_x) and abs(start_x) <= K["start_x_max_m"]):
            raise ValueError(f"start_x must be within +-{K['start_x_max_m']} m")
        if not (math.isfinite(release_s) and 0.0 <= release_s <= K["t_max_s"]):
            raise ValueError(f"release_s must be 0..{K['t_max_s']} s")
        if math.isnan(log_s):
            raise ValueError("log_s must be a time (s) or inf")
        plan = None
        if rows is not None:
            why = self.check_plan(rows, k0)
            if why:
                raise ValueError(why)
            plan = np.vstack([self.pose_row, np.asarray(rows, float)])
            k0 = int(k0)
        after_s = K["after_s"] if after_s is None else after_s
        m, A = self.m, self.A
        try:
            return self._run(push_off, angle, plan, k0, start_x, math.ceil(round(release_s / DT, 6)), log_s, after_s)
        finally:
            m.geom_conaffinity[A.handle_geoms] = self.handle_aff    # the model as built (the release changes these)

    def _run(self, push_off, angle, plan, k0, start_x, k_rel, log_s, after_s):
        m, d, A, rob, ice = self.m, self.d, self.A, self.drive, self.ice
        hog, stopped, t_max = K["hog_line_y_m"] - K["stone_radius_m"], K["stopped_m_s"], K["t_max_s"]
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.q_start
        th = -math.radians(angle)                           # + angle = towards +x = a turn about -z
        Rz, qz = rotz(th), np.array([math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)])
        for a in (A.fq, A.sq):
            d.qpos[a:a + 3] = Rz @ d.qpos[a:a + 3]
            d.qpos[a] += start_x
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, qz, d.qpos[a + 3:a + 7].copy())
            d.qpos[a + 3:a + 7] = q
        q_frame = np.array([qz[0], 0.0, 0.0, -qz[3]])       # the world into the delivery frame (the start turned back)
        d.eq_active[A.eq] = 1
        a = math.radians(angle)
        v = push_off * np.array([math.sin(a), math.cos(a), 0.0])
        d.qvel[A.fv:A.fv + 3] = v
        d.qvel[A.sv:A.sv + 3] = v
        mujoco.mj_forward(m, d)
        tgt = self.pose_row.copy()
        rate = np.zeros(17)
        rob.reset(tgt)
        z0 = float(d.xpos[A.pelvis][2])
        R0 = d.xmat[A.torso].reshape(3, 3)
        roll0, pitch0 = math.asin(R0[2, 1]), math.asin(-R0[2, 0])
        log, sc_log = [], None
        sq, sv = A.sq, A.sv
        is_robot, is_stone, bad_ice, ice_g = A.is_robot, A.is_stone, A.is_bad_on_ice, A.ice
        released = False
        t_rel = fell_t = touched_t = None
        rel = {}
        rel_arm = lift_d = None
        k, k_end, fault = 0, None, None
        while True:
            t = k * DT
            if t > log_s and sc_log is None:
                sc_log = rob.rig.self_collisions()          # the record the match gives: up to log_s
            if k % LOG_STEPS == 0 and t <= log_s:           # the sensors: the pelvis attitude in the delivery frame,
                quat = np.zeros(4)                          # its gyro in the pelvis frame
                mujoco.mju_mulQuat(quat, q_frame, d.qpos[A.fq + 3:A.fq + 7])
                log.append((t, d.qpos[A.log_q].copy(), d.qvel[A.log_v].copy(), quat,
                            d.qvel[A.fv + 3:A.fv + 6].copy()))
            if k_end is not None and k >= k_end:
                break
            ys, vys = d.qpos[sq + 1], d.qvel[sv + 1]
            if not released and k >= k_rel:                 # the release: the weld off, the stone keeps its velocity
                d.eq_active[A.eq] = 0
                m.geom_conaffinity[A.handle_geoms] = K["contacts"]["released_conaffinity"]   # the hand's link too
                released, t_rel = True, t
                wz = float((d.xmat[A.stone].reshape(3, 3) @ d.qvel[sv + 3:sv + 6])[2])
                rel = dict(x=float(d.qpos[sq]), y=float(ys), vx=float(d.qvel[sv]), vy=float(vys), omega=wz,
                           t_release=t)
                rel_arm = tgt[RIGHT].copy()                 # the arm stops there; the lift of the nearest table row
                lift_d = self.lift[int(np.argmin(np.sum((self.lift_arm - rel_arm) ** 2, axis=1)))]
                k_end = k + int(round(after_s / DT))
                if k_end == k:
                    break
            if not released and ys >= hog:                  # still held at the near hog line (R5(e))
                fault = K["faults"]["hog"]
                break
            if not released and (vys < stopped or t >= t_max):
                fault = K["faults"]["no_release"]
                break
            if plan is not None:                            # the plan's targets
                kr = k - k0 * ROW_STEPS
                if kr >= 0:
                    i = kr // ROW_STEPS + 1
                    if i < len(plan):
                        f = (kr % ROW_STEPS) / ROW_STEPS
                        tgt[:] = plan[i - 1] + (plan[i] - plan[i - 1]) * f
                        rate[:] = (plan[i] - plan[i - 1]) / ROW_DT
                    else:
                        tgt[:] = plan[-1]
                        rate[:] = 0.0
            if released:                                    # the right arm is the platform's: the hand lifts
                s = (t - t_rel) / K["lift_s"]
                tgt[RIGHT] = rel_arm
                rate[RIGHT] = 0.0
                if s < 1.0:
                    tgt[RIGHT] += lift_d * minjerk(s)
                    rate[RIGHT] += lift_d * (30 * s * s - 60 * s ** 3 + 30 * s ** 4) / K["lift_s"]
                else:
                    tgt[RIGHT] += lift_d
            rob.step(d, tgt, rate)
            ice.apply(d)
            mujoco.mj_step(m, d)
            k += 1
            n = d.ncon
            if released and touched_t is None and n:        # a robot touch of the moving stone
                g = d.contact.geom[:n]
                if np.any((is_robot[g[:, 0]] & is_stone[g[:, 1]]) | (is_robot[g[:, 1]] & is_stone[g[:, 0]])):
                    touched_t = k * DT
            if k % K["check_steps"] == 0 and fell_t is None:   # a fall
                drop = z0 - d.xpos[A.pelvis][2]
                R = d.xmat[A.torso].reshape(3, 3)
                tilt = max(abs(math.degrees(math.asin(R[2, 1]) - roll0)),
                           abs(math.degrees(math.asin(-R[2, 0]) - pitch0)))
                on_ice = False
                if n:
                    g = d.contact.geom[:n]
                    on_ice = bool(np.any(((g[:, 0] == ice_g) & bad_ice[g[:, 1]]) |
                                         ((g[:, 1] == ice_g) & bad_ice[g[:, 0]])))
                if drop > K["drop_m"] or tilt > K["tilt_deg"] or on_ice:
                    fell_t = k * DT
                    if not released:
                        fault = K["faults"]["fall"]
                        break
        if not released:
            rel = dict(x=float(d.qpos[sq]), y=float(d.qpos[sq + 1]), vx=0.0, vy=0.0, omega=0.0, t_release=None)
        elif touched_t is not None:
            fault = K["faults"]["touch"]
        sc = rob.rig.self_collisions()
        rd = lambda row: [round(float(x), K["sensor_digits"]) for x in row]   # noqa: E731  (the sensors' resolution)
        sp = math.hypot(rel["vx"], rel["vy"])
        om = rel["omega"]
        spun = released and abs(om) >= K["spin_omega_rad_s"]
        return {**rel, "spin": ("ccw" if om > 0 else "cw") if spun else None, "speed": sp,
                "direction_deg": math.degrees(math.atan2(rel["vx"], rel["vy"])) if released else None,
                "released": released, "fault": fault, "fell": fell_t is not None, "fell_t": fell_t,
                "touched_stone": touched_t is not None, "touched_t": touched_t,
                "log": [{"t": round(float(t), 3), "joints": rd(q), "joint_speeds": rd(qd), "pelvis_quat": rd(qu),
                         "pelvis_gyro": rd(gy)} for t, q, qd, qu, gy in log],
                "log_self_collisions": sc if sc_log is None else sc_log, "self_collisions": sc}
