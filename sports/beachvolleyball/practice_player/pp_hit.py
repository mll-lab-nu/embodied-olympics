"""beach volleyball's low-level reference skill (robot and mode rule 4): hit(in_s, arm, p, n, speed) from the toolkit
only (the robot model /opt/ro/g1_robot_only.xml, the IK library /opt/ro/bodies/control/kinematics.py, the arbiter's plan
command), the way a low-level player would. On MuJoCo's Jacobians (the IK library's), Levenberg-Marquardt puts the palm
(both: the two palms 8 cm either side of p, across the stroke) at p with its normal along n, on the trunk as it is now;
the arm joints' rates that move it at `speed` along n come from the palm's Jacobian (least norm, the wrists the least);
the arms swing into that straight stroke from where they are sent now (a cubic over its last SWING s; before, they brake
to a hold), pass p at in_s and brake after; each row carries the torque the swing needs there (gravity, its speeds and
accelerations: the IK library's bias forces and mass matrix), so the servo's gains only correct. The robot's arms cannot
pass through its body (self-collision): of the IK's postures (from where the arms are sent, then other starts) the swing
taken is the first whose arms keep CLEAR from the trunk, the legs and each other (the robot's self-collision pairs, the
palms' too: the toolkit's robot.py and bodies/selfcollision.py). step(): every 20 ms in the last WINDOW s the same again
from the body then (the trunk sways and turns while the arms swing). As the platform's planner makes them (plan.py), a
still palm of one arm (|speed| <= BLOCK_SPEED, not holding the ball) is a block: the arm straight along n, the wrist's
yaw on its stop (the IK library), there BLOCK_EARLY s before the contact; a hit faster than STROKE_SPEED a stroke of
our library (strokes.py, strokes.npz: the platform's strokes measured under open robot control), the contact nearest
the hit. strokes_spec(): a few of their contacts (the oracle's table, as /spec strokes); serves_spec(): our two-hand
services (serves.json).
Deterministic, numpy + mujoco."""

import itertools
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEAT = HERE / "seat" if (HERE / "seat").is_dir() else HERE.parent / "seat"   # the sport's public robot models (its
                                                            # container: [devworld.practice_player] files)
sys.path.insert(0, str(HERE))                               # (our stroke library and IK library)

import numpy as np  # noqa: E402

import pp_kinematics  # noqa: E402
import pp_strokes as S  # noqa: E402

Kinematics = pp_kinematics.Kinematics
TWIN = "r0_"                                                # the twin model's names (seat/g1_twin.xml: robot 0)

DT, CRUISE, BOTH, STOP = 0.01, 0.025, 0.08, 0.15   # s, s of straight stroke either side, m between the palms, s braking
WINDOW, LAST = 0.3, 0.035                          # s before the contact: corrections from the body between these
KP, KD = 400.0, 10.0                               # the arm plan's gains (the arbiter's caps)
SWING = 0.35                                       # s: the arms swing into the stroke over at most this
WRIST = 6.0                                        # how much less the wrists move in a stroke
RATE_SHARE = 0.9                                   # the rows' rates within this share of the joints' speed limits
ARM = slice(15, 29)
FF_SHARE = 0.9                                     # the feed-forward torques within this share of the limits
CLEAR = 0.005                                      # m: the gap an arm keeps from the body (convex hulls)
ARM_LINKS = ("shoulder", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")   # the arms' links
POSES = ((-1.5, 0.2, 0.0, 1.5, 0.0, 0.0, 0.0),      # other starts of the IK (the left arm; the right mirrored):
         (-2.9, 0.2, 0.0, 1.5, 0.0, 0.0, 0.0),      # forward, up, up with the hand back, low in front with the
         (-2.2, 0.3, 0.0, 0.3, 0.0, -1.2, 0.0),     # upper arm turned out (an underhand serve's)
         (-0.45, 0.24, -0.77, 0.65, 0.81, 0.05, 0.2))
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1])
BLOCK_SPEED, STROKE_SPEED = 0.3, 5.0               # m/s: a still palm is a block; a faster hit than this a stroke
ELBOW_STRAIGHT, BLOCK_EARLY = 1.394, 0.4           # rad: a block's elbow (the longest arm); s: there before contact
BLOCK_SHARE = 0.2                                  # a block's move within this share of the joints' speeds (a fast
                                                   # swing of a straight arm turns the robot on its feet)
BLOCK_SEEDS = ((-0.3, 0.2, 0.0, 1.4, 0.0, 0.0, 0.0), (-1.5, 0.3, 0.0, 1.4, 0.0, 0.0, 0.0),   # the left arm's starts
               (-2.6, 0.3, 0.0, 1.4, 0.0, 0.0, 0.0), (-0.8, 1.0, 0.0, 1.4, 0.0, 0.0, 0.0))   # of a block posture
STROKE_SHARE, HOLD_MIN = 0.4, 10                   # a stroke's windup within this share of the speed limits; its hold
TOL = (0.05, 8.0, 0.3, 0.1)                        # the hit contract's tolerances (m, deg, m/s and its share)
SPEC = {"strokes": ("open", (0.0, 0.0, -3.0), ((-0.6, 0.6), (-0.7, 0.4), (0.75, 1.6)), (-20.0, 70.0))}   # as plan.py's

_S: dict = {}


def _kin():
    if "K" not in _S:
        _S["K"] = Kinematics(SEAT / "g1_robot_only.xml")
    return _S["K"]


def warm():
    """The kinematics, the collision model and the stroke library loaded now (before play: else the first hit's
    decision loads them, 40-90 ms)."""
    _meshes(_kin())
    _lib()


def _base(K, state):
    """The pelvis's pose from the state (its x, y, quaternion; its height from the trunk's)."""
    q, quat, z = np.asarray(state["joints"], float), np.asarray(state["pelvis_quat"], float), 0.75
    for _ in range(2):
        K.set_state([state["x"], state["y"], z], quat, q)
        z += state["z"] - K.body_pose("torso_link")[0][2]
    return np.array([state["x"], state["y"], z]), quat


def _solve(K, bp, bq, q, site, pos, n, cols, lo, hi):
    """Levenberg-Marquardt on one palm (the site): its centre at pos, its normal (the site's y axis) along n or -n,
    moving only the joints `cols` (its arm) within [lo, hi]; from q. The joints, or None (1 mm, 0.6 deg not reached)."""
    def err(q):
        K.set_state(bp, bq, q)
        c, R = K.site_pose(site)
        y = R[:, 1]
        return np.r_[pos - c, 0.3 * ((n if y @ n >= 0 else -n) - y)], y
    e, y = err(q)
    lam = 1e-3
    for _ in range(60):
        if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 0.003:
            return q
        Jp, Jr = K.site_jacobian(site, joints=cols)
        J = np.vstack([Jp, 0.3 * np.cross(Jr.T, y).T])           # d y = w x y
        q1 = q.copy()
        q1[cols] = np.clip(q[cols] + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e), lo[cols], hi[cols])
        e1, y1 = err(q1)
        if e1 @ e1 < e @ e:
            q, e, y, lam = q1, e1, y1, max(lam / 3, 1e-6)
        else:
            lam *= 4
            if lam > 10:
                return None
    return None


def _meshes(K):
    """The robot with its collision meshes and self-collision pairs (the toolkit's robot.py and bodies/selfcollision.py:
    the arms against the trunk, the legs and each other, the palms too): (model, data, its joints' qpos addresses in
    the IK library's order, the pairs an arm or a palm is in)."""
    if "M" not in _S:
        import mujoco
        m = mujoco.MjModel.from_xml_path(str(SEAT / "g1_twin.xml"))      # (its collision meshes and pairs)
        arm = {b for b in range(m.nbody) if any(x in m.body(b).name for x in ARM_LINKS)}
        pairs = [(int(m.pair_geom1[i]), int(m.pair_geom2[i])) for i in range(m.npair)
                 if m.geom_bodyid[m.pair_geom1[i]] in arm or m.geom_bodyid[m.pair_geom2[i]] in arm]
        qadr = np.array([m.jnt_qposadr[m.joint(TWIN + j).id] for j in K.joints])
        _S["M"] = (m, mujoco.MjData(m), qadr, pairs)
    return _S["M"]


def _clear(K, bp, bq, q, rows) -> bool:
    """Every other row's arms at least CLEAR from the trunk, the legs and each other (the robot's self-collision
    pairs), the trunk as it is now."""
    import mujoco
    m, d, qadr, pairs = _meshes(K)
    d.qpos[:3], d.qpos[3:7] = bp, bq
    for row in rows[::2]:
        qq = q.copy()
        qq[ARM] = row
        d.qpos[qadr] = qq
        mujoco.mj_kinematics(m, d)
        for a, b in pairs:
            if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) < m.geom_rbound[a] + m.geom_rbound[b] + CLEAR and \
                    mujoco.mj_geomDistance(m, d, a, b, CLEAR, None) < CLEAR:
                return False
    return True


def _plan(state, spec, left, arm, p, n, speed, seed=None):
    """The arm plan (or None) of a hit `left` s from now; the IK from `seed` (the arms at the contact of the plan
    being corrected: the same posture), else from where the arms are sent now, then from POSES; the first swing whose
    arms stay out of the body."""
    if left - CRUISE < 0.01:
        return None
    K = _kin()
    J = spec["robot"]["joints"]
    lo, hi = np.array([j["range"][0] for j in J]), np.array([j["range"][1] for j in J])
    vmax = np.array([j["speed_rad_s"] for j in J])
    p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
    bp, bq = _base(K, state)
    q = np.asarray(state["joints"], float).copy()
    q[ARM] = state["arm_targets"] if seed is None else seed
    K.set_state(bp, bq, q)
    Rt = K.body_pose("torso_link")[1]
    left_of = np.array([-Rt[1, 0], Rt[0, 0], 0.0]) / math.hypot(Rt[0, 0], Rt[1, 0])
    lat = np.cross([0.0, 0.0, 1.0], n) if abs(n[2]) < 0.95 else left_of
    lat = lat / np.linalg.norm(lat) * (1.0 if lat @ left_of >= 0 else -1.0)    # + = the robot's left
    sides = {"left": ["left"], "right": ["right"], "both": ["left", "right"]}[arm]
    found = {}

    def posture(side, k):                                    # side's IK from start k (0: where it is sent), or None
        if (side, k) not in found:
            j0 = 15 if side == "left" else 22
            pos = p + (BOTH if side == "left" else -BOTH) * lat * (len(sides) == 2)
            start = q.copy()
            if k:
                start[j0:j0 + 7] = np.array(POSES[k - 1]) * (MIRROR if side == "right" else 1)
            got = _solve(K, bp, bq, start, f"{side}_palm", pos, n, np.arange(j0, j0 + 7), lo + 0.05, hi - 0.05)
            found[side, k] = None if got is None else got[j0:j0 + 7]
        return found[side, k]

    for ks in itertools.product(range(len(POSES) + 1), repeat=len(sides)):
        qc = q.copy()
        for side, k in zip(sides, ks):
            got = posture(side, k)
            if got is None:
                break
            j0 = 15 if side == "left" else 22
            qc[j0:j0 + 7] = got
        else:
            plan = _rows(K, bp, bq, qc, sides, state, left, n, speed, lo, hi, vmax)
            if plan is not None and _clear(K, bp, bq, q, plan["q"]):
                cap = FF_SHARE * np.array([j["torque_nm"] for j in J])[ARM]
                _S["seed"] = qc[ARM]
                plan["tau"] = np.round(np.clip(_tau(K, bp, bq, q, plan), -cap, cap), 3).tolist()
                return _platform(plan, spec, state, lo, hi, vmax)
    return None


def _platform(plan, spec, state, lo, hi, vmax):
    """Under open robot control (spec open_control) the PD gains may be the platform's and feed-forward torques not
    accepted: then no kp / kd, and the torque the swing needs is sent the only way left, as an offset of the targets
    (tau / kp: the PD gives that torque while the arm tracks its rows), the rows kept within the joints' ranges and
    speed limits from where the arms are sent now."""
    pd = (spec.get("open_control") or {}).get("pd")
    if not pd:
        return plan
    if pd.get("gains") == "fixed":
        plan.pop("kp", None)
        plan.pop("kd", None)
    if not pd.get("feedforward"):
        tau = np.asarray(plan.pop("tau"), float)
        kp = np.asarray(pd["kp"], float)[ARM] if pd.get("gains") == "fixed" else np.full(14, KP)
        q = np.clip(np.asarray(plan["q"], float) + tau / kp, lo[ARM] + 1e-6, hi[ARM] - 1e-6)
        step, prev = 0.98 * vmax[ARM] * DT, np.asarray(state["arm_targets"], float)
        for k in range(len(q)):
            q[k] = prev = np.clip(q[k], prev - step, prev + step)
        plan["q"] = np.round(q, 6).tolist()
    return plan


def _tau(K, bp, bq, q, plan) -> np.ndarray:
    """The rows' feed-forward torques: what gravity, the swing's speeds and its accelerations need of the arm motors
    (the model's bias forces and mass matrix along the rows, the trunk as it is now)."""
    rows, rates = np.array(plan["q"]), np.array(plan["qd"])
    acc = np.gradient(rates, DT, axis=0)
    out, f, a = [], np.zeros(K.m.nv), np.zeros(K.m.nv)
    for row, rate, ac in zip(rows, rates, acc):
        qq, dq = q.copy(), np.zeros(29)
        qq[ARM], dq[ARM] = row, rate
        K.set_state(bp, bq, qq, dq=dq)
        a[:], a[K.vadr[ARM]] = 0.0, ac
        K.mj.mj_mulM(K.m, K.d, f, a)
        out.append(K.bias(np.arange(15, 29)) + f[K.vadr[ARM]])
    return np.array(out)


def _rows(K, bp, bq, q, sides, state, left, n, speed, lo, hi, vmax):
    """The arm plan of the swing to the contact posture q (its stroke's rates from the palm's Jacobian), or None (a
    joint's range or speed broken)."""
    K.set_state(bp, bq, q)
    qd = np.zeros(29)
    for side in sides:
        j0 = 15 if side == "left" else 22
        Jp, _ = K.site_jacobian(f"{side}_palm", joints=np.arange(j0, j0 + 7))
        W = np.diag(1.0 / np.array([1, 1, 1, 1, WRIST, WRIST, WRIST]))
        qd[j0:j0 + 7] = W @ Jp.T @ np.linalg.solve(Jp @ W @ Jp.T, speed * n)
    if (np.abs(qd[ARM]) > 0.8 * vmax[ARM]).any():
        return None
    q_c, v_c = q[ARM], qd[ARM]
    k_a, k_b = int(math.ceil((left - CRUISE) / DT)), int(math.floor((left + CRUISE) / DT))
    a0 = np.asarray(state["arm_targets"], float)
    v0 = np.asarray(state.get("arm_target_rates") or np.zeros(14), float)
    T, rows = k_a * DT, []
    t0 = max(0.0, T - SWING)                                 # the swing starts here; before, the arms brake to a hold
    a1, v1 = a0 + v0 * t0 / 2, (v0 if t0 == 0 else np.zeros(14))
    for k in range(1, min(300, k_b + int(STOP / DT) + 2)):
        t = k * DT
        if t < t0:
            row = a0 + v0 * (t - t * t / (2 * t0))
        elif k < k_a:                                        # cubic Hermite: (a1, v1) -> (stroke start, its rates)
            s, h = (t - t0) / (T - t0), T - t0
            row = ((2 * s**3 - 3 * s**2 + 1) * a1 + (s**3 - 2 * s**2 + s) * h * v1
                   + (-2 * s**3 + 3 * s**2) * (q_c + v_c * (T - left)) + (s**3 - s**2) * h * v_c)
        elif k <= k_b:
            row = q_c + v_c * (t - left)
        else:
            tau = min(t - k_b * DT, STOP)
            row = q_c + v_c * (k_b * DT - left) + v_c * (tau - tau * tau / (2 * STOP))
        rows.append(np.clip(row, lo[ARM], hi[ARM]))
    rows = np.array(rows)
    rates = np.diff(np.vstack([a0, rows]), axis=0) / DT
    if (np.abs(rates) > RATE_SHARE * vmax[ARM]).any():           # (the servo overshoots a little: a margin)
        return None
    return {"type": "plan", "groups": ["arms"], "q": np.round(rows, 6).tolist(),
            "qd": np.round(rates, 4).tolist(), "kp": KP, "kd": KD}


def anchored(cmd, state, spec):
    """In a match with the skill in the loop the call's compute counts (spec timing): the command takes effect only
    after the call returns, so its rows start at the step the call arrived (k0 = state['step']; the rows already past
    are skipped) and the contact keeps its time. Elsewhere (the API test) as it is."""
    if cmd is not None and (spec.get("timing") or {}).get("compute_counts") and state.get("step") is not None:
        cmd["k0"] = int(state["step"])
    return cmd


def _limits(spec):
    J = spec["robot"]["joints"]
    return (np.array([j["range"][0] for j in J]), np.array([j["range"][1] for j in J]),
            np.array([j["speed_rad_s"] for j in J]))


def _block(state, spec, left, arm, p, n):
    """A block's arm plan (or None): the forearm along n, the palm's normal along n, the elbow straight, the wrist's
    yaw on its stop (the right arm's lower one, the left's upper one), on the trunk as it is now (Levenberg-Marquardt
    on the shoulder and the wrist's roll and pitch, from the arm sent now, else BLOCK_SEEDS); its palm's centre within
    TOL of p; reached in a minimum-jerk move within BLOCK_SHARE of the joints' speeds BLOCK_EARLY s before the contact,
    held."""
    K, (lo, hi, vmax) = _kin(), _limits(spec)
    p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
    bp, bq = _base(K, state)
    q0 = np.asarray(state["joints"], float).copy()
    q0[ARM] = state["arm_targets"]
    j0 = 15 if arm == "left" else 22
    free = j0 + np.array([0, 1, 2, 4, 5])

    def res(x, start):
        K.set_state(bp, bq, x)
        f = K.body_pose(f"{arm}_wrist_roll_link")[0] - K.body_pose(f"{arm}_elbow_link")[0]
        y = K.site_pose(f"{arm}_palm")[1][:, 1]
        return np.r_[f / np.linalg.norm(f) - n, (y if y @ n >= 0 else -y) - n, 0.02 * (x - start)[free]]
    for seed in [q0[j0:j0 + 7]] + [np.array(b) * (MIRROR if arm == "right" else 1) for b in BLOCK_SEEDS]:
        x = q0.copy()
        x[j0:j0 + 7] = np.clip(seed, lo[j0:j0 + 7] + 0.05, hi[j0:j0 + 7] - 0.05)
        x[j0 + 3], x[j0 + 6] = ELBOW_STRAIGHT, hi[j0 + 6] if arm == "left" else lo[j0 + 6]
        start, lam = x.copy(), 1e-2
        r = res(x, start)
        for _ in range(60):
            Jm = np.empty((len(r), len(free)))
            for c, k in enumerate(free):
                dx = x.copy()
                dx[k] += 1e-6
                Jm[:, c] = (res(dx, start) - r) / 1e-6
            x1 = x.copy()
            x1[free] = np.clip(x[free] + np.linalg.solve(Jm.T @ Jm + lam * np.eye(len(free)), -Jm.T @ r),
                               lo[free] + 0.05, hi[free] - 0.05)
            r1 = res(x1, start)
            x, r, lam = (x1, r1, lam * 0.5) if r1 @ r1 < r @ r else (x, r, lam * 4)
            if lam > 1e4:
                break
        if np.linalg.norm(r[:6]) < 0.02:
            break
    else:
        return None
    K.set_state(bp, bq, x)
    if np.linalg.norm(K.site_pose(f"{arm}_palm")[0] - p) > TOL[0]:
        return None
    a0, goal = np.asarray(state["arm_targets"], float), x[ARM]
    t_move = max(0.2, float(np.max(1.875 * np.abs(goal - a0) / (BLOCK_SHARE * vmax[ARM]))))
    k_a = int(round((left - BLOCK_EARLY - t_move) / DT))
    if k_a < 0:
        return None
    k_b = k_a + int(math.ceil(t_move / DT))
    s = np.clip((np.arange(1, int(round((left + 0.3) / DT)) + 1) - k_a) / (k_b - k_a), 0.0, 1.0)
    rows = a0 + (10 * s**3 - 15 * s**4 + 6 * s**5)[:, None] * (goal - a0)
    rates = np.diff(np.vstack([a0, rows]), axis=0) / DT
    return {"type": "plan", "groups": ["arms"], "q": np.round(rows, 6).tolist(), "qd": np.round(rates, 4).tolist()}


def _lib():
    if "L" not in _S:
        _S["L"] = S.Library(Path(__file__).resolve().with_name(S.FILE.name))
    return _S["L"]


def _stroke(state, spec, left, arm, p, n, speed):
    """A stroke of our library's (or None): of its contacts (the robot's frame as it stands now) whose windup
    (STROKE_SHARE) and hold (HOLD_MIN) fit in `left`, the one nearest the hit (within TOL); its rows timed so that its
    contact comes `left` s from now."""
    lib, (_, _, vmax) = _lib(), _limits(spec)
    tab = lib.table("open", arm)
    c, s_ = math.cos(state["yaw"]), math.sin(state["yaw"])
    R = np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]])               # the world in the robot's frame
    miss = S.miss(tab, R @ (np.asarray(p, float) - [state["x"], state["y"], 0.0]), R @ np.asarray(n, float),
                  speed, TOL)
    var, k = tab[:, S.COLS["variant"]].astype(int), tab[:, S.COLS["k"]].astype(int)
    a0 = np.asarray(state["arm_targets"], float)
    n_w = {v: S.windup_steps(lib.params[v], a0, arm, vmax[ARM], STROKE_SHARE) for v in set(var.tolist())}
    hold = int(round(left / DT)) - k - np.array([n_w[v] for v in var])
    ok = np.flatnonzero((hold >= HOLD_MIN) & (miss <= 1.0))
    if not len(ok):
        return None
    j = ok[np.argmin(miss[ok])]
    Q, QD = S.rows(lib.params[var[j]], a0, arm, n_w[var[j]], int(hold[j]), 0.0, vmax[ARM])
    return {"type": "plan", "groups": ["arms"], "q": np.round(Q, 6).tolist(), "qd": np.round(QD, 4).tolist()}


def strokes_spec() -> dict:
    """A few contacts of our library (as /spec strokes at the high level: strokes.spec), for our oracle's play."""
    lib = _lib()
    return {"windup_s": lib.n_windup * DT, "hold_s": HOLD_MIN * DT, **S.spec(lib, SPEC, STROKE_SPEED, 0.27, 0.6)}


def serves_spec() -> list:
    """Our two-hand services (serves.json: the platform's servefit.py rehearsed under open robot control), for our
    oracle's play: the right arm's stroke (strokes.rows params, windup, hold), the left palm's toss (its start, its
    velocity in the robot's frame), the contact step, the ball's state just after (point, v_out: the robot's frame)."""
    import json
    f = HERE / "pp_serves.json"
    return json.loads(f.read_text()) if f.is_file() else []


def hit(in_s, arm, p, n, speed, *, state, spec):
    if arm != "both" and abs(speed) <= BLOCK_SPEED and not state.get("holding_ball"):
        _S.pop("req", None)
        return anchored(_block(state, spec, in_s, arm, p, n), state, spec)
    if arm != "both" and speed > STROKE_SPEED:
        _S.pop("req", None)
        return anchored(_stroke(state, spec, in_s, arm, p, n, speed), state, spec)
    _S["req"], _S["seed"] = (state["t"] + in_s, arm, p, n, speed), None
    return anchored(_plan(state, spec, in_s, arm, p, n, speed), state, spec)


def step(*, state, spec):
    if "req" not in _S:
        return None
    t_c, arm, p, n, speed = _S["req"]
    left = round(t_c - state["t"], 3)
    if not LAST < left < WINDOW:
        return None
    return anchored(_plan(state, spec, left, arm, p, n, speed, _S["seed"]), state, spec)
