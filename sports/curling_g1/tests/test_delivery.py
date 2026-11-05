"""curling_g1's delivery tests (delivery.py, skill.py): a few dozen MuJoCo deliveries, about a minute. Run alone:
python3 -m pytest sports/curling_g1/tests/test_delivery.py (or python3 sports/curling_g1/tests/test_delivery.py), in the
sport's image (MuJoCo 3.3.7, numpy 2.2.6)."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import delivery as D  # noqa: E402
import skill as K  # noqa: E402

TOL_SPEED = 0.001                # m/s: the skill's noiseless release speed against the request (the scatter: 0.0076)
TOL_DIR = 0.1031                 # deg: its direction, one sigma of the scatter (curling_g1-12: DigitalCurling3's;
                                 # the joint sensing moves the slowest throws' direction by up to about 0.08 deg: a
                                 # 9 s slide at 0.5 m/s; 0.002 deg at 3.2 m/s)
TOL_X = 0.002                    # m: its release x against the planners' ideal point P(angle)


def dl() -> D.Delivery:
    return D.shared()


def same(a: dict, b: dict) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def lean_plan(n: int = 25) -> list:
    """The left palm lifted off the ice (shoulder roll to 0) while the waist leans right to its limit, in n rows."""
    pose, names = dl().pose_row, D.ROW_JOINTS
    goal = pose.copy()
    goal[names.index("left_shoulder_roll_joint")] = 0.0
    goal[names.index("waist_roll_joint")] = dl().A.hi[names.index("waist_roll_joint")]
    return [list(pose + (goal - pose) * (i + 1) / n) for i in range(n)]


def test_deterministic_bit_for_bit():
    """The same request gives the same result, log included, also after another delivery in between; start_x moves
    the release by itself."""
    cmd = K.command(2.65, 1.0, "ccw")
    a = dl().deliver(cmd)
    dl().run(D.push_rows(1.9), -2.0, rows=lean_plan(), k0=5, release_s=5.0)
    b = dl().deliver(cmd)
    assert same(a, b)
    assert a["released"] and a["fault"] is None
    c = dl().deliver({**cmd, "start_x": cmd["start_x"] - 0.04})
    assert abs(c["x"] - a["x"] + 0.04) < 1e-6 and abs(c["vx"] - a["vx"]) < 1e-6 and abs(c["vy"] - a["vy"]) < 1e-6


def test_b9_every_throw_request_is_feasible():
    """Robot and mode rule 2: every throw of the high level's ranges is a valid low-level command the robot delivers.
    At the corners of the ranges (speed 0.5 and 3.2 m/s, angle -5 and +5 deg, both spins) and in the middle, the
    skill's deliver command is inside the low level's ranges and the body's limits (check_plan), and its noiseless
    delivery releases within TOL of the request (speed, direction) at the planners' ideal point P(angle) (its x;
    the release's y within the declared slide's error and one step of the line), with the spin; the robot stays up through the release and the 1 s after it, does not touch the stone and does not hit
    itself."""
    for speed, angle, spin in [(v, a, sp) for v in K.SPEED_RANGE for a in (-5.0, 5.0) for sp in K.SPINS] + \
            [(2.13, 0.0, "ccw")]:
        cmd = K.command(speed, angle, spin)
        what = (speed, angle, spin, {k: v for k, v in cmd.items() if k != "plan"})
        assert D.check_push(cmd["accel"]) is None and abs(cmd["angle"]) <= D.ANGLE_MAX_DEG, what
        assert abs(cmd["start_x"]) <= D.START_X_MAX, what
        assert dl().check_plan(cmd["plan"]["rows"], cmd["plan"]["k0"], tau=cmd["plan"]["tau"]) is None, what
        r = dl().deliver(cmd)
        x, y = K.release_point(speed, angle, spin)
        what = (*what, r["speed"], r["direction_deg"], r["x"], x)
        assert (x, y) == (D.Y_RELEASE * math.tan(math.radians(angle)), D.Y_RELEASE)
        assert r["released"] and r["fault"] is None and not r["fell"] and not r["touched_stone"], what
        assert abs(r["speed"] - speed) <= TOL_SPEED, what
        assert abs(r["direction_deg"] - angle) <= TOL_DIR, what
        assert abs(r["x"] - x) <= TOL_X and abs(r["y"] - y) < 0.008, what
        assert r["spin"] == spin and r["w"] == (math.pi / 2 if spin == "ccw" else -math.pi / 2), what
        assert r["self_collisions"]["events"] == 0, what


def test_plan_holding_the_pose_is_no_plan():
    """Before k0 a plan's joints are the body's hold, as with no plan (bit for bit); rows that hold the pose's
    targets with their gravity feed-forward (gravity_tau: the plan's joints get no gravity compensation) at the hold's
    gains (the body's servo gains: K.skill_kp / skill_kd) deliver as no plan within the scatter's tenth: no handle
    turn, no spin."""
    P, rows, k0 = D.push_rows(3.0), [list(dl().pose_row)] * 5, 30
    h = dl().run(P, 0.5, release_s=2.9)
    r = dl().run(P, 0.5, rows=rows, k0=k0, kp=K.skill_kp(dl()), kd=K.skill_kd(dl()), tau=dl().gravity_tau(rows),
                 release_s=2.9)
    assert h["log"][:k0 + 1] == r["log"][:k0 + 1] and h["log"][k0 + 1:] != r["log"][k0 + 1:]
    assert abs(r["speed"] - h["speed"]) < 4e-4 and abs(r["direction_deg"] - h["direction_deg"]) < 3e-3, (r, h)
    for x in (h, r):
        assert x["spin"] is None and x["w"] == 0.0 and abs(x["omega"]) < D.SPIN_OMEGA and not x["fell"]


def test_the_declared_slide():
    """The pose held, released at planned_release_s (the declared slide: robot and stone pushed by the push rows,
    then slowing together at decel) from low to high pushes, at the top acceleration and at a lower one: the hand
    lets go at the first step at or after it, the stone's centre within 8 mm of the release line (the slide within
    1.3 ms of the declared one, plus that step). cut_s is the release, or for a release too late CUT_M of the slide
    before the stone's front edge reaches the near hog line (hog_s)."""
    for p in (D.push_rows(1.35), D.push_rows(2.2), D.push_rows(D.PUSH_OFF_MAX), D.push_rows(2.2, 4.0)):
        t = dl().planned_release_s(p, 2.0)
        r = dl().run(p, 2.0, release_s=t, after_s=0.0)
        assert 0.0 <= r["t_release"] - t < D.DT and abs(r["y"] - D.Y_RELEASE) < 0.008, (len(p), r["t_release"], t, r["y"])
        assert dl().cut_s(p, 2.0, t) == t
        late = dl().cut_s(p, 2.0, D.T_MAX)
        assert late == dl().time_to_y(p, 2.0, D.HOG_Y - D.STONE_R - D.CUT_M) < dl().hog_s(p, 2.0), (len(p), late)


def test_a_release_at_the_hog_line_is_a_delivery_fault():
    """WCF R5(e): the hand lets go when the thrower says, at any time before the stone reaches the near hog line. A
    release late enough that the stone's front edge reaches the hog line still held is a delivery fault (the stone is
    never released, it leaves play); the sensors end CUT_M of the slide before that. An early release is legal."""
    p = D.push_rows(3.0)
    hog = dl().hog_s(p, 0.0)
    r = dl().run(p, 0.0, release_s=hog + 0.01, log_s=dl().cut_s(p, 0.0, hog + 0.01))
    assert r["fault"] == D.FAULT_HOG and not r["released"] and r["vx"] == r["vy"] == r["w"] == 0.0, r["fault"]
    assert abs(r["y"] + D.STONE_R - D.HOG_Y) < 0.01 and r["log"][-1]["t"] < hog - 0.1, (r["y"], r["log"][-1]["t"])
    r = dl().run(p, 0.0, release_s=hog - 0.01)
    assert r["fault"] is None and r["released"] and r["y"] + D.STONE_R < D.HOG_Y, r["y"]
    r = dl().run(p, 0.0, release_s=1.0)
    assert r["fault"] is None and r["released"] and abs(r["t_release"] - 1.0) < 1e-12
    assert abs(dl().time_to_y(p, 0.0, r["y"]) - 1.0) < 0.002, r["y"]       # where the declared slide has it


def test_a_falling_plan_is_a_delivery_fault():
    """Lifting the palm and leaning: the robot falls before the release, the stone is never released."""
    r = dl().run(D.push_rows(2.5), 0.0, rows=lean_plan(), k0=10, release_s=5.0)
    assert r["fault"] == D.FAULT_FALL and r["fell"] and not r["released"] and r["fell_t"] < 2.0, r["fell_t"]
    assert r["log"][-1]["t"] <= r["fell_t"]


def test_no_push_no_release():
    r = dl().run([0.0], 0.0, release_s=1.0)
    assert r["fault"] == D.FAULT_NO_RELEASE and not r["released"] and r["vx"] == r["vy"] == r["w"] == 0.0


def waist_twist_plan(n: int = 60) -> list:
    """Waist yaw and roll towards their lower limits at 0.3 of their speed limits from row 0: the right forearm swings
    into the stone's handle while the hand still holds it, and the robot falls (k0 20, a push of 2.45 m/s)."""
    pose, names, lo = dl().pose_row, D.ROW_JOINTS, dl().A.lo
    goal, step, prev, out = pose.copy(), dl().robot.row_speed * D.ROW_DT * 0.3, pose.copy(), []
    for j in ("waist_yaw_joint", "waist_roll_joint"):
        goal[names.index(j)] = lo[names.index(j)]
    for _ in range(n):
        prev = prev + np.clip(goal - prev, -step, step)
        out.append([round(float(v), 6) for v in prev])
    return out


def test_the_stone_is_solid_to_the_robot_while_held():
    """Stress test, 2026-10-21: while held, the stone collides with every robot part (MuJoCo's contype / conaffinity
    filter, at the geoms and their bodies) but the holding hand's link against the handle (post and grip), and from
    the release on with the hand's link too; the kick's strike boxes (sensing volumes) touch nothing. A plan that
    swings the right forearm into the handle while the hand holds it is stopped by it (soft contact: the old model,
    with the stone's contacts off during the hold, let it 47 mm into the grip)."""
    import mujoco
    m, A = dl().m, dl().A
    hits = lambda a, b, ca, cb: bool(m.geom_contype[a] & cb or m.geom_contype[b] & ca)       # noqa: E731
    body = lambda g: m.geom_bodyid[g]                                                          # noqa: E731
    granite = A.gid("stone_body")
    hand = {g for g in range(m.ngeom) if body(g) == A.bid(D.HAND_LINK) and m.geom_contype[g]}
    robot = [g for g in range(m.ngeom) if A.is_robot[g] and m.geom_contype[g] != 8]
    assert hand and hand <= set(robot) and len(robot) > 30
    for g in robot:
        for h in [granite, *A.handle_geoms]:
            held = int(m.geom_conaffinity[h])
            free = D.FREE_AFF if h != granite else held
            assert hits(g, h, int(m.geom_conaffinity[g]), free), (g, h)
            assert hits(g, h, int(m.geom_conaffinity[g]), held) == (not (g in hand and h != granite)), (g, h)
            assert m.body_contype[body(g)] & m.body_conaffinity[A.stone], g     # the broad phase passes the pair
    assert not any(m.geom_contype[g] & D.FREE_AFF for g in range(m.ngeom) if m.geom_contype[g] == 8)
    r = dl().run(D.push_rows(2.45), 0.0, rows=waist_twist_plan(), k0=20, release_s=3.0, frames_every=0.005)
    assert r["fault"] == D.FAULT_FALL and 0.5 < r["fell_t"] < 0.8, (r["fault"], r["fell_t"])
    d2, f6, worst = mujoco.MjData(m), np.zeros(6), 0.0
    for f in r["frames"]:
        d2.qpos[A.robot_q], d2.qpos[A.sq:A.sq + 7] = f["robot"], f["stone"]
        mujoco.mj_kinematics(m, d2)
        for g in robot:
            for h in [granite, *A.handle_geoms]:
                if not (g in hand and h != granite):
                    worst = min(worst, mujoco.mj_geomDistance(m, d2, g, h, 0.01, f6))
    assert -0.02 < worst < -0.001, worst                  # in contact, not through it


def test_sensor_log():
    """Every 20 ms from the push's start to log_s (Delivery.deliver: cut_s of the commanded push, angle and release:
    the release, before the grip opens): joints and joint speeds (29), the pelvis attitude in the delivery frame (the same at the start for every
    delivery angle) and gyro, at SENSOR_DIGITS; nothing else (no linear velocities, no release time); the
    self-collision record given with it is the one at log_s."""
    cmd = K.command(3.2, -1.0, "cw")
    r = dl().deliver(cmd)
    log = r["log"]
    assert [round(e["t"], 3) for e in log] == [round(0.02 * i, 3) for i in range(len(log))]
    cut = dl().cut_s(cmd["accel"], cmd["angle"], cmd["release_s"])
    assert cut == cmd["release_s"] and log[-1]["t"] <= cut < log[-1]["t"] + 0.02 and cut <= r["t_release"]
    q = 10 ** -D.SENSOR_DIGITS
    for e in log:
        assert set(e) == {"t", "joints", "joint_speeds", "pelvis_quat", "pelvis_gyro"}
        assert len(e["joints"]) == len(e["joint_speeds"]) == len(D.LOG_JOINTS) == 29
        assert abs(np.linalg.norm(e["pelvis_quat"]) - 1.0) < 1e-3 and len(e["pelvis_gyro"]) == 3
        assert all(abs(round(x / q) * q - x) < 1e-9 for x in e["joints"] + e["pelvis_gyro"])
    assert log[0]["joints"][12:] == [round(float(v), D.SENSOR_DIGITS) for v in dl().q_start[dl().A.row_q]]
    assert (dl().run(D.push_rows(2.0), 4.0, release_s=0.5)["log"][0]["pelvis_quat"] ==
            dl().run(D.push_rows(2.0), -3.0, release_s=0.5)["log"][0]["pelvis_quat"])
    full = dl().run(cmd["accel"], cmd["angle"], rows=cmd["plan"]["rows"], k0=cmd["plan"]["k0"], kp=cmd["plan"]["kp"],
                    kd=cmd["plan"]["kd"], tau=cmd["plan"]["tau"], start_x=cmd["start_x"], release_s=cmd["release_s"])
    assert full["log"][:len(log)] == log and len(full["log"]) > len(log)
    assert r["log_self_collisions"]["pairs"] == r["self_collisions"]["pairs"]


def test_bad_requests_are_refused():
    """check_plan and check_push (the action layer's parse uses them) and run() refuse malformed plans, gains,
    torques, pushes and requests."""
    ok = [list(dl().pose_row)]
    p = dl().pose_row
    fast = p.copy()
    fast[3] += dl().robot.row_speed[3] * D.ROW_DT * 1.5          # left shoulder pitch: 1.5 x its speed limit in a row
    out = p.copy()
    out[1] = dl().A.hi[1] + 0.01                              # waist roll beyond its range
    bad = [([], 0), ([list(p)] * (D.MAX_ROWS + 1), 0), ([list(p[:16])], 0), ([[*p[:16], float("nan")]], 0),
           ([list(out)], 0), ([list(fast)], 0), ([list(p), list(fast)], 0), ("rows", 0), ([[1, 2]], 0),
           (ok, -1), (ok, 1.5), (ok, True), (ok, D.MAX_K0 + 1),
           ([[10 ** 400, *p[1:]]], 0)]                            # an integer too large for a float (stress test)
    rob = dl().robot
    kp_max = rob.kp_max[rob.up_ix]                                   # the simulator's stability bound (#417)
    bad = [(rows, k0, {}) for rows, k0 in bad] + [
        (ok, 0, dict(kp=-1.0)), (ok, 0, dict(kp=[1.0] * 16)), (ok, 0, dict(kd=math.nan)), (ok, 0, dict(kd=-1.0)),
        (ok, 0, dict(tau=[0.0] * 16)), (ok, 0, dict(tau=[[0.0] * 17] * 2)),
        (ok, 0, dict(tau=[[math.inf] + [0.0] * 16]))]
    for rows, k0, kw in bad:
        why = dl().check_plan(rows, k0, **kw)
        assert why, (rows if len(str(rows)) < 80 else "...", k0, kw)
        try:
            dl().run(D.push_rows(2.0), 0.0, rows=rows, k0=k0, release_s=3.0, **kw)
            raise AssertionError(f"run accepted {why}")
        except ValueError:
            pass
    assert dl().check_plan(ok, 0) is None and dl().check_plan([list(p)] * D.MAX_ROWS, D.MAX_K0) is None
    assert dl().check_plan(ok, 0, kp=list(kp_max), kd=0.0, tau=[[1e6] * 17]) is None   # tau saturates, not refused
    assert dl().check_plan(ok, 0, kp=list(kp_max * 2.0), kd=1e6) is None   # above the bound: clipped, not refused
    for accel in ([], [D.ACCEL_MAX + 0.01], [-0.01], [D.ACCEL_MAX] * 19, [1.0] * (D.PUSH_ROWS + 1), [math.nan], "9"):
        assert D.check_push(accel), accel                                # the action ranges (19 x 9.1 x 0.02 > 3.45)
    assert D.check_push(D.push_rows(D.PUSH_OFF_MAX)) is None and D.check_push([0.0]) is None
    two = D.push_rows(2.0)
    for kw in (dict(accel=[-0.1], angle=0.0), dict(accel=[math.inf], angle=0.0), dict(accel=[], angle=0.0),
               dict(accel=[D.ACCEL_LIMIT + 0.01], angle=0.0), dict(accel=[D.ACCEL_LIMIT] * 19, angle=0.0),
               dict(accel=two, angle=12.0), dict(accel=two, angle=0.0, log_s=math.nan),
               dict(accel=two, angle=0.0, start_x=D.START_X_MAX + 0.001), dict(accel=two, angle=0.0, start_x=math.nan),
               dict(accel=two, angle=0.0, release_s=-0.001), dict(accel=two, angle=0.0, release_s=math.nan),
               dict(accel=two, angle=0.0, release_s=D.T_MAX + 0.001), dict(accel=two, angle=0.0, kp=100.0),
               dict(accel=two, angle=0.0, tau=[0.0] * 17)):
        try:
            dl().run(**{"release_s": 3.0, **kw})
            raise AssertionError(f"run accepted {kw}")
        except ValueError:
            pass


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.perf_counter()
            fn()
            print(f"{name}: ok ({time.perf_counter() - t:.1f} s)")


def test_a_release_faster_than_any_human_is_a_fault():
    """curling_g1-12: the push alone tops out below RELEASE_SPEED_MAX (3.35 m/s); an elbow flick before the release
    pushes the stone past it (3.5 m/s), a delivery fault (FAULT_FAST: the stone is removed), the same in the seat's
    rehearsal (lib/slide.py: the same fault for the same command)."""
    sys.path.insert(0, str(HERE / "seat" / "lib"))
    import slide
    P = D.push_rows(D.PUSH_OFF_MAX)
    rel = dl().planned_release_s(P, 0.0)
    r = dl().run(P, 0.0, release_s=rel, after_s=0.0)
    assert r["fault"] is None and r["speed"] < D.RELEASE_SPEED_MAX, r["speed"]
    rob, q, rows = dl().robot, dl().pose_row.copy(), []
    for _ in range(15):                                    # the right elbow opens at its speed limit
        q[13] = float(np.clip(q[13] + rob.row_speed[13] * D.ROW_DT * 0.98, dl().A.lo[13], dl().A.hi[13]))
        rows.append(list(q))
    kw = dict(rows=rows, k0=int(rel / D.ROW_DT) - 13, kp=K.skill_kp(dl()), kd=K.skill_kd(dl()),
              tau=dl().gravity_tau(rows), release_s=rel, after_s=0.0)
    a, b = dl().run(P, 0.0, **kw), slide.Rehearsal().run(P, 0.0, **kw)
    assert a["speed"] > D.RELEASE_SPEED_MAX and a["fault"] == b["fault"] == D.FAULT_FAST, (a["speed"], a["fault"])
    assert a["speed"] == b["speed"]
