"""curling_g1's delivery tests (delivery.py, skill.py): a handful of MuJoCo deliveries, about 15 s. Run alone:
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

TOL_SPEED = 0.005                # m/s: the skill's release speed against the request (the game's scatter: 0.004)
TOL_DIR = 0.02                   # deg: its direction (the scatter: 0.03)
TOL_X = 0.002                    # m: its release x against the planners' ideal point P(angle)
_DL = []


def dl() -> D.Delivery:
    if not _DL:
        _DL.append(D.Delivery())
    return _DL[0]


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
    a = dl().run(2.8, 1.0, spin="ccw")
    dl().run(1.9, -2.0, rows=lean_plan(), k0=5)
    b = dl().run(2.8, 1.0, spin="ccw")
    assert same(a, b)
    assert a["released"] and a["fault"] is None
    c = dl().run(2.8, 1.0, spin="ccw", start_x=-0.04)
    assert abs(c["x"] - a["x"] + 0.04) < 1e-6 and abs(c["vx"] - a["vx"]) < 1e-6 and abs(c["vy"] - a["vy"]) < 1e-6


def test_skill_hits_the_request_without_falls():
    """Low and high speed, both spins: the release within TOL of the request at the ideal point P(angle) (the
    planners'), the spin rule gives the spin, the robot stays up through the release and the 1 s after it and does
    not touch the stone."""
    for speed, angle, spin in ((K.SPEED_RANGE[0], 3.0, "ccw"), (K.SPEED_RANGE[0], -2.5, "cw"),
                               (K.SPEED_RANGE[1], -1.0, "ccw"), (K.SPEED_RANGE[1], 4.0, "cw")):
        push, a, sp, sx = K.command(speed, angle, spin)
        r = dl().run(push, a, spin=sp, start_x=sx)
        x, y = K.release_point(speed, angle, spin)
        what = (speed, angle, spin, r["speed"], r["direction_deg"], r["x"], x)
        assert (x, y) == (D.Y_RELEASE * math.tan(math.radians(angle)), D.Y_RELEASE)
        assert r["released"] and r["fault"] is None and not r["fell"] and not r["touched_stone"], what
        assert abs(r["speed"] - speed) <= TOL_SPEED, what
        assert abs(r["direction_deg"] - angle) <= TOL_DIR, what
        assert abs(r["x"] - x) <= TOL_X and r["y"] == y, what
        assert r["spin"] == spin and r["w"] == (math.pi / 2 if spin == "ccw" else -math.pi / 2), what
        assert r["self_collisions"]["events"] == 0, what


def test_plan_holding_the_pose_is_the_platform_hold():
    """Rows that hold the pose's targets deliver exactly as the platform's hold without a spin (no spin results)."""
    h = dl().run(3.0, 0.5)
    r = dl().run(3.0, 0.5, rows=[list(dl().pose_row)] * 5, k0=3)
    assert same(h, r)
    assert h["spin"] is None and h["w"] == 0.0 and abs(h["omega"]) < D.SPIN_OMEGA and not h["fell"]


def test_a_falling_plan_is_a_delivery_fault():
    """Lifting the palm and leaning: the robot falls before the release, the stone is never released."""
    r = dl().run(2.5, 0.0, rows=lean_plan(), k0=10)
    assert r["fault"] == D.FAULT_FALL and r["fell"] and not r["released"] and r["fell_t"] < 2.0, r["fell_t"]
    assert r["log"][-1]["t"] <= r["fell_t"]


def test_no_push_off_no_release():
    r = dl().run(0.0, 0.0)
    assert r["fault"] == D.FAULT_NO_RELEASE and not r["released"] and r["vx"] == r["vy"] == r["w"] == 0.0


def test_sensor_log():
    """Every 20 ms from the push-off: joints and joint speeds (29), pelvis attitude and gyro, fallen; nothing else
    (no linear velocities, no release time)."""
    r = dl().run(3.2, -1.0, spin="cw", after_s=0.3)
    log = r["log"]
    assert [round(e["t"], 3) for e in log] == [round(0.02 * i, 3) for i in range(len(log))]
    for e in log:
        assert set(e) == {"t", "joints", "joint_speeds", "pelvis_quat", "pelvis_gyro", "fallen"}
        assert len(e["joints"]) == len(e["joint_speeds"]) == len(D.LOG_JOINTS) == 29
        assert abs(np.linalg.norm(e["pelvis_quat"]) - 1.0) < 1e-5 and len(e["pelvis_gyro"]) == 3
        assert e["fallen"] is False
    assert log[0]["joints"][12:] == [round(float(v), 6) for v in dl().starts["cw"][0][dl().A.row_q]]


def test_bad_requests_are_refused():
    """check_plan (the action layer's parse can use it) and run() refuse malformed plans and requests."""
    ok = [list(dl().pose_row)]
    p = dl().pose_row
    fast = p.copy()
    fast[3] += dl().robot.speed[3] * D.ROW_DT * 1.5          # left shoulder pitch: 1.5 x its speed limit in a row
    out = p.copy()
    out[1] = dl().A.hi[1] + 0.01                              # waist roll beyond its range
    bad = [([], 0), ([list(p)] * (D.MAX_ROWS + 1), 0), ([list(p[:16])], 0), ([[*p[:16], float("nan")]], 0),
           ([list(out)], 0), ([list(fast)], 0), ([list(p), list(fast)], 0), ("rows", 0), ([[1, 2]], 0),
           (ok, -1), (ok, 1.5), (ok, True), (ok, D.MAX_K0 + 1)]
    for rows, k0 in bad:
        why = dl().check_plan(rows, k0)
        assert why, (rows if len(str(rows)) < 80 else "...", k0)
        try:
            dl().run(2.0, 0.0, rows=rows, k0=k0)
            raise AssertionError(f"run accepted {why}")
        except ValueError:
            pass
    assert dl().check_plan(ok, 0) is None and dl().check_plan([list(p)] * D.MAX_ROWS, D.MAX_K0) is None
    for kw in (dict(push_off=-0.1, angle=0.0), dict(push_off=math.inf, angle=0.0), dict(push_off=2.0, angle=12.0),
               dict(push_off=2.0, angle=0.0, spin="left"), dict(push_off=2.0, angle=0.0, rows=ok, spin="ccw"),
               dict(push_off=2.0, angle=0.0, start_x=D.START_X_MAX + 0.001), dict(push_off=2.0, angle=0.0,
                                                                                    start_x=math.nan)):
        try:
            dl().run(**kw)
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
