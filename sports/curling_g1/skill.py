"""curling_g1: the platform's high-level delivery skill (Agent as Athlete): a throw {speed, angle, spin} at the release
line -> the low level's deliver command {accel, angle, release_s, start_x, plan: {k0, rows, tau}} (delivery.py) that
releases the stone so, at the planners' ideal release point P(angle) = (y_r tan(angle), y_r) (curling.py
release_point), from a calibration of the noiseless delivery (calibration.json; shared spec:
progress/reports/14-curling-g1-impl/design.md). The skill lets go at release_s = delivery.Delivery.planned_release_s of
the push-off: when the declared slide brings the stone's centre to the release line y_r (1.41 m before the near hog
line by the stone's front edge).

The plan is the standard handle turn as 20 ms rows (turn_rows; the waist and the left arm hold the pose): the right
arm turns the handle from the slide pose's 12 o'clock to its start (10 o'clock for ccw, 2 o'clock for cw: TURN_MID -+
45 deg) in PRETURN_S, PRETURN_GAP_S before the turn; then the quarter turn through 12 in the last TURN_S before the
release (the command's release_s), its rate ramped up in TURN_RAMP_S and held to the end of the 20 ms row in which the
hand lets go (the stone spins on at the turn's rate, the hand turns on with it: every release then meets the same
turn, wherever its time falls in the row; a row ending at the release time would slow the hand, and the stone it
carries sideways, by its share of that row: up to 0.09 deg of direction at 0.5-1 m/s); then the right arm stops and
lifts the hand off the handle (the turn table's lift: delivery.LIFT, minimum jerk over delivery.LIFT_S; the hand off
the stone is the thrower's own move). The hand also moves sideways in proportion to the turn (the side gain per
spin and push-off): the turn's reaction yaws the robot, which carries the stone sideways (a direction offset of 0.4-3
deg without it, which start_x could not take out for the planners' ideal release point: it needed 0.04-0.33 m). The
push is push_rows of the push-off (delivery.ACCEL_MAX, the last row less); every row carries its gravity feed-forward
(delivery.Delivery.gravity_tau: the plan's joints get no gravity compensation from the body) at the platform's
gains. The plan is timed from the commanded push and never reads the robot: the platform's skill is open loop, like
a low-level player's plan.

The delivery changes the stone on its way to the release line in deterministic ways: the ice slows robot and stone
by 0.33-0.18 m/s (Coulomb friction, about 0.09 m/s^2 over 8.1 m); the turn leaves a direction offset (within 0.03
deg) and a sideways shift (x offset: -18..-3 mm). The skill inverts these per spin from tables over the release
speed: the push-off that gives the requested release speed, the delivery angle that gives the requested direction,
and the start offset along the hack (start_x) that puts the release on P(angle).

    command(speed, angle, spin) -> {"type": "deliver", "accel", "angle", "release_s", "start_x", "plan": {"k0", "rows", "tau"}}
        delivery.shared().deliver(command(...)) releases at (speed, angle) with the spin, at P(angle)
    release_point(speed, angle, spin) -> (x, y) = P(angle)

The calibration (calibration.json, `python3 skill.py calibrate`, offline, deterministic: a few minutes): first the
side gains (per spin at the push-offs SIDE_PUSH: the gain that makes the stone's sideways velocity at the release 0,
delivery angle 0, secant steps from the gain of the push-off before; in between a smooth curve through them), then
per spin and per delivery angle 0 and ANGLE_NODE deg the noiseless delivery (start_x 0) at N_NODES push-offs whose
release speeds span NODE_SPEEDS geometrically (denser at low speed, where the offsets bend most). Interpolation
(piecewise cubic, cubic()): the push-off as push_off^2 over speed^2 (nearly a line for a constant deceleration;
measured: push_off^2 - speed^2 = 1.49-1.63 m^2/s^2 over the range), the direction offset as speed x offset (the sideways
velocity) over speed, the x offset over speed; between the two angles linear in 1/cos(angle) - 1 (the path to the
release line is y_r / cos(angle) long: the only effect of the angle, the robot's physics is the same in every
direction). start_x moves the release point by itself (the physics is the same everywhere along the hack).

    python3 skill.py calibrate                                  # regenerate calibration.json (then its off-grid check)
    python3 skill.py check                                      # the off-grid check against calibration.json
    python3 skill.py throw --speed 2.2 --angle 1.0 --spin ccw   # one throw, printed with its wall time
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import delivery as D  # noqa: E402

CAL_FILE = HERE / "calibration.json"
SPINS = ("ccw", "cw")                     # the high level's spins (the standard turn of each)
SPEED_RANGE = (0.5, 3.2)                  # m/s at the release: the high level's range
NODE_SPEEDS = (0.42, 3.28)                # m/s: the tables span a little more
N_NODES = 11
ANGLE_NODE = 5.0                          # deg: the tables at delivery angles 0 and this (the action range)
LOSS = 1.478                              # m^2/s^2: push_off^2 - speed^2, to place the nodes (measured 1.49-1.63 with
                                          # the push rows: the tables span 0.39-3.27 m/s; any value close to it does)
DIGITS = 6                                # the command's numbers are rounded to 6 decimals (as the core rounds acts)
TURN_S = 1.0                              # s: the quarter turn of the handle in the last TURN_S before the release,
TURN_RAMP_S = 0.25                        # its rate ramped up in 0.25 s
PRETURN_S = 0.6                           # s: the handle turned from 12 o'clock to the turn's start (smooth),
PRETURN_GAP_S = 0.2                       # ending this long before the turn
SIDE_PUSH = (1.28, 1.45, 1.70, 2.10, 2.70, 3.45)   # m/s: the push-offs (releases 0.40-3.2 m/s) at which the side
                                          # gain is set (one gain left 0.46 deg at 0.5 m/s: the soles' friction damps
                                          # the robot's yaw more at low speed)
CHECKS = [(0.55, -2.0, "ccw"), (0.8, 4.4, "cw"), (1.37, -4.8, "cw"), (1.9, 0.7, "ccw"), (2.3, 3.3, "cw"),
          (2.65, -1.2, "ccw"), (2.95, -3.7, "cw"), (3.15, 2.2, "ccw"), (3.2, 5.0, "cw"), (3.2, -5.0, "ccw")]
                                          # off-grid requests (speed, angle, spin), the action range's corners last

_CAL: dict | None = None


def cubic(x: float, xs, ys) -> float:
    """Piecewise cubic Hermite interpolation through (xs, ys) (xs increasing, x inside): the slope at each node the
    three-point (parabola) estimate, one-sided at the ends; exact for quadratics."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    h = np.diff(xs)
    dl = np.diff(ys) / h
    m = np.empty(len(xs))
    m[1:-1] = (h[1:] * dl[:-1] + h[:-1] * dl[1:]) / (h[:-1] + h[1:])
    m[0] = ((2 * h[0] + h[1]) * dl[0] - h[0] * dl[1]) / (h[0] + h[1])
    m[-1] = ((2 * h[-1] + h[-2]) * dl[-1] - h[-1] * dl[-2]) / (h[-1] + h[-2])
    i = int(min(max(np.searchsorted(xs, x) - 1, 0), len(xs) - 2))
    t = (x - xs[i]) / h[i]
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return float(h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1])


def skill_key() -> str:
    """The skill's own constants that a calibration depends on (besides the settled pose): stale when they change."""
    # "release_s": the delivery lets go at the command's time (curling_g1-10; before, at the release line itself)
    k = [TURN_S, TURN_RAMP_S, PRETURN_S, PRETURN_GAP_S, list(SIDE_PUSH), list(NODE_SPEEDS), N_NODES, ANGLE_NODE,
         LOSS, DIGITS, D.TURN_MID, list(D.PSI_DEG), D.Y_RELEASE, "release_s", "turn to the release row's end"]
    return hashlib.sha256(json.dumps(k).encode()).hexdigest()[:16]


def load(path=CAL_FILE) -> dict:
    """The calibration (calibration.json cached); refused when it was made for another settled pose or skill."""
    global _CAL
    if path == CAL_FILE and _CAL is not None:
        return _CAL
    cal = json.loads(Path(path).read_text())
    if cal.get("settled_digest") != D.settled_digest(D.load_pose()) or cal.get("skill_key") != skill_key():
        raise RuntimeError(f"{Path(path).name} is stale (another slide pose or skill): run python3 skill.py calibrate")
    if path == CAL_FILE:
        _CAL = cal
    return cal


# ---------------------------------------------------------------------------------------------------------- the turn
def _sign(spin: str) -> int:
    if spin not in SPINS:
        raise ValueError(f"spin must be one of {SPINS}")
    return 1 if spin == "ccw" else -1


def turn_rows(dl, accel, angle: float, spin: str, kside: float) -> tuple[int, list]:
    """The standard turn for spin as a plan (k0, rows) for a delivery of the push rows accel at angle (deg): rows of
    the 17 upper-body targets (delivery.ROW_JOINTS), row i the targets at (k0 + i + 1) x 20 ms after the push's start,
    rounded to DIGITS decimals; the turn goes on to the end of the row of the planned release, then the right arm
    stops there and lifts the hand off the handle (the turn table's lift nearest to it, minimum jerk over
    delivery.LIFT_S). kside: m of the hand's sideways motion per rad of the turn."""
    sgn = _sign(spin)
    psi0 = D.TURN_MID - sgn * math.pi / 4                  # the handle at the turn's start (from the pose's)
    end = math.radians(D.PSI_DEG[1] if sgn > 0 else D.PSI_DEG[0])
    psi_end = abs(end - psi0)                              # the turn table's end
    rate = (math.pi / 2) / (TURN_S - TURN_RAMP_S / 2)      # rad/s: a quarter turn by the planned release
    t_rel = dl.planned_release_s(accel, angle)
    t_turn = t_rel - TURN_S
    if not math.isfinite(t_turn):
        raise ValueError(f"the push {D.push_speed(accel):g} m/s does not reach the release line")
    t_pre = t_turn - PRETURN_GAP_S - PRETURN_S
    if t_pre < 0.0:
        raise ValueError(f"the push {D.push_speed(accel):g} m/s reaches the release line too soon for the standard turn")

    def arm(t):                                            # the right arm's targets at t (to the release's row end)
        if t < t_turn:                                     # to the turn's start: smooth, then held
            s = min(max((t - t_pre) / PRETURN_S, 0.0), 1.0)
            return dl.arm_at(psi0 * (3 * s * s - 2 * s ** 3))[0]
        tau = t - t_turn                                   # the turn: the rate ramped up, then held
        psi = min(rate * (tau * tau / (2 * TURN_RAMP_S) if tau < TURN_RAMP_S else tau - TURN_RAMP_S / 2), psi_end)
        q, _, j, f = dl.arm_at(psi0 + sgn * psi)
        return q + (kside * psi) * dl.side_at(j, f)

    k_stop = math.ceil(round(t_rel / D.ROW_DT, 9))          # the end of the release's row (20 ms steps)
    arm_stop = arm(k_stop * D.ROW_DT)
    lift = dl.lift[int(np.argmin(np.sum((dl.turn - arm_stop) ** 2, axis=1)))]
    k0 = int(t_pre / D.ROW_DT)
    rows, i = [], 0
    while True:
        t = (k0 + i + 1) * D.ROW_DT
        tgt = dl.pose_row.copy()
        s = (k0 + i + 1 - k_stop) * D.ROW_DT / D.LIFT_S
        tgt[D.RIGHT] = arm(t) if s <= 0.0 else arm_stop + lift * D.minjerk(min(s, 1.0))
        rows.append([round(float(v), DIGITS) for v in tgt])
        i += 1
        if s >= 1.0:
            return k0, rows


def side_k(side: dict, spin: str, push_off: float) -> float:
    """The side gain (m/rad) of the standard turn for spin at push_off (a cubic through the calibrated gains)."""
    P = side["push_off"]
    return cubic(min(max(push_off, P[0]), P[-1]), P, side[spin])


def plan_command(dl, push_off: float, angle: float, start_x: float, spin: str, kside: float) -> dict:
    """The deliver command of a push (push_rows of push_off: ACCEL_MAX, the last row less), delivery angle, start
    offset and the standard turn for spin with its gravity feed-forward (gravity_tau) at the platform skill's own
    gains (the body's servo gains, [controller]: a command without gains gets [lowlevel.default], Unitree's lower
    deployment gains, since g1-6; the skill keeps its own, UPDATE_v0.1 1.3), released at the planned release
    (rounded to DIGITS decimals; the turn and the release are timed from the rounded values, as the delivery sees
    them)."""
    push_off, angle, start_x = (round(float(v), DIGITS) for v in (push_off, angle, start_x))
    accel = D.push_rows(push_off)
    k0, rows = turn_rows(dl, accel, angle, spin, kside)
    return {"type": "deliver", "accel": accel, "angle": angle,
            "release_s": round(dl.planned_release_s(accel, angle), DIGITS), "start_x": start_x,
            "plan": {"k0": k0, "rows": rows, "tau": dl.gravity_tau(rows), "kp": skill_kp(dl), "kd": skill_kd(dl)}}


def skill_kp(dl) -> list:
    """The skill's position gains on the plan's 17 joints: the body's servo gains (the hold's)."""
    return [float(v) for v in dl.robot.servo_kp[dl.robot.up_ix]]


def skill_kd(dl) -> list:
    return [float(v) for v in dl.robot.servo_kd[dl.robot.up_ix]]


# ---------------------------------------------------------------------------------------------------------- the skill
def _u(angle_deg: float) -> float:
    """The angle's effect on the path to the release line: 1/cos - 1 (0 at 0 deg)."""
    return 1.0 / math.cos(math.radians(angle_deg)) - 1.0


def _at(cal: dict, spin: str, speed: float, angle_deg: float) -> tuple[float, float, float]:
    """(push_off, direction offset deg, x offset m) for the release speed at |delivery angle| from the tables."""
    if spin not in cal["tables"]:
        raise ValueError(f"spin must be one of {list(cal['tables'])}")
    vals = []
    for a in cal["angles_deg"]:
        T = cal["tables"][spin][f"{a:g}"]
        v = np.array(T["speed"])
        if not v[0] <= speed <= v[-1]:
            raise ValueError(f"speed {speed:g} m/s outside the calibrated {v[0]:.3f}..{v[-1]:.3f}")
        p2 = cubic(speed ** 2, v ** 2, np.array(T["push_off"]) ** 2)
        g = cubic(speed, v, v * np.array(T["direction_offset_deg"]))
        x = cubic(speed, v, np.array(T["x_offset_m"]))
        vals.append((math.sqrt(p2), g / speed, x))
    (p0, d0, x0), (p1, d1, x1) = vals
    w = _u(abs(angle_deg)) / _u(cal["angles_deg"][1])
    return p0 + (p1 - p0) * w, d0 + (d1 - d0) * w, x0 + (x1 - x0) * w


def command(speed: float, angle: float, spin: str, cal: dict | None = None) -> dict:
    """The deliver command for a release at the planners' ideal point P(angle) = (y_r tan(angle), y_r) (curling.py
    release_point) at `speed` (m/s) in direction `angle` (deg from +y, + = right) with `spin` ('ccw' / 'cw'): the
    push-off, the delivery angle (it takes out the direction offset, which depends on the delivery angle only through
    the path length, so one correction step settles it; kept within the action range, which leaves at most 0.02 deg
    at |angle| = 5), start_x (the sideways shift) and the standard turn as rows. Raises ValueError for a throw the
    skill cannot deliver (outside the calibrated speeds, a start_x beyond START_X_MAX)."""
    cal = cal or load()
    speed, angle = float(speed), float(angle)
    if not (math.isfinite(speed) and math.isfinite(angle)):
        raise ValueError("speed and angle must be finite")
    _, off, _ = _at(cal, spin, speed, angle)
    push, off, x_off = _at(cal, spin, speed, angle - off)
    a = min(max(angle - off, -D.ANGLE_MAX_DEG), D.ANGLE_MAX_DEG)
    start_x = cal["y_release_m"] * (math.tan(math.radians(angle)) - math.tan(math.radians(a))) - x_off
    if abs(start_x) > D.START_X_MAX:
        raise ValueError(f"the throw needs start_x {start_x:+.3f} m (at most {D.START_X_MAX} m)")
    if push > D.PUSH_OFF_MAX:
        raise ValueError(f"the throw needs a push-off of {push:.3f} m/s (at most {D.PUSH_OFF_MAX})")
    return plan_command(D.shared(), push, a, start_x, spin, side_k(cal["side_gain"], spin, push))


def release_point(speed: float, angle: float, spin: str, cal: dict | None = None) -> tuple[float, float]:
    """Where the skill releases the stone's centre for the throw (speed, angle, spin): P(angle) (checked: the throw
    is one the skill can deliver)."""
    command(speed, angle, spin, cal)
    y = (cal or load())["y_release_m"]
    return y * math.tan(math.radians(float(angle))), y


# ---------------------------------------------------------------------------------------------------------- calibrate
def node_push_offs() -> list[float]:
    v = np.geomspace(NODE_SPEEDS[0], NODE_SPEEDS[1], N_NODES)
    return [round(float(math.sqrt(s * s + LOSS)), 4) for s in v]


def side_gains(dl) -> dict:
    """The side gain per spin at each push-off of SIDE_PUSH: the one that makes the stone's sideways velocity at the
    release 0 (delivery angle 0, start_x 0; secant steps from the gain of the push-off before)."""
    G = {"push_off": list(SIDE_PUSH)}
    for spin in SPINS:
        G[spin] = []
        k1 = -0.01 * _sign(spin)
        for p in SIDE_PUSH:
            def vx(k):
                return dl.deliver(plan_command(dl, p, 0.0, 0.0, spin, k), after_s=0.0)["vx"]
            k0, f0 = 0.0, vx(0.0)
            f1 = vx(k1)
            for _ in range(4):
                if abs(f1) < 2e-5 or f1 == f0:
                    break
                k0, f0, k1 = k1, f1, k1 - f1 * (k1 - k0) / (f1 - f0)
                f1 = vx(k1)
            G[spin].append(float(k1))
        print(f"side gains {spin} (m/rad): {[round(k, 5) for k in G[spin]]}", flush=True)
    return G


def calibrate(path=CAL_FILE, check: bool = True) -> dict:
    """The side gains, then the tables from the noiseless delivery (deterministic), then the off-grid check (CHECKS:
    requested against delivered)."""
    t0 = time.perf_counter()
    dl = D.shared()
    side = side_gains(dl)
    tables = {}
    for spin in SPINS:
        tables[spin] = {}
        for a in (0.0, ANGLE_NODE):
            T = {"push_off": [], "speed": [], "direction_offset_deg": [], "x_offset_m": []}
            for p in node_push_offs():
                r = dl.deliver(plan_command(dl, p, a, 0.0, spin, side_k(side, spin, p)), after_s=0.0)
                if not r["released"] or r["fault"] or r["spin"] != spin:
                    raise RuntimeError(f"calibration delivery {p} {a} {spin}: {r['fault']}, spin {r['spin']}")
                T["push_off"].append(p)
                T["speed"].append(r["speed"])
                T["direction_offset_deg"].append(r["direction_deg"] - a)
                T["x_offset_m"].append(r["x"] - D.Y_RELEASE * math.tan(math.radians(a)))
            tables[spin][f"{a:g}"] = T
            print(f"{spin} {a:g} deg: speeds {T['speed'][0]:.4f}..{T['speed'][-1]:.4f}", flush=True)
    cal = {"about": "curling_g1 delivery skill tables (skill.py; made by python3 skill.py calibrate from the noiseless "
                    "delivery of delivery.py with the standard turn as rows: the side gains per spin (m of sideways "
                    "hand motion per rad of turn) at side_gain.push_off, then per spin and delivery angle the release "
                    "speed, the direction offset (release direction - delivery angle, deg) and the x offset (release x "
                    "- y_r tan(delivery angle), m) at each push-off)",
           "settled_digest": D.settled_digest(dl.pose), "skill_key": skill_key(), "y_release_m": D.Y_RELEASE,
           "angles_deg": [0.0, ANGLE_NODE], "speed_range_m_s": list(SPEED_RANGE), "side_gain": side, "tables": tables}
    if check:
        cal["check"] = run_checks(dl, cal)
    Path(path).write_text(json.dumps(cal, indent=1) + "\n")
    print(f"calibration: {time.perf_counter() - t0:.0f} s")
    return cal


def run_checks(dl, cal) -> dict:
    """The skill on off-grid requests: each delivered (noiselessly) and compared with the request (the speed, the
    direction, the release point P(angle), the spin)."""
    rows = []
    for speed, angle, spin in CHECKS:
        cmd = command(speed, angle, spin, cal)
        r = dl.deliver(cmd)
        x, _ = release_point(speed, angle, spin, cal)
        rows.append({"request": [speed, angle, spin], "push_off": round(D.push_speed(cmd["accel"]), DIGITS), "delivery_angle": cmd["angle"],
                     "start_x": cmd["start_x"], "rows": len(cmd["plan"]["rows"]),
                     "speed_err_m_s": r["speed"] - speed, "direction_err_deg": r["direction_deg"] - angle,
                     "x_err_m": r["x"] - x, "spin": r["spin"], "fault": r["fault"], "fell": r["fell"],
                     "self_collision_events": r["self_collisions"]["events"]})
        e = rows[-1]
        print(f"  {speed:5.2f} {angle:+5.1f} {spin:3s}: push {e['push_off']:.4f} angle {e['delivery_angle']:+.4f} "
              f"start_x {1000 * e['start_x']:+.1f} mm; err speed {e['speed_err_m_s']:+.5f} m/s, dir "
              f"{e['direction_err_deg']:+.4f} deg, x {1000 * e['x_err_m']:+.2f} mm; spin {e['spin']} fault "
              f"{e['fault']} fell {e['fell']}", flush=True)
    worst = {k: max(abs(r[k]) for r in rows) for k in ("speed_err_m_s", "direction_err_deg", "x_err_m")}
    return {"rows": rows, "worst": worst}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="curling_g1 delivery skill")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="regenerate calibration.json (a few minutes)")
    c.add_argument("--no-check", action="store_true")
    sub.add_parser("check", help="the off-grid check against the current calibration.json")
    t = sub.add_parser("throw", help="one throw through the skill and the delivery")
    t.add_argument("--speed", type=float, default=2.2)
    t.add_argument("--angle", type=float, default=0.0)
    t.add_argument("--spin", choices=SPINS, default="ccw")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        calibrate(check=not a.no_check)
    elif a.cmd == "check":
        print(json.dumps(run_checks(D.shared(), load())["worst"]))
    else:
        t0 = time.perf_counter()
        cmd = command(a.speed, a.angle, a.spin)
        r = D.shared().deliver(cmd)
        for k in ("log", "log_self_collisions"):
            r.pop(k)
        print(json.dumps({**{k: v for k, v in cmd.items() if k != "plan"}, "rows": len(cmd["plan"]["rows"]),
                          "k0": cmd["plan"]["k0"]}))
        print(json.dumps(r, indent=1, default=float))
        print(f"{time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
