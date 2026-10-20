"""curling_g1: the platform's high-level delivery skill (Agent as Athlete): a throw {speed, angle, spin} at the release
line -> the delivery (delivery.py) that releases the stone so, at the planners' ideal release point P(angle) =
(y_r tan(angle), y_r) (curling.py release_point), from a calibration of the noiseless delivery (calibration.json;
shared spec: progress/reports/14-curling-g1-impl/design.md).

The delivery changes the stone on its way to the release line in deterministic ways (delivery.py): the ice slows
robot and stone by 0.33-0.18 m/s (Coulomb friction, about 0.09 m/s^2 over 8.1 m); the standard handle turn of a spin
yaws the robot, whose sideways drift of the stone the turn's own sideways hand motion cancels up to a residual (a
direction offset within 0.007 deg) and a sideways shift (x offset: -14..-3 mm). The skill inverts these per spin from
tables over the release speed: the push-off that gives the requested release speed, the delivery angle that gives
the requested direction, and the start offset along the hack (start_x) that puts the release on P(angle).

    command(speed, angle, spin) -> (push_off, delivery_angle, spin, start_x)
        Delivery().run(push_off, delivery_angle, spin=spin, start_x=start_x) releases at (speed, angle), at P(angle)
    release_point(speed, angle, spin) -> (x, y) = P(angle)

The tables (calibration.json, `python3 skill.py calibrate`, offline, deterministic: about a minute): per spin and per
delivery angle 0 and ANGLE_NODE deg, the noiseless delivery (start_x 0) at N_NODES push-offs whose release speeds
span NODE_SPEEDS geometrically (denser at low speed, where the offsets bend most). Interpolation (piecewise cubic,
delivery.cubic): the push-off as push_off^2 over speed^2 (a line for a constant deceleration; measured: push_off^2 -
speed^2 = 1.476-1.479 m^2/s^2 over the range), the direction offset as speed x offset (the sideways velocity) over
speed, the x offset over speed; between the two angles linear in 1/cos(angle) - 1 (the path to the release line is
y_r / cos(angle) long: the only effect of the angle, the robot's physics is the same in every direction). start_x
moves the release point by itself (the physics is the same everywhere along the hack).
"""
from __future__ import annotations

import argparse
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
LOSS = 1.478                              # m^2/s^2: push_off^2 - speed^2, to place the nodes (measured; any value
                                          # close to it does)
CHECKS = [(0.55, -2.0, "ccw"), (0.8, 4.4, "cw"), (1.37, -4.8, "cw"), (1.9, 0.7, "ccw"), (2.3, 3.3, "cw"),
          (2.65, -1.2, "ccw"), (2.95, -3.7, "cw"), (3.15, 2.2, "ccw")]   # off-grid requests (speed, angle, spin)

_CAL: dict | None = None


def load(path=CAL_FILE) -> dict:
    """The calibration (calibration.json cached); refused when it was made for another settled pose or turn."""
    global _CAL
    if path == CAL_FILE and _CAL is not None:
        return _CAL
    cal = json.loads(Path(path).read_text())
    if cal.get("settled_digest") != D.settled_digest(D.load_pose()):
        raise RuntimeError(f"{Path(path).name} is stale (another slide pose): run python3 skill.py calibrate")
    if path == CAL_FILE:
        _CAL = cal
    return cal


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
        p2 = D.cubic(speed ** 2, v ** 2, np.array(T["push_off"]) ** 2)
        g = D.cubic(speed, v, v * np.array(T["direction_offset_deg"]))
        x = D.cubic(speed, v, np.array(T["x_offset_m"]))
        vals.append((math.sqrt(p2), g / speed, x))
    (p0, d0, x0), (p1, d1, x1) = vals
    w = _u(abs(angle_deg)) / _u(cal["angles_deg"][1])
    return p0 + (p1 - p0) * w, d0 + (d1 - d0) * w, x0 + (x1 - x0) * w


def command(speed: float, angle: float, spin: str, cal: dict | None = None) -> tuple[float, float, str, float]:
    """The delivery for a release at the planners' ideal point P(angle) = (y_r tan(angle), y_r) (curling.py
    release_point) at `speed` (m/s) in direction `angle` (deg from +y, + = right) with `spin`: (push_off m/s,
    delivery angle deg, spin, start_x m). The delivery angle takes out the direction offset (it depends on the
    delivery angle only through the path length, so one correction step settles it), start_x the sideways one."""
    cal = cal or load()
    speed, angle = float(speed), float(angle)
    if not (math.isfinite(speed) and math.isfinite(angle)):
        raise ValueError("speed and angle must be finite")
    _, off, _ = _at(cal, spin, speed, angle)
    a = angle - off
    push, off, x_off = _at(cal, spin, speed, a)
    a = angle - off
    y = cal["y_release_m"]
    start_x = y * (math.tan(math.radians(angle)) - math.tan(math.radians(a))) - x_off
    if abs(start_x) > D.START_X_MAX:
        raise ValueError(f"the throw needs start_x {start_x:+.3f} m (at most {D.START_X_MAX} m)")
    return push, a, spin, start_x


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


def calibrate(path=CAL_FILE, check: bool = True) -> dict:
    """The tables from the noiseless delivery (deterministic), then the off-grid check (CHECKS: requested against
    delivered)."""
    t0 = time.perf_counter()
    dl = D.Delivery()
    tables = {}
    for spin in SPINS:
        tables[spin] = {}
        for a in (0.0, ANGLE_NODE):
            T = {"push_off": [], "speed": [], "direction_offset_deg": [], "x_offset_m": []}
            for p in node_push_offs():
                r = dl.run(p, a, spin=spin, after_s=0.0)
                if not r["released"] or r["fault"]:
                    raise RuntimeError(f"calibration delivery {p} {a} {spin}: {r['fault']}")
                T["push_off"].append(p)
                T["speed"].append(r["speed"])
                T["direction_offset_deg"].append(r["direction_deg"] - a)
                T["x_offset_m"].append(r["x"] - D.Y_RELEASE * math.tan(math.radians(a)))
            tables[spin][f"{a:g}"] = T
            print(f"{spin} {a:g} deg: speeds {T['speed'][0]:.4f}..{T['speed'][-1]:.4f}", flush=True)
    cal = {"about": "curling_g1 delivery skill tables (skill.py; made by python3 skill.py calibrate from the noiseless "
                    "delivery of delivery.py: per spin and delivery angle, the release speed, the direction offset "
                    "(release direction - delivery angle, deg) and the x offset (release x - y_r tan(delivery angle), "
                    "m) at each push-off)",
           "settled_digest": D.settled_digest(dl.pose), "y_release_m": D.Y_RELEASE, "angles_deg": [0.0, ANGLE_NODE],
           "speed_range_m_s": list(SPEED_RANGE), "tables": tables}
    if check:
        cal["check"] = run_checks(dl, cal)
    Path(path).write_text(json.dumps(cal, indent=1) + "\n")
    print(f"calibration: {time.perf_counter() - t0:.0f} s")
    return cal


def run_checks(dl, cal) -> dict:
    """The skill on off-grid requests: each delivered (noiselessly) and compared with the request (the speed, the
    direction, the release point P(angle))."""
    rows = []
    for speed, angle, spin in CHECKS:
        push, a, _, sx = command(speed, angle, spin, cal)
        r = dl.run(push, a, spin=spin, start_x=sx)
        x, _ = release_point(speed, angle, spin, cal)
        rows.append({"request": [speed, angle, spin], "push_off": push, "delivery_angle": a, "start_x": sx,
                     "speed_err_m_s": r["speed"] - speed, "direction_err_deg": r["direction_deg"] - angle,
                     "x_err_m": r["x"] - x, "spin": r["spin"], "fault": r["fault"], "fell": r["fell"]})
        e = rows[-1]
        print(f"  {speed:5.2f} {angle:+5.1f} {spin:3s}: push {push:.4f} angle {a:+.4f} start_x {1000 * sx:+.1f} mm; "
              f"err speed {e['speed_err_m_s']:+.5f} m/s, dir {e['direction_err_deg']:+.4f} deg, x "
              f"{1000 * e['x_err_m']:+.2f} mm; fault {e['fault']} fell {e['fell']}", flush=True)
    worst = {k: max(abs(r[k]) for r in rows) for k in ("speed_err_m_s", "direction_err_deg", "x_err_m")}
    return {"rows": rows, "worst": worst}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="curling_g1 delivery skill")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="regenerate calibration.json (about a minute)")
    c.add_argument("--no-check", action="store_true")
    sub.add_parser("check", help="the off-grid check against the current calibration.json")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        calibrate(check=not a.no_check)
    else:
        print(json.dumps(run_checks(D.Delivery(), load())["worst"]))


if __name__ == "__main__":
    main()
