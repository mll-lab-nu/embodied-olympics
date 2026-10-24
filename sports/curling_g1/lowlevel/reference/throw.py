"""curling_g1's low-level reference skill (robot and mode rule 4: from the toolkit only; sport.toml [modes.low]
reference): throw(speed, angle, spin) -> one `deliver` command. data.json beside this file is its own calibration,
made by make_data.py beside it from the toolkit alone (/opt/robot: lib/slide.py, delivery.xml, slide.json).

The motion (the plan: the right arm only; the waist and the left arm hold the pose's targets):
  the handle's turn psi (rad about the stone's vertical axis, ccw +, 0 = the pose's 12 o'clock) is pre-turned to
  PSI_START[spin] early in the slide (PRE_S, smooth; none for cw), then turned the spin's way at TURN_RATE in the last
  TURN_S before the planned release (the rate ramped up over RAMP_S), and on for OVER_S after it (the right arm is the
  platform's from the release on, so these rows only cover a release a little later than planned). The arm's targets
  for psi come from an IK table (data.json turn); with the turn, the hand moves sideways (to the right of the delivery
  line) by k_side x the angle turned (data.json side: the joints per metre), which cancels the stone's sideways drift
  from the robot's yaw (the turn's reaction): k_side per spin over the push-off (data.json side_gain).
  The release (the command's release_s): when the slide from the push-off at the declared deceleration (robot and
  stone together, mu_foot and mu_stone of slide.json over their masses in delivery.xml) brings the stone's centre to
  our release line RELEASE_Y (8.5 m: its front edge 1.41 m before the near hog line, slide.json hog_line_y_m).
The numbers (data.json tables, per spin, at delivery angles 0 and ANGLE_NODE): the release speed, the direction offset
(release direction - delivery angle) and the x offset (release x - y_r tan(delivery angle)) at each push-off node, for
start_x = 0. throw() inverts them: the push-off for the speed (cubic in push_off^2 over speed^2), the delivery angle
that gives the direction, start_x that puts the release on P(angle) = (y_r tan(angle), y_r); between the two angles
linear in 1 / cos(angle) - 1 (the path's length, the only effect of the angle). Deterministic; numpy only.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIGN = {"ccw": 1, "cw": -1}
PSI_START = {"ccw": math.radians(-24.0), "cw": 0.0}   # the handle before the turn
TURN_RATE = 0.9                    # rad/s: the turn's rate at the release (the spin rule needs >= 0.5 rad/s)
TURN_S, RAMP_S, OVER_S = 0.5, 0.2, 0.15
PRE_S, PRE_LEAD = 0.6, 2.0         # the pre-turn: PRE_S long, starting PRE_LEAD before the release (or at the push-off)
ANGLE_NODE = 5.0
RELEASE_Y = 8.5                    # m: where we let go (the stone's centre; the platform's skill lets go there too)
_DATA = None


def data():
    global _DATA
    if _DATA is None:
        with open(os.path.join(HERE, "data.json")) as f:
            _DATA = json.load(f)
    return _DATA


# ------------------------------------------------------------------ the plan
def t_release(push_off, angle, D):
    """The release time (s from the push-off): the slide at the declared deceleration to the release line."""
    a = math.radians(angle)
    s = D["y_release_m"] / math.cos(a) - D["stone_y0_m"]
    q = push_off * push_off - 2.0 * D["decel_m_s2"] * s
    if q <= 0.0:
        return None
    return (push_off - math.sqrt(q)) / D["decel_m_s2"]


def psi_at(t, t_rel, spin):
    """(psi, the angle turned since the turn's start) at time t (s from the push-off)."""
    sg, p0 = SIGN[spin], PSI_START[spin]
    t_pre = max(0.0, t_rel - PRE_LEAD)
    s = min(max((t - t_pre) / PRE_S, 0.0), 1.0)
    psi = p0 * (3 * s * s - 2 * s ** 3)
    tau = t - (t_rel - TURN_S)
    if tau <= 0.0:
        return psi, 0.0
    turned = TURN_RATE * (tau * tau / (2 * RAMP_S) if tau < RAMP_S else tau - RAMP_S / 2)
    return psi + sg * turned, turned


def table_at(psi, D, key):
    """Linear interpolation of a table over psi (data.json psi_deg grid)."""
    g = D["psi_deg"]
    x = (min(max(math.degrees(psi), g[0]), g[-1]) - g[0]) / (g[1] - g[0])
    i = min(int(x), len(g) - 2)
    f = x - i
    a, b = np.array(D[key][i]), np.array(D[key][i + 1])
    return a + (b - a) * f


def plan(push_off, angle, spin, k_side, D):
    """(k0, rows) of the turn for a delivery of push_off along angle."""
    t_rel = t_release(push_off, angle, D)
    if t_rel is None:
        return None
    dt = D["row_dt_s"]
    t_start = max(0.0, t_rel - PRE_LEAD) if PSI_START[spin] else t_rel - TURN_S
    k0 = max(0, int(math.floor(t_start / dt)))
    n = min(D["max_rows"], int(math.ceil((t_rel + OVER_S) / dt)) - k0)
    pose = np.array(D["pose_targets"])
    rows = []
    for i in range(n):
        psi, turned = psi_at((k0 + i + 1) * dt, t_rel, spin)
        q = pose.copy()
        q[10:17] = table_at(psi, D, "turn") + (k_side * turned) * table_at(psi, D, "side")
        rows.append([round(float(v), 6) for v in q])
    return k0, rows


def side_gain(push_off, spin, D):
    G = D["side_gain"]
    return float(np.interp(push_off, G["push_off"], G[spin]))


def command(push_off, angle, start_x, spin, D, k_side=None):
    """The deliver command (the numbers as the match rounds them: 6 decimals). A push-off that never reaches the
    release line lets go when the slide stops (the stone then stops still held: a delivery fault)."""
    push_off, angle, start_x = round(push_off, 6), round(angle, 6), round(start_x, 6)
    k = side_gain(push_off, spin, D) if k_side is None else k_side
    t_rel = t_release(push_off, angle, D)
    release = t_rel if t_rel is not None else push_off / D["decel_m_s2"]
    out = {"type": "deliver", "push_off": push_off, "angle": angle, "release_s": round(release, 6),
           "start_x": start_x}
    p = plan(push_off, angle, spin, k, D)
    if p is not None:
        out["plan"] = {"k0": p[0], "rows": p[1]}
    return out


# ------------------------------------------------------------------ the tables
def cubic(x, xs, ys):
    """Piecewise cubic Hermite through (xs, ys), three-point slopes (one-sided at the ends)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    h = np.diff(xs)
    dl = np.diff(ys) / h
    m = np.empty(len(xs))
    m[1:-1] = (h[1:] * dl[:-1] + h[:-1] * dl[1:]) / (h[:-1] + h[1:])
    m[0] = ((2 * h[0] + h[1]) * dl[0] - h[0] * dl[1]) / (h[0] + h[1])
    m[-1] = ((2 * h[-1] + h[-2]) * dl[-1] - h[-1] * dl[-2]) / (h[-1] + h[-2])
    i = int(min(max(np.searchsorted(xs, x) - 1, 0), len(xs) - 2))
    t = (x - xs[i]) / h[i]
    return float((2 * t ** 3 - 3 * t ** 2 + 1) * ys[i] + (t ** 3 - 2 * t ** 2 + t) * h[i] * m[i]
                 + (-2 * t ** 3 + 3 * t ** 2) * ys[i + 1] + (t ** 3 - t ** 2) * h[i] * m[i + 1])


def _u(angle):
    return 1.0 / math.cos(math.radians(angle)) - 1.0


def lookup(speed, angle, spin, D):
    """(push_off, direction offset deg, x offset m) for the release speed at |delivery angle| from the tables."""
    vals = []
    for a in D["angles_deg"]:
        T = D["tables"][spin][f"{a:g}"]
        v = np.array(T["speed"])
        speed_c = min(max(speed, v[0]), v[-1])
        p2 = cubic(speed_c ** 2, v ** 2, np.array(T["push_off"]) ** 2)
        g = cubic(speed_c, v, v * np.array(T["direction_offset_deg"]))
        x = cubic(speed_c, v, np.array(T["x_offset_m"]))
        vals.append((math.sqrt(p2), g / speed_c, x))
    (p0, d0, x0), (p1, d1, x1) = vals
    w = _u(abs(angle)) / _u(D["angles_deg"][1])
    return p0 + (p1 - p0) * w, d0 + (d1 - d0) * w, x0 + (x1 - x0) * w


def solve(speed, angle, spin, D):
    """(push_off, delivery angle, start_x) for a release of speed along angle at P(angle)."""
    _, off, _ = lookup(speed, angle, spin, D)
    a = angle - off
    push, off, x_off = lookup(speed, a, spin, D)
    a = angle - off
    y = D["y_release_m"]
    sx = y * (math.tan(math.radians(angle)) - math.tan(math.radians(a))) - x_off
    lim = D["start_x_max_m"]
    return (min(max(push, 0.0), D["push_off_max_m_s"]), min(max(a, -D["angle_max_deg"]), D["angle_max_deg"]),
            min(max(sx, -lim), lim))


def throw(speed, angle, spin, *, state=None, spec=None):
    D = data()
    push, a, sx = solve(float(speed), float(angle), spin, D)
    return command(push, a, sx, spin, D)
