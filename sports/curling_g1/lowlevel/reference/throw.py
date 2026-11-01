"""curling_g1's low-level reference skill (robot and mode rule 4: from the toolkit only; sport.toml [modes.low]
reference): throw(speed, angle, spin) -> one `deliver` command. data.json beside this file is its own calibration,
made by make_data.py beside it from the toolkit alone (/opt/robot: lib/slide.py, delivery.xml, slide.json).

The motion (the plan: the right arm only; the waist and the left arm hold the pose's targets):
  the handle's turn psi (rad about the stone's vertical axis, ccw +, 0 = the pose's 12 o'clock) is pre-turned to
  PSI_START[spin] early in the slide (PRE_S, smooth; none for cw), then turned the spin's way at TURN_RATE in the last
  TURN_S before the planned release (the rate ramped up over RAMP_S) and on to the end of the 20 ms row in which the
  hand lets go (the stone spins on with the hand: every release meets the same turn, wherever it falls in the row);
  then the arm stops and lifts the hand off the handle (slide.json's lift table: the lift of the nearest arm
  configuration, minimum jerk over lift_s; a touch of the moving stone would remove it). Every row carries the joints' gravity torques as its feed-forward tau
  (data.json gravity over psi: the rehearsal's gravity_tau; the plan's joints get no gravity compensation). The arm's targets
  for psi come from an IK table (data.json turn); with the turn, the hand moves sideways (to the right of the delivery
  line) by k_side x the angle turned (data.json side: the joints per metre), which cancels the stone's sideways drift
  from the robot's yaw (the turn's reaction): k_side per spin over the push-off (data.json side_gain).
  The push: push_off at the top acceleration (slide.json push_accel_max_m_s2), the last 20 ms row less.
  The release (the command's release_s): when the declared slide (robot and stone pushed from rest by the push rows,
  slowing at the declared deceleration: mu_foot and mu_stone of slide.json over their masses in delivery.xml) brings
  the stone's centre to our release line RELEASE_Y (8.5 m: its front edge 1.41 m before the near hog line,
  slide.json hog_line_y_m).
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
TURN_S, RAMP_S = 0.5, 0.2
PRE_S, PRE_LEAD = 0.6, 2.0         # the pre-turn: PRE_S long, starting PRE_LEAD before the release (or at the push-off)
ANGLE_NODE = 5.0
RELEASE_Y = 8.5                    # m: where we let go (the stone's centre; the platform's skill lets go there too)
# the plan's gains (waist 3, left arm 7, right arm 7): our choice, the G1's servo gains (the toolkit's
# bodies/unitree_g1/body.toml [controller]); a plan without gains gets slide.json kp_default / kd_default (Unitree's
# walking deployment, waist 300, wrists 20), under which the turn tips the robot over in slow slides
KP = [400.0] * 3 + [300.0, 300.0, 300.0, 300.0, 100.0, 60.0, 60.0] * 2
KD = [10.0] * 3 + [6.0, 6.0, 6.0, 6.0, 2.0, 1.0, 1.0] * 2
_DATA = None


def data():
    global _DATA
    if _DATA is None:
        with open(os.path.join(HERE, "data.json")) as f:
            _DATA = json.load(f)
    return _DATA


# ------------------------------------------------------------------ the plan
def push_rows(push_off, D):
    """The push to push_off (m/s) at the top acceleration, the last row less (6 decimals)."""
    a, dt = D["push_accel_max_m_s2"], D["row_dt_s"]
    n = max(1, math.ceil(round(push_off / (a * dt), 9)))
    return [a] * (n - 1) + [round(push_off / dt - a * (n - 1), 6)]


def t_release(push_off, angle, D):
    """The release time (s from the push's start): the declared slide to the release line (None: it stops short)."""
    s_y = D["y_release_m"] / math.cos(math.radians(angle)) - D["stone_y0_m"]
    dec, dt = D["decel_m_s2"], D["row_dt_s"]
    v = s = 0.0
    accel = push_rows(push_off, D)
    for i, g in enumerate(accel):
        net = g - dec
        ds = v * dt + 0.5 * net * dt * dt
        if s + ds >= s_y:
            r = s_y - s
            if abs(net) < 1e-12:
                return i * dt + r / v
            return i * dt + (-v + math.sqrt(max(v * v + 2.0 * net * r, 0.0))) / net
        s, v = s + ds, v + net * dt
    q = v * v - 2.0 * dec * (s_y - s)
    if q <= 0.0:
        return None
    return len(accel) * dt + (v - math.sqrt(q)) / dec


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
    """(k0, rows, tau) of the turn for a delivery of push_off along angle, then the lift off the handle."""
    t_rel = t_release(push_off, angle, D)
    if t_rel is None:
        return None
    dt = D["row_dt_s"]
    t_start = max(0.0, t_rel - PRE_LEAD) if PSI_START[spin] else t_rel - TURN_S
    k0 = max(0, int(math.floor(t_start / dt)))

    def arm(t):
        psi, turned = psi_at(t, t_rel, spin)
        return table_at(psi, D, "turn") + (k_side * turned) * table_at(psi, D, "side"), psi

    k_stop = math.ceil(round(t_rel / dt, 9))                # the end of the release's row
    arm_stop, psi_stop = arm(k_stop * dt)
    lift = np.array(D["lift"][int(np.argmin(np.sum((np.array(D["lift_arm"]) - arm_stop) ** 2, axis=1)))])
    pose = np.array(D["pose_targets"])
    rows, tau = [], []
    for i in range(D["max_rows"]):
        t = (k0 + i + 1) * dt
        s = (k0 + i + 1 - k_stop) * dt / D["lift_s"]
        q = pose.copy()
        if s <= 0.0:
            q[10:17], psi = arm(t)
        else:
            s = min(s, 1.0)
            q[10:17], psi = arm_stop + lift * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5), psi_stop
        rows.append([round(float(v), 6) for v in q])
        tau.append([round(float(v), 6) for v in table_at(psi, D, "gravity")])
        if s >= 1.0:
            break
    return k0, rows, tau


def side_gain(push_off, spin, D):
    G = D["side_gain"]
    return float(np.interp(push_off, G["push_off"], G[spin]))


def command(push_off, angle, start_x, spin, D, k_side=None):
    """The deliver command (the numbers as the match rounds them: 6 decimals). A push-off that never reaches the
    release line lets go when the slide stops (the stone then stops still held: a delivery fault)."""
    push_off, angle, start_x = round(push_off, 6), round(angle, 6), round(start_x, 6)
    k = side_gain(push_off, spin, D) if k_side is None else k_side
    t_rel = t_release(push_off, angle, D)
    accel = push_rows(push_off, D)
    release = t_rel if t_rel is not None else len(accel) * D["row_dt_s"] + push_off / D["decel_m_s2"]
    out = {"type": "deliver", "accel": accel, "angle": angle, "release_s": round(release, 6), "start_x": start_x}
    p = plan(push_off, angle, spin, k, D)
    if p is not None:
        out["plan"] = {"k0": p[0], "rows": p[1], "tau": p[2], "kp": KP, "kd": KD}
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
