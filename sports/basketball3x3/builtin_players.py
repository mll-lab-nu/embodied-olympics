"""basketball3x3's built-in players at the low level (the same action interface as a model's program; core/client.py
plays them over HTTP; core.local in process).

  Reference  the camera-only reference player of one robot (the team format). It uses only what every low-level player
             gets: its robot's head camera image, its own state (exact pose, IMU, joints), the referee's information,
             /spec and the toolkit; its throw is our low-level throw (lowlevel/reference/throw.py, built from the
             toolkit alone), or any implementation passed in (the post-match competition test). Each call:
               1. finds the orange ball in its camera image (a colour threshold) and places it in 3D along the
                  pixel's ray at the distance its apparent size gives;
               2. the tactics (below) on that picture; at most one command per call.
  CoachReference  a coach seat's reference (formats match, duel): a Reference per robot of its team, one act per call
             (Reference(spec of a coach seat) gives it).
  Stand      starts and stands still (check policy).
  Random     seeded random low-level commands within the limits (check policy; a coach seat: one robot drawn per call).

The tactics (one robot; no messages between the seats: a team plan every robot knows, and the referee's events):
  holder        the ball into the right hand (our throw is right-handed), the arms to the carry pose; not cleared
                and inside the arc: dribble out (D19: walk) to 0.2 m beyond the arc on its side, round a blocker;
                then stand still 0.8 s facing the ring and shoot (the speed for the distance from the ballistic model
                with drag, aimed from the release point of our throw), through the throw skill
  after the other team scores   robot 1 goes under the ring, hands closed where the ball falls out of the net (or
                the referee hands it the ball); its mates go beyond the arc, out of the way
  team mate     with the ball: beyond the arc out of its way, arms ready
  defence       its spot between the ring and the arc (by robot number), facing the ball, arms forward and hands
                closed; their held ball seen within 0.9 m: steps to it (a dribbled ball is stolen so, D19); a low
                ball within 1.5 m: chases it
  loose ball    (our shot, a rebound) a ball seen within 2.5 m: walk to 0.35 m in front of it with both hands forward
                and closed (a bouncing ball near its top is caught); else stand
No simulator import: this file runs in the player's container as the task's oracle (numpy, pillow; the throw module).
"""

from __future__ import annotations

import base64
import io
import json
import math

import numpy as np

G_ACC = 9.81
ARC_MARGIN = 0.25  # a holder this far beyond the arc counts as cleared for the shot's value too


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------------------------------------ ballistics
class Ballistics:
    """The ball's flight with quadratic drag (the spec's ball and air constants), and the throw for a target."""

    def __init__(self, spec):
        b = spec["ball"]
        self.r = b["radius_m"]
        self.k = 0.5 * b["air_density"] * b["drag_coefficient"] * math.pi * self.r**2 / b["mass_kg"]
        self.rim_z = spec["hoop"]["ring_height_m"]

    def z_at(self, v, angle, h0, d):
        x, z = 0.0, h0
        vx, vz = v * math.cos(math.radians(angle)), v * math.sin(math.radians(angle))
        dt = 0.002
        while x < d:
            sp = math.hypot(vx, vz)
            vx -= self.k * sp * vx * dt
            vz -= (G_ACC + self.k * sp * vz) * dt
            x += vx * dt
            z += vz * dt
            if z < self.r or vx <= 0:
                return None
        return z

    def entry_deg(self, v, angle, h0, d):
        """The flight's angle below the horizontal when it has travelled d metres (negative: still rising)."""
        x, z = 0.0, h0
        vx, vz = v * math.cos(math.radians(angle)), v * math.sin(math.radians(angle))
        dt = 0.002
        while x < d and vx > 0:
            sp = math.hypot(vx, vz)
            vx -= self.k * sp * vx * dt
            vz -= (G_ACC + self.k * sp * vz) * dt
            x += vx * dt
            z += vz * dt
        return math.degrees(math.atan2(-vz, max(vx, 1e-9)))

    def speed_for(self, d, angle, target_z, h0):
        """The speed that brings the ball from height h0 to target_z after d metres (bisection), or None."""
        lo, hi = 0.5, 12.0
        if (self.z_at(hi, angle, h0, d) or -1) < target_z:
            return None
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            z = self.z_at(mid, angle, h0, d)
            if z is None or z < target_z:
                lo = mid
            else:
                hi = mid
        return hi


# the release point of our throw relative to the pelvis, in the frame of the torso's heading (x ahead, y left), by
# elevation (measured in the practice simulator: tests/test_basketball3x3.py checks it against the reference throw)
RELEASE = dict(ahead=0.16, left=-0.235, h0=0.64, h_per_deg=0.0032)
ENTRY_MIN_DEG = 30.0  # the ball must come down into the ring at least this steeply
ARCS = (52.0, 54.0, 56.0, 58.0, 60.0)  # the reference's preferred arc of a shot, drawn per shot from its seed
AIM_PAST_M = 0.03  # aim this far beyond the ring's centre (the front of the ring is the usual miss)


def shot_request(st, spec, bal, angles=tuple(range(60, 37, -2)), prefer=None):
    """(speed, elevation, azimuth) of a shot at the ring from the robot's state: the steepest elevation (from 60
    degrees down) whose throw reaches the ring's height beyond its centre coming down at ENTRY_MIN_DEG or more within
    the skill's speed range; None if none does or the ring is outside the azimuth range."""
    p = st["pose"]
    x, y, yaw = p["x"], p["y"], p["yaw"]
    req = spec["skill_contract"]["request"]
    vmax, vmin = req["speed"]["max"], req["speed"]["min"]
    lim = req["azimuth_deg"]
    aim = math.atan2(-y, -x)
    for _ in range(3):
        c, s = math.cos(aim), math.sin(aim)
        rx = x + c * RELEASE["ahead"] - s * RELEASE["left"]
        ry = y + s * RELEASE["ahead"] + c * RELEASE["left"]
        aim = math.atan2(-ry, -rx)
    az = math.degrees(wrap(aim - yaw))
    if not lim["min"] <= az <= lim["max"]:
        return None
    d = math.hypot(rx, ry) + AIM_PAST_M
    if prefer is not None:  # a preferred arc first, if it comes down steeply enough
        angles = (prefer,) + tuple(a for a in angles if a != prefer)
    for e in angles:
        if not req["elevation_deg"]["min"] <= e <= req["elevation_deg"]["max"]:
            continue
        h0 = RELEASE["h0"] + RELEASE["h_per_deg"] * e
        v = bal.speed_for(d, e, bal.rim_z, h0)
        if v is None or not vmin <= v <= vmax:
            continue
        if bal.entry_deg(v, e, h0, d) >= ENTRY_MIN_DEG:
            return round(v, 3), float(e), round(az, 2)
    return None


# ------------------------------------------------------------------------------------------------ vision
def image_of(obs):
    """The RGB image of an observation: its PNG, or an array already cut from one (CoachReference: a robot's tile)."""
    if obs.get("rgb") is not None:
        return obs["rgb"]
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))


def find_ball(img):
    """(u, v, radius px) of the orange ball in an RGB image, or None. Orange, not the red team's colour: the ball's lit
    pixels have green at about 0.45 x red, the red robots' at about 0.14 (0.21 at the 99th percentile)."""
    r, g, b = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
    m = (r > 170) & (g < 150) & (b < 80) & (r - g > 80) & (10 * g > 3 * r)
    n = int(m.sum())
    if n < 20:
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()) + 0.5, float(ys.mean()) + 0.5, math.sqrt(n / math.pi)


def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll),
        math.sin(roll),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(yaw),
        math.sin(yaw),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


class Camera:
    """The head camera's ray for a pixel, from the robot's state (pose, IMU, the waist's yaw) and /spec's camera."""

    def __init__(self, cam, joints):
        self.K = np.array(cam["intrinsics"], float)
        self.C = np.array(cam["cam_to_pelvis"], float)
        self.wy = joints.index("waist_yaw_joint")

    def ray(self, u, v, st):
        p = st["pose"]
        R = rot(st["imu"]["roll"], st["imu"]["pitch"], p["yaw"]) @ rot(0.0, 0.0, st["joints"]["q"][self.wy])
        o = np.array([p["x"], p["y"], p["z"]]) + R @ self.C[:3, 3]
        d = R @ (self.C[:3, :3] @ np.array([(u - self.K[0][2]) / self.K[0][0], (v - self.K[1][2]) / self.K[1][1], 1.0]))
        return o, d / np.linalg.norm(d)

    def ball(self, det, st, radius):
        u, v, rpx = det
        o, d = self.ray(u, v, st)
        return o + self.K[0][0] * radius / max(rpx, 0.5) * d


# ------------------------------------------------------------------------------------------------ arm poses
ARMS_READY = [0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 1.28, 0.0, 0.0, 0.0]
ARMS_CATCH = [-0.9, 0.25, 0.0, 0.4, 0.0, 0.0, 0.0, -0.9, -0.25, 0.0, 0.4, 0.0, 0.0, 0.0]  # hands forward, low


def arm_plan(st, spec, goal, rate=4.0, kp=300.0, kd=6.0):
    """A plan of the arms from their current targets to `goal` at `rate` rad/s (within the speed limits)."""
    S = spec["robot"]
    G = S["groups"]["arms"]
    lim = np.minimum(np.array(S["speed_limit_rad_s"])[G] * 0.999, rate) * S["plan"]["row_dt_s"]
    lo, hi = np.array(S["range_rad"])[G].T
    cur = np.array(st["joints"]["target"])[G]
    goal = np.clip(np.asarray(goal, float), lo, hi)
    rows = []
    while np.max(np.abs(cur - goal)) > 1e-9 and len(rows) < 299:
        cur = cur + np.clip(goal - cur, -lim, lim)
        rows.append(cur.copy())
    if not rows:
        return None
    return {"type": "plan", "groups": ["arms"], "q": np.round(np.array(rows), 5).tolist(), "kp": kp, "kd": kd}


def walk_to(st, tgt, face=None, vmax=0.6, tol=0.12):
    """A walk command towards tgt (world frame), facing `face` (or the direction of travel)."""
    p, yaw = np.array([st["pose"]["x"], st["pose"]["y"]]), st["pose"]["yaw"]
    e = np.asarray(tgt, float) - p
    dist = float(np.hypot(*e))
    if face is None:
        face = math.atan2(e[1], e[0]) if dist > 0.3 else yaw
    v = 1.2 * e
    sp = float(np.hypot(*v))
    if sp > vmax:
        v *= vmax / sp
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = c * v[0] + s * v[1], -s * v[0] + c * v[1]
    err = wrap(face - yaw)
    if abs(err) > 0.9:
        vx, vy = 0.3 * vx, 0.3 * vy
    vx = float(np.clip(vx, -0.4, vmax))
    vy = float(np.clip(vy, -0.4, 0.4))
    wz = float(np.clip(1.6 * err, -0.8, 0.8))
    if dist < tol and abs(err) < 0.12:
        vx = vy = wz = 0.0
    return {"type": "walk", "v": [round(vx, 2), round(vy, 2), round(wz, 2)]}


# ------------------------------------------------------------------------------------------------ our throw
# The low level's reference throw (robot and mode rule 4), developed with the toolkit alone (calibrated in its practice
# simulator by lowlevel/reference/calibrate.py; lowlevel/reference/throw.py serves it as the deliverable). Phases:
#   aim    throw(): FALCON's waist command turns the torso towards the throw (the swing plane turns with it)
#   wind   the waist there and the body still: one plan holds the legs where they are at the stand gains (the
#          stance does not shuffle from here to the release), turns the waist slowly by the last aim error (the
#          torso's heading now against the heading the calibrated swing needs) and swings the right arm back
#          (shoulder pitch 2.2, roll -0.3: the arm passes outside the body; a straight elbow), then pauses 0.1 s
#   swing  the next plan keeps the legs and the waist and swings the right arm forward and up with the shoulder's
#          target moving at w rad/s (the full shoulder torque as feed-forward); the right hand opens at t_e, when the
#          ball's velocity reaches the requested elevation (its event goes out the hand's opening latency earlier);
#          then the arm returns towards the carry pose
#   done   0.1 s after the release: a walking command gives the legs and the waist back to FALCON
# GRID: the practice simulator's swings (the skill's own procedure) at a grid of waist angles x shoulder speeds w: the
# ball's speed, elevation and azimuth relative to the torso's heading at every millisecond after the swing plan starts.
SWING = dict(
    p_back=2.2,
    elbow=0.05,
    wroll=1.48,
    p_end=-2.2,
    roll=-0.3,
    wind_rate=3.0,
    return_rate=3.0,
    waist_tol=0.03,
    wait_max_s=0.8,
    still_rad_s=0.5,
    max_delta=0.15,
    release_hold_s=0.1,
    swing_max_s=1.0,
    pause_rows=10,
)
GRID_B64 = (
    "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"
    "VISmAiRF5UkindCsQtJV0a2olklUKtZQEn5lglh4Ty84l6aiTq/oli66ZaWuvmZaqpiW9P0kSzwLjj7xK1H8yhC1Ul9QK0OsSv2MVWliVfKXCBVW"
    "LO0qW/rEpQxxKfVKo8z3cNIohTVOyaBMFTHYDEo8i8k31ZF/Ik+aSshnlYGZr3kTlkvtJ2WSVCjhiTJJf1+2pF1DwLsHXwYGX2JgMA3gdQ6qR3pH"
    "L+AyqvsRK4Ofioc89Vvc4hY/rXhN6pRnUufOp79JnZvUuUmdXwGp88ujadZ5/wZ0TBEb08XGlLdreILTMePtk9CEt49RCZ8FJICNaW9HLMIZhgAy"
    "Zoch7AiEtyP44CnuIB2MzKuQg5OReRlk8CMomR1M8CqEYNMyJyPzFC6waZmTkRk/G1rmi9zMJmhecDNPBM3mZr5I0GyWZhM0m6UpP4Cl+SWyL4NZ"
    "xh9olHzlUj7QKE1cykGjsDDMPGmUenIpkdH6Vy4FNEo9uZR4cinLmrxyKenkUsbJpZSTSwmfcSn5B3IprN31VS6li0sp4lLiZ6ErWaErQbURn6JW"
    "EqNWyKWMcwaCxaUwYGXP1rIKHb6OVamKVUmqzv0qTCWRUEn+PncRKq8iVLqmOijMn38dnJJfECrts7iU/hmhMr6TUOl/C0KleSmP7yRUMFHDL5FV"
    "mRaIUpWWeotb3OKvL16zJe1mS2625GZLbrbkZktutuRmS2625GZL3m+25GZLbrbkZktutuQWt/htipdsSQ43W3KzJTdbcrMlN1tysyU3W3KzJTdb"
    "8n6zJTdbcrMlN1tysyW3uMVvU7xmS/rNltxsyc2W3GzJzZbcbMnNltxsyc2WvN9syc2W3GzJzZbcbMktbvHbFE9sSQNbcpAl//TPf/rT5kp8zcmS"
    "07KF9QpDK8NoemXDwjZu2LNhzzbdWqUJkw2yZYNs2WDcErYt8u8B8bhybrnM4Ifa2FHqL79Ydb2opb26Kmc7juA8flMoKGsyv8ppNTFdH9QfZ9jC"
    "LOThZb+Or/XrTazcxMrPhFjhdwm8ZaaPLzyecK3ZzFOzaAnbbEbNhyWVzKZaS9hmH2rAJ5sk7K+sj/xhtS0hFeDfeVpL/rVnE+0UdpZoxyb+xakt"
    "dmTKEmsPX6sSRfuW728o60y4Tkofzu63NSWGtiXdb9XTRD36lOjqnadOW92a1bf4DZL9OPiFbNuwXR7vZDJDFMDObMtkpuYSBZOf2rSE1tC6lqzB"
    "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"
)  # npz + base64 JSON written by lowlevel/reference/calibrate.py (grid)
GRID_SETTLED_B64 = (
    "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"
)  # npz + base64 JSON written by lowlevel/reference/calibrate.py (settled)


def _ramp(a, b, rate, dt):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rows, cur = [], a.copy()
    step = np.asarray(rate, float) * dt
    while np.max(np.abs(cur - b)) > 1e-12:
        cur = cur + np.clip(b - cur, -step, step)
        rows.append(cur.copy())
    return rows


def wind_plan(state, spec, waist_delta=0.0):
    """The wind-up's plan from the robot's state: the legs held where they are at the stand gains, the waist turned
    slowly by waist_delta (the aim's correction) over the wind-up, the right arm swung back to the back pose."""
    S = spec["robot"]
    dt = S["plan"]["row_dt_s"]
    G = S["groups"]
    A, W, L = G["arms"], G["waist"], G["legs"]
    lim, rng = np.array(S["speed_limit_rad_s"]), np.array(S["range_rad"])
    q = np.asarray(state["joints"]["q"], float)
    tgt = np.asarray(state["joints"]["target"], float)
    lo, hi = rng[A].T
    q0 = np.clip(tgt[A], lo, hi)
    back = q0.copy()
    back[7:12] = (SWING["p_back"], SWING["roll"], 0.0, SWING["elbow"], SWING["wroll"])
    arms = _ramp(q0, np.clip(back, lo, hi), np.minimum(lim[A] * 0.999, SWING["wind_rate"]), dt) or [q0]
    arms += [arms[-1]] * SWING["pause_rows"]
    n = len(arms)
    wlo, whi = rng[W].T
    w0 = np.clip(q[W], wlo, whi)
    w1 = np.clip(w0 + np.array([waist_delta, 0.0, 0.0]), wlo, whi)
    waist = [w0 + (w1 - w0) * min(1.0, (k + 1) / max(1, n - SWING["pause_rows"])) for k in range(n)]
    Q = np.hstack([np.tile(q[L], (n, 1)), np.array(waist), np.array(arms)])
    H = S["handover"]
    kp = list(map(float, H["stand_kp"] * 2)) + [300.0] * 3 + [300.0] * 14
    kd = list(map(float, H["stand_kd"] * 2)) + [5.0] * 3 + [6.0] * 14
    return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": np.round(Q, 6).tolist(), "kp": kp, "kd": kd}


def swing_plan(state, w, spec, t_e=None, carry=None):
    """The swing's plan from the robot's state after the wind-up: the legs and the waist held at their targets, the
    right arm's swing at shoulder speed w and its return towards `carry`; the right hand opens t_e after the plan's
    start (None: no release)."""
    S = spec["robot"]
    dt = S["plan"]["row_dt_s"]
    tgt = np.asarray(state["joints"]["target"], float)
    G = S["groups"]
    lim, rng = np.array(S["speed_limit_rad_s"]), np.array(S["range_rad"])
    A, W, L = G["arms"], G["waist"], G["legs"]
    lo, hi = rng[A].T
    back = np.clip(tgt[A], lo, hi)
    end = back.copy()
    end[7] = SWING["p_end"]
    rows = [np.clip(r, lo, hi) for r in _ramp(back, end, np.minimum(lim[A] * 0.999, w), dt)]
    n_sw = len(rows)
    rows += [end.copy()] * 10
    rows += _ramp(
        end,
        np.asarray(carry if carry is not None else back, float),
        np.minimum(lim[A] * 0.999, SWING["return_rate"]),
        dt,
    )
    rows = rows[: int(S["plan"]["max_rows"])]
    n = len(rows)
    Q = np.hstack([np.tile(tgt[L], (n, 1)), np.tile(tgt[W], (n, 1)), np.array(rows)])
    TAU = np.zeros_like(Q)
    TAU[:n_sw, 12 + 3 + 7] = -float(np.array(S["torque_limit_nm"])[A][7]) * min(1.0, w / 20.0)
    H = S["handover"]
    kp = list(map(float, H["stand_kp"] * 2)) + [300.0] * 3 + [400.0] * 14
    kd = list(map(float, H["stand_kd"] * 2)) + [5.0] * 3 + [10.0] * 14
    cmd = {
        "type": "plan",
        "groups": ["legs", "waist", "arms"],
        "q": np.round(Q, 6).tolist(),
        "tau": np.round(TAU, 4).tolist(),
        "kp": kp,
        "kd": kd,
    }
    if t_e is not None:  # the hand lets go open_latency_s after its event (D18): the event goes out that much earlier
        lead = float(S.get("hand", {}).get("open_latency_s", 0.0))
        cmd["grip"] = [[round(max(0.001, float(t_e) - lead), 3), "right", "open"]]
    return cmd


_GRID: dict = {}


def throw_grid(settled=False):
    """The calibration's swings: {"runs": [{waist, w, slip_t, fall_t, t, s, e, a}]} (the ball's speed, elevation and
    azimuth relative to the torso at every millisecond of each swing where the elevation is 10-70 degrees). Swung
    0.2 s after the robot was placed (GRID_B64), or settled: after it stood 3 s (GRID_SETTLED_B64; a settled G1 sits
    about 2 cm lower and leans its waist forward: the same swing leaves 2-3 % slower, 3 degrees higher)."""
    key, blob = ("s", GRID_SETTLED_B64) if settled else ("g", GRID_B64)
    if key not in _GRID:
        _GRID[key] = json.loads(np.load(io.BytesIO(base64.b64decode(blob)))["grid"].tobytes()) if blob else None
    return _GRID[key]


def _at_waist(runs, speed, e):
    """(w, t_e, azimuth) at one waist angle: the two neighbouring w whose speed at elevation e brackets the speed
    (a swing that slips or falls before its release does not count)."""
    cands = []
    for r in runs:
        el = r["e"]
        k = next((i for i in range(len(el) - 1) if el[i] < e <= el[i + 1]), None)
        if k is None:
            continue
        f = (e - el[k]) / max(el[k + 1] - el[k], 1e-9)
        t_e = r["t"][k] + f * (r["t"][k + 1] - r["t"][k])
        if (r["slip_t"] is not None and r["slip_t"] <= t_e + 0.005) or (
            r["fall_t"] is not None and r["fall_t"] <= t_e + 0.5
        ):
            continue
        cands.append(
            (r["w"], t_e, r["s"][k] + f * (r["s"][k + 1] - r["s"][k]), r["a"][k] + f * (r["a"][k + 1] - r["a"][k]))
        )
    cands.sort()
    for a, b in zip(cands, cands[1:]):
        if a[2] <= speed <= b[2]:
            f = (speed - a[2]) / (b[2] - a[2]) if b[2] != a[2] else 0.0
            return tuple(a[j] + f * (b[j] - a[j]) for j in (0, 1, 3))
    return None


def grid_lookup(grid, speed, elevation_deg, waist):
    """(w, t_e, azimuth relative to the torso) for a request at a waist angle: interpolated between the two
    neighbouring calibrated waist angles; None when the swings cannot reach it."""
    waists = sorted({r["waist"] for r in grid["runs"]})
    if not waists[0] <= waist <= waists[-1]:
        return None
    i = max(0, min(len(waists) - 2, int(np.searchsorted(waists, waist)) - 1))
    a, b = waists[i], waists[i + 1]
    ra = _at_waist([r for r in grid["runs"] if r["waist"] == a], speed, elevation_deg)
    rb = _at_waist([r for r in grid["runs"] if r["waist"] == b], speed, elevation_deg)
    if ra is None or rb is None:
        return ra or rb
    f = (waist - a) / (b - a)
    return tuple(float(ra[j] + f * (rb[j] - ra[j])) for j in range(3))


class ThrowSkill:
    """Our throw (the phases above) for one robot: throw() then step() every world step until 0.1 s after the
    release. forced = (waist, w): the calibration's swings (no release)."""

    def __init__(self, grid=None, forced=None):
        self.grid, self.forced, self.req = grid, forced, None

    def _lookup(self, speed, elevation, waist):
        return grid_lookup(self.grid or throw_grid(), speed, elevation, waist)

    def throw(self, speed, elevation_deg, azimuth_deg, *, state, spec):
        self.req = None
        if not state.get("has_ball") or state.get("ball_hand") != "right":
            return None
        yaw = float(state["pose"]["yaw"])
        if self.forced is not None:
            waist, w, t_e, az_t = self.forced[0], self.forced[1], None, 0.0
            heading = None
        else:
            heading = yaw + math.radians(float(azimuth_deg))
            waist, sol = 0.0, None
            for _ in range(3):
                sol = self._lookup(float(speed), float(elevation_deg), waist)
                if sol is None:
                    return None
                waist = float(np.clip(wrap(heading - math.radians(sol[2]) - yaw), -0.8, 0.8))
            w, t_e, az_t = sol
        self.req = dict(
            phase="aim",
            waist=waist,
            w=w,
            t_e=t_e,
            az_t=az_t,
            heading=heading,
            speed=float(speed),
            elevation=float(elevation_deg),
            t0=float(state.get("t", 0.0)),
            t_phase=float(state.get("t", 0.0)),
        )
        return {"type": "walk", "v": [0.0, 0.0, 0.0], "waist": [round(waist, 5), 0.0, 0.0]}

    def step(self, *, state, spec):
        r = self.req
        if r is None:
            return None
        t = float(state.get("t", 0.0))
        S = spec["robot"]
        q = state["joints"]["q"]
        wy = S["joints"].index("waist_yaw_joint")
        if r["phase"] == "aim":
            still = max(abs(x) for x in state["velocity"]["angular_body"]) < SWING["still_rad_s"]
            if (abs(q[wy] - r["waist"]) > SWING["waist_tol"] or not still) and t - r["t0"] < SWING["wait_max_s"]:
                return None
            delta = 0.0
            if r["heading"] is not None:  # the aim's last correction, turned in during the wind-up
                for _ in range(2):
                    sol = self._lookup(r["speed"], r["elevation"], q[wy] + delta)
                    if sol is None:
                        break
                    r["w"], r["t_e"], r["az_t"] = sol
                    delta = float(
                        np.clip(
                            wrap(r["heading"] - math.radians(r["az_t"]) - (state["pose"]["yaw"] + q[wy])),
                            -SWING["max_delta"],
                            SWING["max_delta"],
                        )
                    )
            cmd = wind_plan(state, spec, delta)
            r.update(
                phase="wind",
                t_phase=t,
                wind_s=len(cmd["q"]) * S["plan"]["row_dt_s"],
                delta=delta,
                carry=list(np.array(state["joints"]["target"])[S["groups"]["arms"]]),
            )
            return cmd
        if r["phase"] == "wind":
            if t - r["t_phase"] < r["wind_s"] + 0.02:
                return None
            r.update(phase="swing", t_phase=t, torso0=float(state["pose"]["yaw"] + q[wy]))
            return swing_plan(state, r["w"], spec, t_e=r["t_e"], carry=r["carry"])
        if r["phase"] == "swing":
            if r.get("t_release") is None and not state.get("has_ball"):
                r["t_release"] = t
            if (r.get("t_release") is not None and t - r["t_release"] >= SWING["release_hold_s"]) or t - r[
                "t_phase"
            ] > SWING["swing_max_s"]:
                r["phase"] = "done"
                return {"type": "walk", "v": [0.0, 0.0, 0.0]}
        return None


# ------------------------------------------------------------------------------------------------ the team's plan
# Spots every reference robot knows (no messages between the seats: the plan and the referee's events are shared)
TAKER = 1  # after the other team scores: the robot that goes under the ring (nobody in time: the referee hands it over)
DROP = (-0.12, 0.0)  # where a made basket falls out of the net (the net's model, court.py; measured)
CATCH_MID = (0.437, -0.015)  # the palms' midpoint in ARMS_CATCH (x ahead, y left; the practice simulator)
TAKE_SPOT, TAKE_FACE = (DROP[0] + CATCH_MID[0], DROP[1] + CATCH_MID[1]), math.pi  # facing the baseline, palms at DROP
SPACING = ((1.5, 2.15), (1.5, -2.15))  # the holder's mates, beyond the arc out of its way (the lower-numbered left)
DEFENCE = {1: (1.3, 0.0), 2: (0.95, 1.1), 3: (0.95, -1.1)}  # by robot number, outside the no-charge semicircle
PRESS_V = 0.5  # on defence, a held ball seen: every robot steps to it this fast, hands closed (the press: a shot
# needs about 1.4 s from the decision to the release, a robot a step away blocks it; a dribbled ball is stolen so, D19)
EARLY_S = 1.0  # a check ball: the throw starts when the ball is live within this (s); its hand opens about 1.4 s
# after the decision, after the ball is live (D5: an opening before is ignored)
FRESH_S = 0.5  # a throw started this soon after the referee placed the robot uses the table swung just after a
# placement (throw_grid), any later one the settled table
SETTLE_S = 0.8  # stand still this long after walking or turning before a throw (our throw holds the legs where they
# are: a stance left mid-step topples the robot in the swing)
ARMS_SWAP = [-1.1, 0.25, 0.0, 0.3, 0.0, 0.0, 0.0, -1.1, -0.25, 0.0, 0.3, 0.0, 0.0, 0.0]  # palms 0.12 m apart


def walk_out_target(x, y, arc_r):
    """Where a holder inside the arc dribbles to (D19: walking with the ball): 0.2 m beyond the arc, on its side."""
    a = math.atan2(y, max(x, 0.6))
    return ((arc_r + 0.2) * math.cos(a), (arc_r + 0.2) * math.sin(a))


# ------------------------------------------------------------------------------------------------ players
class Reference:
    def __new__(cls, *args, **kwargs):
        """A coach seat (formats match, duel: /spec your_robots, no your_robot) gets the CoachReference: the reference
        on each of its three robots (any entry naming builtin_players:Reference plays every format)."""
        spec = args[0] if args else kwargs.get("spec")
        if cls is Reference and isinstance(spec, dict) and "your_robots" in spec and "your_robot" not in spec:
            seat = args[1] if len(args) > 1 else kwargs.get("seat")
            seed = args[2] if len(args) > 2 else kwargs.get("seed", 0)
            return CoachReference(spec, seat, seed)
        return super().__new__(cls)

    def __init__(self, spec, seat, seed=0, skill=None):
        self.spec = spec
        self.seat = seat
        self.team = spec["team"]
        self.me = int(spec["your_robot"])
        self.joints = spec["robot"]["joints"]
        self.cam = Camera(spec["camera"], self.joints)
        self.bal = Ballistics(spec)
        self.radius = spec["ball"]["radius_m"]
        self.skill = skill if skill is not None else ThrowSkill()
        self.rng = np.random.default_rng(int(seed) * 1009 + sum(map(ord, seat)))  # the arc of each shot
        self.ball = None  # (xyz, t)
        self.unit = None
        self.placed_t = None  # when the referee last placed the robot (a check ball)
        self.mode = None  # "throw" while the skill runs
        self.throw_t0 = None
        self.last = None
        self.arms = None
        self.hands = None
        self.hold_t0 = None
        self.swap_t = None
        self.still_t = None  # since when the robot has stood still (its walking command at 0, FALCON on the legs)
        self.track, self.detour, self.detour_until = [], 0, -1.0  # dribbling out: progress, a way round a blocker

    # -------------------------------------------------------------- perception
    def perceive(self, view, st, t):
        obs = view.get("observation") or {}
        if not (obs.get("image_png_b64") or obs.get("rgb") is not None) or st["has_ball"]:
            return
        if abs(st["joints"]["q"][self.joints.index("waist_yaw_joint")]) > 0.6:
            return
        det = find_ball(image_of(obs))
        if det:
            self.ball = (self.cam.ball(det, st, self.radius), t)

    # -------------------------------------------------------------- the skill
    def _skill_state(self, st, t):
        return {**st, "t": t}

    def _call_skill(self, name, *args, **kw):
        f = getattr(self.skill, "call", None)
        if f is not None:  # a sandboxed implementation (skilleval: spec is its context)
            try:
                return f(name, *args, state=kw["state"])
            except Exception:  # noqa: BLE001
                return None
        fn = getattr(self.skill, name, None)
        return fn(*args, **kw) if fn is not None else None

    # -------------------------------------------------------------- the situation (the referee's events)
    @staticmethod
    def situation(now, ref):
        """What the team's ball is doing, from the unit's events: ("take", None) the other team scored and the ball
        is ours to take under the ring; ("ours", n) our robot n holds it; ("in_flight", n) our robot n let it go (a
        pass, a shot; the event's time third); ("theirs", None) the other team has it (their releases are not
        announced); ("loose", None) ours but nobody holds it; no event yet (a check ball): the referee's possession."""
        last = None
        for e in now.get("events") or []:
            if e.get("ev") in ("possession", "catch", "handed", "release"):
                last = e
        poss = ref.get("possession")
        if last is None:  # a check ball: our robot 1 holds it, or theirs does
            return ("ours", 1, None) if poss == "us" else ("theirs", None, None)
        robot = last.get("robot")
        n = int(robot[2:]) if isinstance(robot, str) and robot.startswith("us") else None
        if last["ev"] == "possession":
            if last.get("team") == "us":
                return ("take", None, None) if last.get("why") == "basket" else ("loose", None, None)
            return ("theirs", None, None)
        if last["ev"] in ("catch", "handed"):
            return ("ours", n, None) if n is not None else ("theirs", None, None)
        return ("in_flight", n, last.get("t"))  # our release

    # -------------------------------------------------------------- the tactics
    def placement(self, now, t):
        """A check ball (the first call after it): the referee placed every robot standing, FALCON fresh."""
        if now.get("stoppages") == self.unit:
            return
        self.unit = now.get("stoppages")
        self.ball, self.mode, self.arms, self.hands, self.last = None, None, None, None, None
        self.still_t = t - SETTLE_S  # a settled stance, whatever the robot did before the stoppage
        self.placed_t = t

    def act(self, view):
        now = view["state"]
        st, ref = now.get("robot"), now.get("referee") or {}
        if st is None or st.get("fallen"):
            self.mode = None
            return None
        t = float(now.get("t", now.get("t_sim", 0.0)))
        self.placement(now, t)
        self.perceive(view, st, t)
        moving = any(abs(x) > 0.01 for x in st["walk"]["command"]) or st["owners"].get("legs") != "walk"
        self.still_t = None if moving else (self.still_t if self.still_t is not None else t)
        if st["has_ball"]:
            if self.hold_t0 is None:
                self.hold_t0 = t
            return self.offence(st, ref, t)
        self.hold_t0 = None
        if self.mode == "throw":  # the ball has left: the skill hands the legs back
            cmd = self._call_skill("step", state=self._skill_state(st, t), spec=self.spec)
            if cmd is not None or t - self.throw_t0 > 4.0:
                self.mode = None
                self.last = cmd
            return cmd
        sit, n, _ = self.situation(now, ref)
        p = st["pose"]
        xy = np.array([p["x"], p["y"]])
        bxy = None if self.ball is None or t - self.ball[1] > 2.0 else self.ball[0]
        near_ball = bxy is not None and bxy[2] < 1.2 and math.hypot(bxy[0] - p["x"], bxy[1] - p["y"]) < 2.5
        if sit == "take":
            if self.me == TAKER:  # under the ring, hands where the ball falls out of the net
                return self.ready(st, "catch", "close") or walk_to(st, TAKE_SPOT, face=TAKE_FACE, vmax=0.6, tol=0.04)
            return self.ready(st, "ready", "open") or self.spacing(st, None)
        if sit == "ours":  # a mate has it: out of its way, beyond the arc
            return self.ready(st, "ready", "open") or self.spacing(st, n)
        if sit in ("in_flight", "loose"):  # our shot or a loose ball: chase it when near (a rebound)
            if near_ball and n != self.me:
                return self.chase(st, bxy)
            return self.ready(st, "ready", "open") or self.stand(st)
        # theirs: a low ball near us is loose (theirs is held at the waist or higher): chase it; a held ball seen:
        # every robot steps to it, hands closed (the press; D19: a dribbled ball is stolen by a closed hand that
        # reaches it); the ball not seen: our defence spot, facing the ring, arms forward, hands closed
        dist = None if bxy is None else math.hypot(bxy[0] - p["x"], bxy[1] - p["y"])
        if near_ball and bxy[2] < 0.6 and dist < 1.5:
            return self.chase(st, bxy)
        if bxy is not None and 0.5 < bxy[2] < 1.3:
            return self.chase(st, bxy, vmax=PRESS_V)
        spot = DEFENCE.get(self.me, DEFENCE[1])
        face = math.atan2(bxy[1] - p["y"], bxy[0] - p["x"]) if bxy is not None else math.atan2(-spot[1], -spot[0])
        return self.ready(st, "catch", "close") or walk_to(st, spot, face=face, vmax=0.6, tol=0.08)

    def spacing(self, st, holder):
        """Beyond the arc out of the holder's way: the holder's lower-numbered mate left, the other right (no holder
        yet: robot TAKER is taking)."""
        mates = sorted(k for k in (1, 2, 3) if k != (holder or TAKER))
        spot = SPACING[0] if self.me == mates[0] else SPACING[1]
        return walk_to(st, spot, face=math.atan2(-spot[1], -spot[0]), vmax=0.6, tol=0.08)

    def ready(self, st, arms, hands):
        """The arms (ARMS_CATCH / ARMS_READY) and the hands first: one command per call."""
        return self.set_arms(st, ARMS_CATCH if arms == "catch" else ARMS_READY, arms) or self.hands_cmd(hands)

    def stand(self, st):
        c = {"type": "walk", "v": [0.0, 0.0, 0.0]}
        if c == self.last:
            return None
        self.last = c
        return c

    def set_arms(self, st, goal, name):
        if self.arms == name:
            return None
        c = arm_plan(st, self.spec, goal)
        self.arms = name
        if c is None:
            return None
        self.last = c
        return c

    def hands_cmd(self, state):
        if self.hands == state:
            return None
        self.hands = state
        c = {"type": "grip", "left": state, "right": state}
        self.last = c
        return c

    def offence(self, st, ref, t):
        if self.mode == "throw":
            if t - self.throw_t0 > 4.0:
                self.mode = None
                return None
            return self._call_skill("step", state=self._skill_state(st, t), spec=self.spec)
        if st.get("ball_hand") == "left":  # into the right hand first (our throw is right-handed)
            if self.arms != "swap":
                self.hands, self.swap_t = None, None
                return self.set_arms(st, ARMS_SWAP, "swap")
            if t - self.hold_t0 < 0.4 or (self.swap_t is not None and t - self.swap_t < 0.3):
                return None  # the palms together; an opening hand lets go hand.open_latency_s after its command
            self.hands, self.swap_t = "swap", t
            return {"type": "grip", "left": "open", "right": "close"}
        if self.arms != "carry":  # the left arm down, the ball in the carry pose (our throw's start; an arm held out
            # in front while the right one swings topples the robot)
            self.arms = None
            return self.set_arms(st, ARMS_READY[:7] + list(self.spec["robot"]["carry_right_arm"]), "carry")
        if any(pl["done"] < pl["rows"] for pl in st.get("plans", {}).values()):
            return None
        p = st["pose"]
        outside = self._outside(p["x"], p["y"])
        if not ref.get("cleared") and not outside:  # dribble out beyond the arc (D19: walking with the ball)
            arc = self.spec["court"]["arc_radius_m"]
            if st.get("dribble") != "ended":
                self.track = [(tt, x, y) for tt, x, y in self.track if t - tt <= 1.0] + [(t, p["x"], p["y"])]
                if t >= self.detour_until and t - self.track[0][0] > 0.9:  # blocked (no progress for 1 s): go round
                    if math.hypot(p["x"] - self.track[0][1], p["y"] - self.track[0][2]) < 0.1:
                        self.detour, self.detour_until = -self.detour or 1, t + 1.5
                tgt = walk_out_target(p["x"], p["y"], arc)
                if t < self.detour_until:
                    a = math.atan2(tgt[1] - p["y"], tgt[0] - p["x"]) + self.detour * math.radians(70)
                    tgt = (p["x"] + math.cos(a), p["y"] + math.sin(a))
                near = math.hypot(tgt[0] - p["x"], tgt[1] - p["y"]) < 1.0  # the last metre: turn to the ring
                face = math.atan2(-p["y"], -p["x"]) if near else math.atan2(tgt[1] - p["y"], tgt[0] - p["x"])
                return walk_to(st, tgt, face=face, vmax=0.6, tol=0.05)
            r = math.hypot(p["x"], p["y"])  # the dribble has ended inside the arc: at most a step out (travelling)
            if r >= arc + 0.15 - 0.9:
                out = np.array([p["x"], p["y"]]) / max(r, 1e-6) * (arc + 0.15)
                return walk_to(st, out, face=math.atan2(-p["y"], -p["x"]), vmax=0.4, tol=0.05)
            return self.stand(st)  # stuck: the shot clock decides
        face = math.atan2(-p["y"], -p["x"])
        if abs(wrap(face - p["yaw"])) > math.radians(25):  # turn towards the ring first (then stand still)
            c = {"type": "walk", "v": [0.0, 0.0, round(float(np.clip(1.5 * wrap(face - p["yaw"]), -0.8, 0.8)), 2)]}
            self.last = c
            return c
        if self.still_t is None or t - self.still_t < SETTLE_S:
            return self.stand(st)
        if max(abs(x) for x in st["velocity"]["angular_body"]) > 0.6:
            return None
        if (ref.get("live_in_s") or 0.0) > EARLY_S:  # a check ball: the hand lets go only once the ball is live (D5)
            return self.stand(st)
        req = shot_request(st, self.spec, self.bal, prefer=float(self.rng.choice(ARCS)))
        if req is None:  # out of reach from here: the shot clock decides
            return self.stand(st)
        return self.throw(st, t, req)

    def throw(self, st, t, req):
        if isinstance(self.skill, ThrowSkill):  # the table swung in the body's state now (FRESH_S)
            self.skill.grid = throw_grid(settled=self.placed_t is None or t - self.placed_t >= FRESH_S)
        cmd = self._call_skill("throw", *req, state=self._skill_state(st, t), spec=self.spec)
        self.mode, self.throw_t0 = "throw", t
        self.arms = self.hands = None
        return cmd

    def _outside(self, x, y):
        c = self.spec["court"]
        if abs(y) >= c["arc_side_y_m"]:
            return True
        if x <= math.sqrt(max(c["arc_radius_m"] ** 2 - c["arc_side_y_m"] ** 2, 0.0)):
            return False
        return math.hypot(x, y) > c["arc_radius_m"]

    def chase(self, st, b, vmax=0.5):
        p = st["pose"]
        d = np.array([b[0] - p["x"], b[1] - p["y"]])
        dist = float(np.hypot(*d))
        face = math.atan2(d[1], d[0])
        if self.arms != "catch":
            return self.set_arms(st, ARMS_CATCH, "catch")
        if self.hands != "close":
            return self.hands_cmd("close")
        tgt = np.array(b[:2]) - d / max(dist, 1e-6) * 0.35
        return walk_to(st, tgt, face=face, vmax=vmax, tol=0.05)

    def review(self, reply):
        self.ball, self.mode, self.arms, self.hands, self.last = None, None, None, None, None
        stop = (reply or {}).get("stoppage") or {}
        return f"stoppage: {stop.get('kind')}", "camera reference player: same plan"


class CoachReference:
    """The coach seats' reference (formats match and duel: one seat commands its team's three robots): a Reference
    per robot, each on its robot's part of the seat's observation (its own state; the team's referee information and
    events) and its robot's tile of the head-camera image (the tile named head<n>): the team-format reference team
    under one seat. One act per call (core/local.py and the built-in client take one body per call; the act names
    its robot, "entity"): the robot holding the ball first (its throw is timed), then the robot whose command has
    waited longest; a robot whose command has not gone out yet is not asked for a new one; a stoppage drops the
    commands not sent."""

    every_s = 0.02  # the live client's cadence (game seconds): a call every world step, one act per call

    def __init__(self, spec, seat, seed=0):
        self.spec, self.seat = spec, seat
        self.robots = [int(n) for n in spec["your_robots"]]
        self.players = {n: Reference({**spec, "your_robot": n}, f"{seat}{n}", seed) for n in self.robots}
        self.pending = {}  # robot -> (the call it was decided at, its command)
        self.calls, self.unit = 0, None

    def act(self, view):
        now = view.get("state") or {}
        robots = now.get("robots") or {}
        if now.get("stoppages") != self.unit:
            self.unit, self.pending = now.get("stoppages"), {}
        tiles = self.tiles(view.get("observation") or {})
        self.calls += 1
        for n, p in self.players.items():
            st = robots.get(str(n))
            if st is None or n in self.pending:
                continue
            sub = {k: v for k, v in now.items() if k not in ("robots", "your_robots")}
            sub.update(robot=st, your_robot=n)
            body = p.act({"state": sub, "observation": tiles.get(n, {})})
            if isinstance(body, dict):
                self.pending[n] = (self.calls, body)
        if not self.pending:
            return None
        holder = next((n for n in self.pending if (robots.get(str(n)) or {}).get("has_ball")), None)
        n = holder if holder is not None else min(self.pending, key=lambda r: (self.pending[r][0], r))
        _, body = self.pending.pop(n)
        return {**body, "entity": str(n)}

    @staticmethod
    def tiles(obs):
        """{robot: {"rgb": its head camera's tile}} from the seat's image (tiles named head1, head2, head3)."""
        if not obs.get("image_png_b64"):
            return {}
        img = image_of(obs)
        out = {}
        for t in obs.get("tiles") or []:
            name = str(t.get("camera", ""))
            if name.startswith("head") and name[4:].isdigit():
                x, y, w, h = int(t["x"]), int(t["y"]), int(t["width"]), int(t["height"])
                out[int(name[4:])] = {"rgb": img[y : y + h, x : x + w]}
        return out

    def review(self, reply):
        for p in self.players.values():
            p.review(reply)
        self.pending = {}
        stop = (reply or {}).get("stoppage") or {}
        return f"stoppage: {stop.get('kind')}", "camera reference coach: the same plan for its three robots"


class Stand:
    """Starts, then stands still (check policy)."""

    def __init__(self, spec, seat, seed=0):
        pass

    def act(self, view):
        return None


class Random:
    """Seeded random low-level commands within the limits (check policy): walks, hand events, small arm plans."""

    def __init__(self, spec, seat, seed=0):
        self.spec = spec
        self.g = np.random.default_rng(int(seed) * 7919 + 17 + sum(map(ord, seat)))

    def act(self, view):
        now = view.get("state") or {}
        if "robots" in now:  # a coach seat: one of its robots, drawn, per call
            ns = sorted(now["robots"])
            n = ns[int(self.g.integers(len(ns)))]
            body = self.one(now["robots"][n])
            return None if body is None else {**body, "entity": str(n)}
        return self.one(now.get("robot"))

    def one(self, st):
        if st is None or st.get("fallen"):
            return None
        x = self.g.random()
        if x < 0.1:
            return {
                "type": "grip",
                "left": str(self.g.choice(["open", "close"])),
                "right": str(self.g.choice(["open", "close"])),
            }
        if x < 0.2:
            S = self.spec["robot"]
            G = S["groups"]["arms"]
            lo, hi = np.array(S["range_rad"])[G].T
            goal = np.clip(np.array(st["joints"]["target"])[G] + self.g.uniform(-0.5, 0.5, len(G)), lo, hi)
            return arm_plan(st, self.spec, goal)
        if x < 0.3:
            return {"type": "release", "group": "arms"}
        return {"type": "walk", "v": [round(float(v), 3) for v in self.g.uniform([-0.5, -0.3, -0.6], [0.6, 0.3, 0.6])]}
