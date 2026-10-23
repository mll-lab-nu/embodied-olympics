"""basketball3x3's built-in players at the low level (the same action interface as a model's program; core/client.py
plays them over HTTP; core.local in process).

  Reference  the camera-only reference player of one robot (the team format). It uses only what every low-level player
             gets: its robot's head camera image, its own state (exact pose, IMU, joints), the referee's information,
             /spec and the toolkit; its throw is our low-level throw (lowlevel/reference/throw.py, built from the
             toolkit alone), or any implementation passed in (the post-match competition test). Each call:
               1. finds the orange ball in its camera image (a colour threshold) and places it in 3D along the
                  pixel's ray at the distance its apparent size gives;
               2. the tactics (below) on that picture; at most one command per call.
  Stand      starts and stands still (check policy).
  Random     seeded random low-level commands within the limits (check policy).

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


WALK_MIN = 0.21  # m/s: the walker (FALCON) stands below 0.2 m/s (its training): a walk still short of its spot asks
# at least this much (open control, low-9; the sport's own FALCON of low-8 walked down to 0.05 m/s)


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
    elif dist > tol and 1e-9 < sp < WALK_MIN:
        v *= WALK_MIN / sp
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
#   aim    throw(): a plan of the waist turns the torso towards the throw (the swing plane turns with it; FALCON
#          stands on the legs)
#   wind   the waist there and the body still: one plan holds the legs where they are at the stand gains (the
#          stance does not shuffle from here to the release), turns the waist slowly by the last aim error (the
#          torso's heading now against the heading the calibrated swing needs) and swings the right arm back
#          (shoulder pitch 2.2, roll -0.3: the arm passes outside the body; a straight elbow), then pauses 0.1 s
#   swing  the next plan keeps the legs and the waist and swings the right arm forward and up with the shoulder's
#          target moving at w rad/s (the full shoulder torque as feed-forward); the right hand opens at t_e, when the
#          ball's velocity reaches the requested elevation (its event goes out the hand's opening latency earlier);
#          then the arm returns towards the carry pose
#   done   0.1 s after the release: one joints command gives the legs back to FALCON (at once, standing) and turns
#          the waist back to straight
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
    waist_rate=2.0,  # rad/s: the aim's turn of the waist (a plan of the waist at WAIST_KP / WAIST_KD)
    home_s=0.3,  # the done phase: the waist back to straight over this long
    wait_max_s=0.8,
    still_rad_s=0.5,
    max_delta=0.15,
    release_hold_s=0.1,
    swing_max_s=1.0,
    pause_rows=10,
)
GRID_B64 = (
    "UEsDBC0AAAAIAAAAIQAOBei///////////8IABQAZ3JpZC5ucHkBABAA61kGAAAAAACbXQEAAAAAAOy9y64ky5IdRk31FY07aQnI2vD3oz9AMwma"
    "aCAQBHEhNiECF02imy0OWvwK/bC2LVu2PCIrd519+j5OnXuqgG3l4R4ZGekej2Vmy8z+v//t//hf//f/83/4N//Pv/mXv/0Pf/9P/9c//u3f/c3f"
    "/r//nP/28Td/+x//8z/+13/8/T/8+//8j//h763/f/n9H/7p79/7/+n//v1/+fv37f+p5ZHTfPzPj7/573/zr/v3P/7L7/7xn//hn373d//2X373"
    "337/n/7pv/7u776kt/X43X/73d/Vt/T43T/94T/9l3//3vsP//yHPzx+9x9//4c/nK33xr9Nb63ux7tsGbJCdsgJidGO0Y7RjtGO0Y7RgdGB0YHR"
    "gdGB0YnRidGJ0YnRidGF0YXRhdGF0YXRjdGN0Y3RjdFtoz1lyArZISckRjNGM0YzRjNGM0YLRgtGC0YLRgtGK0YrRitGK0YxVx1z1TFXHXPVMVcd"
    "c9UxVx1z1TFXHXPVMVcdc9UxVx1z1TFXHXPVMVcdc9UxVx1z1TFXHXPVMVcdc9UxVx1z1TFXHXPVMVcdc9X3/nfv18H7Wue390kKMe7i1zjQ7qOn"
    "7xMD/c82UO+jp+/lwPvS/L0tTXkrj3eRH9F6P3O7gd9Fk+gm1iM326W9TRODrW6f7bZLf9sUww4w3qqJ912m7UJRTLx/dtkuyw6/bL9lB1j22W2b"
    "23ahWI+S3j/7LrqJbeK97/1HmGgm3jftJ4SoJsaj2O8o9hPeRTXRTbwfoNmm/YQQ7wfo76f2LoaJTTHseMMOMGwXO/tiv+NdNBPzUZZt2u8I8X6A"
    "bd+7bXPbLhT7UdP7976L+ah29tV+zHurmBiPWqzv/ezfl+b370tjJ2kT3t672/u3tPcD2pnarLf3n2Knbtt24rYI/X0//6vvf/Nhv6W/f8bWpr/v"
    "N973G9hvP2yBbH0G+uf7X3//G+9/+zHf++2Xzvd97MfO97GJ/vWwpbOfbatnS2a/eb3va2toP32/778xth62mraYtoI2BTYhG/u8r3KylbfpyLa2"
    "76KYeF/vbJs2O9lWOdsUvW9WE0uimxh2tSZessX6eAU3E0sXb9UFXUzgui3/7r8/vn5xtc+9uCoe2xWP7YrHdsVju+KxXfHYrnhsVzy2Kx7bFY/t"
    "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"
    "XQEAAAA="
)  # npz + base64 JSON written by lowlevel/reference/calibrate.py (grid)
GRID_SETTLED_B64 = (
    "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"
    "eVBLBQYAAAAAAQABADYAAAAvDQEAAAA="
)  # npz + base64 JSON written by lowlevel/reference/calibrate.py (settled)


def _ramp(a, b, rate, dt):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rows, cur = [], a.copy()
    step = np.asarray(rate, float) * dt
    while np.max(np.abs(cur - b)) > 1e-12:
        cur = cur + np.clip(b - cur, -step, step)
        rows.append(cur.copy())
    return rows


WAIST_KP, WAIST_KD = 300.0, 5.0  # the waist's gains in the throw's aim and the turn back (FALCON's waist PD of low-8)


def waist_plan(state, spec, yaw, rate=None):
    """A plan of the waist from its current targets to [yaw, 0, 0] at `rate` rad/s (within the speed limits), at
    WAIST_KP / WAIST_KD; None if it is there."""
    S = spec["robot"]
    dt = S["plan"]["row_dt_s"]
    W = S["groups"]["waist"]
    lim, rng = np.array(S["speed_limit_rad_s"]), np.array(S["range_rad"])
    lo, hi = rng[W].T
    cur = np.clip(np.asarray(state["joints"]["target"], float)[W], lo, hi)
    goal = np.clip(np.array([float(yaw), 0.0, 0.0]), lo, hi)
    rows = _ramp(cur, goal, np.minimum(lim[W] * 0.999, SWING["waist_rate"] if rate is None else rate), dt)
    if not rows:
        return None
    return {"type": "plan", "groups": ["waist"], "q": np.round(np.array(rows[:299]), 6).tolist(), "kp": WAIST_KP,
            "kd": WAIST_KD}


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
        return waist_plan(state, spec, waist) or {"type": "walk", "v": [0.0, 0.0, 0.0]}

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
        if not obs.get("image_png_b64") or st["has_ball"]:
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
        home = self.waist_home(st)  # the waist back to straight after a throw (it stays where it was aimed)
        if home is not None:
            return home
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

    def waist_home(self, st):
        """A plan turning the waist back to straight, when its targets are off and no plan of it is under way."""
        W = self.spec["robot"]["groups"]["waist"]
        if max(abs(x) for x in np.asarray(st["joints"]["target"])[W]) < 0.02:
            return None
        pl = (st.get("plans") or {}).get("waist")
        if pl is not None and pl["done"] < pl["rows"]:
            return None
        c = waist_plan(st, self.spec, 0.0)
        if c is not None:
            self.last = c
        return c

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
        st = (view.get("state") or {}).get("robot")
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
