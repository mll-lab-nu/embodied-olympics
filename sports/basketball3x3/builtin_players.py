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
    wait_max_s=0.8,
    still_rad_s=0.5,
    max_delta=0.15,
    release_hold_s=0.1,
    swing_max_s=1.0,
    pause_rows=10,
)
GRID_B64 = (
    "UEsDBC0AAAAIAAAAIQB/c9Yg//////////8IABQAZ3JpZC5ucHkBABAASbwFAAAAAAAzOQEAAAAAAOy9y44tSZIkNtzyKxq1aRI4GXB7m/UHcEeC"
    "Gy6IwWBQ4PSAAxR6Bl3TnEVzvoI/zFBRUTHzeGTGzbpZGZkVFwi77m5+Hm7H3UxUVVT0//vf/o//9X//P/+Hf/P//Jt//fv/8I9//r/++e//4e/+"
    "/v/9l/T3j7/7+//4n//5v/7zH//p3//nf/4P/2jH/5c//unP//h8/M//9x//yz8+7/9PZbTRyuN/fvzdf/+7n/fvf/zXP/zzv/zTn//wD//2X//w"
    "3/74n/78X//wDz9cT/Pxh//2h38oT9fjD3/+03/6L//++eg//cuf/vT4w3/845/+tPeeN/7t9VTrw5qGdqBd1raEtqBFb0NvQ29Hb0dvR29Hb0fv"
    "QO9A70DvQO9A70TvRO9E70TvRO9C70LvQu9C77LediW0BW1DO9CiN6E3oTehN6E3oTejN6M3ozejN6O3oLegt6C3oLegt6K3ohdj1TBWDWPVMFYN"
    "Y9UwVg1j1TBWDWPVMFYNY9UwVg1j1TBWDWPVMFYNY9UwVg1j1TBWDWPVMFYNY9UwVg1j1TBWDWPV1vp3zz89ft7nYUtPz6P23DywF4e+/fDf+NG5"
    "u3ToeZj/8XmYU7Zz81OxZjxSecpqijXPx+pTsqareT7W7Fh7ao/U7Q3a07KtZA2OPe8OewM2zZrnY9N2p70Bm+djy46t5918Pb9BNMWa52PJdtPz"
    "G0TzfMy+83PTrFnWzEcudl55qtY8H6v2BvX5Op6bZs3zKc2OtedLiOb5vG6ndHvTYW/KpljzfMq0N532pmyez1t2yrI3Xfam1hT7zs9NtWY9Snp+"
    "02iqNc+nZNvNz28azfMxG+fn5nm3Pl3PP8gfn3+Q8XysP3faN7Fxsy8znt/ejvv+ev6z/v78Nx7z+Tz7cjay9nX9z/bX8998/mvPfx376/m4jbZd"
    "wno+z/ft+HzYFa3n82w/2aUk+w2em8uaZM3zj5h8d1rTrRk8lry3WpOsydZ0u6uwu6zByZPHcLvZj5hsaJ6bqluw8Ba0QUq2GCT7YZP9sM8NjjVr"
    "cDNeui2bbtWiu7RYk2132hZu1Yqb9t/998frlad+bOUpxZaeUjpae7z8QM1ofRudFZ0NDTobOhs6Gzqx2dHZ0dn9CDoHGnQOdA50DnR6g86JzonO"
    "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"
    "AAAAbTkBAAAA"
)  # npz + base64 JSON written by lowlevel/reference/calibrate.py (grid)
GRID_SETTLED_B64 = (
    "UEsDBC0AAAAIAAAAIQDqYAJK//////////8IABQAZ3JpZC5ucHkBABAAk0EFAAAAAACfFgEAAAAAAOy9y64ky5IdRk71FY07aQnISoS/3fsDOJOg"
    "iQYC0SAuxEuIwEWT6MsWBy1+hX5YacuWLY/Iyl1nn0edqnPOLmBbRbhHvtw9wpebL1v2//1v/8f/+r//n//23/w//+Zf//4//uVv/9c///0//N3f"
    "/7//kv7+9nd//5/+yz//t3/+8z/9h//yz//xL1b+7/7817/95VH+t//7z//1L4/z/7nUWsq6/S+3v/sff/fT/v1P//qnf/6Xf/rbn/7h3//rn/77"
    "n//z3/7bn/7h03Gftz/99z/9Q7kftz/97a//+b/+h0fpP/3LX/96+9N/+vNf/7rPHgf//rjX0m9mp9kKk2H9GJUVlQ0GlQ2VDZUNlTjsqOyo7F6C"
    "ygGDyoHKgcqBSjeonKicqJwoXzCoXKhcqFxWad+nHRm2wnZY1CUYVCZUJlQmVKI4u0VlRmVGZYFBZUElGqihgfC7GxqoVT9GJX5EwxfyN/cL0UAN"
    "DeSHaKCGBmrdS1A5YFCJBmpooIYG8pejgRoaqKGBGhqoLRhUooEaGqihgfo/PgbAo5PT/dE+D1PMZB09mS9XvKpNLyryr1/xZN6seKvyRXn6KuVn"
    "c9zXenTPX6x78v1RmO/9luyefRxNO0pmqpl1S/VezCQz1czjknbPZrqZambcUrdL+uPWeJhl5lE27E2HXTLsZdNeNq1sWtm0S5aVLXvZsrL1KMvH"
    "462y3WUPs8w8yuzXPEw1M285P172MIeZauZxSbGyYi+zb/8wjzL74g/TzEwzj7JmZfbFH+ZR1u1l9u0fppp5lA0rG/Yy+/bZvn22b/8w3cwy8yiz"
    "b5/t2z/MupXjcVrs2xf79sW+fUmP9nuYbqaZeZRlK7PvXKzZH0fLjoqZR1m1skezPzrpz49OGo+K8Sifj/cdj/fxv4lz+zr+v/1lnC8cN/4NnC+U"
    "H/zLOE8HKhr/hhc8DKoOmShLftRkBsuS1x4ymWXZj5rMYFn2I4w9DLvCsuJHXWayDEPROjjMHp7NjiaNtZ2XtdOQhRkat5O1zS5u9vYo6/6yoQF9"
    "sOwxGv7xf9w+n+fq++a5ku0hW7I9MEtJsAW2waK2oLaitqIWs17BDFYwGxVMLQXTRMEjv+DxXfAoLh21HbUdtR21HbUDtQO1A7UDtQO1E7UTtRO1"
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
# the holder's mates, beyond the arc out of its way (the lower-numbered left), and the defence's spots by robot number
# (outside the no-charge semicircle, between the ring and the arc): polar (distance, angle) from the ring's centre, the
# distance a fraction of the spec's arc radius (low-9's spots on its 2.53 m arc: (1.5, +-2.15), (1.3, 0), (0.95, +-1.1))
SPACING = ((1.035, 0.962), (1.035, -0.962))
DEFENCE = {1: (0.514, 0.0), 2: (0.574, 0.859), 3: (0.574, -0.859)}


def court_spot(polar, arc_r):
    """A team-plan spot (SPACING, DEFENCE: a fraction of the arc's radius and an angle) on this court."""
    r, a = polar
    return (r * arc_r * math.cos(a), r * arc_r * math.sin(a))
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
        spot = court_spot(DEFENCE.get(self.me, DEFENCE[1]), self.spec["court"]["arc_radius_m"])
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
        spot = court_spot(SPACING[0] if self.me == mates[0] else SPACING[1], self.spec["court"]["arc_radius_m"])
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
