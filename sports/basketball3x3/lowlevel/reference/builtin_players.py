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
    "vJm5ff45dlrgyk+5M5z9kyMEtMj9dHI/ldwPqZ+dEt3I+mzaZ5L2UdI+JWmf9Rntw2K89UNpn/Y12qdeaB9lpN15H1A+jbwPKZ9F3mdTPu0j5bM+"
    "o3zqJ5RP/z7K50T3jM84nx9P9/wyTM8TybOZnhckz3hB8mx+Z5M8ye84t7MJnq9yO0Lxlr30IKZHMlN0Cpz3UxMqfi5GSGJtiOj2m50ogxtqEQuN"
    "BDCJwKF4HHXXEyGs2FiBFHmvmaw6X5Rk1shijarNzNc4c01KwumJa9oV8JtraiScvp9ran8trkmvXJOc1/8JrkkjGyS4Jrl2kcrsPWEgV5xIWuzt"
    "19nbr7Ityy5VHeyR0iL6/JpmUtJM5TOaqf0sNNNxpZn0SjMdL2imeqWZJnvCbppJ2J97kGZqXIvhiL4DQTNp/LYOT31eZJh69IRBMcfy6rT5gmHa"
    "6ymM68oy38cwnVdb6H8RhukXIJdykcfhVS41+ikgLfLwcrnqWZJeH2ejyFPyUl8bRaFb1oUIch9vectb3vJHyNesVbtZq5u1ulmrm7X6+2StfiX0"
    "FDkqXK7v2okrF7VLvb7IRe00pD9PRfWfg4rSH0BFlU+oqB+fgbSZqH5losqfZaLqRyZq/gAm6s8nH30/EcXko28j8eiLTNSrnKMrE/VERz0xUU/p"
    "RvKRjnqVaqRXOuqUZXRmojYbNT9jo7zn+K+UiCpe7VOi48sH0mnzTXolnTbftF6QTh8TnD40YOxXvikTnPYKhmfSqV0TnHYf3Em+Sa+kk5B0mlG1"
    "2VhNEN3IC/mmRdKpk3TauU3C3Kb5WW6TXNeN6CSdfsbcpoOk03id2xRLA82gI865TULSaUYj4iCd9sqT2UwySKe9eNwmnSbTmpTrvAlJp8nV5xpJ"
    "J7mmNe11OXda0yadLmlNZ9LpVVrT+t60plek06u0psLWxeuLaU01FiqJpTlGtGI6r3q+rguA7lZ1iwueayx4Xr5eDfeLkk7NO8152yWQTiPakFha"
    "U5bd3vKWt7zlp/I1udRvcukml25y6SaXbnLpJpducukml25y6SaXbnLpJpducukml355p/WWt7zlty9fkkv1uMmlm1y6yaWbXLrJpZtcusmlm1y6"
    "yaWbXLrJpZtcusmlm1z65Z3WW97ylt++fE0ujZtcusmlm1y6yaWbXLrJpZtcusmlm1y6yaWbXLrJpZtcusmlX95pveUtb/ntyydyqYNcunBL//TP"
    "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"
    "YlyT/NDmaH2W4PeWzS52al+5ZPV1cnz1mtA3Psnlm9c0vhcZfDt5Ty4cH/L2jN16Ttnb2Xr1wvE95ejthbbWleS7ZuU5yYf6k52Md83DY7P1E8f3"
    "4ym+n43hY3Xi7kr4MzN8gwwfF0bxBlOg+CZ5PlB8jRSfJM8Him/3hN/rn3Bpzb3aVyfNx/bum+abV5qvfaT5Titt/iw8nyTZN79hsg89sxbritpr"
    "Eu8Dk7dJvFdM3oXE+3NM3ibxfmVM3iSd9wmTZ7TLhc57YvLqmc47M3mDdN5m8sqVzpuxuHXQeXt11cJmletK5+mVzhPSefNK5zXSefIXo/P0Mzpv"
    "XOm88iJhdNN5hWmiTxmi9QWd15kSWl7QeRq9FY736K58Sf/MzM9z0qcy31OuqZ56zvLs3ixjxMJGHzi9zlXNy5XTQ+/UeuX0dgrn5vTGldN7ytnc"
    "6ZqeqfmtkX09+0R7B7tYLg6Fere85S1v+e3K12Rfv8m+m+y7yb6b7LvJvpvsu8m+m+y7yb6b7LvJvpvsu8m+m+y7yb6b7LvlLW/5a5Mvyb563GTf"
    "TfbdZN9N9t1k30323WTfTfbdZN9N9t1k30323WTfTfbdZN9N9t3ylrf8tcnXZN+4yb6b7LvJvpvsu8m+m+y7yb6b7LvJvpvsu8m+m+y7yb6b7LvJ"
    "vpvsu+Utb/lrk09kX3Oy7/3Tpcx9z7m+m1X422QVxByAFIWivv2AAbmOlm9y4Kd8wL/0wHa3hBjmoJCANFgVzDB+LnoGmIMV0iqXSRuxahoWBQc6"
    "wTLdw324EmuvYRlvQ84peizZttLNE/QnxvJ2hrEcNmEduBBYFq7HonHmH6TotsLcYQKrnU+uP7e4MN2IZesMP+Yqdj3WuIsl7ypXwMNKeZXL5fVY"
    "Pc+cNl9bL5baW1x5T31dvmo3nmv1aQA8cXdVKQZXAQQozS7RzoWMpHSCb1mx34M4qkEUjUCnxmZhwYnYN/5Mg4yr2DcwabM/8JoZ+3Zc3+wjGRS1"
    "fYPv9sEmEO+MfTuub/YxTal7C2n7Ug+M2lkrMDGWgz/8hGZC45gAvcIkOGyWOFZ811aes8fBZub0QMb6eYWL6Nka77ZV/dji44rn83i7rMc3Yo2+"
    "x1f/0gi1rxmhe3Hv417cG/Je3PtpcW+xn4UYh5hb7SoKt5Ti+wfqDx74wnu8uqun2/30c2BXrgP1OlCux8r3DnzteLkcl+uhz47L3/DxBxr+2oDs"
    "gY1wynVB1nU2GUZlJriZxDVAM42QphPSYHXZckYzZjEFAIAr0yZ8mYZXmokZ69sGcgFeKedVcu1enOEOgLLX2p3EJpOwRAKWTKeSnhBJIxhppLUG"
    "cQjQRzmvSwyarDqddlzXOR5cEWOc103uzuAd5PJmUHuxCMfgOh17hedFDnGRYZRgHYsT9/28hEgQmJNE516NZJEfXWcKtTvzCr5VTcygZGPxlEFO"
    "d6+5MsgHd1LGk1zy4HIwm4cepK/7meEO/nsEY34m0DvJ93bm54eT/o2k/wogCO7S5tBmHn+In0S454g/C6Ig8IX/Qc4jrNcivKdvV0CZ/2cEcgEo"
    "+tJkKwBjByB0EGl/682ecQeFLf4SKI743/4aoCAgn2PC6QBRDsd1JbZCrCv+2+iwE/BNbgEONmK9cfVUKp2UTvyH3cJftHLx5sUFnXPh51jueXEJ"
    "6BW/8vBeMgyFhaRjhelCgfWn8VMX1wFbEaT3olzFeoU2gA6AuxIrYCu9lxGeSjguWGUbK2+3cFLU/ZgZu9AG01WChruC3eUeSKVrMkMbIGpW6IYY"
    "9naCHM/bY4ZeYmX9GlYuQCAFCKQAgXiWEhBIAQIpQCAFCKS4wCAQSAECKUAgntkEBFKAQAoQSAEC8bwg4FtAtAqIVgHRPMEHEK0ColVAtAqI5gi+"
    "uMQgINoN8m+Q/xHkE+aqgYyTGLnVT3+PjxI7chF+InbLVXDDUE9v3JLrMeVWuR7T68uw1SmUA/pXGHh1V69u99UH3B/hOiP1MlNPM/jp1H7yVeTh"
    "y/f2ydfph68vcTH//MDg7uSufv/AE1JNDiNQKQwZOLYNSCeJthKBRhojMd0PKq0cDj4lwOeZO5vEnXIFn8XEMvuiJMYW0Sb4r2limFWpBJqd8FKI"
    "MesZWVYHlccVVM4Q9kaJJ3vEi0MMBpcXl4arRJGdC8yNAJAR8gZsbAEWm4fVEW8/iBMPCiVEnASGQnRYY4W/c37BYILCuqY0TOZErGsqxSD+W9cU"
    "jsGUkHnOJDHD3Q1YdJvdbiDChUElz1axKe5mzF3YZHd7crrNc2+eyyKRwWJYNLNasJuBbrsUngr7xrHdYtsQqAB9+v/29/iekNxU8T+C1e++suhG"
    "oiOQqAaN2eMPy9OCpnQE2gN5NlCSTlueUWfSlPa3QEOCenROEkDyIMKspB4HGcYeyFGchJxncFnpC8YPbgPJzRwKg/piP7iD/mElhmz2+6uBJs+e"
    "4rTf5KCnCPioxIuFeLE7fEyACFHIdi/7sQ6S2gcdx0lSe5HZrsFnD/cFAQsbYSFwIDDfYb9YCYo6EOFgGoVEGkWjyzd8q8dSitN/hEekjRgh9Ao0"
    "9i+CRkA8YI0CrFEcF3o2OwaBNQqwRgHW8LOBNUrzbQwCD3h+PLBGAdYowBoFWMPfAVjjRqu/MrT6KyFFp8GAOSnM0E/DOM8D/TowPht4upRya1HM"
    "y8kr/nxs5BHDQavk1tzHKkXJc7Fht7CUW8KtTqF8qfLY4Fa9HtsD7TowPxv49BVP76Ev7urpIzx9jsrdxl2+ak+InOd02OAAnLRDI/f8EBBkz0Hf"
    "XdwF+h3cHTz5Fa5+BZ83St5w8WBUTCNMG6apkNSYDL82EpbCKOsMigKiuGU5aF76GRVGpHSSa9AAhGAeN8MQNINcyYUaojF9Tz3trZBWnAR/LRb4"
    "DTGCOAzOcIYozHKMlYl7CD0lVi5ygYnxkNB5RnY18kXF80+VialCPNcJ5WaIIPAq83dbiMgHXgHb7MophuG0ZhBNTGiIgGjLMFmLnOMQLbBb9Txk"
    "vGxEMrJBNl9F3L68Lo4UayQoR7rxDGw5PB+4k408IuO3OYnZSWxKzIE4H4plqjt5yQpUaO+/OcoSyLBiv/F4D3RYIx2+xB9S6YObPOKvBE/ZIug9"
    "yVkO8JnzxFHOCFwf8dciNXNGgJpB6kbmcePCQiA4iAYLf0WZ5xAs44zdM/xrTPEU/rwmHbFKb2wwp0Hol+2f3EZ5mxCUyFWoTggO/vh6ILruyaOb"
    "9+uO48pyoeGIFYdww398Aj5f8HsT/OAEibWC5FsBYy9g6wW/NQFpL/jJCVbqFmQLC3wsgZMlzTWOe6hI1keusklzVzFXSHUWJEELkqIFv0LBz1Dg"
    "awmoeJP6EkKOr0FIgTUWWGOBNQYQO1wCjgFRFCAKr6UEoiiAXAWQqwByBRq9Mekvh0nvdL1vK12v2NNb7Pku9vMoVgNU7FcUu75lx80yPB6S2Fu5"
    "J3oZdNFNNG4NCuzWzwb2K/alBgcG33dd32jyPi83W/gZ6vXDFX7gxlHhFqajc6twa1B0noytSTF40cFji7v7Kus6EK+4ANxXQHiD3iusveL/q0Px"
    "5EYoxXZLsGUXm/Z6902UxwCSOVjy0ABmnjnII8DNPcf2WUMp+vW8SrFPaRdAfjqlJDTn2Ibtp6SA9qFqQ53CUbPhSrqmMajXgpUpbqUBlrOmQ902"
    "H0GXBmc6yJT2KzouEYMPfnSGaF7roiRECymXIyprAg63EOLkp0SVT3UGNCuEUD8USHgSDmcZ0/KKqCPK4w4WVxUHhSVEYwVYsJg1qMyooBNyl420"
    "ZQ1Eatdz1BsU5eYkhyHcYqIS8A6i3kGsiwv0uIo4F6r+RvmWQphbWOx2xO02RuiLC2Ux2S4D2zVe6SugOguUprp3MWJiy7VKCukV8H6mE2T5vXWS"
    "282LkmqQa8VJuOEPgyeQTk8vTb+qe+bHERxfwEI8ehlZxmsP5xZX+HiPl52QOmh3IPCG/5239ZJQZTZBC+72CI5WYrsGIq8nRH689Ugtde4WxeDg"
    "bT1rYESxlCCFdIHXXYHOGxMC1jk/NBJCxxWRV5K0nYRsYUBkkXzdaTo9IPh0ZrUxt7gE8BYG3JGNs4PwzUMeOz9YI/gxPJmmM61GI4+meCijemRj"
    "I1xHtQI8+5DIKxH8rARJJaJA0wgcCH5aAgdT8HiKuq8BNA03TZA1IuqeBxQTYgaC0lBBvaggd0Tw+At+hoK6VMHvQ/ADMWnTdYCnBl+OSIKgoFXw"
    "QxV4kYLfq3QwC4gx2HaB7JB2BJkX3K6QHdKOIKuK2wWyQ86TtPd1t8rDWq57NY7bNj5196wMfPYnadfHnHckaJh86UPML/oQnzVyAXoSoCcBehKg"
    "J5ne5gWjQE93y5e/dMuXO3/h7YfkL0D+hCRl4n+DsB0BQgOkartqSFUHBY4Z3lVDw9ooasQSG14qFHbIwG8bHMyNZhdr+4zFLaUYPPb9A68utd+j"
    "n9/7ekvKzyKXF/qxSpEfxveUn7tQKOenX6am2uWqjVYbqINbNbF/FQo6C+0TD4SOV/65NwRPSq/CRg84R/YnsYEjh13+sCsfg8JedOCUylMgipP3"
    "QCW2V7wEai06JZO7i97KKypfr8T8ZuyfiPkn/N4jtc+NhUP3Sp67k28rAZ02y6aeTjdp7Dux+mR4dAaJHTB9sd58RXF6pCwsJr4uB4NeNx9V9YuZ"
    "CZ24vEWZP8D58NwDtBJY19yD7HIQyQZKSC7MM53R0AH07nhXEtHF+1R0Q4ndYMiJgy5OK5cr/byTA8A3z8gaaA7de4D44JsHSefse4EGFtOzGrL1"
    "BBBleBAl+kAU59yF3keJtguTpL0hAU/WUHdu1hV5o1p+RG7xPAUQjognNHeqWhT8F09OKZ6wklAbadTljLer58iUyMsUf4YyzXs4zkzsqf787ZQC"
    "xGPkksW7WXFnwg+y4I6z5ZK56zkSB7C3b9dgvo/I4J1R1rVY0uUs+LlES+L/Re57MU/iYGKEMs22MwliMNfoOBf6dWe3G3NjO5E22htopC9EDkOP"
    "pIVdemef0UH28Iz1nafeiaqVDnA5YehG9Jy4eQEflxM+dmQ8gIAX8O4CulXIdcK1A9hUiVMdoeLjBvpMxDlOKNPOB7LvM7btangkOnB2xzsOIOyB"
    "9x2Y74EJH0hxHnBzBu5kQKkNYOuBr2Lg3ga+kYFvY6AMcyAqMXDPT3JAzpPsJ/nZqB+362MGQl6PvC7bXl9E0oBGAmgE4CGARgJoJN2PYNBRNgYB"
    "jQTQSACNxAUGAY0E0EgAjcSxNwb//rj/u9Pgz9sT4CPhvZAJZ2BnGgxbhn1WyS0cm3bKNHg0JwWO4ZTGXQh77ZgcLRR23NDWWLE388xhlxgjx1wM"
    "DnSeNzlQvzjwdKlxfn8/Q3m/ec/+on2r/ByfnrZvc+/aKR2nxF+3V3Z7u2432RsFsPMkbN6uBvA0QfkVudsrm72yVQrAZ4Br5dbeTXBdC8XbRzZ+"
    "7+6IR6U4hzuOd/y25nxCqjPCyEEyz8gJDGp5g9QWsd8glLMm3UAH4rxeYR6F5NPM5orMPaTUgjdGL6Uox1pM1TvIFiNBtkWCbPSY0uhKhe5VpIct"
    "+G8ADQkBSgRao5dXc4S3O4ytqGqaxITL81aV+RDKLIgSiQ1mexJtDlLBGseCBe6R7iqOYw9PssgUh8YWagmJo0VZOXO/+AiBNjPRd3rh2GRF2REY"
    "HZklhh2z/ZVEOdtkrjKY+mhI1YLdlVNUPqlDOBfdXY+s9TvTuY2lRXUzueHZRK37LozSgJeZrus0b4m/FpRvD6o3OwCuoHezNaIGnTsDYtZItqiR"
    "ittPnQNmFHuV+BvkbjtTbXdexWQtvhJR7qSJzdhuHDlPbHaGWZTsLCqhWsBzZD9E6yxEU5DKGmlGma2AKYt8BOdmMbtwqQR+h6C3lqjfmXewwG0F"
    "swrsGXwpsFswokBkHTxt8JaJFidw4gA2HMCD/YQHHfE5ymsnZDdOmMu2cc8D2RnDU4t9njy7xBNN/CFBuv9w6h85FMM+3XcybUq+y71ht/Gdn4H/"
    "xP6zGcd/4/Jf8/+K/xdnHrmXvdTkJTSU44vYEOhIgI4E6Ei86zagHNDRDR8TPv59Z/t+gdv9hXolBEysBgtStNTBEJXCcuNQPjFzzzS2oLLCThDl"
    "Lk5rWWpRuNdy9xiXwcy7O+yFxzzVaGDnaPmSY1Fgt15e9CMH/O7lclsU/lLl6ycFjuGUwnvE1d8SdSO9cHKrEYRf4Xe/gulKOLoIeJViY09Q2Rt4"
    "joSbYLbBcQN4OtsN9Ll53U5wZ483nmvwm2g3YH/GZHobAmM3Gyq8dk0bM4DHTrM452Ukx3rK783Ap3qKYWYXRg3JZCrCpI0cwWhNjy8frM1aTMAd"
    "rOFvgRKXo5z6BgPqjGX1qPfmKUdUS833qKD3jqrRfnUnkE7mCswIw3cHaruwaTJDdrGSaTIltl878A7mwGbCLE4Wx5X93JB3OgPaotx+96tFM1pk"
    "NVgCx6nt6/SMiCRid4PVCPVHoVm2MCjB8wJgqydwjChwKw5IVtTFReuoLKIDAQb2OfKtC6P3iYaCc8uwNwrf6ykbdbDcqJGJ3N0pZjwbTla5uzFZ"
    "1Z6VS5HdWuLKu/cUguIIA3Qoqvi9Mc3XUeS59cA8JQwkosx+VBqJAklQ9ugzVQJNdhKTlYm6wo+8a/1LYEl931WPGzzO+CWIl08Npuf0+DnYee5D"
    "jUyyEHSbFbSqFbD0AppemkNVTFpkq4Lfw3MieMIzZu8MqXcO6ME6esS9n/jGRb6xneLcHr32iLUziiswYiNPmKzgOvFyC7hwAhEqsKC8OT7bKDCg"
    "3vT/ygnVDR8bDufsCvgPe+qnNH9dc6TYfKz66yJtpbNpgLha8fx/uKZRE9BiqtX5XqVoUZ+GbIsoOr2IyKcqr+GlfBFefmurwHwLyQPfer7vXw2V"
    "/kKNvAgX1RCQwmM3VKQGftTUqypFC3++4TThGXbIXtSwNfMM37IXtcrRzq1kBHxwb1lcCq8UniV5rI58UZb74khVvsg27M2rvVHlxVxUDuxj2C08"
    "uV9eW3Ap4Wuz5U0BrTHyjDJ57O0CszeoBlAGnu7cKkSuG4gOR54JM1fCT1i8njAT9C/gp2+9ZX9PQ3QCzMc2YU2I99jbwLNOJ/Njo+AsYuU7zI78"
    "ZFCL4BMvfTmDNlQmt9UIa4vjvoNFwINVv50UIWiRGTVX4KrQbh2noNU9iK3ieaO7r9IItBdArzEMnf34EcNtJ3i3S6GQkjl8pYRMAF1RmR5F6YsZ"
    "nysSQDEQTGCJwqbDucPOcqbBIqZCZNdJ7jWv4QJd6e2dpqe+rgi2V8e02f4eNdDLAfCMJlbd0/pm9I4PirU4jC6TgCLyMntweEAGywndDBF3Ry7K"
    "zqpybkvZHchXorjKSqLFq2QLoqgz0rhodDNS8mu7il0I5ezJQ4p2sNn5dMGXil9wf8scUYd0I5Y16QHtWlRg7f/Hu0SsuQYxqIgzZzbnYrfPGjmc"
    "m/07l1E1xo4PL49CObxzoZGM2bzsSaqHpR0UA/4g2ULAxgoeXWmeBeKtaXvQffKB7jsA3/opdNxPQWMHbjsNMgPFO1nRM0z8u5oR8tUTcBuEbE7o"
    "acj55rjLWTTn4EyuEy8XpNvw/7r/p47SmtNz1f8r/rriCKxRKBvRRkw9+3IcrM8UNuxoISZzXqKnxxbCZh+vQ8GoPf0KIPu1LNf304Ha33pZ1keY"
    "9tfLYSSEWqayloGFaVZ8mo2fkwLH0JlEuNVya5ihHziFZ9gR04Sj5dg+y4/B/VWepzxmf5WHWhzquKRwsOSxbi/v6OUnRIArd3sJlewokIMntAgY"
    "CHjYKWpCQLxKUjgq3JjvCggdzk2iuEV0RyBWcstRF8BWI/5SPybGW4qhsAvhBZpLkvAaLDPyTL7hqYCRejgYTGUllgdk+2U1qObmL2mPsBkr+hjt"
    "NijDVZtEj5Mz+KkRspuenKfsHZR9gtBA8lwbM2JVoeJYo0S+XX/Ppo3TGShhW55BoFOuGEcC3kSrnizZPhwzLa7yVKKuBqRKFGWXqMk5PGKpsdJQ"
    "lKesQG3Vs+Im45RZRx9VKBLsX/GUxmgJWOZ7lhWrByYzBH14ZK4HHOmsw4gqjRZbkR2WnEw0wRHWQ7doh9MZAtRT4lw2ayyMHD4+b6AY8EOgVkcU"
    "j6ESLJ6cEQTVCESzM+s8/ClR1dIik66xvtyz52Z0G1ogpLKR0A5sChHMYvPISR52J5cuYJTKImughKCYEAhElqIhlQakMoFUxgmpOMXkSW79RDQd"
    "IJo6iSZgCLCoUdQRJRzwExiYPBNNE0jFU9QESEVOFNNOA3Ok4t+af2O4841RjlMosDtNRHDSWJY+mKnQ2W2oeMuhrJ0RstESfYdiayczyHmVpvIZ"
    "+vjiAiLiUUDE+YpLRPtgGgWmURyHYBCWUGAaBaZRPFiJwV8scPlrKc746evx/tVWdwk4ESsfFuWCh3v9w5orHHLlQ1/+cHKVw3ZdAxH0+OTyh5VC"
    "uP7hHt2rIzaOruuKicJ1Es16z/4C2SjhjSGNDWpKbjmMUW5NbtVEMIV7gCGAMI1wBbua0IT01d6rxB31sutcVXPcITa7YpBDDJqcg2KD5cRr1xKg"
    "ZGEXaw+iAuRp7bKOazFv1PEOgoQRjTbQTFc91zvcIdc71fPES8TDYgXJg+1lZmQCdaamI+UI/aGLpz9JxLmC/pCofwXzESn2i+GsGfRHBLGQ0XSQ"
    "6lCmMAlhQI2AWsCA4qlYTnCMU4b8EesA4p7FEUCLWBXW2VNCoeKMxmIifGWEqkWEKrKSsprSm3k4e5H9Kb1I0U3iimmPJPGDxIWeR2NLA0dETKuQ"
    "vdh2vyOcarcI+/ru7TudyTjevFshIr2Be3dnQscAKypbs8/MiDQnZfXqjDQmX9gkm8OU911ims2jUZYtWH5QsDChoML3Gj8qQUYsGHdBFMm7nQhM"
    "fH2qCAWkoYkvMPGex15OGUjHiZI4WIfplZaATt2poRF56RWGfjDn3KNICPMNfHsI+Lw08eAAIvWwM/WwsEJCg/5aTjYUlsYc7PXZrr0+leUyr4sy"
    "5Yurr4ibYDen36o1pznZy/8OU+lY4Rdr/bqwQ3Ycy/pigd9uL8B6v77KL7awwG+nwEK+CMAunlJy19f63YsAQ9jL2pMDtYJnDPY4+0iqh+1m5ArE"
    "mroa/f6HZ49KVN1UzxRtUSG/PJuyUxlmyU/oQQkauHgqJ3yiDDd/Z1f1XCsYhMygwLZT5DMIyxY/9RrwHnYuDPNCkUw2GLVH1n/eI1pEDY81SwS8"
    "P3sU9WuPIr7/b/CBjOcvV7SGQAtWTBHU4P9k70rT3MaZ3oWcfrgvh/nuf41viEKBlKPOOJNk0m+mf7hMUfIm0SJYC7CGxCFk/fCxCtFquHyrhi60"
    "qkHjivE7vO8YzkUGoxh78YpL9KLYunAqTN/pMueoc7ksko8mSr9CpyFaVCKR0q1ZVvIgVRtEg4vlHUcbcLYSP6MNdY+19LgZcJkPI4KxGFB/bNbb"
    "Tm94viQ8WBVWJftBxkDbgljLF34/yl6k0I/A0tHGjY0BWy5YziKwdASW/pddqxpkJsLeZbIE2PNVhV2K61JdT84vUaSyXg7ldRdcLxqsU601lMcz"
    "4HOy3fm29XWzkoSn7meTAKibgySxlBC4qVkaUCP/STZIl5W15InrSXlJf02je2SVhxv4OB+Ye/GcL/cyAKtLPk0jCcfguZrKl/HMaxPRfAsGj94Z"
    "VS/eux4f4gamQdTWL25rrLSm1koiQiZRkVmbZdCBU9aIKclbNvzWI/o4zEhvXzfAlK4jsj4NnX1nahw6zC9nYaI5IIrNgokpclGRRC4JBpPgkhUb"
    "OLH3egNzCiZLXzumvfFw03zU+M3IZ0CUsNMfG48Ro5PEG1EmdfYkzUr+xu3nRTLm3z9QNERG4+Q+s5uxNse6sgNEkdVbHTgfJJLgrSnearhpg4Mc"
    "I27taGtHXTtqlDni7oPLm/7G2l+btKja7XXhWAVjvmL2pHthmyVJNlY4w32M21636PhghBuJjnXPUhGxQMT+VvL9gk4Lk9k6aPDGUjlXnZybmM2R"
    "fGePTBBUlV9nLs33BsYHvoNwMLSVN8wfuAZ+HGqhr2gTZoWr8YKwNkNXK2o0odIaA6xylI1jBHjZMxiAgvkQBslv6T4Yujk0MnEl88gHW5nbfYE4"
    "Zei+0HnxDaDzuq81GMK7yLYzsIIoGx+Vi2BLVLGHObwrsi2LBJ2WA4GId9xf7lcZNf/ty60rHdcvSdCpQvn7+nEZuqcoU1pXvkACtXorg6YK2gJI"
    "VIjel7x+Pq/+vPrTNbBU35KuctdVdrKnZJ4TQFLkRmemkLQ3KkTUdVEsEaXZvzuQoqwoHePLWv98WX/bL+vS+/UGZqjLZAenhhpsxdN4nS0tw67x"
    "IOBE9uw9YSrSfz/29YWebdMFnX7JzABcQ6EMozq732b1N/COZbXWA4B8vbKjgi3uy5u17G3MMMnm14iW5WDgsFhksDAZCisOhNW42Bia1wuT1pPd"
    "t/O+vH1d2fbwCw2T9Xde2bV2jadN+H4nt/wcOHbppWqa0N+/X79KZ/WxLnC5Xtvuesbzem1xSbtahautvoZAx6Vudxe4KoVokC95yEmVLbUrm0vU"
    "st2wrutWwpBYzwo37vqfW1VCxlqWF3g8Lle5nVeZf+z97242d59/bKj8YMY2D2Uj3L8XWwPx5Ee8xNcp+f3rPPX3HbqyVX/d8fSPXX3rFR1Xe9BZ"
    "29HVX7jaxcLYFlkEKoLvaliMPzK3EeH98z+dSJgz5TYoL13yeu3bO1Z4FMFRm8qLQ7hOdG9l8gV38ncu/KsEG78RpP/Dy9905ZP+z0Om8aKP9U5j"
    "7RyY79axZyH9d42BZvEPv68HuS4nvZYAZ1hBrimirfcz19Hl5v5dA+FdkzQkpqO7gNWeIbl3JvP5kW8EPz4e5tfjYURddwwD8P5HmfUoPzIe4nU8"
    "ZCv+Mhoq5DYXyzHuujFYDO9HxkN/zxSNjL0CCMD8783+6VJmjZLjDzciYMsvGRe4KeBmMTUkcDuFkBgcaOnnjw6L+ibLO3cB32FZ7pNqHlXxy587"
    "RNo5TjjHNHkIcMbvB0p8Gih/jYjPkdKWM9m8rCH/hoGCuSX+uwMlCY6+M1LS50j5HCkvjZTyOVI+R8pLI6V9jpTPkfLKSMnPgPZzpHyOlPuR0j9H"
    "yudI+fZISTZSXvOifbL+/2NGg8e/SrcFi53fo8IbPNBiRfvpam7643f2f+/7qz/dmLtjX92RZT7yjn1z2nyWXkW26+PJHDmu4utbeNMr4CluW8QK"
    "1JjPw7J6p1dlRX2WImeU7npm3liwasJNYd6ZIAttTooFeX06grO4l5KvpjI7hHqdm+JzFyaGq9jA1gnLLJtilrXrerKAyjkHWKBdxZqejwpvVytI"
    "FHMPlvWWlJxdrpVVhQUAye7/QbpULvFqebUqfHkY7xPS+9jfmXebWFrnjKIuGOX9/SLjas+Iwz+MadT7ndQ+sSwv8ZEp9ZolLGXlehkle5tPqpBT"
    "qrB/nIJT4dCErarza+DGJz9+FDV+Yq4MzTh5TdkC1ynoqiYp9Ll3kL2KfA9JBPtVYxw5yM+RH5uyXsyG/3b5VLZibePHMQZGpHxmpHxmTGYZE1PG"
    "JJMxY2Tc/XO1Qm/sxR32k2T855KMfyqZ/n4lU2dnhIky2Mwye2++2ZH+hR13H373dd/9HXc7nn75Tf/fdMev3+Df637lC774M39W/w+crm02LArn"
    "5EHex0pEZIXghn6SwNCU5FGU2einiGEnSAcRcCdfxVqiFFsSZVuS5cIF4huimiYzBWgm1ZPaWxGWcUZAVBbSNBHQNNWBbwabKaAyRVuVWBaCVFeS"
    "bHaWMJY3p10nAXthfj/SfKgDlGSq5FOrJeu6TFOSmmoSyXtjKi9lhiZJQJOKBrKllEDJKTAbvFidSpdgaBObPFRXM8sMoPPULUWUqQhlWCa5805Q"
    "AKqo1jRJnbVIohVsV85nH22J7kwV2ZKOp2j6PdsFke1iMe7OlGTkk1NBqp10XmTyj2ohSwIZUpB89ezVzTOVyMwQ+FzI0DAOlobI2mHwkTy2PqlX"
    "2ERCzq1DCkJWwM2tQ7oT4DfV6DO0NHg5wVllOXUB8NGI7R0+dj4Ky8UmK0LLoaG0WUqTI8Zw0kTEt00d4eRX0TL4sFklbxrFcbEpNJqoTndN7NM/"
    "v8sU3Qiiim+H7gZegUuO/XldFTnp1vCMV98cWhDtVZEnTHIZFK6rok5trPTmpRNoUQs50aDquhyFFW7AVcdl0KTKKk0T9dTQ8maedw3SuoRbEP1i"
    "hdV/gUnhcynwn10KCOqCiMkMeJmGWk1mXE2XmVejQ0DcENnYB1hXOndu3vN83SeCzMOk68FFZu8oV5OvO+rf73j3re4+/Ok7P33d/TvufuD1PdN5"
    "sp7O03ECvz6vOt3eu6/TvBz47lXbO8blXY9R8DQA7kbG05C5lvhSqrtx3uKUNaQdmIRTm+igqiBqPQW6T/WXPc8UTTZTcDQJhLprjbNLlxutCoRu"
    "HqIhUsQs1NlEN1QEOAv1lIoBzkGmdyJMZ1EluGxX5c8qM4kmIbkUjZdjCE1OUa5GmSr4OFhgeCJHoMRAhXqaqSL8RJJWJLZGq0zpJywkOX8kYypx"
    "4LiCwc4C/vWRlgTZrXCtW2q80bCito1M/lUMaGgVcaEVEftnljyRDiWK4t9JX0ENsL6GscGS9r+cdAFW/7RyI5eTfw3kdPwzrNJ2w9C1bz7BUMg7"
    "EIaKvu/hVKiWlu+kIfkgDyl8JD67XhJKzg7IabWYBjczWe8zoWVkuxNanvByiD617ApyYckqk9jiOrHfwMhIujKaJkd6OdeO5DGLgoz1pJflejKR"
    "940+9M4WfejbFGO+Nfd5PEw6gSK95E2u8gtpH80TU38VPalT+gXzajcZr9AiX0WUuYeHL1bAfqqvf8LS12Hphw+DjnWDNK0ZtLpaRWbv3TvydUe9"
    "vqLdvKJcP6PrZVWbQ2YfAgUcPvYBWxcn+r5DBFytfQT6ikySwWZVa78WfU2tLPO0o9zsaN+94+4z9tvvr5uvb+C/HjshHmSItmlz9230Wq99T0hV"
    "fU+IfiPSjQCfMOO19uJp3uHM0s/oLKeSeOOGrIyw0u9YhPE6Y6j0MVbBuyEfQbk6FQclpOlFbAp3DrkNy9VtCCjXSI52ugi7qPEz67rpDmys8Kb/"
    "DxKaQ7Ats+4fZWYgqyFiS8RpT2ANLDb04XXR6kf56yqrignMtrp7lplCYkUS70EqmxfUtcXeSUfXhLWiRDe7NDgTW4RokZy1fKvItw9WEVspxEma"
    "/mbVVAd6bPY7uqSY3CFJgls/B0Foz52JRvvqdG8u9OoSrY2UPY7sOium62MrYp7i604NGxDTNsH1cMSz8634uuVWRcaoA2hjzXmYDzL8QcdhI7rr"
    "pASi3HoUoIvyBtabLIgs6rm9lipMgDD+eXn+TrK9KaA2Dmp9T2xI16VVvvHeOcEBiN/W9felVeffzrngzT8XUQ8fs+kpoR4djvSrnpJRQOH2RW48"
    "u0vAhQnWYqfCNbY83C/gHXfVTtw8SJFrZLq4fxhdLkgQIyq3NnVuhH3myjH89yrzwYeXhfxFquJ/DnX9Z9j9Y4XdL4LZyWNFoPKeWrJDPJtKOLZv"
    "yEAiJ1/3dm3itUXHtRd3PL3V/ox2/fCud9E3dq3v8+CtCy5i+wuvPfbZ790no6ilRpUpeilazblwbe8+GH1Dh+yDh5kL0tyIdAPPeIWg8YrSBb6t"
    "7249gU2sGNJ1OZA5h28VpMQt6AJ0qGFOGfSB5r1qb1ffesee1apqRZkkA0QLPynelA/r6ULQQ6YLPG8E3dRK/3dVZQrMT6QuYRLazRJpKhK1rpp2"
    "4fwoDItRsDOLajWdwivTsrSDEvmGEvk6yafKEfwG03+SwBOFDsxMC2pXBrXXT3AN+B3A7iyPpxB8ZrCaLsdOc6rBw7MYZIY8i/UBiR0zWwD09CJm"
    "8YOGq8ewEGvmwzuYQZdEsNos5Xy7CBP3ZnttkcsRTDzJ6vrxaWaoJDXp5azm/mxkAgA0zPbbEn8b0Sl/vvteM09Ot4T5KfHQxnwA6sdHriCg34CE"
    "h5OaOTBfoekyFlu5UNLcMiGijYh5+sS6JV+4zCK94p6zkQzsxaunztEiqZmT8HY7vKMepHda5Y2hqXBy8K8OekvT4TGtxNU7R7QdwXvzmhp1Jkkf"
    "lPtpQfjAR4WXlDmc9ZK/2Ymi6RbNSsBscnxGRdIH4+ckoM6Sok9antYzJL6xM32ZQf9fz/ityvPdse1u61FP2J0WZNiioS4dGg+65yAdKlejytB4"
    "iLADNNAZNsEOUEIXUUJHtjOsqUFk2AGqaKONnmjnQ88qScTe25tU2m5ppuvh7Qo7RDltdzxbkVgStql/WNaB2yFyapM7NWU0tyaDOiSDagTWbpNU"
    "tgaPmYcdoLpOsAW2uR6XegYULwJsMvWL22XBq3xKf7rY/P/IquIzA+BfW5UIvVcIpK/5oXa10AeV9KTN7H1luMMmqmtB37L6Stfm0CZ475o2uw5O"
    "arWbHUU72s0r9ls1fcbesYUk9rvM61erX/0W29m9K11/9ryej3rZu08jvmJeB0PNwlow0LpYx+WkVvbNA+QPAf+mVcJ1ufG4rHj2AggrGSTqTW/t"
    "TVMkrWp1bW55+iyD1QK805DteFCeYV6d3l3mzjn+5APfvnxz1H9dNURNyakZPFPwg8FJz2lN8nRly1odEgkLQttJmgZVMkRdGBscn1PuYmC1SXg9"
    "zWx+/CAl1SC1UQeFjOgPFlWeKmNVeDoJVCf6gsHwWQxUD8XnG5lkmYm5oTRVU01bLJqz1oHxwh0WY6ePtwk7bwFWkJMCiw9S9wcP8AOCGLF/N0Q/"
    "JFLiaaU78zTZL8Jvy8aUCe41S3btby63VuwMbcQcJWLWzAWfpy1jOl31zdz3nTkZVDRBONiTOoJFjD0NuVkK4pT+eGSCczTP6KDUCdFxpae1WqJl"
    "kEKZ8/Sa0/kEzA6MXbjYs1pdWTU8vKgKcQKA5sEM13YpmLKM1mdwHAmOG1MJXHk1WcKAeZ0vHudkfuYmZ3NmWrmJlFmwJipi42VzAHHbp0yZvS4n"
    "cmOmeDb4O7WQnVzDsrQ4SvCrQHo1S3rV4W8B5J2AuekAuF2yZpGwNRywNQKGhgN6jgNcdkDDckBDg4AZtkIXJR5SrQm2HWJo6WGK9y7hCogMjbNl"
    "B6TS0sPEz5btEng18TTzAViqk51Ls3ZKTRHPcqCutsHakeMrOx8mvuYCsoPv9rz3azpJA7ivkgp+ND3VHxe+/2B5G79U296yKQCiM0B0BojOANEG"
    "nFFSThANNzlWGYZ0scooWGUUrDIKVhlWF5/MYifWAAV43tAxVhkFq4yC3/aL6urfT3JICztQtH2g1AB35iGDPmhfJ7WqWn89OgoVoo6AwiR2dO31"
    "RkesseqIbdBX9Kr9evRlvbZfdxTt2K+4e6v9GfvD5/Vbtetvubx05Jsfmvyw+t5n4VQk/YDVaoi4rr0N02BXC1B3HNNjBSBGayPl7JuGpd+D8Bsa"
    "F29kyIBhJ0DxhsdwqW9kPNWCh/wrh3t4w38Mfyvco0a/IM1sDqMdbN2B1XbNT23Sl8vSv8yClpUkxExHaExWQ2YpoAyzSLuqkzrdhckAZZEITpZv"
    "tlLXvps3En7JwfxP5hUMeWR3hmcQguxyxlb6Q5lDUK6ZA1l+2CncWAUe+wkoi+V1xkPSzk2S43XjxknhHnyrbBkQlTIa0fNYTeaOHuhAh3QVZMyH"
    "kzUbAnfdWzK2H5Cx2LlPNNRP7wKKnQZXEO49ulGD5PAm3ahd4XfTa3tz7gKOHK/c2ayhO4dh8OH5Cu5rvctEbU+ZqO2xpWy9+An0qA/j0p4sdEpH"
    "1unhQ/UqpqjipXwmHyAhIRsoDPKTdgLhZqusqjQeFgx5UsHQKmsHNpr0mBuhYLGUBhMBbAzuRwXxAVir6W/gNMpPar7R6bJ4BIqAc/R4ZgC/Qq9l"
    "kI+yH/5Ek9SDr7DDM9uRUdvxDh1Qs+NzCfkc7M0D2k0BNiukgi+yA3D29c7Qyx32lExab9hTsadFEQ6w98UQ4Rd71y+GFfFU7SmZzu60p25PzZ6K"
    "PfGQQJXdYRECDOh2iwVjeBEM/lOVqP8sYPyvJb7+SD3WB+ARInTMCwy4gaYOImC4NbtWl3WBvh+CTE0Gfa7EYzuLdwWIteCl8TwsIE2t+RFRh6Kr"
    "+ov2y62vfHNHf3HH9TPe/RH5+iN8otrfdX9Ak8EmNM4kU8OttLx8aXn00nL1uUnC500gvQuaC4L7wzBpFibNl00DoVWtvRkdhuJPg7GAoY7lxHSN"
    "+YiaEhSToCx/eSQL0mCL58hmzwZA5oElMjSlRQzzcrprFN7TQ6uial5t16TYTB8U1VfnWRlBJOklS9FAZGL4H8UOrEdKDCgzdXWqYH0wTZVSdy7d"
    "OcwjN1lbjopyIrCpOP5k9L6bKRL2RFA9M7wObyNj9kk6n0EJppOR+mJwcqekJuWRAhxSfcOqzBmar8oUraTrj/adoT6aGItHGX2zDIYs36vX60fL"
    "4fX6f2iddqsTmUwMToLo0ZzBgRUozTxbkfAelyeZL6wysj7evLy6mmM6EEbR6dblZXOsyCzNwdcOGxHzzJDm3iBWBy/KYeC+qhp8g034x+OlLL8x"
    "e7YScWa251F+n9keX6HOemTCGvqE9hKj9f5cKaYcGaRXyfyue0+qWvLw/C4/IrosrDIipkykqYhvLknN5VU2vomYLREUP7OYZ9MSZ+0idCaLFmDL"
    "CWxpqDLCCdkPseUCJ6RF2QvcjxOoMgJVWnQ8HKgyK3o9GG/OcjM6nqxAkuY2jMCQUU7CTjuAHitwY77gxmBIMR9IURAxHviv2AuKHZkNG2Z7ebJD"
    "TFmgG3EidKF9TDedzqjkkd3KKuIPMlGcZ1nRladkYldc57LJ8vrvgWh8EYj+GjHTx/8QTP2s0jrA6gdJuhV8rKg2gPE7alm31xplVhcIT9DCSn+o"
    "hdvvglql6BC0kHk1tVfHoS+7v8B24tj1nrnpVZFH4NBc1e/dTd3Du+Y7n3HzVkNHoYW9SXub+qBeOryVPZ0srSPSbsGsFwhvp3PDUPUTPo1X5PkE"
    "RNcsNxyHLqC34BrYN4H41pYYmzbWU03UEMwT1NsAD6HwBWERGUcAvT08AXhDPqdssdu+T/A2sSW7pXaVr3u9+rQKpkvxUrXIczWaXvcRAtp0uQe7"
    "ao8mEdGaVlZRzQJ1UQXg7gpshrUq/XLDfHVRDsDMWPAawF6c3ZmDCX8g0B7DxdPKjpCtZjVAjBRHsgsxrbLdoLjAKil4M5F4Wgy1Zvo/o/3ewmxW"
    "gF3kulZzpTqvZbDzR4lOy8erBqj3rFXkyYuCVF4ZnVWOw+CoMxg0Sy/IAmZdm001bVGJhJvpwEWGGVEOgm3uKEwHkVLgUsQ1oyPRW3iYGnB4mIa0"
    "D+ui0LKFmyOJkwrRWlZ42UmQ7LmiZsnqlOYlcpxViFRUjRTJL8TU5nTmN+MVEMiMcLV6XRBoklj5Y/mXeAtV+Bg4q6rYwTmv+NRamA5p4KwCnHWA"
    "s6bYMCClXH6WnGhJiDupcDL1z+wELAuK8rqDrwKWZcViDYxPA13TfXbNkFg73HPVnoqDrmmgi09BaGoQulb7r6crX0VlBi/p04qKHCMXf9w7zqyV"
    "bsdN8ScZeew9zEovwqxfrPsNi51owpcT4cuJzXqw82fnWH5Wyv/GFENhpBlxh8rLvZOXZyevyGtejh43SKEBJcfUIcv0dbPryEBv2oRZL+vxuhcG"
    "YZT1Lj35ph28Nhteq1cV9ffrq9beVrUDnHXoQ8CmqK96X12vbUnHrVZdH1abWlMtQMWkFgwQHiAYwOLQ5saJjs/MXJFWu24KdwmFLQdXhKtrIaAk"
    "5sqy4E9dLaMVUpUNinfmkcZH1BOvBU4eZEUINpcLn2W2KXQeTg9LI0pWslDF+ZFV8TIJfYr5uKpqWpBq169B0U6nFvxZLE7JDCHmN6e4QYpVMw9T"
    "FGvNvPLSdLmtJltMiCtMpoueZWfOKjjEmhW7TH7QuioGbhCHDUp+I7gJdMQV81MF804B0XmOm9eCFMtDnKz6AVfntLqPRirxYsHnxkV3MAiSiDmq"
    "ZXllcTRNuaOC5nRndzF3hNwwSKMaFvPzlDDL8H/rQkyFb48ZnmjGBVQXtjPlU6/3Kg/3SRlk7h7Xh0/KnMtaiTys4iSTdXyIgXydwo7IZxfvzgCS"
    "8QrsTjbvZGhrs8lnOpuQ5hmzfWucJLA47Tpmwy4D2KWqUtlOJ85YsdIMuHyQ5bgRTEPQMgHBVCCYDgTTjqBlAoKpQDDtQDAd2CWoCMKCzVfH0jhc"
    "SulhUcKNXeg/mkfcUf4jBg6zoZaourQm7oWmGG5n+HbDEqKPrkrwJo6eIX6tKvhdRcpwX3MRX5To+Bc1W34FTvlotRM/vSL7N5ZGEF2w/GythdJy"
    "Xaeu1rpzxNWK6/4Rp1rIy8UmDlmvjc4+G7BzcCv6Rlj7Q9MmeCTWR4X1FqFoc+i4aC/Ly/VA+AOog/K5KdMd/hgkajLZoc7QEckBkqGXegU+WXDF"
    "QQ4ATXPCXcMuG51MRx3mvmoy+cAfcf3WC2ZYpohasomXpqsc2NL5p1wlKpa2FCzVMWdVQZSDBnuK74ILTveYVJXcdVXbdSbsk+RlrsmTc6mDBWQK"
    "dYk/Z4sceaLUZHAJpYrdPCHVHBmWAc8sKGCCTHRQzP9RxYbSrIjV2FCY51QZPUOeN1OcIpP917LUXB+IxjGnKZFXOnkQzyiq193dfhbQEAZEtKBg"
    "oBxIV5yqmNM9cXE+DXtN5rHlt64lfpCbw6d0Urzt6FRVUUW+eji66i48a7zaJLsVXPBB84ADCz4Zfd+gK64+NslLp6PDiFucNdocHY0iJOHhbNHw"
    "QiF/fhxhKRcAaSRk8QLR7c7IlqyFb4wyjpiNVwTYibwllgRVaKdSlcxvgZgduLkjMu4iaoSv3otKH4YhACvjjPBeZJVretpS+yphKR0IwJKUgvLV"
    "PahUlZhk1wG/Yk/98/j7OJ0zojTxJHohB3MlXyapMrNYMoPqYqJYlcKVoP2dLKMX5Ux+kzzby1O95pixht9Yd/S+7vJtjcIe3WCzgTxyMILaIht1"
    "HV/XVkVUFUcV7ysY2h56rb5RILuzjipdpj7dIhNdjax4KkRv1XLAWHxsV6xYpkDRjdHzA3DP4QJqFyJ13RMrlzm8HWb6erlYctflEmJbmIOIvzyc"
    "rdOYOb18zgniCyPQJ9pv/Ftn5Do686bxL3X4LDv+1lYC/t6gq68Nut+oDPjNocfhZoVBEfz36zwAXcx1hiaoqkCIj6TQNYQGKorW5mhqYWhCt2n1"
    "9SFTNXrXI8us7nV8w+CdT0KCjUvFaauFqNDFNC4Cy3FGwKaYiz4Yy4H57outeytnu2khCZS2RdIudMsSTswpQZoIM0nGHmX58cWGWTyGWnpym/tw"
    "K5xBMl3kBqWsEmty9ujH7GEVVSYdle9H2IsE85EKlBgzdv1txWBeSvgAI3yAET7ACPgfAeUjcPlPj3praOU1YeYps9I8Epga0GpqraK0CB0GtIoM"
    "xiWyQ5JaMPk6ONGaGrVHJWdjSkx3hOLgrpHDeVq2k6fn8M7lmU2IfKCikgqVftMqR1wLhHSN2Iz3q75HUn24ybxzzWMonXctz9YeGko7R8aiLDZ8"
    "Aov1zB8R31351lfvUo8PcavSwGkIK61f3NYQauuv09YIqOvi17Wjdm2u2zcYk9dNvRTftNG3HtjKbmwEQkguawTWp+w5D6Yh1TnZSiAx/jHNW1aY"
    "FYeCCuTCRYPWlTwtHCyR3sFqVRBRk1vXYJl7sMyHm/H4YsVUFk22URNwI0qWHqmERRstkRwogeWe5rU6tev++kb3A+VFuuLfOVA0OIZnic0iA3S+"
    "LiR2DgB1JJHhPKxD+trbm1prRCFoiaFW1VoDavWf7KPOMN8FbrM5q8hTaKxJ+c15PlFKEs3tOlhEM9/iFe5Q3sYoNJOt9Lzs90tExA8hQZuIpt8+"
    "6uPq7nS68UGgA1znP4SDoKKml6W77w2AD3ynkMRxcCL0uGLNEDyOYPnJ6hsy69iAMmcnAgpg3MSAwRhaw2ROtcC43i6XncjX9auyAqHTlilTIMTr"
    "yJOW/yiZD7bobwK4g6VPiav8rWa8su2wpoIz1SYMXPb13w8H5nVu0sr/fuElH+QRNUEiLKvDO2W68VV+yn/7em816+wqnqB0SpK1Rgs4CrNh9Zbp"
    "XSf1wYA0H9h+bWa8FRSy4+V+r1RZCxhlAweeIZMs/wNpz4U5vucfu5BSt1rqciQaSJahPPYV3iLTmUrT64bgl7kLJpjv4pQVAFnBmxNcBf6nF8X/"
    "O4vi/kH/z/v6IlskU9TALsrUZXSdrbquZ40SMa8sP2uRDVM0h3p5lJj5lcjj1CaPJKBtlnXtVA7ljQJuRsKMsw3Qh3pF4j2G4YxGLtnE3f7vRox8"
    "m3r9S+//tTvMO6d1A32Fd+3GZOe/Fi/3V/dVGqmPdHXxX9wXFnL0XUYXtvj1tBau87rGHdoXBa1vX14nqUP+GheLzljImRkwrViRpxUlrPWkI7Qk"
    "wfn+7cvbr4Lz20RN3mgFR3K+bPSlIu5M713ij/kHvk7I717n5v9bXNmKstGkC4rrO/WnXVtd/160hlr1hatdxAbihbf1jVXORpYDXNQs/W/oH53I"
    "cDPNsQ4I9solfzI4buriFxnc4NuG8eaZNpdUfYc4Or7KoPH7ofh3Xv51SGu68rjWuHE3/bNBQrN2jLU5xEvzQ2MgMTrDuzpreEy8KFvQJBuPPOrH"
    "rQr9gsy+dyCgLGJ93GE4QrJmhC5sn4jp3pnK50e+E/ySATH8umMArK6Bzemt+Tcz/AsDomlAYB4YnAfWP9c4DJrF2KJW6vMnDogkE7mXBzfdNxLg"
    "4O2QSJfC6lU+/PGGBGz5FQMjamQ0HxRz9c11z5jLgR9+8ehoSvCazNTK5j7+mfeM9OI4Aai8BxEpPo2TvwbE50D5Dw6UPevcZ26n9DxQPu8onwPl"
    "bqCUz4HyOVBeGSjtc6B8DpQXBkp+xrKfA+VzoNwOlP45UD4HyvsDBfeRNU5e85990vN/ioZt0bC4MoqikcybyVfzkXaUb+4o19eWf2tH/YEd5ft3"
    "XDSyqG1Zz3xz1FNtifItcEmGpCyaJKdTIs1me7hEeb9SInl2O8XKC1PXWZKflLrepYbpnJVkMw/MnUXCF9LQSWCTyGdzMuC4/A9purLocoqqpiIj"
    "XdSu9YRcUu10Me/sKu/K9H3EuocFQbNEhAJZHSl0exRWKUPbU32pE5aUsF2kZhCplM6s7Sp2CXCJeR7vpiQNzFwJD2PhQFmIV6CyOC8yI38wK98T"
    "4yqT4wqL9iLloAbTeuORCZMPmgJkgxw5mQonPyzpAHMxKQy8ANDZ8RtThJ2YylOsjDl/nV7b7qwOyKRIHSSsWvsmcz+dFuGUdJ0ktApM7SNjAkmu"
    "Iln3kQpCndckhaomhaoimap8N0u+mDT/EarK/wwayk9RoE/U8TXqMP5HTwPO2khfdaeriddD8zd35OuOfDXp5+149zO+6+t+1453T8lv3fETf+AP"
    "n5Kb/r8Za/Fq/nqA0OG560kuaaj4rZDeaJf8EW55WTzlxZ2dlGYLI1ZWANIAVQ3xfweZJGZ8VxbHOpf0gU3EOF1m3nDiVKIlEt4MgaKsOrUgZvEn"
    "KDSYQXZKpkbCHsCbbK0qiafMlNGqrEJUWlLxqVL2qb05c+gCHMbFBUpRmsF6zWmJp4nKUEhfg/hntEynvkxjzhPILJKVNWRx2lcWzQBFUVa0kzui"
    "Km8GZFkLHFnWY7d6UvoJXGlqUnQJ/BngTJ2WCJ8lG5BUlVqkIoDM6CYyiy6Z180Rm5irgUx6Cg0k6r+imqtYjm1koi2VVp0wA4UazcL6U6oEkaRk"
    "yAcZ4jM9SswaH4XP8/ibrD8CCpIflCJ7RGVtJpJOuHRbO4hQy2NLnTbVflu9UCCeHXxU4tpADFuZ4p+ZCYoEWab9LpzqxSFO09+JWTtxayZmHcSk"
    "mfKnCVjViFUjseskXp3PhBdR6LOJ6B94dS7MWWXiVS61yETRhFz4v7hsS6IOKTKRpBpcu1UZX8DxjrJZQ4oWcOlctrGceN9lskxQa0qJamgVN7h2"
    "42LNafUosxxY6krTtGxrWqJVUXI18VxkmaC6WLBbpDvM/mJFGFU1kXL2p3NCZLhps8kcmWQROuCmzcXa2Ak3ra1I4KbNOEEZJ+hTKyn8gFZSwQmy"
    "xQlOUMEJKjhBBSfI3hsnqOAEFZygghNkCxqcoIITVGYTQDauqHo1Wa0mg82izX41Va1xNU0tS8Nmw45FV5TxQ0HQnmTi9VD0ZbWuXfnyKmttHfis"
    "Hfnn7Xj6jG9+qeu7vfvr9o5xedXlLD2dvefTejnb1xeZubk8x467C/rulRa1/jk2nhyIVaKFkdOM0SvYDDM1m1SxUUxRchbyYXHmqIKmU2TVVbNE"
    "l2ZNpKJ3NQSaxLHoYjZ00HXphgbRJRQ53gZrEelzmyTs30AT5F4LMjjGbFKCipKDyhIZraymBm1IMADpSfPAk+nN+cSAXwBgCCDbQoyum3QixkGw"
    "SH2lesWJTcCwERiSMKVToBRSTYCDBIFd+K8RBFJyqomArVIyFICP3LOgUytSMx2mRVXXObXcX9R2hDcnYCMV22QO6ElUm0nKAsFTalZVsrWAMYSt"
    "v/oaQnNGTcKE3yeI6WXm6+5nIhEbenqtsBf8WbawwUxw3zw25ITGhhSfHHKa67TyMQgx55PrNLGC7NlNOgQzt0t00P3pnPyRZCheaVoJJQfL3BPg"
    "o0PHKY9mIoiMtoIMAoz5KiYar/jRKeCKVpoEjFEIsZPYh6ZKwDcJHHqJL0nohhz74frHbhRfOJegzmF2OvG3+O8U/EsSLHX3++ZhJcPZNOIT49uj"
    "v33cwb8Xa3Q/1ds/0eaBNunw/FhuTzB3mZ7Nlrcp2qzaBGNTvu7I7+3Yr7h7q/0Z7frhWZv4VkOtqtaUGTp4+L03srF7kkz0F36lNX45tsjk67F3"
    "quVFfe1mR5Op373j7jPq9Vtp7wHvrgBso7WNxzb22lg9yWSZtQkeOJjKh/UchdlZWC2dWjeEaUO39KYbeabQC8XawwnOEGUlJEvCZVNOwWa8M+YP"
    "pCtwKAxa6AAE99Gm0QeXCDAYCPUp6t6oEkn4NUnESiGl7cQb9NolVaMSb3XyS4C8CCiLau+VdHPUWtqS75lJPMHq3or0l6JUOxvJcWiGcFSWhOYQ"
    "hIICfCD7HMltwaQTBJKSuG6BlJp037vI/QvIdiTWVMmEQVOuXP/bdENoLvEZRf0/6c6jzmeiKxBBYPwsysVvySInwMcd4UGXNreNbngvUgbrsJ1O"
    "NtzArVOfXVzI5GMIjFY7y2N5bJHNyEehB68TdqHwmXBrfuW5m4owd0Etd8rFK7IqRFGMEA+Bqk1ZW04lUSoRTPnrt3dtkraP3L1VumLRgBE4mzwB"
    "Ajipyi3vGj1YBRX7o3VlMoSDwj+DCs/sgK2gxE0gx4uwRo9bRJIL4jsM+VhMrWmynaX4aQR6uNIk0vX2BLFeA7Ge0evdxsxf5Uz4e6r4CLwCFBPM"
    "AssAryTgFROKBF75BHT/IqD7Fc4s2LXTIuKoA8bvqfg9Fb/HgtT4PRW/p+L3VPwe06pMZrETv6fi91hgG7+n4vdU/J6K32P6lrjgH0AIc1nDiNj5"
    "DZF1Y2+NTuYap28mdVVnhrfN4dI4MV/3Nm3itUV9TZtRrSpzt2O/4u6t6s2Hj+vLuv+WKJ5aO3g4u71+ozjvt4nXM1Fksh+LRhXxbdFLi/q6Wvvg"
    "fuwg3DtQ6xXJHrD4CSpvhL0NPBeDc6yB82X6eidoHvXuR5hZX6DjVUWHwMAliZdFHeJ+EXAC205vWBdcnk2bTX1PPlP5O288moeL8s6v+OSM3g7q"
    "J3GCpBBW0azqCj5DLoipuBMB6pTjcNJd2CxYtM1U2t6kpgEM0/E2YXGTzgHoMFyynLFlyh54RBl+v0qTFC6mt2/QLAzj6LMIfUZ59gademumNZMM"
    "jQVFcasceJn4jR67RjPeNimoe+fooitX4fgmuFluFEHdOwcwmt9ceCq+ORlbtLcPRLiUqiI3gDFFVH3dJ2hJkSnEr5M5McEM5HJTkXyUVA5txPHZ"
    "AH5nWD6+kUbK/bCDbtmu9QMuXn1zBur85lx0dAdXW5kYt+6w8dI5VEjaPMhflmwx5EANoNG4fd9cm4F0y4XYMInw5gqKnW01vwOKXXk+HqHvTqrM"
    "zn3z8EuWg/PQiZcTH/Udv2RCKNtSMyvTMBv8jjvdsjJeHQ0f7wzKQunQrLA0JSyq/rBdq8xMQAzoOexcTWHhoKVm53qTMLiIDrldM1GahX1jddtg"
    "h2QcgOQp5gDkivEaIRcSwV8a4YyOWEAtOyD1UET3bF+6sqeCANpooE3Kqh92iBjalEdtILgdIIyOsEW6pN42K0msZlTU13Zxsulmv+5oS0IrHTYe"
    "7QprR46nNtZzHZheNh3tDjsOu3uM8BoLI9nbGPyrzEsfWePzp0rRJ4SMExBzAvpNgLIJsDRVW1NgL6BfguMxwfGY4HhMOFcJ5yrhXP0sJS2LqH/G"
    "1X/dUkR4vSLTaaHMmtWq2oxOWYhG8lZZk0iBOo9LR1vXmjhK1c59WJFp6mvqy9+94+mtuj63XD98f6vmm9W/9n7p/olRO6d+cb6ejng5TyZNsY4r"
    "mEnXJ2RoFjUZHAfUPjjZYmMKvW+of1kW2AJkr0fQKpyzbY2TvBXWESY42mTAWwYnMIQ2cFyyFvq2bFdcXJreqlpCZDmV5Uq+caDfLS+2w/0IElzI"
    "Gym5VDU1V0pMMXu0KybfT/dT0VxMgLQLX5oi7FUIepAlkLofQUphnpg5zX+bGC9PZhpzLYs5bJ9yKKPExKLpdHgcfCj63SVI35npSKDsEiJMY0Rh"
    "Zif1ZDC0XBnGXisQIxwlRoYjNl8xMuBxk9RIJcchRUeCRclR/Onu17I+178LUy8z4XE2J3NSemeWBquvE5hCmpgpUC0bdZJCNVkrmDvc8PDCR+Dg"
    "zN0SZZ0Dnvm1vt6JypagdtRgXm+z4qmp0qquOG5ilJeqo0V6I4GDi9mJ+dRRdb3UrTmwEfBVPzWLFN6i8I1u4XowfEP3gZqqZ6Knkcbv4iRL8rSk"
    "zsnETncLZyZqJhQTOdrNysnc6Zg7ah5UIrdXpluIbWqNOqiOw9zITkUv/qW2+Cg1hl2ozCLyQJqSKDOR1XyIrIYDyZ7otR5SqwV2Cmm6aFk8MKAh"
    "vvYwVXqTqF+2wm5JM6SlU9gMOekdqjLdBJTtJmI/3jJIbU1kertWCoiR0m2omFSNCbpCEaWb5i980bIZtj5M9PXeroUEULBZ6zn6vzzvsJdRSfYO"
    "sr5KKPghRFT/BM/4Z9naj5etfSt/IC1UQNZzmIVnxrrzDlBiN5nyIEN+0hEw0IREfv70Tetbm71e9prBJlQ+kFs1ZLAj3+xo7+14esXdZ+yvpldV"
    "b43rl9V72G9M13e7eY+s1t5ck9Z47JIFbLT1VVpSC1MbQCvQ7/pgQ/3dMexGvU5PfoB2QNus1porocsGULsxrst0AtUK4sI9vjHtFeIevvQ1jNZg"
    "wf0Hf5wxnvIGGv041FkPqgToTNtM5p8JSgroLJ9mLRBi/4koI5knLjLDcs0kVrsDYIjCl2DR/U73XrZUyaQgfhUc7EZPC78pVL/Mo5jMWxopOkIh"
    "m0BvKUHglMNyKqERIfTKNMakbEVG46c0aIdSFrcbNck9muQUbSabY+mT3RIukS1Q+IXw/YBZo7I4n1Bfs3wFV1VBqVE+Eky3Gp3npbIeqjCLAi7s"
    "/OYqYXB7Bsudi0zXaG9eGb+dnVStzUrmC8Q1RHhZ2rKBJSpMJ0QgfOcN9CMnIPPfVfho0pCzPIDIap9JoBcvFT738f/hZDGsOK8AdubODEytzFYc"
    "zlJxL8fBd+PXr0qTdP2bZsH8cSZCDq2NyFfg6r5bcYm5yRkx9nxI0lksPSlm7mJ0hvUasN4EyitCeVjmQQLZUZ79E12MLh4exnF4A6e8deabQzCl"
    "F2K3ANsfW6A2wA7hsknAVA7J2nUWv5iWHZ6yCdhOe8qmYzvsqdhTMFXbYU/FnoJp3HZ7KvZE4Vvsy7ZvIdAvpqmHp2xPUaO1MLxTrjzAjuLihSfr"
    "GzDux7SbgOywF9NwBGT587yZf3LG50+pL/qwxfTEgLzBesZVwnp7pbtHrL4h8t1l0IcX4Lgik52DZGqnDgtYuztLSfTYFXpC04u8YV3f0f/0Pl+/"
    "vz7WDkjXr76P3S/fX7vozbsMiOfx0TgumUnm1JvYizrVrhYmOMfaG283geYslJ0FPDdK7hccbKByOsRcjdYEMfMVZz6o3gqBjDUk4FEEAVBc028q"
    "zNnLq1F2MulQOL96hsB2IU53OcKhCQ8m/JvdjTlDD8jo9ezFoEKUa7HQGRLNkeRl5uDeIVrMRIsEilOB+EHfFZXDooLuLpVJDeFwDbAPOQqzYs2d"
    "FdLFfHAuM4byF0bPUeUyVOAypasZVLhiQjWCgpmmKKK+ToRBQTgUg4XkE4EnC6sbP5wOQLj93JEZ7Nt7CVDTzwL+BRxOb7vWKFoqrKXHIlsWIW9U"
    "yhedzuin2MiKhnmeJhN5WYabGehGguI4HFudhSHZ/GGO+IiRnAAKK4Rd+kEEOQSZOnFTsOOSKokjk48N0AiCNfsML22mQxF4bYPMwsznfElINcDp"
    "CUKVdwj8gwk8C0FmIuiEFCw9iYVAM7NcvIvayL2Jnkzqpd+WRkoqoXnWce9VlAE+SxVoFgPHqTC9rOhpnxHDfNmFHu1kF2Z0BuVyWvzbsjXxYSj3"
    "X9iyAFtmYMsBD2IGtmxHdLwAW5rvMAJbpgNbhkPo2KLIJndcD1RZgCrNF2j+vwwkGYEk44Ekh0HIekDIbp3dUN/62C/mWQQUnPYUDwyY7AVG495N"
    "EKKbYgwi3V8MAHsiQRdv2NC4K8oViqxK4lisctA6T8Y3dnSZqcrFQuduvAqICY3GF9Hor9QZfXxwrHpEohNem/DajNfmYNmtQIx4bcZrc7TEVuz9"
    "49i3PiA3lABlXXfNum6pNcusvgKRvQWmypRBH+g81nGl6hC0fOVvO3drRYKGDkDX+oS83jJ37UjewsG242/7X3ij5ocUHbu+bs7a2dWHt1MDBtPN"
    "OiJVtWDg8AA+Xe8JMI5NdDUB7SqTryh4XjezMGqWwTQHKFqtFaxoydghF6iLa6ZMV0xYhgPDxuRQJJge5WPTotUOB6sbAEHl4Pqkm67aY4SGTjgy"
    "LDoW5UisZG5k+edQvWeieGS2lL6sfMxqgNBqgM60y8J6H+ZZIruyk0GHOZVV1Tte+9wtIhwE/oacgYPgjy7AqjgwUOF4wE3jtc/VoskH5GO1zU6J"
    "jHT8wVkJ7x9i4ShFYpAXP6HzxzDfMRtn0cXd11k0BbcqBmH0s2YBXTr5POKYbaIaNhlGi5UZ1nLkng1hOdpjQXC5wXhZGG8ykS8cE24SR0wUxutX"
    "jJfoUqyW7Ou1akk0yV57ZCscZxTybIhGuOcplO5fPH2LLmbvNUXGdGk+xUBmoCYWIIN3gymQTayTxiPJQPAuqYvk6GIN3fIp2ilENNRwHIZnBB1A"
    "LPY6oEFW5uDkWx0O3L8RmQCxGmw0l6olVAKXVXjpsEiJWKAsNDfgIwxHJLgBzTXlJQ7mDU7l/lkWX2Z817yDBTiuKXbrHsF2cQKmi9uPrr16+PSE"
    "2ZqhtGHwbBrm98XAEHTaaZ9ZWdxFqdxZRBBRjK47L6UqnB7EWzZUmHhQvd4is/QqMvu1HOiPfzuK/CsSCP+3YNtHyRIUohrIeFnzurUq710DRZLr"
    "DjY8L6avfX3N/n3KrHtdXzigF20232w4JOm1MFk79sv2jvG3O9p6+4a3777DWuhLalW1/nrUwUbzRPcKU9SCAQMHYJlnAQErAo9tGFcum4bbqqDZ"
    "hnHAV9NhmeCaYbFiLbKDxwV34nB4lMZjuxhQ02KMPirHGTtxjxXidJTFp2xC1RIhUAsPxbMyX+B0OMwpEOQUGLytIfuOJDeeu5UtlpqVZBcMIVh8"
    "MFvcNDCECEREx9igFHO2aCToX4Jql6cqlgfrlFkusr1ek0lxqFPOlgBX5fXK5kqzTLtu3rap2GchUSG8XkA/iP+iELvbdx70dWVzeBWTJwXhjnkD"
    "WePRWTyerJ6jW1ainaZu80A6nVvR8EhlWW61sN/2Lw0FvZMY8oaqFYKgzTyL5elfcF68IQca0+P8XVgb4QUSjnnEeYOgxAMOF0Af+G8fVn6dGUpF"
    "wuljS15jKeVO54d5ugaYaoz8O7I6JDMvLvLRCXUy4U6SF2uIDX5BGoCEbLlvAAkZLihE7De8aXBWTTirOuBNgrOqHiCnwVkVAXIqQE4HyKkHyEkH"
    "yDGX1S7isKQ3nDQWaJif0EHOVIpbZJFCOpxVFvYMSlMbTDVjqDMdUc3mkcthuKYxut3edgXLFA52LxB5bTIr0E5aQ6/hRkFatf9yEun85Eg96edB"
    "enibpBZflO3417VcfhTHcDIsa1Fqkf8Es/IBUlML1ADIEQDdPZy3w/sCNjHsiwySCZBGOnzT+tbBoWiv+4HDeuOwPjtUf1U4OHy7NGOCVrKJdUtF"
    "Cy7cxlFoCJ5buJq5dC2S1y4sbGO+M1M/LMEZhXJMZm7KY8adubMYL9kaFDV84crJWnALsRwfixHZrcTpQlDMyVuI31ZOZ/nkpOsFaPUpC8N4/o0b"
    "NYIfdd5zAcQXCfR/qw7RN8euBuZA3jHMGmK98zbb16jpiVsNcgtrMDXce5O3Knhq12Zd71GbDHKa12vL1CHJN8s6uDRsPg3CwfSUeeSjVN5rKOru"
    "ohLFPAbFKJEtcMR8+85iy2GBsp1C5WWmw+b0eMbDigocv6w564tNXAFQOCItdXLURY607MULD0sGb1ybh8fJB2JsvuXg/hjk9Fhr89tKM2Sdf3Dd"
    "53eGGYdWXTefur4gDTZxa5prWEyodExtrrEx1r1prM0x1MoaluvgEXk6+x6lOKLJoHb0YHhs5ApqlukXuDgvNnF1iWKhiiAwztiVwReF2xiJnbyZ"
    "AWsWc7c13cfgZBt0o9WtKM8RVWSex9Wm+rPsSeeayQzxud/n+e6VFdbrFr67HU8v0gdHrGcjhxWGiF1um91sxY31bMR6NmI9G7Ge/enhHo2kgtCl"
    "V0fkNZCy//S0Ggk1wiAyRKRzbUa0msw6OMBJts5c6Npce0O0IYnWXyZd8kbNCfXW6O+JtnypKt91HnhwLQLEA/ZTeD7R84nEyT0NImjfbG0yWLCT"
    "LBHT0fOXdef6sia7L+u9vtia3KZAmwoHUXXVVGfPRYPmGg8ejP82TzJ8Z7C8dvP5GINFw6StK9nwvxgyzUWA1gWva+jU1V/XYWVtFrS6TPGxltHq"
    "Mi4jZCPumLcmecgouOc8R9Uhk9WTZcsTHufggB+8emKEsSWA7pTwaJL7gCL0RmywB8fyUSJkvMy6g3zZ660TJDkQaoc7OXMt1ZmeOgGANuXU/W3k"
    "RRrK3zgyNBrGuoYwE7fHdfnmuqQDM3DHP8Ee2BiAgKvVJ1kHbAsyUqvVJkWjbGTpHpHlNqefY9DD22zt7tnKxRb6zvSWDKrQP+BzSmcc57z443JT"
    "SEgygC/aTNHFhyuUD2RLcQ6pnEcsZrjTQhz1rvSPWz1FTJof9YJLaTOsW1kAZ+0qkYugUVu3OUhwxuqbKWpHcbdB1lb0NwnrTQJysis294UO9HWM"
    "N+cTLLa4TUz3Spaqni2eVaISutbHORztwg1dippIzQ/7GkPtMi0TH37J67rGQwgiO4xonAHixX9iPpJC1owFN+9zi19lNvu9l3j4dcJFTMiUjzJF"
    "4qpFZl3ZgpLJNR7KuuxlaG/UIdhMl2VINW9XvP6Zh65xJRULyKyjwpooap1WtTGZD8eFBsov4gURQgOVkqhNZvlu4KSB++a4sWdO+3uVC25IXOBy"
    "/I/vV6z9f+J/rP/sls3F2O0sgi0u01f9YmKjuYxuRZdHQFsnpWKPl9UAJ2una8/mt4qMz/NWTYIkE9Wh03laSNv0aoq5gRvD68nwvlaQVK6dkq8d"
    "XwnZ8v+ddMWD+MEDZvHIWdtJJCsCuvcX+FVukg95ge3fWP1vWouuqq5vg0rj2mFayUmbyGfMMH97mYnJKkuHsnnd3XmVLNuia0Z2gqdqFVaFNFF5"
    "/4nvL/P8ypzHFWkYD83h64KfLvHlp7qHYOMD/5MvEOzvLrf+y8X/uU0XtvqFNTOu17nLtFeveKFqKSJ0yL+mz6iQd6BZtGbPz4XUt9MSn+fFP/Tt"
    "y05h661unaVpHU6xa74i8m5/IHgg9dvL/2pB9+9em/3zQRA1AAbu3csUGYiir7cca6CYKLrJo//IUOiCao2SZ8OymCbZLKrd7SfpNTITp35kPJRl"
    "6jJtmSFTedwJEDg8/vox74yKj35T+GWjol8HxDpkDDfzlwyKzhhztfhFIfEKbxLplwyKed3sOg6fcetETpeqQfAjfMxRAZt/0dgYXw+NuY6Y64jZ"
    "f9UA4QpgD5AqNw6A4vx1o2ReR0nTK3BPuY3Apvg0VOLnWPkcK++MlfQ8VvLnWPkcK/djpXyOlc+x8uJYaZ9j5XOsvDZW8jO0/Rwrn2PlvbHSP8fK"
    "51j5u7GSbKy85l0jF/QnC/R/QpDGUmxAd3wYNZLMr+5P7/U97cgy378jv9f3tKPI/MQd5R/uuJSd0DRqx+ajxrFJ5qwy4bm8bbHYIhVBp+pgleh4"
    "uOzz1scY1HygxmCQhIvXYrCGNKs+cPM1JPErFJI7UI1jK6Z1lQu6cgQSDZiBn5WGH0S866x3Zy4+6dsOFRBPw6cgLcuS00mWzHKcQBkRFOZQfRrs"
    "h56DGyzvLUpxJouVDxniSbqIWUTamDjcQWpcQJlJSZYvu2koJ/NnO58T8x9P6ZCuFLddHJKYaW+yxkaw3Jj6lpjA4xnfLnWcmCTWGEe3YpJdWLJl"
    "RhikelixSSIRc+Qjk0olkZjZyZkTJZKjMsvX9sRzh1SJ065MPLtssmj+CvWU++6wCl6EiWkq++JzoofNbS8mrf9JjBP/NeLcgnNVcK4KzlXBuSrd"
    "SkSxtxucwF6cq4JzVXCuCs5VGQYcsBfnqpimBs5VwbmqOFcfkNMDFns/mPBxml5/acar/5/68/GwXX5gjt/ojtf+eDX/oD//nLf5aP37Z6Uf7E5X"
    "84u6X/6Cf/vr3x1MF7E6CmBtFawiNtwuM6UVEFVS2iUYUMStvOXtpnjzgviomhBRluRdlelceBL9FJkmuNOFbxzuEOQ0KxZykwlt8A0AzCiXFyXl"
    "nKiZdyKYIsiC2pAiDj9IT4CpBOR0UcpsTlZM2uLBQpJuNQGuFjIsd7CbbogVN6/v4qZIBjozvRCC0CBJRt0w8saRlJZt3Q0avUBdOSr0bRbBylU5"
    "clxOCZLAAmrQC3ZLRZ62eneaGRQyB1YzU9MvGbEzhO5slU+dj8baBlITIqG50geA6mhq/2UJACYp6mVmvVeLrFfmXLA1JUndyT7NVlSBN/ivFXy3"
    "hEm4VB5fvGHJNWtt5+nxVkhhWZWgEHps0j1Lp91lySKUZyq9s4PWo66wHIj0LLywyi97OBqNB+rMzOI8GaAD0WdlpZgrRA8iz0H0WQ7Ru3rULyaK"
    "4CUqRjsLTHmAT9igZgOqdNHoLSRdpCFtiFLmwgpI8sKqVVcR93SViZKZnmTk4forsbSG95Mmk9ni7WXz6zgxI5ZjvMcE0dUELceKTBBpz7zS3RWR"
    "4WWqU6c3L+7hpqf+bjJJErcUrbqS1PzyFue8Q98vFmD9B1WX/yOkyn+suJzwbQWtyIIUNapVriapVa8mq9WupqjVr0YEJoco71bmRWteTfdW48O6"
    "deiW/dVbbDXg5K3j0PRrd1z7v/5Kl2/69Au++Yvf6b47ce+e0fHeNXj34vT3LufzdX5iYHYqGWq9FcYnTMTU5oXGqnEyWXTd/vedv+lWH0+wSYjp"
    "xBbFXGhRfrTK6p4TWGb5x7oU45LcYE3Oryi/VyGhXXnr0mFOAoyNNMcnVswU/8XbL4diWXO2S4kUSWYMQsJs1e+dtcqUau4sLyT8q2RkWPDU8B4U"
    "ihHBQS0L6AeJ8go5dQjwErHdRnTUpwOYm1dl5C4+6skiV+RSE7MladYV0umsaduU5cAEQcLCamTTzltdJWaXWSqbLJCUJWvn/IXF6qlc/xlePtRB"
    "tZNUwsv7iyHEJ5g4/W7/2Ow13u/F2o0Q0f9HrltzSjSe5H3O8+4wsZCWYsqJCdqMt3GBiEC+2NcJC6/OSIOH9cnxOCkYkuhgdCcjdZAN+jV3KDYK"
    "xBH+beTXCfBAokMW6CSU56ojNL5WrOZlT5I9d75tU4IzlNclR7JxXJIZAnN7/RjIC4GoZDzA3KRHPRlSG6Ldi1o/Tq4VCdwaBQG7/YcT2U2+qoM0"
    "9PZi3euHUyP7RIy/BzF+NNejCatCP3Wz3xYZCSUk7czf2V/UUn+59u8PxpdpaqVrX1erqLXVYEVRZ5su6mDysV1dUcYPRXeSiddD0Ze9Nea1Tzt2"
    "f5HJP6n/+v5QsbjiwQPmXZHZBltPcOoJgW9oroZvlf5/V27jrPt3UoB0ysM3rnfoygU1HXlAWUH34CEi06aFchIt2KRBABJceMEiiZGZJnDLYRol"
    "jkoCU4N0eQthoFzTcdS0+i6gp7Lez8R5w4GZ2tWDNgWXqnxkrlhGpFTkCgsiYK6CRoMG+CibOyvQp1XMiZXISEgYlIWFpvR7C6V2KeJWT1Ys6vIW"
    "lhIT6FQCHaKdKiEPMBpFKXwEIiWqeVQZqAU3SrwRjQGcVXJIA7rVwzRyFGT7vePCbbwGWX9cSf4cJlU++sFL4MR/m6lrKwj2mxhwfWxNtfC4aqpV"
    "edm2eG4lZFoPpDodMVuDSwMeskDvWSVMahZSJTwKCrAm6oVQU7dxk87yqVyDolyDwf9Otb9S0dJlMoeAKQWNAsQkYWyi4wvyk0/xPlY5qJrQTd3s"
    "wJLSgE8PEswRRFgRztnNV5hgq+Q28BMk6JZgqwQ47J1N4Nfom+GJgx82oho6VhPyGGyPOzj1KuXAny4W+6fBs8+stfBhstZcFbWKsHeohfsx9ISK"
    "Nqs243VvEfevGlkGugnz+qqnHen6dtd3KvrofH2Tev1i6b2fUtSaMkOvxcQSH4eIA3ZCzcEkHbxlh6LvKjBrr0QL7FpNe/fB6MOkBjBJlbFoumVm"
    "mnDe13Bz3uDccYXHT4B9fUwfjrYjG+jpmGChJNBlJIfWMT0XGSDM9fk96pDIGbzBqzH8CDPYUbR3H1cdq5oAW5FJJ2p9hrR3nkXzE248GukE5Jya"
    "5UpoSsmbSr/bwlORcRzqsyVhz6ylf5I3LxN2Ensm+vDyATYjlSnotJsLZw6aYV66RsFfBm5BKRHpm2N8dtCc2m5FfrgdbZ30vkWDmFXc1omCG3AW"
    "fSX5kSXRsTFloxsN3BU0Q86zQnBIM+QtgwZc5iEAm6cwcGYlfDB/XaT7blhA1qOyGzoWcxZ2fnsAZPyiaOHkJLHgIeGQKp/loAuzWOC7C8AHsnaQ"
    "SXsorh4YcO92yeB2hX7cJE9fsvTFqgvfKCdHlRGP5zWL9rmaC7IymbMZxL09xIvtcM4wkg3bfiqAfI18I5Gv9xfGl52vNrBtsWZ8ecWcO+PLZ/aj"
    "s4w6t21gbHk+ZTXWg+6t8DEZM3YUHLbD0LAv/YODUeAksEuHYOAPNgRpsHf/Y7PSQwbBLvW3PRqblBybLP01iGpxu+2S5bFuJbh0KIhEkGtH6MFF"
    "qcLhBtIAdEW3HaQsYktbizZbRMGuoesRm35ccm3ihk9sRucN/2TDp3ecpo5T1AG2qU1i5N24A3bc7ju+G+m8TYEOGcsdywiqmLhND1MQNjnhZcdh"
    "p/ROEBp5slVE4YVHmh1qW60HLpJsknqKaStD6E/WeqY0l41D3G2+A/yvshP9PEWQz6XCdywVPrNff0v2q5B6RRL8mgsqJoPkLfQVsAENbcIstFnw"
    "sqrNpk28tmiz6uD1SNpZvrN/v0+8fvz+5HT9Svt7ZbX2jxg6eOi3u/+nOBEyTo6ZpNOEM1Td2Bvt0zT00Xc/DFIliNQNtWBQjrAOMTWTLIMlwLgg"
    "fTPVFwjHSkMrkL2sua6jsCwy2eEhg811sEnR5WPTVxRdLZihVUZRa68y5OS+c22bQ/yS9nlWyAypHZejwMXF7fIZZitvrkeyo2lMtYxMsFyvMM7E"
    "bE7cruzJSXw2zCTp3yXB56z4dpYSXlEqY6G4yrDsRCdtC+aSjVLHC3RW5iM83UXcnVmcCIbmabHnKGi7ZfPaDV6eV+HkSAxNf2ug6zbau9SrqxVp"
    "ixuxB8bLi+HlJqicmEwZbFXQJDCTpKg8BJUD0z6z3NzpzWnMg2HjypPd7QIUqjjUt6Br5CU70bMbQI4I6jwLlJ4KfFMpckFh2SyQ5+VSRMS7JAte"
    "0ypY7KJ37iBwwlqPp3tRkMfMy+MqhHeqw5wQOPCR34XAg/Fzi6EHaiF3pk5m1N4Y8GUQPNP9y7VplN7OPAMm/A81LQsqT8c0Z26TEq/nOyOzkAuO"
    "KXrxKCW9U2rG4uwWSjc966vUzAAODkDAZisQcAMC7kC9HXi3ws4D7w5Htz0A4blecjkw65QQTSa+NLwYHqZ87NI0jhHHw0T2lu0QqwmSrDGtbNdX"
    "LtToO7SW5yG5TN2+daf4Yi+Cit+wJ6oyn9J+UvibF6nmdvdU7IkviJcndt6md75Ky/cbtPH+NCT8WS72swDzt3IG0oqmu1Hme9IW7srrNt1RsDl9"
    "E3dqmKKduw9p87ixV+3t2ox6WZMp7+24e8V+q3T9jKcPb+qb16/r6f37p7gMq/30cT0lOAnrU0ZTK15ekHSaxvWDn75RVEubbX1Oa2rBrI9ogMjT"
    "W+uICvy8vpMhY7QAmQHUAYU3UIcBFH4QBF82DghcLpsHBEakAQUU4KVeI+tk4PTJkNFOL6Aelry15zyPZ1JjyguUiSATpRPWrGv6CcUyADZ4TCyp"
    "mYZspnkCXTy5kmCfHlckPUb5WWEKUx3pYm3UUs5vTfUoXRH7aozPBt2oJogYelKcPtFNSnjYrz7VwtRERuKnFAabRJYLxQqHPg2u3WqO385SGfpP"
    "o3I0izmNrWynm3PZZaOBmIudkqBiomjOatMfBAJHJmozR3eVCOGUm3SarxTY3nWYo5yjg1JNydYKxDlWEU+9wMjSD8bJ48Mp9WGAEYOSCZ7zKX2M"
    "nvmU6Smf8kwKSEoKuMeA6SjszijKtpIakwCjeqDAX1BWZOO3ZtlLZ50Ll00XEoHuMHhLSFskP1lMItCbyVzjBq3BBK3BCK3BDq3BCq3Bqdi9Reo9"
    "Rp8VkQekgmhEhMd/O0JP52c7BJUzQF8G6KsAffVwY87DXTnlcjSnogO9eYC7CigXD0BXLvAtX5BauaCxZCqFzZ6SiRVOe8qmWTgPSeZioCxbZzbY"
    "l60TlLnrqdoTxZs3CUOSsuW8w3IxvAjmvkfMCBZ7MQ1HTMMR03AEZImALBGQJQKyRNxbIyBL7AYFsReQJQKyRECWCMgSh4E+7MXUHjG1R0ztEZAl"
    "AbIkQJYEyJIAWRIgS4qG/rAXkCUBsiRAlmTY0HCeYTbzRJpXEZAlZUOBgEp/fJrnTykM+rCl7JJyjkhdhxIr4lAofFy33Ij7b5UpvB2HqZ0w6Fuv"
    "D117vRFwP686YqqFvqJXje/e8fRWT5/x9OH+pex3Fv3Oef3ZWT+2y7jApP3Ycjk711+8T0TWB++vAKm3wektRA/9wfGx8NeErFdVKwp59q/B6QHJ"
    "n0Doxt8bSCehuDUwMQLgTATBToRO3S4rX60bCenCvIE+lafQ5WyEL3M9IPYrUWlLEWlPwf6s6bQyRW7a7TuzQJOakFGgMVrc1gpxgBeTnI0o0F5z"
    "vpdgD0FFeBe7gvNdcfkpn2KVTxElL4mE8Get8qD3bigMTmyYBQuL6lQaw+pbc5oosTNfE8md0fI/uxyGk2mZDKsnmmqJpvB07myBomB6YnF3k9O0"
    "miMVILkKB047JZbI0A0CNuFAL4QnDvTSJ0bKEwOzxSK2nemJ8c1rb+kDyycEpM6O0wcwBbIKLjXqK0VDk1UpkIUMSkHFISz1quJhivS4NQWdqYnt"
    "WC1dQ/I2bH1ET+JM19JzP6SLrIcjFO9kQ443vZTbBbYKE08Hy7cHQ+6D5diRYfYipWp8u3CWV+c3Z+RjOH3wnA07DUluRCr2RsjMRVSSRZANRCD9"
    "WExj1aqv8WZQSSXEhFN5p4dOyVk7xByAmBEQ0+wExMyAmA0Qsx/eRfMrdkDM6XLWipR3gUug6V5ox+E/7Ie30ABlvgBKuv7i4btrBv6adVZDkgSN"
    "2fYJJgIfmgpLNyG9HmwYRY2qXYHUVVkYtWOaJKSbTfu1D6lK4+UdzF82BUX34MaAv61AivFFUPrz9Dcf/3OQFe+TprVxJN4n4X0y3icHy4gFfMT7"
    "ZLxPjpYMi73R4OufQ4T1wcmahDSR1pRk1soeYnZodRn0gRAOi38QbxRv5QW28tBeHZcRTWp+SHHHgXVVvUrv8ff9Zxzq+e2zvun+zllf6Om3Obvd"
    "8VuSPq+fn7K/QVZrf6H1m9L0VvY5K8FZUtTCfLZekKLDW7T2poHajXav+B4YeaHFKLQ4HC2GBf/iZrjC3ArIqAJwg4pRmandU1wtWN2OQDcRo2UG"
    "72xhpf2m/BTGLoIVuxR8anacrEViYXej6BtIgEBUWCxfMEjZfjKxEwy3TOdMdCkCUHXLWGysCWLYuSrY3JShORRiRlFzYHSZkveeb0l/YSU6rIYY"
    "katZlX7Z6HVEpHtY/NglY1EuXN+8LjsZJuxKtQz8uvCFEhM2BteTcDF9g4N0RUh4rZYOm0mJlN7IBWkOW9ZyOTNTsTRcrwgLAmhdCYGMmjoio89s"
    "nsxRvHhN+ZZTILCdxfz8jKKJNnLyNeRgSHAya9iwjyUsths4CJLRh9UvVS5cPMnaXZKTyzMsuB5b633BQ+elzAfPZCAkHIKBzuQzkGUZGXImO0+M"
    "Fh/f5KVJtdVN1UKNUfZsbklLk8apJfoD/kZCRQSTVCyW4wFMR/SHI+E4jsguiHAsbzejFQEVYMCpAh93MyZgwAIMaOgvHNmVFlW2/Ml8OBgr0J/l"
    "PVoMuR3obxzobzyE9Ij7hj+d4dlmh8hLSPdgdhfghmOOuhoLx8Nbvi442nWYVZECRY3n8VUf1gysetx9TVVaKES/R3bpRWQH71mE9yzCe2Yc5fCe"
    "RTjLIhxfEU4s+JkivGexWBs74T0zXnN4z35fSPpPqHj6J57KD5uVKBg2oB2/7moDSebYxA0uewt9HYS8C1H0IVN5A+xZWzDrVW1cdsIsQNFWX5t+"
    "2LGjXXd4NehT/37fdPO+wzetb72qFb3JkMEmDllv0KoMwOh6q4rj+LAe7FvHV4DX4n0G7tbxAHhTXRuy1ivWA340pOl+OLjgskBVcT9cBl8dyOpQ"
    "POMEQar4sZog1RsJR1meIeqlnqqeVAmV6kUL2Vbzx+q386aYLU+psFhiWBVFJOtzNrww5HnzGuxkyWmdZIWosgaEmoZTIuuoWUI9VdoyFXcdBD/M"
    "yJsMqhIzZRU/ZznThphkomX4GV9gM3AWVZ4yBJeCfSErx2GSXVNqXVEodRpho5WddMONlRLg2fyQQWHTbgoKxsdd3pyhJNlEs91lRfhoiDuvCtLu"
    "1LopfFQ0K+2ssj2ZZQtAekC2ChrtCuQgtnMvUiY4M1o/QiMjTQS259Cqj1OSekdqvZw7AApxFfJwr1lFll6jxywQFk2XtGBWXiJBTfYiFHeOnXRQ"
    "CxtZFDbT95WAfhJ8XxPoJ8JOeMCqgqzmFHQMVA8MVA4/mAVcG5CQFT9bwXM9cu0KkFBXzYlVm+BTmnFVmSvS8+vMDzYVZE1HjUdhfUUXBhrMi8tH"
    "EpzCp9m9XU7IsP1N2126CRnGSSmf7W88WB636VXLW5TJJ/kqcz0n0T0PwWtv6z7ii4Ia/7LEyuPn+bc+RgHHL0c+H5F+kHClrG9Y1mkry6dR1ql3"
    "s3bEtSM2tfbm8tiH6a2Ig9d9KaxU4oBcksGEYjSsC/7+pr6uvqhDuh2SV7AuW0hvguZrTfETvLDIYm7qExHYQgczy6zNsQ4bWFNOGfRF4bIicCZY"
    "BtDVBdDyFWY5juqOb97BPI5E1n3eFDjW3T+uVlqII1e5dzYSKao0RihQBD+IXVqBA4J/QxHAIQjSZCryzjYYyQwdWV6xz2d2Z2N9b2cCGXLcQRyD"
    "M4LZuFl8y1PEsoX8ihLDhhw4jdE0xNWqOVe63Daer8U0ryE/jXOypDfnrGNKV2OeP6th0xVukGfP0/mb0reifDKdnifG6TJZAqv9tiikkYg0hmox"
    "mt2/KxejO2hm5Yx2TjM53ZqFzzZ5biffGte6jWnqLNKsWvUWrZiD+EqS4EagU+fkCY8qBZjyvySBDKPZi3AxzsfmlZmHH8br+Af9MO3ww0yyL4+H"
    "c8U4u/JmWa4Mw1XqcUyG4LIlp7kTxWCEuVI6YESGK6XBlRIBJjLARFJQDa9S3lY/0vczIEU7eFYmnCtDSfx3OVzmXMlH+v4uV7VAp11Nd64MFZha"
    "8Si+ISFFZ9p9fhiW8PCiO8k2qAzm+ZhSopknEiBHZlOpQhAhexAhez7z2/ZxPNgY+W5hw4taJb9Rpe0VCKEJaqwJYYD3GyyPq9XRWoUqPbN6pa2t"
    "BmScZdbwXZNKTWqhbx1b1uAunYmPNbJR1gElqzUu6RVFOblTsWM4xlHNs+4aXrc1eWNpljZRSD+aLJ000Xk8LEWiKztiMGkWHJ/g81z/ZLstlpOh"
    "3dk262NTRcXHZtbMN1H4wokrP7wY3ip9PNsz4u9tjJhGjj7uKzYwl7w0xuCxMneaucbMzYXuZPZf9sxxYNX1VnW9pK6vUxfwYK5rNFMW7igLXvgg"
    "BLPoVAvjb+3o6IvkHrUujdKqoYrBiXXbQRjnK9Xu0W2bEorl5xTGWKKlkQxmlazL4x6BRmYHZKlwPMEFEEWbVo0u1uZfJE37mn+Pp/T4YsUta1B5"
    "Skfiox4LVGdZMGcLAhpAX+6zD9SEGpwrCnjCbCEabwfTi/Tuv11c8rxtaRSVNVpKdpNBn7ZaCS2PYKTOEEYEswT+bd3HX1iHBrSGTNMoPAbmGpMX"
    "tUmOHQ/dJDlHEEtCZj9Dc068Ms334qoXqHyk5GQmLzE+DqWd0wJt/QEqiDV57hFTH26QM/DYvo3AZx8u44AYRdk+lv1jWT/ut7CwzoIU9Z2h8uJ9"
    "5/Gbbz4aHw0qFesCdyiogZW4u3oFtlxBrQJqrX0FYGuqhZGFM9U1xoYGWtP4mk+AP9PvNQ15Ns1TmSouyaBwsfQ+o8lOhuvhWuyqB56E9M1S6oLc"
    "iJZ/58MiIpS0zEKfGCCBUNTEQxDWZlhwHiFALCD5Hwmci0ywwyBmendMvMgv/DvHhEbDWFdtrt+If/XE5rrsY13TuX70zH7I6H4bxcScvdX3kPIR"
    "hQGFMTRh3r1HFBYNAVrC7RxtDeSaO4zXOxd6f3O+zqRsSfiUOQSKxGjLHgIrUwyuNjja3sAODkcEH5XjwOUKXRAm079Z+GicPgZ9mbd8iMhU/IjX"
    "f2sRQ5BmCxLzgY04XaLYzOpajVh1BFrr1hiQEQlOzqZWvEAJqyzx1aollMJhPoVKMRN0870PLuWRwzDMee/kq82ycp37KoMcDxd4gcovCxB8SfZv"
    "77rK+eFQwpjgkTkiDGq53naNqxjZzV99KykcXyW7/H3XFpcVJVHr6qS1maMLEa3+sq5pWTtLlgB1dW89tsb1sCYTnxYfl7k+G0SkoIJ5bIpFUiZz"
    "kykqXVmsB38J8EhXFg3iQFX5G1/W9hekd6L4hwaXOfMy8/YO3+nDSWrNwQDP2uMUB12fNN9ZqfaP/s/F3y6uy5OqLmzTlc1+8aAsvi59Wf0VeKa7"
    "tLi1IC2Okrm12SbMJf2qKNOby4BGJ8F4c4EMLN8QE0QOPpLQq7m+IuN/xSD/oMsNUg91CzegvoumPS5Xe/+pcY0n79/hrZzqDgiQHjhu4D883oH2"
    "r3JXfbwrfCcUX3Vxh65m9lbFJa0skDQB+W9f30r2F7AgImUsWwLdsEIL0yrJtrhrDPImhV3Xbd7qJP66E3z7+j6ZLon4qivdZbLDNg9RTkC1cq+M"
    "i6jZR7zEQF4vXOek6xx1jYeuJy5v0z92XK7xGhQdesboSt91uYsuNyllzEGEBMk1NaKGxtIOQf3I+bixLKa8fs379ZpPtZ5M1j8eyL0vY97j97Kv"
    "XmXu+P3Q+5+MAPuDV7/u9pfOuNK68GtUjOjGNvOPjINAGlTisqJV2NPiPDGZg+6c8c8Hw/qkL6jrWGPvC/L+YHhI1wyRDdeb8M99+e/8yHcDGxGw"
    "5WePi3IdEuuQsfoGFrFrx+qfv2ZsBC3PKvkWltfQl2fI7Ok/e4CUq8k8hPeXVTq03i/eO5DTpUzcyqM/B4qPkWXavztQAmOydccYfvFAwcF8A1tj"
    "3A6U+DRQ4udA+RwodwMlPQ+U9DlQPgfKzUApnwPlc6C8MlDa50D5HCgvDJT8DGY/B8rnQLkdKP1zoHwOlG8OlGID5TW/WsElNypTXPKCS15MTwyX"
    "nEnnHy8BHRY7PwXKvl+gLJoLzvN7IZ1l5vu64ztd1/4k816/Z/08d6XrsVnmhR35xuyDi8xP3FG0o9yYu4OfdlQZ23ERhmWqdhHzpdO5F2sNtooi"
    "+VY5bgnf9STHNKEdS+hHUDgxq38c1UxbISgoKz2qhm1Xb3cV/w9yPZx13F1V2UVFUEl5zVkqmkEZzolZ88UylxNZTike3k9tqPbmfBLgxKesbbU7"
    "vHFMUOA2kTILbAnDUhqCqY9ZcSB+0VQGLmaHYJsgqRjSxS1iOQtqRcosIBkpH0yqFgD7Wn61OCfbw0WoLJ9pM606435iAM3q+cpR05dZ4DqYRjmO"
    "tHtXsj+FqTpzdTvz5wbzpTrzpeIl8s6kMuZZrFkYWSN8OHurMfnbw6VdG3OAwyHzGsXyv8bZQM5GI+N/YH5WA/OrlQUUKgE4NUMgW1dyedh0N/G9"
    "mLv+55EM/dfo0//n9IYev4zACfY3UJTC3tHXx5VN6qbJYHPc7BhX068Hv7tjyuwd82rGN3eMv92R/0F/vnTnv++d7/fqPeP3d8drf7yarw696U7f"
    "351+xpt84wve/qCvT8C7p5Y9T7Bqssaf2jhe2m4FYirRIvmj50STWLMJLmUVcDWZIZA0RWdThYqcFYtV4YUJl0RAQ5AnEwER9zjxJ9FOEcapAjXB"
    "KPwdz2QCGOCZ+OZsogAwhC0buyRWigBToJZvq3dipdzethJrJHM9aEu7taqEWbMYXykvZYT3843MDZZCirwV1IUiYSlaalqmumjSkjxba4jCIpDH"
    "AvUr4Fatlv1SWVhK5tXOBKhmxabZFvZIeitIdqQCLHKkoiU7ukZBlSBsYaVVUI1MtNT2TomoaDWlm4IsUECKrcICLaTYwZdQzKuw2Wwry7fYckIx"
    "SiAEtaIUEcDMIe8DUyu70u6KZVp6pQVq1x9MsV2LOisB2+n1TjFh7Fv2cMrh/nCBKMvpchjrwh31EAiohKqRMNWFouINRB2Ep43lZF4x6un87eGi"
    "UQZVJ+EnvEPLiUT4OQkvyxP0TISfnRqrVnE6VIHaqLXa+EhgAqP2QJEJLFKlGFWWKOskYRjSWHlLSdSrgh+KVLJJwltDq7dK0apie6eWcE3irVmL"
    "uaSbUJWJ4g6ZD1dkdq8Xicqi2EacpIJ6zflK2NZVP9xO9goymmSu6FiF3MWz1aUjcgvJX6zOSgAyqZockbE7gG8BQCYByCQAmQQgkwBkEoBMApBJ"
    "ADLJmCEAZBKATAKQSQAyCUAmDWNy+GQs/VxM/ITFhGBvxV0zyfgDG1mtKJOvJl0PLjL52ldlyrWvyey92Owy+7XYHGrt146r6dcdT1rx3Teb+sfl"
    "2Ob71N2+tzf+0FvcfTt969ufM24Objc77k7ZPvjuJO+zb5flUp/BeaHRg8c5AHf+zvs9b+v1yji07+NJd+900g6dYk+BLKz0qW0SgSYBqHg6zCgF"
    "FeQN63KEdWmLJplGzFgNJDYKwBMpdmpeUgwgSkEqChVWmck6U8LASYM6LyAIQAZCPsd9CxqYJme3CE4RS2who9g0oNeE7OoJ5TaeoyJVln5pZwEb"
    "RUwz9QeoUhWFzjLr76lXxbxr4z5DLRwy8deHO6VJpEJptHqpTq5ZqFRRuyAyFRM6BeuXO9MaqucQhFISLxFg8+LaYBUYu8DKwJ/X02EePIDgJBDs"
    "T0DQV3edPkujAzEgmJ+AYCf4c8K+LN+lgb1CQJjklzTf5CTwqwR9TtsaHl7ju+t8AzkG4hPAK/QbRvoQg3OYJTNfyUplGmI5gLculSkXG6W0mtOf"
    "0aCvc8lIjJZYbEXX+7jyr2Qy4VKhyg3Jd7MEN56Q2eaLiCLf9WUkark2QQj/5e0Oj71Y7vrjEkQJM3XCTJ0wUyfM1AkzdcJMnTBTJ8zUnwjwIyPA"
    "j+ZiBGW5sVs9nOsqqit6n+3Qzhf7r280/IGefN0X1Vdkkgw2q0yWwWaTqTpYqj3W2oegb8p0GZCM8mFHDe+JbvYLD13y6C+a6trGH1vBPJ+vue2P"
    "1z7t2OBrI6aNtrC5Ye4T6tX8c4HV4DsDp7219uZBoFq1wK66H2eybHaLbj6FOKeCmEPwydlWy9UXR9A0pLveJJ2ZReITWDPN+CBEkQo9a+AOq9bq"
    "ZC4lNkrkfR8qqAciAjX86SJr0tlM1Jik2GaTPjs8XEkOryql9iBppcaqbXqu4MOaUlqKJIKt5qVqQjob3yRSrA2rGnX1JbKweR0JKknBApKtrKSI"
    "P7adikxUdA9COkmK7q7mRKjU+M5Uaer8BlTwbARhpOX3ivRqKG6KoN8ZSZz1jAOM7cg2bjKPLVTkDGh+A5rcdkoCFzE6Q7XhoGF99oUV52hheHaS"
    "1sTCrdvvVQiBEv1dkeHUQl+WhU8N/kwDOWBBO9FOpauKuKcL2WThmZ1ZsF1QRfCm0edET9OWkJrmabqsRrZDqSnqH7UkadKEyIfaUYA11vsk/SPn"
    "fY2wRWz4xhwLiIea9IjxF0E47NywppQU2TbtpAFqNyN4myB4M5q3egebXmUS+JBqkJ9Q7BUo9hll/uBRZsmjQ33mEKOp180k0Zp8Nf6Il6PAgmpU"
    "qHc7xouvSOcnpOsH7099+r77EGzid7Xrr+nO0Wqmyficky4HpPUxRiavnU9M81mHwYAyvKq1XwrGWJAtRbW4GU10yOSC0Ora3IDwCgMPWCuYath2"
    "Y+oriDZILvytHtDtV7X2ZpLJMolTd5tsQPwIWw39cBkOGfSBVh3MJFUGfVEmyUTh29MLeYt4zRX4teQmo85V0+vQfFpOhwD5xHcqXWWyHDx5SIdb"
    "M5WD0q4Q8Lh67TrJQKjn7r46otBKvxyI9RdgNLLALcPE8OxkPHbDzoXeHHtmqb1HhVMHg6gk+i2KlUZpNg2Bzc7wJ+Kd9KN14cxiCkzuPRsU7kRB"
    "OxWd4lUGvghibm2nKXTpBpRk0cGryX/SNH6D/ua69M0QMVyBwMtFLsNEIJ0Ma0/7+SDDAgg3j2Q3fyXUoILUoBqFDnieIym1gl2Pqti6B93bm/Ow"
    "AVaCjgtLjWTZiuDyw+KEHl3z8i4M6T5g8Mo612ySE1kaoJYBOizg2E+5dWp7bgknl2lynrZ4+AefwXHCY+c3nnmMhb7D6SSrBM6ZPsP8JO+0gsGZ"
    "AWHnUBrMR+wMDDdqG0TmGk5SSwIsjwekHr2VHi5sFhS/DVpUulCEMQjbv3avLKvirVRJNU7fMxW2MBW22F83cz3pYLfAGi/xELSNtAZewwFe5yH/"
    "aeIHBUzFJoFgYlAVfMUmCWXcxR3cxfkQB02HHZKKwq1TivThYRqeW53eRBTKYcfDtKBMAnTZdtj5MIXQZYtkR93OhwsrmC6ZLTfcmjzDFKMyeJjV"
    "zg8TJF22fmUH7HyYhtWzzbAVtj9ZI9OG2uhfttwtEl6lK/rZak4RKf4RKf5I7whmIVKAGoiEGghbNqAGIqEGIqEGIuHTUP2QaLHTdBRME8EWE9iJ"
    "GoiEGoiEGgg7GjUQqVgbO1EDYcuT36zU8Bmt/pcXJYLqdd38C+76k7d9NKwL2e5NmzA4BK/K2qzaXI+kreybeV5flX0zj5sdd68oX3/E/uiiY5++"
    "cdOr0Br6eUOv9YhY9TR/vBI9EOrJ3rIThL6iHeeJs3M59WlVrb0Z/RdEnQFMx+D0XjtylfE5OmHdMGX6dZFwXUtg6VEel3WKL65srfQ4V06mfJXV"
    "2pu2cvAqCFcdxQqiqAVT5XB+WlWg78nhO5lMZdOf1bS4uhPgT3hz8UD6dRspjylnn5RKyaoQqwBJBqyK0iGbMPOQVmmwWDZkjxwuZ4WsC7201dIS"
    "i5IRixTvM6maGI9OdMtm88O6M5Ye2aGIczOqTTNrinJoHBhOBj6mZleV2OmkAXQCPi5mEn2zqG5MBrCjXLrb3eofvn6CJyhG+VcRNG/89sl+UbCo"
    "u8ffI9cI3cDvUPZmYIJnsuTQytNJBNzoIe+WVjCoGFuVvMqE1vSAOqcJpWIV1d9cp6RZhm1jwi0TJVzMi5A3ysuZpF9aJJ3hnLUb3pbHps6fzIMM"
    "bEf5fndY3Et0PB8yUzEjkLo38eHh8ElYm1luUwBnDd52Qtvgft/ice9IXMu8xKbkxB0imYS0zDqp+u/kszKMC9F2nqmkxGUK0jWtQcehahokvwEF"
    "sWo51QBt8um2Q9k+yTvrftlxyG+EA9T2Q4QjAraGA7yWh+nML6jaBE8dmJ5gtAFWpkP/NB5Q0iBjgR0nEIQdpg/Gp2JPyZ6iiYZ1e8oX/dRpT8Oe"
    "qj0lewomLzbtadhTs6diT8kVyPZTtRdU+7xqL6j3Tu1X+ff+d1XpP6Tr/DOL81fg4verndMKsLtBxrqLUYwks7o6PBSI4U0Z9CGlab20Nx2CFrRR"
    "kg5paqEv6mX7De527Fc8vdX+jHz98H5906fvvF879XP3DxzqA3u+lZeyYV1VraFW0akqOkReneknNF6/Q7l+G2z+9WhO3Y8N6Dug6DWptd65ATED"
    "LVe11vtU9yAdgHsvKoT9N9jHtLx2GvBtjwsiBsqd1loAI7zhL4XF5WiXYiEqNkWlcBVlELgWKB2zTY6doMTKQXW0BS6schgOMGLJxDTJbr69fqZE"
    "RnMEVjlcp2Bkkq+1Gqzy6H5XScqUczWx1ARR5dOv6lL284jad7lUN24sVFs7A/YbPPpxySL+jj6DeWwbVWTBNt3Nc+rFLsWcpp54ANcw8G84Ujaj"
    "5GCfgGKVvzSynmjhXweKlUCxmrPbK5rgbIwG8IsKwBPLqZotDlx4Kwv0BC+eMN+eudM0LLKlC07mDJoW+9su0AgXL+mZOWn855Y56SU0njlZj8zJ"
    "SsjoXtDCkhlXPhis1B70hHYqokSWvkRlSBoyXD/+UtlSRTCwPZ5NYsRJ/t89/seZdrxDFBQhSsKDGfJtRfJtlikJDIjyq4jSq4jqqlhNkcDR4s4M"
    "wPtUc126UzQeTtF56L9m4MQstGhXy3Gi2QmE2OTSdC3YDFQYD2xY5WB0h2E/kOA8wN8wvEa4J5xHxdh+wWsEathX7HXFtrK9LhswzNaZ7BAj3+7G"
    "tg6E+8W8tF/osmVWalBJUb6DgDG8iAF/WDgLFjt/jaT9b3CC/tkpn78CLn50phwixryGdF6jM69R6K3KVXxcUatYZFZfwH17+qb1QSCzXPaawSaS"
    "wqqOg0EBZdKOLvPqjv1W+zPa9cOv32p90RQvPzR5V9JPbzpgqlV1Atr1uKSzkGXS9bfffZukFjfTcgqm5QVM5is0g83MKXMmmTWRNgHUdt0U+t0o"
    "GUhvPdZoGKp+APUOah9AT6DSfVSbl12p1ZUKoGSDofSF5rkO+LamuwvfZ3VjXlP4Wi+yW9lu2V7d2Q1uFCUANIUNHaWgEHwYsIzS3k0M8dc3L9JG"
    "vHhacU0QphxMIN1l092AVqFyE8Lg9EVmuvQYpp90+HXDj0X5n0zLtCxN4scm9yISPiuhYzFgifC7C8URNVZF3iuhI4prmMhZiGX/v71vW5IlOY77"
    "FRhf9NJs5v3Cf5HJQGhlggkkaCAkGR/070J6eHhm9fSc7cXunjO7Ow+Tk3Xpme6q7ErPCA93Ejmdx8oi7chqHzBfm4VdGwEjwFQyJi1U3/INFrMX"
    "rNhY845yJkTwokURp1Lolde+Gkt4itvIkn+DiV2MjqZbm4zvMQShGknI4z6v/r7t6vn71gc4WDPlMDxY70tm5mClCRP2+dSLypbjropjilB/8/ru"
    "7fB7puwn0/PlqO2eBKg7PW8124013IFgtLM2O9EFGNZcTMN7mQ4QTLIgJXqN0JqAepyoelhUMvDKq0w5AvFHUCToJIx1QSzmb2eV18jfQyUgQhIg"
    "IkC9HIMrQOiAY3CTYzBgICrvI1zMIowUPDPvIcsGENoOEFqOYOU48u3tgJ/jyJx35cYbQ5BFIUgDsIo3MqZYDGS2S9wwM/5nsLLbr/AMTxJI4q8E"
    "u/TzJAOToxSui4LElUG1sZ1FtXeqcD02nS7BuvV83SxaWkxRio1h/BS5xheRK4KIP5sf7O0DwtrH9HfC30j4G8ahTWiBYfE3Mv6GgVT8jRwN4OIg"
    "3jGuYE7W4iCgcQY0JrDFQYPGuMgZF9l24CLnYn0cxEU2MIyLnHGRMy5yxkW2P4KLnHGRc7M9OGhAFgdxkTMucsZFtn+Mi5wN+X1wXUghz4K8EZJF"
    "yXsFdCjUUC6AVbp66wGc8TROOgUNlDeajkbtW5sZL+vHQzwP7daLrIGzYn5yYFz+UJ6Xv1T1D/a7xoeYev84ULU5dF68vqz55vFJ9ufUG+vXd4d9"
    "Se+9qgG4BcrFefyxPTi2/mSq6m0M7JOfQeB+uywEqoBkNxDpipkoJZHkVYYUEeqVklc6GYt0ODW1q5xsPibDHTreLhRjbCJzj6R9faCXuhJuM6Sx"
    "q8VdE7fcs+I002ijJhrEnPeQ8E8y72jI+JhFIKuQUIDUFY4cJ+Ez3l0SpxhwSyJ3ToYeiRo7U9bIOJPDWcXc7Io6Rh7IFmZMykx3cyU0iigUcgBB"
    "quXLI5PSDC4Gk/ExWiaip10UzGrVVF54Hg0hDgoYgX0JN2QUcGUD3H7BgpEsGfGy2Nea5jzPvOFaMR94q+ivitcwhhg5MTK+3CzI7FrGWUKamdU0"
    "rATe+7yILdrCobAXjAqRVQAXhVE7J2nK0WyEWBS2HKyCwsDlWOwMY6bbznw3/7LwSzpZ2ZSIFmGczuqmxgx3IGFzkKxpxd3ziFIG4UMvyC62Zpoq"
    "VvKw5LSF0wIuxuI0fQWAOGD8BQknIGFBXDIhLhkADA0SZkQnG4ChxSUDgGEDJAyKTjowNMrmcGCoaqQJYJgPYGg0zQ5g2AAM5xGXTICEUVRLo1cW"
    "EiXrEYssIixOw3bvgMF6QYHN4N+wX8HgX3gicZZ4LZs4EERkk4HvrTNEQYpwPVCvy5Dx3oGpSngQZ59mq2N6EfB9LRP329dNhP86qqx+fPTzg+uG"
    "C8hNrpPHQgoDxPaonjb7OtoX3OhDDfatUzpOKToFvfV0XX+4J52WfF/retW7B9IXD+il+x/G7/+P+htrD9hNRb29L3FisE72Xl0fulb10KxXVU9+"
    "WWf9SYDiAyxuUIke8GxSb91ZjAiMfFQqmdz26qWtITk8tFe2oNFQCVH3yqMpGKag3i42U1GWNSBVVs6MOT44EwRGg0hOLMJjg9qPoKcNq9xoFGzE"
    "tUCZB+N5wVCJVYewFrwpitfIKATUSXeXIyxHYc0gi28a9ooK1s1rnC5zsxgy84obhuhACPRcMkpiqv2jTNkcoL9oMblKqUUoL0KcEcoviCMBTa6/"
    "jKw35ufcLTGeBLYmmX0k9RVF4gLlwgl/kiUkDQNYJcVRrtIFsRh681rlzNJl8tryE4gVibOAfEgXHEJXnUDtDMLhHQQCumogr7P2i2GuoEL09WRx"
    "LVNjyFrhmhedP2aLrZC8IGvspMJMHZ1y1MdMFo3nQzsnXbRxApPALHsZYgZO4KcFCi0ehCBmBuKBYEFE/DTitkUMx4iMfCwWF2qXTG9CkG0AS0UE"
    "2TIQVQSWskrw8cAOdESVEGqrQFTjKHwZQFTGCEwIslUgqgZEVW9ewgLc1gtLT7JKTBxLrZR+MEw0PG07j7Qtg1hR5T5ZsKcQUVMmf6gGvmrJVTVU"
    "wlFbZdnzoIHEzXCtpN/l9EXN85zui/4f0cJUFnLCBP5LgU6/tTL1j+7AQsxTVojFEgAJa7216EvgOK8kQYLqxelKgI24zo84VtSsfQEPtfXKMLlq"
    "RCesfxKyDuK09f/CemmIOqXbKXmVEOQ1+9szcgKZYX9RD0ocXfuielW99Wgd7OCEgV1VeK6qAWyagnJTzbgiuyyMBUQ0hJSG4NUwMBXuGKu4HQZm"
    "1pQAt5EIcbZ6jS4hT6m6ZSCY4ljGFIKqFV1cgExSTvLm5R83FohkVM2US7kF40rJHoH2tEqqqmhGuB/UD0RwhNo3g2I3DCRVoZfJZN0w7lcScHGl"
    "5GZ1DolUtTNetANEXVGiqILeZLo0XrpQWbBA9llVbKipTKGoRrfxXRUDKZMgJRoAa6z/aPYBkTN0ZW3Yo4Ah1e2SVGZus88A0HezhW9TVjApD7Jr"
    "VhjGiSr7LuKmTeWEI5usTGG0Zipd2AmJhscDDaQ8j/4gzJIFTZARJzSJ7DeOksJoEEicjP64BrStLNyGZNc5RNY1VP02WNJZvkCxvkjoYQGcAehR"
    "AT0ioEdGOwE9AvJ7RjIbCuYgk1bwKsQnI+iEHtIJBCOW60uAIQUwZIvQOO2sKeMXWKrQ39DO6hHYaZ7xI+HMShK8GGEXIBicMKg47l6KbO/GWHdF"
    "0ZNhgUNDq8QSW6/Z44PMFrdr2XFVkwle+YqgYTL0CjRPPcbii14r0fJvlkv7eIBDM9eaWAaaNXV0hCvX7NK7emvQtjWJNMiVNzUYzetARZl61+Y6"
    "Wtd8VFDDvqa8mrUPX4ii3rzE7ckAIYnAv/dONuhOW7WlUDGORzHesLEaUDkFuijE74exOFzXFFTgZrSNXS7WqDla5PduSqFrsu/82rs8ljkb2Spk"
    "HKsRowcU/Q6QdjeOqsu7D7oHTboArdT/e6OsvjbKvqHZIdq3mWEOrbpQjjfrQsS1LgtYmFU1a1QAoExQKVATlr03IJO/DgxsrjEzXD4fw7JXDVU0"
    "RUN1PkzYHoJlGmHTdOkeYQVzmMCqUWICzRqSkc4TV+1DuR1MztWyLQwogPLtYwniG3OL00aTo7VctKsze04BUAOzBhldx5AapD8XKqS5+WPjcMoY"
    "TmI0Px1QL+rRR3pofoiHl0ZSWaOmdDVQwFgDK68DuaoH7wSwwtFb56UVAojQ13V3hZjUaCBGG40+QtPD8Ok2fJxu0xmtQvAFSAh3r1jgJpj1h4Wn"
    "yjFyOoUHkyXmMpN160nntprxYqu5VsmniQVieLdt7FIZkxvEG661NyQvbCMmIctk3KPJmknwjt4ZKy8+fG7f+AmkAdLwtYAYCpzb1j3sIGGtXlv7"
    "WlNvPY1RXbrudy3eK2tEFUSPko8y9GyowSYOm+VhxkqEsFPFErRbTaY/YxqY9U4FcKMhJuMdRtmtZmL+Yly/wYrmaBnfAHXIi+EJXU+GGZ4gRITB"
    "4T/QtuKACDfXpTYA6jNTQ1HtGoUGOuO7g+JFAeVvOSg0HMYaDnPd2Lmek/hyT+xb93SuDz/XPZ3d9w1Mz2tzDPX2eFqv6F29PbLKhcNaPF9oS8Js"
    "M0wwXXmrpwetoN0paFTWJGCPiG6Lry7TXQCVaiFmHwWoO6p7FKzQHLKbyHvaeHB58/XTuF6Zx6wSuCZpBCbmK7Myw8NComiec8/aB30yyHc5QD10"
    "faS4ZskUvYn4mOtowgFZM5tJsw4mfylehCZ5L/SHL/6eFTz83u6seHM80Yw6UoItob2Aa9y90IvkkGlEYp8G2jZWTvA7Xrd3xWPtlp+i9rQ0Mssi"
    "S7sUYtLCb/s8lpmLdvo8fPqq1ufXhQjvWmrLVtu1r0pWA5PtIpPtomZtlnU5atI+zfUWibeEfmFZV7m75dj5JO+WpDFF4mJpnUpPhWyIMOiGIkgz"
    "9g2tcrHON7u/vKtJt3a6hUG7beFd42zZxD74pV1aXuOdu/niV/UbAL59T5O+mpiJktuk5+l30O7W6gz3XJVneu1XC/V1fuu7ebixXTywSekGwv/I"
    "stSHryv4XUgqchXpQn3rSw+Wi9H2q5aNfnf3Ld73OZwN73i4fIVRcgEukZc9Gpt8ibU9Fd6Krypvfbyb3PU17U++ps1XN+vjt+RbyW+t/+xl3vNb"
    "3Ejw4xO5cIXX7q4wjspZxOag5bIurOm2ACIttGYcu/x9t/ih2adE3ezGydrqbRLDiJ3fbACLd27yx/0mA3jFH36r93c2Xr+44/IV7utor2qg/1L/"
    "zntOxx2LuyNAs/aBsWkV48RcTZgLy/j6d9749mQTKG3cLoaF9pg3qD6fDoBX9Uq+9dr9xwwDfLWrjwDc+6Q77nXdI1467ccMBPfdzJZ7oROmhQoZ"
    "2WnmNGl1XcnAd/wxo6GrGWr6dZbwx4WV6CFC9M6Y+OgPhZ9lTGg49D0MCsbCata+GX+GUQElB84LO2rT9Yz4yUfFw/hoem3gYi88h33pUtduuj8f"
    "c2CgrV9reHjIdAJP/RwPjudDpLGoMz9Eg3/2cRI10+T3B0t8GCx/uwmfg+VzsDwfLOlxsOTPwfI5WN4ZLOVzsHwOllcHS/scLJ+D5cXBkh8B7udg"
    "+Rws7w6W/jlYPgfL9w6WZoPltShbQbayIFtp4q3IVhZkKwuylQXZSrLWPzaD/faz1ALefh6tiNs3UEZDe6rqQt8ANXXgontvXpt+bEYkd45XTZE0"
    "3tmtQ9yIat7ZHS+7kpr39qfrvqzm3QNZB/KTZp9c1PzwA0UHyk9z4JKup5hSZOUZBX6qxCKLZH1cGZ7mn0MSPvNUAu1WDLULxtubiiiWdU/5MICD"
    "Xq9VUk0VUf2qWeCFd3TkzSSesQ6vSPTARbigZ0Ffh0KDUXhb0eWqy8N38JHe7OE+2ZNcqdsFTDmqgcNS5K0WJOsbWYuI7HgwOtygIhuKGenBFtRL"
    "rOqMlk8P6iX5F0AheBcGrq8iCldvFK67GX8ykUPpqbR8c22GbUfXyc53plyQXoMpfFXSJRr1G4rr65Ep4xUwLphSVGjI6l/Rfq86D/lg4DX+dDIO"
    "m1xvrUBxTdFetFgO1TCnDg9ul9t2QkjcNs0IZkO5naglEeWa6y4JHRSQyu3F+GnPpsIXOe6/Zt2kjHkhY16wcn3MC5m+SjiIxzYmUkycJVgfkyom"
    "TpN4xwUquEAFF6jgAhkySNbi4Cey+E0ji7jYZ668Wa5NUk9Fb7aZnxyoOoBeU1OvJ7drU9Tratr15H5t9oGhZh/oTw60JwfGkwPzemDve+FA/yEH"
    "5uWA86qP3fPV3ePF3fnyz7YWw9fY/fqn0e6XL/vhGJBZSk+nnaii+o2xmsQRAarqFVklieNUKeR0oaip8vEk2JSEmKpgUxNEGsJEkRCpWk1RlwVl"
    "IBuMIKhRhYLSYHk1U1hnymA2Wa1jhlRWtF4lrgHKAO863114n/azKBYY1HagES2kxoLcaAN5whCC6EY5TDfoeZoLFGQiIMxFw4RMB65gzOIgB6nJ"
    "WgSa2ILaFukdAJJbVqUChTQCWVHVKHBdZq3uvdCMM5VYJgpVi25VDpFKF9MYzVlWuFUeDUV6tUVCu1Ds6CTB08EhsWwr313Fg70ia4fMMtZyd42P"
    "amGHKkPdIs3eLP/aQaYPimERnqAqSFAPRWIgAwUwgnZRxhTjuoiySRq+kzex2bxuI73l6xqoNfqPU7WNtb9XgV5megJad5l1VYzTdusEr872jy4l"
    "c9u2W+MAqiiqAvAsKhsJ2G78bW6zW8rW9k+CUCtAMvBZDwA6+TtS1GyCXm7AdIHPgO15N1+GwSImq0AYsPOyn2ylsAEnd/y4YkdlhSwp60VWDv78"
    "wVE2ri1H2ZGoR1SR4muXhcWUP/XkwyrbvqkHmLvfbqUQM2uw55mrrnAzUweFsl+Bq8duj7coEeSkZtvnZnoQc+E4tWZ8Ct1frPOiPelvRUji04fg"
    "o9lWvWjnKmgMgaoy+YBEpwxv6vFjh/zEGtVoN7aSGv/BRlazX4jNoma/EptVvf3aem3K9eSmZh/FZlezX4vNod5+7bg2/XpgXg9I3etoXjzQfuD+"
    "l//Dszf77sfbB55dkHr9b0eZTrq5u0DU43tQiopWqfF8Nu8AHtWMprSJpjx+wul2hTqCFTDxgFsVpHS3TdpgJUbO2BTqgzAsVlkyBGcmlJlkQ4lR"
    "TaGrAXREmuHFRkXWNZWYQCthIYpQM4sN4Q0F4wM2XRatgeiPEDAK+AHpBTWFJWoEedQqcaSXzN/UKmCI6lAnXWjlChh3YrkmyDauuK0LqG2jV3gt"
    "QL8kU+WW8m2RPMxgFRlD/gtBdf2J4m4LJhmLF/q5sF6gCQNk3raMythILwjGVedqh5vXcue9yzBcdnAXD4DX2V9PNF9nJfZhrXEzgT1/kLkHQeWP"
    "a4yMIwrpdb7uQbCl0KxqxKKLFpGcBHCTP40RxexJQAK3fgC3eUQJV4nR5E9d5UYAZY7BFkRrDtEKFWrRBENqU+Ary4l1CoF1xuDzsVIsCskPNUVy"
    "+1lSrekqo7+VVrfcateXuarZwoPp1A/hFxxaIekZsnqxAPa35TD/KbGPULFgyuAXGbKZHQmIvTm1iQP9yYH63gH9qet/0KnYHf2YTkxqos7EWVlN"
    "upxbrk1UD1WITb2sXlfTdDJ6+KNTvXrZN3Wwa1dU46did1ITr6diX/becSBfDszrudfqfXPkM+LDbqYyey5oySxe36svaQxV1v6iVLRaXi2qGaYF"
    "5pmzJi/MzGQY9MGSzfpIfDXN9ZniWu0IBrm145pzUc9kUqic4Svn9fWgNeUSzutVsZxIx3FGcKom8mgSFW6mmSUWj/BMo4A8ozCDEqfFoiuJJa+I"
    "qTQLpyS5bHbTuICggVttYpYurKCgT3uV/P2em6HDmk66iE2bnuzzmIlr81ilrEm/tdtWD3XR9nDbUl3xSAC6oqj/DpxqO5N9g/3AmuozsTcZL4lU"
    "VfCa68rYSOf0GjmlNsY/wulJua3LIenFUEanIBbn1caIBbXyt1tN5SxJJbOhmESTjPkOPXh4lfqve4LsjKxGSzTnU1ErPwpD2LT4atX4b8bm+tcX"
    "MfnMGn60rKEcvk19O0vDsqjZFinqSLM7QP5y+EF/MnY103fNH7Y/+t/df/zhn07ty9d3GbVZ1eTrPnA52vUU7JPw+HHKPJU8D2ly7EpqpPUJI4+i"
    "Zp8h5gg+RLJeNBqWiYkiLN/VK+8AlPkeMmpX9FXVS2/RnWDcARWHetiHVxVtFt/X8LKoU6Lva8gtYMIcarAPkywsT6qazInVPCCTmtsZnHmIDj2N"
    "cT04jJcz3G4mIQa8grxgtvRj0aQU5DreRW2aojFNy9tZpCWa0ENheg5zfLGASpTAfGBAhSrzQUhrg6zOJBrkXJBEA98H5jlMjiF4MukJJFTlxpJZ"
    "xpJRPuU7KFJImgWeaAatBp3Dx70KSxVhqaFgR6YJOQSjQLOlnH2mnxCSOFS3n5K4LzIV8hgJ4ibRoipZ/7IzG8Y0WRDqK4zcIJCTFevBZ0tWYL9N"
    "zT0tSD38ygtW7+5WWezCdqpkgWCMyx4stjVkWVmYGm2WTO2nxzmwXLLoWpfbeSYKH0Zxq6TCkSiXpS0bJXG/1WMHR6IJtCvJYzrxhs08S+hJOfup"
    "B8PMYjibYXYyydyWzJlkp5ikCx+6GqCzyBp/TiP0yoRcEmvM/CfdYcj13yJkv9Y3xOS/gDtdg5UINCpiM8WfnIrTZNEkXUaXEdUoImSX0WemgDtD"
    "qEWGTsjK78ApvsQdIrPzMJeskJotkJo1wdkGwdkgn3OXnd1K+G462Q7nc+sPuQ2ZQj6Wg/RCT9wzIVZb0PabWUiuNsop3Q0rg3T1va1o580sz11v"
    "3+RszcfIYlaGyQ2Ue5slidt5zlRrPkP4jLTFtDHprQnpTngjhcM009qMttE5yfzbDxd3/mr2qx7WSvoVL0bvzX49XRq8qk7zEbwjfyNRu99gChEt"
    "jmKhVbDQKlhoFSy0yrCFCI5ioVWw0Cq4VgXXquJaVVyrGmxxAlyPa1WjrUhwFNeqmu17nELqdcHHsvBp8RkBHdu1MGfBvqamMDJRkrayb+ZxOeg5"
    "ggw1IfzZqOb79j/8mag/H/Uv9/+dOq+qKTq56AN1fYys3lQzLvtwaWryHo7avqoD6lxPsz/y8B/9ajxcm3Us7x48ilwxD1L/aarpWhJE9ZIvJvrt"
    "nRXJdbmlBZEMLK3XtZmuy4q9thhaUUw127zgtMb0fUetQxOQzkpyDvFMiuI829inntUCtC/YZP8hg/VInVvGKLtIbC57OwwqJzochHtRULLR64jx"
    "yC5a2WBO8YTKnfwwhB0Ze3RpvWLMriyUnJghZLBxsEG52Y4zwiyBzbxaPSUB5HpNCQJDJ4HhKMNNt38aRiHzcCdwer27TFy2dGcRDt7Wm00QeF4t"
    "oTxOW5STTXYRk6FfXFNkdm2F0iwXXHgXioWQC8PKUSUX6w465nV3TmSoqxiSSdAsen7M0Bt91J3JRB+nero3GZStDzLEjRC2Hw5Nzj/L7LuodWXK"
    "chLKotoRcLaSc2ZcMyt6aCpwGLBNsGKGSE4Z0pOZfLFhG8YDS5ajHGJ/NRK/6ONdlWes+tq49QC/QJEpgGSBUpcTz8r+s3gmwlQhw1ShwVQhw1Rh"
    "wE4hw06hw05hAOkWIN0mbyezfLdchNuoFyDaAkSbgWLD4fOUgVnTG+Q6gFMNj5r/U5fxgjtqxsOEIR7Ish3YsZ1IcVyQYrqAwmq/aMmZDjcpOnN2"
    "O9b9WDSnqWG/aN5Z7Fc6flX7K9XOrHYm/T31i9bv0X4F8/6czwDqq8Jq39T/8tcUIf9k1P0ccPj7CkvSCjF6s4DHcDs966CBofHa15t6Cwr1BVc6"
    "MmQLBfWqU9Bbr+1RR/d5bpBsZ2Q1f/tp8/n+fv0z5fr3y/Uf71c2vcuuo9U/w8PnWM1cf24gNLP++szew77hNoP7tOPCdTXYl/3KWS/71Tz+48Mb"
    "2Ncm6+OtS4IGYaKmBtRuAOSuHrDxOvoAi4GIga03JN8IHTAXzHEtBI5NYGIbQmvUoMTS2UvjMV3eZAPojtNDxGTGZadYcV1wsor31s0q3GOwhUiS"
    "4dcsKhuwTrpmtgeFO8+yhMoShGHIairAGhl6pIlWFs2sMGIJ4AYlbvL8Ge20uCexYlYwdZt6NJptMZjaFEfd5uxZmW1avMPs3f9bYDi32RuqMg2d"
    "AozlGjOtDJwOY+M5Qw8GPsWYfImlHij/CBa5LsTkjI9WGXVlVqYwNJrszrh/e2dUtNht9ILj5ODH+epFJlqZWWcapzcCLPqSx83NusRH+20Dx3ZU"
    "2LpXViG/Lck3a3taBCXdsQS4e5VsJY+t0O4zHSDx5LBtrfuhYoJAcJgN4hZ+nm0JSurZUKUSC7y9DGknJ7bDTCYapD8oLg7umXutuzNohyVXhSXX"
    "BHo03JgOl/UE9FiBHidwYzpc1sM7ZlwWCY3AjQmIMQMxGlYMb4y56uESGg6UmA98OI544gkGaR86HOIR91WDcfPAdkJzBG7JoNqwX9ls2qf9ond7"
    "uXi3d/uV7RcAH75090LCRXWSxTP0F8OL8O91QxK0by2R0OJgsz2//IDnr4W5h/bnKPL+RREJ8hqNeQ0sW7ijY7uwCT9DMKawxAcFGZ5DUafAZQY5"
    "repHbRMNHvRZR7sabCJmsP4HXEvfP9C+/xXp+j+GTsnq4UPiPbvJVspqon/w5Gcl99CxC+CvOS5R1oVpaor/p/cvUdMb7Po0+mzJemnF/dIK+aUV"
    "6Etmw269JCwqe5eNVqOAPUFpuGNYYfmEFRMWSWBfLgrdCjtGFP2i1BxuIqivQdY+KX8/RCRo4iSIS2pch+2tmr13OMWDpjEeKjQm2WtNSIEU7Uj7"
    "Ttp8DgatukWzqiKTfcGZRHudaoinKx7ZWBiLRHISZEKuuVlRAxiQlQAS2JG1C+6QWi3RHeUhX5SN9zgjE/FDIcYh+/hxtWd1PJkNaDK6CH9Nb4KJ"
    "j7uvvJMCijiY0aBus3oLiykOoyBMfjaEE5EtJjocjMmCfToNbE/FD4Pih52B3mCYMLH6udsNyASGyNtiiQUqZhAmtOStpYW3ys4Q6zBJC6cpelZV"
    "T7MJh42Ryb0vWjP1L6dc54eazIUJo5VRhMikuGUTDFUi5XblgHqpRWX6fafkd4lFZ6wSZmKAop0QdIuzVEJO53s20DwjUHQw5mdinUQ6UKd7oBYr"
    "c6j6SFOrrqZsej8S6RHrp4gofMQyIBazK0LauhhjAUASnN+IIR8RZY/gocRq/9SKpAAhsWSJWCFFLJEiBmwEYSRipC/gOY+AZQfwnICc8bZdYAPa"
    "oSClp9TnzQJ6niJ3Y/p8BCDHkZYeHkmcRySxOZScRwywOGoc9itfwCNRozMqYDnDlYOXM3eVKhs7N/jqIWy7LN3HqqIXlLqU62a9Rp+L1krdRuUz"
    "mBpfhKkfzKz+K8U5PwxL9mPWFf/dievV4rNXfPaKz17x2Ss+e8Vnr9kotTiKz17x2Ss+e8Vnr/jsFZ+94rNXo/AaHZeIuAuLVjx3qxpEBaBv0L23"
    "9peFnQooUzgD+5r2rQd5xquSTlm9jEI6sa0iO9iTq59Q/NUZcYmiF0716pMD+xX73ei9Vn2O637btw8UfdShXtEHefjDzz5m1Jtq17fX9ZajemiA"
    "fQGMu3poAHeLYDB61dHygYEROVy3E2MSAxDf8ym1v5iFLqFQs3plV1lPUU3BZN2lSeNKp93Z85N0DM7zweN94JY2Vg52gx5B1X9eu1MtVDOpdYfA"
    "WVRhDnzB1uTk1NDK2CQQFWmgk3irWyENsKRbSkVLBz+EIDOjgOsNmRX1SeUcBIqAjG8Ym5NHkwUZm1LThdTQoYQ0QGs1bmmlKmu0FPsUeExMwDcD"
    "xlUkTDfJQswW0VuQYsm6TLw42RC4+ygHx+fOsOwkV2YLk03yD4LIvZYXNdgzBYAi44vTSJjOH2R5SmXhNTFiYpTyYR8rWIJy25vPuQOZnUTjZkUz"
    "XboehdG/pPIjG2fh5rqCnu7esiuFkPFkb1bCxHzo/nVJpuyIVZYUiv3ujjW6MERQRW0TPvRy2ap8PRdQCwoi7phN9dI+EUAdpIQi1gIRBIMI8/QI"
    "DSCPTeLyFzvzfaAYjwjlBFBMb4CiRSj7O0BxHEAxH9nsiKhkuhmMc16lQ8R8QMRi4LBfMtHxkl+OlzhjPVBhAgW2oJjZsHk0zkB/U3q11WGI2qai"
    "xLswa/Nlg44mvaKfbNpd9ZzFRsjvQMH0IhT82p7vt58twPnrqKD68djwg1dYCbvN9UCc+WaqqQNyqaD+LCAxuu/r2Fw/sCuPvquDDd+0CWJ85ZLc"
    "DlY1sE3EaVFHi28259T3pIPYv/54m9qcOqVcXz+vr82+z/6jDup/teoH92lt/bmW1KvqLTiIM6KatQtNUa+rl4gfrZO9ZwixHUjSEdi6PRj/0xXF"
    "ogQjTRSwCYBlFfGMSwHRqIJdTRTEXd6VFdRTY8VTqMHdEKyTVNUUo5kKGiHIs8CJa+411kYj/lQskhdFL9xOypWCdShoRkJ0GNyKUo+rzKhWI+hF"
    "BewiPf2iYnCsMw4iAfYbEmnO/wsW4vPgXDJvUCf87bjcYOEL+HrT3lVX1nawyIW8vq6EbROq8iQ4c7VAoEWBuGpXyOKf1QJnm4q2Y3BJ4TcPIRmz"
    "7L7LqApzlkGRPIojJqI07gtKADeGmqIw3AOWolCji2Fb5OheWF/PiQ31I1ml3KhOI3Yft2s5duJTpN22fF1GFtjCcbsCxqpd4m3bXBeG3ZwWOIwJ"
    "GI3/F0QH9Owu1doagNISDLJJ27TfHC5ZXG0CNA3ApYW7LDtcmdBtAE3FQVNFWIigCV8FpnUNrlmIEhG7aucD7oExEDHuIgZoBCXVC1+cDtiR1p0H"
    "EXAeoMnKU9oRV7OCks7SkF3wQbjUPTvL6JkHtaLBni5RPFdtQaKYMp5NUukumk5BTxds4b6gA96cr51qtrCLKTI8xUMvejZ8EzOP208RRPstibx8"
    "dEVrYpyyJs2yps+y3ndZERRvwFUB6xn05qpmbcb1/IpNvbU0jOs5FnE0qle8F7B67C7yFNkJ62+E4sfsrDX9T6jVA4Fhcz08ZxcgK9rE0fVYnVFH"
    "6+1Eb8BreH3yZjxDdGiqgznoUGU1Qmob0O19wm3lEZ+FO74fxkF7iCR15SmrgAzkPyQJZ0Gk4RXOlphUnUS/QhiUynflJTEToTAElLgNYYJW2oOz"
    "27SsS5DuyxDNrclO3nV913yNjIzpr63HqDH86ZgTBVwms3uIGCBENDwzaNGhZMlDL1zYFDQkGddj2ZhrzEgm1u6Ou9fpFqtPKGKaUZHXCHTDIkFR"
    "lbiBijLRsqik5pkqcRV7DxM06mWnBdEiCw2arlC6p1POlOEWV99Jd4p4AcI4k6oT1hSL0SWV6A5Ck6qmKINICWivaCAuqko8RlXx1rOiAZPZQ6zH"
    "8uKdI8h+2+CwWI+psgXGfNz3IcgPwsoaBitzO1TXOn46GWrGTPNc0maiOWTLFg6zN4fZE6G3COmfiLT2RiMRaMToZYZJOjBJUSAH4S5hknhQzRIw"
    "SUU4px3hnHwgk3mEcwLa+YZw1g9k0oVMPJxTD5JZF73MAzmVZQb9nh2ueazFkpcGK7d8rldlnGLhQ0G9va8pxte1L/C1u+Ff2SK84SnoeNEdI1pY"
    "xUIkFu5AtCNZ+w0jNJrIJvQBKwiVZT0py3q+ewMLE0hCA3BjRGfvNQDwdaCtfa2ot4Kda6uih2r17vuKF69XMDqvRWtWRH2QiSvDuLQfa/SRSbY0"
    "6nqsujpAtscWHmBkRFigG+oKxWLhcz0L50nWyLb28zWJRUbAfbmZ9PZ8+N4/VuqbRLZdRFNbNCpAksKi0QCY8WeZvekkvjPCXjR3x5j5dn51tzcQ"
    "l0OrLhRU11RaV8qnrmFY1/iva5yzF8DixYVDL3oFGEYl6sSGX9XoW0MyCElbGJ4w2DmCDkMpH7cLSJYw8OXzNJZL4jIbuQwoUqwnXAHxA7e121K+"
    "Mqywvv2mdbGeUsi1GMk7W+BgahgBPN5M6NOVyjxn5WTnzqVt59I2UczBFdczl7JBYpzTaAZ4OD71sYsvSoBHexx9+6eUxkxdn7pCQA1WSJBVg6zF"
    "OlCKb2bwbvBNi2p8uMU120avIkQnorZw+JCLkUzy0B6eP5xTbLhkgxvRIlMelJpCdJmiMMnAHMpYWdFpBDJUq1Z74ETj//tI6Q8ys8k0ZYGOME4G"
    "4Yar102H0zcXB0GwCh9jHtWRnTSV4OPE9FbfGScvPmXwnf/WzxqNkt4IqUby8tB1fzsyakXN+gIVl0dJ3lSUmmYfXRWKfUmDzR24bNRd/eMs/2QV"
    "EK4AzeFR6QSSDfAPq801Rw4oLFcj5yXWpiTD4UPPkKaRYTo9e2TAR6Kbt4QNEdcQ9shZZqTMh0bkLDRlytAZBdvJLWa4nieZXhS6/ebjQiNiriRq"
    "WJG/gB6sKrL2FR2ADPIaGXPd5NnUoNAYYwq9pma9oq9XdPQOzarMoHa3GGhh8rna8qfQEQYBbMIUt2IBRuoKVqe7W5hAUImPiSmX1O6DgW4ji752"
    "DyZJbZNMv7k/nk0wzl/BYh7TpT0gBrFIQzzUBwEWPE8VjxEv/tgjQY65YS2u4rrVCQVBRU2l1nVWk+Bd0n1/1K5CyaSExm328FfDvFBKyGbdt97F"
    "i7A45up/6jlQBU6nrbNN1CAbwTeZYoHpFGQjecx91+E2s9LaYDzaXLEuReDth9kWcYUvRyspB4O0ggBR72k5bSOYPr3jr6p5fkXssE2R990dft/M"
    "GRkEinW7Cpi34HBC+gpaWOtALeqtAxV2ibCvgXdN3BbI7uEyLKeSGXzo9yDIWEkGQsAkKhPVLYzjFYeYm4bBw4j7uu2O4zIlXhH44+bGq3dQJRoo"
    "RAF2d4E+70NlbsPIIc8f5P3Vr+9XBoLv3lF8HR9srp1OvW/lUIMToHW2/kZDHqirae/e1EjH1GbxOq8gAJOpW44xs1CAM7fLkBRjVXUCf1D367aG"
    "enNnx/W7i6bqbidO6YkPcJP4twBSA4jpdn/z0/v7qr7WtwH6X77LU1/UoS9lVTP19Sz6jt7obw4x5chOW2fuafn5ne7XZ3PVim8qeoBpudhiz6fl"
    "xqKPbpFUFAIbFe/Lt/vdJvPxzSaYfcS2/Zr8itvHfS/8ND7ot9ruOtryw+99u952GdnjBrd9z8GTg6c9xgLUtdcpI//wMfDMxd4pkCjAiRYl75S5"
    "HPemSbo/GNj/oIEwdN5umh7/choxT2MAByszeToeXhUx+XWMBxsFSQMAUkBr30hEuAOUyvETDgfyec3SJlv8J5l8QAtGwk1QUf07h8N8r9mzRxXy"
    "MzsZgv13BsTxgEBd78cbEGjbTz0ssh4OUyMCdVjr+TEQioXrzfcggx8+ONzPMhndKFIP7AwOtsta7qcaIfu1gBblGCbEF5hgno2TdCl/N2Wgz4Fy"
    "Y8j+246T9tXGyfDQEjDo03ESH8bJ327t5zj5HCdvxkl6HCflc5x8jpO346R8jpPPcfLCOGmf4+RznHz/OMmPOPZznHyOk2fjpH+Ok89x8qVxMmyc"
    "vBZPc+HXTweEDyckgRZHTR4X16riWlVcq4prVXGtKq5VxbWq3STWcBTXqpqIBq5VxbWqw8TUTHgXR3GtKq5Vne74gMK7cEfpBA5Zr1339SdHsTme"
    "nDKuzcOB+eSUeW3OA5Z2CMcJvufN3nht/Oed3ena7BO+fCCrSU/2/aAD5fsP7KPl2hwMQmelJyOGu+j9WartEgEUC9jO8rveKV8LofrN/Tc7Cwno"
    "Uu2s9M1dllW1lUtS/iCp1/lgpiaWlwCe5kpD6lBTCglNCglTNX+FnPoqzht7jQx+GjMl2dpT4t6MImgpUGV1m6j+sGYA7w0qiU1Luha54U6yp4Lx"
    "qAr1gYPNMolTTTRODUjAk8RNpOJRH8nelAyc5+jErfvHTZhAKfPNciwF2xzyPIbv1M2d2rc+3mkrWw4GlnOEnbAXWMOYD4GSwvpGN1xx9Vvo/PGY"
    "60dU8ncij1eW4riGTCOvJz9oTCTVRdqxzDSyE2sbaxIC6xJciyKS9TbJmyuqWyABxgl33DZWmSvvGhUhPJtKX2TK/yYswtH+HEKjBRfIaueStTiI"
    "C1RwgQxo4AIVXI+Cz1bwPllv97Fr79D+5KoFaHHQsAcO/pJ9YW9b9D+uZUNcBGj2THopafO6P18P7n27ieoVNfl6crk2Sb2qplxPrtcmq9fU1OvJ"
    "7drsA13NPtCeHKgvHhjq1eu+Fw60JweGDqA31Xz5QP8hB6YO+ASWv+7ul9/9ly/E04v9AM3GFZo1OV4FmfgkwbDKmjEKaGZVezXWBRJyFdK7g4Eq"
    "VCG6IxKRlVuj03u2SCWhCzYFqjMQO6HkJD1xpnVXhBMdDYGgSSRE39om1NOvgMcX4sV6WY4KmWx0KEo0rdWhpdGNwYjeoFLuehsmC0uhLyzs3VIg"
    "aomPChkUhEIajOZeQVJoSTZfiXRnkKtQJEGXV48RgBF7+uVm2jl0o2NNitrS3SHSMmsaR2eQcBmMnpFlG5bkHTZZA5ZE6qLXblbPdULoEdHUG2R6"
    "VOOCTfboeVtZTgbeJ3uQdOus+Bj3rF6lpi+NdLeLb18ckmimYkv2YfN+wQ9D+CKyOQlCkUfZFAe45QncNXhbb7u0Dd7N/L2hLajNgLHXUlfWQ9/c"
    "1Dbft7mtQ9Zyga5eiNAJTc+SWFUJgppudTqDMNRLeUwSjWUc3M6MVSVCz62wSy7gzejtXi+VDiMIM34wA9zO7YJaGZNZS5R4DTANM6OIwVqa5m5i"
    "lRJh/RTtXRfbmyyx16Zq3i69EQiIZanAbinYvHVRbq6I3SQM9lYnrNxd7q3cg5ahmcvQU71uXB+CXTobW55jsI62qeH6FE/H+QzWv1hg9rotVEKE"
    "JiFCkxCh+ZT9+jTG+lmjpELJBeoRaPq1aWqwOdTso9icavZr12blz34l9kjydL/Q9iU1/oONrGaLpWKzqNmvxGZVs1+LzaZmvxabXb392n5t2vXA"
    "ULP/KDanev2LB/r1wPzBB174H/vAs7fbn5xcnxywS/IAPrMUkSpjgAz6VT1em/yBikQHJkXvg6pLGLgbrE8mnkwsO0G5clXwDVUoO+4GmQ0o89O8"
    "qdMQYU07FjZL96wGOh2Z7Hco/aNGCXYJcA9tVgCRKUQGjVfUsk2rYBsseYX2LZxMCQITy2CJBDOFQwj94EQQ5LcAhBfUZMqj0fo1q2kCd8BwVc0W"
    "d4ukZ6NBbUwxqJaF1wYrrCDVhqq7blBtUiOXZrHk8kLlwtj+VAio1FyhsUOiNm9WsRZ9HiJl42glO868lvO5HZqhqo1wzOs6I/trEd/ZL+g7TLNj"
    "WCkRvrXbtRY0EcLNIwrp5iAecXStQS9B9yrBctt+W1lQ7apY2wi/EutLXW0tUe1gSDnfIFVi2Xog3EqEXP1U0WedMp1agyRQMhsWu28R1iol1iC8"
    "NBSTb0+g0hReKlob5qsGWZc4Wb9G56O+xlCPyVovdorJUK0CkfinYdAXC2p/Kx70X1VU7COGhYU9Osr80axvMjQ3+5pueleDzaxeU/NwYL9i/6mm"
    "feP699CbavY7sCo06g/My6nm9ZO8d+yT/48d1ZYkRK2X1GvXJqs31HS9Fr2pZlxOnvyxYzrV9OI9L7PPTGril/bbn3jQkE+KL2U9PiIfEHw2pPOJ"
    "QIP1wOzbaYuJOb0zMtQsb5aZN5v3pEkczWB1IufvKtNMzNpRgZ1BzyNM3cOCOElGkJQZdQukzIJkRG0Yq6n0lERcBrZIkFVdDz9QOSz8AqIHHdox"
    "G2dqiCHUwgBLYaUkFvin5H1ilTt07+m/mRQaGdRlxfQbj0m3svaOTpxdgq1JvkoeOLEBODkZNqXnrmk4r5fO1GKJh/SoxzjOlN3kZOkGaYlxDtMz"
    "ovrdRer9GuMoTKNVptcsvtE5gdqPywQVxig6J9GJqdFiEYpHFE2O/VSHp4VQ1Ay5zYSmQqP5jJRWC4juDHW5juktnTWEXQdV9eNjSZrNd68Wkf8G"
    "DK9/BZENmUjH9cWI284tXTZhxwFRRRlz2C4YdjQdHNpX1fQXDzQdGNf/uI+epiD7H+73G8/3Zruymn0GpL+qmqLm8LDTJhp/4qTLCWn9tZTU+I+5"
    "lNyeWJVUBfQ8WtfvQYp0zSCo22A05SMitdIW1rW0A5eJ9TqvZDEpOqkTnE0qhY2YMCiaSAp9hKcVxkPDMnHRxzmk0P+EAf7BmYMR/T19ZK3ospZ1"
    "WMx1heE7Z45qQfUgD5Mpz71MBW6u1FzrEoW5p19zvE4VXp25hbdOx+GmQLXt7w+rIg9iS37sODa0UtrOxJl8ismHvutToxKRwevK1VJnYLoeIl8m"
    "4LSD0EOPeteI3JHmbSjxEDc2Y457Ua8zLkH1wyzi0ThF9xCNiMYbQkjiaRT4VfWBX4HZ7S9lZfUrjtei/UCsVs2KdT3PC1wkPcqCTgHTaz3nC/Y1"
    "9TJxZonaSr6Zoeg1ddS38np5HjqorXp90XX/6W15/Jn959P5mqK3k89j1nn4DHtf18dHr3hvHayC1dpzXqd9rapeWq+bbz7F/nBISRY1mFExCQ/1"
    "0HRNtWlPur6JadsEoOd1swgQlMvmM5yDLeCScrvgF2ziFHXMPMqVqE9bDd93IIKuCJbHlumhkcwTy5mhk/LKZHcOGZolQYBxUi2j2JPZhG8G/V+b"
    "EQKSJv4q/9xGlVXI4nC6R4x3ykQ3KpTLhWINtjLcy8OwmkGrDGbYm/LqVYvCYj4dmOlNZAH+Zns9yEUhvDuyXNK6mkBF7GJxWn9FtNIDeq2Zn8da"
    "3/iKtBBrtLtLxjLAXEgXoF72oOMu9GOGAZ1J3FNtKZ2o8U0PNedNBIugc33uBrxNvh9DktoI2gdiNQQYKa69+SSujltVocGF2WR6Idj83kl6Af2F"
    "mteJVg7bjsMtNpxuapCnkD5aCXe27YZTS3dwOL/J2ZsjbmH+vmHN27HWzQwcN0KeiLWv/QwPDlfI5VIy1xe9yXouEE0WUFWkN8uaIpP7A8BjlrJ3"
    "6kAblzqJ3RMtQBOJobt9gQqErwcsOQrkrwcsOeKDJYflfCyJbra3AFXN7Dzw/juwWwdk68gg0QLX/M2A2GTYEeV1ZmsAW5cbe8noSxaexv+iB5rd"
    "ZjfLNVc0k9SGocfVP3ed8I929mmY1uxXtl/pdrqo0SSEvrvFfuXbtt9d9xoGIsN+tdv25NWvfNtebM1fgF+y7e32q9mvwl/PQOir4je/RGfbDxbQ"
    "+CRIhx9BkP5SqVBaEWdvFpYYCD1m9fbm3376YAcb6zV94bJe1Fv4pSPdt8BGX7CjZ52C3t9+2tQZ2XvY14Zepdc/HtArHv7S/g+RB21XVbNfud+r"
    "3vAsapJfjOlb1qzd69TRr5ds/bURr9dNl2z/q6Fe8Tf48EnXGQ1x4apmndsAZgFkYVQ11XMsi6VAzd4zaAvkCuDc1QN0fUDhQP9At4Cza+Tg4YQn"
    "ER4+478+MbVNylhWFmvSP6OKoNoJCdudWtbGOSVbAGGgKBrpoKtHMxYAjcneZvzHDX7yFzonWJudEtjhHmR+m6hyy8RAFfKrAn2NJElm44sc2jyo"
    "s5MAdMUNJ95D5h3RHoLDRhFdRJmmUTKrSbjVbhElz0owU5FkiELOgQO8TvYpIlnNYN1UE+Tklo9ki5ukNJnkDjZZgbdgxA2vhhrG8pgydptskoVj"
    "sqH9i8tapHtWsUy4J8YNmNiwsOXCJfblBM18ZPzTUSuUjjgWtG+ZvOjM+mcmK4LiWeZbG6AybbGsSUKl8yYjuJNuexCU3w+CdOlqL1bOnIUZnonE"
    "2I1R08WjiWySRjzSGog7RozCiPsaEWaM1Qg7lvl3x9p8ONYmmJt0YLwAdBeB7oIwntnXuGOtma91oLsCXFcOC7YouxN8X7vlDY1raZjUUVw58Fu/"
    "YDa62wYDZMRe037VA4LRvK3ZKQJW/QKlgL2K/Wn64JY7XXHxArri5js9cpP9wrF0p2PumsQ6iSewQX4G0GJ4EaH90BJ5tDiI7s/pQfvN4o6ffNPX"
    "45e/vArxvEZDXsGovALH3lv8rAiilieb0YlIU2MTtaFVDUpIB5lddsbqhfWqgC9m1yb0wddfCnhV0WbT5vrJeul7++v3nh8v/8A+Fj7R/tBuXXDs"
    "z96zDz083+61sHZlqh+zpuuq7OuDJuuD70uwN7PeZj420wrDpVW97729GS+g9ArX0xWuW13fzb3s1mDAowcDBYG+sOgtEdQ+lZ+Zl91iooBHLDpq"
    "AzsnXUg95mwHdsODtZ3ilGcA84Ie091L12mn1VX8FIUek4BjYTxkzenGS4kWokKt9SCHtBlfNClkGMU3AVTKooAG2uoMQ1jumBINf1WGB5kDjDSu"
    "Y/qvqWqmKyg4lfSbCvtNsTAhztoYKMx31+2OFlUsIn5G0kKbinyqFQNV1guxmiifAUBUJzWL/SW55lVSa+iaNw1Bu8lvZaC1Ghu38UpGQ+RJgNDj"
    "fPW+i/YTi/uDcYmzzHbdP7Xc3a21WezPzQq5MGjKFFeW/nPTa9jK8d+CBAQ256PIxq8zCj3uu4pke7nWa5FKEAatDySayeBiIhYtxJ/NTXwOHOqu"
    "DV53HlnsUw8/vUrMGU6WqRfeMG0K3NlvHmOPYo6Oq83cULVgs89plYH7eoBdUwAxMdgjkuKxmPUyIDqozRHDxV338P2T394AGO1w2gsAow1gdAKG"
    "xsNpLx5Oew2hxgYwWjzU2FHvpSBjVXixMKQY5bpnUNq99xJdgQ/o2S4BQmLOfgn01QvKLBdcmd8iyWToNNmZ0PlZ7/EfTXvBtBaQ3L5b9snGyGCe"
    "vnGMDK5R+lFAdvosntoF0Atn0NkLwuJToHqROf0CUP1gDsFfKRj5Sd99G7T8BYkhCXJWGKpHb7BZ1wO5wjGoqXEDoYIzopq1a51Q4IDY1WAfnujr"
    "tJJ1yupl8Cfdl8jOWHvWK3M9j9mZ2LXP0KvtQNY/wLsZ/i7tjRS9m/negaFmv+uHj+P+jsdBbe43tT/J8DdmbxFnNN+XnD6a8XJg2SG0i+mwqckP"
    "uDfcMVi7AOTaAuyDipEBSBTIwy8AlWUqL7MaLyDIIr74vDC05xU2FjXbIBk94MkjBhkYpakKRQ2jPUeCBBroBeYphwUds1w8x0k7A395Td1OMRuM"
    "qwEegJfcLbVcxSQr5I8Bm+3CH2QhGVGc5oFsYHFNila8wxCiuXnIRHmDxXjDjGuviAYRm8UlraAb0UOELgkRPT3MqnO+P6NMdwO9idXuxRLoXj0f"
    "DCIm5YO7YoaNNO9siLuaPIDx+boRyCsxetZlJzBsrOGlxXKWt7GbHhMYNjG/3MeKmlAubkBOQeIB7KPFcrqmm4NhTNes8v9BfFoZq6yWnm3KPjtz"
    "21ZUzra2id8IeePmZDzPNhtANEb1nugjweGu8u7IODsoLGRSVyfUtbMGm+VE7Yyt1/sUb45pZMfRAbbM1k7YMgfYMicAwQhD5gY4WAEHzYQ5AQ4O"
    "RCXNinkCDjbAwQg4WAEHK2KTBaBwHrHJCjhYkYUuAIWWeY6AgwlwMAIOWlQyvYlKGhwMRzwyAQjGm2V5LQ98IMByyQ2HS7gxG/SrF+iXLpjPVrLu"
    "Y1KI980nNxObVf52DJ9QmO9EeIsnB2L9QvJA5e31Wxz5unXOU2nHmF7EeN/Snfn2k8Yuf9sVWx+KMvge9pMdd0h83k2wjyHtBjIOSjRtpZxXACmv"
    "7Gde2c+8IlC+b/3gsYnKlPXKsaBGB595+BlrA16hMA2t2uza1MGiXWuzuQFta9qKOlf75zv79/nRT2v18ipr8Ar8v6KjzTcP+JrV3Byzdj/DGuyD"
    "gB7qXKuaJJh3gttwx9dug6xBmc24gmlxfeVcVgoCSCr+R+l4iwJZ0avg2rUerV2hlf+AjHhzVuJRaF4UoiusIp93LxuHAhEKw1k6VhiYQzK3HHVh"
    "k7bW0PABDY2J28Cc7TC04uAlGZYZzI6iXIt8vKDSLBRAJ7LrGGsrhFRk3CVlYKvR9E3xhvCpMbxHit1k3A8aQ9MwXiCbEG8SbzcrmBgtpFaoWdTt"
    "8zYmr/FFSVbwACVJl1hCELMK1STDLYRARhJr4swzqZrEmR/XQFoVXgpK1+YTQ3FfIlQirX4z8zLLBSkQkJjYJD0PsC0RtrGkKwkqLUKp0Ruu8bRK"
    "0t5Zn9Bv7klvOdyuWgSbWzN/OjzqDSJlz9cG1l4nqzRIKipz2dN+96rpbDATb11wyKJjHXAooF0RNkS+gIkj4PHzGFlDwnYAGk1FygByEAiOiARH"
    "oPsIsL4jZUbKK4BGBdAoAxo1QKMBaDQBjebNkpqPoCgLFA3GxZLBoX5hzBEOxUskLADJGszp4j+aY2dhOryyIL5JP6jInjlJTqhdCz+ymnp6OfOU"
    "uQtEnuKfF7Wtv5ER/I8CRL+RSvZfRHmFEE1Z34GCmP7CNiX7Zgb/BD0o1RbvpbU4SOghJQCz++b7InTFcEr0Jq5HXUTuAGSWpgZWqoNJBTsjU6fM"
    "IFU7cdWM2qqOvMbwg1lNFPwaelUUECtCY+MtOIs6o1zBGSDXVNMElbIQ2IZh3dDUGRfqDlmmNK2jqxcfecUt/bNASXM9Y2GVDVVUh/lQ6bkgjBUv"
    "oqxiPJQqTMppIEIRLFLQVZSYLHRh8obJohud0jMQIUSZ+pomjFdFiDJomU0ngcpaQWYHp/H3HZhEMsDWBOD8sKKQTr9y/6cIYYFsNMQVICSTLJAT"
    "KEdDBlgXA6ySBZcsXEWHdwvf4BNVi+EEyu+EI6U3zshNOoInSbm0QOZTNhDiIiSs9xh8RbLYTGMBAK4zdYPqdV8SEhlqgEmSgjaZAkXD/luQlNwQ"
    "EgHBrKrS3gt5XB3QBa2nryIOL+NyVAtYrKbfvSCyK5HnRY9HBcCWzZuiiSUONpSqbJSxc3C4Ygq9hANrRLQTWCMhAGOIox+IowBxdIRhAhBHFFHM"
    "aP2YsBEZfAzGFOCODtwxj2CMEcUiEIdR/xuCMf0gh1k+Lhz5uHxBHKCr4voZknDVwnmS6FgNWpjkJ5NuqMlXCft+1cyJvLxs9mZR8zx99qLWd7Tp"
    "36Zyi1NgTRyxJo5YE0dMzhET7VdOt3HmquvhV21BPtdcMlHbW9RbCBulv2tqGcmbvg70zNxkT2rWl2DNZy2ph2adWhEPW5t1aLNvK5bEwOmwr+nk"
    "IqIYX5TCsR5Un2QVdFvyBRZtZStJ6raksipsyKKC8sqFXpUO1pCnbTx9jt2q2tarrpexv/VGKXUBqamlxhaLGgzVOV20YKnhAhaFKhbRBm5+Z6C9"
    "6H+NG/vxhpuGWEYMdD0XM1i30A2Bz3P2XkSUGwpc6LlEauganYPP1BBtiyN0rLsxk5q1q2rA5ksaB4sxPOOwvAWjM9sktd1+XCmg2izH5bczwbti"
    "CZOEbw6syAL+YemUQKJOsWjBlD6aC9OuacSVy8C6x+DyQrTtaeAisO3I8VeuX9PJ+2jnpJGfC5bEFxVNP8iY0ghqa2S0NYIaUiHrwlSwIYqaNV0U"
    "zr8leZOhWYDBNn0A2igcGntOrUgYdQfUm2T3EOV52Vw1hBMoWnSOFleOwGhByQB0/6aRqhohV1N6DdIOyQZK0hhxhbx5c98NF/Ux7uM8xkgnzCgU"
    "DXaOejr4QFxmTyuBfD4uXnzWYE36ARzD6gLyVJ6AbQd8O6CwDFZMU289nFGtCZnl6ptt+GhqqOnMGlydowk/2LNHRCZMRHVJsMiYxyc5Ily8CoUl"
    "6z5YOUm2oopo+o+mKZUs+JitUsMkPpCJRYFHE5PMpbBdQRFpbv6gkuZmOaeoSckelfPgAlVMRtMygYUNk9vPx8SLan7faEzIOS54QhQWclFbCAQ2"
    "NWszrF4YPAOdAD8YFHysATGnNrNG0DVSXY0vN/VE8IojBGjj3cuawX5EUU0yQmi00mm/9YWLsO7EzJZsAae7TmX0adrnduvnzbBJ4q13CRevYTb7"
    "GrvlHup0GW8mf9s7d/sjPwG2T6BzIlNzr0AzDKx8BhbkyJEg93hk2Q32Fz8fZ1gPFj/4u+nZ3W6kQ25vwGkwNFCbjl/0SlVYrJ2nUX2nnvrVyLdt"
    "PdVt4d7Ou72yyFgI3engZ9L2+ZgNBiPhLkWf+PQfzCqbpLvBTMqh9ae3+1Xpsq99u/eNrroj2xCy+j0sgENDDaTltj9kV29dnAb8tDZbV+9KE+dD"
    "3U0xEKoAGZlxnMlcS7f4R2eCCQyNYWuMzPQObzPkc7GoOO7wWt7abS681/x698PfAFP23WNWU19yu9OmPjvuLsb/XjlS/4V8nx9uM76b2/dz9Wr2"
    "G2l3uOuWJu/VgVt6oxdom+oh6pK/fK8b7Uy60dLzutcuEYKMIuQsaPfZKQqJ6knALz7AXbVxC3C9veHl/IbvhoPAxZHzzevN7Ive+UU3jQnAuvhO"
    "cOJVrapvieO+eO+Lf5uPW991h7fla1dT/Iab+SvWSMnjbeurPuILtz/q9rvxDBKsXP9lIfqiNHKnLnc1Ap4HZbMt+PoLYyA/GQ17xt/PBZ/3Xfza"
    "hKzbPTA69hy+jQ/9APgRQ8G++0Xfbt3wqPuPfRgTY4+C1dS/cygkLe6iuAWD3j18HAS66bS7y6xzmn//+f/lofDswDbDyT4yMosIBp8UzxOir+qH"
    "fJgF3k80JqoPAvyAM1nU26bQP/WwiFrzu9hjtSRMJk8kWZ3W3/uYePdAvD5EOFTMG8kF858jwnk+L1DA+5sdIWvXWJsz3t5Yhv+cQwTxw0A0kYxj"
    "lL7GEDlctWyuefoUSZcad1Po+Rwkn4PkOkjiwyD52637HCSfg+Q6SNLnIPkcJN83SMrnIPkcJN83SNrnIPkcJN8zSPIjcP0cJJ+D5M0g6Z+D5HOQ"
    "XAbJ3/7vv/7+v3/33/7lP//hn//hT3/+v3/67v9896d/+st3/+O7v3z3b3/47p/+8Ps//fFf/vL7v353//f//N0f/+13f/2f3/3ur3/+85/+1x//"
    "+l/+43f//pff/+Gvf/zDd7/7jz/+6//+0+//+ue//MP/+/9QSwECLQMtAAAACAAAACEA8WzuGHEZAQB/zQUACAAAAAAAAAAAAAAAgAEAAAAAZ3Jp"
    "ZC5ucHlQSwUGAAAAAAEAAQA2AAAAqxkBAAAA"
)  # npz + base64 JSON written by lowlevel/reference/calibrate.py (grid)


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


def throw_grid():
    """The calibration's swings: {"runs": [{waist, w, slip_t, fall_t, t, s, e, a}]} (the ball's speed, elevation and
    azimuth relative to the torso at every millisecond of each swing where the elevation is 10-70 degrees)."""
    if "g" not in _GRID:
        _GRID["g"] = json.loads(np.load(io.BytesIO(base64.b64decode(GRID_B64)))["grid"].tobytes()) if GRID_B64 else None
    return _GRID["g"]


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
STEAL_R = 0.9  # on defence, a held ball seen this close: step to it, hands closed (a dribbled ball is stolen so, D19)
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
    def act(self, view):
        now = view["state"]
        st, ref = now.get("robot"), now.get("referee") or {}
        if st is None or st.get("fallen"):
            self.mode = None
            return None
        t = float(now.get("t", now.get("t_sim", 0.0)))
        if now.get("stoppages") != self.unit:  # a check ball: the referee placed every robot standing, FALCON fresh
            self.unit = now.get("stoppages")
            self.ball, self.mode, self.arms, self.hands, self.last = None, None, None, None, None
            self.still_t = t - SETTLE_S  # a settled stance, whatever the robot did before the stoppage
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
        # theirs: a low ball near us is loose (theirs is held at the waist or higher): chase it; their holder near:
        # step to its ball, hands closed (D19: a dribbled ball is stolen by a closed hand that reaches it); else our
        # defence spot, facing the ball (or the ring), arms forward, hands closed
        dist = None if bxy is None else math.hypot(bxy[0] - p["x"], bxy[1] - p["y"])
        if near_ball and bxy[2] < 0.6 and dist < 1.5:
            return self.chase(st, bxy)
        if bxy is not None and dist < STEAL_R and 0.5 < bxy[2] < 1.3:
            return self.chase(st, bxy, vmax=0.35)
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
        if (ref.get("live_in_s") or 0.0) > 0.0:  # a check ball not live yet: the hand would not let it go (D5)
            return self.stand(st)
        req = shot_request(st, self.spec, self.bal, prefer=float(self.rng.choice(ARCS)))
        if req is None:  # out of reach from here: the shot clock decides
            return self.stand(st)
        return self.throw(st, t, req)

    def throw(self, st, t, req):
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
