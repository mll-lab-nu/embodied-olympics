"""athletics' built-in players (the same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  high level (100 m): waits for the gun, then runs on the platform's running policy at 4 m/s (the
             fastest command that holds) and keeps its lane from the head camera alone: the two white lines of the lane it is in, found in a few image rows near the
             bottom of the picture, and the walking turn rate steered toward the lane's centre ahead (pure pursuit),
             damped by the pelvis gyro.
             low level: PLACEHOLDER (sport rule 9 is open at the low level): there is no joint-level reference gait
             made only from the low level's tools, so it stands (the stand gains hold the robot) and withdraws 1 s after
             the gun (did not finish).
  Stand      never commands: the robot stands on the stand gains (no false start, no result).
  Random     high: random walking commands; low: random small joint plans around the current targets (generic tests:
             refusals, determinism, no draw).
No simulator import: this file runs in the player's container as the task's oracle (numpy and PIL only)."""
from __future__ import annotations

import base64
import io
import math

import numpy as np

VX = 4.0                                          # the fastest forward command that holds (5 falls)
ROWS = (0.86, 0.80, 0.74, 0.68)                   # image rows (fractions of the height) where the lane lines are read
K_YAW, K_STEER, K_GYRO, WZ_MAX, K_SIDE = 1.5, 1.0, 0.1, 0.5, 0.5


def lane_bearing(img: np.ndarray, fovy_deg: float):
    """The bearing (rad, left +) of the centre of the lane the camera is in, at the rows ROWS, or None: in each row
    the white runs (the lane lines) are found and the two adjacent ones around the image's centre column taken as the
    lane's edges; the bearing of their middle, averaged over the rows that show both."""
    H, W = img.shape[:2]
    f = (H / 2) / math.tan(math.radians(fovy_deg) / 2)
    cx = (W - 1) / 2
    white = (img[..., 0] > 205) & (img[..., 1] > 205) & (img[..., 2] > 205)
    out = []
    for fr in ROWS:
        v = int(H * fr)
        xs = np.flatnonzero(white[v])
        if len(xs) == 0:
            continue
        cuts = np.flatnonzero(np.diff(xs) > 2)
        runs = [(a + b) / 2 for a, b in zip(np.r_[xs[0], xs[cuts + 1]], np.r_[xs[cuts], xs[-1]])]
        left = [c for c in runs if c < cx]
        right = [c for c in runs if c >= cx]
        if not left or not right:
            continue
        mid = (max(left) + min(right)) / 2
        out.append(math.atan2(-(mid - cx), f))
    return float(np.mean(out)) if out else None


def _image(view):
    obs = view.get("observation") or {}
    b64 = obs.get("image_png_b64")
    if not b64:
        return None
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


class Stand:
    def __init__(self, spec, seat, seed=0):
        self.spec = spec

    def act(self, view):
        return None

    def review(self, reply):
        return "the robot stood on the stand gains", "stand again"


class Reference:
    def __init__(self, spec, seat, seed=0):
        self.spec = spec
        self.high = spec.get("action_level") == "high"
        self.hurdles = bool(spec.get("hurdles_m"))   # no high level over hurdles: act as the placeholder there
        self.fovy = float(spec["camera"]["fovy_deg"])
        self.vx = VX                                 # its forward command (lowlevel/evaluator.py varies it for cases)
        self.race = None
        self.last = None

    def act(self, view):
        st = view["state"]
        if st.get("race") != self.race:
            self.race, self.last = st.get("race"), None
        if st.get("race_phase") != "running" or (st.get("you") or {}).get("status") != "running":
            return None
        if not self.high or self.hurdles:            # the low level's placeholder
            if (st.get("clock_s") or 0) >= 1.0:
                return {"type": "withdraw"}
            return None
        img = _image(view)
        b = None if img is None else lane_bearing(img, self.fovy)
        imu = (st.get("robot") or {}).get("imu_pelvis") or {}
        gyro_z = float(imu.get("gyro", [0, 0, 0])[2])
        w, x, y, z = imu.get("quat_wxyz", [1, 0, 0, 0])
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        wz = -K_YAW * yaw - K_GYRO * gyro_z + (K_STEER * b if b is not None else 0.0)
        vy = float(np.clip(K_SIDE * b, -0.12, 0.12)) if b is not None else 0.0     # toward the lane's centre
        cmd = {"type": "run", "vx": self.vx, "vy": round(vy, 4), "wz": round(float(np.clip(wz, -WZ_MAX, WZ_MAX)), 4)}
        self.last = cmd
        return cmd

    def review(self, reply):
        return ("ran at 4 m/s, steering to the centre of the lane seen in the head camera", "the same"
                ) if self.high else ("placeholder: stood and withdrew after the gun", "the same")


class Random:
    def __init__(self, spec, seat, seed=0):
        self.spec = spec
        self.high = spec.get("action_level") == "high"
        self.g = np.random.default_rng(int(seed) * 7919 + 17)      # by seed, not by seat: mirror runs match
        rb = spec["robot"]
        self.lo, self.hi = np.array(rb["joint_range_rad"], float).T
        self.speed = np.array(rb["speed_limit_rad_s"], float)
        self.n = 0

    def act(self, view):
        self.n += 1
        if self.n % 4:
            return None
        g = self.g
        if self.high and self.spec.get("hurdles_m"):
            return None                              # the high level has no command over hurdles (withdraw only)
        if self.high:
            return {"type": "run", "vx": round(float(g.uniform(0.0, 5.0)), 3), "vy": round(float(g.uniform(-0.12, 0.12)), 3),
                    "wz": round(float(g.uniform(-0.5, 0.5)), 3)}
        rob = (view["state"].get("robot") or {})
        q0 = np.array(rob.get("q_target") or rob.get("q"), float)
        group = ["legs", "waist", "arms"][int(g.integers(0, 3))]
        ix = self.spec["robot"]["groups"][group]
        step = self.speed[ix] * 0.01 * 0.5
        rows, q = [], q0[ix].copy()
        for _ in range(int(g.integers(5, 40))):
            q = np.clip(q + g.uniform(-1, 1, len(ix)) * step, self.lo[ix] + 1e-3, self.hi[ix] - 1e-3)
            rows.append([round(float(x), 5) for x in q])
        return {"type": "plan", "groups": [group], "q": rows}

    def review(self, reply):
        return "random commands", "more random commands"
