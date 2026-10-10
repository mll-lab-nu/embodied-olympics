"""athletics' built-in players (the same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  high level (100 m): waits for the gun, then runs on the platform's running policy at 4 m/s (the
             fastest command that holds) and keeps its lane from the head camera and the IMUs: the white lane lines in the
             lower image rows are projected onto the ground through the camera (orientation = torso IMU x the fixed
             mount, scale from the lines' known 1.22 m spacing), which gives the robot's offset from its lane's centre
             (tracked from the centred start, so running onto a line does not confuse it); the turn rate steers toward
             the lane's centre 1.5 m ahead (pure pursuit), damped by the pelvis gyro.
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
LANE_W = 1.22                                     # TR 14: the lane width, line to line (the track's lines are equally spaced)
CAM_LEFT = 0.025                                  # the head camera is 2.5 cm left of the torso (game spec camera.mount)
LOOKAHEAD = 1.5                                   # m: the steering's aim point ahead (the rows' ground distance, about)
GROUND_ROWS = tuple(0.56 + 0.02 * i for i in range(17))   # image rows (fractions of the height) used for the lines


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


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def lane_phase(img: np.ndarray, fovy_deg: float, pitch_down: float, torso_quat):
    """The camera's lateral position between the lane lines, in [0, LANE_W) from the line on its right (m), or None.
    Each white run in the rows GROUND_ROWS is projected onto the ground through the camera (its orientation = the
    torso IMU's x the fixed mount: pitched `pitch_down` below the torso's forward axis, game spec camera), up to the
    camera's unknown height; the height comes from the lines' known spacing (LANE_W), and the camera's position modulo
    LANE_W is the circular mean over all runs. Robust to the camera's sway and roll (the IMU gives them) and to the
    robot running on a line (no left/right split of the picture)."""
    H, W = img.shape[:2]
    f = (H / 2) / math.tan(math.radians(fovy_deg) / 2)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    sp, cp = math.sin(pitch_down), math.cos(pitch_down)
    mount = np.array([[0.0, sp, -cp], [-1.0, 0.0, 0.0], [0.0, cp, sp]])     # camera axes (x right, y up, -z ahead) in the torso frame
    R = _quat_R(torso_quat) @ mount
    white = (img[..., 0] > 205) & (img[..., 1] > 205) & (img[..., 2] > 205)
    ts, hs = [], []
    for fr in GROUND_ROWS:
        v = int(H * fr)
        xs = np.flatnonzero(white[v])
        if len(xs) == 0:
            continue
        cuts = np.flatnonzero(np.diff(xs) > 2)
        row = []
        for a, b in zip(np.r_[xs[0], xs[cuts + 1]], np.r_[xs[cuts], xs[-1]]):
            wv = R @ np.array([((a + b) / 2 - cx) / f, -(v - cy) / f, -1.0])
            if wv[2] < -1e-3 and wv[0] > 0:
                row.append(wv[1] / -wv[2])                # the line's lateral offset (left +) per metre of camera height
        row.sort()
        hs += [LANE_W / (q - p) for p, q in zip(row, row[1:]) if q - p > 1e-3]
        ts += row
    hs = [h for h in hs if 0.8 < h < 1.6]
    if not ts or not hs:
        return None
    h = float(np.median(hs))
    ang = [2 * math.pi * ((-h * t) % LANE_W) / LANE_W for t in ts]
    return (math.atan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))) % (2 * math.pi)) * LANE_W / (2 * math.pi)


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
        self.offset = None                           # the torso's offset from the lane centre (m, left +), tracked
        self.pitch = float(spec["camera"].get("pitch_down_rad", 0.35))
        self.lane = "ground"                         # the lane estimate: "ground" (lane lines projected onto the ground)
                                                     # or "bearing" (the lines' bearing in the image: lowlevel/evaluator.py's
                                                     # competition test, where the skill's plans lag one control step)

    def act(self, view):
        st = view["state"]
        if st.get("race") != self.race:
            self.race, self.last, self.offset = st.get("race"), None, None
        if st.get("race_phase") != "running" or (st.get("you") or {}).get("status") != "running":
            return None
        if not self.high or self.hurdles:            # the low level's placeholder
            if (st.get("clock_s") or 0) >= 1.0:
                return {"type": "withdraw"}
            return None
        img = _image(view)
        imu = (st.get("robot") or {}).get("imu_pelvis") or {}
        w, x, y, z = imu.get("quat_wxyz", [1, 0, 0, 0])
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        tq = ((st.get("robot") or {}).get("imu_torso") or {}).get("quat_wxyz")
        if self.lane == "bearing":
            b = None if img is None else lane_bearing(img, self.fovy)
        else:
            ph = None if img is None or tq is None else lane_phase(img, self.fovy, self.pitch, tq)
            if ph is not None:                           # the offset, unwrapped by continuity from the start (centred)
                e = ph - LANE_W / 2 - CAM_LEFT
                ref = 0.0 if self.offset is None else self.offset
                self.offset = e + LANE_W * round((ref - e) / LANE_W)
            b = None if self.offset is None else math.atan2(-self.offset, LOOKAHEAD) - yaw   # the lane centre ahead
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
