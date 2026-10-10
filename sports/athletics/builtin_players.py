"""athletics' built-in players (the same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  high level (100 m): waits for the gun, then runs on the platform's running policy at 4 m/s (the
             fastest command that holds) and keeps its lane from the head camera and the IMUs: the white lane lines in the
             lower image rows (farther rows when a swinging arm hides those) are projected onto the ground through the
             camera (orientation = torso IMU x the fixed mount, scale from the lines' known 1.22 m spacing), which gives
             the robot's offset from its lane's centre (tracked from the centred start, so running onto a line does not
             confuse it); the turn rate steers toward the lane's centre 1.5 m ahead as seen from the torso's (the
             camera's) heading (pure pursuit), holds the pelvis heading, is damped by the pelvis gyro and integrates
             the offset (for a gait that turns by itself); no sideways command. lowlevel/evaluator.py's competition
             test drives a skill's run the same way.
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
K_YAW, K_STEER, K_GYRO, WZ_MAX = 1.5, 1.0, 0.1, 0.5
K_INT, INT_MAX = 0.15, 0.3                        # the offset's integral (rad/s per m s) and its bound (rad/s)
K_RATE = 0.5                                      # the offset rate's gain (rad/s per m/s) at vx 4, 0 at vx 3 and below
RATE_N = 10                                       # the offset rate's window: the last 10 commands (0.5 s, a stride)
LANE_W = 1.22                                     # TR 14: the lane width, line to line (the track's lines are equally spaced)
CAM_LEFT = 0.025                                  # the head camera is 2.5 cm left of the torso (game spec camera.mount)
LOOKAHEAD = 1.5                                   # m: the steering's aim point ahead (the rows' ground distance, about)
GROUND_ROWS = tuple(0.56 + 0.02 * i for i in range(17))   # image rows (fractions of the height) used for the lines
UPPER_ROWS = tuple(0.10 + 0.02 * i for i in range(23))    # farther rows, used when an arm hides all of GROUND_ROWS


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def lane_phase(img: np.ndarray, fovy_deg: float, pitch_down: float, torso_quat):
    """The camera's lateral position between the lane lines, in [0, LANE_W) from the line on its right (m), or None.
    Each white run in the rows GROUND_ROWS (UPPER_ROWS if those show no lines) is projected onto the ground through the
    camera (its orientation = the torso IMU's x the fixed mount: pitched `pitch_down` below the torso's forward axis,
    game spec camera), up to the camera's unknown height; the height comes from the lines' known spacing (LANE_W), and
    the camera's position modulo LANE_W is the circular mean over all runs. Robust to the camera's sway and roll (the
    IMU gives them) and to the robot running on a line (no left/right split of the picture)."""
    H, W = img.shape[:2]
    f = (H / 2) / math.tan(math.radians(fovy_deg) / 2)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    sp, cp = math.sin(pitch_down), math.cos(pitch_down)
    mount = np.array([[0.0, sp, -cp], [-1.0, 0.0, 0.0], [0.0, cp, sp]])     # camera axes (x right, y up, -z ahead) in the torso frame
    R = _quat_R(torso_quat) @ mount
    white = (img[..., 0] > 205) & (img[..., 1] > 205) & (img[..., 2] > 205)
    for rows in (GROUND_ROWS, UPPER_ROWS):
        ts, hs = [], []
        for fr in rows:
            v = int(H * fr)
            xs = np.flatnonzero(white[v])
            if len(xs) == 0:
                continue
            cuts = np.flatnonzero(np.diff(xs) > 2)
            row = []
            for a, b in zip(np.r_[xs[0], xs[cuts + 1]], np.r_[xs[cuts], xs[-1]]):
                wv = R @ np.array([((a + b) / 2 - cx) / f, -(v - cy) / f, -1.0])
                if wv[2] < -1e-3 and wv[0] > 0:
                    row.append(wv[1] / -wv[2])        # the line's lateral offset (left +) per metre of camera height
            row.sort()
            hs += [LANE_W / (q - p) for p, q in zip(row, row[1:]) if q - p > 1e-3]
            ts += row
        hs = [h for h in hs if 0.8 < h < 1.6]
        if ts and hs:
            break
    if not ts or not hs:
        return None
    h = float(np.median(hs))
    ang = [2 * math.pi * ((-h * t) % LANE_W) / LANE_W for t in ts]
    return (math.atan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))) % (2 * math.pi)) * LANE_W / (2 * math.pi)


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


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
        self.integ = 0.0                             # the offset's integral term of the turn rate (rad/s)
        self.hist = []                               # (race clock, offset) of the last RATE_N commands
        self.t = None                                # the race clock at the last command
        self.pitch = float(spec["camera"].get("pitch_down_rad", 0.35))

    def act(self, view):
        st = view["state"]
        if st.get("race") != self.race:
            self.race, self.last, self.offset, self.integ, self.t = st.get("race"), None, None, 0.0, None
            self.hist = []
        if st.get("race_phase") != "running" or (st.get("you") or {}).get("status") != "running":
            return None
        if not self.high or self.hurdles:            # the low level's placeholder
            if (st.get("clock_s") or 0) >= 1.0:
                return {"type": "withdraw"}
            return None
        img = _image(view)
        rob = st.get("robot") or {}
        imu = rob.get("imu_pelvis") or {}
        gyro_z = float(imu.get("gyro", [0, 0, 0])[2])
        yaw = _yaw(imu.get("quat_wxyz", [1, 0, 0, 0]))
        tq = (rob.get("imu_torso") or {}).get("quat_wxyz")
        t = float(st.get("clock_s") or 0.0)
        dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.2)
        self.t = t
        ph = None if img is None or tq is None else lane_phase(img, self.fovy, self.pitch, tq)
        if ph is not None:                           # the offset, unwrapped by continuity from the start (centred)
            e = ph - LANE_W / 2 - CAM_LEFT
            ref = 0.0 if self.offset is None else self.offset
            self.offset = e + LANE_W * round((ref - e) / LANE_W)
        wz = -K_YAW * yaw - K_GYRO * gyro_z
        if self.offset is not None:
            # the lane centre ahead, seen from the torso's heading (the camera's): with the pelvis's heading here the
            # platform's run weaved out of its lane when its plans lag a control step (lowlevel/evaluator.py)
            head = yaw if tq is None else _yaw(tq)
            self.integ = float(np.clip(self.integ - K_INT * self.offset * dt, -INT_MAX, INT_MAX))
            wz += K_STEER * (math.atan2(-self.offset, LOOKAHEAD) - head) + self.integ
            # the offset's rate over a stride damps the weave: the heading terms' damping of the offset falls with the
            # speed (the offset's rate = speed x heading) and the platform's run weaved out at 4 m/s with lagged plans
            self.hist = (self.hist + [(t, self.offset)])[-RATE_N:]
            k_rate = K_RATE * min(max(self.vx - 3.0, 0.0), 1.0)
            if k_rate > 0 and len(self.hist) >= 4:
                h = np.array(self.hist)
                ts = h[:, 0] - h[:, 0].mean()
                if (ts * ts).sum() > 1e-9:
                    wz -= k_rate * float((ts * (h[:, 1] - h[:, 1].mean())).sum() / (ts * ts).sum())
        cmd = {"type": "run", "vx": self.vx, "vy": 0.0, "wz": round(float(np.clip(wz, -WZ_MAX, WZ_MAX)), 4)}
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
