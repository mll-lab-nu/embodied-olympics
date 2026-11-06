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
             low level (100 m): the same lane keeping decides run(vx = LOW_VX, 0, wz) and our reference skill
             (lowlevel/reference/run.py + policy.npz, a fresh module instance per race) turns the latest command
             into a plan every 20 ms of game time, as lowlevel/evaluator.py's competition test does. 110 m hurdles:
             the same at LOW_VX_HURDLES with the hurdle skill (lowlevel/reference_110mh: the same run.py, a policy
             trained over the match's hurdles), whose BAR input (the next standing hurdle's distance and height) is
             HurdleSight's estimate from the head camera, odometry, /spec and the hurdle_down events. Over HTTP (the
             task's oracle) act() runs the race in its own loop (act, wait one control step, act: each plan from the
             state one step before its effect; the head camera asked and processed every IMAGE_EVERY plans in its
             own thread, CameraLoop, athletics-10: the every-step camera returns at once the frame taken L steps
             before), since core/client.py's loop acts every 50 ms of game time at best. In-process (core/local.py: an act every 5 control steps)
             each act sends 5 rows from 3 calls of the skill on that one observation: too stale for this gait,
             which leaves its lane within a few metres (README). High level, 110 m hurdles: PLACEHOLDER (the high
             level has no hurdle skill): it stands and withdraws 1 s after the gun (did not finish).
             Alone (three attempts, the mean time counts: athletics-9) it runs every race.
             The task's oracle is reference_player.py: this file with the skill packed in (`pack`), because
             tools/generate.py copies only that one file into solution/.
  Stand      never commands: the robot stands on the stand gains (no false start, no result).
  Random     high: random walking commands; low: random small joint plans around the current targets (generic tests:
             refusals, determinism, no draw).
No simulator import: this file runs in the player's container as the task's oracle (numpy and PIL only; over HTTP the
client module that runs it, ro_client, from sys.modules)."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import sys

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


LOW_VX = 3.0                                      # the low level's forward command (lowlevel/reference's skill)
LOW_VX_HURDLES = 2.5                              # the 110 m hurdles' (lowlevel/reference_110mh's skill): at 0.08 m
                                                  # with HurdleSight 40/40 races finished at 2.5, 38/40 at 2.75,
                                                  # 14/20 at 3.0 (README)
SKILL_EVERY = 2                                   # control steps per call of the skill (one plan per 20 ms)
CONTROL_DT = 0.01
LOCAL_EVERY = 5                                   # core/local.py's act interval (control steps)
IMAGE_EVERY = 3                                   # over HTTP: the head camera every 3 plans (60 ms), as the high level


class _Skill:
    """One run of a low-level reference skill (lowlevel/<name>/run.py, its policy.npz next to it: `reference` for the
    100 m, `reference_110mh` for the hurdles): a fresh module instance (its own module-level memory), called as
    skilleval calls a deliverable."""

    def __init__(self, name="reference"):
        path = os.path.join(_skill_dir(name), "run.py")
        self.ns = {"__file__": path, "__name__": "athletics_reference_skill"}
        with open(path) as f:
            exec(compile(f.read(), path, "exec"), self.ns)   # noqa: S102 (our own file)

    def run(self, cmd, state, spec):
        return self.ns["run"](cmd["vx"], cmd["vy"], cmd["wz"], state=state, spec=spec)

    def continue_from(self, row):
        self.ns["M"]["row"] = np.array(row, float)   # run.py: each plan continues from the last row sent

    def set_bar(self, bar):
        self.ns["BAR"][:] = bar                      # run.py: the policy's hurdle input (reference_110mh)


ENV_SHAPED = re.compile(r"(?<![A-Za-z0-9_])(?:RO|RCB|EO)_")   # pack(): no such token in a packed line
SKILLS = ("reference", "reference_110mh")         # lowlevel/<name>: the reference skills packed into reference_player.py


def _skill_dir(name="reference"):
    """lowlevel/<name> next to this file (the sport's directory), or, in the task's oracle (reference_player.py, the
    one file tools/generate.py copies into solution/), the copy packed into PACKED, unpacked once into a temporary
    directory."""
    packed = globals().get("PACKED")
    if not packed:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "lowlevel", name)
    packed = packed[name]
    d = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"athletics-{name}-skill-{os.getpid()}")
    if not os.path.exists(os.path.join(d, "policy.npz")):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "run.py"), "w") as f:
            f.write(packed["run.py"])
        arrays = {k: np.frombuffer(base64.b85decode("".join(b)), dtype=t).reshape(shape)
                  for k, (t, shape, b) in packed["policy.npz"].items()}
        np.savez(os.path.join(d, "policy.npz"), **arrays)
    return d


def pack() -> str:
    """reference_player.py (sport.toml [players] reference_class, the task's oracle): this file with the low level's
    reference skills (SKILLS: lowlevel/reference and lowlevel/reference_110mh, each run.py and policy.npz; the layers'
    weights as float32, exactly their values) appended as PACKED. `python3 builtin_players.py pack` rewrites it;
    tests/test_athletics.py checks it is current."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.abspath(__file__)) as f:
        src = f.read()
    out = [src.rstrip("\n"), "", "", "# " + "-" * 115,
           "# Packed by `python3 builtin_players.py pack` (do not edit): the low level's reference skills.", "PACKED = {"]
    for name in SKILLS:
        ref = os.path.join(here, "lowlevel", name)
        with open(os.path.join(ref, "run.py")) as f:
            run_src = f.read()
        pol = np.load(os.path.join(ref, "policy.npz"))
        out += [f"    {name!r}: {{", f"        \"run.py\": {run_src!r},", "        \"policy.npz\": {"]
        for k in pol.files:
            a = pol[k]
            if a.dtype == np.float64 and k[:1] in ("w", "b") and np.array_equal(a.astype(np.float32), a):
                a = a.astype(np.float32)             # x @ w + b in run.py stays float64: the same numbers
            b = base64.b85encode(np.ascontiguousarray(a).tobytes()).decode()
            out.append(f"            {k!r}: ({a.dtype.str!r}, {list(a.shape)!r}, [")
            for i in range(0, len(b), 116):
                c = b[i:i + 116]
                # no line holds an environment-variable-shaped token (RO_ / RCB_ / EO_ ...: tools/ci/check-env-doc.py
                # scans this file): such a chunk is cut after its first letter (the joined string is the same)
                while (m := ENV_SHAPED.search(c)):
                    out.append(f"                {c[:m.start() + 1]!r},")
                    c = c[m.start() + 1:]
                out.append(f"                {c!r},")
            out.append("            ]),")
        out += ["        },", "    },"]
    out += ["}", ""]
    return "\n".join(out)


def _running(now):
    return (now.get("world", "running") == "running" and not now.get("done") and now.get("race_phase") == "running"
            and (now.get("you") or {}).get("status") == "running")


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def lane_phase(img: np.ndarray, fovy_deg: float, pitch_down: float, torso_quat, out: dict | None = None):
    """The camera's lateral position between the lane lines, in [0, LANE_W) from the line on its right (m), or None.
    Each white run in the rows GROUND_ROWS (UPPER_ROWS if those show no lines) is projected onto the ground through the
    camera (its orientation = the torso IMU's x the fixed mount: pitched `pitch_down` below the torso's forward axis,
    game spec camera), up to the camera's unknown height; the height comes from the lines' known spacing (LANE_W), and
    the camera's position modulo LANE_W is the circular mean over all runs. Robust to the camera's sway and roll (the
    IMU gives them) and to the robot running on a line (no left/right split of the picture). `out`, if given, gets the
    camera's height above the track (m) as "h"."""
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
    if out is not None:
        out["h"] = h
    ang = [2 * math.pi * ((-h * t) % LANE_W) / LANE_W for t in ts]
    return (math.atan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))) % (2 * math.pi)) * LANE_W / (2 * math.pi)


class HurdleSight:
    """The distance from the pelvis to the next standing hurdle in the own lane, from what a player has: the head camera,
    the torso IMU, the race clock, its own run command, /spec (the hurdles' marks and height) and its referee events
    (`hurdle_down`: a knocked hurdle is skipped, as the hurdle skill was trained). No position or speed is observed.

    Odometry: the pelvis's distance along the track integrates the forward command (ramped at the robot's own start
    acceleration, RAMP, from the first plan) plus a speed correction learned from the camera fixes. Camera fix (every image):
    the white pixels inside the own lane (the lane's centre from the lane keeping's offset) are projected through the
    camera model (orientation = torso IMU x the fixed mount, as `lane_phase`, whose lane lines give the camera's
    height) onto the plane of the bar's white face (3/4 of the hurdle's height: its face is the upper half, D3); the
    standing bar is the only white across the lane ahead, so their median forward distance near the predicted next
    hurdle (within GATE_M, widening by JUMP_RATE per second without a fix up to GATE_M[0]) is the camera's distance
    to its near face; plus the camera's lead on the pelvis (CAM_AHEAD_M)
    it fixes the pelvis's place, unless it disagrees with the odometry by more than JUMP_M (+ JUMP_RATE per second since
    the last fix: an arm or a half-visible bar). The bar leaves the image about 1.2 m before the hurdle: from NEAR_M on
    the odometry alone. `bar(state)` gives the skill's BAR input [distance, height] at the plan's effect step."""

    GATE_M = (3.0, 1.0)           # a fix within this of the prediction (camera distance): before / after the first fix
    MIN_PX = 8                    # white pixels near the prediction for a fix
    NEAR_M = 1.3                  # no fix nearer than this (camera distance): the bar is cut by the image's lower edge
    JUMP_M, JUMP_RATE = 0.3, 0.5  # a fix moves the place by at most this (m) + this (m/s) x the time since the last fix
    LANE_IN = 0.45                # m either side of the lane's centre (the bar spans +-0.59, the lines are at +-0.61)
    CAM_AHEAD_M = 0.073           # the head camera ahead of the pelvis while running (measured: sd 0.02 m)
    START_X = -0.17               # the pelvis at the start (the stand pose, toes 2 cm behind the line)
    PASS_M = 0.45                 # a hurdle is the next one until the pelvis is this far past its near face
    GAIN, GAIN_V = 0.7, 0.3       # the fix's weight on the place and on the speed correction (per s of fix interval)
    RAMP = 0.9                    # m/s per s: the robot's acceleration from the gun (g1-5, the skill at 2.5 m/s:
                                  # 0.3 -> 2.25 m/s in 2.4 s; the skill's own command ramp, run.py RATE, is 1.5, which
                                  # put the odometry 1.5 m ahead by the first hurdle and its bar outside the 1 m gate)

    def __init__(self, spec):
        self.xs = [float(x) for x in spec.get("hurdles_m") or []]
        self.h = float(spec.get("hurdle_height_m") or 0.0)
        self.s, self.v, self.dv, self.t = self.START_X, 0.0, 0.0, None
        self.fixed, self.t_fix, self.knocked, self.log = False, None, set(), []

    def _advance(self, t, vx):
        if self.t is not None and t < self.t:        # an older state (the camera thread's): the odometry is ahead
            return
        if self.t is not None:
            dt = min(max(t - self.t, 0.0), 0.2)
            self.v = min(vx, self.v + self.RAMP * dt) if vx >= self.v else max(vx, self.v - self.RAMP * dt)
            self.s += max(self.v + self.dv, 0.0) * dt
        self.t = t

    def _events(self, state):
        for e in state.get("events") or []:
            if e.get("ev") == "hurdle_down" and e.get("hurdle"):
                self.knocked.add(int(e["hurdle"]) - 1)

    def _next(self, s):
        for i, x in enumerate(self.xs):
            if x - s > -self.PASS_M and i not in self.knocked:
                return i
        return None

    def see(self, img, state, fovy_deg, pitch_down, torso_quat, cam_h, lane_c, vx):
        """A camera fix from this image (its state's clock); lane_c = the lane's centre left of the camera (m)."""
        t = float(state.get("race_t_s") or 0.0)
        self._advance(t, vx)
        self._events(state)
        i = self._next(self.s)
        if i is None or not cam_h:
            return None
        # over HTTP the plan loop has moved the odometry past this image's state while the camera thread decoded it
        # (10-40 ms at x1): compare the fix with the odometry at the image's state, carried forward. In-process
        # self.t == t (lead 0: unchanged)
        lead = max(self.t - t, 0.0) if self.t is not None else 0.0
        ahead = max(self.v + self.dv, 0.0) * lead
        H, W = img.shape[:2]
        f = (H / 2) / math.tan(math.radians(fovy_deg) / 2)
        sp, cp = math.sin(pitch_down), math.cos(pitch_down)
        mount = np.array([[0.0, sp, -cp], [-1.0, 0.0, 0.0], [0.0, cp, sp]])
        R = _quat_R(torso_quat) @ mount
        vs, us = np.nonzero((img[..., 0] > 205) & (img[..., 1] > 205) & (img[..., 2] > 205))
        wv = R @ np.stack([(us - (W - 1) / 2) / f, -(vs - (H - 1) / 2) / f, -np.ones(len(us))])
        down = wv[2] < -1e-3
        k = (cam_h - 0.75 * self.h) / -wv[2][down]
        X, Y = k * wv[0][down], k * wv[1][down]
        pred = self.xs[i] - (self.s - ahead) - self.CAM_AHEAD_M
        gate = self.GATE_M[0]
        if self.fixed:
            gate = min(max(self.GATE_M[1], self.JUMP_M + self.JUMP_RATE * (t - self.t_fix)), gate)
        X = X[(np.abs(Y - lane_c) < self.LANE_IN) & (np.abs(X - pred) < gate)]
        if len(X) < self.MIN_PX:
            return None
        z = float(np.median(X))
        meas = self.xs[i] - z - self.CAM_AHEAD_M + ahead
        e = meas - self.s
        if z < self.NEAR_M or (self.fixed and abs(e) > self.JUMP_M + self.JUMP_RATE * (t - self.t_fix)):
            return None
        if not self.fixed:
            self.s, self.fixed = meas, True
        else:
            self.s += self.GAIN * e
            self.dv = float(np.clip(self.dv + self.GAIN_V * e / max(t - self.t_fix, 0.05), -0.5, 0.5))
        self.t_fix = t
        return z

    def bar(self, state, vx, lead=CONTROL_DT):
        """The skill's BAR input at the plan's effect step (the state's clock + lead): [distance, hurdle height]."""
        self._advance(float(state.get("race_t_s") or 0.0), vx)
        self._events(state)
        s = self.s + max(self.v + self.dv, 0.0) * lead
        i = self._next(s)
        d = 3.0 if i is None else min(max(self.xs[i] - s, -1.0), 3.0)
        return [d, self.h]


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


class CameraFeed:
    """The head camera off the control loop (over HTTP): the service holds an observation until its frame's available
    step (a frame taken at step c is delivered at c + the task's camera latency, sport.toml [observation]
    latency_steps), so a synchronous observe would stall the plans for that many steps. ask() starts one observe in a
    thread (at most one in flight); poll() returns its reply once (None while it runs or when none was asked)."""

    def __init__(self, client):
        import threading
        self.client, self.threading = client, threading
        self.thread, self.reply = None, None

    def _run(self):
        try:
            self.reply = self.client.call("observe", {})
        except Exception:                             # noqa: BLE001  (a lost camera reply: the next one is asked)
            self.reply = None

    def ask(self):
        if self.thread is None:
            self.thread = self.threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def poll(self):
        if self.thread is None or self.thread.is_alive():
            return None
        self.thread.join()
        v, self.thread, self.reply = self.reply, None, None
        return v


class CameraLoop:
    """The head camera AND its processing off the control loop (over HTTP; athletics-10, x1): a thread with its own
    client observes every IMAGE_EVERY x SKILL_EVERY control steps (the service returns at once the frame taken L steps
    before: the every-step camera) and turns the image into the run command (Reference.steer: PNG decoding, the lane
    lines, HurdleSight's fix), which the control loop reads (player.cmd) for its next plan. At x20 the plan loop drew and
    decoded the image itself every third plan; at x1 those 10-20 ms put 3-4 control steps between its plans (the gait
    wants 2) and the robot left its lane (the release card). `over` once the race is over for this robot."""

    def __init__(self, client, player):
        import threading
        import time
        self.client, self.player, self.time = client, player, time
        self.stop, self.over, self.images = threading.Event(), False, 0
        self.thread = threading.Thread(target=self._run, daemon=True, name="athletics-camera")
        self.thread.start()

    def _run(self):
        period = IMAGE_EVERY * SKILL_EVERY * CONTROL_DT          # game seconds between images (x1: wall seconds)
        while not self.stop.is_set():
            t0 = self.time.monotonic()
            try:
                v = self.client.call("observe", {})
            except Exception:                         # noqa: BLE001  (a lost camera reply: the next one is asked)
                v = None
            if v is not None:
                now = v.get("now") or {}
                if not _running(now):
                    self.over = True
                    return
                cmd = self.player.steer({"state": now, "observation": v.get("observation") or {}})
                self.player.cmd = cmd                 # one assignment: the control loop reads a whole command
                self.images += 1
            self.stop.wait(max(0.0, period - (self.time.monotonic() - t0)))

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2.0)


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
        self.hurdles = bool(spec.get("hurdles_m"))   # no high level over hurdles: the placeholder there
        self.fovy = float(spec["camera"]["fovy_deg"])
        self.vx = VX                                 # its forward command (lowlevel/evaluator.py varies it for cases)
        self.race = None
        self.last = None
        self.offset = None                           # the torso's offset from the lane centre (m, left +), tracked
        self.integ = 0.0                             # the offset's integral term of the turn rate (rad/s)
        self.hist = []                               # (race clock, offset) of the last RATE_N commands
        self.torso_at = {}                           # over HTTP: the torso IMU by control step (frame_torso)
        self.t = None                                # the race clock at the last command
        self.pitch = float(spec["camera"].get("pitch_down_rad", 0.35))
        self.seat = seat
        if not self.high:
            self.vx = LOW_VX_HURDLES if self.hurdles else LOW_VX
        self.skill_name = "reference_110mh" if self.hurdles else "reference"
        self.sight = None                            # the low level's 110 m hurdles: HurdleSight, one per race
        self.live = "timing" in spec                 # over HTTP (/spec carries the protocol's timing), not in-process
        self.seat_client = None                      # race_live's client: None = ro_client's Seat (the service)
        self.skill, self.step, self.cmd = None, None, None
        self.act_every = LOCAL_EVERY                 # in-process: the control steps between its acts (core/local.py)
        self.stats = []                              # the low level's races: plans, steps between plans, rejections
        self.warm = False                            # over HTTP: _warm_up done
        import threading
        self.lock = threading.Lock()                 # over HTTP: the camera thread (steer) and the plan loop share
                                                     # torso_at and HurdleSight

    def act(self, view):
        st = view["state"]
        if st.get("race") != self.race:
            self.race, self.last, self.offset, self.integ, self.t = st.get("race"), None, None, 0.0, None
            self.hist = []
            self.torso_at = {}
            self.skill, self.step = None, None
            self.sight = HurdleSight(self.spec) if self.hurdles and not self.high else None
        if self.live and not self.high and not self.warm:
            self.warm = True                         # over HTTP, before the gun: the first race's one-time costs (the
            self._warm_up(st)                        # skill unpacked and loaded, PIL imported) not after it
        if st.get("race_phase") != "running" or (st.get("you") or {}).get("status") != "running":
            return None
        if self.hurdles and self.high:               # no hurdle skill at the high level: the placeholder
            return {"type": "withdraw"} if (st.get("clock_s") or 0) >= 1.0 else None
        if self.high:
            self.last = self.steer(view)
            return self.last
        if self.live:                                # over HTTP: its own observe / act loop for the race
            return self.race_live(view)
        return self.plan_local(view)

    def _warm_up(self, state):
        """At x1 the first race paid about 0.3 s after the gun (state 28-30 control steps old at its first plan,
        reaction 0.44-0.63 s against 0.16 s in races 2 and 3; two lane DQs early in race 1 on a cluster node, 11-01): the
        packed skill's unpacking, its first load and run, PIL's import for the camera thread. Done once, here."""
        try:
            from PIL import Image  # noqa: F401
            _Skill(self.skill_name).run({"vx": 0.0, "vy": 0.0, "wz": 0.0}, state, self.spec)
        except Exception:                            # noqa: BLE001  (a warm-up only: the race pays it otherwise)
            pass

    def remember(self, state):
        """Over HTTP: the torso IMU of each control step the race loop sees, by step (frame_torso)."""
        k, q = state.get("step"), ((state.get("robot") or {}).get("imu_torso") or {}).get("quat_wxyz")
        if k is not None and q is not None:
            with self.lock:
                self.torso_at[int(k)] = q
                if len(self.torso_at) > 64:
                    del self.torso_at[min(self.torso_at)]

    def frame_torso(self, view, tq):
        """The torso orientation at the step the newest camera frame was taken (observation.frames[].step): with a
        declared camera latency the service delivers a frame some steps after it was taken, with the state (and the
        IMUs) of the delivery step, and projecting the lane lines with the newer orientation misplaces them while the
        torso sways. The latest remembered step at or before the frame's; tq itself when none is known."""
        frames = (view.get("observation") or {}).get("frames") or []
        steps = [int(f["step"]) for f in frames if isinstance(f, dict) and f.get("step") is not None]
        if not steps or not self.torso_at:
            return tq
        c = max(steps)
        with self.lock:
            known = [k for k in self.torso_at if k <= c]
            return self.torso_at[max(known)] if known else tq

    def steer(self, view):
        """The run command (vx, 0, wz) toward the lane's centre from the head camera and the IMUs."""
        st = view["state"]
        img = _image(view)
        rob = st.get("robot") or {}
        imu = rob.get("imu_pelvis") or {}
        gyro_z = float(imu.get("gyro", [0, 0, 0])[2])
        yaw = _yaw(imu.get("quat_wxyz", [1, 0, 0, 0]))
        tq = (rob.get("imu_torso") or {}).get("quat_wxyz")
        tq = self.frame_torso(view, tq)              # the camera's orientation when its frame was taken
        t = float(st.get("clock_s") or 0.0)
        dt = 0.0 if self.t is None else min(max(t - self.t, 0.0), 0.2)
        self.t = t
        cam = {}
        ph = None if img is None or tq is None else lane_phase(img, self.fovy, self.pitch, tq, cam)
        if ph is not None:                           # the offset, unwrapped by continuity from the start (centred)
            e = ph - LANE_W / 2 - CAM_LEFT
            ref = 0.0 if self.offset is None else self.offset
            self.offset = e + LANE_W * round((ref - e) / LANE_W)
            if self.sight is not None:               # the 110 m hurdles: a camera fix of the next hurdle's distance
                with self.lock:
                    self.sight.see(img, st, self.fovy, self.pitch, tq, cam["h"], -self.offset - CAM_LEFT, self.vx)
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
        return {"type": "run", "vx": self.vx, "vy": 0.0, "wz": round(float(np.clip(wz, -WZ_MAX, WZ_MAX)), 4)}

    # ------------------------------------------------------------------ the low level: the reference skill's run
    def plan_local(self, view):
        """In-process (core/local.py: an act every 5 control steps, a fresh observation, effect at once): the lane
        keeping's run command from this view, then the skill's calls for the steps until the next act, 20 ms of game
        time apart on this observation (the rows of a later call are planned from a 20-40 ms old state)."""
        st = view["state"]
        k = st.get("step")
        gap = self.act_every if self.step is None or k is None else max(int(k) - int(self.step), 1)
        self.step = k
        if self.skill is None:
            self.skill = _Skill(self.skill_name)
        self.cmd = self.steer(view)
        t0 = float(st.get("race_t_s") or 0.0)
        rows, plan = [], None
        rob = st.get("robot") or {}
        q, dq = np.asarray(rob.get("q"), float), np.asarray(rob.get("dq"), float)
        for i in range(-(-gap // SKILL_EVERY)):
            dt = i * SKILL_EVERY * CONTROL_DT
            s_i = dict(st, race_t_s=round(t0 + dt, 3))
            if i:                                    # the joints' positions now, extrapolated by their speeds
                s_i["robot"] = dict(rob, q=list(q + dq * dt))
            if self.sight is not None:               # in-process a plan takes effect at once: no lead
                self.skill.set_bar(self.sight.bar(s_i, self.vx, lead=0.0))
            p = self.skill.run(self.cmd, s_i, self.spec)
            plan = plan or p
            rows += p["q"]
        rows = rows[:gap]
        self.skill.continue_from(rows[-1])           # the next plan continues from the last row sent
        return {**plan, "q": rows}

    def race_live(self, view):
        """Over HTTP (the task's oracle): the race in its own loop, as a player's program runs it: a plan every 20 ms
        of game time, each from the state one control step before its effect (act: the plan takes effect at the next
        step; wait one step: its reply is the state of that step; act again), and every IMAGE_EVERY plans the head
        camera (an observation between an act and the next step) for the lane keeping. Returns None when the race is
        over for this robot; the client's loop then reviews."""
        c = self.seat_client                         # (tests: the service's timing in-process)
        cam = None                                   # over HTTP: the camera in its own thread (CameraLoop)
        skill = _Skill(self.skill_name)
        self.cmd = self.steer(view)
        if c is None:
            cl = sys.modules.get("ro_client") or sys.modules.get("core.client")   # the client that runs this player
            url = os.environ.get("SIM_URL", "http://sim:8000")
            c = cl.Seat(url, self.seat)
            cam = CameraLoop(cl.Seat(url, self.seat), self)
            sys.setswitchinterval(0.001)             # the plan loop is not held 5 ms by the camera thread's Python
        now = view["state"]
        n, last_k, gaps, rejected, ages = 0, None, [], 0, []
        while _running(now):
            self.remember(now)
            if self.sight is not None:               # the hurdle's distance at the plan's effect step (next step)
                with self.lock:
                    skill.set_bar(self.sight.bar(now, self.vx))
            r = c.call("act", skill.run(self.cmd, now, self.spec))
            if r.get("http_status"):
                if r["http_status"] == 409:          # the race (the world) has stopped
                    break
                rejected += 1
            eff = r.get("took_effect") or {}
            rejected += "rejected" in eff
            k = eff.get("step")
            if k is not None:
                gaps += [k - last_k] if last_k is not None else []
                ages.append(k - int(now.get("step", k)))
                last_k = k
            n += 1
            if cam is not None:                      # the camera thread steers (self.cmd); its race may be over
                if cam.over:
                    break
            elif n % IMAGE_EVERY == 0:                # (in-process: the camera at once, while this plan runs)
                v = c.call("observe", {})
                if not _running(v.get("now") or {}):
                    break
                self.cmd = self.steer({"state": v["now"], "observation": v.get("observation") or {}})
            now = c.call("wait", {"dt": CONTROL_DT}).get("now") or {}
        if cam is not None:
            cam.close()
        self.stats.append({"race": self.race, "plans": n, "rejected": rejected, "images": cam.images if cam else None,
                           "steps_between_plans": {str(g): gaps.count(g) for g in sorted(set(gaps))},
                           "state_age_steps": {str(g): ages.count(g) for g in sorted(set(ages))}})
        print(json.dumps({"reference_low_race": self.stats[-1]}), file=sys.stderr, flush=True)
        return None

    def review(self, reply):
        if self.high:
            return "ran at 4 m/s, steering to the centre of the lane seen in the head camera", "the same"
        if self.hurdles and self.high:
            return "placeholder: stood and withdrew after the gun (no hurdle skill at the high level)", "the same"
        return (f"ran the low level's reference skill (lowlevel/{self.skill_name}) at {self.vx} m/s, a plan every 20 "
                "ms, steering to the centre of the lane seen in the head camera"
                + (", the next hurdle's distance from the camera and odometry" if self.hurdles else ""), "the same")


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


if __name__ == "__main__" and sys.argv[1:] == ["pack"]:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_player.py"), "w") as f:
        f.write(pack())
