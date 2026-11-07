"""tennis_g1's built-in players (core/client.py plays them over HTTP, core/local.py in-process; the same action
interface as a model's program): camera images, the replies and /spec only; no simulator import, no ball state.

  TrainedReference  the Engineer track's oracle (sport.toml [modes.low] oracle_class) since revision tennis_g1-3: the
                 trained controller (trained/g1player.py, the task's solution/skill) on the cameras (below)
  OpenReference  revision 1-2's reference program (kept as the built-in "baseline"): the scripted
                 baseline of the reference library (lowlevel/baseline/g1bot.py, private)
                 on the camera images: it detects the ball in both cameras' frames, triangulates it, fits its flight
                 (gravity; the last frames since the ball was played) and hands the baseline the estimate; the
                 baseline plans its serves (no ball needed: the toss is its own) and returns through the toolkit's
                 robot-only model and simulator. A PLACEHOLDER reference: it plays weakly (WORKLOG).
  Stand          stands: hands its legs to the walker once, never serves (three undue-delay faults lose it the match)
  Idle           never acts
numpy + Pillow (+ the toolkit's MuJoCo libraries and the reference library); this file is also the task's oracle."""
from __future__ import annotations

import base64
import importlib.util
import io
import math
import os
import sys

import numpy as np
from PIL import Image


def _libdir() -> str:
    """Our reference library: a task's solution/skill/, or lowlevel/baseline/ in the sport (the simulator, the repo)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, "skill"), os.path.join(here, "lowlevel", "baseline")):
        if os.path.isfile(os.path.join(d, "g1bot.py")):
            return d
    raise FileNotFoundError("g1bot.py: neither solution/skill nor lowlevel/baseline")


def _load(name):
    lib = _libdir()
    if lib not in sys.path:
        sys.path.insert(0, lib)
    spec = importlib.util.spec_from_file_location(f"tennis_g1_ref_{name}", os.path.join(lib, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DT = 0.01
G = 9.81


# ------------------------------------------------------------------------------------------------ cameras
class Cam:
    def __init__(self, c: dict):
        self.pos = np.array(c["position"], float)
        self.fw = np.array(c["forward"], float); self.fw /= np.linalg.norm(self.fw)
        self.up = np.array(c["up"], float); self.up /= np.linalg.norm(self.up)
        self.rt = np.cross(self.fw, self.up)
        self.f = float(c.get("focal_px", 579.4))
        pp = c.get("principal_point_px", [320, 240])
        self.cx, self.cy = float(pp[0]), float(pp[1])
        self.w, self.h = (int(x) for x in c.get("tile_px", [640, 480]))

    def ray(self, u, v):
        d = self.fw + ((u - self.cx) / self.f) * self.rt - ((v - self.cy) / self.f) * self.up
        return self.pos, d / np.linalg.norm(d)


def triangulate(rays):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ o
    X = np.linalg.solve(A, b)
    res = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - o)) for o, d in rays]
    return X, float(np.sqrt(np.mean(np.square(res))))


def decode(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def ball_mask(t: np.ndarray) -> np.ndarray:
    """The red ball: strongly red pixels (the court is blue, the surround green, the robots grey and black)."""
    r = t[..., 0].astype(np.int16); g = t[..., 1].astype(np.int16); b = t[..., 2].astype(np.int16)
    return (r > 110) & (r > 2 * g + 20) & (r > 2 * b + 20)


def detect_tile(t: np.ndarray):
    m = ball_mask(t)
    m[:16, :90] = False                      # the time stamp
    ys, xs = np.nonzero(m)
    if len(xs) == 0 or len(xs) > 600:
        return None
    mx, my = np.median(xs), np.median(ys)
    sel = (np.abs(xs - mx) <= 10) & (np.abs(ys - my) <= 10)
    if sel.sum() == 0:
        return None
    return float(np.mean(xs[sel])) + 0.5, float(np.mean(ys[sel])) + 0.5


def detect_views(img: np.ndarray, cams: list, steps: list, max_res: float = 0.05):
    """[(control step, ball centre)] of the frames where both cameras see the ball."""
    out = []
    for j, k in enumerate(steps):
        rays = []
        for i, c in enumerate(cams):
            tile = img[i * c.h:(i + 1) * c.h, j * c.w:(j + 1) * c.w]
            uv = detect_tile(tile)
            if uv is not None:
                rays.append(c.ray(*uv))
        if len(rays) == 2:
            X, res = triangulate(rays)
            if res < max_res and -0.2 < X[2] < 4.0:
                out.append((int(k), X))
    return out


class Tracker:
    """The current ball's samples (since it was last played) and its fitted state."""

    def __init__(self):
        self.key = None
        self.samples: dict = {}

    def update(self, key, found):
        if key != self.key:
            self.key, self.samples = key, {}
        for k, X in found:
            self.samples[k] = X

    def fit(self, bm, k_now):
        """(p, v) at step k_now from the last samples (gravity only over the fit window, then the ball model), or
        None."""
        ks = sorted(self.samples)[-8:]
        if len(ks) < 3:
            return None
        t = np.array([(k - ks[-1]) * DT for k in ks])
        X = np.array([self.samples[k] for k in ks])
        A = np.c_[np.ones_like(t), t]
        p = np.zeros(3); v = np.zeros(3)
        for ax in range(3):
            y = X[:, ax] - (0.5 * -G * t ** 2 if ax == 2 else 0.0)
            sol, *_ = np.linalg.lstsq(A, y, rcond=None)
            p[ax], v[ax] = sol
        n = int(k_now - ks[-1]) * 10
        if n > 0:
            P, V, _, _ = bm.rollout(p, v, (0.0, 0.0, 0.0), n_max=n, stop_bounces=3)
            if len(P):
                p, v = P[-1], V[-1]
        return p, v


def _snap(st: dict, ball, spec) -> dict:
    """The baseline's view (lowlevel/baseline/g1bot.py) from an observation and the ball's estimate (own frame)."""
    sv = st.get("serve") or {}
    k = int(st["step"])
    ph = sv.get("phase")
    if ph in ("waiting", "open"):
        state = "ready"
    elif ph == "tossed":
        state = "toss"
    elif st.get("ball_in_play"):
        state = "live"
    else:
        state = "over"
    toss = sv.get("toss")
    rob = st.get("robot") or {}
    imu, pel = st["imu"], st["pelvis"]
    played_k = k - int(round(float(st.get("t_since_played") or 0.0) / DT))
    return {"k": k, "point": st.get("point"), "role": "server" if st.get("you_serve") else "receiver",
            "half": sv.get("half", "right"), "spot": sv.get("spot"),
            "serve_phase": st.get("ball") == "serve", "state": state,
            "serve": {"phase": {"waiting": "waiting", "open": "open"}.get(ph, "rest" if ph == "tossed" else "done"),
                      "open_k": k + int(round(float(sv.get("opens_in_s") or 0.0) / DT)),
                      "deadline_k": k + int(round(float(sv.get("deadline_in_s") or 0.0) / DT)),
                      "serve_no": int(sv.get("serve_no") or 1), "struck": False,
                      "toss": None if not toss else {"pos": toss["pos"], "height": toss["height"],
                                                     "projected_k": toss.get("projected_at_step")}},
            "expect": "you" if st.get("ball_state") == "coming to you" else "opponent",
            "last_hitter": None, "ball_id": played_k, "played_k": played_k,
            "ball": ({"p": list(ball[0]), "v": list(ball[1]), "w": [0.0, 0.0, 0.0], "mode": "live", "k": k}
                     if ball is not None else {"p": [0, 0, -5], "v": [0, 0, 0], "w": [0, 0, 0], "mode": "none", "k": k}),
            "robot": {"q": st["q"], "qd": st["qd"], "target": st["q_target"], "pelvis": pel["pos"],
                      "pelvis_vel": pel["vel"], "yaw": pel["yaw"], "quat": imu["quat"], "gyro": imu["gyro"],
                      "racket_pos": st.get("racket_pos"), "fallen": bool(rob.get("fallen")),
                      "blocked": bool(rob.get("fallen") or rob.get("reflex")),
                      "legs": (st.get("owners") or {}).get("legs")}}


class OpenReference:
    """The oracle (module docstring)."""
    every_s = 0.02

    def __init__(self, spec: dict, seat: str, seed: int = 0):
        self.spec, self.seat = spec, seat
        GB = _load("g1bot")
        BMm = _load("ballmodel")
        self.bot = GB.Bot(level=0, seed=seed, privileged=False, spec=self._bot_spec(spec))
        self.bm = BMm.BallModel.from_spec(self._bot_spec(spec))
        self.cams = [Cam(c) for c in spec.get("cameras", [])]
        self.track = Tracker()
        self.queue: list = []
        self.sent = {"joints": 0, "walk": 0, "toss": 0}

    @staticmethod
    def _bot_spec(spec):
        return {"court": spec["court"], "ball": spec["ball"], "ready_pose": spec["ready_pose"],
                "racket": {"e_strings": spec["racket"]["e_strings"],
                           "strung_half_axes_m": spec["racket"]["strung_half_axes_m"]}}

    def act(self, view):
        st = view.get("state") or {}
        if st.get("world") not in (None, "running") or st.get("step") is None or "q" not in st:
            return None
        ob = view.get("observation") or {}
        ball = None
        incoming = st.get("ball_state") == "coming to you" and bool(st.get("ball_in_play"))
        if incoming and ob.get("image_png_b64") and self.cams:
            img = decode(base64.b64decode(ob["image_png_b64"]))
            key = (st.get("point"), int(st["step"]) - int(round(float(st.get("t_since_played") or 0) / DT)))
            found = detect_views(img, self.cams, ob.get("view_steps") or [])
            self.track.update(key, found)
            ball = self.track.fit(self.bm, int(st["step"]))
        snap = _snap(st, ball, self.spec)
        if snap["state"] == "live" and snap["expect"] == "you" and ball is None:
            snap["ball"]["mode"] = "none"
        try:
            cmds = self.bot.decide(snap)
        except Exception:  # noqa: BLE001  (a planning failure: stand)
            cmds = []
        if cmds:
            self.queue = list(cmds)
        if self.queue:
            c = self.queue.pop(0)
            self.sent[c["type"]] = self.sent.get(c["type"], 0) + 1
            return c
        return None

    def review(self, reply):
        return "reference player: the scripted baseline", "reference player: same program"


def _trained_dir() -> str:
    """Our trained controller (weights + player code): a task's solution/skill/ (sport.toml [modes.low] reference =
    "trained"), or trained/ in the sport (the simulator, the repo)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, "skill"), os.path.join(here, "trained")):
        if os.path.isfile(os.path.join(d, "g1player.py")):
            return d
    raise FileNotFoundError("g1player.py: neither solution/skill nor trained/")


TWIN = "/opt/robot/g1_tennis_robot_only.xml"   # tennis_g1-7 (B5): the nothing-given seat's twin of the G1 with its racket


def _toolkit_model():
    """The robot-only model of the G1 with the match's racket, for the racket's velocity from the joints: in a seat of
    tennis_g1-7 the GPU kit's twin (TWIN: the same model, self-contained; sport.toml [seat.low.train_kit]); up to
    tennis_g1-6 the toolkit's g1_robot_sim.robot_xml (/opt/ro); in the simulator and the repo the sport's seat/lib."""
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.isfile(TWIN):
        return importlib.import_module("mujoco").MjModel.from_xml_path(TWIN)
    for root, lib in (("/opt/ro", "/opt/ro/lib"), (os.path.dirname(here), os.path.join(here, "seat", "lib"))):
        if os.path.isfile(os.path.join(lib, "g1_robot_sim.py")):
            for p in (lib, root):
                if p not in sys.path:
                    sys.path.insert(0, p)
            rs = importlib.import_module("g1_robot_sim")
            mj = importlib.import_module("mujoco")
            return mj.MjModel.from_xml_string(rs.robot_xml())
    raise FileNotFoundError(f"the G1's model: none of {TWIN}, /opt/ro/lib/g1_robot_sim.py, seat/lib/g1_robot_sim.py")


class TrainedReference:
    """The Engineer track's oracle and our reference program (sport.toml [modes.low] oracle_class): the trained
    players' code (trained/g1player.py: the F3 rally network + the S1C2 drop serve, the network of the camera level 3
    of tennis_g1-5..10, dropped from the levels in tennis_g1-11; C3 up to tennis_g1-4) on this seat's interface: the observation's
    state and its camera images (both cameras, every frame triangulated, the flight fitted and flown forward to the
    step its command takes effect: decision + BALL_LEAD_STEPS, as the levels' ball_lead_steps), joint-level commands.
    The program of the former camera level 3 (F3, without its corner aim), on the seat's HTTP side.

    Its timing (tennis_g1-6, the coordinator / owner 2026-10-31, option 1): the trained networks were fine-tuned for
    commands that act 2 control steps after the state they answer (tennis_g1-4/5's D = 2), and at D = 0 their drop
    serve lands 0.4 m deeper from the left half (B9 65/80). So this program, by its own choice, schedules every command
    DELAY_STEPS control steps after the state it decided on: a seat may hold its acts and send them later, the seat's
    own timing stays the platform's (an act takes effect at the first control step after it arrives). In real time
    (play) each command is sent one step before it is due, so it takes effect at its decision step + DELAY_STEPS (later
    only when the transport is late); without a wall clock (act, core/local.py) it is returned at the first call at or
    after its due step. The platform's levels keep the same timing (sim/platform_side.py LEVELS delay_steps)."""
    every_s = 0.02
    DELAY_STEPS = 2                       # the reference program's own scheduling: decision step + 2 (20 ms)
    BALL_LEAD_STEPS = 2                   # its ball flown on to that step (sim/platform_side.py LEVELS ball_lead_steps)

    def __init__(self, spec: dict, seat: str, seed: int = 0, rally: str = "rally_f3", serve: str = "serve_s1c2"):
        lib = _trained_dir()
        if lib not in sys.path:
            sys.path.insert(0, lib)
        gp = importlib.import_module("g1player")
        act = spec.get("action") or spec.get("timing") or {}     # /spec: the act's planning budget L (core 0.5.0: no
        lead = int(act.get("layer_delay_steps", 0) or 0)           # reaction delay D; an act takes effect at r + L)
        self.player = gp.Player(spec, rally=rally, serve=serve, seed=seed, kin=gp.Kin(_toolkit_model()),
                                ball_lead_steps=lead + self.BALL_LEAD_STEPS)   # the ball at its command's effect step
        self.spec = spec
        self.cams = self.player.tracker.cams
        self.queue: list = []
        self.sent = {"joints": 0, "toss": 0}
        self.held: list = []              # [(due step, point, body)]: decided, not yet sent (DELAY_STEPS)

    def _frames(self, ob):
        frames = []
        steps = ob.get("view_steps") or []
        if ob.get("image_png_b64") and steps and self.cams:
            img = decode(base64.b64decode(ob["image_png_b64"]))
            for j, kf in enumerate(steps):
                frames.append((int(kf), [img[i * c.h:(i + 1) * c.h, j * c.w:(j + 1) * c.w] for i, c in enumerate(self.cams)]))
        return frames

    def decide(self, view, detections=None):
        """The trained player's command for the state of `view` (None: nothing to send), not yet scheduled."""
        st = view.get("state") or {}
        if st.get("world") not in (None, "running") or st.get("step") is None or "q" not in st:
            return None
        frames = self._frames(view.get("observation") or {})
        cmds = self.player.decide(int(st["step"]), st, frames=frames, detections=detections)
        toss = [c for c in cmds if c["type"] == "toss"]
        return toss[0] if toss else next((x for x in cmds if x["type"] == "joints"), None)

    def hold(self, st, body):
        """Schedule a decided command DELAY_STEPS after its state's step; the point's own commands only."""
        point = st.get("point")
        self.held = [h for h in self.held if h[1] == point]
        if body is not None:
            self.held.append((int(st["step"]) + self.DELAY_STEPS, point, body))

    def due(self, k, ahead=0):
        """The first held command due by step k + ahead (removed), or None."""
        for i, h in enumerate(self.held):
            if h[0] <= int(k) + ahead:
                body = self.held.pop(i)[2]
                self.sent[body["type"]] = self.sent.get(body["type"], 0) + 1
                return body
        return None

    def act(self, view, detections=None):
        """Without a wall clock (core/local.py): decide on this state, hold it DELAY_STEPS, return the command due now
        (the act takes effect at this step: its decision step + DELAY_STEPS when called every 2 steps)."""
        st = view.get("state") or {}
        if st.get("world") not in (None, "running") or st.get("step") is None or "q" not in st:
            return None
        self.hold(st, self.decide(view, detections))
        return self.due(int(st["step"]))

    def review(self, reply):
        return "reference player: the trained controller on the cameras", "reference player: same program"

    def play(self, c):
        """Its own real-time loop (core/client.py: a player with play(seat)), as a seat program in two processes:
          the observer (a forked process): observes (each observe returns when its newest frame is delivered,
            camera_latency_steps after it was taken), decodes the PNG and detects the ball in the frames it has not
            seen, in step order (the tracker's search state lives there), and sends the detections through a pipe;
          the control loop (this process): decides every 2 control steps on the state and the detections so far,
            holds the command DELAY_STEPS after that state's step and sends it in the step before it is due (an act
            takes effect at the first control step after it arrives, L = 0: at its decision step + DELAY_STEPS).
        The loop's requests (tennis_g1-7, x1): decided on the state of step k, a `wait` returns at step k + 1, the
        command is sent then with wait=True and its reply (once in effect) carries the state of step k + 2, the next
        decision's: 2 requests per decision, 100 a second at x1, inside the seat's limit (135 a second at x1, every
        endpoint and process together). Up to tennis_g1-6 it called status and wait every control step (about 250 a
        second at x1: throttled, it ran every 2-4 steps, its commands landed late, it fell and never served; the
        observer was a thread whose decoding held this process's interpreter lock)."""
        import json
        import time
        obs = type(c)(c.base, c.seat, c.timeout)
        tracker = self.player.tracker
        parent = os.getpid()
        r, w = os.pipe()
        pid = os.fork()                            # numpy, Pillow and the HTTP client only: no thread exists yet here
        if pid == 0:                               # the observer: detections as JSON lines (exact floats) on the pipe
            try:
                os.close(r)
                seen = set()
                while os.getppid() == parent:      # (it ends with the match, or when the control loop is gone)
                    try:
                        v = obs.call("observe", {})
                    except Exception:  # noqa: BLE001
                        time.sleep(0.2)
                        continue
                    now = v.get("now") or {}
                    if now.get("done"):
                        break
                    new = [(k, t) for k, t in self._frames(v.get("observation") or {}) if k not in seen]
                    dets = []
                    for k, tiles in sorted(new, key=lambda x: x[0]):
                        seen.add(k)
                        uvs = tracker.detect_frame(tiles)
                        dets.append([int(k), [None if uv is None else [float(uv[0]), float(uv[1])] for uv in uvs]])
                    if len(seen) > 256:
                        seen = set(sorted(seen)[-128:])
                    if dets:
                        data = (json.dumps(dets) + "\n").encode()
                        while data:
                            data = data[os.write(w, data):]
                    if now.get("world") != "running":
                        time.sleep(0.1)
            except BaseException:  # noqa: BLE001  (never back into the control loop's code)
                pass
            finally:
                os._exit(0)
        os.close(w)
        os.set_blocking(r, False)
        buf = [b""]

        def take():
            """The detections received so far: [(k, [(u, v) | None per camera])]."""
            while True:
                try:
                    chunk = os.read(r, 1 << 16)
                except BlockingIOError:
                    break
                if not chunk:
                    break
                buf[0] += chunk
            *lines, buf[0] = buf[0].split(b"\n")
            return [(int(k), [None if uv is None else (uv[0], uv[1]) for uv in uvs])
                    for line in lines if line for k, uvs in json.loads(line)]

        def state_of(reply):
            return reply.get("now") if isinstance(reply, dict) and isinstance(reply.get("now"), dict) else c.call("status")

        step_s = float(((getattr(self, "spec", None) or {}).get("interface") or {}).get("control_dt_s") or 0.01)
        next_k = None
        now = c.call("status")
        try:
            while True:
                if now.get("done"):
                    return now
                if now.get("world") == "frozen" and now.get("phase") == "review" and not now.get("ready", {}).get(c.seat):
                    self.held = []
                    next_k = None
                    why, plan = self.review(now)
                    c.call("ready", {"why": why, "plan": plan})
                elif now.get("world") == "running" and now.get("step") is not None:
                    k = int(now["step"])
                    if next_k is None or k >= next_k or k < next_k - 2:     # a decision every 2 control steps
                        self.hold(now, self.decide({"state": now, "observation": {}}, detections=take()))
                        next_k = k + 2
                    late = self.due(k)                   # overdue (none while the loop keeps step): at once
                    if late is not None:
                        c.act(late, wait=False)
                    if any(h[0] <= k + 2 for h in self.held):   # decided now, due at k + 2: sent in step k + 1
                        now = state_of(c.call("wait", {"dt": step_s}))
                        body = self.due(int(now.get("step") or k + 1), ahead=1) \
                            if now.get("world") == "running" and not now.get("done") else None
                        if body is not None:
                            now = state_of(c.act(body, wait=True))
                        continue
                now = state_of(c.call("wait", {"dt": step_s}))
        finally:
            try:
                os.kill(pid, 15)                   # SIGTERM
                os.waitpid(pid, 0)
            except OSError:
                pass
            os.close(r)


class Stand:
    """Stands, never serves: at each point's first call it holds the pose it was placed in with stiff gains (nothing is
    given for a seat's robot since tennis_g1-7: no walker; sim/nothing.py STIFF_TEXT: legs kp 400 / kd 8, the waist and
    arms at the interface's default gains), then nothing."""
    KP = [400.0] * 12 + [300.0] * 3 + [100.0, 100.0, 50.0, 50.0, 20.0, 20.0, 20.0] * 2
    KD = [8.0] * 12 + [3.0] * 3 + [2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0] * 2

    def __init__(self, spec: dict, seat: str, seed: int = 0):
        self.point = None

    def act(self, view):
        st = view.get("state") or {}
        if st.get("point") == self.point or "q_target" not in st:
            return None
        self.point = st.get("point")
        return {"type": "joints", "q": list(st["q_target"]), "kp": self.KP, "kd": self.KD}

    def review(self, reply):
        return "stand: never strikes", "stand"


class Idle:
    def __init__(self, spec: dict, seat: str, seed: int = 0):
        pass

    def act(self, view):
        return None

    def review(self, reply):
        return "idle: never acts", "idle"
