"""The platform's side of format match (robot B): a G1 driven through the same joint interface as a player's by our
trained players (trained/g1player.py; weights trained/weights.toml, licence trained/LICENSE.athlete), planned OFF the world thread
in a process of its own (core 0.4.1 Match.platform_commands; core 0.4.7 parity: decided_step / info_steps).

    level 1 (L1)   rally network F1 + the S1C2 drop serve, the ball from its two cameras
    level 2 (L2)   rally network F2b + S1C2, cameras
    level 3 (L3)   rally network c8 (F3 fine-tuned on the receive, tennis_g1-10) + S1C2 on the ball's TRUE state
                   (sport.toml [[asymmetry]] TG1L3: information only); level 4 until tennis_g1-11
    (tennis_g1-11, the unified level rule of 2026-11-06: exactly three official levels; the former level 3, F3 + aim 0.1
    on the cameras, is dropped: README.md, the revision history)

What it reads at each decision (every 2 control steps, 50 Hz), all at a seat's timing (core/parity.py):
  state    Match.observe of its robot (the seat's observation fields; state latency 0)
  camera   the 4 frames of its two cameras that a seat's observe delivers at that step: the newest taken
           camera_latency_steps before it (the seat's [observation] latency_steps), drawn by the sport's own View in
           the player's process from the world's snapshots (the same tiles a seat gets, no PNG round trip); each
           snapshot is drawn and its ball detected as soon as it is taken (a pipeline: the decision itself then only
           fits and infers), but a decision uses only the frames a seat would have by then
  truth    (level 3 only) the ball's true position and velocity at the decision step (flown on as below)
Its commands follow a seat's act's rule (core 0.5.0: e = r + L, no reaction delay; the joint layer plans nothing,
L = 0): each carries decided_step and info_steps and takes effect at the boundary where the core receives it (its own
computing time is its program latency, measured by the core like a seat's). By design each level hands a command to
the core only LEVELS[level]["delay_steps"] (2) steps after its decision (the timing its networks were fine-tuned
for): in effect at decision + L + 2 (later in real time only if its computation took longer); the ball it plays is
flown on to that step (LEVELS[level]["ball_lead_steps"] = 2 past the decision: its estimate from the frames, or the
level 3's true ball, carried forward by the ball model, as tennis_g1-4/5's levels did and as the level table was measured).
platform_commands(k, wait): wait=True (no wall clock: core/local.py) waits for each decision, so the match is a
function of its inputs; wait=False (real time) returns those ready (a late one names its late_steps) and a decision
step whose previous decision is still being computed is skipped (counted). A replay never plans: it applies the
recorded command rows.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
EVERY = 2                    # a decision every 2 control steps (50 Hz of game time: the policies' rate)
# delay_steps (tennis_g1-6, option 1 of 2026-10-31): each level's commands take effect this many control steps after
# the state they answer, by design: the timing its networks were fine-tuned for (tennis_g1-4/5's D = 2; at 0 the
# drop serve lands 0.4 m deeper from the left half). A handicap against the seat (whose acts take effect at the first
# step after they arrive); core/parity.py reports it as the side's program latency (never an advantage).
# ball_lead_steps (tennis_g1-6, 2026-11-01): the ball a level plays is flown on this many control steps past its
# decision, to the step its command takes effect (decision + L + delay_steps), as the levels of tennis_g1-4/5 did
# (lead = D + L) and as the level table of 2026-10-29 was measured. With the decision step's ball instead (lead 0,
# tennis_g1-6 until 2026-11-01) F1 out-rallied F2b after F2b's return of serve (F2b won 3 of 16 such points, 13 of 16
# with the lead) and L1-L2 ended 20:20 with every point won by its server.
# A level's style (tennis_g1-8, the recalibration of 11-03; trained/g1player.Player): ball_noise_m, a bias on its ball
# estimate drawn once per incoming flight (a misjudged ball: position sigma, velocity 2 x per second); aim_corner_p, the
# probability that a rally shot aims at a training corner instead of the centre target. Neither changes its timing or
# its information (the parity rule's action timing and observation ages). Chosen on the reference program in process
# (stage 5's hook after lever 0, 20 seeds per candidate on the VM): L2 F2b + noise 0.02 (the reference won 0.75 of the
# games), F3 + aim 0.1 on the cameras (0.50; level 3 until tennis_g1-10, dropped in tennis_g1-11), F3 on the true ball +
# aim 0.1 (0.10); L1 F1 as it was (1.00).
# tennis_g1-10 (the maintainer, 2026-11-05): the receiver placed at the centre of the serve's service court with the
# home rule (sim/court.py, trained/g1player.py), and the true-ball level's rally network c8 (rally_c8: F3 fine-tuned on
# the receive at that placement). Re-measured at the new placement (README.md, screen/levels_record.json): stage 5
# L1 20/20, L2 6/20, (F3 cam) 3/20, (c8 truth) 0/20.
# tennis_g1-11 (the unified level rule, 2026-11-06): exactly three official levels, the hardest kept: L1 F1, L2 F2b +
# noise 0.02, L3 c8 + aim 0.1 on the true ball (level 4 before); the camera F3 level (level 3 before) dropped (README.md,
# screen/levels_record.json: the offline ladder of 11-06). A level's player is seeded seed * 7 + its seed_level (its
# number unless set): L3 keeps seed_level 4, so it plays bit for bit as the former level 4 at the same match seed and
# the records measured on level 4 stay its records.
LEVELS = {1: dict(rally="rally_f1", serve="serve_s1c2", ball="camera", name="L1", delay_steps=2, ball_lead_steps=2),
          2: dict(rally="rally_f2b", serve="serve_s1c2", ball="camera", name="L2", delay_steps=2, ball_lead_steps=2,
                  ball_noise_m=0.02),
          3: dict(rally="rally_c8", serve="serve_s1c2", ball="truth", name="L3", delay_steps=2, ball_lead_steps=2,
                  aim_corner_p=0.1, seed_level=4)}

# tennis_g1-9: format match's retest-only levels (sport.toml [devworld.practice_player]
# platform_levels, tools/sportlib.retest_levels): never offered to a seat (not in [formats.match] or [official] levels);
# the platform's own growth re-test sets them (RCB_LEVEL). Robot B is then the practice player (practice_player/, in
# the simulator directory for them: [package] private_official) as its practice world runs it: its seat's view (the
# state of its robot with the ball's true state, state.robot.practice_truth; no images), a decision every 2 control
# steps, its own 2-step command timing (so delay_steps 0 here: the command it returns at k is the one it decided at
# k - 2) and its own ball lead.
RETEST = {21: dict(practice_player="strong:StrongPartner", ball="truth", name="L21 (the practice player)",
                   delay_steps=0, ball_lead_steps=0)}


def _retest_declared() -> list:
    import tomllib
    d = tomllib.loads((SPORT / "sport.toml").read_text())
    return [int(x) for x in ((d.get("devworld") or {}).get("practice_player") or {}).get("platform_levels") or []]


def _paths():
    out = [str(SPORT / "trained"), str(SPORT / "seat" / "lib"), str(HERE), str(SPORT)]
    return [p for p in out if p not in sys.path]


class Brain:
    """The player (trained/g1player.Player) with its camera View and its kinematics; one per platform side."""

    def __init__(self, init: dict):
        sys.path[:0] = _paths()
        self.side, self.ball = init["side"], init["ball"]
        self.pp = None
        self.calls, self.frames, self.render_s, self.decide_s = 0, 0, 0.0, 0.0
        self.det: dict = {}
        self.view = self.pool = None
        self.pending: dict = {}
        if init.get("practice_player"):            # a retest-only level: the practice player (RETEST)
            pdir = str(SPORT / "practice_player")
            if pdir not in sys.path:
                sys.path.insert(0, pdir)
            import importlib
            mod, _, cls = init["practice_player"].partition(":")
            spec = dict(init["spec"], action={"layer_delay_steps": int(init["lead"])})   # the seat's L, as its /spec
            self.pp = getattr(importlib.import_module(mod), cls)(spec, self.side, int(init["seed"]))
            self.player = self.pp
            return
        import mujoco as mj
        import g1_robot_sim as RS
        import g1player as GPL
        self.player = GPL.Player(init["spec"], rally=init["rally"], serve=init["serve"], seed=init["seed"],
                                 kin=GPL.Kin(mj.MjModel.from_xml_string(RS.robot_xml())),
                                 ball_lead_steps=int(init["lead"]),     # the ball flown on L + ball_lead_steps
                                 aim_corner_p=float(init.get("aim_corner_p") or 0.0),     # a level's style (LEVELS;
                                 ball_noise_m=float(init.get("ball_noise_m") or 0.0))    # none: 0)
        self.view = None
        self.pool = None
        self.pending: dict = {}            # k -> (the tiles being drawn, t0), detected in k order (pool only)
        if self.ball == "camera":
            import plugin
            import tilepool
            self.view = plugin.View(self.side)
            n = int(tilepool.KNOBS.get("brain_render_procs") or 1)
            if n > 1:                      # the tiles drawn in parallel processes (the same pixels); detection stays here
                self.pool = tilepool.TilePool(self.side, n)
                self.pool.map([(0, self.view.rd.qpos.copy(), (0.0, 0.0, -5.0), f"warm-up {i}") for i in range(n)])
        self.calls, self.frames, self.render_s, self.decide_s = 0, 0, 0.0, 0.0
        self.det: dict = {}

    def frame(self, f: dict):
        """A camera snapshot as it is taken: its tiles drawn and the ball detected now; the detections are used only
        by decisions camera_latency_steps or more later (the frames a seat's observe delivers then)."""
        t0 = time.perf_counter()
        if self.pool is not None:          # queued; detected in step order by _drain (the tracker's search state)
            jobs = [(ci, f["qpos"], f["ball"], f["text"]) for ci in range(len(self.view.cams))]
            self.pending[int(f["k"])] = (self.pool.submit(jobs), t0)
            self._drain(None, block=False)
            return None
        tiles = [self.view.tile(ci, f["qpos"], f["ball"], f["text"]) for ci in range(len(self.view.cams))]
        self._detected(int(f["k"]), tiles, t0)
        return None

    def _detected(self, k, tiles, t0):
        self.det[k] = self.player.tracker.detect_frame(tiles)
        if len(self.det) > 64:
            for kk in sorted(self.det)[:-48]:
                del self.det[kk]
        self.frames += 1
        self.render_s += time.perf_counter() - t0

    def _drain(self, upto, block):
        """Detect the queued frames in step order (all of them up to `upto`; block: wait for their tiles)."""
        for k in sorted(self.pending):
            if upto is not None and k > upto:
                break
            res, t0 = self.pending[k]
            if not block and not all(r.ready() for r in res):
                break
            tiles = [r.get() for r in res]
            del self.pending[k]
            self._detected(k, tiles, t0)

    def decide_pp(self, job: dict) -> list:
        """The practice player's act on its seat's view (the state of its robot + the ball's true state, no images)."""
        st = dict(job["state"], seat=self.side, world="running")
        tr = job.get("truth")
        st["robot"] = dict(st.get("robot") or {}, practice_truth={
            "ball_pos": None if tr is None else [float(x) for x in tr[0]],
            "ball_vel": None if tr is None else [float(x) for x in tr[1]],
            "parked": bool(job.get("parked")), "step": int(job["k"])})
        body = self.pp.act({"state": json.loads(json.dumps(st, default=float)), "observation": {}})
        return [] if body is None else [body]

    def decide(self, job: dict) -> list:
        t0 = time.perf_counter()
        if self.pp is not None:
            out = self.decide_pp(job)
            self.calls += 1
            self.decide_s += time.perf_counter() - t0
            return out
        if self.pending and job.get("frame_steps"):       # the frames this decision reads, detected first
            self._drain(max(int(x) for x in job["frame_steps"]), block=True)
        dets = [(kf, self.det[kf]) for kf in job.get("frame_steps") or () if kf in self.det]
        out = self.player.decide(job["k"], job["state"], truth=job.get("truth"), truth_parked=bool(job.get("parked")),
                                 detections=dets)
        self.calls += 1
        self.decide_s += time.perf_counter() - t0
        return out

    def call(self, op, job=None):
        return self.decide(job) if op == "decide" else self.frame(job) if op == "frame" else self.report()

    def report(self) -> dict:
        if self.pending:
            self._drain(None, block=False)
        return {"render_procs": self.pool.n if self.pool is not None else 1, "decisions": self.calls, "frames": self.frames,
                "frame_ms_mean": round(1e3 * self.render_s / max(self.frames, 1), 2),
                "decide_ms_mean": round(1e3 * self.decide_s / max(self.calls, 1), 2),
                "player": dict(getattr(self.player, "stats", {}) or {})}


def _send(f, obj):
    b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<Q", len(b)) + b)
    f.flush()


def _recv(f):
    h = f.read(8)
    if len(h) < 8:
        raise EOFError("the platform player's process closed its pipe")
    return pickle.loads(f.read(struct.unpack("<Q", h)[0]))


class _Process:
    """The brain in `python3 platform_side.py brain` (a pipe of pickles), below the world's priority."""

    def __init__(self, init):
        import subprocess
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "brain"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, cwd=str(HERE), env=env)
        _send(self.proc.stdin, init)
        if _recv(self.proc.stdout) != "ready":
            raise RuntimeError("the platform player's process did not start")

    def call(self, op, job=None):
        _send(self.proc.stdin, (op, job))
        ok, value = _recv(self.proc.stdout)
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            self.proc.terminate()


class _InThread:
    def __init__(self, init):
        self.brain = Brain(init)

    def call(self, op, job=None):
        return self.brain.call(op, job)

    def close(self):
        pass


def _brain_main():
    try:
        os.nice(2)                                   # below the world's thread, like the core's plan workers
    except OSError:
        pass
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer
    brain = Brain(_recv(inp))
    _send(out, "ready")
    while True:
        try:
            op, job = _recv(inp)
        except EOFError:
            return
        try:
            _send(out, (True, brain.call(op, job)))
        except Exception as exc:  # noqa: BLE001
            import traceback
            _send(out, (False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"))


WARM_TIMEOUT_S = 120                              # PlatformSide.warm_up: the longest the build waits for the level


class PlatformSide:
    def __init__(self, match, side: str, level: int, seed: int, lead: int = 0, cam_latency: int = 6,
                 process: bool | None = None):
        if int(level) not in LEVELS and not (int(level) in RETEST and int(level) in _retest_declared()):
            raise ValueError(f"opponent level {level} not in {sorted(LEVELS)} (or a declared retest-only level)")
        self.m, self.g, self.side, self.level, self.seed = match, match.g, side, int(level), int(seed)
        self.cfg = dict(LEVELS.get(self.level) or RETEST[self.level])   # (a copy: screening may set a candidate's style)
        self.lead, self.cam_latency = int(lead), int(cam_latency)
        self.delay = int(self.cfg["delay_steps"])          # the level's own timing (LEVELS: 2 steps, by design)
        self.process = (os.environ.get("TENNIS_G1_PLATFORM_INPROCESS") != "1") if process is None else process
        self.jobs: list = []
        self.n_jobs = 0
        self.planning = False
        self.realtime = False
        self.sent: set = set()
        self.impl = None
        self.ex = None
        self.started = None
        self.timing = {"installed": 0, "late": 0, "late_steps": [], "dropped": 0, "skipped": 0, "waited_s": 0.0}

    # ------------------------------------------------------------------ its player (started on first use)
    def _init(self) -> dict:
        import plugin
        from core.sport import MatchConfig
        cfg = MatchConfig.from_json(self.m.cfg.to_json())
        spec = plugin.SPORT.spec(cfg, "B" if self.side == "B" else "A", self.m)
        spec = {k: spec[k] for k in ("court", "ball", "interface", "cameras")}
        if self.cfg.get("practice_player"):        # a retest-only level (RETEST): the practice player's own seed
            return dict(side=self.side, ball="truth", practice_player=self.cfg["practice_player"], seed=self.seed,
                        lead=self.lead, spec=json.loads(json.dumps(spec, default=float)))
        return dict(side=self.side, ball=self.cfg["ball"], rally=self.cfg["rally"], serve=self.cfg["serve"],
                    seed=self.seed * 7 + int(self.cfg.get("seed_level", self.level)),
                    lead=self.lead + int(self.cfg["ball_lead_steps"]),
                    aim_corner_p=float(self.cfg.get("aim_corner_p") or 0.0),
                    ball_noise_m=float(self.cfg.get("ball_noise_m") or 0.0),
                    spec=json.loads(json.dumps(spec, default=float)))   # the ball flown on to the command's effect step

    def _start(self):
        if self.ex is None:
            self.ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tennis_g1_platform")
            init = self._init()

            def boot():
                if self.process:
                    try:
                        self.impl = _Process(init)
                        return
                    except Exception:  # noqa: BLE001 - no processes here: this thread does the same work
                        pass
                self.impl = _InThread(init)
            self.started = self.ex.submit(boot)

    def warm_up(self):
        """A real-time match (the match service: cfg.slowdown set): start the player's process and its renderer
        processes now, before t0 (the preparation), not at the first step: booting them there cost every x1 game
        148-154 skipped decisions (about 3 s; kit (a) on the VM, 11-03) whatever its length, as badminton_g1's
        Opponent.warm_up. The build waits for it (a few seconds at the service's start, so that even a program that
        starts the match at once meets a booted level); local play (tests, goldens, screening) is unchanged."""
        self._start()
        try:
            self.started.result(timeout=WARM_TIMEOUT_S)
        except Exception:  # noqa: BLE001  (a level that does not boot here boots at first use, as before)
            pass

    # ------------------------------------------------------------------ the world thread: snapshots only
    def after_step(self):
        g = self.g
        k = int(g.k)
        if g.done or not self.planning:              # a replay never plans (the Host never asked: due())
            return
        decide = k % EVERY == 0
        if decide and self.realtime and self.jobs and self.jobs[-1]["fut"] is not None \
                and not self.jobs[-1]["fut"].done():
            self.timing["skipped"] += 1                  # real time: the previous decision is still computing
            decide = False
        if decide:
            st = self.m.observe(self.side)
            st["step"] = k
            job = {"k": k, "state": st}
            info = {"state": k}
            if self.cfg["ball"] == "camera":
                import referee as RF
                hist = [h for h in g.hist if h["k"] <= k - self.cam_latency]
                if hist:                                 # the 4 frames a seat's observe delivers at k
                    sel = [hist[max(0, len(hist) - 1 - b)] for b in reversed(RF.VIEW_BACK)]
                    info["camera"] = int(sel[-1]["k"])
                    job["frame_steps"] = [int(h["k"]) for h in sel]
            else:
                import g1world as GW
                info["truth"] = k
                if g.W.b_mode == "parked":
                    job["parked"] = True
                else:
                    p, v, _w = g.W.ball()
                    job["truth"] = (GW.own(self.side, p), GW.own(self.side, v))
            self.n_jobs += 1
            rec = {"id": self.n_jobs, "k": k, "k_eff": k + self.lead + self.delay, "info": info, "job": job,
                   "fut": None}                          # handed over delay_steps after the decision (by design)
            self.jobs.append(rec)
            self._submit(rec)
        if self.cfg["ball"] == "camera":                 # every camera snapshot, drawn and detected as it is taken
            import plugin
            for h in g.hist:                             # (after this step's decision: it never waits for them)
                if int(h["k"]) in self.sent:
                    continue
                self.sent.add(int(h["k"]))
                f = {"k": int(h["k"]), "qpos": np.asarray(h["qpos"], float).copy(),
                     "ball": tuple(float(x) for x in h["ball"]),
                     "text": f"k={h['k']} t={(h['k'] - h['played_k']) * plugin.DT:.2f}s"}
                self._start()
                self.ex.submit(lambda f=f: self.impl.call("frame", f))
            if len(self.sent) > 64:
                self.sent = {x for x in self.sent if x > k - 64}

    def _submit(self, rec):
        self._start()
        job = rec.pop("job")
        rec["fut"] = self.ex.submit(lambda: self.impl.call("decide", job))

    def due(self, k, wait):
        self.planning = True
        self.realtime = not wait
        out = []
        while self.jobs and self.jobs[0]["k_eff"] <= k:
            j = self.jobs[0]
            if not j["fut"].done():
                if not wait:
                    break
                t0 = time.perf_counter()
                j["fut"].result()
                self.timing["waited_s"] += time.perf_counter() - t0
            cmds = j["fut"].result() or []
            self.jobs.pop(0)
            late = int(k - j["k_eff"])
            for c in cmds:                             # decided_step / info_steps: core 0.4.7 (the core strips them)
                out.append(dict(c, job=int(j["id"]), decided_step=int(j["k"]), info_steps=dict(j["info"]),
                                **({"late_steps": late} if late > 0 else {})))
        return out

    def applied(self, cmd):
        self.timing["installed"] += 1
        if cmd.get("late_steps"):
            self.timing["late"] += 1
            self.timing["late_steps"].append(int(cmd["late_steps"]))

    def new_unit(self):
        self.timing["dropped"] += len(self.jobs)
        self.jobs = []                      # a unit's plans never carry over (a job still running finishes unused)

    def report(self) -> dict:
        brain = {}
        if self.impl is not None and self.ex is not None:
            if not self.g.done:
                # final_fields runs under the world lock every second (the core's reporter); the player's report
                # queued behind its frames made the world wait up to 10 s (the x1 / x2 world-lag breaches of
                # 2026-11-02). Mid-match: the last finished report, a new one requested without waiting
                f = getattr(self, "_report_fut", None)
                if f is not None and f.done():
                    try:
                        self._brain_last = f.result()
                    except Exception as exc:  # noqa: BLE001
                        self._brain_last = {"error": repr(exc)[:200]}
                if f is None or f.done():
                    self._report_fut = self.ex.submit(lambda: self.impl.call("report"))
                brain = dict(getattr(self, "_brain_last", None) or {}, mid_match=True)
            else:
                try:
                    brain = self.ex.submit(lambda: self.impl.call("report")).result(timeout=10)
                except Exception as exc:  # noqa: BLE001
                    brain = {"error": repr(exc)[:200]}
        if self.cfg.get("practice_player"):
            return {"kind": f"{self.cfg['name']}: {self.cfg['practice_player']} on its seat's view with the ball's true "
                            "state (retest-only level), its own 2-step command timing",
                    "level": self.level, "timing": {k: v for k, v in self.timing.items() if k != "late_steps"},
                    "late_steps_max": max(self.timing["late_steps"] or [0]), "brain": brain}
        return {"kind": f"trained player {self.cfg['name']}: {self.cfg['rally']} + {self.cfg['serve']}, ball from "
                        f"{'its two cameras' if self.cfg['ball'] == 'camera' else 'the true state (level 3)'}, its "
                        f"commands {self.delay} steps after the state they answer (by design), the ball flown on "
                        f"{self.lead + int(self.cfg['ball_lead_steps'])} steps"
                        + (f", its ball misjudged per flight (sigma {self.cfg['ball_noise_m']} m)"
                           if self.cfg.get("ball_noise_m") else "")
                        + (f", a rally shot aimed at a corner with p {self.cfg['aim_corner_p']}"
                           if self.cfg.get("aim_corner_p") else ""),
                "level": self.level, "timing": {k: v for k, v in self.timing.items() if k != "late_steps"},
                "late_steps_max": max(self.timing["late_steps"] or [0]), "brain": brain}

    def close(self):
        if self.impl is not None:
            self.impl.close()
        if self.ex is not None:
            self.ex.shutdown(wait=False, cancel_futures=True)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps([self.level, self.seed]).encode()).hexdigest()


if __name__ == "__main__" and sys.argv[1:] == ["brain"]:
    _brain_main()
