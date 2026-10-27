"""The platform's opponent of format match (side B): a peer of the player (the fwspec decision of 2026-10-21 on
opponents: the same body, observations of the same kind and the same action interface as the track). It is a G1
with the same racket in the same world, driven through the same joint interface (g1world.Robot.command: 29 joint
targets at its own gains, the arbiter's limits) by the learned whole-body striker (lowlevel/reference/striker.py,
50 Hz, its command taking effect DELAY control steps after the state it read, as a player's at the declared reaction
delay); it decides with the planning of our reference player (lowlevel/reference/ttplan.py: flight fit, the G1's
contact choice, the aim, HITTER's blade velocity, the G1 serve repertoire).

What it perceives: the ball's position at 50 Hz, the seat camera's latency old (CAM_LAT = 6 control steps), with a
Gaussian error of NOISE[level] metres per axis (a camera-only player's triangulation is about 1-2 cm), and the
bounces it hears; never the ball's velocity, spin or the player's commands. Its level sets only what it perceives and
how it decides, never its robot or controller:

  level   noise   decides after the player's contact   aim (depth from the net, off the centre line)   serves
  1       2.0 cm  0.34 s                                0.95 m, 0.05 m                                  mid
  2       1.2 cm  0.30 s                                0.85 m, 0.25 m                                  mid, wide_fh
  3       0.6 cm  0.26 s                                0.75 m, 0.40 m (away from the player)           all four

Every number is drawn from the match seed: the match replays bit for bit (its state is in the digest).

Timing and information (core 0.4.7, core/parity.py: a platform side plays under the seat's timing and information):
every command of the opponent takes effect at the seat's D + L after the world state it answers (D = 1, L = 0: one
control step), and it reads the ball through the seat's camera channel with the seat's declared camera latency
(sport.toml [observation] latency_steps; a PlatformLink keeps the snapshots), its own robot through the state channel
(latency 0). The world thread only perceives, steps the striker (a 0.2 ms network) and applies the commands due; the
rally decisions (the flight fit and the stroke solve, up to ~130 ms) are planned off the world thread, in a process
of their own, from a snapshot taken at the decision step, and handed to the Host through Match.platform_commands with
their decision step (core 0.4.1 / 0.4.7: held until decided + D + L, recorded, never re-planned in a replay). A Game
used directly (the screens) plans them in line with the same timing.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "lowlevel" / "reference"
if str(REF) not in sys.path:
    sys.path.insert(0, str(REF))

import striker as SK  # noqa: E402
import ttplan as TP  # noqa: E402

import g1world as GW  # noqa: E402

DT = GW.CONTROL_DT
CAM_LAT = 6                         # control steps: the cameras' declared latency (sport.toml [observation]); the
DELAY = 1                           # seat timing of the match (parity.seat_timing) overrides both: D + L from the state
                                    # it read to its command, the camera channel's latency
POLICY_EVERY = 2                    # the striker at 50 Hz
SETTLE_S = 1.8                      # serve: s at the serve stance before the toss
STRIKER = REF / "g1tt_striker.npz"
LEVELS = {
    1: dict(noise=0.020, react=0.34, refine=False, aim_y=0.95, aim_x=0.05, serves=("mid",), vp_max=1.4),
    2: dict(noise=0.012, react=0.30, refine=True, aim_y=0.85, aim_x=0.25, serves=("mid", "wide_fh"), vp_max=1.4),
    3: dict(noise=0.006, react=0.26, refine=True, aim_y=0.75, aim_x=0.40, serves=TP.SERVE_ORDER, vp_max=1.4),
}
VYS = (5.0, 4.6, 4.2, 3.8, 3.4, 3.0)
REFINE_BEFORE_BOUNCE = 0.03         # s: levels 2-3 plan again this long before the predicted bounce on their half
                                    # (all the flight seen so far; plans from the few frames after the bounce were
                                    # worse: a 12 of 14 loss of a mirror match, 2026-10-21)


def default_timing():
    """The seat timing of a Game built without a Host (the screens): the sport's declarations."""
    from core import parity
    return parity.SeatTiming(react=DELAY, plan=0, camera=CAM_LAT, state=0)


def _predict(samples, played_k, bounce_t):
    """(t_contact, ball position, ball velocity, t of the bounce on its half) on the flight fitted to the noisy
    samples before the bounce (own frame), or None."""
    S = [(ts, np.asarray(X, float)) for ts, X in samples if ts > played_k * DT + 0.005]
    if bounce_t is not None:
        S = [(ts, X) for ts, X in S if ts < bounce_t - 0.003]
    if len(S) < 3:
        return None
    fa = TP.fit_flight(S, fit_accel=True)
    if fa is None:
        return None
    pc = TP.predict_contact(fa[0], fa[1], fa[2], fa[3], need_bounce=True)
    if pc is None:
        return None
    P, V, b = TP.rollout(fa[1], fa[2], 0.002, int(1.6 / 0.002), bounce=True, a_extra=fa[3])
    own = [i for i in b if P[i, 1] < 0]
    t_b = fa[0] + own[0] * 0.002 if own else None
    return pc[0], pc[1], pc[2], t_b


def decide(job: dict) -> dict | None:
    """A rally decision from the snapshot of its decision step (pure: the same snapshot gives the same decision, in
    this thread or in the planner's process): the contact on the flight fitted to the samples, the aim away from where
    the player struck, the fastest outgoing speed whose blade speed the level allows. Returns the racket command (with
    what the opponent records about it) or None (nothing to play)."""
    pr = _predict(job["samples"], job["played_k"], job["bounce_t"])
    if pr is None:
        return None
    tc, p, v, t_b = pr
    t = job["k"] * DT
    if tc - t < 0.12:
        return None
    lv = job["lv"]
    S = job["samples"]
    ox = float(S[0][1][0]) if S else 0.0                         # where the player struck it (own frame x)
    side = -1.0 if ox > 0.05 else (1.0 if ox < -0.05 else (-1.0 if p[0] > 0 else 1.0))
    aim = np.array([side * lv["aim_x"], lv["aim_y"]])
    best = None
    for vy in VYS:
        v_out, ok = TP.solve_out(p, aim, vy)
        if not ok:
            continue
        p_c, n, v_p = TP.paddle_for(p, v, v_out, tangential=False)
        sp = float(np.linalg.norm(v_p))
        if sp <= lv["vp_max"]:
            best = (p_c, n, v_p, vy)
            break
        if best is None or sp < np.linalg.norm(best[2]):
            best = (p_c, n, v_p, vy)
    if best is None:
        return None
    p_c, n, v_p, vy = best
    return {"k": job["k"], "ball": job["ball"], "plan": job["plan"], "p": p_c.tolist(), "n": n.tolist(),
            "v": v_p.tolist(), "k_strike": int(round(tc / DT)), "t_b": t_b, "aim": aim.tolist(), "vy": vy,
            "pelvis": job["pelvis"], "n_samples": len(S)}


_PLANNER = None


def _timed(job):
    t0 = time.perf_counter()
    res = decide(job)
    return res, round(1000 * (time.perf_counter() - t0), 1)


class _Done:
    """A finished planning (the fallback when no planner process can be started: planned in line)."""

    def __init__(self, value):
        self.value = value

    def done(self):
        return True

    def result(self):
        return self.value


class _Planner:
    """The planner process (sim/opp_worker.py) and the thread that feeds it: one decision at a time, in order; each
    submit returns a Future of (decision, plan ms). Never the world thread."""

    def __init__(self):
        import queue
        import subprocess
        import threading
        self.proc = subprocess.Popen([sys.executable, "-u", str(HERE / "opp_worker.py")], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, cwd=str(HERE))
        if self.proc.stdout.read(1) != b"R":
            raise RuntimeError("the opponent's planner process did not start")
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True, name="opponent-planner").start()

    def submit(self, job):
        import concurrent.futures as cf
        fut = cf.Future()
        self.q.put((job, fut))
        return fut

    def _run(self):
        import pickle
        while True:
            job, fut = self.q.get()
            try:
                pickle.dump(job, self.proc.stdin)
                self.proc.stdin.flush()
                ok, val = pickle.load(self.proc.stdout)
                if ok:
                    fut.set_result(val)
                else:
                    fut.set_exception(RuntimeError(val))
            except Exception as e:  # noqa: BLE001
                fut.set_exception(e)


def _submit(job):
    """Plan a decision in the planner's process (one per simulator; in line, same result, if none can start)."""
    global _PLANNER
    clean = {k: v for k, v in job.items() if k != "fut"}
    if _PLANNER is None:
        try:
            _PLANNER = _Planner()
        except Exception:  # noqa: BLE001
            _PLANNER = False
    if _PLANNER is False:
        return _Done(_timed(clean))
    return _PLANNER.submit(clean)


class Opponent:
    def __init__(self, game, side: str, level: int, seed: int, lv: dict | None = None, timing=None,
                 inline: bool = True):
        """timing: the seat's (core.parity.SeatTiming; default: the sport's declarations). inline: plan the rally
        decisions in this thread (a Game used directly); False: the Host asks for them (platform_commands) and a
        replay installs the recorded ones (apply -> install)."""
        from core import parity
        if level not in LEVELS:
            raise ValueError(f"opponent level {level} not in {sorted(LEVELS)}")
        self.g, self.side, self.level = game, side, int(level)
        self.lv = dict(LEVELS[self.level], **(lv or {}))
        self.R = game.W.robots[side]
        self.S = SK.Striker(STRIKER)
        self.link = parity.PlatformLink(timing or default_timing(), side)
        self.link.model("camera", "the ball's true centre at the seat camera's latency, every 2 control steps (the "
                               "cameras' frame interval), with a Gaussian error by level")
        self.link.model("state", "its own robot's state (g1world.Robot.state, as a seat's observation) and the "
                              "contacts it hears")
        self.inline = bool(inline)
        self.planning = False              # platform mode: the Host has asked for its decisions (platform_commands)
        self.jobs: list = []               # rally decisions being planned (platform mode): dicts with "fut"
        self.n_jobs = 0
        self.timing = {"plans": 0, "plan_ms": [], "waited_ms": [], "late": 0, "rejected": 0}
        self.rng = np.random.default_rng([int(seed), 4242, self.level])
        self.home = GW.HOME.copy()
        self.n_serves = 0
        self.shots: list[dict] = []        # its decisions (final.json)
        self.serve_plans: dict = {}
        for name in self.lv["serves"]:     # solved at construction (the match's build), not during play
            self._serve_plan(name)
        self.reset_point(0)

    # ------------------------------------------------------------------ bookkeeping
    def reset_point(self, k):
        self.S.reset()
        self.link.clear()                  # the commands still queued never take effect (as a seat's acts)
        self.jobs = []
        self.cmd = self.S.rest_command(self.home, k * DT)
        self.rest_base = self.home.copy()
        self.samples: list = []            # (t, X) of the current ball, own frame (noisy)
        self.ball_key = None
        self.plans = 0
        self.strike_k = None
        self.serve = None
        self.bounce_t = None
        self.t_bounce = None
        self.link.reset_views()

    def new_point(self, k):
        self.reset_point(k)

    def heard(self, ev):
        """A ball contact the robot hears (the referee's event): its own bounce times the re-plan."""
        if ev["kind"] == f"table_{self.side}" and self.bounce_t is None:
            self.bounce_t = ev["k"] * DT

    def timing_report(self) -> dict:
        """Its rally decisions' planning (measurement only, never part of play): how many, the planner's time per
        decision (ms), the waits for it without a wall clock, the ones that came after their effect step (late) and
        the ones whose ball was over when they arrived (rejected)."""
        t = self.timing
        ms = sorted(t["plan_ms"])
        q = (lambda f: ms[min(len(ms) - 1, int(f * len(ms)))]) if ms else (lambda f: None)
        return {"plans": t["plans"], "plan_ms": {"p50": q(0.5), "p95": q(0.95), "max": ms[-1] if ms else None},
                "waited_ms_max": max(t["waited_ms"] or [0.0]), "late": t["late"], "rejected": t["rejected"],
                "in_line": self.inline or not self.planning}

    def report(self) -> dict:
        """Its measured timing (Match.platform_report: the PlatformLink's) and its planning (measurement only)."""
        return self.link.report()

    def digest(self) -> str:
        h = hashlib.sha256(np.ascontiguousarray(self.S.last_act, dtype=np.float64).tobytes())
        h.update(json.dumps([self.n_serves, self.plans, self.strike_k, len(self.shots)], default=str).encode())
        h.update(json.dumps(self.rng.bit_generator.state, default=str).encode())
        return h.hexdigest()

    # ------------------------------------------------------------------ one control step (before the world steps)
    def control(self, k):
        g = self.g
        for c in self.link.due(k):                     # the commands decided at k - D - L (or earlier)
            self._apply(c, k)
        self._perceive(k)
        if g.rs["server"] == self.side and g.rs["serve_phase"] and not g.rs["serve"]["judge"]:
            self._serve(k)
        elif g.rs["server"] == self.side and g.rs["serve"]["toss"] is not None and self.serve and not self.serve["hit"]:
            self._serve_strike(k)
        else:
            self._rally(k)
        if self.strike_k is not None and k > self.strike_k + 2:
            self.strike_k = None
            self.cmd = self.S.rest_command(self.rest_base, k * DT)
        if k % POLICY_EVERY == 0 and not self.R.blocked():
            cmd = self.cmd
            if cmd["rest"] == 0 and self.strike_k is None:
                cmd["t_strike"] = max(cmd["t_strike"], k * DT + 0.5)     # the ready command stays 0.5 s ahead
            out = self.S(self.R.state(g.d), cmd, k * DT)
            self.link.submit(k, [("joints", out)], {"state": k})

    def _apply(self, c, k):
        """A command of its own whose effect step has come (the PlatformLink's queue)."""
        kind = c[0]
        if kind == "joints":
            out = c[1]
            self.R.command(self.g.d, q=out["q"], kp=out["kp"], kd=out["kd"])
        elif kind == "toss":
            out = self.g.toss(self.side, c[1], c[2])
            if "rejected" in out and self.serve is not None:   # the referee refused it: decided again
                self.serve["tossed"] = False
                self.n_serves -= 1
        elif kind == "racket":
            self.install(c[1], k)
        elif kind == "serve_stroke":
            self._serve_stroke(c[1], k)

    # ------------------------------------------------------------------ perception
    def _perceive(self, k):
        """The ball through the seat's camera channel: the snapshot of the step the seat's cameras deliver now (taken
        `latency` steps ago; None while the ball is not in play), sampled every 2 control steps with its level's
        error."""
        g = self.g
        live = g.rs["state"] == "live"
        snap = self.link.sense("camera", k, GW.own(self.side, g.d.qpos[0:3]) if live else None)
        key = (g.rs["point"], g.rs["ball_id"])
        if key != self.ball_key:                       # a new ball (the toss, a strike): a new flight segment
            self.ball_key, self.samples, self.plans, self.bounce_t, self.t_bounce = key, [], 0, None, None
            self.played_k = g.rs["played_k"]
        kk = self.link.step_of("camera")
        if k % 2 == 0 and snap is not None and kk is not None and kk >= self.played_k:
            X = snap + self.rng.normal(0.0, self.lv["noise"], 3)
            self.samples.append((kk * DT, X))

    # ------------------------------------------------------------------ the rally
    def _rally(self, k):
        g = self.g
        if g.rs["state"] != "live" or g.rs["expect"] != self.side or g.rs["last_hitter"] == self.side:
            return
        t_hit = g.rs["played_k"] * DT
        t = k * DT
        if self.plans == 0 and t < t_hit + self.lv["react"]:
            return
        if self.plans == 1 and not (self.lv["refine"] and self.t_bounce is not None
                                    and t >= self.t_bounce - REFINE_BEFORE_BOUNCE and self.bounce_t is None):
            return
        if self.plans >= 2:
            return
        self.plans += 1
        job = {"id": self.n_jobs, "k": int(k), "ball": list(self.ball_key), "plan": self.plans,
               "cam_k": self.link.step_of("camera"), "samples": [(float(t), np.asarray(X, float).tolist())
                                                                  for t, X in self.samples],
               "played_k": int(self.played_k), "bounce_t": self.bounce_t,
               "pelvis": self.R.state(g.d)["pelvis"][:2].tolist(),
               "lv": {x: self.lv[x] for x in ("aim_x", "aim_y", "vp_max")}}
        self.n_jobs += 1
        if self.inline:                                 # a Game used directly: plan now, in effect at k + D + L
            t0 = time.perf_counter()
            res = decide(job)
            self.timing["plan_ms"].append(round(1000 * (time.perf_counter() - t0), 1))
            self.timing["plans"] += 1
            if res is not None:
                self.link.submit(k, [("racket", res)], {"camera": job["cam_k"], "state": k})
            return
        job["fut"] = _submit(job) if self.planning else None
        self.jobs.append(job)

    # ------------------------------------------------------------------ platform mode (the Host)
    def due(self, k: int, wait: bool) -> list:
        """The rally decisions planned so far, as platform commands {type: racket, decided_step, info_steps, ...}
        (Match.platform_commands; the core holds each until decided + D + L, applies it through Match.apply and
        records it; a replay applies the recorded ones and never plans). wait (no wall clock): every decision whose
        effect step has come is waited for, so the match is a function of its inputs; else only the finished ones
        (a late one takes effect at a later boundary: the core counts it)."""
        if not self.planning:
            self.planning = True
            for job in self.jobs:
                job["fut"] = _submit(job)
        lead = self.link.lead
        out, keep = [], []
        for job in self.jobs:
            fut = job["fut"]
            if not fut.done():
                if not (wait and job["k"] + lead <= k):
                    keep.append(job)
                    continue
                t1 = time.perf_counter()
                fut.result()
                self.timing["waited_ms"].append(round(1000 * (time.perf_counter() - t1), 1))
            res, ms = fut.result()
            self.timing["plans"] += 1
            self.timing["plan_ms"].append(ms)
            if job["k"] + lead < k:
                self.timing["late"] += 1
            if res is not None:
                out.append({"type": "racket", **res, "decided_step": job["k"],
                            "info_steps": {"camera": job["cam_k"], "state": job["k"]}})
        self.jobs = keep
        return out

    def install(self, res: dict, k: int) -> dict:
        """A rally decision takes effect (its racket command for the striker), unless its ball is over."""
        if list(res.get("ball") or []) != list(self.ball_key or []):
            self.timing["rejected"] += 1
            return {"rejected": "its ball is over"}
        p_c, n, v_p = (np.asarray(res[x], float) for x in ("p", "n", "v"))
        base = self.S.base_for(p_c, np.asarray(res["pelvis"], float))
        k_strike = int(res["k_strike"])
        self.t_bounce = res.get("t_b")
        self.cmd = {"base": base, "p": p_c, "v": v_p, "n": n, "t_strike": k_strike * DT, "rest": 0}
        self.strike_k = k_strike
        self.rest_base = np.array([float(np.clip(base[0], -0.6, 0.6)), self.home[1]])
        self.shots.append({"k": int(res["k"]), "k_eff": int(k), "plan": res["plan"], "k_strike": k_strike,
                           "p": np.round(p_c, 3).tolist(), "aim": res["aim"], "vy": res["vy"],
                           "n_samples": res["n_samples"]})
        return {"racket": int(res["plan"])}

    # ------------------------------------------------------------------ the service
    def _serve_plan(self, name):
        """The serve's plan (toss, stroke, stance): solved once per recipe, before play (never on the world thread)."""
        if name not in self.serve_plans:
            self.serve_plans[name] = TP.serve_plan((self.lv.get("recipes") or TP.G1_SERVES)[name])
        return self.serve_plans[name]

    def _serve(self, k):
        g = self.g
        sv = g.rs["serve"]
        if self.serve is None or self.serve["point"] != g.rs["point"]:
            names = self.lv["serves"]
            name = names[self.n_serves % len(names)]
            plan = self._serve_plan(name)
            self.serve = {"point": g.rs["point"], "name": name, "plan": plan, "move_k": k, "tossed": False,
                          "hit": False}
            if plan is not None:
                self.rest_base = np.asarray(plan[1]["stance"], float)
                self.cmd = self.S.rest_command(self.rest_base, k * DT)
        S = self.serve
        if S["plan"] is None or S["tossed"] or k < sv["open_k"]:
            return
        pel = self.R.state(g.d)["pelvis"][:2]
        lead = self.link.lead                          # the toss takes effect at k + D + L, as a seat's act: it is
        ke = k + lead                                  # decided that much ahead of the step it should happen at
        settled = (np.max(np.abs(pel - self.rest_base)) < 0.06 and ke - S["move_k"] >= int(round(SETTLE_S / DT)))
        if settled or ke >= sv["deadline_k"] - 150:
            toss, _a = S["plan"]
            S["tossed"] = True
            self.n_serves += 1
            self.link.submit(k, [("toss", toss["pos"], toss["height"])], {"state": k})

    def _serve_strike(self, k):
        """The service's stroke, decided when the toss is seen (timed from the toss the world shows)."""
        g = self.g
        S = self.serve
        toss = g.rs["serve"]["toss"]
        _t, a = S["plan"]
        k_hit = int(toss["k"]) + 10 + int(round(a["t_from_projection"] / DT))      # serve.TOSS_REST_STEPS = 10
        S["hit"] = True
        self.link.submit(k, [("serve_stroke", k_hit)], {"state": k})

    def _serve_stroke(self, k_hit, k):
        """The service's stroke takes effect (decided when the toss was seen)."""
        S = self.serve
        _t, a = S["plan"]
        self.cmd = {"base": np.asarray(a["stance"], float), "p": np.asarray(a["pos"], float),
                    "v": np.asarray(a["vel"], float), "n": np.asarray(a["normal"], float), "t_strike": k_hit * DT,
                    "rest": 0}
        self.strike_k = k_hit
        self.shots.append({"k": int(k) - self.link.lead, "serve": S["name"], "k_strike": k_hit})
        self.rest_base = self.home.copy()
