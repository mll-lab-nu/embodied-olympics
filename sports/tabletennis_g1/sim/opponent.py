"""The platform's opponent of format match (side B): a peer of the player (the fwspec decision of 2026-10-21 on
opponents: the same body, observations of the same kind and the same action interface as the track). It is a G1
with the same racket in the same world, driven through the same joint interface (g1world.Robot.command: 29 joint
targets at its own gains, the arbiter's limits) by the learned whole-body striker (lowlevel/reference/striker.py,
50 Hz, its command taking effect L = 0 control steps after the step it decided at, as a player's act at the joint
layer: core 0.5.0, e = r + L); it decides with the planning of our reference player: the flight fit and the serve repertoire of
lowlevel/reference/ttplan.py and the capability-aware stroke choice of lowlevel/reference/rallyplan.py (contacts on
the predicted arc x aims x outgoing speeds, ranked by the striker's own measured capability, g1tt_capnet.npz, with a
preference for the level's aim). After each stroke it walks back to its ready stance (x within 0.6 m of the centre
line, at home depth) until the next ball. To receive a service it stands deeper (RECEIVE: 0.43 m behind the end line,
0.15 m further to its backhand side than home), as a player waits for a long service (g1tt-7).

What it perceives (levels 1-2): the ball's position at 50 Hz, the seat camera's latency old (CAM_LAT = 6 control
steps), with a Gaussian error of NOISE[level] metres per axis (a camera-only player's triangulation is about 1-2 cm),
and the bounces it hears; never the ball's velocity, spin or the player's commands. Its level sets only what it
perceives and how it decides, never its robot or controller:

  level   perception                          first plan   plans   aim (depth, off the centre)    choice
  1       camera, 2.0 cm error                0.34 s       2       0.95 m, 0.05 m; 6 central aims  best
  2       camera, 0.6 cm error                0.26 s       8       0.75 m, 0.40 m away; 15 aims    mixed (3 %, one draw a ball)
  3       TRUTH as the cameras would show it  0.14 s       10      0.80 m, 0.45 m away; 15 aims    mixed (3 %, one draw a ball)
          (6 steps old, 0.6 cm / 5 cm/s error) + the true spin (declared asymmetry TP1)
  4 BOSS  TRUTH now: position, velocity,      0.10 s       10      0.80 m, 0.45 m away; 15 aims    mixed (3 %, one draw a ball)
          spin, no error (declared asymmetry TP2)
  (levels 2-4 re-plan every 0.05-0.06 s while the contact is more than 0.12 s away and correct the arc after its
  bounce; the truth levels roll the state out in the venue's own ball model sim/ballmodel.py; every level's commands
  take effect at the seat's L after their decision step)

Serves: level 1 one central serve, level 2 two, levels 3-4 three (ttplan.SERVE_ORDER), levels 2-4 in the seed's order.
Every number is drawn from the match seed: the match replays bit for bit (its state is in the digest).

Timing and information (core 0.4.7 / 0.5.0, core/parity.py: a platform side plays under the seat's timing and
information): every command of the opponent takes effect at the seat's L after its decision step (L = 0 at the joint
layer; core 0.5.0 removed the reaction delay D, which was 1 here up to g1tt-8), and it reads the ball through the seat's camera channel with the seat's declared camera latency
(sport.toml [observation] latency_steps; a PlatformLink keeps the snapshots), its own robot through the state channel
(latency 0). The world thread only perceives, steps the striker (a 0.2 ms network) and applies the commands due; the
rally decisions (the flight fit and the stroke solve, up to ~130 ms) are planned off the world thread, in a process
of their own, from a snapshot taken at the decision step, and handed to the Host through Match.platform_commands with
their decision step (core 0.4.1 / 0.5.0: held until decided + L, recorded, never re-planned in a replay). A Game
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

import capability as CAP  # noqa: E402
import rallyplan as RP  # noqa: E402
import striker as SK  # noqa: E402
import ttplan as TP  # noqa: E402

import g1world as GW  # noqa: E402

DT = GW.CONTROL_DT
CAM_LAT = 6                         # control steps: the cameras' declared latency (sport.toml [observation]); the
                                    # seat timing of the match (parity.seat_timing) overrides it: L (0 at the joint
                                    # layer) from its decision to its command's effect, the camera channel's latency
POLICY_EVERY = 2                    # the striker at 50 Hz
SETTLE_S = 1.8                      # serve: s at the serve stance before the toss
RECEIVE = (-0.15, -1.80)            # the receiver's stance (own frame): x offset from home, pelvis y (g1tt-7: from home,
                                    # 0.15 m behind the end line, a low long service ran into the robot before it could
                                    # step back; GPT-6 Sol's service hit B's body at every level, docs/screening §7)
STRIKER = REF / "g1tt_striker.npz"
CAPNET = REF / "g1tt_capnet.npz"   # the striker's capability (network form of its table: rallyplan.Planner)
_PLANNERS: dict = {}                # per process (the world's, the planner's): the capability planner, the ball model
_AIMS1 = [(x, y) for y in (0.80, 1.05) for x in (-0.25, 0.0, 0.25)]
_AIMS2 = [(x, y) for y in (0.80, 1.05) for x in (-0.50, -0.25, 0.0, 0.25, 0.50)]
LEVELS = {
    # levels 1-2: at parity (the seat's camera channel, latency 6, with the level's error); mix: a seeded mixed choice
    # among the options within `mix` of the best; serve_mix: each serve drawn from the seed (calibration 2026-10-27,
    # docs/screening/tabletennis_g1.md)
    # level 1 (g1tt-4, the simple-baseline gate): re-plans up to 4 times, every 0.06 s, over the full aim and speed
    # sets. g1tt-3's 2 plans over central aims never returned the low long service GPT-6 Astra found (its service
    # alone won 9/20 matches; screen/hooks.py astra_serve; screening report §6.1)
    1: dict(noise=0.020, react=0.34, refine=False, aim_y=0.95, aim_x=0.05, serves=("mid",), vp_max=1.4,
            planner="cap", max_plans=4, replan_s=0.06, post=False, aims=None, vys=None),
    2: dict(noise=0.006, react=0.26, refine=True, aim_y=0.75, aim_x=0.40, serves=("mid", "wide_fh"), vp_max=1.4,
            planner="cap", max_plans=8, replan_s=0.06, post=True, aims=None, vys=None, mix=0.03, serve_mix=True),
    # level 3: a declared asymmetry (sport.toml [[asymmetry]] TP1): the ball's true state as the cameras would show it
    # (truth_lag = the camera latency, 6 steps; position error 0.6 cm, velocity error 5 cm/s per axis) with its true
    # spin, which no camera shows, rolled out in the venue's ball model
    3: dict(noise=0.006, v_noise=0.05, truth=True, truth_lag=6, react=0.14, refine=True, aim_y=0.80, aim_x=0.45,
            serves=TP.SERVE_ORDER, vp_max=1.4, planner="cap", max_plans=10, replan_s=0.05, post=True, aims=None,
            vys=None, mix=0.03, serve_mix=True),
    # BOSS (level 4; TP2): GROUND TRUTH - the ball's true state at the decision step (position, velocity and spin, no
    # camera latency, no error) rolled out in the venue's own ball model; decides 0.10 s after the player's contact
    4: dict(noise=0.0, react=0.10, refine=True, aim_y=0.80, aim_x=0.45, serves=TP.SERVE_ORDER, vp_max=1.4,
            planner="cap", max_plans=10, replan_s=0.05, post=True, aims=None, vys=None, truth=True, mix=0.03,
            serve_mix=True),
}
LV_JOB = ("aim_x", "aim_y", "vp_max", "planner", "noise", "post", "aims", "vys", "step_s", "v_gain", "vp_max_cap",
          "truth", "gains", "mix")                 # what a decision reads of its level (the snapshot's copy)
V_GAIN = RP.V_GAIN                  # the capability planner's blade velocity x V_GAIN is commanded (rallyplan.py)
VYS = (5.0, 4.6, 4.2, 3.8, 3.4, 3.0)
REFINE_BEFORE_BOUNCE = 0.03         # s: levels 2-3 plan again this long before the predicted bounce on their half
                                    # (all the flight seen so far; plans from the few frames after the bounce were
                                    # worse: a 12 of 14 loss of a mirror match, 2026-10-21)


def default_timing():
    """The seat timing of a Game built without a Host (the screens): the sport's declarations."""
    from core import parity
    return parity.SeatTiming(plan=0, camera=CAM_LAT, state=0)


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


def _planner(vp_max):
    key = (str(CAPNET), vp_max)
    if key not in _PLANNERS:
        _PLANNERS[key] = RP.Planner(CAP.Capability(CAPNET), vp_max=vp_max)
    return _PLANNERS[key]


def true_arc(t, p, v, w):
    """The BOSS level's ground truth: the ball's true state at time t (own frame: position, velocity, spin) rolled out
    in the venue's own ball model (sim/ballmodel.py: the same MuJoCo ball, table and spin) to the arc after its bounce
    on the opponent's half (rallyplan's arc form), or None."""
    if "bm" not in _PLANNERS:
        import ballmodel
        _PLANNERS["bm"] = ballmodel.BallModel()
    bm = _PLANNERS["bm"]
    n = 1400
    state0 = np.r_[0.0, np.asarray(p, float), 1.0, 0.0, 0.0, 0.0, np.asarray(v, float), np.asarray(w, float)]
    states, dist = bm.native.rollout(bm.m, bm.d, state0, nstep=n)
    P, V = states[0][:, 1:4], states[0][:, 8:11]
    touch = dist[0][:, 0] <= 0                       # the table
    onset = np.flatnonzero(touch & ~np.r_[False, touch[:-1]])
    own = [i for i in onset if P[i, 1] < 0]
    if not own:
        return None
    i_b = own[0]
    later = [i for i in onset if i > i_b]
    floor = np.flatnonzero(dist[0][:, 2] <= 0)
    end = min([n - 1] + later + [int(j) for j in floor if j > i_b])
    T = t + 0.001 * (1 + np.arange(i_b, end + 1))
    return T, P[i_b:end + 1].copy(), V[i_b:end + 1].copy(), {"n_post": -1, "truth": True}


def decide(job: dict) -> dict | None:
    """A rally decision from the snapshot of its decision step (pure: the same snapshot gives the same decision, in
    this thread or in the planner's process). Returns the racket command (with what the opponent records about it) or
    None (nothing to play)."""
    if job["lv"].get("planner") == "cap":
        return decide_cap(job)
    return decide_fixed(job)


def decide_cap(job: dict) -> dict | None:
    """The capability-aware choice (lowlevel/reference/rallyplan.py) on the arc predicted from the camera samples
    (levels 1-3; after the bounce on its half, `post`, the samples after it correct the arc) or on the true arc (the
    BOSS): every contact at least 0.12 s after the command's effect step x the level's aims x outgoing speeds, ranked
    by the striker's capability with the level's preferred aim (away from where the player struck)."""
    lv = job["lv"]
    k, lead = job["k"], job["lead"]
    S = [(ts, np.asarray(X, float)) for ts, X in job["samples"]]
    own_b = job["bounce_t"] if lv.get("post", False) else None
    if own_b is None and job["bounce_t"] is not None:
        S = [(ts, X) for ts, X in S if ts < job["bounce_t"] - 0.003]
    if job.get("truth") is not None:
        tr = job["truth"]
        arc = true_arc(tr["k"] * DT, tr["p"], tr["v"], tr["w"])
    else:
        arc = RP.predict_arc(S, job["start_t"], own_b, sig_meas=max(lv["noise"], 0.003))
    if arc is None:
        return None
    t_cmd = (k + lead) * DT
    cands = RP.arc_contacts(arc, t_min=t_cmd + 0.12, step_s=lv.get("step_s") or 0.04)
    if not cands:
        return None
    ox = float(S[0][1][0]) if S else 0.0                         # where the player struck it (own frame x)
    p_mid = cands[len(cands) // 2][1]
    side = -1.0 if ox > 0.05 else (1.0 if ox < -0.05 else (-1.0 if p_mid[0] > 0 else 1.0))
    aim_pref = np.array([side * lv["aim_x"], lv["aim_y"]])
    P = _planner(lv.get("vp_max_cap") or 1.8)
    t_first = job["first_cmd_t"] if job["first_cmd_t"] is not None else t_cmd
    pick = (job["u"], lv["mix"]) if lv.get("mix") and job.get("u") is not None else None
    ch = P.choose(cands, t_first, aim_pref=aim_pref, aims=lv.get("aims"), vys=lv.get("vys"), gains=lv.get("gains"),
                  pick=pick)
    if ch is None:
        return None
    v_p = np.asarray(ch["v"], float) * (lv.get("v_gain") or V_GAIN)
    return {"k": k, "ball": job["ball"], "plan": job["plan"], "p": np.asarray(ch["p"], float).tolist(),
            "n": np.asarray(ch["n"], float).tolist(), "v": v_p.tolist(), "k_strike": int(round(ch["t"] / DT)),
            "t_b": None, "aim": [float(x) for x in ch["aim"]], "vy": ch["vy"], "pelvis": job["pelvis"],
            "n_samples": len(S), "est": round(float(ch["est"]), 3), "gain": ch.get("gain"),
            "contact": np.round(np.asarray(ch["ball"], float), 3).tolist(), "post": arc[3]["n_post"]}


def decide_fixed(job: dict) -> dict | None:
    """g1tt-1's choice (planner "fixed"): the contact on the flight fitted to the samples, the aim away from where the
    player struck, the fastest outgoing speed whose blade speed the level allows."""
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
        if self.lv.get("truth"):
            self.link.model("truth", "the ball's true position, velocity and spin at the decision step (the BOSS: a "
                                     "declared asymmetry, sport.toml [[asymmetry]] TP1)")

    # ------------------------------------------------------------------ bookkeeping
    def reset_point(self, k):
        self.S.reset()
        self.link.clear()                  # the commands still queued never take effect (as a seat's acts)
        self.jobs = []
        self.rest_base = self.home.copy()
        rs = getattr(self.g, "rs", None)                # the point's state (None while the Game is being built)
        if rs is not None and rs.get("server") not in (None, self.side):
            dx, y = self.lv.get("receive", RECEIVE)     # receiving: stand deeper (and towards its backhand side)
            self.rest_base = np.array([self.home[0] + float(dx), float(y)])
        self.cmd = self.S.rest_command(self.rest_base, k * DT)
        self.samples: list = []            # (t, X) of the current ball, own frame (noisy)
        self.ball_key = None
        self.plans = 0
        self.strike_k = None
        self.serve = None
        self.bounce_t = None
        self.t_bounce = None
        self.other_bounce_t = None
        self.ball_serve = False
        self.first_cmd_t = None
        self.last_plan_t = None
        self.true_hist: dict = {}          # step -> the ball's true (p, v, w), own frame (a truth_lag level)
        self.link.reset_views()

    def new_point(self, k):
        self.reset_point(k)

    def heard(self, ev):
        """A ball contact the robot hears (the referee's event): its own bounce times the re-plan."""
        if ev["kind"] == f"table_{self.side}" and self.bounce_t is None:
            self.bounce_t = ev["k"] * DT
        elif ev["kind"] == f"table_{GW.OTHER[self.side]}" and self.other_bounce_t is None:
            self.other_bounce_t = ev["k"] * DT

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
        for c in self.link.due(k):                     # the commands decided at k - L (or earlier)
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
            self.other_bounce_t, self.first_cmd_t, self.last_plan_t = None, None, None
            self.ball_serve = bool(g.rs["serve_phase"])      # this flight is a service (it bounces on both halves)
            self.played_k = g.rs["played_k"]
        kk = self.link.step_of("camera")
        if k % 2 == 0 and snap is not None and kk is not None and kk >= self.played_k:
            X = snap + self.rng.normal(0.0, self.lv["noise"], 3)
            self.samples.append((kk * DT, X))
        if self.lv.get("truth") and self.lv.get("truth_lag") and live:     # the true state, kept for its lag
            bp, bv, bw = g.W.ball()
            self.true_hist[k] = (GW.own(self.side, bp), GW.own(self.side, bv), GW.own(self.side, bw))
            self.true_hist.pop(k - 40, None)

    # ------------------------------------------------------------------ the rally
    def _rally(self, k):
        g = self.g
        if g.rs["state"] != "live" or g.rs["expect"] != self.side or g.rs["last_hitter"] == self.side:
            return
        lv = self.lv
        t_hit = g.rs["played_k"] * DT
        t = k * DT
        if self.plans == 0 and t < t_hit + lv["react"]:
            return
        start_t = self.played_k * DT
        if lv.get("planner") == "cap":
            # the first plan `react` s after the player's contact, then a re-plan every `replan_s` s up to
            # `max_plans` while the contact is more than 0.12 s away; a service only after its bounce on the server's
            # half (the arc starts there)
            if self.plans >= lv.get("max_plans", 1):
                return
            if self.plans > 0 and (t - self.last_plan_t < lv.get("replan_s", 0.06) or
                                   (self.strike_k is not None and self.strike_k * DT - t < 0.12)):
                return
            if self.ball_serve:
                if self.other_bounce_t is None:
                    return
                start_t = self.other_bounce_t
        else:
            if self.plans == 1 and not (lv["refine"] and self.t_bounce is not None
                                        and t >= self.t_bounce - REFINE_BEFORE_BOUNCE and self.bounce_t is None):
                return
            if self.plans >= 2:
                return
        self.plans += 1
        self.last_plan_t = t
        truth = None
        info = {"camera": self.link.step_of("camera"), "state": int(k)}
        if lv.get("truth"):
            # the ball's true state (position, velocity, spin): the BOSS at the decision step; a level with
            # truth_lag (L3) as it was truth_lag steps earlier (the cameras' latency), its position and velocity
            # with the level's error (noise, v_noise), its spin exact
            lag = int(lv.get("truth_lag") or 0)
            if lag:
                kk = int(k) - lag
                if kk < self.played_k or kk not in self.true_hist:
                    return
                bp, bv, bw = self.true_hist[kk]
                bp = bp + self.rng.normal(0.0, lv["noise"], 3)
                bv = bv + self.rng.normal(0.0, lv.get("v_noise", 0.0), 3)
            else:
                kk = int(k)
                bp, bv, bw = (GW.own(self.side, x) for x in self.g.W.ball())
            truth = {"k": kk, "p": np.asarray(bp).tolist(), "v": np.asarray(bv).tolist(), "w": np.asarray(bw).tolist()}
            self.link.sense("truth", k, truth)
            info["truth"] = kk
        job = {"id": self.n_jobs, "k": int(k), "lead": self.link.lead, "ball": list(self.ball_key),
               "plan": self.plans, "cam_k": info["camera"], "info": info,
               "samples": [(float(ts), np.asarray(X, float).tolist()) for ts, X in self.samples],
               "played_k": int(self.played_k), "bounce_t": self.bounce_t, "start_t": start_t,
               "first_cmd_t": self.first_cmd_t, "truth": truth,
               "u": self._ball_u() if lv.get("mix") else None,                # the mixed choice's draw (the seed's)
               "pelvis": self.R.state(g.d)["pelvis"][:2].tolist(),
               "lv": {x: lv[x] for x in LV_JOB if x in lv}}
        self.n_jobs += 1
        if self.inline:                                 # a Game used directly: plan now, in effect at k + L
            t0 = time.perf_counter()
            res = decide(job)
            self.timing["plan_ms"].append(round(1000 * (time.perf_counter() - t0), 1))
            self.timing["plans"] += 1
            if res is not None:
                self.link.submit(k, [("racket", res)], info)
            return
        job["fut"] = _submit(job) if self.planning else None
        self.jobs.append(job)

    def _ball_u(self):
        """The mixed choice's draw, one per ball (g1tt-7): every re-plan of a ball picks at the same place among the
        options within `mix` of the best. A fresh draw per re-plan made the planned contact jump between distant
        points of the arc (e.g. 0.13 m deeper and 4 steps later), and the striker chased a moving target."""
        if getattr(self, "_u_key", None) != self.ball_key:
            self._u_key, self._u = self.ball_key, float(self.rng.random())
        return self._u

    # ------------------------------------------------------------------ platform mode (the Host)
    def due(self, k: int, wait: bool) -> list:
        """The rally decisions planned so far, as platform commands {type: racket, decided_step, info_steps, ...}
        (Match.platform_commands; the core holds each until decided + L, applies it through Match.apply and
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
                out.append({"type": "racket", **res, "decided_step": job["k"], "info_steps": dict(job["info"])})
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
        if self.first_cmd_t is None:                    # the first command of this ball (the capability's T)
            self.first_cmd_t = k * DT
        shot = {"k": int(res["k"]), "k_eff": int(k), "plan": res["plan"], "k_strike": k_strike,
                "p": np.round(p_c, 3).tolist(), "aim": res["aim"], "vy": res["vy"], "n_samples": res["n_samples"],
                "n": np.round(n, 3).tolist(), "v": np.round(v_p, 3).tolist()}
        shot.update({x: res[x] for x in ("est", "gain", "post") if x in res})
        if "contact" in res:                            # the predicted ball at the contact (screen/rally.py)
            shot["ball"] = res["contact"]
        self.shots.append(shot)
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
            name = (names[int(self.rng.integers(len(names)))] if self.lv.get("serve_mix") and len(names) > 1
                    else names[self.n_serves % len(names)])          # serve_mix: the seed's draw, else in turn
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
        lead = self.link.lead                          # the toss takes effect at k + L, as a seat's act: it is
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
