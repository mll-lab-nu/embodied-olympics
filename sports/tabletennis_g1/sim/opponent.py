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

What it perceives (levels 1-2): the ball's position at 100 Hz (every control step, as the seat's stream camera),
the seat camera's latency old (CAM_LAT = 2 control steps), with a Gaussian error of NOISE[level] metres per axis (a camera-only player's triangulation is about 1-2 cm),
and the bounces it hears; never the ball's velocity, spin or the player's commands. Its level sets only what it
perceives and how it decides, never its robot or controller:

  level   perception                          first plan   plans   aim (depth, off the centre)    choice
  1       camera, 2.0 cm error                0.34 s       4       0.95 m, 0.05 m; 6 central aims  best
  2       camera, 0.6 cm error                0.26 s       12      0.75 m, 0.40 m away; 15 aims    mixed (3 %, one draw a ball)
  3       TRUTH now: position, velocity,      0.10 s       10      0.80 m, 0.45 m away; 15 aims    mixed (3 %, one draw a ball)
          spin, no error (declared asymmetry TP2)
  (level 2 re-plans every 0.03 s, level 3 every 0.05 s, while the contact is more than 0.12 s away and correct the arc after its
  bounce; the truth level rolls the state out in the venue's own ball model sim/ballmodel.py; every level's commands
  take effect at the seat's L after their decision step)
  g1tt-13 (the unified level rule, 11-06: exactly three official levels, the hardest kept): the official levels are
  g1tt-12's levels 1, 2 and 4 (renumbered 1, 2, 3); g1tt-12's level 3 (TP1: the true state as the cameras would show it,
  2 steps old, 0.6 cm / 5 cm/s error, decision 0.14 s) is gone: by the reference's score share it was not separable
  from the old level 4 (0.551 vs 0.509), which beat it head to head 29/40 (README.md, revision history)

Serves: level 1 one central serve, level 2 two, level 3 three (ttplan.SERVE_ORDER), levels 2-3 in the seed's order.
Every number is drawn from the match seed: the match replays bit for bit (its state is in the digest).

Timing and information (core 0.4.7 / 0.5.0, core/parity.py: a platform side plays under the seat's timing and
information): every command of the opponent takes effect at the seat's L after its decision step (L = 0 at the joint
layer; core 0.5.0 removed the reaction delay D, which was 1 here up to g1tt-8), and it reads the ball through the seat's camera channel with the seat's declared camera latency
(sport.toml [observation] latency_steps; a PlatformLink keeps the snapshots), its own robot through the state channel
(latency 0). g1tt-10 (framework v0.1, core 0.5.6 core/platform_seat.py): the opponent is a platform seat. The world
thread only takes its observation (Match.platform_observe: Game.opp_view, ~0.2 ms) after each step; Program.decide
runs off the world thread on the platform seat's own CPUs (sport.toml [platform_seat]), perceives, steps the striker
(a 0.2 ms network) and returns its commands, which the Host applies through Match.apply at r + L like a player's
act. Its rally decisions (the flight fit and the stroke solve, p99 54 ms on a loaded host) are planned in a process
of their own from the step's observation and installed PLAN_STEPS (6) control steps after it, whether or not the
plan was ready sooner (a late plan waits and is counted), so the match replays bit for bit whatever the planner's
speed. A Game used directly (the screens) runs the same Program in line.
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
CAM_LAT = 2                         # control steps: the cameras' declared latency (sport.toml [observation]; g1tt-9: 6); the
                                    # seat timing of the match (parity.seat_timing) overrides it: L (0 at the joint
                                    # layer) from its decision to its command's effect, the camera channel's latency
POLICY_EVERY = 2                    # the striker at 50 Hz
CAM_EVERY = 1                       # g1tt-10: a camera sample every frame (the stream camera: a frame per control step;
                                    # g1tt-1 to -9: every 2 steps, the request model's frame interval)
SETTLE_S = 1.8                      # serve: s at the serve stance before the toss
RECEIVE = (-0.15, -1.80)            # the receiver's stance (own frame): x offset from home, pelvis y (g1tt-7: from home,
                                    # 0.15 m behind the end line, a low long service ran into the robot before it could
                                    # step back; GPT-6 Sol's service hit B's body at every level, screening section 7)
STRIKER = REF / "g1tt_striker.npz"
CAPNET = REF / "g1tt_capnet.npz"   # the striker's capability (network form of its table: rallyplan.Planner)
_PLANNERS: dict = {}                # per process (the world's, the planner's): the capability planner, the ball model
_AIMS1 = [(x, y) for y in (0.80, 1.05) for x in (-0.25, 0.0, 0.25)]
_AIMS2 = [(x, y) for y in (0.80, 1.05) for x in (-0.50, -0.25, 0.0, 0.25, 0.50)]
LEVELS = {
    # levels 1-2: at parity (the seat's camera channel, latency 2, with the level's error); mix: a seeded mixed choice
    # among the options within `mix` of the best; serve_mix: each serve drawn from the seed (calibration 2026-10-27,
    # the sport's screening notes)
    # level 1 (g1tt-4, the simple-baseline gate): re-plans up to 4 times, every 0.06 s, over the full aim and speed
    # sets. g1tt-3's 2 plans over central aims never returned the low long service GPT-6 Astra found (its service
    # alone won 9/20 matches; screen/hooks.py astra_serve; screening report §6.1)
    1: dict(noise=0.020, react=0.34, refine=False, aim_y=0.95, aim_x=0.05, serves=("mid",), vp_max=1.4,
            planner="cap", max_plans=4, replan_s=0.06, post=False, aims=None, vys=None),
    # level 2, g1tt-10 (decision only): re-plans every 0.03 s, up to 12 plans (was 0.06 s, 8): with the 60 ms planning
    # budget (PLAN_STEPS) the truth reference's point share against it rose from 0.57 (g1tt-7) to 0.74; with the
    # faster re-plan 0.68 (20 seeds; the planner pool PLANNER_PROCS keeps it within the budget)
    2: dict(noise=0.006, react=0.26, refine=True, aim_y=0.75, aim_x=0.40, serves=("mid", "wide_fh"), vp_max=1.4,
            planner="cap", max_plans=12, replan_s=0.03, post=True, aims=None, vys=None, mix=0.03, serve_mix=True),
    # level 3 (g1tt-13; g1tt-3 to g1tt-12 the non-official level 4; TP2): GROUND TRUTH - the ball's true state at the
    # decision step (position, velocity and spin, no camera latency, no error) rolled out in the venue's own ball model;
    # decides 0.10 s after the player's contact. g1tt-12's level 3 (TP1, removed in g1tt-13) was
    # dict(noise=0.006, v_noise=0.05, truth=True, truth_lag="camera", react=0.14, refine=True, aim_y=0.80, aim_x=0.45,
    #      serves=TP.SERVE_ORDER, vp_max=1.4, planner="cap", max_plans=10, replan_s=0.05, post=True, aims=None,
    #      vys=None, mix=0.03, serve_mix=True)
    3: dict(noise=0.0, react=0.10, refine=True, aim_y=0.80, aim_x=0.45, serves=TP.SERVE_ORDER, vp_max=1.4,
            planner="cap", max_plans=10, replan_s=0.05, post=True, aims=None, vys=None, truth=True, truth_lag=0, mix=0.03,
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
    """The truth level's (level 3, TP2) ground truth: the ball's true state at time t (own frame: position, velocity, spin) rolled out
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
    (levels 1-2; after the bounce on its half, `post`, the samples after it correct the arc) or on the true arc (level
    3): every contact at least 0.12 s after the command's effect step x the level's aims x outgoing speeds, ranked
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


PLANNER_PROCS = 3                   # g1tt-10: planner processes (round robin) on the platform seat's own CPUs, so a
                                    # re-plan every 30 ms fits under a plan's ~35-55 ms (the seat has 8 CPUs; a player
                                    # may plan in parallel too). Where a plan runs never changes the match (PLAN_STEPS)
_NEXT = 0


def start_planners():
    """Start the planner processes now (Program() of a threaded program: before the match, not at its first rally
    decision, where starting them held the program for ~1.5 s: 125 views of backlog, 76 replies dropped)."""
    global _PLANNER
    if _PLANNER is None:
        try:
            _PLANNER = [_Planner() for _ in range(PLANNER_PROCS)]
        except Exception:  # noqa: BLE001
            _PLANNER = False
    return _PLANNER


def _submit(job):
    """Plan a decision in a planner process (PLANNER_PROCS per simulator, round robin; in line, same result, if none
    can start)."""
    global _NEXT
    clean = {k: v for k, v in job.items() if k != "fut"}
    start_planners()
    if _PLANNER is False:
        return _Done(_timed(clean))
    _NEXT = (_NEXT + 1) % len(_PLANNER)
    return _PLANNER[_NEXT].submit(clean)




# ================================================================================================ the world's side
def truth_lag(level: int, cam_lat: int) -> int | None:
    """The steps the level's true ball state is old (None: the level reads no truth): a level with truth_lag
    "camera" the cameras' latency (none since g1tt-13), level 3 none (TP2)."""
    lv = LEVELS[int(level)]
    if not lv.get("truth"):
        return None
    lag = lv.get("truth_lag", 0)
    return int(cam_lat) if lag == "camera" else int(lag)


def view(g, side: str, cam_lat: int, t_lag: int | None) -> dict:
    """What the opponent's program sees at the world's step g.k (Match.platform_observe; plain data): its own robot
    through the state channel (latency 0: the joint sensors, the pelvis IMU, the motion capture, as a seat's
    observation), the ball through the seat's camera channel (its true centre at step k - cam_lat if the ball was in
    play then; the program adds its level's error), the referee's state of the point and the contacts heard (as a
    seat's `heard`), and for the truth level (TP2) the ball's true state t_lag steps ago. Nothing else: never the
    player's commands."""
    k = int(g.k)
    rs, sv = g.rs, g.rs["serve"]
    R = g.W.robots[side]
    st = R.state(g.d)
    cam = None
    e = g.ball_hist.get(k - int(cam_lat))
    if e is not None and e[0]:
        cam = {"k": k - int(cam_lat), "p": GW.own(side, e[1])}
    truth = None
    if t_lag is not None:
        e = g.ball_hist.get(k - int(t_lag))
        if e is not None and e[0]:
            truth = {"k": k - int(t_lag), "p": GW.own(side, e[1]), "v": GW.own(side, e[2]), "w": GW.own(side, e[3])}
    toss = sv["toss"]
    return {"k": k, "point": int(rs["point"]), "server": rs["server"], "serve_phase": bool(rs["serve_phase"]),
            "state": rs["state"], "ball_id": int(rs["ball_id"]), "played_k": int(rs["played_k"]),
            "expect": rs["expect"], "last_hitter": rs["last_hitter"],
            "serve": {"open_k": int(sv["open_k"]), "deadline_k": int(sv["deadline_k"]),
                      "toss_k": None if toss is None else int(toss["k"])},
            "events": [(int(x["k"]), x["kind"]) for x in g.events],
            "robot": {"q": st["q"], "qd": st["qd"], "quat": st["quat"], "gyro": st["gyro"],
                      "gravity": st["gravity"], "pelvis": st["pelvis"]},
            "blocked": R.blocked() is not None, "cam": cam, "truth": truth}


# ================================================================================================ the program
PLAN_STEPS = 6                      # g1tt-10: the program's planning budget. A rally decision planned from the view of
                                    # step k is used from the view of step k + PLAN_STEPS on (60 ms of game time; its
                                    # plan runs in a planner process meanwhile, the striker keeps its 50 Hz); a plan
                                    # not done by then is waited for (counted: plans_late). The same in every mode, so
                                    # the program is a function of its views (local play, the goldens, live)


class Program:
    """The platform's opponent of format match as a player's program (core 0.5.6 platform seat; v0.1 1.4): decide(job)
    gets the view of every step (job = {"k", "unit", "obs": view(...)}, in order) and returns its commands for the
    match: {"type": "joints", q, kp, kd} (the striker's 29 targets at 50 Hz) and {"type": "toss", pos, height} (its
    service), which take effect as a seat's acts. Its level sets only what it perceives (the camera's error, the truth
    of TP2) and how it decides (module docstring), never its robot or controller.

    threaded: plan in the planner process (sim/opp_worker.py) while the striker runs; False (a Game used directly,
    the screens): plan in line, the result used at the same step (PLAN_STEPS), so the moves are the same."""

    def __init__(self, side: str, level: int, seed: int, cam_lat: int, lead: int = 0, lv: dict | None = None,
                 threaded: bool = True, plan_steps: int | None = None):
        if level not in LEVELS:
            raise ValueError(f"opponent level {level} not in {sorted(LEVELS)}")
        self.side, self.level = side, int(level)
        self.lv = dict(LEVELS[self.level], **(lv or {}))
        self.cam_lat, self.lead = int(cam_lat), int(lead)
        self.plan_steps = int(self.lv.get("plan_steps", PLAN_STEPS)) if plan_steps is None else int(plan_steps)
        self.threaded = bool(threaded)
        if self.threaded:
            start_planners()
        self.S = SK.Striker(STRIKER)
        self.rng = np.random.default_rng([int(seed), 4242, self.level])
        self.home = GW.HOME.copy()
        self.n_serves = 0
        self.n_jobs = 0
        self.shots: list[dict] = []        # its decisions (the screens read them; a Game's final fields)
        self.timing = {"plans": 0, "plan_ms": [], "waited_ms": [], "late": 0, "rejected": 0}
        self.serve_plans: dict = {}
        for name in self.lv["serves"]:     # solved at construction (the match's build), not during play
            self._serve_plan(name)
        self.point = None
        self.pending: list = []            # rally decisions being planned: [k_due, job, future]
        self.serve = None
        self.cmd = None
        self.strike_k = None
        self.rest_base = self.home.copy()

    # ------------------------------------------------------------------ bookkeeping
    def _new_point(self, o, k):
        self.point = o["point"]
        self.S.reset()
        self.pending = []                  # a decision of the last point never takes effect
        self.rest_base = self.home.copy()
        if o["server"] not in (None, self.side):
            dx, y = self.lv.get("receive", RECEIVE)     # receiving: stand deeper (and towards its backhand side)
            self.rest_base = np.array([self.home[0] + float(dx), float(y)])
        self.cmd = self.S.rest_command(self.rest_base, k * DT)
        self.samples: list = []            # (t, X) of the current ball, own frame (with the level's error)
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
        self.n_heard = 0
        self.played_k = int(o["played_k"])

    def timing_report(self) -> dict:
        t = self.timing
        ms = sorted(t["plan_ms"])
        q = (lambda f: ms[min(len(ms) - 1, int(f * len(ms)))]) if ms else (lambda f: None)
        return {"plans": t["plans"], "plan_ms": {"p50": q(0.5), "p95": q(0.95), "max": ms[-1] if ms else None},
                "waited_ms_max": max(t["waited_ms"] or [0.0]), "late": t["late"], "rejected": t["rejected"],
                "plan_steps": self.plan_steps, "threaded": self.threaded}

    def digest(self) -> str:
        h = hashlib.sha256(np.ascontiguousarray(self.S.last_act, dtype=np.float64).tobytes())
        h.update(json.dumps([self.n_serves, self.n_jobs, self.strike_k, len(self.shots)], default=str).encode())
        h.update(json.dumps(self.rng.bit_generator.state, default=str).encode())
        return h.hexdigest()

    # ------------------------------------------------------------------ one view
    def decide(self, job: dict) -> dict:
        o, k = job["obs"], int(job["k"])
        if o["point"] != self.point:
            self._new_point(o, k)
        out: list = []
        self._due(k)
        self._heard(o)
        self._perceive(o, k)
        mine = o["server"] == self.side
        if mine and o["serve_phase"] and o["serve"]["toss_k"] is None:
            t = self._serve(o, k)
            if t is not None:
                out.append(t)
        elif mine and o["serve"]["toss_k"] is not None and self.serve and not self.serve["hit"]:
            self._serve_strike(o, k)
        else:
            self._rally(o, k)
        if self.strike_k is not None and k > self.strike_k + 2:
            self.strike_k = None
            self.cmd = self.S.rest_command(self.rest_base, k * DT)
        if k % POLICY_EVERY == 0 and not o["blocked"]:
            cmd = self.cmd
            if cmd["rest"] == 0 and self.strike_k is None:
                cmd["t_strike"] = max(cmd["t_strike"], k * DT + 0.5)     # the ready command stays 0.5 s ahead
            a = self.S(o["robot"], cmd, k * DT)
            out.append({"type": "joints", "q": np.asarray(a["q"], float).tolist(),
                        "kp": np.asarray(a["kp"], float).tolist(), "kd": np.asarray(a["kd"], float).tolist()})
        info = {"state": k}
        if o["cam"] is not None:
            info["camera"] = int(o["cam"]["k"])
        if o["truth"] is not None:
            info["truth"] = int(o["truth"]["k"])
        return {"commands": out, "info_steps": info} if out else {"commands": []}

    # ------------------------------------------------------------------ perception
    def _heard(self, o):
        """The contacts heard (the referee's events of this point): its own bounce times the re-plan."""
        ev = o["events"]
        for kk, kind in ev[self.n_heard:]:
            if kind == f"table_{self.side}" and self.bounce_t is None:
                self.bounce_t = kk * DT
            elif kind == f"table_{GW.OTHER[self.side]}" and self.other_bounce_t is None:
                self.other_bounce_t = kk * DT
        self.n_heard = len(ev)

    def _perceive(self, o, k):
        """The ball through the seat's camera channel (every frame: a frame per control step), with its level's
        error; a new ball (the toss, a strike) starts a new flight segment."""
        key = (o["point"], o["ball_id"])
        if key != self.ball_key:
            self.ball_key, self.samples, self.plans, self.bounce_t, self.t_bounce = key, [], 0, None, None
            self.other_bounce_t, self.first_cmd_t, self.last_plan_t = None, None, None
            self.ball_serve = bool(o["serve_phase"])      # this flight is a service (it bounces on both halves)
            self.played_k = int(o["played_k"])
            self.n_heard = 0
            self._heard(o)
        cam = o["cam"]
        if cam is not None and cam["k"] >= self.played_k and cam["k"] % CAM_EVERY == 0:
            X = np.asarray(cam["p"], float) + self.rng.normal(0.0, self.lv["noise"], 3)
            self.samples.append((cam["k"] * DT, X))

    # ------------------------------------------------------------------ the rally
    def _rally(self, o, k):
        if o["state"] != "live" or o["expect"] != self.side or o["last_hitter"] == self.side:
            return
        lv = self.lv
        t_hit = o["played_k"] * DT
        t = k * DT
        if self.plans == 0 and t < t_hit + lv["react"]:
            return
        start_t = self.played_k * DT
        if lv.get("planner") == "cap":
            if self.plans >= lv.get("max_plans", 1):
                return
            if self.plans > 0 and (t - self.last_plan_t < lv.get("replan_s", 0.06) or
                                   (self.strike_k is not None and self.strike_k * DT - t < lv.get("replan_cut", 0.12))):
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
        truth = None
        if lv.get("truth"):
            tr = o["truth"]
            if tr is None or tr["k"] < self.played_k:
                return
            bp, bv, bw = (np.asarray(tr[x], float) for x in ("p", "v", "w"))
            if lv.get("truth_lag") == "camera":          # a camera-lag truth level (g1tt-12's TP1; none since g1tt-13)
                bp = bp + self.rng.normal(0.0, lv["noise"], 3)
                bv = bv + self.rng.normal(0.0, lv.get("v_noise", 0.0), 3)
            truth = {"k": int(tr["k"]), "p": bp.tolist(), "v": bv.tolist(), "w": bw.tolist()}
        self.plans += 1
        self.last_plan_t = t
        lead = self.lead + self.plan_steps                  # the decision is used plan_steps later, in effect at + L
        job = {"id": self.n_jobs, "k": int(k), "lead": lead, "ball": list(self.ball_key), "plan": self.plans,
               "samples": [(float(ts), np.asarray(X, float).tolist()) for ts, X in self.samples],
               "played_k": int(self.played_k), "bounce_t": self.bounce_t, "start_t": start_t,
               "first_cmd_t": self.first_cmd_t, "truth": truth,
               "u": self._ball_u() if lv.get("mix") else None,                # the mixed choice's draw (the seed's)
               "pelvis": np.asarray(o["robot"]["pelvis"], float)[:2].tolist(),
               "lv": {x: lv[x] for x in LV_JOB if x in lv}}
        self.n_jobs += 1
        fut = _submit(job) if self.threaded else _Done(_timed(job))
        self.pending.append([int(k) + self.plan_steps, job, fut])

    def _due(self, k):
        """The rally decisions whose budget is over (planned from the view of k - plan_steps or earlier) take effect
        now, in order; one still planning is waited for (plans_late)."""
        keep = []
        for item in self.pending:
            k_due, job, fut = item
            if k_due > k:
                keep.append(item)
                continue
            if not fut.done():
                self.timing["late"] += 1
                t1 = time.perf_counter()
                fut.result()
                self.timing["waited_ms"].append(round(1000 * (time.perf_counter() - t1), 1))
            res, ms = fut.result()
            self.timing["plans"] += 1
            self.timing["plan_ms"].append(ms)
            if res is not None:
                self.install(res, k)
        self.pending = keep

    def _ball_u(self):
        """The mixed choice's draw, one per ball (g1tt-7): every re-plan of a ball picks at the same place among the
        options within `mix` of the best."""
        if getattr(self, "_u_key", None) != self.ball_key:
            self._u_key, self._u = self.ball_key, float(self.rng.random())
        return self._u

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
        """The serve's plan (toss, stroke, stance): solved once per recipe, before play."""
        if name not in self.serve_plans:
            self.serve_plans[name] = TP.serve_plan((self.lv.get("recipes") or TP.G1_SERVES)[name])
        return self.serve_plans[name]

    def _serve(self, o, k):
        sv = o["serve"]
        if self.serve is None or self.serve["point"] != o["point"]:
            names = self.lv["serves"]
            name = (names[int(self.rng.integers(len(names)))] if self.lv.get("serve_mix") and len(names) > 1
                    else names[self.n_serves % len(names)])          # serve_mix: the seed's draw, else in turn
            plan = self._serve_plan(name)
            self.serve = {"point": o["point"], "name": name, "plan": plan, "move_k": k, "tossed": None,
                          "hit": False}
            if plan is not None:
                self.rest_base = np.asarray(plan[1]["stance"], float)
                self.cmd = self.S.rest_command(self.rest_base, k * DT)
        S = self.serve
        if S["tossed"] is not None and k - S["tossed"] > 4 + self.lead:   # its toss was refused: decide again
            S["tossed"] = None
            self.n_serves -= 1
        if S["plan"] is None or S["tossed"] is not None or k < sv["open_k"]:
            return None
        if k % POLICY_EVERY:                            # the toss on the striker's 50 Hz grid (the serve's timing)
            return None
        pel = np.asarray(o["robot"]["pelvis"], float)[:2]
        ke = k + self.lead
        settled = (np.max(np.abs(pel - self.rest_base)) < 0.06 and ke - S["move_k"] >= int(round(SETTLE_S / DT)))
        if settled or ke >= sv["deadline_k"] - 150:
            toss, _a = S["plan"]
            S["tossed"] = k
            self.n_serves += 1
            return {"type": "toss", "pos": [float(x) for x in toss["pos"]], "height": float(toss["height"])}
        return None

    def _serve_strike(self, o, k):
        """The service's stroke, decided when the toss is seen (timed from the toss the world shows)."""
        S = self.serve
        _t, a = S["plan"]
        k_hit = int(o["serve"]["toss_k"]) + 10 + int(round(a["t_from_projection"] / DT))   # serve.TOSS_REST_STEPS
        S["hit"] = True
        self.cmd = {"base": np.asarray(a["stance"], float), "p": np.asarray(a["pos"], float),
                    "v": np.asarray(a["vel"], float), "n": np.asarray(a["normal"], float), "t_strike": k_hit * DT,
                    "rest": 0}
        self.strike_k = k_hit
        self.shots.append({"k": int(k), "serve": S["name"], "k_strike": k_hit})
        self.rest_base = self.home.copy()


class Opponent:
    """A Program driving `side` of a Game in line, called before each step (the screens' level-against-level and
    serve tools: g1tt-9's Opponent interface): control(k) gives it the view of step k and applies its commands."""

    def __init__(self, game, side: str, level: int, seed: int, lv: dict | None = None, timing=None, inline=True):
        tm = timing or default_timing()
        self.g, self.side = game, side
        self.cam = int(tm.latency("camera") or 0)
        self.tlag = truth_lag(level, self.cam)
        self.P = Program(side, int(level), int(seed), self.cam, int(tm.lead()), lv=lv, threaded=False)

    @property
    def shots(self):
        return self.P.shots

    def heard(self, ev):
        pass

    def new_point(self, k):
        pass

    def timing_report(self):
        return self.P.timing_report()

    def control(self, k):
        res = self.P.decide({"k": int(k), "unit": len(self.g.points), "obs": view(self.g, self.side, self.cam,
                                                                                 self.tlag)})
        for c in res.get("commands") or ():
            if c["type"] == "toss":
                self.g.toss(self.side, c["pos"], c["height"])
            else:
                self.g.install(self.side, c)


# ================================================================================================ retest opponents
# format match's retest-only levels (sport.toml [devworld.practice_player] platform_levels; never offered to a seat:
# not in [formats.match] levels, the official ladder, the seeds, the instruction or /spec): the platform's practice
# player (practice_player/, in the simulator directory only when these levels are declared: tools/sportlib.py) on
# robot B as it plays in a practice world (the growth re-test's strongest tier, framework/growth)
PARTNERS = {21: "refpartner:RefPartner"}    # the reference with the ball's true position (practice player since g1tt-12)


def _partner_class(ref: str):
    import importlib
    d = str(HERE.parent / "practice_player")
    if d not in sys.path:
        sys.path.insert(0, d)
    mod, cls = ref.split(":")
    return getattr(importlib.import_module(mod), cls)


class PartnerProgram:
    """A retest-only level's opponent program (Program's interface: decide(job) per step, in the platform seat or in
    line): the practice player (PARTNERS) with what its practice world gives it: its seat's view (job["obs"] =
    Match.partner_view: the whitelisted state of robot B with state.robot.practice_truth, sport.toml
    [devworld.practice_player] truth_state; no images: realtime_images = false) and its /spec (Match.partner_spec), a
    decision every `every` control steps (sport.toml [devworld.practice_player] every, as its practice world calls it), its act body checked by the joint layer (parse = the plugin's
    validate; a refused body is counted, as a seat's) and taking effect at the seat's L after its decision step, as
    every level's commands."""

    def __init__(self, level: int, seed: int, spec: dict, parse, every: int):
        self.level, self.ref = int(level), PARTNERS[int(level)]
        self.player = _partner_class(self.ref)(spec, "B", int(seed))
        self.every = max(1, int(every))
        self.parse = parse
        self.shots: list = []
        self.stats = {"decisions": 0, "acts": 0, "refused": 0, "faults": 0, "act_ms": []}
        self.n = 0

    def decide(self, job: dict) -> dict:
        k = int(job["k"])
        if k % self.every:
            return {"commands": []}
        self.stats["decisions"] += 1
        t0 = time.perf_counter()
        try:
            body = self.player.act(job["obs"])
        except Exception:  # noqa: BLE001  (the player failed: no act this time, as in its practice world)
            self.stats["faults"] += 1
            return {"commands": []}
        self.stats["act_ms"].append(1e3 * (time.perf_counter() - t0))
        if body is None:
            return {"commands": []}
        try:
            cmd = self.parse(body)
        except Exception:  # noqa: BLE001  (Refused: as a seat's refused act)
            self.stats["refused"] += 1
            return {"commands": []}
        self.stats["acts"] += 1
        self.n += 1
        return {"commands": [cmd], "info_steps": {"state": k, "truth": k}}

    def timing_report(self) -> dict:
        st = dict(self.stats)
        ms = sorted(st.pop("act_ms")) or [0.0]
        return {"partner": self.ref, "every_steps": self.every, **st,
                "act_ms": {"p50": round(ms[len(ms) // 2], 3), "max": round(ms[-1], 3)}}

    def digest(self) -> str:
        return hashlib.sha256(json.dumps([self.ref, self.n, self.stats["decisions"]]).encode()).hexdigest()
