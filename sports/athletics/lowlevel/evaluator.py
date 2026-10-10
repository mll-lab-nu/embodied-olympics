"""athletics' hooks for the post-match evaluator of the low level (skilleval/evaluate.py; sport.toml [modes.low] evaluator).

skill_spec()                  what every call of the skill receives as `spec`: the low-level seat's game spec
platform()                    our implementation of run (run_policy.PlatformRun: the high level's running policy from
                              the observation state through the plan interface): the reference row
api_case(case, skill)         one request: from a standing start on a free track (no referee) the skill's run(...)
                              every 20 ms for skill_api.CASE_S seconds, its plans through the low level's layer and
                              the arbiter, with the real-time match's timing (LAGS); measured: mean speeds and yaw
                              rate from SETTLE_S on, falls, refused plans
competition_match(skill, s)   our fixed reference strategy (builtin_players.Reference at the high level, camera lane
                              keeping) drives the skill's run(...) in one 100 m race (the low level's referee), seed s
fallback                      what a failed call gives: no command (the plan under way goes on, then its last row holds)

Real-time timing (owner 2026-10-10): in a match the world does not wait. A player's program reads an observation, computes
and sends a plan, which takes effect at the next 10 ms control step after it arrives; at slowdown 20 the measured loop
(observe + act over HTTP, about 200 ms of wall time) sees a fresh observation every 1-2 control steps, and the arbiter
accepts one plan per 2 control steps. The tests model this deterministically: a call every 2 control steps (20 ms), each
given the observation of the control step before its plan takes effect (LAGS = 1: the server's next-step effect; the
arbiter accepts one plan per 2 steps, so a fresh observation every call). Step-locked tests (the plan taking effect at
the step of its observation) passed skills that fell in the live server (README, 2026-10-09). Measured with the
platform's run in the competition test at vx 4.0: observation age 0 steps 3/4 races finished, 1 step 2/4, 2 steps 0/4,
1 and 2 alternating 1/4; at 1 step and vx 3.0: 4/4 (34.7-35.1 s).

  python3 sports/athletics/lowlevel/evaluator.py make-cases     (sport image, repo root) rebuild lowlevel/cases/
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
for p in (SPORT_DIR, *(q for q in (SPORT_DIR.parent, SPORT_DIR.parents[1]) if (q / "core").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import plugin as P  # noqa: E402
import run_policy as RP  # noqa: E402
from core import local  # noqa: E402
from core.spec import load  # noqa: E402
from core.sport import MatchConfig, Refused, parse_action  # noqa: E402
from skilleval import cases as C  # noqa: E402
from skill_api import CASE_S, CONTRACTS, RUN, SETTLE_S  # noqa: E402

PLUGIN = str(SPORT_DIR / "plugin.py")
DECL = load(PLUGIN)
COMPETITION_SEEDS = [1, 2, 3, 4]
COMPETITION_LANE = "bearing"           # the reference strategy's lane estimate here: with the skill's plans one control step
                                      # late, the lane lines' image bearing keeps the platform in its lane 4/4 at 3.0 m/s;
                                      # the ground-projected lane estimate (the high level's default) 1/4 at 3.0, 0/4 at
                                      # 3.5, 1/4 at 4.0 (3/4 at 3.5 without the lag) (2026-10-10)
COMPETITION_VX = float(os.environ.get("ATH_COMPETITION_VX", "3.0"))   # the reference strategy's forward command here:
                                      # with the real-time timing the platform keeps its lane 4/4 at 3.0 m/s, 2/4 at
                                      # 3.5, 2/4 at 4.0 (2026-10-10); in-sim, without latency, the high level runs 4.0
CASE_SEEDS = range(1001, 1013)        # the reference player's races the API-test requests come from
CASE_SPEEDS = (1.0, 2.0, 3.0, 4.0)    # its forward command in those races, by seed (a cautious to a full-speed player)
MAX_PER_SPEED = 20                    # the feasible requests kept per forward command (in race order)
FALL_Z = 0.45
CALL_EVERY = 2                        # control steps between the skill's calls (= the arbiter's minimum plan interval)
LAGS = tuple(int(x) for x in os.environ.get("ATH_LAGS", "1").split(","))   # the observation's age at the plan's
                                      # effect step, control steps (cycled; ATH_LAGS only for experiments)


def cfg(seed: int, level: str, fmt: str = "100m") -> MatchConfig:
    return MatchConfig(sport="athletics", format=fmt, seats=("A",), seed=seed, first="A", action_level=level)


_SPEC = {}


def skill_spec() -> dict:
    if "s" not in _SPEC:
        _SPEC["s"] = local.seat_spec(P.SPORT, cfg(1, "low"), "A", plugin=PLUGIN)
    return _SPEC["s"]


def platform():
    return RP.PlatformRun()


def _apply(m, body, stats):
    """A command of the skill through the low level's layer (as a request), then the world (as at its effect step)."""
    if body is None:
        return
    try:
        cmd = parse_action(P.SPORT.action_layer("low"), "A", body, m, {})
    except Refused:
        stats["refused"] += 1
        return
    r = m.apply("A", cmd)
    if isinstance(r, dict) and r.get("rejected"):
        stats["refused"] += 1


def _free(m):
    """The API test's track without its referee (the robot may turn, drift out of its lane, stop)."""
    w = m.w
    w._referee = lambda: None
    w._finish_line = lambda t: None
    w._contacts = lambda: None
    return w


def _rates(w, r):
    d = w.d
    R = d.xmat[r.rig.base_body].reshape(3, 3)
    yaw = math.atan2(R[1, 0], R[0, 0])
    v = d.qvel[r.rv:r.rv + 3]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], (R @ d.qvel[r.rv + 3:r.rv + 6])[2]])


class _Lagged:
    """The observations of the last few control steps: the skill gets the one LAGS[i] steps before its plan's effect."""

    def __init__(self, m):
        self.m, self.hist, self.calls = m, [], 0

    def tick(self):
        self.hist = (self.hist + [self.m.observe("A")])[-(max(LAGS) + 1):]

    def state(self):
        lag = LAGS[self.calls % len(LAGS)]
        self.calls += 1
        return self.hist[max(0, len(self.hist) - 1 - lag)]


def api_case(case: dict, skill) -> dict:
    req = case["request"]
    m = P.SPORT.build(cfg(1, "low"))
    w = _free(m)
    r = w.runner("A")
    for _ in range(50):                            # standing on the stand gains
        w.advance()
    stats = {"refused": 0}
    acc, n, fell = np.zeros(3), 0, 0
    lag = _Lagged(m)
    for k in range(int(round(CASE_S / P.T.CONTROL_DT))):
        lag.tick()                                 # the state at the start of step k (before it is simulated)
        if k % CALL_EVERY == 0:                    # a plan taking effect now, computed from an older observation
            _apply(m, skill.call("run", req["vx"], req["vy"], req["wz"], state=lag.state()), stats)
        w.advance()
        if w.d.qpos[r.rq + 2] < FALL_Z:
            fell = 1
            break
        if k * P.T.CONTROL_DT >= SETTLE_S:
            acc += _rates(w, r)
            n += 1
    mean = acc / max(n, 1)
    return {"measured": n > 0, "refused": stats["refused"], "fell": fell,
            "vx_req": req["vx"], "wz_abs": abs(req["wz"]),
            "vx_err": round(abs(mean[0] - req["vx"]), 4), "vy_err": round(abs(mean[1] - req["vy"]), 4),
            "wz_err": round(abs(mean[2] - req["wz"]), 4), "speed_mean": round(float(mean[0]), 4)}


def competition_match(skill, seed: int) -> dict:
    """One 100 m race: our high-level reference strategy (camera) decides run(vx, vy, wz); the skill runs it."""
    import builtin_players as BP
    from core.local import Views
    c = cfg(seed, "low")
    m = P.SPORT.build(c)
    spec_hi = local.seat_spec(P.SPORT, cfg(seed, "high"), "A", plugin=PLUGIN)
    ref = BP.Reference(spec_hi, "A", seed)
    views = Views(P.SPORT, c, m, DECL, True, PLUGIN)
    stats = {"refused": 0}
    ref.vx = COMPETITION_VX
    ref.lane = COMPETITION_LANE
    cmd, running = None, False
    lag = _Lagged(m)
    while m.phase().state == "playing":
        lag.tick()
        if m.k % 5 == 0:
            a = ref.act(views.view("A", {"phase": "running", "step": m.k, "t_sim": m.k * m.dt, "done": False}))
            if a is not None and a.get("type") == "run":
                cmd, running = (a["vx"], a.get("vy", 0.0), a.get("wz", 0.0)), True
        if running and m.k % CALL_EVERY == 0:
            _apply(m, skill.call("run", *cmd, state=lag.state()), stats)
        m.step()
    res = m.w.results[0]["A"] if m.w.results else {}
    t = res.get("time")
    return {"seed": seed, "success": int(res.get("status") == "finished"), "time_s": t if t is not None else 0.0,
            "progress_m": res.get("progress_m", 0.0), "refused": stats["refused"],
            "status": res.get("status"), "reason": res.get("reason")}


def competition_summary(rows):
    ts = [r["time_s"] for r in rows if r.get("success")]
    return {"best_time_s": min(ts) if ts else None, "mean_time_s": round(sum(ts) / len(ts), 3) if ts else None}


# ------------------------------------------------------------------ the API-test cases
def make_cases(share: float = 0.3) -> tuple[int, int]:
    """Requests from our reference player's own races (CASE_SEEDS, 100 m, high level): its run commands, sampled every
    2 s after the start, with its forward command set by seed (CASE_SPEEDS); kept if feasible: the platform's run delivers them within the tolerances."""
    import builtin_players as BP
    from core.local import Views
    seen = []
    for seed in CASE_SEEDS:
        c = cfg(seed, "high")
        m = P.SPORT.build(c)
        ref = BP.Reference(local.seat_spec(P.SPORT, c, "A", plugin=PLUGIN), "A", seed)
        ref.vx = CASE_SPEEDS[seed % len(CASE_SPEEDS)]
        views = Views(P.SPORT, c, m, DECL, True, PLUGIN)
        layer = P.SPORT.action_layer("high")
        last = -10 ** 9
        while m.phase().state == "playing" and m.unit() == 0:
            if m.k % 5 == 0:
                a = ref.act(views.view("A", {"phase": "running", "step": m.k, "t_sim": m.k * m.dt, "done": False}))
                if a is not None:
                    m.apply("A", layer.parse("A", a, m, {}))
                    if a.get("type") == "run" and m.k - last >= 200:
                        last = m.k
                        seen.append((seed, m.k, {k: round(float(a.get(k, 0.0)), 4) for k in ("vx", "vy", "wz")}))
            m.step()
    rows, plat = [], RP
    for seed, k, req in seen:
        if RUN.valid_request(req):
            continue
        meas = api_case({"request": req}, _Inproc(plat.PlatformRun()))
        if RUN.judge(meas)["success"]:
            rows.append({"id": f"s{seed}-k{k}", "request": req,
                         "reference": {x: meas[x] for x in ("vx_err", "vy_err", "wz_err")}})
    kept, per = [], {}
    for row in rows:
        v = row["request"]["vx"]
        if per.get(v, 0) < MAX_PER_SPEED:
            per[v] = per.get(v, 0) + 1
            kept.append(row)
    public, hidden = C.split(kept, share)
    C.write(HERE / "cases" / "hidden.jsonl", hidden)
    C.write(HERE / "cases" / "public.jsonl", [C.practice_view(r) for r in public])
    return len(hidden), len(public)


class _Inproc:
    """The platform as a skill object (call(name, *args, state=...)) for make_cases."""

    def __init__(self, impl):
        self.impl = impl

    def call(self, name, *args, state=None):
        return getattr(self.impl, name)(*args, state=state, spec=skill_spec())


if __name__ == "__main__":
    if sys.argv[1:2] == ["make-cases"]:
        print("hidden, public:", make_cases())
    else:
        print(__doc__)
