"""The drone's hooks for the post-match evaluator of the low level (framework/skilleval/evaluate.py; sport.toml [modes.low]
evaluator).

skill_spec()                  what every call of the skill receives as `spec`: the low-level seat's vehicle, flight
                              controller, timing, action and the skill contract (plugin.inloop_skill_spec)
platform()                    our implementation of fly (flyskill.FlyController, the high level's), one per run
api_case(case, skill)         one hidden request: the race restored to the case's start state (race.Race.restore), the
                              skill's fly command at k_eff = the state's step, step() every 2 control steps, measured
                              at the end of the duration (skill_api.FLY measured)
competition_match(skill, s)   our fixed reference strategy (builtin_players.Pilot with the true course, fly every
                              0.1 s) with its fly calls lowered by the skill and step() every 2 control steps; one
                              round on level s // 1000, course seed s % 1000; success = the round finished

  python3 sports/drone/lowlevel/evaluator.py record DIR      (sport image, repo root) the platform's reference rounds
                                                             -> DIR/cases.jsonl (candidate requests with start states)
  python3 sports/drone/lowlevel/evaluator.py make-cases DIR  keep the feasible ones -> lowlevel/cases/
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
for p in (SPORT_DIR, *(q for q in (SPORT_DIR.parent, SPORT_DIR.parents[1]) if (q / "core").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import builtin_players as bp  # noqa: E402
import flyskill  # noqa: E402
import plugin as P  # noqa: E402
import race as R  # noqa: E402
from core.sport import Refused  # noqa: E402
from skilleval import cases as C  # noqa: E402
from skilleval.sandbox import SkillError  # noqa: E402
from skill_api import CONTRACTS, FLY  # noqa: E402

DT = R.DT
STEP_EVERY = 2
COMPETITION_SEEDS = [1001, 1002, 1003, 2001, 2002, 2003, 3001, 3002, 3003]
CASE_SEEDS = {1: range(101, 109), 2: range(201, 209), 3: range(301, 309)}   # the reference's rounds for the cases
CASE_EVERY_S = 2.0          # a candidate request every 2 game seconds of a round
CASE_AHEAD_S = 0.8          # the request: the reference's own command this much later, held for this long
MAX_CASES = 200             # hidden + public
_SPEC: dict = {}


def skill_spec() -> dict:
    if not _SPEC:
        import tomllib
        lo = tomllib.loads((SPORT_DIR / "sport.toml").read_text())["modes"]["low"]
        sp = P.inloop_skill_spec()
        sp["skill_contract"] = FLY.describe(lo["deliverable"])
        _SPEC.update(sp)
    return json.loads(json.dumps(_SPEC))


class Platform:
    """Our implementation: the high level's fly (flyskill.FlyController), one controller per run."""

    PLATFORM = True

    def __init__(self):
        self.c = None

    def _ctl(self, spec):
        if self.c is None:
            self.c = flyskill.FlyController(spec or P.skill_spec())
        return self.c

    def fly(self, vx, vy, vz, yaw_rate, duration, *, state, spec=None):
        return self._ctl(spec).fly(vx, vy, vz, yaw_rate, duration, state)

    def step(self, *, state, spec=None):
        return self._ctl(spec).step(state)


def platform():
    return Platform()


def _call(skill, fn: str, *args, state: dict):
    try:
        return skill.call(fn, *args, state=state)
    except SkillError:
        return None


def state_of(race) -> dict:
    """What a skill call sees as `state`: the low level's observe fields of the drone (no images, no course) and the
    control step."""
    st = race.status(truth=True)                 # the diagnostic measures the controller on an ideal state estimate
    st["step"] = int(race.tick)
    return st


def _submit(race, cmd, refused: list) -> None:
    """A skill's command through the low level's checks (plugin.AcroLayer) into the drone, as in the match."""
    if not cmd:
        return
    try:
        c = P.AcroLayer().parse("A", cmd, None, {})
    except Refused as e:
        refused.append(str(e)[:120])
        return
    if c["type"] == "acro" and not race.done:
        race.act(P.low_action(c))


def heading(race) -> float:
    m = race.data.xmat[race.body].reshape(3, 3)
    return math.atan2(m[1, 0], m[0, 0])


def tilt_deg(race) -> float:
    m = race.data.xmat[race.body].reshape(3, 3)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(m[2, 2])))))


def api_case(case: dict, skill) -> dict:
    if "start" not in case:
        return {"measured": False, "why": "a practice view has no start state"}
    race = R.Race.restore(case["start"])
    req = case["request"]
    has_step = skill.has("step")
    refused: list = []
    k0 = race.tick
    k_end = k0 + max(1, int(math.ceil(float(req["duration"]) / DT - 1e-9)))
    v0 = np.array(race.data.qvel[:3])
    h0 = heading(race)
    target = np.array([req["vx"], req["vy"], req["vz"]], float)
    _submit(race, _call(skill, "fly", *FLY.args_of(req), state=state_of(race)), refused)
    tilt, thr = 0.0, []
    while race.tick < k_end and not race.done:
        if race.tick > k0 and race.tick % STEP_EVERY == 0 and has_step:
            _submit(race, _call(skill, "step", state=state_of(race)), refused)
        thr.append(float(race.command["throttle"]))
        race.step()
        tilt = max(tilt, tilt_deg(race))
    crashed = int(race.reason in ("collision", "out_of_bounds"))
    v = np.array(race.data.qvel[:3])
    dyaw = (heading(race) - h0 - float(req["yaw_rate"]) * (k_end - k0) * DT + math.pi) % (2 * math.pi) - math.pi
    return {
        "measured": True,
        "vel_err": round(float(np.linalg.norm(v - target)), 5),
        "dv_req": round(float(np.linalg.norm(target - v0)), 5),
        "yaw_err_deg": round(abs(math.degrees(dyaw)), 4),
        "refused": len(refused),
        "refused_why": refused[:2],
        "crashed": crashed,
        "reason": race.reason,
        "tilt_max_deg": round(tilt, 3),
        "throttle_mean": round(float(np.mean(thr)) if thr else 0.0, 4),
        "level": int(case["start"]["level"]),
    }


# ------------------------------------------------------------------ the competition test
def truth_of(race) -> dict:
    """The true course of one round for the reference strategy (the competition test runs on the simulator side)."""
    return {"gates": [(g.center, g.normal) for g in race.gates],
            "panels": [{"center": p.center, "dir": np.array([math.cos(p.yaw), math.sin(p.yaw), 0.0])}
                       for p in race.panels],
            "shutters": [{"gate": s.gate.number, "amplitude": s.amplitude, "period": s.period, "phase": s.phase}
                         for s in race.shutters]}


def _reference_spec(race) -> dict:
    sp = race.spec()
    sp["race_timing"] = sp.pop("timing")
    return sp


def competition_match(skill, seed: int, record: list | None = None) -> dict:
    level, mseed = divmod(int(seed), 1000)
    race = R.Race(mseed, level, 1)
    pilot = bp.Pilot(_reference_spec(race), bp.Reference.VMAX, truth_of(race))
    has_step = skill.has("step")
    refused: list = []
    nxt, n_fly = 0.0, 0
    while not race.done:
        st = state_of(race)
        if st["time_s"] >= nxt - 1e-9:
            nxt = st["time_s"] + bp.CADENCE
            v, yr = pilot.command(st, None)
            a = bp.fly_cmd(v, yr)
            req = {k: a[k] for k in FLY.args}
            if record is not None:
                record.append({"t": st["time_s"], "tick": race.tick, "req": req,
                               "start": race.snapshot() if _due(record, st["time_s"]) else None})
            _submit(race, _call(skill, "fly", *FLY.args_of(req), state=st), refused)
            n_fly += 1
        elif has_step and race.tick % STEP_EVERY == 0:
            _submit(race, _call(skill, "step", state=st), refused)
        race.step()
    res = race.result()
    return {"seed": seed, "level": level, "match_seed": mseed, "success": int(res["finished"]),
            "time_s": res["finish_time_s"] or 0.0, "gates": res["gates_passed"], "gates_total": res["gates_total"],
            "crashed": int(res["reason"] in ("collision", "out_of_bounds")), "refused": len(refused),
            "fly_calls": n_fly}


def _due(record: list, t: float) -> bool:
    last = next((r["t"] for r in reversed(record) if r.get("start") is not None), None)
    return t >= 1.0 and (last is None or t - last >= CASE_EVERY_S - 1e-9)


def competition_summary(rows: list[dict]) -> dict:
    out = {}
    for lv in sorted({r["level"] for r in rows if "level" in r}):
        rs = [r for r in rows if r.get("level") == lv]
        done = [r["time_s"] for r in rs if r.get("success")]
        out[f"L{lv}"] = {"finished": f"{len(done)}/{len(rs)}",
                         "mean_time_s": round(sum(done) / len(done), 2) if done else None}
    return out


# ------------------------------------------------------------------ building the cases
def record(out_dir: str) -> None:
    """Our reference strategy with our implementation (the platform) on the case rounds; a candidate every
    CASE_EVERY_S: the start state and, as the request, the reference's own command CASE_AHEAD_S later held for
    CASE_AHEAD_S."""
    from skilleval.sandbox import InProcessSkill

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    rows = []
    for level, seeds in CASE_SEEDS.items():
        for s in seeds:
            rec: list = []
            r = competition_match(InProcessSkill(platform(), context={"spec": skill_spec()}), level * 1000 + s, rec)
            for i, row in enumerate(rec):
                if row["start"] is None:
                    continue
                ahead = next((x for x in rec[i:] if x["t"] >= row["t"] + CASE_AHEAD_S - 1e-9), None)
                if ahead is None:
                    continue
                req = dict(ahead["req"], duration=CASE_AHEAD_S)
                rows.append({"id": f"L{level}-s{s}-t{row['tick']}", "request": req, "start": row["start"],
                             "level": level})
            print(json.dumps({k: r[k] for k in ("seed", "success", "time_s", "gates")}), flush=True)
    C.write(Path(out_dir) / "cases.jsonl.gz", rows)
    print(len(rows), "candidates")


def make_cases(record_dir: str, share: float = 0.25) -> tuple[int, int]:
    """Keep a candidate if our implementation meets it (FLY judged success, no contact) and it asks for a real change
    (dv_req >= 1 m/s or a turn of at least 0.3 rad): the boundary baseline must not pass it by doing nothing."""
    from skilleval.sandbox import InProcessSkill

    keep = []
    for c in C.load(Path(record_dir) / "cases.jsonl.gz"):
        m = api_case(c, InProcessSkill(platform(), context={"spec": skill_spec()}))
        turn = abs(c["request"]["yaw_rate"] * c["request"]["duration"])
        if not FLY.judge(m)["success"] or (m["dv_req"] < 1.0 and turn < 0.3):
            continue
        state = {k: v for k, v in state_of(R.Race.restore(c["start"])).items() if k in ("robot", "command", "step")}
        keep.append({**c, "state": state,
                     "reference": {k: m[k] for k in ("vel_err", "dv_req", "yaw_err_deg", "tilt_max_deg")}})
    stride = max(1, len(keep) // MAX_CASES)
    keep = keep[::stride][:MAX_CASES]             # spread over the rounds and levels
    public, hidden = C.split(keep, share)
    C.write(HERE / "cases" / "hidden.jsonl.gz", hidden)
    C.write(HERE / "cases" / "public.jsonl", [C.practice_view(r) for r in public])
    return len(hidden), len(public)


if __name__ == "__main__":
    if sys.argv[1:2] == ["record"]:
        record(sys.argv[2])
    elif sys.argv[1:2] == ["make-cases"]:
        print("hidden, public:", make_cases(sys.argv[2]))
    else:
        print(__doc__)
