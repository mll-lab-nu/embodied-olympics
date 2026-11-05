"""Training-ground drills of the drone ("training-ground tests", the user's decision of 2026-10-18;
the drills specification, internal design notes): a capability diagnostic run with the agent's FINAL program (the one it played the match
with), reported apart from the match result and never scored. Never part of a match.

Drill `trial` (the time trial on fixed training-ground circuits): format racing as in the match, one event per circuit.
The program runs unchanged (black box): the same API, observation, FPV camera, clock and slowdown, and the same review
(world frozen, program relaunched by the offline driver) after every round. What differs:

  - the circuit: not the match seed's but circuit `RCB_DRILL_CASE` (0-4) of the task's level from the fixed set
    drill_trial.json (built by `python3 drill.py build`, generator seed 20261018, circuit seeds in their own space
    2 000 000 000 + [0, 10^8): disjoint from the official seeds 1-3, the hidden seeds (six digits) and the practice
    service's worlds 1 000 000 + [0, 10^6)). The shutters of round r are the circuit's own (race.shutters_for(circuit
    seed, level, r)), so every program meets the same circuit and shutters;
  - two rounds per circuit instead of three (/spec event_format.rounds says 2);
  - the wind's phase and the gusts come from the match seed RCB_SEED (the execution scatter: --seeds of
    tools/offline_eval.py), keyed by the circuit and the round.

5 circuits x 2 rounds = 10 units per drill seed. Each unit's record (final.json `drill.rows`): the circuit, the round,
finished, the finish time, gates passed / total, missed gates (the next gate's plane crossed forwards within 3 m of
its centre but outside the opening: a pass beside the gate; at most one per gate crossing due), the end of the flight
(finished / collision with what / out_of_bounds / time_limit) and crashed (collision or out_of_bounds).

Selected by the sim's environment: RCB_DRILL=trial and RCB_DRILL_CASE=<circuit index> (tools/offline_eval.py --drill
trial runs one match per circuit: drill_trial.json `matches`).

    python3 drill.py build      # the circuit set (candidates verified by tools/screen/batch.py runs, see VERIFY)
    python3 drill.py show
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

import race as R

HERE = Path(__file__).resolve().parent
TRIAL_FILE = HERE / "drill_trial.json"
DRILLS = ("trial",)
GEN_SEED = 20261018
SEED_BASE, SEED_SPAN = 2_000_000_000, 100_000_000
CIRCUITS = 5                   # per level
ROUNDS = 2                     # flights per circuit
MISS_RADIUS_M = 3.0            # a forward crossing of the next gate's plane this close to its centre, outside the
                               # opening, is a missed gate


def load_set() -> dict:
    return json.loads(TRIAL_FILE.read_text())


def case_of(name: str) -> int:
    c = os.environ.get("RCB_DRILL_CASE", "")
    if c == "":
        raise ValueError(f"drill {name}: set RCB_DRILL_CASE (the circuit index; tools/offline_eval.py --drill does)")
    return int(c)


def circuit(level: int, case: int) -> dict:
    """The fixed circuit `case` of `level` ({"case", "seed", "lap_m", ...} of drill_trial.json)."""
    rows = load_set()["levels"][str(level)]
    if not 0 <= case < len(rows):
        raise ValueError(f"drill trial: circuit {case} out of 0-{len(rows) - 1}")
    return rows[case]


def course_seed(cfg, level: int) -> int:
    """The seed of the course the players' scene shows: the drill circuit's under RCB_DRILL=trial, else the match
    seed (plugin.DroneSport.scene / spectator_scene)."""
    name = os.environ.get("RCB_DRILL") or None
    if name is None:
        return int(cfg.seed)
    check(name)
    return int(circuit(level, case_of(name))["seed"])


def check(name: str) -> None:
    if name not in DRILLS:
        raise ValueError(f"drone: unknown drill {name!r} (drills: {', '.join(DRILLS)})")


class TrialHeat(R.Heat):
    """A racing round on the drill circuit; also counts missed gates (passes beside the next gate)."""

    def __init__(self, seed, level, number, seats, scatter):
        super().__init__(seed, level, number, seats)
        for r in self.races.values():
            g = np.random.Generator(np.random.PCG64([scatter, seed % 2**32, number, 0xF17E]))
            r.wind_phase = g.uniform(0, 2 * math.pi, 3)
            r.gust_rng = np.random.Generator(np.random.PCG64([scatter, seed % 2**32, number, 0x6057]))
        self.checkpoints = {s: {"0": r.state_hash()} for s, r in self.races.items()}
        self.missed = {s: [] for s in self.races}            # gate crossings due (passed index) missed
        self._last = {s: r.pos().copy() for s, r in self.races.items()}

    def step(self):
        due = {s: r.passed for s, r in self.races.items()}
        super().step()
        for s, r in self.races.items():
            pos = r.pos().copy()
            before, self._last[s] = self._last[s], pos
            if r.done or r.passed != due[s] or due[s] in self.missed[s]:
                continue
            g = r.gates[due[s] % r.n]
            a, b = g.local(before), g.local(pos)
            if a[0] < 0 <= b[0]:
                p = a + (-a[0] / (b[0] - a[0])) * (b - a)
                if math.hypot(p[1], p[2]) <= MISS_RADIUS_M:
                    self.missed[s].append(due[s])


class TrialEvent(R.Event):
    """Format racing on one drill circuit: ROUNDS rounds (not race.ROUNDS), each a TrialHeat."""

    def __init__(self, circuit_seed, level, seats, scatter, case):
        self.scatter, self.case, self.rounds = int(scatter), int(case), ROUNDS
        self.heats_all = []
        super().__init__(circuit_seed, level, seats, "solo")

    def _new_heat(self, number, restart_of=None, index=None):
        h = TrialHeat(self.seed, self.level, number, self.seats, self.scatter)
        self.heats_all.append(h)
        return h

    def close_heat(self):
        if not self.heat.done or self.over:
            raise ValueError("no finished heat to close")
        s = self.heat.summary()
        self.closed.append(s)
        self.closed_heats.append(self.heat)
        self.over = len(self.closed) >= self.rounds
        if not self.over:
            self.heat = self._new_heat(len(self.closed) + 1)
        return s

    def drill_summary(self) -> dict:
        info = circuit(self.level, self.case)
        rows = []
        for h in self.closed_heats:
            r = h.races["A"].result()
            rows.append({"circuit": self.case, "circuit_seed": self.seed, "round": r["round"],
                         "finished": r["finished"], "time_s": r["finish_time_s"],
                         "gates_passed": r["gates_passed"], "gates_total": r["gates_total"],
                         "progress": round(r["gates_passed"] / r["gates_total"], 4),
                         "missed_gates": len(h.missed["A"]), "end": r["reason"], "hit": r["hit"],
                         "crashed": r["reason"] in ("collision", "out_of_bounds"),
                         "time_limit": r["reason"] == "time_limit"})
        return {"drill": "trial", "level": self.level, "circuit": self.case, "circuit_seed": self.seed,
                "lap_m": info.get("lap_m"), "rounds": self.rounds, "played": len(rows), "rows": rows,
                "summary": summarize(rows)}


def make_event(name: str, cfg, level: int, seats, kind: str):
    """plugin.Drone's event under RCB_DRILL (format racing only)."""
    check(name)
    if kind != "solo":
        raise ValueError("drone drill trial: format racing only (one seat)")
    case = case_of(name)
    return TrialEvent(int(circuit(level, case)["seed"]), level, seats, int(cfg.seed), case)


def summarize(rows: list) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    times = [r["time_s"] for r in rows if r["finished"]]
    return {"n": n, "finish_rate": round(len(times) / n, 3),
            "time_s_mean": round(float(np.mean(times)), 3) if times else None,
            "time_s_best": round(float(min(times)), 3) if times else None,
            "progress_mean": round(float(np.mean([r["progress"] for r in rows])), 3),
            "missed_gates": int(sum(r["missed_gates"] for r in rows)),
            "crash_rate": round(sum(r["crashed"] for r in rows) / n, 3),
            "time_limit_rate": round(sum(r["time_limit"] for r in rows) / n, 3)}


# ------------------------------------------------------------------------------------------------ building the set
VERIFY = ("feasible = the truth open reference (sports/drone/screen/hooks_low.py variant reference_truth, the low "
          "level's oracle with the true course; tools/screen/batch.py) finishes rounds 1 and 2 of format racing at "
          "the circuit seed: the same circuit and shutters as the drill's two rounds (the wind differs: the drill's "
          "comes from the scatter seed)")


def candidates(level: int, n: int) -> list[int]:
    """The first n candidate circuit seeds of a level (a fixed stream per level)."""
    g = np.random.default_rng([GEN_SEED, level])
    out = []
    while len(out) < n:
        s = SEED_BASE + int(g.integers(SEED_SPAN))
        if s not in out:
            out.append(s)
    return out


def build(verify_dir: str | None, n_cand: int = 20) -> dict:
    """drill_trial.json from the candidate seeds and their verification runs (VERIFY_DIR/runs/reference_truth/
    L<level>_s<seed>/result.json); the first CIRCUITS feasible candidates per level, in candidate order."""
    out = {"drill": "trial", "generator_seed": GEN_SEED, "seed_space": [SEED_BASE, SEED_BASE + SEED_SPAN - 1],
           "rounds": ROUNDS, "verify": VERIFY, "matches": list(range(CIRCUITS)), "levels": {}, "rejected": {}}
    for level in R.LEVELS:
        rows, rej = [], []
        for s in candidates(level, n_cand):
            if len(rows) >= CIRCUITS:
                break
            gates = R.course(s, level)
            rec = {"seed": s, "gates": len(gates), "lap_m": round(float(R.lap_length(gates)), 1)}
            res = None
            if verify_dir:
                p = Path(verify_dir) / "runs" / "reference_truth" / f"L{level}_s{s}" / "result.json"
                if p.exists():
                    res = json.loads(p.read_text())
            if res is None:
                rej.append({**rec, "why": "not verified"})
                continue
            heats = (res.get("final_fields") or {}).get("event", {}).get("heats", [])
            fl = [h["results"]["A"] for h in heats[:ROUNDS]]
            rec["verified"] = [{"round": f["round"], "finished": f["finished"], "time_s": f["finish_time_s"]}
                               for f in fl]
            if len(fl) == ROUNDS and all(f["finished"] for f in fl):
                rows.append({"case": len(rows), **rec})
            else:
                rej.append({**rec, "why": "the truth reference did not finish both rounds"})
        out["levels"][str(level)] = rows
        out["rejected"][str(level)] = rej
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "candidates":
        for lv in R.LEVELS:
            print(lv, ",".join(str(s) for s in candidates(lv, int(sys.argv[2]) if len(sys.argv) > 2 else 10)))
    elif len(sys.argv) > 1 and sys.argv[1] == "build":
        d = build(sys.argv[2] if len(sys.argv) > 2 else None)
        TRIAL_FILE.write_text(json.dumps(d, indent=1) + "\n")
        print({lv: len(v) for lv, v in d["levels"].items()})
    else:
        print(json.dumps(load_set(), indent=1))
