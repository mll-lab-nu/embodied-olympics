"""The practice player's technique and strength (sport.toml [devworld.practice_player]; the practice player itself: practice_player/partner.py).
Platform side only: screen/ is never in the sim, a seat or the practice player's container (tools/sportlib.py NOT_IN_SIM).

  make      the practice player's two techniques, each from a search of its own with the kit's optimizer
            (kit_offline.throwing.optimize: CMA-ES over its synergies from its hand-made start, scored in the event's world),
            its own seeds and settings (SEARCHES; the kit's own run: seed 0, sigma 0.3, 60 candidates, 1500
            generations): far, scored in still air, until its way reaches FAR_M; safe, which must also stay valid in a
            tail wind of 2.5 m/s, in each of optimize.ROBUST's variants too (10-23: the far technique's timing error
            is what fails it in a tail wind), 601 generations (from the kit's start it needs far more than that: from
            the far one, --start far, 300-400 generations, sigma 0.05-0.1, several seeds in parallel); then pick
  pick      from the searches' ways (every new best valid technique): far = the first whose still-air mark reaches
            FAR_M, safe = the farthest of the other techniques (of both ways) no farther than far in still air that
            stays valid in a tail wind of PICK_TAIL m/s, also with a little slower tempo and the gripper's timing error
            of a round (optimize.ROBUST), and in SAFE_VALID of a match's rounds, and the practice player's switch (tail_m_s: the
            tail wind the far one stands in those variants, less READ_SHORT); writes practice_player/technique.json (with each
            one's still-air mark and its valid share in a match's winds)
  strength  the practice player as the player of the official single format against level L's scripted robots (core/local.py
            play with its images drawn: it reads the wind), seeds 1..N: its wins, its best marks, the field's best,
            each scripted robot's best and how many of the robots it out-threw (a final of two in practice is the
            practice player against one athlete)

    python3 sports/javelin/screen/practice_player.py make [--workers 32] [--out DIR]       (regenerates practice_player/technique.json)
    python3 sports/javelin/screen/practice_player.py pick --out DIR                                    (again from DIR's ways)
    python3 sports/javelin/screen/practice_player.py strength [--level 1] [--seeds 10] [--workers 4]
PYTHONPATH: the repository, framework/, sports/javelin and a directory holding kit -> sports/_kit (as the sim has
them) and kit_offline -> sports/_kit_offline (the search; sports/_kit_offline/__init__.py). `make` is about 30
core-hours (an hour on 32 cluster A cores); `pick` and `strength` a few core-minutes each.
After a change of the event's physics or rules, run `make` again (other seeds: --only far|safe --seed S), then
`strength`, and record it in sport.toml [devworld.practice_player] strength.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
PLUGIN = os.path.join(SPORT, "plugin.py")
OUT = os.path.join(SPORT, "practice_player", "technique.json")
LAM = 48                          # candidates per generation (the kit's: 60)
FAR_M = 12.2                      # the far technique: the first on its way to reach this in still air (2026-11-01,
                                  # the implicit PD: 16/40 against level 1, whose robots' best marks are 12.16 m on average)
PICK_TAIL = 3.0                   # the safe technique: must stand this tail wind (m/s down the runway) ...
SAFE_VALID = 0.95                 # ... and be valid in this share of a match's rounds (library.match_validity), the
SAFE_TOP = 8                      # farthest of the SAFE_TOP farthest that stand the tail wind (each costs 30 throws)
TAIL_STEP = 0.25                  # the far technique's tail-wind tolerance, measured in these steps (m/s)
READ_SHORT = 0.4                  # the practice player reads a tail wind about this much short (median, 40 rendered rounds)
SEARCHES = {"far": {"seed": 37, "sigma": 0.35, "tail": 0.0, "gens": 1500, "until": FAR_M},   # (10-21: seeds 11, 44,
            "safe": {"seed": 23, "sigma": 0.35, "tail": 2.5, "gens": 601}}   # 51, 58 were slower to get there; 10-22: 11, 44, 51)
STRENGTH_SEED0 = 1                # strength: official single finals of seeds 1.. (never practice seeds)


# --------------------------------------------------------------------------------------------------------- search
_S = None


def _init(tail: float):
    global _S
    from core.episode import load_plugin
    _S = search_class()(load_plugin(PLUGIN).ev, tail)


def _score(x):
    s, why = _S.verdict(x)
    return s, why is None


def search_class():
    from kit.throwing.sport import judge
    from kit_offline.throwing import optimize

    class Windy(optimize.Search):
        """The kit's search; with tail > 0 a technique must also stay valid in that tail wind (else it scores as its
        tail-wind trial: a javelin landing tail first is TAIL_FIRST short, less the more nose down it lands)."""

        def __init__(self, ev, tail: float):
            super().__init__(ev)
            self.tail = float(tail)

        def windy(self, tech, tempo: float = 1.0, jitter_s: float = 0.0) -> dict:
            stance, plan = tech.at_tempo(tempo).commands(self.ev.robot)
            self.guard.reset()
            r = self.world.throw(plan["rows"], plan["release_s"], (stance["x"], stance["y"],
                                 math.radians(stance["facing"])), np.array([self.tail, 0.0, 0.0]), jitter_s,
                                 qd=plan["qd"])
            return {**r, "guard": (self.guard.why(), self.guard.penalty())}

        def verdict(self, x):
            score, why = super().verdict(x)
            if why is not None or self.tail <= 0:
                return score, why
            tech = self.technique(x)
            for tempo, jitter in ((1.0, 0.0),) + tuple(self.robust):          # the tail wind in the match's variants
                r = self.windy(tech, tempo, jitter)
                if (why := judge(self.ev, r)[1] or r["guard"][0]) is not None:
                    return min(score, self.rate(tech, r)), f"{why}: tail wind {self.tail} m/s, timing {jitter * 1000:+.0f} ms"
            return score, None
    return Windy


def run_search(name: str, workers: int, out: str, lam: int = LAM, start: str | None = None, **over) -> str:
    """One search (SEARCHES[name], `over` replacing its seed, sigma or gens) from the kit's start (or from the
    technique `start` (a key of practice_player/technique.json, or FILE:KEY): a warm start, optimize.x_of), its way written to
    out/way_<name>.json every 10 generations; it stops early once a valid technique scores `until` (its still-air
    mark is at least that)."""
    from kit.throwing import technique
    from kit_offline.throwing import optimize
    cfg = {**SEARCHES[name], **{k: v for k, v in over.items() if v is not None}}
    _init(cfg["tail"])
    way_path = os.path.join(out, f"way_{name}.json")
    x0 = np.zeros(_S.size)
    if start:
        path, _, key = start.rpartition(":")
        with open(path or OUT) as f:
            t = json.load(f)[key]
        x0 = optimize.x_of(_S, technique.Technique(tuple(map(tuple, t["keys"])), tuple(t["times"]), t["release_s"],
                                                   t["x"], t["y"], t["facing"]))
    es = optimize.CMA(x0, cfg["sigma"], lam, cfg["seed"])
    with mp.Pool(workers, initializer=_init, initargs=(cfg["tail"],)) as pool:
        s0, valid0 = pool.apply(_score, (x0,))
        way = [(s0, x0)] if start and valid0 else []      # a valid warm start is on its way (as optimize.run)
        gens = cfg["gens"] if not way or way[-1][0] < cfg.get("until", math.inf) else 0
        for g in range(gens):
            X = es.ask()
            f = pool.map(_score, X)
            es.tell([s for s, _ in f])
            for (s, valid), x in zip(f, X):
                if valid and (not way or s > way[-1][0]):
                    way.append((s, x.copy()))
            done = bool(way) and way[-1][0] >= cfg.get("until", math.inf)
            if g % 10 == 0 or g == gens - 1 or done:
                print(f"{name} generation {g}: best valid {way[-1][0] if way else float('nan'):.2f}, top "
                      f"{max(s for s, _ in f):.2f}, sigma {es.sigma:.3f}", flush=True)
                technique.dump(way_path, {f"w{i:03d}_{s:.2f}": _S.technique(x) for i, (s, x) in enumerate(way)})
            if done:
                break
    technique.dump(way_path, {f"w{i:03d}_{s:.2f}": _S.technique(x) for i, (s, x) in enumerate(way)})
    return way_path


# ----------------------------------------------------------------------------------------------------------- pick
def pick(out: str) -> dict:
    """practice_player/technique.json from out/way_far.json and out/way_safe.json."""
    from core.episode import load_plugin
    from kit.throwing import library, technique
    from kit.throwing.sport import judge
    from kit.throwing.world import World
    from kit_offline.throwing import optimize
    ev = load_plugin(PLUGIN).ev
    w = World(ev)

    def mark(t, wind=(0.0, 0.0), tempo=1.0, jitter=0.0):
        s, p = t.at_tempo(tempo).commands(ev.robot)
        return judge(ev, w.throw(p["rows"], p["release_s"], (s["x"], s["y"], math.radians(s["facing"])),
                                 np.array([*wind, 0.0]), jitter, qd=p["qd"]))[0]

    def stands(t, tail):
        """Valid in this tail wind, nominal and in the variants a technique must stay valid in (optimize.ROBUST)."""
        return all(mark(t, (tail, 0.0), tempo, jitter) for tempo, jitter in ((1.0, 0.0),) + tuple(optimize.ROBUST))
    ways = {k: technique.load(os.path.join(out, f"way_{k}.json")) for k in SEARCHES}
    still = {(k, n): mark(t) or 0.0 for k, way in ways.items() for n, t in way.items()}
    if not ways["far"]:
        raise SystemExit("the far search found no valid technique: run it longer")
    far = next(((k, n) for (k, n), m in still.items() if k == "far" and m >= FAR_M), None)
    if far is None:
        far = max((x for x in still if x[0] == "far"), key=still.get)
    cands = sorted((c for c in still if c != far and still[c] <= still[far] and stands(ways[c[0]][c[1]], PICK_TAIL)),
                   key=still.get, reverse=True)[:SAFE_TOP]
    share = {c: library.match_validity(ev, ways[c[0]][c[1]], world=w) for c in cands}
    safe = max((c for c in cands if share[c] >= SAFE_VALID), key=lambda c: (still[c], share[c]), default=None)
    if safe is None:
        raise SystemExit(f"no technique on the ways other than far stays valid in a {PICK_TAIL} m/s tail wind and in "
                         f"{SAFE_VALID:.0%} of a match's rounds")
    stands_to = 0.0                                    # the tail wind the far technique stands, by TAIL_STEP
    while stands_to < PICK_TAIL and stands(ways[far[0]][far[1]], stands_to + TAIL_STEP):
        stands_to += TAIL_STEP
    data = {"about": "the practice player's techniques (practice_player/partner.py): found by its own searches with the kit's "
                     "optimizer (sports/javelin/screen/practice_player.py make); key poses (the /spec robot.joints order), their "
                     "times (s), the release time (s), the stance (x, y, facing); tail_m_s: the tail wind, as it "
                     "reads it, from which it throws the safe one (what the far one stands, less READ_SHORT)",
            "tail_m_s": round(max(0.0, stands_to - READ_SHORT), 2)}
    for name, (k, n) in (("far", far), ("safe", safe)):
        t = ways[k][n]
        data[name] = {"search": f"{k} {n}", "still_air_m": round(still[(k, n)], 2),
                      "valid_share": round(library.match_validity(ev, t, world=w), 2),
                      "x": t.x, "y": t.y, "facing": t.facing, "release_s": t.release_s, "times": list(t.times),
                      "keys": [list(r) for r in t.keys]}
    with open(OUT, "w") as f:
        f.write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in data.items()) + "\n}\n")
    print("pick:", {k: (v["search"], v["still_air_m"], v["valid_share"]) for k, v in data.items()
                    if k in ("far", "safe")}, "tail_m_s", data["tail_m_s"])
    return data


# ------------------------------------------------------------------------------------------------------- strength
def one_final(args) -> dict:
    """One official single final (seed, level) with the practice player on seat A, its images drawn."""
    seed, level = args
    sys.path.insert(0, os.path.join(SPORT, "practice_player"))
    import partner
    from core.episode import load_plugin
    from core.local import play, seat_spec
    from core.sport import MatchConfig
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport=sport.name, format="single", seats=("A",), seed=seed, first="A", action_level="low",
                      level=level)
    p = partner.Partner(seat_spec(sport, cfg, "A", plugin=PLUGIN), "A", seed)
    r = play(sport, cfg, {"A": p}, render=True, plugin=PLUGIN)
    f = r["final_fields"]
    me = f["bibs"]["A"]
    best = {}
    for t in f["trials"]:
        best[t["bib"]] = max(best.get(t["bib"], 0.0), t["mark"] or 0.0)
    mine = [t for t in f["trials"] if t["bib"] == me]
    winds = [[round(x, 2) for x in w] for w in f["winds"]]
    return {"seed": seed, "level": level, "won": r["winner"] == "A", "best": best[me],
            "field_best": max(v for b, v in best.items() if b != me),
            "robots": sorted(v for b, v in best.items() if b != me),          # each scripted robot's best mark
            "marks": [t["mark"] for t in mine], "fouls": [t["foul"] for t in mine if t["foul"]],
            "picks": [x["pick"] for x in p.log], "read": [x["wind"] for x in p.log], "winds": winds}


def strength(level: int, seeds: int, workers: int) -> dict:
    jobs = [(STRENGTH_SEED0 + i, level) for i in range(seeds)]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(one_final, jobs)
    for r in rows:
        print(json.dumps(r), flush=True)
    won = sum(r["won"] for r in rows)
    out = {"level": level, "finals": len(rows), "won": won,
           "best_mean": round(float(np.mean([r["best"] for r in rows])), 2),
           "field_best_mean": round(float(np.mean([r["field_best"] for r in rows])), 2),
           "robot_best_mean": round(float(np.mean([x for r in rows for x in r["robots"]])), 2),
           "robots_beaten": f"{sum(sum(x < r['best'] for x in r['robots']) for r in rows)}/"
                            f"{sum(len(r['robots']) for r in rows)}",
           "valid": f"{sum(len([m for m in r['marks'] if m is not None]) for r in rows)}/"
                    f"{sum(len(r['marks']) for r in rows)}"}
    print("strength:", json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("make", "pick", "strength"))
    ap.add_argument("--gens", type=int, help="make --only: generations (default: SEARCHES)")
    ap.add_argument("--lam", type=int, default=LAM, help="make: candidates per generation")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "_out", "pp_search"))
    ap.add_argument("--only", choices=tuple(SEARCHES), help="make: this search only (pick once both ways exist)")
    ap.add_argument("--seed", type=int, help="make --only: another seed for that search (try several)")
    ap.add_argument("--sigma", type=float, help="make --only: another initial step size")
    ap.add_argument("--start", help="make --only: start from this technique (a warm start) instead of the kit's: a "
                                    "key of practice_player/technique.json (far, safe) or FILE:KEY")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "strength":
        return strength(a.level, a.seeds, a.workers)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "make":
        for name in ([a.only] if a.only else SEARCHES):
            run_search(name, a.workers, a.out, a.lam, a.start, seed=a.seed, sigma=a.sigma, gens=a.gens)
    if all(os.path.exists(os.path.join(a.out, f"way_{k}.json")) for k in SEARCHES):
        pick(a.out)


if __name__ == "__main__":
    main()
