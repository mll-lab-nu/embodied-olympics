"""The practice player's technique and strength (sport.toml [devworld.practice_player]; the practice player itself: practice_player/partner.py).
Platform side only: screen/ is never in the sim, a seat or the practice player's container (tools/sportlib.py NOT_IN_SIM).

  make      the practice player's techniques, each from a search of its own with the kit's optimizer
            (kit_offline.throwing.optimize: CMA-ES over its synergies, scored in the event's world), its own seeds and
            settings: far (SEARCHES, scored in still air until its way reaches FAR_M) and safe (SEARCHES: also valid in
            a tail wind of 2.5 m/s in each of optimize.ROBUST's variants), both from the kit's start or warm-started
            (--start); then pick
  pick      from the searches' ways (out/way_far.json, way_safe.json): far = the first whose still-air
            mark reaches FAR_M, safe = the farthest of the other techniques (of far's and safe's ways) no farther than
            far in still air that stays valid in a tail wind of PICK_TAIL m/s, also with a little slower tempo and the
            gripper's timing error of a round (optimize.ROBUST), and in SAFE_VALID of a match's rounds; then each one's
            tables (as `table`) into practice_player/technique.json
  table     practice_player/technique.json from named techniques (NAME=FILE:KEY, a techniques.json-form file, e.g. a
            way): each one's share of valid trials and mean valid mark by the wind down the runway (WINDS, over the
            gripper's timing errors JIT_MS weighted as its sigma) and in 100 match draws (library.match_validity): what
            the practice player chooses by (partner.choose)
  strong    practice_player/strong.json (mode strong) from named techniques (NAME=FILE:KEY; FILE:@ the farthest of a
            way valid in its wind): each at the stance x STANCE_X and also from either side (SIDE_Y), its mark by the
            wind along and across the runway (STRONG_WX x STRONG_WY) without timing error (it cancels its own),
            thrown with the practice player's own messages at its own timing (sent_of): what Strong.choose_at reads;
            --prune: only the techniques it would throw somewhere (first screened on a coarse grid)
  fine      a search in one wind around a technique's exact key poses, `--insert` key poses more around the release
            (Fine: the kit's search space and CMA-ES): its way, as the kit's optimize --way writes it
  strength  the practice player as the player of the official single format against level L's scripted robots (core/local.py
            play with its images drawn: it reads the wind), seeds 1..N: its wins, its best marks, the field's best,
            each scripted robot's best and how many of the robots it out-threw (a final of two in practice is the
            practice player against one athlete)

    python3 sports/javelin/screen/practice_player.py make [--workers 32] [--out DIR]       (regenerates practice_player/technique.json)
    python3 sports/javelin/screen/practice_player.py pick --out DIR                                    (again from DIR's ways)
    python3 sports/javelin/screen/practice_player.py table far=FILE:KEY safe=FILE:KEY [--workers 32]
    python3 sports/javelin/screen/practice_player.py strong NAME=FILE:KEY ... [--prune] [--workers 64]
    python3 sports/javelin/screen/practice_player.py fine --wind WX WY --start FILE:KEY [--insert 1] --hours H --way OUT
    python3 sports/javelin/screen/practice_player.py strength [--level 1] [--seeds 10] [--workers 4]
PYTHONPATH: the repository, framework/, sports/javelin and a directory holding kit -> sports/_kit (as the sim has
them) and kit_offline -> sports/_kit_offline (the search; sports/_kit_offline/__init__.py). `make` is about 40
core-hours (an hour or two on 32 cluster A cores per search; run them apart with --only, then pick); `pick` and `table` 1-2
core-hours (WINDS x JIT_MS + 100 throws a technique), `strong` 861 throws a technique and side (about 6 minutes on 64
cores for 68 techniques with --prune, 2026-11-03), `strength` a few core-minutes.
After a change of the event's physics or rules, run `make` again (other seeds: --only far|safe --seed S), then
`strength` and the pairwise strength (the reference against it, sport.toml [devworld.practice_player] strength),
and record it there.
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
FAR_M = 12.7                      # the far technique: the first on its way to reach this in still air (2026-11-02:
                                  # 12.70 m, valid in ~0.9 of the timing errors from 2.5 m/s of head to 4 of tail wind)
PICK_TAIL = 3.0                   # the safe technique: must stand this tail wind (m/s down the runway) ...
SAFE_VALID = 0.95                 # ... and be valid in this share of a match's rounds (library.match_validity), the
SAFE_TOP = 8                      # farthest of the SAFE_TOP farthest that stand the tail wind (each costs 30 throws)
WINDS = tuple(x / 2 for x in range(-8, 9))   # the tables: m/s of wind down the runway (+ = tail)
JIT_MS = tuple(range(-6, 7))      # ... over these gripper timing errors (ms; 3 sigma), weighted as JIT_SIGMA_MS
JIT_SIGMA_MS = 2.0                # sport.toml [spec] release_jitter_s
STRONG_WX = tuple(x / 4 for x in range(-20, 21))  # mode strong's tables (strong.json): m/s down the runway ...
STRONG_WY = tuple(x / 2 for x in range(-10, 11))  # ... and across it (the sport's winds reach 5 m/s); no timing error
                                  # (it cancels its own). Fine: its techniques are valid in narrow bands of wind, and
                                  # it throws one only where the grid's four points around the wind all are
STRONG = os.path.join(SPORT, "practice_player", "strong.json")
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


# ----------------------------------------------------------------------------------------------------------- fine
FINE_LAM = 60                     # fine: candidates per generation (the kit's)
_F = None


def fine_class():
    from kit_offline.throwing import optimize

    class Fine(optimize.Search):
        """The kit's search space (kit_offline.throwing.optimize.Search, exact: the trial itself in one wind) centred
        on a warm start with more key poses: `insert` keys more, one
        midway in each of the intervals that end at the first key after the release and the one before it (more
        say over the arm's last whip), each the start's own pose at that time (its curve, kit.throwing.technique);
        x = 0 is the start so refined."""

        def __init__(self, ev, wind, start, insert: int):
            from kit.throwing import technique
            from kit.throwing.world import RATE_HZ
            super().__init__(ev, wind, exact=True)
            keys, times = np.asarray(start.keys, float), np.asarray(start.times, float)
            q = technique.curve(np.asarray(ev.robot.home, float), keys, times)    # its rows (1 / RATE_HZ s apart)
            after = int(np.searchsorted(times, start.release_s))           # the first key at or after the release
            for i in sorted(range(max(0, after - insert + 1), after + 1), reverse=True):
                tm = ((times[i - 1] if i > 0 else 0.0) + times[i]) / 2
                k = min(len(q) - 1, max(0, int(round(tm * RATE_HZ)) - 1))  # the row at that time: on its curve
                keys, times = np.insert(keys, i, q[k], axis=0), np.insert(times, i, (k + 1) / RATE_HZ)
            self.keys, self.times = np.zeros((len(times), self.keys.shape[1])), times
            x = optimize.x_of(self, technique.Technique(tuple(map(tuple, keys)), tuple(times), start.release_s,
                                                         start.x, start.y, start.facing))
            self.keys = x[:self.keys.size].reshape(self.keys.shape) * optimize.STEP   # its synergies (base 0)
            self.release, self.x0, self.facing0 = float(start.release_s), float(start.x), float(start.facing)
            self.size = self.keys.size + len(self.times) + 3
            self.exact = np.round(keys, 4)                       # its key poses as they are (x_of is 1 mrad off,
            self.pose0 = np.asarray(super().technique(np.zeros(self.size)).keys)   # and these sit on a rule's edge)

        def technique(self, x):
            """The kit's technique of x, its key poses moved from the start's own by what x moves the synergies'."""
            from kit.throwing import technique
            t = super().technique(x)
            keys = np.round(self.exact + np.asarray(t.keys) - self.pose0, 4)
            return technique.Technique(tuple(map(tuple, keys)), t.times, t.release_s, t.x, t.y, t.facing)
    return Fine


def _finit(wind, start: str, insert: int):
    global _F
    from core.episode import load_plugin
    path, _, key = start.rpartition(":")
    _F = fine_class()(load_plugin(PLUGIN).ev, wind, load_one(path, key), insert)


def _fscore(x):
    s, why = _F.verdict(x)
    return s, why is None


def fine(wind, start: str, insert: int, sigma: float, seed: int, hours: float, workers: int, way_path: str) -> list:
    """A search in `wind` around `start` (FILE:KEY) with `insert` key poses more (Fine), CMA-ES (the kit's) for `hours`: its way (every new best valid technique) to way_path, as the kit's optimize --way writes it."""
    import time
    from kit.throwing import technique
    from kit_offline.throwing import optimize
    _finit(wind, start, insert)
    es = optimize.CMA(np.zeros(_F.size), sigma, FINE_LAM, seed)
    stop = time.time() + 3600 * hours

    def dump(way):
        technique.dump(way_path, {f"w{i:03d}_{v:.2f}": _F.technique(x) for i, (v, x) in enumerate(way)})
    with mp.get_context("spawn").Pool(workers, initializer=_finit, initargs=(wind, start, insert)) as pool:
        s0, valid0 = pool.apply(_fscore, (np.zeros(_F.size),))
        print(f"fine: {len(_F.times)} keys, the refined start scores {s0:.2f} ({'valid' if valid0 else 'not valid'})",
              flush=True)
        way = [(s0, np.zeros(_F.size))] if valid0 else []
        g = 0
        while time.time() < stop:
            X = es.ask()
            f = pool.map(_fscore, X)
            es.tell([v for v, _ in f])
            for (v, ok), x in zip(f, X):
                if ok and (not way or v > way[-1][0]):
                    way.append((v, x.copy()))
            if g % 50 == 0:
                print(f"generation {g}: best valid {way[-1][0] if way else float('nan'):.2f} m; this generation's top "
                      f"{max(v for v, _ in f):.2f}, sigma {es.sigma:.3f}", flush=True)
                dump(way)
            g += 1
    dump(way)
    print(f"way: {len(way)} techniques, best {way[-1][0] if way else float('nan'):.2f}", flush=True)
    return way


# ----------------------------------------------------------------------------------------------------------- pick
ABOUT = ("the practice player's techniques (practice_player/partner.py), each found by a search of its own with the kit's "
         "optimizer (kit_offline.throwing.optimize's search space and CMA-ES; sports/javelin/screen/practice_player.py make, "
         "pick, table; search: the search and its way's entry) and measured offline in the event's world, warm-started "
         "from its earlier techniques. Key poses (the /spec robot.joints order), their times (s), the release time (s), "
         "the stance (x, y, facing); still_air_m, valid_share (in 100 match draws: library.match_validity); and by the "
         "wind down the runway (winds, m/s, + = tail): valid, its share of valid trials over the gripper's timing errors "
         "(-6..6 ms by 1, weighted as its 2 ms sigma), mark, its mean valid mark (m)")
_T = None


def _tinit():
    global _T
    from core.episode import load_plugin
    from kit.throwing.world import World
    ev = load_plugin(PLUGIN).ev
    _T = (ev, World(ev))


def _cell(job):
    """A technique's marks in one wind down the runway over JIT_MS (0 = not valid), or (wind None) its share of
    valid trials in 100 match draws."""
    from kit.throwing import library
    from kit.throwing.sport import judge
    name, t, wx = job
    ev, w = _T
    if wx is None:
        return name, None, library.match_validity(ev, t, world=w)
    s, p = t.commands(ev.robot)
    start = (s["x"], s["y"], math.radians(s["facing"]))
    return name, wx, [judge(ev, w.throw(p["rows"], p["release_s"], start, np.array([wx, 0.0, 0.0]), j / 1000,
                                         qd=p["qd"]))[0] or 0.0 for j in JIT_MS]


def tables(techs: dict, workers: int) -> dict:
    """Each technique's still-air mark, its share of valid match draws, and by WINDS its share of valid trials over
    the gripper's timing errors (JIT_MS weighted as JIT_SIGMA_MS) and its mean valid mark."""
    jobs = [(n, t, wx) for n, t in techs.items() for wx in (None,) + WINDS]
    with mp.get_context("spawn").Pool(min(workers, len(jobs)), initializer=_tinit) as pool:
        got = pool.map(_cell, jobs, chunksize=1)
    wj = np.exp(-0.5 * (np.asarray(JIT_MS) / JIT_SIGMA_MS) ** 2)
    wj /= wj.sum()
    out = {}
    for n in techs:
        cell = {wx: np.asarray(v) for nn, wx, v in got if nn == n and wx is not None}
        valid = [float(wj @ (cell[wx] > 0)) for wx in WINDS]
        out[n] = {"still_air_m": round(float(cell[0.0][JIT_MS.index(0)]), 2),
                  "valid_share": round(next(v for nn, wx, v in got if nn == n and wx is None), 2),
                  "valid": [round(v, 3) for v in valid],
                  "mark": [round(float((wj * (cell[wx] > 0)) @ cell[wx] / v), 2) if v > 0 else 0.0
                           for wx, v in zip(WINDS, valid)]}
    return out


def write(techs: dict, searches: dict, workers: int) -> dict:
    """practice_player/technique.json: the techniques (name -> kit Technique; far and safe needed) with their tables."""
    tab = tables(techs, workers)
    data = {"about": ABOUT, "winds": list(WINDS)}
    for name, t in techs.items():
        data[name] = {"search": searches[name], "still_air_m": tab[name]["still_air_m"],
                      "valid_share": tab[name]["valid_share"], "x": t.x, "y": t.y, "facing": t.facing,
                      "release_s": t.release_s, "times": list(t.times), "keys": [list(r) for r in t.keys],
                      "valid": tab[name]["valid"], "mark": tab[name]["mark"]}
    with open(OUT, "w") as f:
        f.write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in data.items()) + "\n}\n")
    print("wrote", OUT, {k: (v["search"], v["still_air_m"], v["valid_share"]) for k, v in data.items()
                         if isinstance(v, dict)})
    return data


def load_one(path: str, key: str):
    """A kit Technique from a techniques.json-form file or practice_player/technique.json."""
    from kit.throwing import technique
    with open(path) as f:
        t = json.load(f)[key]
    return technique.Technique(tuple(map(tuple, t["keys"])), tuple(t["times"]), t["release_s"], t["x"], t["y"],
                               t["facing"])


def table(specs: list, workers: int) -> dict:
    """practice_player/technique.json from NAME=FILE:KEY techniques (how the 2026-11-02 one was written: far and safe
    from the ways of its searches)."""
    techs, searches = {}, {}
    for spec in specs:
        name, _, src = spec.partition("=")
        path, _, key = src.rpartition(":")
        with open(path) as f:
            known = json.load(f)[key].get("search")           # an entry of technique.json keeps its search's name
        techs[name], searches[name] = load_one(path, key), known or f"{os.path.basename(path)} {key}"
    return write(techs, searches, workers)


def sent_of(t, robot: dict, every: int) -> list:
    """What the practice world takes from the practice player in mode strong on a trial of technique t, at its
    timing: its stance at control step 0, then its plans (partner.expand, partner.plans), one every `every` steps
    (sport.toml [devworld.practice_player] every), the first LEAD steps ahead of the step it answers. (11-02: the
    kit's World.throw starts the motion at once and a technique within 0.05 deg of D6 was valid there, a foul in the
    practice world, which stands the robot 17 steps first; replayed this way, its release state matched the
    practice world's to the digit.)"""
    sys.path.insert(0, os.path.join(SPORT, "practice_player"))
    import partner
    rows, qd, release_s = partner.expand({"keys": t.keys, "times": t.times, "release_s": t.release_s}, robot)
    out = [(0, "place", ((t.x, t.y, math.radians(round(t.facing, 3))),))]
    for i, pl in enumerate(partner.plans(rows, qd, release_s, every + partner.LEAD)):
        k = every * (i + 1)
        out.append((k, "set_plan", (pl["rows"], pl["release_s"] if pl["release_s"] >= 0 else None, None,
                                    pl["k0"] - k, pl["qd"], None, tuple(pl["groups"].split(",")))))
    return out


COARSE_WX = tuple(float(x) for x in range(-5, 6))   # strong --prune: a first look at many techniques ...
COARSE_WY = tuple(x * 1.25 for x in range(-4, 5))   # ... on this grid, the survivors then on the full one


def _seat_robot() -> tuple[dict, int]:
    """/spec's robot and the practice player's plan interval (sport.toml [devworld.practice_player] every)."""
    from core.episode import load_plugin
    from core.local import seat_spec
    from core.sport import MatchConfig
    sport = load_plugin(PLUGIN)
    robot = seat_spec(sport, MatchConfig(sport=sport.name, format="single", seats=("A",), seed=1, first="A",
                                         action_level="low"), "A", plugin=PLUGIN)["robot"]
    return robot, int(sport.decl["devworld"]["practice_player"]["every"])


_R = None


def _rinit():
    global _R
    _tinit()
    _R = _seat_robot()


def _farthest(job):
    """(name, the key of the farthest technique of the way `path` valid at `wind` thrown as the practice player throws
    it, or None): a way is in order, the last the farthest, and its best can sit on a rule's edge there."""
    from kit.throwing.sport import judge
    name, path, wind = job
    ev, w = _T
    with open(path) as f:
        keys = list(json.load(f))
    for key in reversed(keys):
        if judge(ev, w.replay(sent_of(load_one(path, key), *_R), np.array([*wind, 0.0]), 0.0))[0]:
            return name, key
    return name, None


def _cell3(job):
    """A technique's mark in wind (wx, wy) without timing error (0 = not valid), thrown as the practice player throws
    it (sent_of)."""
    from kit.throwing.sport import judge
    name, t, wx, wy = job
    ev, w = _T
    return name, wx, wy, judge(ev, w.replay(sent_of(t, *_R), np.array([wx, wy, 0.0]), 0.0))[0] or 0.0


def _grid(pool, techs: dict, wxs, wys) -> dict:
    jobs = [(n, t, wx, wy) for n, t in techs.items() for wx in wxs for wy in wys]
    return {(n, wx, wy): m for n, wx, wy, m in pool.map(_cell3, jobs, chunksize=4)}


def _winners(got: dict, names: list, wxs, wys) -> set:
    """The techniques Strong.choose_at would throw in the middle of some square of the grid: its four corners all
    valid, their mean mark the most."""
    g = {n: np.array([[got[n, wx, wy] for wy in wys] for wx in wxs]) for n in names}
    sq = np.stack([np.where((m[:-1, :-1] > 0) & (m[1:, :-1] > 0) & (m[:-1, 1:] > 0) & (m[1:, 1:] > 0),
                            (m[:-1, :-1] + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:]) / 4, 0.0) for m in g.values()])
    top = np.argmax(sq, axis=0)
    return {names[i] for i in np.unique(top[sq.max(axis=0) > 0])}


STANCE_X = -1.0                   # strong: its stance this far up the runway (the schema's nearest to the arc, low_schema;
                                  # the kit's searches stop at -1.5 m: the same throw from 0.5 m nearer, 0.5 m farther,
                                  # its feet still 0.29 m or more behind the arc, 2026-11-03)
SIDE_Y = 1.5                      # strong: each technique also from either side of the runway (the schema's widest),
                                  # aimed along the line from the arc's centre (the mark is measured from it: 0.14-0.20 m
                                  # farther than from the middle) and the wind across it differently: a crosswind that
                                  # makes one land tail first or out of the sector often leaves the other side valid
KEEP = ("far", "safe")            # as they stand: without its truth Strong reads the windsocks from far's mark


def strong(specs: list, workers: int, prune: bool = False, stance_x: float | None = STANCE_X,
           side_y: float | None = SIDE_Y) -> dict:
    """practice_player/strong.json (mode strong) from NAME=FILE:KEY techniques (KEY @WX,WY: the farthest of the way
    FILE valid in that wind as thrown, _farthest; KEY @: the wind from FILE's name, ..._x<WX>_y<WY>_...): each one's
    mark by the wind along (STRONG_WX) and across (STRONG_WY) the runway without timing error, thrown as the practice
    player throws it (sent_of); valid 1 where it is valid, mark there. Each but far and safe (KEEP) stands at stance_x
    (STANCE_X) if it stood farther back, and is also thrown from either side (SIDE_Y: NAME.l, NAME.r). prune: first
    every technique (not its sides) on the coarse grid (COARSE_WX x COARSE_WY), only those Strong would throw
    somewhere there (_winners) go on; on the full grid, with their sides, again only those it would throw, and far
    and safe."""
    import dataclasses
    import re
    from core.episode import load_plugin
    techs, searches, ways = {}, {}, []
    for spec in specs:
        name, _, src = spec.partition("=")
        path, _, key = src.rpartition(":")
        if key.startswith("@"):
            m = re.search(r"_x(-?[\d.]+)_y(-?[\d.]+)_", os.path.basename(path)) if key == "@" else None
            ways.append((name, path, (float(m.group(1)), float(m.group(2))) if m else
                         tuple(map(float, key[1:].split(",")))))
            continue
        with open(path) as f:
            known = json.load(f)[key].get("search")
        techs[name], searches[name] = load_one(path, key), known or f"{os.path.basename(path)} {key}"
    with mp.get_context("spawn").Pool(workers, initializer=_rinit) as pool:
        for (name, key), (_, path, wind) in zip(pool.map(_farthest, ways, chunksize=1), ways):
            if key is None:
                print(f"{name}: no technique of {path} is valid at {wind} as thrown", flush=True)
                continue
            techs[name], searches[name] = load_one(path, key), f"{os.path.basename(path)} {key}"
        if stance_x is not None:
            techs = {n: t if n in KEEP else dataclasses.replace(t, x=max(t.x, stance_x)) for n, t in techs.items()}
        if prune:
            got = _grid(pool, techs, COARSE_WX, COARSE_WY)
            alive = _winners(got, list(techs), COARSE_WX, COARSE_WY) | set(KEEP)
            print(f"screened ({len(techs)} on the coarse grid): {sorted(alive)}", flush=True)
            techs = {n: t for n, t in techs.items() if n in alive}
        if side_y:
            r = load_plugin(PLUGIN).ev.venue.radius                    # the arc's centre: (-r, 0)
            for n, t in [(n, t) for n, t in techs.items() if n not in KEEP]:
                for tag, y in ((".l", side_y), (".r", -side_y)):
                    aim = math.degrees(math.atan2(y, t.x + r))
                    techs[n + tag] = dataclasses.replace(t, y=y, facing=round(t.facing + aim, 3))
                    searches[n + tag] = f"{searches[n]}; from y {y:+g} m, turned {aim:+.2f} deg"
        got = _grid(pool, techs, STRONG_WX, STRONG_WY)
    data = {"about": ("the practice player's techniques in mode strong (practice_player/partner.py Strong; "
                      "sports/javelin/screen/practice_player.py strong): key poses (the /spec robot.joints order), their "
                      "times (s), the release time (s), the stance (x, y, facing); still_air_m; by the wind along (wx, m/s, "
                      "+ = tail) and across (wy) the runway, without timing error (it sends its release its own timing "
                      "error earlier): valid (1 or 0) and mark (m)"),
            "wx": list(STRONG_WX), "wy": list(STRONG_WY)}
    if prune:
        alive = _winners(got, list(techs), STRONG_WX, STRONG_WY) | set(KEEP)
        print("pruned:", sorted(set(techs) - alive), flush=True)
        techs = {n: t for n, t in techs.items() if n in alive}
    for n, t in techs.items():
        mk = [[round(float(got[n, wx, wy]), 2) for wy in STRONG_WY] for wx in STRONG_WX]
        data[n] = {"search": searches[n], "still_air_m": round(float(got[n, 0.0, 0.0]), 2), "x": t.x, "y": t.y,
                   "facing": t.facing, "release_s": t.release_s, "times": list(t.times), "keys": [list(r) for r in t.keys],
                   "valid": [[int(m > 0) for m in row] for row in mk], "mark": mk}
    with open(STRONG, "w") as f:
        f.write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in data.items()) + "\n}\n")
    print("wrote", STRONG, {n: (data[n]["still_air_m"], sum(map(sum, data[n]["valid"]))) for n in techs})
    return data


def pick(out: str, workers: int) -> dict:
    """practice_player/technique.json from out/way_far.json and way_safe.json."""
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
    ways = {k: technique.load(os.path.join(out, f"way_{k}.json")) for k in ("far", "safe")}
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
    techs = {"far": ways[far[0]][far[1]], "safe": ways[safe[0]][safe[1]]}
    searches = {"far": f"{far[0]} {far[1]}", "safe": f"{safe[0]} {safe[1]}"}
    return write(techs, searches, workers)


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
    ap.add_argument("cmd", choices=("make", "pick", "table", "strong", "strength", "fine"))
    ap.add_argument("techs", nargs="*", help="table: NAME=FILE:KEY (far, safe)")
    ap.add_argument("--gens", type=int, help="make --only: generations (default: SEARCHES)")
    ap.add_argument("--lam", type=int, default=LAM, help="make: candidates per generation")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "_out", "pp_search"))
    ap.add_argument("--only", choices=tuple(SEARCHES), help="make: this search only (pick once both ways exist)")
    ap.add_argument("--seed", type=int, help="make --only: another seed for that search (try several)")
    ap.add_argument("--sigma", type=float, help="make --only: another initial step size")
    ap.add_argument("--start", help="make --only: start from this technique (a warm start) instead of the kit's: a "
                                    "key of practice_player/technique.json (far, safe) or FILE:KEY")
    ap.add_argument("--wind", type=float, nargs=2, default=(0.0, 0.0), help="fine: WX WY (m/s)")
    ap.add_argument("--insert", type=int, default=2, help="fine: key poses more, around the release")
    ap.add_argument("--hours", type=float, default=1.0, help="fine: wall clock")
    ap.add_argument("--way", help="fine: its way (a techniques.json-form file)")
    ap.add_argument("--prune", action="store_true", help="strong: keep only the techniques it would throw somewhere")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "strength":
        return strength(a.level, a.seeds, a.workers)
    if a.cmd == "strong":
        return strong(a.techs, a.workers, a.prune)
    if a.cmd == "table":
        return table(a.techs, a.workers)
    if a.cmd == "fine":
        return fine(tuple(a.wind), a.start, a.insert, a.sigma or 0.1, a.seed or 0, a.hours, a.workers, a.way)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "make":
        for name in ([a.only] if a.only else SEARCHES):
            run_search(name, a.workers, a.out, a.lam, a.start, seed=a.seed, sigma=a.sigma, gens=a.gens)
    if all(os.path.exists(os.path.join(a.out, f"way_{k}.json")) for k in ("far", "safe")):
        pick(a.out, a.workers)



if __name__ == "__main__":
    main()
