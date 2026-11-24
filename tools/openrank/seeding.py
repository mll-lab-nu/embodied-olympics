"""Seeding: a newcomer's rough level from 2 live matches against rungs plus about 24 offline games on the ladder.

Seeding results never enter an official rating. They only choose the newcomer's first official opponents.

Episodic seeding (EpisodicParams.pool_matches = S live matches, each from a fresh workspace, the rung in the other
seat as a frozen program; references are ordinary rungs):
    match 1  the FIRST RUNG from the external index (external_start): one index version for all models (High variant,
             else default); the newcomer is inserted by rank among the board models' index values (scores within
             index_tie_points count as the same rung: start against the higher one); the start is the higher rung of
             the board model at that rank. Without an index value: the rung of the same vendor's previous model
             (entrant field `predecessor`), else the middle rung. The index never enters a rating.
    match k  bisection on the ladder: after a win the middle rung of those above the last one, after a loss the
             middle of those below, after a draw the next rung above; when that side is empty, the nearest rung
             not yet met
An entrant never meets its own model's rungs (Ladder.rungs_for). The newcomer is told neither the rung's identity
nor its rating. A seeding match against the practice player counts the regulation result only (draws flag: level at
full time = 0.5, no shoot-out). After the S matches, each match's final:1 program plays the ladder offline
(pool.program_step): rung_games against each of the entrant_rungs rungs nearest its predicted level (from the live
results), then up to entrant_rounds more rounds of the nearest rungs not yet played: about 12 games per program. The SEED LEVEL is the
newcomer's rating against the fixed ladder ratings from all those games and the live results (rating.rate_vs_fixed,
prior centred on the middle rung). SEATS (seat_for): a rung side-locked to its official seat keeps it; otherwise the
newcomer takes A in odd and B in even seeding matches (the runner mirrors colours for the rung when that is on).

Mapping onto a board (option A). Every model on the board with rungs has a ladder level (the mean of its rungs).
fit_mapping fits board = a + b x ladder level by least squares over the models present in both, refitted for every
board version:
    >= map_min_models shared models   line; map_sd = leave-one-model-out RMS of the predictions
    1 .. map_min_models - 1           b = 1, a = mean(board - ladder); map_sd = map_sd_few
    none                              no line: the board median of the incumbents, map_sd = map_sd_none
A slope more than map_slope_rel (40 %) away from the founding slope of the same ladder is flagged (without a founding
slope: outside map_slope_warn): ladder and board disagree on this sport. The ladder fits score share with a weak
per-rung prior over a round robin, so its scale is wider than the board's win / draw / loss scale and the slope sits
below 1 (0.67 on wheeled soccer -19 at its founding).

Acceptance test of a sport (acceptance): leave-one-model-out over the board models; each case (a model entering as if
new, its rungs out of the ladder) is placed and its first official opponent chosen; passes with at least
acceptance_share of the cases within one board rank and acceptance_neighbour of them meeting a board neighbour first.
"""
from __future__ import annotations

from . import protocol, rating
from .pool import Ladder


def external_start(lad: Ladder, entrant: str, index: dict, board_elo: dict, predecessor: str | None = None,
                   tie_points: float = 2.0) -> tuple:
    """(rung, why) for the first seeding match. index: {entrant: external index value} (one index version);
    board_elo: {board model: rating} of the confirmed board models. None when nothing applies (then the middle rung)."""
    others = sorted((m for m in board_elo if m != entrant and lad.model_level(m) is not None),
                    key=lambda m: (-float(board_elo[m]), m))
    target, why = None, ""
    if entrant in index and any(m in index for m in others):
        ranked = [m for m in others if m in index]
        above = sum(1 for m in ranked if index[m] > index[entrant] + tie_points)
        target = ranked[min(above, len(ranked) - 1)]
        why = f"external index: rank {above + 1} among the board models, start at {target}"
    elif predecessor and predecessor in others:
        target, why = predecessor, f"no index value: the previous model of its vendor ({predecessor})"
    if target is None:
        return None, ""
    rs = [r for r in lad.rungs_for(entrant) if lad.model_of(r) == target]
    if not rs:
        return None, ""
    return max(rs, key=lambda r: (lad.ratings[r][0], r)), why


def next_seeding(lad: Ladder, entrant: str, played: list, n_matches: int, *, start: str | None = None,
                 start_why: str = "", board: str = "", step_key: int = 0) -> dict | None:
    """The next seeding opponent (a rung), or None when `n_matches` seeding matches are done.
    played: [(rung, score of the newcomer)] in time order; start: the first rung (external_start), else the middle."""
    if len(played) >= n_matches:
        return None
    lad_ = lad.rungs_for(entrant)                         # weakest first, own model excluded
    if not lad_:
        return None
    r = {x: lad.ratings[x][0] for x in lad_}
    met = [a for a, _ in played]
    if not played:
        if start is not None and start in lad_:
            return {"opponent": start, "step": "seed-1", "reason": start_why or "external index"}
        return {"opponent": lad_[(len(lad_) - 1) // 2], "step": "seed-1", "reason": "middle rung"}
    last, s = played[-1]
    r_last = lad.ratings[last][0]
    if s > 0.5:
        side = [a for a in lad_ if r[a] > r_last and a not in met]
        pick = side[(len(side) - 1) // 2] if side else None
        why = "middle rung above the last (won)"
    elif s < 0.5:
        side = [a for a in lad_ if r[a] < r_last and a not in met]
        pick = side[(len(side) - 1) // 2] if side else None
        why = "middle rung below the last (lost)"
    else:
        side = [a for a in lad_ if r[a] > r_last and a not in met]
        pick = side[0] if side else None
        why = "next rung above the last (draw)"
    if pick is None:
        rest = [a for a in lad_ if a not in met] or lad_
        pick = min(rest, key=lambda a: (round(abs(r[a] - r_last), 9),
                                        protocol.key(board, entrant, "seed", step_key, a)))
        why = "nearest rung not yet met (that side of the ladder is empty)"
    return {"opponent": pick, "step": f"seed-{len(played) + 1}", "reason": why}


def seat_for(lad: Ladder, rung: str, k: int) -> str:
    """The newcomer's seat in seeding match k: the seat a side-locked rung leaves while colours are not mirrored;
    otherwise A in odd and B in even seeding matches."""
    p = lad.program(rung)
    if p is not None and p.side_locked and p.seat and not lad.mirror():
        return "B" if p.seat == "A" else "A"
    return "A" if k % 2 == 1 else "B"


def predicted_level(lad: Ladder, live: list) -> float:
    """A seeding program's predicted level from the live seeding results [(rung, score)] (prior centred on the first
    rung met)."""
    pts = [(lad.ratings[o][0], float(s), 1.0) for o, s in live if o in lad.ratings]
    return rating.rate_vs_fixed(pts, pts[0][0])[0]


def seed_level(lad: Ladder, results: list, entrant: str | None = None) -> tuple:
    """(elo, sd) on the ladder scale. results: [(opponent id, newcomer's score, weight)] against rungs or references
    (live seeding matches and offline games alike). Results against the entrant's own rungs never count."""
    pts = [(lad.ratings[o][0], float(s), float(w)) for o, s, w in results
           if o in lad.ratings and (entrant is None or lad.model_of(o) != entrant)]
    if not pts:
        raise ValueError("no seeding result against a ladder member")
    rs = lad.rungs_for(entrant) if entrant else lad.order()
    lv = sorted(lad.ratings[a][0] for a in rs) or sorted(p[0] for p in pts)       # middle rung
    return rating.rate_vs_fixed(pts, lv[(len(lv) - 1) // 2])


def fit_mapping(pool_levels: dict, board_elo: dict, *, min_models: int = 4, sd_few: float = 150.0,
                sd_none: float = 300.0, slope_warn: tuple = (0.6, 1.4), slope_ref: float | None = None,
                slope_rel: float = 0.4) -> dict:
    """The pool -> board mapping over the models present in both (see the module doc). Returns
    {"mode": "line" | "shift" | "median" | "none", "a", "b", "map_sd", "models", "warn"}."""
    ks = sorted(k for k in pool_levels if k in board_elo and pool_levels[k] is not None)
    xs = [float(pool_levels[k]) for k in ks]
    ys = [float(board_elo[k]) for k in ks]
    n = len(ks)
    if n == 0:
        if not board_elo:
            return {"mode": "none", "a": None, "b": None, "map_sd": None, "models": [], "warn": ""}
        v = sorted(float(x) for x in board_elo.values())
        med = v[(len(v) - 1) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])
        return {"mode": "median", "a": med, "b": 0.0, "map_sd": sd_none, "models": [], "warn": ""}

    def line(xx, yy):
        mx, my = sum(xx) / len(xx), sum(yy) / len(yy)
        sxx = sum((x - mx) ** 2 for x in xx)
        if sxx <= 1e-12:
            return my - mx, 1.0
        b = sum((x - mx) * (y - my) for x, y in zip(xx, yy)) / sxx
        return my - b * mx, b

    if n < min_models:
        a = sum(y - x for x, y in zip(xs, ys)) / n
        return {"mode": "shift", "a": a, "b": 1.0, "map_sd": sd_few, "models": ks, "warn": ""}
    a, b = line(xs, ys)
    res = []
    for i in range(n):
        ai, bi = line(xs[:i] + xs[i + 1:], ys[:i] + ys[i + 1:])
        res.append(ys[i] - (ai + bi * xs[i]))
    rms = (sum(r * r for r in res) / n) ** 0.5
    lo, hi = ((slope_ref * (1 - slope_rel), slope_ref * (1 + slope_rel)) if slope_ref else slope_warn)
    warn = "" if lo <= b <= hi else \
        f"slope {b:.2f} outside {lo:.2f}-{hi:.2f}: ladder and board disagree on this sport"
    return {"mode": "line", "a": a, "b": b, "map_sd": rms, "models": ks, "warn": warn}


def map_to_board(level: float, mapping: dict) -> float | None:
    """Board rating at a pool level through a fitted mapping (None when there is none)."""
    if mapping["mode"] == "none":
        return None
    return mapping["a"] + mapping["b"] * float(level)


def mapping_of(params, pool_levels: dict, board_elo: dict, slope_ref: float | None = None) -> dict:
    """fit_mapping with the thresholds of an EpisodicParams / ContinualParams."""
    return fit_mapping(pool_levels, board_elo, min_models=params.map_min_models, sd_few=params.map_sd_few,
                       sd_none=params.map_sd_none, slope_warn=params.map_slope_warn, slope_ref=slope_ref,
                       slope_rel=getattr(params, "map_slope_rel", 0.4))


def _level(v) -> float:
    return round(float(v), 1)          # board ratings equal to 0.1 Elo form one tied level


def neighbours(board_elo: dict, m: str) -> set:
    """m's board neighbours, tie-aware (decided 11-23): every other model of m's tied group (equal board rating) and
    every model of the adjacent distinct board level above and below. Without ties: the models directly above and
    below."""
    me = _level(board_elo[m])
    levels = sorted({_level(v) for v in board_elo.values()})
    i = levels.index(me)
    near = {me} | {levels[j] for j in (i - 1, i + 1) if 0 <= j < len(levels)}
    return {k for k, v in board_elo.items() if k != m and _level(v) in near}


def rank_range(board_elo: dict, m: str) -> tuple:
    """(best, worst) board rank of m among the other models, its tied group sharing a rank range: best = 1 + the
    others rated above it, worst = 1 + the others rated at or above it."""
    me = _level(board_elo[m])
    others = [_level(v) for k, v in board_elo.items() if k != m]
    return 1 + sum(1 for v in others if v > me), 1 + sum(1 for v in others if v >= me)


def first_opponent(board_elo: dict, m: str, target: float, sd: float) -> str:
    """The first official opponent of m at a scheduling target ~ N(target, sd^2): the other board model with the
    most expected information (episodic.expected_info); ties by name."""
    from .episodic import expected_info
    return max(sorted(k for k in board_elo if k != m),
               key=lambda o: round(expected_info(target, sd, float(board_elo[o])), 12))


def acceptance(board_elo: dict, cases: list, pool_levels: dict, params=None, share: float = 0.8,
               neighbour: float = 0.9) -> dict:
    """The acceptance test of a sport. cases: [{"model", "level", "sd"}]: a board model entering as if new (its rungs
    out of the ladder), its seed level on the ladder scale from its programs' games (every pair of its qualified
    finals may be a case; a plain {model: level} dict is one case per model with sd 0). Each case is mapped onto the
    board through the other models (fit_mapping on pool_levels without m), ranked among the other models (at their
    board ratings) and given its first opponent (most expected information at the mapped level, sd = sqrt(sd^2 +
    map_sd^2)). Passes when at least `share` of the cases land within one board rank and at least `neighbour` of them
    meet a board neighbour first. Ties (decided 11-23): models with equal board rating form a group with a rank range;
    a case is within one rank when its placed rank is within one of that range, and a neighbour is any member of its
    tied group or of the adjacent distinct board level above or below. Only qualified finals are cases (the floor
    removes the weakest programs, so the test speaks for the range the ladder covers)."""
    if isinstance(cases, dict):
        cases = [{"model": k, "level": v, "sd": 0.0} for k, v in cases.items()]
    rows = []
    for c in cases:
        m = c["model"]
        if m not in board_elo:
            continue
        others = {k: v for k, v in pool_levels.items() if k != m}
        bo = {k: v for k, v in board_elo.items() if k != m}
        mp = mapping_of(params, others, bo) if params is not None else fit_mapping(others, bo)
        x = map_to_board(c["level"], mp)
        if x is None:
            rows.append({"model": m, "placed": None, "rank": None, "board_rank": None, "ok": False,
                         "first": None, "neighbour": False})
            continue
        rank = 1 + sum(1 for v in bo.values() if v > x)
        lo, hi = rank_range(board_elo, m)                         # tied board models share a rank range
        brank = lo
        sd = (float(c.get("sd") or 0.0) ** 2 + float(mp["map_sd"] or 0.0) ** 2) ** 0.5
        first = first_opponent(board_elo, m, x, max(sd, 1e-6))
        rows.append({"model": m, "placed": round(x, 1), "rank": rank, "board_rank": brank,
                     "ok": lo - 1 <= rank <= hi + 1, "board_rank_range": [lo, hi], "first": first,
                     "neighbour": first in neighbours(board_elo, m),
                     "mapping": mp["mode"]})
    n = len(rows)
    ok = sum(1 for r in rows if r["ok"])
    nb = sum(1 for r in rows if r["neighbour"])
    r1, r2 = (ok / n, nb / n) if n else (0.0, 0.0)
    return {"rows": rows, "cases": n, "within_one": ok, "neighbour_first": nb, "share": round(r1, 4),
            "neighbour_share": round(r2, 4),
            "passes": bool(rows) and r1 >= share - 1e-12 and r2 >= neighbour - 1e-12}
