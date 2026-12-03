"""Aggregation (fwspec competition.schema.yaml `aggregate`: the Judge rules one Run, ratings
and standings belong to the Competition). The Competition reads only Verdicts: a resolved fixture's final valid
Verdict becomes a structured result in the ledger, and the rules below read those results.

Void and no_result: a void Run never counts (its fixture is rerun by the Runner); a fixture whose reruns are used up
is `no_result` and counts for nobody (aggregate.missing = no_result). A side the Verdict marks invalid (validity unit
side) or void, or with no rank, takes no part in any comparison of that fixture; the other sides still count.

Results are only merged within one Task equivalence class (a release, or releases certified equivalent): every
table is per equivalence class, and per seed group on an open board. Track, resource tier, tool tier and opponent
level are Task conditions, so they are always separate tables.

Rules (name@version; a version fixes the behaviour):
    pairwise_matrix+bradley_terry@1   head-to-head matrix (primary), pairwise win rates with 95% Wilson intervals,
                                      Bradley-Terry ratings (secondary): maximum likelihood by Hunter's MM updates,
                                      a draw counts half a win to each side, strengths scaled to a geometric mean of 1
                                      and shown as 1500 + 400 log10(p), standard errors from the Fisher information
                                      (pseudo-inverse, the same gauge). A perfect record has no finite maximum: then
                                      half a win each way is added to every compared pair and the table says so.
    win_rate@1                        one entrant against the Task's platform side: wins / played with a 95% Wilson
                                      interval (a tie for first counts half); the secondary is the mean of the Task's
                                      continuous metric (scoring.continuous).
    points_total@1                    N sides: the sum of each side's score (the sport's points), ties broken by
                                      count-back (more firsts, then seconds, ...), then mean rank; the secondary
                                      bradley_terry rates the pairs the rankings imply.
    points_total+last_race@1          points_total@1 with ties broken by the last race's order first (the latest
                                      result both entrants have; an F1-style series of a race format, 11-03), then
                                      count-back, then mean rank.
    mean_score@1                      score tasks: mean score with a 95% normal interval.
    heats_final@1                     the time trial -> heats -> final classification (schedule heats_final@1);
                                      the time trial's own table stays the main score: each line's mean over its
                                      N trial matches (params.trial.matches), a match without a valid result
                                      (a final no_result, or its side invalid) counted 0
    ladder@1                          platform levels in climbing order: levels cleared (win rate >= pass.win_rate
                                      with >= pass.min_valid valid results), then the win rate at the next level.
    league_table@1                    the football round robin (league.py): win 3, draw 1 (level after regular
                                      time), loss 0; ties on points: goal difference, goals scored, head-to-head,
                                      fewest fouls, fewest card points, the gait score (the Engineer track's legged
                                      events only, framework/task/season.py), lots. Fouls, cards and gait records come
                                      from the competition's league-stats file (league.collect).
    points_table@1                    any two-entrant round robin (EVALOPS 11-03): win 3, draw 1 (a level result,
                                      only where the fixture allows a draw), loss 0; ties on points: score difference
                                      (the Verdict's side scores), head-to-head among the level entrants (points, then
                                      score difference), lots (sha256, league.lots); Bradley-Terry as a reference
                                      column. A sport whose side scores are lower-is-better (billiards: the balls
                                      left) declares aggregate.side_scores = "lower" in the definition: its score
                                      difference is then against - for, so the better score still sorts first.
                                      round_robin_knockout_serial@1 seeds its knockout by it; its standings are the
                                      knockout classification over the round-robin table.
    last_round@1                      a persistent solo series (open_board_serial@1): the last round's score, ties by
                                      the best round, then lots.
    best_round@1                      a persistent solo series (open_board_serial@1): the best round's score, ties by
                                      the second-best round, then lots (the stunt car: a solo series ranked
                                      by its last round magnified one round's luck).
    mean_round@1                      a persistent solo series (open_board_serial@1): the mean of the N rounds, a
                                      round without a valid result counted 0 (as heats_final@1's time trial), ties by
                                      the best round, then lots (every solo sport of the release ranks by
                                      the mean of its 3 rounds; last_round@1 and best_round@1 stay for old definitions).
"""
from __future__ import annotations

import math
from collections import defaultdict

from . import canon, league
from .model import entrant_of

Z95 = 1.959963984540054
ELO = 400.0 / math.log(10.0)
RULES = ("pairwise_matrix+bradley_terry@1", "win_rate@1", "points_total@1", "points_total+last_race@1", "mean_score@1",
         "ladder@1", "heats_final@1", league.RULE, "points_table@1", "last_round@1", "best_round@1",
         "mean_round@1")
KNOCKOUT = "round_robin_knockout_serial@1"
# the rules that count a draw (a tie for first: half a win each way; core 0.5.2, fixtures that allow a draw; the
# league table's draw is one point each, framework/competition/league.py)
# a side's exits that forfeit the match (core/phases.py FORFEIT_REASONS): the Verdict's sides[*].exit
FORFEIT_EXITS = ("no_show", "ready_timeout", "abandoned", "resigned", "clock")
DRAW_RULES = ("pairwise_matrix+bradley_terry@1", "win_rate@1", league.RULE, "points_table@1")
# the direction of the Verdict's side scores (definition aggregate.side_scores): "higher" (goals, points, runs; the
# default) or "lower" (billiards: the balls left in each group); points_table@1's score difference follows it
SIDE_SCORES = ("higher", "lower")


def side_scores_lower(comp) -> bool:
    """Whether the definition declares lower-is-better side scores (aggregate.side_scores = "lower")."""
    ag = getattr(comp, "aggregate", None) or {}
    return (ag.get("side_scores") or "higher") == "lower"


# ------------------------------------------------------------------ verdict -> result
def competitor(seats: dict, side_seats) -> str:
    """The name a side competes under: its entrant, or entrant+entrant for a mixed side (in seat order)."""
    names = list(dict.fromkeys(seats[s] for s in side_seats if s in seats))
    return "+".join(names)


def result_from_verdict(verdict: dict, row, task) -> dict:
    """The structured result of a fixture's final valid Verdict (the ledger's `result`; the aggregation reads it)."""
    if verdict.get("fixture_id") != row.fixture_id:
        raise ValueError(f"verdict of {verdict.get('fixture_id')} for fixture {row.fixture_id}")
    if not verdict.get("valid"):
        raise ValueError(f"{verdict.get('run_id')}: a void verdict has no result")
    seat_side = task.seat_side if task is not None else {}
    sides_of_seats = defaultdict(list)
    for seat in row.seats:
        sides_of_seats[seat_side.get(seat, seat)].append(seat)
    out = {"ranking": [], "scores": {}, "ranks": {}, "status": {}, "valid": {}, "sides": {}, "platform": {},
           "winner": None, "metrics": {}, "run_id": verdict.get("run_id"),
           "verdict_digest": canon.digest(canon.without(verdict, "meta"))}
    order = []
    for side, sv in (verdict.get("sides") or {}).items():
        if sv.get("kind") == "platform":
            level = None
            if task is not None:
                level = next((s.level for s in task.platform_sides if s.id == side), None)
            out["platform"][side] = {"rank": sv.get("rank"), "score": sv.get("score"), "status": sv.get("status"),
                                     "valid": bool(sv.get("valid", True)), "level": level}
            continue
        seats = sides_of_seats.get(side) or list((sv.get("entries") or {}).keys())
        name = competitor(row.seats, seats)
        for seat, eid in (sv.get("entries") or {}).items():
            if row.seats.get(seat) is not None and entrant_of(eid) != row.seats[seat]:
                raise ValueError(f"{verdict.get('run_id')}: seat {seat} holds {eid}, the fixture names "
                                 f"{row.seats[seat]}")
        # a side counts when it is valid with a rank, or (a solo score Task: the Judge ranks nobody, the score is the
        # result) with a score (before, a time trial's valid score was dropped for want of a rank)
        ok = bool(sv.get("valid", True)) and sv.get("status") != "void" and \
            (sv.get("rank") is not None or sv.get("score") is not None)
        out["sides"][side] = name
        out["scores"][name] = sv.get("score") if ok else None
        out["ranks"][name] = sv.get("rank") if ok else None
        out["status"][name] = sv.get("status")
        out["valid"][name] = ok
        if sv.get("metrics"):
            out["metrics"][name] = dict(sv["metrics"])
        if ok and sv.get("rank") is not None:
            order.append((sv["rank"], len(order), name))
    out["ranking"] = [n for _, _, n in sorted(order)]
    w = verdict.get("winner")
    if w is not None:
        out["winner"] = out["sides"].get(w) or f"platform:{w}"
    out["termination"] = verdict.get("termination")
    gone = next((s for s, sv in (verdict.get("sides") or {}).items() if sv.get("exit") in FORFEIT_EXITS), None)
    if gone is not None:            # a forfeit (a no-show above all): the winner did not win by play
        out["forfeit"] = {"side": gone, "entrant": out["sides"].get(gone) or f"platform:{gone}",
                          "reason": verdict["sides"][gone]["exit"]}
    return out


def summary_line(result: dict | None, runs: list, first_side: str | None = None) -> str:
    """One line: 'A 5:2 (alpha)', the top three of a field, or 'no-show: B (beta) did not start; A (alpha) wins by
    forfeit', plus any void runs."""
    voids = [r for r in runs if r.get("state") not in ("refused", "abandoned") and not r.get("valid")]
    tail = "; ".join(f"{r['run_id'].rsplit('/', 1)[-1]} void ({', '.join(r.get('faults') or []) or 'no fault'})"
                     for r in voids)
    if result is None:
        head = "no result" + (" (reruns used up)" if voids else "")
        return head + (f"; {tail}" if tail else "")
    sides = result.get("sides") or {}
    plat = result.get("platform") or {}
    ff = result.get("forfeit")
    if ff and ff.get("reason") == "no_show":   # never 'A 0:0 (alpha)': a no-show's 0:0 read as a draw (rehearsal 11-05)
        win = result.get("winner")
        wside = next((s for s, n in sides.items() if n == win), None)
        lost = f"{ff['side']} ({ff['entrant']})" if ff.get("entrant") else str(ff["side"])
        head = f"no-show: {lost} did not start"
        if win:
            head += f"; {wside} ({win}) wins by forfeit" if wside else f"; {win} wins by forfeit"
        return head + (f"; {tail}" if tail else "")
    if len(sides) + len(plat) == 2:
        all_sides = {**{s: result["scores"].get(n) for s, n in sides.items()},
                     **{s: p.get("score") for s, p in plat.items()}}
        ranks = {**{s: result["ranks"].get(n) for s, n in sides.items()}, **{s: p.get("rank") for s, p in plat.items()}}
        best = sorted(all_sides, key=lambda s: (ranks.get(s) is None, ranks.get(s) or 0))
        sc = [all_sides[s] for s in best]
        fmt = lambda v: "-" if v is None else (str(int(v)) if float(v).is_integer() else f"{v:g}")  # noqa: E731
        win = result.get("winner")
        who = "" if not win else (f" ({win})" if not str(win).startswith("platform:") else " (platform)")
        head = f"{best[0]} {fmt(sc[0])}:{fmt(sc[1])}{who}" if result.get("winner") else \
            f"draw {fmt(sc[0])}:{fmt(sc[1])}"
        if ff:                                    # a forfeit after play (resigned, clock): the score stands, marked
            head += f", {ff['side']} forfeited ({ff.get('reason')})"
    else:
        top = result.get("ranking")[:3]
        head = ", ".join(f"{i}. {n} {result['scores'].get(n)}" for i, n in enumerate(top, 1))
    return head + (f"; {tail}" if tail else "")


def entrant_score(result: dict | None, entrant: str) -> float | None:
    """1 win, 0.5 tie for first, 0 loss of `entrant` against every other side of the fixture; None: no result."""
    if not result or not (result.get("valid") or {}).get(entrant):
        return None
    mine = result["ranks"].get(entrant)
    others = [r for n, r in result["ranks"].items() if n != entrant and r is not None]
    others += [p["rank"] for p in (result.get("platform") or {}).values() if p.get("rank") is not None
               and p.get("valid", True)]
    if mine is None or not others:
        return None
    best = min(others)
    return 1.0 if mine < best else 0.5 if mine == best else 0.0


def pairs_of(result: dict) -> list[tuple[str, str, float]]:
    """(a, b, score of a) for every pair of valid entrant sides of a result (rank order decides; a tie is 0.5)."""
    names = [n for n in dict.fromkeys(result.get("sides", {}).values()) if result["valid"].get(n)]
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ra, rb = result["ranks"].get(a), result["ranks"].get(b)
            if ra is None or rb is None or a == b:
                continue
            out.append((a, b, 1.0 if ra < rb else 0.5 if ra == rb else 0.0))
    return out


# ------------------------------------------------------------------ statistics
def wilson(k: float, n: float, z: float = Z95) -> list | None:
    """95% Wilson score interval of k successes in n trials (k may count draws as halves)."""
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / den
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _invert(m: list[list[float]]) -> list[list[float]]:
    n = len(m)
    a = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(m)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(a[r][c]))
        if abs(a[piv][c]) < 1e-15:
            raise ZeroDivisionError("singular matrix")
        a[c], a[piv] = a[piv], a[c]
        f = a[c][c]
        a[c] = [x / f for x in a[c]]
        for r in range(n):
            if r != c and a[r][c] != 0.0:
                g = a[r][c]
                a[r] = [x - g * y for x, y in zip(a[r], a[c])]
    return [row[n:] for row in a]


def _connected(names: list, edge) -> bool:
    if not names:
        return True
    seen, todo = {names[0]}, [names[0]]
    while todo:
        x = todo.pop()
        for y in names:
            if y not in seen and edge(x, y):
                seen.add(y)
                todo.append(y)
    return len(seen) == len(names)


def bradley_terry(names: list, wins: dict, *, tol: float = 1e-12, max_iter: int = 200000) -> dict:
    """Bradley-Terry by maximum likelihood. wins[(a, b)]: a's wins over b (draws as halves to each). Returns
    {"rating": {name: 1500 + 400 log10 p}, "se": {name: standard error on that scale}, "strength": {name: p},
     "regularized": bool, "note": str|None}; names without games get None."""
    names = list(names)
    w = defaultdict(float, {k: float(v) for k, v in wins.items()})
    games = lambda a, b: w[(a, b)] + w[(b, a)]  # noqa: E731
    played = [a for a in names if any(games(a, b) > 0 for b in names if b != a)]
    out = {"rating": {n: None for n in names}, "se": {n: None for n in names}, "strength": {n: None for n in names},
           "regularized": False, "note": None}
    if len(played) < 2:
        out["note"] = "fewer than two entrants with results"
        return out
    if not _connected(played, lambda a, b: games(a, b) > 0):
        out["note"] = "the comparison graph is not connected: no common scale"
        return out
    if not _strongly_connected(played, lambda x, y: w[(x, y)] > 0):
        for a in played:
            for b in played:
                if a != b and games(a, b) > 0:
                    w[(a, b)] += 0.5
        out["regularized"] = True
        out["note"] = "a perfect record has no finite maximum: half a win added each way to every compared pair"
    p = {a: 1.0 for a in played}
    for _ in range(max_iter):
        new = {}
        for a in played:
            won = sum(w[(a, b)] for b in played if b != a)
            den = sum(games(a, b) / (p[a] + p[b]) for b in played if b != a and games(a, b) > 0)
            new[a] = won / den if den > 0 else p[a]
        g = math.exp(sum(math.log(x) for x in new.values()) / len(new))
        new = {a: x / g for a, x in new.items()}
        done = max(abs(new[a] - p[a]) for a in played) < tol
        p = new
        if done:
            break
    n = len(played)
    info = [[0.0] * n for _ in range(n)]
    for i, a in enumerate(played):
        for j, b in enumerate(played):
            if i != j and games(a, b) > 0:
                v = games(a, b) * p[a] * p[b] / (p[a] + p[b]) ** 2
                info[i][j] -= v
                info[i][i] += v
    try:
        inv = _invert([[info[i][j] + 1.0 / n for j in range(n)] for i in range(n)])
        cov = [[inv[i][j] - 1.0 / n for j in range(n)] for i in range(n)]
        se = {a: ELO * math.sqrt(max(cov[i][i], 0.0)) for i, a in enumerate(played)}
    except ZeroDivisionError:
        se = {a: None for a in played}
    for a in played:
        out["strength"][a] = p[a]
        out["rating"][a] = 1500.0 + 400.0 * math.log10(p[a])
        out["se"][a] = se[a]
    return out


def _strongly_connected(names: list, edge) -> bool:
    """Every name reaches every other along edges (the condition for a finite Bradley-Terry maximum)."""
    def reach(start, fwd):
        seen, todo = {start}, [start]
        while todo:
            x = todo.pop()
            for y in names:
                if y not in seen and (edge(x, y) if fwd else edge(y, x)):
                    seen.add(y)
                    todo.append(y)
        return seen
    return not names or (len(reach(names[0], True)) == len(names) and len(reach(names[0], False)) == len(names))


def _ranks(sorted_rows: list, key) -> None:
    """Standard competition ranking (1, 2, 2, 4) on a sorted list: equal keys share a rank."""
    prev, rank = object(), 0
    for i, r in enumerate(sorted_rows, 1):
        k = key(r)
        if k != prev:
            rank, prev = i, k
        r["rank"] = rank


def _rd(x, n=1):
    return None if x is None else round(x, n)


# ------------------------------------------------------------------ rules
def _pairwise(names: list, results: list) -> tuple[dict, dict]:
    """(wins[(a, b)] with draws as halves, counts[(a, b)] = [a wins, b wins, draws] with a before b in name order)."""
    wins = defaultdict(float)
    counts = defaultdict(lambda: [0, 0, 0])
    for res in results:
        for a, b, s in pairs_of(res):
            key = (a, b) if names.index(a) < names.index(b) else (b, a)
            sa = s if key[0] == a else 1.0 - s
            c = counts[key]
            if sa == 1.0:
                c[0] += 1
            elif sa == 0.0:
                c[1] += 1
            else:
                c[2] += 1
            wins[(a, b)] += s
            wins[(b, a)] += 1.0 - s
    return wins, counts


def _matrix_text(w: int, l_: int, d: int) -> str:
    return f"{w}-{l_}" + (f"-{d}" if d else "")


def rule_pairwise_bt(names: list, results: list, *, metric=None, secondary="bradley_terry") -> dict:
    wins, counts = _pairwise(names, results)
    played, won, drawn = defaultdict(int), defaultdict(int), defaultdict(int)
    for res in results:                       # a fixture counts once per competitor: won = beat every other side
        names_in = [n for n in dict.fromkeys(res.get("sides", {}).values()) if res["valid"].get(n)]
        for n in names_in:
            s = entrant_score(res, n)
            if s is None:
                continue
            played[n] += 1
            won[n] += s == 1.0
            drawn[n] += s == 0.5
    matrix, pairwise = {n: {} for n in names}, []
    for (a, b), (wa, wb, d) in sorted(counts.items(), key=lambda x: (names.index(x[0][0]), names.index(x[0][1]))):
        n = wa + wb + d
        matrix[a][b] = _matrix_text(wa, wb, d)
        matrix[b][a] = _matrix_text(wb, wa, d)
        pairwise.append({"a": a, "b": b, "n": n, "a_wins": wa, "b_wins": wb, "draws": d,
                         "a_rate": round((wa + 0.5 * d) / n, 4) if n else None,
                         "ci95": wilson(wa + 0.5 * d, n)})
    bt = bradley_terry(names, wins) if secondary == "bradley_terry" else None
    rows = []
    for nme in names:
        if not played[nme]:
            continue
        g = sum(sum(c) for k, c in counts.items() if nme in k)
        ws = sum(wins[(nme, o)] for o in names if o != nme)
        r = {"entrant": nme, "played": played[nme], "won": won[nme], "drawn": drawn[nme],
             "lost": played[nme] - won[nme] - drawn[nme], "games": g,
             "points": round(ws / g, 4) if g else None, "points_ci95": wilson(ws, g)}
        if bt is not None:
            r["rating"] = _rd(bt["rating"].get(nme))
            se = bt["se"].get(nme)
            r["rating_se"] = _rd(se)
            r["rating_ci95"] = None if se is None or r["rating"] is None else \
                [_rd(bt["rating"][nme] - Z95 * se), _rd(bt["rating"][nme] + Z95 * se)]
        rows.append(r)
    key = (lambda r: (-(r.get("rating") if r.get("rating") is not None else -1e9), -(r["points"] or 0))) \
        if bt is not None else (lambda r: (-(r["points"] or 0),))
    rows.sort(key=lambda r: (*key(r), r["entrant"]))
    _ranks(rows, key)
    notes = [bt["note"]] if bt and bt.get("note") else []
    return {"rows": rows, "matrix": {k: v for k, v in matrix.items() if v}, "pairwise": pairwise, "notes": notes,
            "regularized": bool(bt and bt.get("regularized"))}


def rule_win_rate(names: list, results: list, *, metric=None, secondary=None) -> dict:
    played, score, mets = defaultdict(int), defaultdict(float), defaultdict(list)
    won = defaultdict(int)
    for res in results:
        for n in dict.fromkeys(res.get("sides", {}).values()):
            s = entrant_score(res, n)
            if s is None:
                continue
            played[n] += 1
            score[n] += s
            won[n] += s == 1.0
            m = ((res.get("metrics") or {}).get(n) or {}).get(metric) if metric else None
            if isinstance(m, (int, float)):
                mets[n].append(float(m))
    rows = []
    for n in names:
        if not played[n]:
            continue
        r = {"entrant": n, "played": played[n], "won": won[n], "points": round(score[n] / played[n], 4),
             "points_ci95": wilson(score[n], played[n])}
        if metric:
            r["mean_metric"] = round(sum(mets[n]) / len(mets[n]), 4) if mets[n] else None
            r["metric"] = metric
        rows.append(r)
    key = lambda r: (-r["points"], -(r.get("mean_metric") if r.get("mean_metric") is not None else -1e9))  # noqa
    rows.sort(key=lambda r: (*key(r), r["entrant"]))
    _ranks(rows, key)
    for r in rows:
        if metric and r.get("mean_metric") is not None:
            r["note"] = f"mean {metric} {r['mean_metric']:.2f}"
    return {"rows": rows, "matrix": {}, "pairwise": [], "notes": []}


def rule_points_total(names: list, results: list, *, metric=None, secondary=None, last_race=False) -> dict:
    """last_race: ties on points go to the better rank in the latest result (in order) both entrants have."""
    pts, played, places, rank_sum = defaultdict(float), defaultdict(int), defaultdict(lambda: defaultdict(int)), \
        defaultdict(float)
    for res in results:
        for n in dict.fromkeys(res.get("sides", {}).values()):
            if not res["valid"].get(n):
                continue
            played[n] += 1
            pts[n] += float(res["scores"].get(n) or 0)
            rk = res["ranks"].get(n)
            places[n][rk] += 1
            rank_sum[n] += rk
    maxp = max((rk for n in places for rk in places[n]), default=0)
    rows = []
    for n in names:
        if not played[n]:
            continue
        cb = tuple(places[n].get(k, 0) for k in range(1, maxp + 1))
        rows.append({"entrant": n, "played": played[n], "won": places[n].get(1, 0), "points": round(pts[n], 4),
                     "mean_rank": round(rank_sum[n] / played[n], 3), "_cb": cb,
                     "note": "places " + " ".join(f"{k}:{places[n][k]}" for k in sorted(places[n]))})
    key = lambda r: (-r["points"], tuple(-x for x in r["_cb"]), r["mean_rank"])  # noqa: E731
    if last_race:
        last = {}                                    # entrant -> (the index of its latest valid result, its rank there)
        for i, res in enumerate(results):
            for n in dict.fromkeys(res.get("sides", {}).values()):
                if res["valid"].get(n) and res["ranks"].get(n) is not None:
                    last[n] = (i, res["ranks"][n])
        for r in rows:
            i, rk = last.get(r["entrant"], (-1, 10 ** 6))
            r["_last"] = (-i, rk)                    # a later race first, then the better rank in it
            r["last_race_rank"] = rk if i >= 0 else None
        key = lambda r: (-r["points"], r["_last"], tuple(-x for x in r["_cb"]), r["mean_rank"])  # noqa: E731
    rows.sort(key=lambda r: (*key(r), r["entrant"]))
    _ranks(rows, key)
    out = {"rows": rows, "matrix": {}, "pairwise": [], "notes": []}
    if secondary == "bradley_terry":
        pw = rule_pairwise_bt(names, results)
        by = {r["entrant"]: r for r in pw["rows"]}
        for r in rows:
            r["rating"] = (by.get(r["entrant"]) or {}).get("rating")
            r["rating_se"] = (by.get(r["entrant"]) or {}).get("rating_se")
        out["matrix"], out["pairwise"], out["notes"] = pw["matrix"], pw["pairwise"], pw["notes"]
    for r in rows:
        r.pop("_cb", None)
        r.pop("_last", None)
    return out


def rule_points_total_last(names: list, results: list, *, metric=None, secondary=None) -> dict:
    return rule_points_total(names, results, metric=metric, secondary=secondary, last_race=True)


def rule_mean_score(names: list, results: list, *, metric=None, secondary=None) -> dict:
    vals = defaultdict(list)
    for res in results:
        for n in dict.fromkeys(res.get("sides", {}).values()):
            if res["valid"].get(n) and res["scores"].get(n) is not None:
                vals[n].append(float(res["scores"][n]))
    rows = []
    for n in names:
        v = vals[n]
        if not v:
            continue
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
        ci = None if sd is None else [round(m - Z95 * sd / math.sqrt(len(v)), 4), round(m + Z95 * sd / math.sqrt(len(v)), 4)]
        rows.append({"entrant": n, "played": len(v), "points": round(m, 4), "points_ci95": ci,
                     "note": f"mean score over {len(v)}"})
    key = lambda r: (-r["points"],)  # noqa: E731
    rows.sort(key=lambda r: (*key(r), r["entrant"]))
    _ranks(rows, key)
    return {"rows": rows, "matrix": {}, "pairwise": [], "notes": []}


# ------------------------------------------------------------------ points_table@1 (generic 3/1/0)
PT_WIN, PT_DRAW, PT_LOSS = 3, 1, 0
PT_CRITERIA = ("head-to-head points", "head-to-head score difference", "lots")


def pt_outcome(res: dict) -> tuple | None:
    """(a, b, score a, score b, points a, points b) of a two-entrant result by its ranks (the lower rank wins, equal
    ranks are a draw); None when it does not count (not two valid ranked entrant sides, or a platform side)."""
    names = [n for n in dict.fromkeys((res.get("sides") or {}).values()) if (res.get("valid") or {}).get(n)]
    if len(names) != 2 or res.get("platform"):
        return None
    a, b = names
    ra, rb = (res.get("ranks") or {}).get(a), (res.get("ranks") or {}).get(b)
    if ra is None or rb is None:
        return None
    sa, sb = (res.get("scores") or {}).get(a), (res.get("scores") or {}).get(b)
    pa, pb = (PT_DRAW, PT_DRAW) if ra == rb else (PT_WIN, PT_LOSS) if ra < rb else (PT_LOSS, PT_WIN)
    return a, b, sa, sb, pa, pb


def rule_points_table(names: list, results: list, *, metric=None, secondary=None, salt: str = "",
                      everyone: bool = False, lower_better: bool = False) -> dict:
    """points_table@1: win 3, draw 1 (a level result: only where the fixture allows a draw), loss 0. Ties on points:
    1. score difference (the Verdict's side scores: goals, points, games, ends), 2. head-to-head among the entrants
    still level (points, then score difference in the matches between them), 3. lots (league.lots: sha256 of
    `salt` and the entrant, fixed before the start, the same on every host). Every rank is distinct. `everyone`: list
    entrants without a counted result too (0 points; seeding). secondary bradley_terry: a reference rating column.
    `lower_better`: the side scores are lower-is-better (definition aggregate.side_scores = "lower"; billiards: the
    balls left), so the score difference (overall and head-to-head) is against - for; score_for / score_against
    stay the side's own scores."""
    acc = {n: defaultdict(float) for n in names}
    games = defaultdict(list)
    missing = level = 0
    forfeits = []
    for res in results:
        o = pt_outcome(res)
        if o is None:
            continue
        a, b, sa, sb, pa, pb = o
        ff = res.get("forfeit")
        if ff and ff.get("entrant") in (a, b):          # a no-show: a win, marked as one by forfeit
            lost = ff["entrant"]
            won = b if lost == a else a
            acc.setdefault(won, defaultdict(float))["w_o"] += 1
            acc.setdefault(lost, defaultdict(float))["no_show" if ff.get("reason") == "no_show" else "forfeit"] += 1
            forfeits.append(f"{won} beat {lost} by forfeit ({'no-show' if ff.get('reason') == 'no_show' else ff.get('reason')})"
                            + (f", {res['run_id']}" if res.get("run_id") else ""))
        if sa is None or sb is None:
            missing += 1
            sa = sb = 0.0
        level += pa == pb
        for me, op, f, ag, pts in ((a, b, float(sa), float(sb), pa), (b, a, float(sb), float(sa), pb)):
            r = acc.setdefault(me, defaultdict(float))
            r["played"] += 1
            r["won"] += pts == PT_WIN
            r["drawn"] += pts == PT_DRAW
            r["lost"] += pts == PT_LOSS
            r["points"] += pts
            r["sf"] += f
            r["sa"] += ag
            # head-to-head reads (for - against): a lower-is-better score enters with its sides swapped
            games[me].append((op, ag, f, pts) if lower_better else (op, f, ag, pts))
    rows = []
    for n, r in acc.items():
        if not r.get("played") and not everyone:
            continue
        rows.append({"entrant": n, "played": int(r["played"]), "won": int(r["won"]), "drawn": int(r["drawn"]),
                     "lost": int(r["lost"]), "points": int(r["points"]), "score_for": league._num(r["sf"]),
                     "score_against": league._num(r["sa"]),
                     "score_difference": league._num(r["sa"] - r["sf"] if lower_better else r["sf"] - r["sa"]),
                     "_lots": league.lots(salt, n), "_ff": (int(r["w_o"]), int(r["no_show"]), int(r["forfeit"]))})
    primary = lambda r: (-r["points"], -r["score_difference"])  # noqa: E731
    sec = lambda r: (-r["_h2h"][0], -r["_h2h"][1], r["_lots"])  # noqa: E731
    rows = league.break_ties(rows, primary, games, sec, list(PT_CRITERIA))
    for k, r in enumerate(rows, 1):
        r["rank"] = k
        r["note"] = (f"{r['won']}-{r['drawn']}-{r['lost']}, score {league._fmt(r['score_for'])}:"
                     f"{league._fmt(r['score_against'])}" + (f", decided by {r['decided_by']}"
                                                              if r.get("decided_by") else ""))
        wo, ns, fo = r["_ff"]
        r["note"] += "".join(f", {n} {w}" for n, w in ((wo, "won by forfeit"), (ns, "no-show"), (fo, "forfeited")) if n)
        for k2 in [k2 for k2 in r if k2.startswith("_")]:
            r.pop(k2)
    out = {"rows": rows, "matrix": {}, "pairwise": [], "notes": []}
    if secondary == "bradley_terry":
        pw = rule_pairwise_bt(names_in(names, results), results)
        by = {r["entrant"]: r for r in pw["rows"]}
        for r in rows:
            r["rating"] = (by.get(r["entrant"]) or {}).get("rating")
        out["matrix"], out["pairwise"] = pw["matrix"], pw["pairwise"]
        out["notes"] += [f"Bradley-Terry rating for reference: {x}" for x in pw["notes"]]
    if missing:
        out["notes"].append(f"{missing} result(s) without side scores: score difference 0 for both")
    if level:
        out["notes"].append(f"{level} level result(s): a draw each (1 point)")
    if forfeits:
        out["notes"].append(f"{len(forfeits)} result(s) by forfeit (counted as a win, not played): "
                            + "; ".join(forfeits))
    out["notes"].append("order: points (win 3, draw 1, loss 0) > score difference > head-to-head (points, score "
                        "difference) > lots")
    if lower_better:
        out["notes"].append("side scores are lower-is-better: score difference = score against - score for")
    return out


def round_robin_rows(state) -> list:
    """The resolved round-robin rows of a competition (rows without a stage label are round robin)."""
    return [r for r in state.ordered_rows() if r.labels.get("stage", "round_robin") == "round_robin"
            and r.status == "resolved" and r.result]


def round_robin_table(comp, state, entrants: list, *, rating: bool = False) -> dict:
    """The round robin's points_table@1 with every entrant listed (the knockout's seeding and the published table:
    one function, one salt)."""
    return rule_points_table(list(entrants), [r.result for r in round_robin_rows(state)], everyone=True,
                             secondary="bradley_terry" if rating else None, salt=f"{comp.id}|round_robin",
                             lower_better=side_scores_lower(comp))


def _knockout(comp, state, tasks, as_of) -> dict:
    """round_robin_knockout_serial@1: the round-robin table, the bracket and the board's classification."""
    from .schedule import STRATEGIES, Context  # noqa: PLC0415
    st = STRATEGIES[comp.strategy]
    names = state.entrants() or comp.entrant_names
    ctx = Context(comp=comp, tasks=tasks, entrants=names, state=state)
    rr = round_robin_table(comp, state, names, rating=True)
    rr_rows = [r for r in state.ordered_rows() if r.labels.get("stage", "round_robin") == "round_robin"]
    rr.update({"group": "round_robin", "rule": "points_table@1", "tasks": sorted({r.task for r in rr_rows}),
               "fixtures": {"fixtures": len(rr_rows), "resolved": sum(r.status == "resolved" for r in rr_rows),
                            "no_result": sum(r.status == "no_result" for r in rr_rows),
                            "pending": sum(not r.terminal for r in rr_rows)}})
    cl = st.classification(ctx)
    by = {r["entrant"]: r for r in rr["rows"]}
    rows = []
    for r in cl["rows"]:
        t = by.get(r["entrant"]) or {}
        rows.append({"entrant": r["entrant"], "rank": r["rank"], "played": t.get("played"), "won": t.get("won"),
                     "points": t.get("points"), "rating": t.get("rating"), "note": r["note"]})
    primary = {"group": "classification", "rule": comp.strategy, "final": cl["final"], "rows": rows,
               "matrix": {}, "pairwise": [],
               "notes": [] if cl["final"] else ["provisional: places not yet decided keep the round-robin order"]}
    return {"competition_id": comp.id, "rule": comp.aggregate.get("rule"), "as_of": as_of, "tables": [rr],
            "round_robin": rr, "knockout": st.bracket(ctx), "primary": primary,
            "standings": standings_record(comp.aggregate.get("rule"), as_of, primary)}


# ------------------------------------------------------------------ last_round@1 (persistent solo series)
LR_CRITERIA = ("best round", "lots")


def _side_value(res: dict | None, entrant: str):
    if not res or not (res.get("valid") or {}).get(entrant):
        return None
    v = (res.get("scores") or {}).get(entrant)
    return float(v) if v is not None else entrant_score(res, entrant)


def _last_round(comp, state, tasks) -> dict:
    """last_round@1 (EVALOPS 11-03): a persistent solo series (open_board_serial@1) ranked by each line's result in
    the last round (params.seeds_per_entrant, default the most rounds planned for a line; higher first), ties by the
    line's best round, then lots (sha256, as points_table@1). A line without a valid result in the last round ranks
    below every line with one, among them by its best round."""
    names = state.entrants() or comp.entrant_names
    rows_of = defaultdict(dict)
    for r in state.ordered_rows():
        e = r.labels.get("entrant") or next(iter(r.seats.values()), None)
        i = int(r.labels.get("seed_index", 0) or 0)
        rows_of[e][i] = r
    n = int(comp.params.get("seeds_per_entrant") or max((max(v) for v in rows_of.values() if v), default=0))
    salt = f"{comp.id}|last_round"
    rows = []
    for e in names:
        per = [_side_value(rows_of[e][i].result, e) if i in rows_of[e] and rows_of[e][i].status == "resolved"
               else None for i in range(1, n + 1)]
        vals = [v for v in per if v is not None]
        if not vals and not rows_of[e]:
            continue
        last = per[-1] if per else None
        best = max(vals) if vals else None
        rows.append({"entrant": e, "played": len(vals), "last_round": n, "last_round_score": last,
                     "best_score": best, "rounds": per, "points": last, "_lots": league.lots(salt, e),
                     "_key": (last is None, -(last or 0.0)), "_sec": (best is None, -(best or 0.0))})
    rows.sort(key=lambda r: (r["_key"], r["_sec"], r["_lots"]))
    keys = [(r["_key"], r["_sec"], r["_lots"]) for r in rows]
    for k, r in enumerate(rows):
        nb = [x for x in (k - 1, k + 1) if 0 <= x < len(rows) and keys[x][0] == keys[k][0]]
        if nb:
            first = min(1 if keys[k][1] != keys[x][1] else 2 for x in nb)
            r["decided_by"] = LR_CRITERIA[first - 1]
        r["rank"] = k + 1
        fmt = lambda v: "-" if v is None else f"{v:g}"  # noqa: E731
        r["note"] = (f"round {n} {fmt(r['last_round_score'])}, best {fmt(r['best_score'])}"
                     + (f", decided by {r['decided_by']}" if r.get("decided_by") else ""))
        for k2 in ("_lots", "_key", "_sec"):
            r.pop(k2)
    done = bool(state.rows) and all(r.terminal for r in state.rows.values())
    return {"group": "last_round", "rule": "last_round@1", "tasks": sorted({r.task for r in state.rows.values()}),
            "rows": rows, "matrix": {}, "pairwise": [], "final": done,
            "notes": [f"order: round {n} score (higher first) > best round > lots; no valid result in round {n}: "
                      "below every line with one"] + ([] if done else ["provisional: the series is still running"])}


# ------------------------------------------------------------------ best_round@1 (persistent solo series)
BR_CRITERIA = ("second-best round", "lots")


def _best_round(comp, state, tasks) -> dict:
    """Best_round@1: a persistent solo series (open_board_serial@1) ranked by each line's best valid round
    (higher first), ties by its second-best round (a line with one valid round: below every line level with it that
    has two), then lots (sha256, as points_table@1). A line without any valid round ranks last, among them by lots."""
    names = state.entrants() or comp.entrant_names
    rows_of = defaultdict(dict)
    for r in state.ordered_rows():
        e = r.labels.get("entrant") or next(iter(r.seats.values()), None)
        i = int(r.labels.get("seed_index", 0) or 0)
        rows_of[e][i] = r
    n = int(comp.params.get("seeds_per_entrant") or max((max(v) for v in rows_of.values() if v), default=0))
    salt = f"{comp.id}|best_round"
    rows = []
    for e in names:
        per = [_side_value(rows_of[e][i].result, e) if i in rows_of[e] and rows_of[e][i].status == "resolved"
               else None for i in range(1, n + 1)]
        vals = sorted((v for v in per if v is not None), reverse=True)
        if not vals and not rows_of[e]:
            continue
        best = vals[0] if vals else None
        second = vals[1] if len(vals) > 1 else None
        rows.append({"entrant": e, "played": len(vals), "rounds": per, "best_score": best, "second_score": second,
                     "points": best, "_lots": league.lots(salt, e),
                     "_key": (best is None, -(best or 0.0)), "_sec": (second is None, -(second or 0.0))})
    rows.sort(key=lambda r: (r["_key"], r["_sec"], r["_lots"]))
    keys = [(r["_key"], r["_sec"], r["_lots"]) for r in rows]
    for k, r in enumerate(rows):
        nb = [x for x in (k - 1, k + 1) if 0 <= x < len(rows) and keys[x][0] == keys[k][0]]
        if nb:
            first = min(1 if keys[k][1] != keys[x][1] else 2 for x in nb)
            r["decided_by"] = BR_CRITERIA[first - 1]
        r["rank"] = k + 1
        fmt = lambda v: "-" if v is None else f"{v:g}"  # noqa: E731
        r["note"] = (f"best {fmt(r['best_score'])}, second {fmt(r['second_score'])}"
                     + (f", decided by {r['decided_by']}" if r.get("decided_by") else ""))
        for k2 in ("_lots", "_key", "_sec"):
            r.pop(k2)
    done = bool(state.rows) and all(r.terminal for r in state.rows.values())
    return {"group": "best_round", "rule": "best_round@1", "tasks": sorted({r.task for r in state.rows.values()}),
            "rows": rows, "matrix": {}, "pairwise": [], "final": done,
            "notes": [f"order: best of the {n} rounds (higher first) > second-best round > lots; no valid round: last"]
                     + ([] if done else ["provisional: the series is still running"])}


# ------------------------------------------------------------------ mean_round@1 (persistent solo series)
MR_CRITERIA = ("best round", "lots")


def _mean_round(comp, state, tasks) -> dict:
    """Mean_round@1 (every solo sport of the release): a persistent solo series (open_board_serial@1)
    ranked by the mean of each line's N rounds (params.seeds_per_entrant, default the most rounds planned for a line;
    higher first, as best_round@1 and last_round@1: a release score is higher-is-better), ties by the line's best valid
    round, then lots (sha256, as points_table@1).

    A round that ended without a valid result for the line (a final no_result once the competition's reruns are used
    up, or its side invalid) counts 0, as heats_final@1's time trial counts a missing match (#673): the mean is the sum
    of the valid rounds / N, so a voided bad round never raises it. A round voided for a platform fault and replayed
    under the rerun rule counts as its replay's result (the ledger keeps the fixture's final valid Verdict). While
    rounds are still to play the mean is the sum so far / N (provisional). A line without any valid round has mean 0
    and no best round: below every line level with it that has one."""
    names = state.entrants() or comp.entrant_names
    rows_of = defaultdict(dict)
    for r in state.ordered_rows():
        e = r.labels.get("entrant") or next(iter(r.seats.values()), None)
        i = int(r.labels.get("seed_index", 0) or 0)
        rows_of[e][i] = r
    n = int(comp.params.get("seeds_per_entrant") or max((max(v) for v in rows_of.values() if v), default=0))
    salt = f"{comp.id}|mean_round"
    rows = []
    for e in names:
        if not rows_of[e]:
            continue
        per, no_result, pending = [], 0, 0
        for i in range(1, n + 1):
            r = rows_of[e].get(i)
            if r is None or not r.terminal:
                per.append(None)
                pending += 1
                continue
            v = _side_value(r.result, e) if r.status == "resolved" else None
            per.append(v)
            no_result += v is None
        vals = [v for v in per if v is not None]
        mean = round(sum(vals) / n, 9) if n else None
        best = max(vals) if vals else None
        rows.append({"entrant": e, "played": len(vals), "rounds": per, "mean_score": mean, "best_score": best,
                     "no_result": no_result, "pending": pending, "points": mean, "_lots": league.lots(salt, e),
                     "_key": (mean is None, -(mean or 0.0)), "_sec": (best is None, -(best or 0.0))})
    rows.sort(key=lambda r: (r["_key"], r["_sec"], r["_lots"]))
    keys = [(r["_key"], r["_sec"], r["_lots"]) for r in rows]
    for k, r in enumerate(rows):
        nb = [x for x in (k - 1, k + 1) if 0 <= x < len(rows) and keys[x][0] == keys[k][0]]
        if nb:
            first = min(1 if keys[k][1] != keys[x][1] else 2 for x in nb)
            r["decided_by"] = MR_CRITERIA[first - 1]
        r["rank"] = k + 1
        fmt = lambda v: "-" if v is None else f"{v:g}"  # noqa: E731
        r["note"] = (f"mean of {n} {fmt(r['mean_score'])} ({r['played']} valid"
                     + (f", {r['no_result']} without a valid result: 0" if r["no_result"] else "")
                     + (f", {r['pending']} to play" if r["pending"] else "")
                     + f"), best {fmt(r['best_score'])}"
                     + (f", decided by {r['decided_by']}" if r.get("decided_by") else ""))
        for k2 in ("_lots", "_key", "_sec"):
            r.pop(k2)
    done = bool(state.rows) and all(r.terminal for r in state.rows.values())
    return {"group": "mean_round", "rule": "mean_round@1", "tasks": sorted({r.task for r in state.rows.values()}),
            "rows": rows, "matrix": {}, "pairwise": [], "final": done,
            "notes": [(f"order: mean of the {n} rounds (higher first; a round without a valid result counts 0) > "
                       "best round > lots")] + ([] if done else ["provisional: the series is still running"])}


RULE_FUNCS = {"pairwise_matrix+bradley_terry@1": rule_pairwise_bt, "win_rate@1": rule_win_rate,
              "points_total@1": rule_points_total, "points_total+last_race@1": rule_points_total_last,
              "mean_score@1": rule_mean_score,
              "points_table@1": rule_points_table}


def default_rule(task) -> str:
    if task is None:
        return "pairwise_matrix+bradley_terry@1"
    if len(task.entrant_sides) == 1:
        return "mean_score@1" if task.scoring_result == "score" and not task.platform_sides else "win_rate@1"
    if len(task.entrant_sides) > 2:
        return "points_total@1"
    return "pairwise_matrix+bradley_terry@1"


# ------------------------------------------------------------------ the competition's tables
def groups_of(comp, state, tasks) -> dict:
    """(equivalence class, seed group) -> {"tasks": [...], "results": [...], "counts": {...}}."""
    out = {}
    for r in state.ordered_rows():
        eq = comp.equivalence_class(r.task)
        key = (eq, r.labels.get("seed_group"))
        g = out.setdefault(key, {"tasks": [], "results": [], "rows": [],
                                 "counts": {"fixtures": 0, "resolved": 0, "no_result": 0, "pending": 0}})
        if r.task not in g["tasks"]:
            g["tasks"].append(r.task)
        g["counts"]["fixtures"] += 1
        if r.status == "resolved" and r.result:
            g["counts"]["resolved"] += 1
            g["results"].append(r.result)
            g["rows"].append(r)
        elif r.status == "no_result":
            g["counts"]["no_result"] += 1
        else:
            g["counts"]["pending"] += 1
    return out


def _ladder(comp, state, tasks, tables: list) -> dict:
    from .schedule import STRATEGIES  # noqa: PLC0415
    lad = STRATEGIES["ladder@1"]

    class _Ctx:
        pass
    ctx = _Ctx()
    ctx.comp, ctx.tasks = comp, tasks
    levels = lad._levels(ctx)
    win, min_valid = lad._pass(ctx)
    names = state.entrants()
    rows = []
    for e in names:
        per, cleared, stopped, total_p, total_w = [], 0, False, 0, 0
        for li, lv in enumerate(levels):
            mine = [r for r in state.rows.values() if r.labels.get("entrant") == e and r.task == lv["task"]]
            sc = [entrant_score(r.result, e) for r in mine if r.status == "resolved"]
            sc = [s for s in sc if s is not None]
            done = bool(mine) and all(r.terminal for r in mine)
            rate = sum(sc) / len(sc) if sc else None
            name = lad.level_name(ctx, li)
            per.append({"level": name, "played": len(sc), "points": None if rate is None else round(rate, 4),
                        "done": done})
            total_p += len(sc)
            total_w += sum(1 for s in sc if s == 1.0)
            if not stopped and done and rate is not None and len(sc) >= min_valid and rate >= win:
                cleared += 1
            else:
                stopped = True
        if not total_p and not any(p["played"] for p in per):
            continue
        nxt = per[cleared]["points"] if cleared < len(per) else None
        rows.append({"entrant": e, "played": total_p, "won": total_w, "points": cleared, "levels": per,
                     "next_level_points": nxt,
                     "note": "; ".join(f"{p['level']} {p['points'] if p['points'] is not None else '-'} "
                                       f"over {p['played']}" for p in per)})
    key = lambda r: (-r["points"], -(r["next_level_points"] if r["next_level_points"] is not None else -1))  # noqa
    rows.sort(key=lambda r: (*key(r), r["entrant"]))
    _ranks(rows, key)
    return {"group": "ladder", "rule": "ladder@1", "tasks": [lv["task"] for lv in levels], "rows": rows,
            "matrix": {}, "pairwise": [], "notes": [f"cleared = win rate >= {win} with >= {min_valid} valid results"]}


def _heats_final(comp, state, tasks) -> dict:
    """heats_final@1: the event's classification (the final's places, then the heat places below the advancing
    ones), with each entrant's time-trial value (the main score, its own table)."""
    from .schedule import STRATEGIES, Context  # noqa: PLC0415
    hf = STRATEGIES["heats_final@1"]
    ctx = Context(comp=comp, tasks=tasks, entrants=state.entrants() or comp.entrant_names, state=state)
    trial = dict(hf.trial_ranking(ctx))
    scores = hf.trial_scores(ctx)
    rows = []
    for r in hf.classification(ctx):
        v = trial.get(r["entrant"])
        rows.append({"entrant": r["entrant"], "rank": r["place"], "played": None, "points": None,
                     "trial": None if v is None else round(v, 6), "note": r["stage"]})
    notes = [] if rows else ["no classification before the final has its result"]
    return {"group": "heats_final", "rule": "heats_final@1",
            "tasks": [comp.params.get(s, {}).get("task") for s in hf.STAGES], "rows": rows, "matrix": {},
            "pairwise": [], "notes": notes,
            "trial_matches": hf.trial_matches(ctx),
            "trial_ranking": [{"entrant": e, "trial": None if v is None else round(v, 6),
                               **{k: scores[e][k] for k in ("valid", "no_result", "pending")}}
                              for e, v in hf.trial_ranking(ctx)]}


def _trial_table(comp, state, tasks, table: dict) -> None:
    """heats_final@1: the time trial's own table (the main score) by the time-trial score (schedule HeatsFinal
    .trial_scores: the mean over the line's N trial matches, a match without a valid result counted 0), in place of
    the solo task's mean over its valid results only."""
    from .schedule import STRATEGIES, Context  # noqa: PLC0415
    hf = STRATEGIES["heats_final@1"]
    ctx = Context(comp=comp, tasks=tasks, entrants=state.entrants() or comp.entrant_names, state=state)
    scores = hf.trial_scores(ctx)
    n = hf.trial_matches(ctx)
    label = getattr(hf._stage(ctx, "trial")[1], "score_label", None)   # e.g. "course progress"
    rows = []
    for e, v in hf.trial_ranking(ctx):
        if v is None:
            continue
        s = scores[e]
        rows.append({"entrant": e, "played": s["valid"], "points": round(v, 4), "points_ci95": None,
                     "no_result": s["no_result"], "pending": s["pending"],
                     "note": f"time trial: {s['valid']} valid of {n}, the sum / {n}"
                             + (f" ({s['no_result']} without a valid result: 0)" if s["no_result"] else "")
                             + (f", {s['pending']} to fly" if s["pending"] else "")})
    _ranks(rows, lambda r: (-r["points"],))
    table.update(rows=rows, matrix={}, pairwise=[], rule="heats_final@1", stage="trial", trial_matches=n,
                 **({"score_label": label} if label else {}),
                 notes=[f"time-trial score = the mean {label + ' ' if label else ''}over the {n} trial matches of each "
                        "line; a match without a valid result counts 0"])


def gait_tiebreak(task) -> bool:
    """Whether a table's Task takes the gait score as its last tiebreak (framework/task/season.py)."""
    if task is None or not task.taskspec:
        return False
    from framework.task import season  # noqa: PLC0415  (the generator's rule, the same function)
    return season.gait_tiebreak(task.taskspec)


def aggregate(comp, state, tasks: dict, *, as_of: str | None = None, league_stats: dict | None = None) -> dict:
    """The competition's standings: one table per (equivalence class, seed group), the ladder summary for ladder@1,
    the primary table in the ledger's standings shape, and the competition's layered taxonomy (`taxonomy`: context,
    continuity, format, structure, ranking; taxonomy.py) for boards and docs. league_stats: the league-stats file's
    content (league_table@1: fouls, cards and gait records by run)."""
    report = _aggregate(comp, state, tasks, as_of=as_of, league_stats=league_stats)
    if hasattr(comp, "taxonomy"):
        report["taxonomy"] = comp.taxonomy(tasks)
    return report


def _aggregate(comp, state, tasks: dict, *, as_of: str | None = None, league_stats: dict | None = None) -> dict:
    rule = (comp.aggregate.get("rule") or "")
    secondary = comp.aggregate.get("secondary")
    as_of = as_of or canon.utc_now()
    if comp.strategy == KNOCKOUT:
        return _knockout(comp, state, tasks, as_of)
    names = state.entrants() or comp.entrant_names
    tables = []
    for (eq, sg), g in groups_of(comp, state, tasks).items():
        task = tasks.get(g["tasks"][0])
        r_id = rule if rule in RULE_FUNCS or rule == league.RULE else default_rule(task)
        metric = task.continuous_metric if task is not None else None
        sec = secondary if r_id == rule else ("bradley_terry" if r_id.startswith("pairwise") else None)
        if r_id == league.RULE:
            t = league.table(names_in(names, g["results"]), g["results"], stats=league_stats,
                             gait=gait_tiebreak(task), salt=f"{comp.id}|{eq}|{sg}")
        elif r_id == "points_table@1":
            t = rule_points_table(names_in(names, g["results"]), g["results"], secondary=sec,
                                  salt=f"{comp.id}|{eq}|{sg}", lower_better=side_scores_lower(comp))
        else:
            t = RULE_FUNCS[r_id](names_in(names, g["results"]), g["results"], metric=metric, secondary=sec)
        t.update({"group": eq, "seed_group": sg, "tasks": g["tasks"], "rule": r_id, "fixtures": g["counts"],
                  "format": getattr(task, "format", None)})
        tables.append(t)
    if rule == "heats_final@1":                      # the time trial's own table: its N matches, a missing one 0
        trial_task = (comp.params.get("trial") or {}).get("task")
        for t in tables:
            if trial_task in t["tasks"]:
                _trial_table(comp, state, tasks, t)
    primary = None
    if rule == "ladder@1":
        primary = _ladder(comp, state, tasks, tables)
    elif rule == "heats_final@1":
        primary = _heats_final(comp, state, tasks)
    elif rule == "last_round@1":
        primary = _last_round(comp, state, tasks)
    elif rule == "best_round@1":
        primary = _best_round(comp, state, tasks)
    elif rule == "mean_round@1":
        primary = _mean_round(comp, state, tasks)
    elif tables:
        primary = tables[0] if len(tables) == 1 else max(tables, key=lambda t: t["fixtures"]["resolved"])
    report = {"competition_id": comp.id, "rule": rule, "as_of": as_of, "tables": tables,
              "primary": primary, "standings": standings_record(rule, as_of, primary)}
    if rule == "ladder@1":
        report["ladder"] = primary
    return report


def names_in(order: list, results: list) -> list:
    """Competitor names in entrant order, mixed sides (a+b) after them."""
    seen = []
    for res in results:
        for n in (res.get("sides") or {}).values():
            if n not in seen:
                seen.append(n)
    first = [n for n in order if n in seen]
    return first + [n for n in seen if n not in first]


def standings_record(rule: str, as_of: str, table: dict | None) -> dict:
    """The ledger's `standings` (fwspec competition-ledger.schema.yaml) from a table."""
    rows = []
    for r in (table or {}).get("rows") or []:
        x = {"entrant": r["entrant"], "rank": r["rank"]}
        for k in ("played", "won"):
            if r.get(k) is not None:
                x[k] = int(r[k])
        if r.get("points") is not None:
            x["points"] = r["points"]
        if r.get("rating") is not None:
            x["rating"] = r["rating"]
        note = r.get("note")
        if note is None and r.get("points_ci95") is not None and r.get("rating") is None:
            note = f"95% interval {r['points_ci95'][0]:.2f}-{r['points_ci95'][1]:.2f}"
        if note:
            x["note"] = note
        rows.append(x)
    out = {"rule": rule or (table or {}).get("rule", ""), "as_of": as_of, "rows": rows}
    if (table or {}).get("matrix"):
        out["matrix"] = table["matrix"]
    return out
