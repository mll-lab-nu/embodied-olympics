"""The round-robin standings of the league sports (football: framework/task/season.py league_task), rule `league_table@1` (decisions 10-28
"赛事细则（补）" and 10-30 "自然度（改 10-29）"; the rules text a seat reads: framework/task/season.py).

    win 3, draw 1, loss 0: a round-robin match level after regular time is a draw. Its fixture allows the draw
    (schedule.params.draws = allowed; eo comp check requires it for this rule, and Tasks that can end in a draw,
    TaskSpec scoring.draws: core 0.5.2), so the world ends it at full time and the Verdict ranks both sides first; a
    shoot-out is never read. A level match that still went to a shoot-out (a fixture that did not allow the draw, e.g.
    an older record) counts as a draw on its goals and the table notes it; a side that did not finish the match
    (resigned, no-show, retired) loses it, its goals as recorded.
    Ties on points:  1. goal difference   2. goals scored   3. head-to-head (among the teams still level: points,
                     then goal difference, then goals scored in the matches between them)   4. fewest fouls
                     5. fewest card points (yellow 1, red 3; a sport without cards: 0)   6. the gait score, higher
                     first (only where framework/task/season.py gait_tiebreak says so: the Engineer track's legged
                     events; framework/competition/gait.py)   7. lots.

Fouls, cards and the gait record are not in the Verdict: `collect` reads them from each resolved fixture's final run
(world/final.json and world/gait.json, written by framework/competition/gait_replay.py) into the competition's
league-stats file (LEAGUE_STATS_FILE next to the ledger), and the aggregation reads that file. A match without a
record counts 0 fouls, 0 cards and gait count 0; the table says how many records are missing.

Lots: the order of sha256("<competition>|<table>|lots|<entrant>"), smallest first: fixed before the competition
starts, the same on every host, published with the standings.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

RULE = "league_table@1"
LEAGUE_STATS_FILE = "league_stats.json"
WIN, DRAW, LOSS = 3, 1, 0
CARD_POINTS = {"yellow": 1, "red": 3}
UNFINISHED = ("resigned", "no_show", "noshow", "retired", "forfeit", "forfeited", "void")


def task_draws(taskspec: dict | None) -> str | None:
    """The Task's draw point (TaskSpec scoring.draws.after, core 0.5.2): a round-robin fixture may end in a draw."""
    return (((taskspec or {}).get("scoring") or {}).get("draws") or {}).get("after")


def shootout_in_round_robin(res: dict) -> bool:
    """A two-entrant result whose goals are level but whose ranks are not: a shoot-out decided it (the fixture did
    not allow a draw)."""
    names = [n for n in dict.fromkeys((res.get("sides") or {}).values()) if (res.get("valid") or {}).get(n)]
    if len(names) != 2:
        return False
    sc, rk = res.get("scores") or {}, res.get("ranks") or {}
    a, b = names
    return sc.get(a) is not None and sc.get(a) == sc.get(b) and rk.get(a) is not None and rk.get(a) != rk.get(b)


def lots(salt: str, name: str) -> str:
    """The fixed lot of `name` in table `salt`: sha256("<salt>|lots|<name>"), smaller first."""
    return hashlib.sha256(f"{salt}|lots|{name}".encode()).hexdigest()


_lots = lots


def outcome(res: dict) -> tuple | None:
    """(a, b, goals a, goals b, points a, points b) of a two-entrant result, None when it does not count (not two
    valid entrant sides with goals)."""
    names = [n for n in dict.fromkeys((res.get("sides") or {}).values()) if (res.get("valid") or {}).get(n)]
    if len(names) != 2 or res.get("platform"):
        return None
    a, b = names
    ga, gb = (res.get("scores") or {}).get(a), (res.get("scores") or {}).get(b)
    if ga is None or gb is None:
        return None
    ga, gb = float(ga), float(gb)
    st = res.get("status") or {}
    out_a, out_b = str(st.get(a) or "") in UNFINISHED, str(st.get(b) or "") in UNFINISHED
    if out_a != out_b:                                   # a side that did not finish loses
        pa, pb = (LOSS, WIN) if out_a else (WIN, LOSS)
    elif ga == gb:
        pa = pb = DRAW
    else:
        pa, pb = (WIN, LOSS) if ga > gb else (LOSS, WIN)
    return a, b, ga, gb, pa, pb


def _side_stats(stats: dict | None, res: dict, name: str) -> dict | None:
    """The league stats of competitor `name` in result `res` (stats keyed by run_id, then side id)."""
    rec = (stats or {}).get(res.get("run_id") or "")
    if not rec:
        return None
    for side, n in (res.get("sides") or {}).items():
        if n == name:
            return (rec.get("sides") or {}).get(side)
    return None


def table(names: list, results: list, *, stats: dict | None = None, gait: bool = False, salt: str = "") -> dict:
    """The league table: rows best first (every rank distinct: lots decide last), notes on missing records."""
    acc = {n: defaultdict(float) for n in names}
    games = defaultdict(list)                     # name -> [(opponent, goals for, goals against, points)]
    gait_counts = defaultdict(list)
    missing = {"fouls": 0, "gait": 0}
    shootouts = 0
    for res in results:
        o = outcome(res)
        if o is None:
            continue
        shootouts += shootout_in_round_robin(res)
        a, b, ga, gb, pa, pb = o
        for me, op, gf, gaa, p in ((a, b, ga, gb, pa), (b, a, gb, ga, pb)):
            if me not in acc:
                acc[me] = defaultdict(float)
            r = acc[me]
            r["played"] += 1
            r["won"] += p == WIN
            r["drawn"] += p == DRAW
            r["lost"] += p == LOSS
            r["gf"] += gf
            r["ga"] += gaa
            r["points"] += p
            games[me].append((op, gf, gaa, p))
            s = _side_stats(stats, res, me)
            if s is None or s.get("fouls") is None:
                missing["fouls"] += 1
            else:
                r["fouls"] += int(s.get("fouls") or 0)
                cards = s.get("cards") or {}
                r["cards"] += sum(CARD_POINTS[k] * int(cards.get(k) or 0) for k in CARD_POINTS)
            if gait:
                g = (s or {}).get("gait")
                if not isinstance(g, dict) or g.get("count") is None:
                    missing["gait"] += 1
                    gait_counts[me].append(0)
                else:
                    gait_counts[me].append(int(g["count"]) if g.get("measured", True) else 0)
    rows = []
    for n, r in acc.items():
        if not r.get("played"):
            continue
        row = {"entrant": n, "played": int(r["played"]), "won": int(r["won"]), "drawn": int(r["drawn"]),
               "lost": int(r["lost"]), "goals_for": _num(r["gf"]), "goals_against": _num(r["ga"]),
               "goal_difference": _num(r["gf"] - r["ga"]), "points": _num(r["points"]),
               "fouls": int(r["fouls"]), "card_points": int(r["cards"])}
        if gait:
            c = gait_counts[n]
            row["_gait"] = Fraction(sum(c), len(c)) if c else Fraction(0)
            row["gait_score"] = round(float(row["_gait"]), 3)
            row["gait_matches"] = len(c)
        row["_lots"] = lots(salt, n)
        rows.append(row)
    primary = lambda r: (-r["points"], -r["goal_difference"], -r["goals_for"])  # noqa: E731
    out_rows = break_ties(rows, primary, games, lambda r: _secondary(r, gait),
                          list(CRITERIA) + (["gait score"] if gait else []) + ["lots"])
    for k, r in enumerate(out_rows, 1):
        r["rank"] = k
        r["note"] = (f"{r['won']}-{r['drawn']}-{r['lost']}, goals {_fmt(r['goals_for'])}:{_fmt(r['goals_against'])}"
                     + (f", decided by {r['decided_by']}" if r.get("decided_by") else ""))
        for k2 in [k2 for k2 in r if k2.startswith("_")]:
            r.pop(k2)
    notes = []
    if shootouts:
        notes.append(f"{shootouts} level match(es) went to a shoot-out (their fixtures did not allow a draw): counted "
                     "as draws on their goals, the shoot-out not read")
    if missing["fouls"]:
        notes.append(f"fouls / cards missing for {missing['fouls']} side-match(es): counted 0")
    if gait and missing["gait"]:
        notes.append(f"gait record missing for {missing['gait']} side-match(es): counted 0")
    order = ["points", "goal difference", "goals scored", "head-to-head", "fewest fouls", "fewest card points"] + \
        (["gait score"] if gait else []) + ["lots"]
    notes.append("order: " + " > ".join(order))
    return {"rows": out_rows, "matrix": {}, "pairwise": [], "notes": notes, "gait_tiebreak": bool(gait)}


def _secondary(r: dict, gait: bool) -> tuple:
    h = r["_h2h"]
    return (-h[0], -h[1], -h[2], r["fouls"], r["card_points"], *((-r["_gait"],) if gait else ()), r["_lots"])


CRITERIA = ("head-to-head points", "head-to-head goal difference", "head-to-head goals", "fewest fouls",
            "fewest card points")


def head_to_head(games: dict, entrant: str, members: set) -> tuple:
    """(points, score difference, score for) of `entrant` in its games against the other `members` of a tied group;
    games[name] = [(opponent, score for, score against, points)]."""
    h = [(gf, gaa, p) for op, gf, gaa, p in games.get(entrant, []) if op in members]
    return sum(p for *_, p in h), sum(gf - gaa for gf, gaa, _ in h), sum(gf for gf, _, _ in h)


def break_ties(rows: list, primary, games: dict, secondary, criteria: list) -> list:
    """The generic round-robin order (league_table@1, points_table@1): rows sorted by primary(row) (smaller first);
    each group level on primary gets r["_h2h"] = head_to_head(games, r, group) and is sorted by secondary(row), whose
    tuple ends with the row's lots, so every place is distinct; each row of such a group gets `decided_by`, the name
    (criteria[i] for the secondary key's element i) of the criterion that separated it from its neighbour."""
    rows = sorted(rows, key=lambda r: (*primary(r), r["entrant"]))
    out, i = [], 0
    while i < len(rows):
        j = i
        while j < len(rows) and primary(rows[j]) == primary(rows[i]):
            j += 1
        grp = rows[i:j]
        if len(grp) > 1:
            members = {r["entrant"] for r in grp}
            for r in grp:
                r["_h2h"] = head_to_head(games, r["entrant"], members)
            grp.sort(key=secondary)
            decided(grp, secondary, criteria)
        out += grp
        i = j
    return out


def decided(grp: list, secondary, names: list) -> None:
    """Each row of a tied group (sorted) gets the criterion that separated it from the row above (or below)."""
    keys = [secondary(r) for r in grp]
    for k, r in enumerate(grp):
        nb = [x for x in (k - 1, k + 1) if 0 <= x < len(grp)]
        first = min(next(i for i, (u, v) in enumerate(zip(keys[k], keys[x])) if u != v) for x in nb)
        r["decided_by"] = names[first]


def _num(x: float):
    return int(x) if float(x).is_integer() else round(float(x), 4)


def _fmt(x) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


# ------------------------------------------------------------------ the league-stats file (from the match records)
def _team_side(cfg: dict, team: str) -> str:
    """The side of a world team letter (robots A1, A2 ... are team A): the side of its seats; a team without a seat is
    the platform's ("opponent")."""
    seats = [s for s in cfg.get("seats") or [] if str(s).startswith(team)]
    if not seats:
        return "opponent"
    sides = {(cfg.get("sides") or {}).get(s, s) for s in seats}
    return sides.pop() if len(sides) == 1 else team


def fouls_of(final: dict, hook: Path | None = None) -> dict:
    """{side id: {"fouls": n, "cards": {"yellow": y, "red": r}}} of one match, from what the sport records:
    1. per-robot statistics in final.json (sport_fields.summary.stats: {robot: {"offenses": [...]}}, robots named by
       their team letter): every foul or penalty the referee called on the team's robots; no cards;
    2. else the sport's scoring hook (the Run's task/sport_grade.py, evaluate(final)): its per-seat numbers
       <seat>_fouls, <seat>_yellow_cards, <seat>_red_cards;
    {} when the match records neither."""
    sf = final.get("sport_fields") or {}
    cfg = final.get("cfg") or {}
    stats = ((sf.get("summary") or final.get("summary") or {}).get("stats")) or {}
    if isinstance(stats, dict) and stats and all(isinstance(v, dict) and ("offenses" in v or "penalties" in v)
                                                  for v in stats.values()):
        per = defaultdict(int)
        for robot, st in stats.items():
            per[str(robot)[0]] += len(st.get("offenses") or []) if "offenses" in st else int(st.get("penalties") or 0)
        return {_team_side(cfg, t): {"fouls": per[t], "cards": {"yellow": 0, "red": 0}}
                for t in sorted({str(r)[0] for r in stats})}
    if hook is None or not Path(hook).is_file():
        return {}
    try:
        from framework.judge.legacy import run_hook  # noqa: PLC0415
        nums = run_hook(hook, final) or {}
    except Exception:  # noqa: BLE001  (a hook that cannot read this record: no numbers)
        return {}
    out = {}
    for seat in cfg.get("seats") or []:
        if f"{seat}_fouls" not in nums:
            continue
        side = (cfg.get("sides") or {}).get(seat, seat)
        r = out.setdefault(side, {"fouls": 0, "cards": {"yellow": 0, "red": 0}})
        r["fouls"] += int(nums.get(f"{seat}_fouls") or 0)
        r["cards"]["yellow"] += int(nums.get(f"{seat}_yellow_cards") or 0)
        r["cards"]["red"] += int(nums.get(f"{seat}_red_cards") or 0)
    return out


def collect(state, runs_dir: Path) -> dict:
    """The league stats of every resolved fixture: {run_id: {"fixture_id", "sides": {side: {fouls, cards, gait}}}},
    read from <runs_dir>/<fixture>/run-<n>/world/{final.json, gait.json} of its final run."""
    runs_dir = Path(runs_dir)
    out = {}
    for row in state.ordered_rows():
        if row.status != "resolved" or not row.final_run:
            continue
        run = row.final_run.rsplit("/", 1)[-1]
        wdir = runs_dir / row.fixture_id / run / "world"
        rec: dict = {"fixture_id": row.fixture_id, "sides": {}}
        try:
            final = json.loads((wdir / "final.json").read_text())
        except (OSError, ValueError):
            final = None
        if final is not None:
            for side, s in fouls_of(final, wdir.parent / "task" / "sport_grade.py").items():
                rec["sides"].setdefault(side, {}).update(s)
        try:
            g = json.loads((wdir / "gait.json").read_text())
        except (OSError, ValueError):
            g = None
        if g is not None:
            for side, s in (g.get("sides") or {}).items():
                rec["sides"].setdefault(side, {})["gait"] = {
                    "measure": g.get("measure"), "count": s.get("count"), "measured": s.get("measured"),
                    "walking_s": s.get("walking_s"), "replay_exact": g.get("replay_exact")}
        out[row.final_run] = rec
    return out


__all__ = ["RULE", "LEAGUE_STATS_FILE", "table", "outcome", "collect", "fouls_of", "break_ties", "head_to_head",
           "lots"]
