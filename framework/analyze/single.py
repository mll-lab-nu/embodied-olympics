"""The analysis of one Run (analysis.json, schema eo-analysis/1): pure functions of a load.RunData."""
from __future__ import annotations

import bisect
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from itertools import permutations

from framework.judge import review as review_diag

from . import SCHEMA, VERSION
from . import goal_attribution as goal_attr
from .load import RunData

SELF_WORDS = {"you", "self", "me", "us", "home"}
# heuristic keyword classes of a lost unit's `how` string (first match wins; checked on the lower-cased text)
LOSS_CLASSES = (
    ("own_serve_fault", "own serve fault", re.compile(r"serv\w*[ _-]?fault|not served|before the service")),
    ("own_goal", "own goal", re.compile(r"own[ _-]?goal")),
    ("no_contact", "missed / not reached", re.compile(r"\bmiss|no \w*\s?contact|bounce twice|did not (reach|touch)|"
                                                 r"not reached|whiff|landed in\b")),
    ("fall", "fall", re.compile(r"\bfall|\bfell\b|fallen|knocked down")),
    ("own_fault", "own fault (out, foul, ...)", re.compile(r"fault|foul|illegal|penalt|\bout\b|own half|volley|"
                                                       r"non-blade|\bnet\b|double|crash|disqualif|timeout|delay")),
    ("opponent_scored", "opponent scored", re.compile(r"goal|winner|scored|\bace\b|point")),
)
OTHER_CLASS = ("other", "other")
# A delay fault (not serving in time) counts as an own serve fault and is also reported as its own
# sub-count: serve faults = technique faults + delay faults
DELAY_FAULT = re.compile(r"delay|did not (toss|serve)|not .*within \d|too late|stall", re.I)
KEEP_PLAN = re.compile(r"^\W*(no change|unchanged|keep|same|continue|stay|nothing to change|as before)", re.I)
EDIT_HINT = re.compile(r"apply_patch|cat\s*>|sed\s+-i|\btee\b|write_text\(|>\s*[\w./-]+\.(py|json|toml|sh|cfg|yaml)\b"
                       r"|\"name\":\s*\"(edit|write|multiedit|notebookedit)\"", re.I)


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _r(x, n=1):
    return None if x is None else round(float(x), n)


class _Clock:
    """Epoch timestamps -> seconds since t0 / since the match start; phases of the match (prep, play, review, post)."""

    def __init__(self, rows, kicked_off=None):
        self.kicked_off = kicked_off     # False: the match never kicked off (a no-show), so no time is match time
        first = {}
        for r in rows:
            first.setdefault(r.get("ev"), r)
        hdr = first.get("header") or {}
        self.t0 = (first.get("t0") or first.get("session") or hdr).get("ts")
        self.start = (first.get("match_start") or first.get("start") or {}).get("ts")
        ends = [r for r in rows if r.get("ev") == "end"]
        self.end = ends[-1].get("ts") if ends else None
        # review windows: from a unit_over to the next run / resume (the world is paused between them)
        self.windows, opened = [], None
        for r in rows:
            ev = r.get("ev")
            if ev == "unit_over":
                opened = (r.get("ts"), r.get("unit"))
            elif ev in ("run", "resume") and opened is not None:
                if r.get("ts") is not None and opened[0] is not None:
                    self.windows.append((opened[0], r["ts"], opened[1]))
                opened = None
        if opened is not None and opened[0] is not None and (self.end is None or opened[0] < self.end):
            self.windows.append((opened[0], self.end or opened[0], opened[1]))
        self._starts = [w[0] for w in self.windows]

    def rel(self, ts):
        return None if ts is None or self.t0 is None else ts - self.t0

    def since_start(self, ts):
        return None if ts is None or self.start is None else ts - self.start

    def phase(self, ts) -> str:
        if ts is None:
            return "unknown"
        if self.start is None and self.kicked_off is False:
            return "post" if self.end is not None and ts > self.end else "prep"
        if self.start is not None and ts < self.start:
            return "prep"
        if self.end is not None and ts > self.end:
            return "post"
        i = bisect.bisect_right(self._starts, ts) - 1
        if i >= 0 and self.windows[i][0] <= ts < self.windows[i][1]:
            return "review"
        return "match"

    def paused_s(self) -> float:
        return sum(max(0.0, b - a) for a, b, _ in self.windows)


OTHER_WORDS = {"other", "them"}
# pairs of final.json fields that tie a World label to a seat: (label field, seat field); the first kicker's team
# colour and the seat that kicks first, the winning team and the winning seat (each also under sport_fields)
LABEL_HINTS = (("first_kickoff", "first"), ("winner_team", "winner"))


class _Sides:
    """Score labels -> entrant seats. A label that is a seat is that seat; a World label (a team colour or name such
    as blue / yellow) is the seat (or the opponent) that `labels` maps it to; 'you' (and the like) is the only seat of
    a one-seat Task; every other label is a non-entrant side (the opponent)."""

    def __init__(self, seats, labels=None, source=None):
        self.seats = list(seats)
        self.labels = dict(labels or {})
        self.source = source

    def canon(self, label):
        if label is None:
            return None
        s = str(label)
        if s in self.seats:
            return s
        if s in self.labels:
            return self.labels[s]
        if s.lower() in SELF_WORDS and len(self.seats) == 1:
            return self.seats[0]
        m = re.fullmatch(r"([A-Za-z]+)_?\d+", s)            # an entity of a side (A1, B2, yellow3 ...)
        if m and m.group(1) in self.seats:
            return m.group(1)
        if m and m.group(1) in self.labels:
            return self.labels[m.group(1)]
        if s.lower().startswith("opponent") or s.lower() in OTHER_WORDS:
            return "opponent"
        return s if not self.seats else ("opponent" if len(self.seats) == 1 else s)

    def entity_side(self, name):
        """The side of an entity named after a side label (A1, yellow3), else None."""
        m = re.fullmatch(r"([A-Za-z]+)_?\d+", str(name or ""))
        if m and (m.group(1) in self.seats or m.group(1) in self.labels):
            return self.canon(m.group(1))
        return None


def _world_labels(raw, seats) -> list:
    """The World's own side labels in its dict scores (team colours / names), in order of first appearance."""
    out = []
    for _, x in raw:
        sc = x.get("score")
        if not isinstance(sc, dict):
            continue
        for k in sc:
            s = str(k)
            m = re.fullmatch(r"([A-Za-z]+)_?\d+", s)
            if (s in seats or s in out or s.lower() in SELF_WORDS | OTHER_WORDS or s.lower().startswith("opponent")
                    or (m and m.group(1) in seats)):
                continue
            out.append(s)
    return out


def _sides(d: RunData, raw) -> _Sides:
    """The seats, and the map of the World's own score labels (blue / yellow, left / right, team names) to seats.
    Without a map, a one-seat Task folds every such label into the opponent, so a team colour that is the seat's
    own would count against it. The map pairs labels with seats by the final score (the World's last labelled
    score against the seat-keyed final scores), ties broken by final.json hints (first_kickoff with the first
    seat, winner_team with the winner); failing both, the labels follow the side order (seats, then the opponent),
    marked unverified."""
    seats = list(d.seats)
    base = _Sides(seats)
    labels = _world_labels(raw, seats)
    targets = seats + (["opponent"] if len(seats) == 1 else [])
    if len(labels) < 2 or len(labels) != len(targets) or len(labels) > 6:
        return base
    final = d.final or {}
    sf = final.get("sport_fields") if isinstance(final.get("sport_fields"), dict) else {}
    world_final = {}
    for _, x in raw:
        sc = x.get("score")
        if isinstance(sc, dict) and set(labels) <= {str(k) for k in sc}:
            world_final = {str(k): v for k, v in sc.items()}
    if not world_final:
        sc = sf.get("score") or final.get("score")
        world_final = {str(k): v for k, v in sc.items()} if isinstance(sc, dict) else {}
    seat_final = {}
    for src in (final.get("scores"), ((d.verdict.get("diagnostics") or {}).get("world_end") or {}).get("scores")):
        if isinstance(src, dict) and src:
            seat_final = {base.canon(k): v for k, v in src.items()}
            break
    perms = [dict(zip(labels, p)) for p in permutations(targets)]
    by_score = [m for m in perms
                if all(_num(world_final.get(lab)) is not None and world_final.get(lab) == seat_final.get(t)
                       for lab, t in m.items())]
    hints = []
    for lf, sfield in LABEL_HINTS:
        lab = final.get(lf, sf.get(lf))
        side = (final.get(sfield, sf.get(sfield)) or (final.get("cfg") or {}).get(sfield)
                or (d.header.get("cfg") or {}).get(sfield))
        if isinstance(lab, str) and lab in labels and isinstance(side, str) and side:
            c = base.canon(side)
            if c in targets:
                hints.append((lf, lab, c))
    if len(by_score) == 1:
        return _Sides(seats, by_score[0], "final score")
    hinted = [m for m in (by_score or perms) if all(m[lab] == c for _, lab, c in hints)]
    if hints and len(hinted) == 1:
        return _Sides(seats, hinted[0], ("final score + " if by_score else "") + " + ".join(h[0] for h in hints))
    return _Sides(seats, dict(zip(labels, targets)), "side order (unverified)")


def _seat_sides(d: RunData) -> dict:
    """Seat -> the side it plays for (a team match: A1, A2, A3 -> A), from the Verdict's sides (their entries), else
    final.json / the header's cfg `sides`; a seat that is its own side maps to itself."""
    out = {}
    for side, sv in (d.verdict.get("sides") or {}).items():
        for seat in (sv or {}).get("entries") or {}:
            out[seat] = side
    for src in (d.final.get("sides"), (d.final.get("cfg") or {}).get("sides"), (d.header.get("cfg") or {}).get("sides")):
        if isinstance(src, dict):
            for seat, side in src.items():
                if isinstance(side, str) and side:
                    out.setdefault(seat, side)
    return {s: out.get(s, s) for s in d.seats}


# the World's forfeit reasons (core/phases.py FORFEIT_REASONS) and what each means for the side that forfeited
FORFEIT_WORDS = {"no_show": "no-show: did not send start by the preparation deadline",
                 "ready_timeout": "did not get ready in time", "abandoned": "abandoned the match",
                 "resigned": "resigned", "clock": "ran out of its clock"}


def _kicked_off(d: RunData, rows) -> bool | None:
    """Did the match start? True with a match_start / start row, False when the World ended it before the start (a
    no-show: start_timeout, or a forfeit at step 0 with no step played), None when the record cannot tell."""
    if any(r.get("ev") in ("match_start", "start") for r in rows):
        return True
    if any(r.get("ev") == "start_timeout" for r in rows) or d.verdict.get("termination") == "no_show":
        return False
    if d.final.get("steps") == 0 and d.final.get("reason") in FORFEIT_WORDS:
        return False
    return None


def _outcome(d: RunData, side_of: dict, kicked_off) -> dict:
    """How the match was decided, from the Verdict (termination, winner, side exits) and final.json (decided_by,
    forfeiting): a forfeit names the side that forfeited, its seats and entries, why, and who wins by it."""
    v, fin = d.verdict, d.final or {}
    sides = v.get("sides") or {}
    gone = fin.get("forfeiting")
    reason = fin.get("reason") if fin.get("reason") in FORFEIT_WORDS else None
    if gone is None:
        gone = next((s for s, sv in sides.items() if isinstance(sv, dict) and sv.get("exit") in FORFEIT_WORDS), None)
        reason = (sides.get(gone) or {}).get("exit") if gone else None
    if gone is None and v.get("termination") == "no_show":
        f = next((f for f in v.get("faults") or [] if f.get("code") == "no_show"), {})
        gone, reason = f.get("side") or f.get("seat"), "no_show"
    gone = side_of.get(gone, gone) if gone else None
    seats_of = lambda side: [s for s in d.seats if side_of.get(s, s) == side]  # noqa: E731
    forfeit = None
    if gone is not None:
        forfeit = {"side": gone, "seats": seats_of(gone), "entries": sorted({d.entry(s) for s in seats_of(gone)}),
                   "reason": reason or "forfeit", "why": FORFEIT_WORDS.get(reason, "forfeited"),
                   "winner": v.get("winner"),
                   "winner_entries": sorted({d.entry(s) for s in seats_of(v.get("winner"))}) if v.get("winner") else []}
    return {"termination": v.get("termination"), "decided_by": fin.get("decided_by"), "winner": v.get("winner"),
            "kicked_off": kicked_off, "steps": fin.get("steps"), "forfeit": forfeit}


def outcome_text(o: dict | None) -> str | None:
    """One line for a forfeit: 'no-show: B (beta@v2) did not send start by the preparation deadline; A (alpha@v5)
    wins by forfeit; the match never kicked off'. None for a match decided by play."""
    f = (o or {}).get("forfeit")
    if not f:
        return None
    who = f"{f['side']} ({', '.join(f['entries'])})" if f.get("entries") else str(f["side"])
    head = f"no-show: {who} did not send start by the preparation deadline" if f["reason"] == "no_show" else \
        f"forfeit: {who} {f['why']}"
    w = f.get("winner")
    if w:
        head += f"; {w}" + (f" ({', '.join(f['winner_entries'])})" if f.get("winner_entries") else "") + " wins by forfeit"
    if o.get("kicked_off") is False:
        head += "; the match never kicked off (0 steps)"
    return head


def _dt(rows) -> float | None:
    """Seconds of world time per step, from events that carry both a step `k` and a time `t`."""
    ratios = []
    for r in rows:
        if r.get("ev") != "event":
            continue
        for x in r.get("events") or []:
            k, t = _num(x.get("k")), _num(x.get("t"))
            if k and t and k > 0:
                ratios.append(t / k)
        if len(ratios) > 50:
            break
    return statistics.median(ratios) if ratios else None


def _norm_label(how: str) -> tuple[str, str]:
    """(family, label) of a `how` string: the family is its first `word:` prefix chain of identifiers
    (serve_fault:out), the label the text with numbers and parentheses removed."""
    h = str(how or "").strip()
    parts = [p.strip() for p in h.split(":")]
    fam = []
    for p in parts[:-1] if len(parts) > 1 else []:
        if re.fullmatch(r"[A-Za-z_][\w-]*", p):
            fam.append(p)
        else:
            break
    family = ":".join(fam) if fam else re.sub(r"\(.*?\)|\d+(\.\d+)?", "", h).strip(" .;")[:60]
    label = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)|-?\d+(\.\d+)?", "#", h)).strip(" .;")[:90]
    return family or "?", label or "?"


def loss_class(how: str) -> tuple[str, str]:
    low = str(how or "").lower()
    for key, label, pat in LOSS_CLASSES:
        if pat.search(low):
            return key, label
    return OTHER_CLASS


def _orient(raw, sides: _Sides, finals) -> list | None:
    """Labels of a two-item list score: the first change with a named winner, else the verdict's final scores, else
    (first seat, opponent)."""
    lists = [x["score"] for _, x in raw if isinstance(x.get("score"), list) and len(x["score"]) == 2]
    if not lists:
        return None
    p = [0, 0]
    for _, x in raw:
        sc = x.get("score")
        if not (isinstance(sc, list) and len(sc) == 2):
            continue
        inc = [i for i in (0, 1) if _num(sc[i]) is not None and sc[i] > p[i]]
        p = list(sc)
        if len(inc) != 1 or x.get("winner") is None:
            continue
        w = sides.canon(x["winner"])
        if w in sides.seats:
            rest = [s for s in sides.seats if s != w]
            other = "opponent" if not rest else rest[0] if len(rest) == 1 else None
        elif w == "opponent" and len(sides.seats) == 1:
            other = sides.seats[0]
        else:
            continue
        if other is not None:
            return [w, other] if inc[0] == 0 else [other, w]
    if finals and len(sides.seats) == 1:
        s = sides.seats[0]
        mine, opp = _num(finals.get(s)), [v for k, v in finals.items() if k != s]
        if mine is not None and len(opp) == 1:
            if [mine, opp[0]] == list(lists[-1]):
                return [s, "opponent"]
            if [opp[0], mine] == list(lists[-1]):
                return ["opponent", s]
    return [sides.seats[0] if sides.seats else "A",
            "opponent" if len(sides.seats) == 1 else (sides.seats[1] if len(sides.seats) > 1 else "B")]


def _scan(raw, sides: _Sides, finals, dt, unit_name=None) -> list:
    labels = _orient(raw, sides, finals)
    seq, prev = [], None
    for r, x in raw:
        sc = x["score"]
        if isinstance(sc, dict):
            cur = {}
            for k, v in sc.items():
                if _num(v) is not None:
                    c = sides.canon(k)
                    cur[c] = cur.get(c, 0) + v
        elif isinstance(sc, list) and len(sc) == 2 and labels:
            cur = {labels[i]: sc[i] for i in (0, 1) if _num(sc[i]) is not None}
        else:
            continue
        base = prev or {k: 0 for k in cur}
        up = [k for k, v in cur.items() if v > base.get(k, 0)]
        prev = cur
        if not up:
            continue
        robot = x.get("robot") if x.get("robot") is not None else x.get("kicked_by")
        # an own goal: the World says so, or the scoring robot belongs to the side that conceded
        own = bool(x.get("own_goal")) or (len(up) == 1 and sides.entity_side(robot) not in (None, up[0]))
        how = x.get("how") or x.get("why") or x.get("reason")
        if not how:
            if unit_name:
                bits = [f"{unit_name} {x.get(unit_name, '')}".strip()]
            else:
                bits = ["own_goal" if own else str(x.get("ev") or x.get("kind") or x.get("type") or "score")]
            if robot is not None:
                bits.append(f"({robot})")
            how = " ".join(bits)
        k = _num(x.get("k")) if _num(x.get("k")) is not None else _num(x.get("step"))
        sim_t = _num(x.get("t")) if _num(x.get("t")) is not None else (k * dt if k is not None and dt else None)
        srv = x.get("server")
        seq.append({"ts": r.get("ts"), "scores": dict(cur), "scorer": up[0] if len(up) == 1 else up,
                    "how": str(how), "server": sides.canon(srv) if isinstance(srv, str) and srv else None,
                    "by": robot if isinstance(robot, str) else None, "own_goal": own, "k": k, "sim_t": sim_t,
                    "ev": str(x.get("ev") or x.get("type") or "goal"), "how_given": bool(x.get("how") or x.get("why")
                                                                                         or x.get("reason"))})
    return seq


def _attribute_goals(seq: list, d: RunData) -> tuple[list, dict | None]:
    """Football attribution of the goals (OWNGOAL, framework/analyze/goal_attribution.py) when the Run has goal chains
    (recorded by the world in final.json, else a replayed trace, tools/goal_trace.py): a goal whose last touch was the conceding side's is the shooter's when the ball was already
    going in (`by` the shooter, how "<goal> deflected in (shooter, off defender)"), an own goal only when that touch
    turned it in. Without a trace the referee's last touch stays (attribution "last_touch")."""
    tr = goal_attr.load(d.path)
    for u in seq:
        u["attribution"] = "last_touch"
    if tr is None:
        return seq, None
    if tr.get("rejected"):
        return seq, {"source": tr.get("from"), "rule": tr.get("rule"), "goals": 0, "matched": 0,
                     "rejected": tr["rejected"]}
    goals = tr.get("goals") or []
    used = set()
    for u in seq:
        best = None
        for i, g in enumerate(goals):
            if i in used:
                continue
            if u.get("k") is not None and g.get("k_goal") is not None:
                if int(g["k_goal"]) == int(u["k"]):
                    best = i
                    break
                continue
            if u.get("sim_t") is not None and g.get("t") is not None and abs(float(g["t"]) - u["sim_t"]) <= 0.06:
                best = i
                break
        if best is None:
            continue
        used.add(best)
        a = goals[best]["attribution"]
        u["attribution"] = "ball_path"
        u["goal"] = {"kind": a["kind"], "by": a.get("by"), "last_touch": a.get("last_touch"),
                     "deflected_by": a.get("deflected_by") or [], "why": a.get("why"),
                     "checks": [{k: c.get(k) for k in ("robot", "on_target", "why", "margin_m", "borderline")}
                                for c in a.get("checks") or []]}
        if a["kind"] == "goal" and not u.get("own_goal"):
            continue                                       # an ordinary goal: as the referee had it
        if a["kind"] == "awarded":                         # credited to no robot (the referee's award): none here
            u["by"], u["own_goal"] = None, False
            if not u.get("how_given"):
                u["how"] = f"{u.get('ev', 'goal')} (awarded)"
            continue
        u["by"], u["own_goal"] = a.get("by") or u.get("by"), bool(a.get("own_goal"))
        if u.get("how_given"):
            continue
        if a["kind"] == "own_goal":
            u["how"] = f"own_goal ({a.get('by')})"
        elif a["kind"] == "deflected":
            off = ", ".join(a.get("deflected_by") or [])
            u["how"] = f"{u.get('ev', 'goal')} deflected in ({a.get('by')}, off {off})"
        else:
            u["how"] = f"{u.get('ev', 'goal')} ({a.get('by')})"
    return seq, {"source": tr.get("from"), "rule": tr.get("rule"),
                 "goals": len(goals), "matched": len(used), "replay": tr.get("replay")}


def _score_events(d: RunData) -> list:
    """(row, event) of the World's events that carry a score."""
    return [(r, x) for r in d.rows if r.get("ev") == "event" for x in r.get("events") or []
            if isinstance(x, dict) and x.get("score") is not None]


def _final_units(d: RunData) -> list:
    """(None-row, item) of final.json lists whose items carry a score (per-point or per-end records)."""
    return [({"ts": None}, v) for val in (d.final or {}).values() if isinstance(val, list)
            for v in val if isinstance(v, dict) and isinstance(v.get("score"), (list, dict))]


def _units(d: RunData, sides: _Sides, clock: _Clock, dt) -> tuple[list, str]:
    """The scoring units in order: [{ts, scores{side: n}, scorer, how, server, by, k, sim_t}], from the World's events
    that carry a score (one unit per score change); else from a list in final.json whose items carry a score
    (per-point or per-end records), without wall times."""
    finals = ((d.verdict.get("diagnostics") or {}).get("world_end") or {}).get("scores") or {}
    raw = _score_events(d)
    seq = _scan(raw, sides, finals, dt)
    if seq:
        return seq, "episode"
    for key, val in (d.final or {}).items():
        if isinstance(val, list) and val and all(isinstance(v, dict) and isinstance(v.get("score"), (list, dict))
                                                 for v in val):
            unit = key[:-1] if key.endswith("s") else key
            seq = _scan([({"ts": None}, v) for v in val], sides, finals, dt, unit_name=unit)
            if seq:
                return seq, f"final.json:{key}"
    return [], "none"


def _score_view(seq, seat, clock: _Clock):
    """The seat's view of the units: for / against after each, who won it, leads, runs, comebacks."""
    units, f, a = [], 0, 0
    max_lead = max_def = 0
    worst = best = (0, 0)
    leader_changes, leader = 0, None
    runs, cur = [], None
    for i, u in enumerate(seq, 1):
        sc = u["scores"]
        f = sc.get(seat, 0)
        a = sum(v for k, v in sc.items() if k != seat)
        won = (u["scorer"] == seat) if isinstance(u["scorer"], str) else seat in u["scorer"]
        units.append({"i": i, "ts": u["ts"], "t": _r(clock.rel(u["ts"])), "t_match": _r(clock.since_start(u["ts"])),
                      "sim_t": _r(u["sim_t"]), "for": f, "against": a, "won": won, "how": u["how"],
                      "server": u.get("server"), "by": u.get("by"), "own_goal": bool(u.get("own_goal")),
                      **({"goal": u["goal"]} if u.get("goal") else {})})
        if f - a > max_lead:
            max_lead, best = f - a, (f, a)
        if a - f > max_def:
            max_def, worst = a - f, (f, a)
        lead = "self" if f > a else "other" if a > f else None
        if lead and leader and lead != leader:
            leader_changes += 1
        if lead:
            leader = lead
        side = "self" if won else "other"
        if cur and cur["side"] == side:
            cur["n"] += 1
            cur["to"] = (f, a)
            cur["last_i"] = i
        else:
            if cur:
                runs.append(cur)
            prev = units[-2] if len(units) > 1 else {"for": 0, "against": 0}
            cur = {"side": side, "n": 1, "from": (prev["for"], prev["against"]), "to": (f, a), "first_i": i,
                   "last_i": i}
    if cur:
        runs.append(cur)
    # the unit after which the final leader never again trailed or drew
    decided_at = None
    if units and units[-1]["for"] != units[-1]["against"]:
        win_self = units[-1]["for"] > units[-1]["against"]
        for u in reversed(units):
            ahead = u["for"] > u["against"] if win_self else u["against"] > u["for"]
            if not ahead:
                break
            decided_at = u["i"]
    return {"units": units, "for": f, "against": a, "max_lead": max_lead, "lead_at": list(best),
            "max_deficit": max_def, "deficit_at": list(worst), "lead_changes": leader_changes,
            "runs": [{"side": r["side"], "n": r["n"], "from": list(r["from"]), "to": list(r["to"]),
                      "first_unit": r["first_i"], "last_unit": r["last_i"]} for r in runs],
            "longest_run": {s: max((r["n"] for r in runs if r["side"] == s), default=0) for s in ("self", "other")},
            "decided_at_unit": decided_at}


def _result(d: RunData, seat, view, side=None, outcome=None) -> str:
    side = side or seat
    f = (outcome or {}).get("forfeit")
    if f and f.get("winner") is not None:
        return "won" if f["winner"] == side else "lost"
    sides = d.verdict.get("sides") or {}
    me = sides.get(seat) or sides.get(side) or {}
    ranks = [x.get("rank") for x in sides.values() if isinstance(x, dict) and x.get("rank") is not None]
    if me.get("rank") is not None and ranks:
        if len(ranks) > 2:
            return f"rank {me['rank']}/{len(ranks)}"
        if all(r == me["rank"] for r in ranks):
            return "draw"
        return "won" if me["rank"] == min(ranks) else "lost"
    w = d.verdict.get("winner")
    if w is not None:
        return "won" if w in (seat, side) else "lost"
    if view and view["units"]:
        return "won" if view["for"] > view["against"] else "lost" if view["for"] < view["against"] else "draw"
    return "unknown"


def _deploys(d: RunData, seat, clock: _Clock, dt, seq_view):
    rows = [r for r in d.rows if r.get("ev") == "deploy" and r.get("seat") == seat]
    src = "episode"
    if not rows:
        rows = [x for x in (d.final.get("deploys") or []) if isinstance(x, dict) and x.get("seat") == seat]
        src = "final.json"
    units = seq_view["units"] if seq_view else []
    unit_ts = [(u, u["ts"]) for u in units if u.get("ts") is not None]
    seen, out = set(), []
    for i, r in enumerate(rows):
        ts = r.get("ts")
        nxt = rows[i + 1].get("ts") if i + 1 < len(rows) else None
        before = [u for u, t in unit_ts if ts is not None and t <= ts]
        during = [u for u, t in unit_ts if ts is not None and t > ts and (nxt is None or t <= nxt)]
        sha = r.get("program_sha")
        k = _num(r.get("first_k"))
        out.append({"n": r.get("n", i + 1), "sha": sha, "new": sha not in seen, "ts": ts, "t": _r(clock.rel(ts)),
                    "t_match": _r(clock.since_start(ts)), "sim_t": _r(k * dt) if k is not None and dt else None,
                    "phase": clock.phase(ts) if ts is not None else ("prep" if k == 0 else "unknown"),
                    "actor": r.get("actor"), "source": r.get("source"), "files": r.get("program_files"),
                    "score_at": ([before[-1]["for"], before[-1]["against"]] if before else [0, 0]) if unit_ts else None,
                    "won_while_live": sum(1 for u in during if u["won"]),
                    "lost_while_live": sum(1 for u in during if not u["won"])})
        seen.add(sha)
    phases = Counter(x["phase"] for x in out)
    in_match = [x for x in out if x["phase"] in ("match", "review")]
    # a switch: a deploy during the match whose program differs from the one live before it
    switches = [x for i, x in enumerate(out) if i > 0 and x["phase"] in ("match", "review")
                and x["sha"] != out[i - 1]["sha"]]
    for x in out:
        x["switch"] = x in switches
    first = next((x["t"] for x in out if x["t"] is not None), None)
    match_len = (clock.end - clock.start) if clock.end and clock.start else None
    ends = [_num(x.get("t")) for r in d.rows if r.get("ev") == "event" for x in r.get("events") or []
            if isinstance(x, dict) and _num(x.get("t")) is not None]
    sim_end = max(ends) if ends and dt else None
    early = sum(1 for x in in_match if _early(x, sim_end, match_len))
    return {"source": src, "deploys": out, "count": len(out), "versions": len({x["sha"] for x in out}),
            "by_phase": dict(phases), "in_match": len(in_match),
            "versions_in_match": len({x["sha"] for x in in_match} - {x["sha"] for x in out if x["phase"] == "prep"}),
            "switches_in_match": len(switches),
            "switches_while_trailing": sum(1 for x in switches if x["score_at"] and x["score_at"][0] < x["score_at"][1]),
            "quarter_clock": "sim" if sim_end else "wall",
            "switches_in_first_quarter": sum(1 for x in switches if _early(x, sim_end, match_len)),
            "first_deploy_s": first, "in_first_quarter": early, "match_wall_s": _r(match_len),
            "sim_end_s": sim_end,
            "score_at_last_switch": switches[-1]["score_at"] if switches else None,
            "after_last_switch": ([sum(1 for u, t in unit_ts if t > switches[-1]["ts"] and u["won"]),
                                   sum(1 for u, t in unit_ts if t > switches[-1]["ts"] and not u["won"])]
                                  if switches and switches[-1]["ts"] is not None and unit_ts else None)}


def _controllers(d: RunData, seat, clock: _Clock) -> dict | None:
    """The seat's controller snapshots (<run>/controllers/<seat>/index.jsonl, framework/ckpt), when the Run has them:
    a controller version is its program files + the config / data files it reads + its weights, so a match where the
    agent only edits a file its program reads (a plan, a gains table) changes versions the deploy rows do not see."""
    f = Path(d.path) / "controllers" / seat / "index.jsonl"
    if not f.is_file():
        return None
    rows = []
    for line in f.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    if not rows:
        return None
    live = [r for r in rows if clock.phase(r.get("t")) in ("match", "review")]

    def n(rs, k):
        return sum(1 for r in rs if (r.get("changed") or {}).get(k))
    key = lambda r: r.get("controller_sha") or r.get("digest")  # noqa: E731
    return {"snapshots": len(rows), "versions": len({key(r) for r in rows}),
            "versions_in_match": len({key(r) for r in live} - {key(r) for r in rows if r not in live}),
            "program_changes": n(rows, "program"), "config_changes": n(rows, "config"),
            "weights_changes": n(rows, "weights"),
            "in_match": {"program": n(live, "program"), "config": n(live, "config"), "weights": n(live, "weights"),
                         "config_only": sum(1 for r in live if (r.get("changed") or {}).get("config")
                                            and not (r.get("changed") or {}).get("program"))}}


def _post_match(d: RunData, seat) -> dict | None:
    """The post-match step's record of the seat (<run>/controllers/postmatch.json, framework/ckpt/postmatch.py): never
    scored. None when the Run has none."""
    rec = ((_read_json(Path(d.path) / "controllers" / "postmatch.json") or {}).get("seats") or {}).get(seat)
    if not isinstance(rec, dict):
        return None
    fb = rec.get("fallback") or {}
    return {"submitted": rec.get("submitted"), "written": (rec.get("controller_toml") or {}).get("written"),
            "playable": rec.get("playable"), "reason": rec.get("reason"), "harness_at_end": rec.get("harness_at_end"), "asked": rec.get("asked"),
            "fallback": bool(fb.get("used")), "fallback_playable": fb.get("playable"),
            "fallback_reason": fb.get("reason"), "usage_after_end": rec.get("usage_after_end")}


def _read_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def _early(x, sim_end, match_len) -> bool:
    """In the first quarter of the match: by world time when the World records it, else by wall time."""
    if sim_end and x.get("sim_t") is not None:
        return x["sim_t"] <= sim_end / 4
    return bool(match_len and x.get("t_match") is not None and x["t_match"] <= match_len / 4)


def _prep(d: RunData, seat, clock: _Clock, deploys) -> dict:
    calls = [c for c in d.calls.get(seat) or [] if c.get("model_call", True)]
    resp = (d.harness.get(seat) or {}).get("responses") or {}
    by_phase = Counter()
    out_tok = Counter()
    in_tok = Counter()
    joined = Counter()
    for c in calls:
        ph = clock.phase(c.get("t0"))
        by_phase[ph] += 1
        out_tok[ph] += int(c.get("output_tokens") or 0)
        u = resp.get(c.get("response_id"))
        if u:
            in_tok[ph] += u["in"]
            joined[ph] += 1
    u = d.usage.get(seat) or {}
    prep_s = (clock.start - clock.t0) if clock.start and clock.t0 else None
    if prep_s is None and clock.kicked_off is False and clock.end and clock.t0:
        # never kicked off: the seat's own preparation ends at its first ready (start), else at the World's end
        rd = [r.get("ts") for r in d.rows if r.get("ev") == "ready" and r.get("seat") == seat
              and r.get("unit") in (0, None) and r.get("ts") is not None]
        prep_s = (min(rd) if rd else clock.end) - clock.t0
    limit = ((d.taskspec.get("timing") or {}).get("prepare_s"))
    ci = (d.fixture.get("carry_in") or {}).get(seat)
    carry = None
    if isinstance(ci, dict):
        carry = {"position": ci.get("position"), "of": ci.get("of"), "from_run": ci.get("from_run"),
                 "snapshot": "empty" if ci.get("snapshot") in (None, "empty") else "carried"}
    h = d.harness.get(seat) or {}
    limits = [x["utilization"] for x in h.get("limits") or [] if _num(x.get("utilization")) is not None]
    used_pct = None
    for k, v in u.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if "primary-used-percent" in kk:
                    used_pct = vv
    return {"prep_s": _r(prep_s), "prepare_limit_s": limit,
            "prep_share": _r(prep_s / limit, 3) if prep_s is not None and limit else None,
            "calls_by_phase": dict(by_phase), "output_tokens_by_phase": dict(out_tok),
            "input_tokens_by_phase": dict(in_tok) if in_tok else None,
            "input_join": {"joined": sum(joined.values()), "calls": len(calls)},
            "calls": int(u.get("model_calls_completed") or len(calls)),
            "failed_calls": int(u.get("failed_model_calls") or 0),
            "input_tokens": u.get("input_tokens"), "cached_input_tokens": u.get("cached_input_tokens"),
            "output_tokens": u.get("output_tokens"),
            "first_deploy_s": deploys["first_deploy_s"],
            "carry_in": carry, "resume": h.get("resume"), "compactions": h.get("compactions", 0),
            "rate_limit": {"first": limits[0], "last": limits[-1]} if limits else None,
            "subscription_used_percent": used_pct}


def _reviews(d: RunData, seat, clock: _Clock, deploys) -> dict:
    proto = d.header.get("protocol") or d.taskspec.get("protocol")
    diag = review_diag.diagnose(d.rows, d.seats, proto)
    mine = diag["by_seat"].get(seat) or {}
    refused = sum(1 for r in d.rows if r.get("ev") == "ready_refused" and r.get("seat") == seat)
    if proto == "turn":
        items = [r for r in d.rows if r.get("ev") == "review" and r.get("seat") == seat]
        unit_key = "after_action"
    else:
        items = [r for r in d.rows if r.get("ev") == "ready" and r.get("seat") == seat and (r.get("unit") or 0) >= 1]
        unit_key = "unit"
    unit_end = {r.get("unit"): r.get("ts") for r in d.rows if r.get("ev") == "unit_over"}
    deps = [r for r in d.rows if r.get("ev") == "deploy" and r.get("seat") == seat]
    calls = [c for c in d.calls.get(seat) or [] if c.get("model_call", True)]
    wakes = list(d.wakes.get(seat) or [])
    out = []
    plans = Counter()
    for j, r in enumerate(items):
        ts = r.get("ts")
        u = r.get(unit_key)
        # the window in which a PLAN would show: until the end of the next unit (turn-based: the next review)
        if proto == "turn":
            until = items[j + 1].get("ts") if j + 1 < len(items) else clock.end
        else:
            until = unit_end.get((u or 0) + 1) or clock.end
        live = [x for x in deps if ts is not None and x.get("ts") is not None and x["ts"] <= ts]
        live_sha = live[-1].get("program_sha") if live else None
        changed = [x for x in deps if ts is not None and x.get("ts") is not None and ts < x["ts"] <= (until or ts)
                   and x.get("program_sha") != live_sha]
        edited = any(EDIT_HINT.search(json.dumps(c.get("tool_calls") or [])) for c in calls
                     if ts is not None and c.get("t0") is not None and ts <= c["t0"] <= (until or ts))
        plan = str(r.get("plan") or "")
        if changed:
            follow = "changed_program"
        elif edited:
            follow = "edited_files"
        elif KEEP_PLAN.search(plan) and r.get("source") != "program":
            follow = "kept_as_planned"
        else:
            follow = "no_change"
        plans[review_diag.normalize(plan)] += 1
        how = "woken" if any(ts is not None and w.get("start") is not None and w["start"] <= ts
                             <= float(w.get("end") or w["start"]) + 5 for w in wakes) else "in_session"
        out.append({"unit": u, "t": _r(clock.rel(ts)), "source": r.get("source"),
                    "why": str(r.get("why") or "")[:300], "plan": plan[:300], "follow": follow, "how": how})
    srcs = Counter(str(x["source"]) for x in out)
    follow = Counter(x["follow"] for x in out)
    return {"protocol": proto, "due": mine.get("due", 0), "submitted": mine.get("submitted", 0),
            "missing": mine.get("missing", 0), "empty": mine.get("empty", 0), "template": mine.get("template", 0),
            "template_seat": mine.get("template_seat"), "refused": refused, "sources": dict(srcs),
            "distinct_plans": len([p for p in plans if p]), "follow": dict(follow),
            "rule": (d.taskspec.get("review") or {}).get("submitter"),
            "by_how": {"in_session": sum(1 for x in out if x["how"] == "in_session"),
                       "woken": sum(1 for x in out if x["how"] == "woken"), "missed": mine.get("missing", 0)},
            "wakes": _wake_summary(d, seat, wakes), "items": out}


def _wake_summary(d: RunData, seat, wakes: list) -> dict:
    """The seat's re-wakes (players/harnesses/wake.py): how many and why, how each ended, model calls and tokens per
    wake (the wake's own usage line when it has one, else the harness's timestamped responses inside the wake)."""
    stamped = d.stamped.get(seat) or []
    per = []
    for w in wakes:
        a, b = w.get("start"), w.get("end")
        tok, u = None, w.get("usage") if isinstance(w.get("usage"), dict) else None
        if u:
            cached = int(u.get("cached_input_tokens") or u.get("cache_read_input_tokens") or 0)
            tin = int(u.get("input_tokens") or 0) + (int(u.get("cache_read_input_tokens") or 0)
                                                    + int(u.get("cache_creation_input_tokens") or 0))
            tok = {"in": tin, "cached": cached, "out": int(u.get("output_tokens") or 0), "source": "harness"}
        elif a is not None and b is not None:
            rs = [x for x in stamped if a - 1 <= x[0] <= b + 1]
            if rs:
                tok = {"in": sum(x[1] for x in rs), "cached": sum(x[2] for x in rs), "out": sum(x[3] for x in rs)}
        per.append({"n": w.get("n"), "why": w.get("why"), "s": _r((b - a) if a is not None and b is not None
                                                                  else None),
                    "calls": w.get("calls"), "stopped": w.get("stopped"), "review_sent": w.get("review_sent"),
                    "tokens": tok, **({"reason": w["reason"]} if w.get("reason") else {})})
    return {"count": len(wakes), "review": sum(1 for w in wakes if w.get("why") == "review"),
            "full_time": sum(1 for w in wakes if w.get("why") == "full_time"),
            "prepare": sum(1 for w in wakes if w.get("why") == "prepare"),   # after a session end in the preparation
            "review_sent": sum(1 for w in wakes if w.get("review_sent")), "per_wake": per}


def _losses(view) -> dict:
    lost = [u for u in view["units"] if not u["won"]] if view else []
    fam, lab, cls = Counter(), Counter(), Counter()
    names, cls_fam = {}, {}
    delay = 0
    for u in lost:
        f, l2 = _norm_label(u["how"])
        k, z = loss_class(u["how"])
        fam[f] += 1
        lab[l2] += 1
        cls[k] += 1
        names[k] = z
        cls_fam.setdefault(k, Counter())[f] += 1
        if k == "own_serve_fault" and DELAY_FAULT.search(u["how"]):
            delay += 1
    won = [u for u in view["units"] if u["won"]] if view else []
    wfam = Counter(_norm_label(u["how"])[0] for u in won)
    return {"lost": len(lost), "by_class": [{"class": k, "label": names[k], "n": n,
                                             "families": [{"family": f, "n": m} for f, m in cls_fam[k].most_common(3)],
                                             **({"technique": n - delay, "delay": delay}
                                                if k == "own_serve_fault" else {})}
                                            for k, n in cls.most_common()],
            "by_family": [{"family": k, "n": n} for k, n in fam.most_common()],
            "by_label": [{"label": k, "n": n} for k, n in lab.most_common(8)],
            "scorers": {"self": dict(Counter(_scorer(u) for u in won if u.get("by")).most_common(6)),
                        "other": dict(Counter(_scorer(u) for u in lost if u.get("by")).most_common(6))},
            "won": len(won), "won_by_family": [{"family": k, "n": n} for k, n in wfam.most_common(6)],
            "lost_seq": [loss_class(u["how"])[0] for u in lost]}


def _scorer(u) -> str:
    return f"{u['by']} (own goal)" if u.get("own_goal") else u["by"]


def _owner(x, sides: _Sides, seat, side_of=None):
    side_of = side_of or {}
    mine = side_of.get(seat, seat)
    for key in ("seat", "at_fault", "loser", "robot", "team", "car", "player", "side"):
        v = x.get(key)
        if isinstance(v, str) and v:
            c = sides.canon(v)
            if c == seat:
                return "self"
            if mine != seat:                    # a team match: the seat's own side, a teammate or its robot
                m = re.fullmatch(r"([A-Za-z]+)_?\d+", str(c))
                if c == mine or side_of.get(c) == mine or (m and m.group(1) == mine):
                    return "self"
            return "other"
    return None


def _incidents(d: RunData, seat, sides: _Sides, side_of=None) -> list:
    c = {}
    for r in d.rows:
        if r.get("ev") != "event":
            continue
        for x in r.get("events") or []:
            if not isinstance(x, dict) or x.get("score") is not None:
                continue
            name = x.get("ev") or x.get("kind") or x.get("type")
            who = _owner(x, sides, seat, side_of)
            if not name or who is None:
                continue
            c.setdefault(name, Counter())[who] += 1
    rows = [{"ev": k, "self": v.get("self", 0), "other": v.get("other", 0)} for k, v in c.items()]
    rows.sort(key=lambda x: -(x["self"] + x["other"]))
    return rows[:10]


def _platform(d: RunData, clock: _Clock) -> dict:
    v = d.verdict
    dg = v.get("diagnostics") or {}
    integ = dg.get("integrity") or {}
    tol = ((d.taskspec.get("integrity") or {}).get("tolerance")) or {}
    readings = []
    for k in ("world_lag_max_s", "world_lag_p99_s", "late_step_p99_s", "plan_miss_fraction", "render_miss_fraction"):
        if _num(integ.get(k)) is not None:
            lim = _num(tol.get(k))
            readings.append({"reading": k, "value": integ[k], "tolerance": lim,
                             "over": bool(lim is not None and integ[k] > lim)})
    api = {}
    for s, m in (dg.get("model_api") or {}).items():
        un = m.get("union") or {}
        api[s] = {"calls": m.get("calls"), "errors": un.get("errors"), "transient": un.get("transient"),
                  "unrecovered": un.get("unrecovered"), "wait_s": un.get("wait_s"), "failure": un.get("failure"),
                  "reason": un.get("reason"), "after_match_end": sum((m.get("after_match_end") or {}).values()),
                  "threshold_s": _num(tol.get("provider_outage_max_s"))}
    exits = {}
    tl = d.run.get("timeline") or {}
    for s, ses in (d.run.get("sessions") or {}).items():
        ex = (ses or {}).get("harness_exits") or []
        # the match's end: the world's own `end` row (the backend's timeline.match_end is when it noticed the end,
        # minutes later on a remote backend); the timeline only when the episode has none
        end = clock.end if clock.end is not None else (_iso(tl["match_end"]) if tl.get("match_end") else None)
        if ex and ex[-1].get("at") and end is not None:
            first = _world_exit(d, s)
            exits[s] = {"at": ex[-1]["at"], "code": ex[-1].get("code"),
                        "vs_match_end_s": _r((first if first is not None else _iso(ex[-1]["at"])) - end)}
    return {"valid": v.get("valid"), "termination": v.get("termination"), "winner": v.get("winner"),
            "sessions": {s: _sessions(d.exits.get(s) or [], clock) for s in sorted(d.exits) if d.exits.get(s)},
            "faults": [f"{f.get('class')}:{f.get('code')}" for f in v.get("faults") or []],
            "rerun": v.get("rerun"), "state": d.run.get("state"), "outcome": d.run.get("outcome"),
            "attempts": d.attempts, "voids_before": sum(1 for a in d.attempts if a.get("before") and
                                                        a.get("valid") is False),
            "integrity": readings, "late_acts": integ.get("late_acts"),
            "late_observations": integ.get("late_observations"), "model_api": api, "harness_exits": exits,
            "crash_artifacts": [{k: c.get(k) for k in ("seat", "path", "bytes", "kind")} for c in d.crashes],
            "video": _video(d),
            "paused_in_reviews_s": _r(clock.paused_s()),
            "match_wall_s": _r((clock.end - clock.start) if clock.end and clock.start else None)}


def _sessions(exits: list, clock: _Clock) -> dict:
    """The seat's harness session ends as its adapter noted them (harness_exits.jsonl, players/harnesses/
    seat_session.py): how many, how many in the preparation, how many before its start, how many woke the seat
    again; the provider's content / safety block notices with their time since t0 (s; None where the harness keeps no
    step times)."""
    blocks = [b for e in exits for b in (e.get("provider_blocks") or []) if isinstance(b, dict)]
    return {"ended": len(exits), "abnormal": sum(1 for e in exits if e.get("end") == "abnormal"),
            "in_prepare": sum(1 for e in exits if e.get("phase") == "prepare"),
            "before_start": sum(1 for e in exits if e.get("phase") == "prepare" and e.get("started") is False),
            "woken": sum(1 for e in exits if e.get("woken")),
            "provider_blocks": len(blocks),
            "block_t_s": [_r(clock.rel(b["at"])) if isinstance(b.get("at"), (int, float)) else None for b in blocks]}


def _video(d: RunData) -> dict | None:
    """The Run's video record (platform/video.json, framework/run/video.py): a video, or none with the render job."""
    v = _read_json(Path(d.path) / "platform" / "video.json")
    if not isinstance(v, dict):
        return None
    return {"video": v.get("video"), "reason": v.get("reason"), "complete": v.get("complete"),
            "render_job": bool(v.get("render_job")), "why": v.get("why")}


def _world_exit(d: RunData, seat) -> float | None:
    """The epoch of the seat's first harness exit: the earliest of the world's `harness_exit` rows, the adapter's own
    exit notes (harness_exits.jsonl) and the first re-wake's start (a re-woken seat's driver reports one exit, at the
    end)."""
    rows = [r.get("ts") for r in d.rows if r.get("ev") == "harness_exit" and r.get("seat") == seat
            and r.get("ts") is not None]
    noted = [float(x["at"]) for x in d.exits.get(seat) or [] if isinstance(x.get("at"), (int, float))]
    wk = [w.get("start") for w in d.wakes.get(seat) or [] if w.get("start") is not None]
    cands = ([min(rows)] if rows else []) + ([min(noted)] if noted else []) + ([min(wk)] if wk else [])
    return min(cands) if cands else None


def _iso(s: str) -> float:
    from datetime import datetime  # noqa: PLC0415
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()


def _score_name(d: RunData) -> dict | None:
    """The sport's name for the final score and what goes beside it per seat (e.g. a time trial's "course progress"
    with its finished flights beside it; sports/<sport>/series_stats.py score_label), None without one."""
    from framework.run import series_feed  # noqa: PLC0415
    sides = series_feed.side_map(d.header.get("cfg") or {})
    by = {s: series_feed.score_label(d.header.get("sport"), d.final, sides.get(s, s)) for s in d.seats}
    first = next((v for v in by.values() if v), None)
    if not first:
        return None
    return {"label": first.get("label"), "beside": {s: v["beside"] for s, v in by.items() if v and v.get("beside")}}


def analyze(d: RunData) -> dict:
    from .findings import findings  # noqa: PLC0415
    kicked_off = _kicked_off(d, d.rows)
    clock = _Clock(d.rows, kicked_off)
    side_of = _seat_sides(d)
    outcome = _outcome(d, side_of, kicked_off)
    sides = _sides(d, _score_events(d) or _final_units(d))
    dt = _dt(d.rows)
    seq, score_src = _units(d, sides, clock, dt)
    seq, goal_attribution = _attribute_goals(seq, d)
    finals = ((d.verdict.get("diagnostics") or {}).get("world_end") or {}).get("scores") or d.final.get("scores")
    seats = {}
    labels = {k for u in seq for k in u["scores"]}
    for s in d.seats:
        # the score is kept per side: a team seat (A1) reads its side's (A) score unless the World scores seats
        key = s if s in labels or side_of.get(s, s) not in labels else side_of[s]
        view = _score_view(seq, key, clock) if seq and len(labels) <= 2 else None
        dep = _deploys(d, s, clock, dt, view)
        dep["controllers"] = _controllers(d, s, clock)
        dep["post_match"] = _post_match(d, s)
        f = outcome.get("forfeit") or {}
        seats[s] = {"entry": d.entry(s), "side": side_of.get(s, s),
                    "forfeit": ("won" if f.get("winner") == side_of.get(s, s) else
                                "forfeited" if f.get("side") == side_of.get(s, s) else None) if f else None,
                    "result": _result(d, s, view, side_of.get(s, s), outcome), "score": view,
                    "programs": dep, "prep": _prep(d, s, clock, dep), "reviews": _reviews(d, s, clock, dep),
                    "losses": _losses(view) if view else None, "incidents": _incidents(d, s, sides, side_of),
                    "outputs": {"files": len(d.outputs.get(s) or []),
                                "bytes": sum(f["bytes"] for f in d.outputs.get(s) or [])}}
    task = (d.fixture.get("task") or {})
    out = {"schema": SCHEMA, "analyzer": VERSION, "run_id": d.run.get("run_id"), "run_dir": str(d.path),
           "task": task.get("key"), "taskspec": (d.header.get("taskspec") or {}).get("id"),
           "sport": d.header.get("sport"), "track": (d.header.get("cfg") or {}).get("track"),
           "protocol": d.header.get("protocol"),
           "seed": (d.fixture.get("seed") or {}).get("value", (d.fixture.get("seed") or {}).get("ref")),
           "continuity": d.fixture.get("continuity"), "label": (d.fixture.get("labels") or {}).get("tag"),
           "started": (d.run.get("timeline") or {}).get("match_start"),
           "final_scores": finals, "ranking": d.verdict.get("ranking"), "score_source": score_src, "sim_dt_s": dt,
           "outcome": outcome, "outcome_text": outcome_text(outcome),
           "sides": {side: {"seats": [s for s in d.seats if side_of.get(s, s) == side],
                            "entries": [d.entry(s) for s in d.seats if side_of.get(s, s) == side]}
                     for side in dict.fromkeys(side_of.get(s, s) for s in d.seats)},
           "score_name": _score_name(d),
           "goal_attribution": goal_attribution,
           "score_labels": {"map": sides.labels, "source": sides.source} if sides.labels else None,
           "seats": seats, "platform": _platform(d, clock),
           "heuristics": ["loss classes: keyword classes of the World's `how` strings (LOSS_CLASSES)",
                          "review follow-up: a deploy with a different program within the next unit, else an agent "
                          "tool call that writes files in that window, else a PLAN that says keep",
                          "list scores are oriented by the first named winner, else by the verdict's final scores",
                          "World score labels (team colours) map to seats by the final score, ties by final.json "
                          "first_kickoff / winner_team, else by side order",
                          "goals (with the world's goal chains or a replayed goal trace): credited by the ball's path "
                          "(framework/analyze/goal_attribution.py): an on-target shot that the conceding side touched "
                          "on its way in is the shooter's goal (deflected in), an own goal only when that touch "
                          "turned the ball in; without a trace the referee's last touch"]}
    out["findings"] = findings(out)
    return out
