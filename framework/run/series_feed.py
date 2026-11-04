"""The previous-match feed of a persistent series (PERSISTFEED, Chi 11-02): from its second match on, every seat of a
persistent line gets its previous match's statistics and recording, as information (never advice):

    /app/series/prev/stats.json       eo-series-prev/1: the result, the score timeline (each scoring unit: who, how,
                                      when), the public events of both sides per robot (falls, get-up attempts and
                                      successes, removals and their durations, fouls, cards, ... whatever the world
                                      recorded), the sport's own extra statistics (an optional hook), and of this seat
                                      only: its program versions and restarts, its reviews, its acts (the world's
                                      counts) and its refused acts by reason, its model usage. Nothing of the opponent's seat beyond what the world showed (no program,
                                      file, review, setting or usage of theirs).
    /app/series/prev/stats.md         the same, short, for reading (the sport's statistics as bullets and tables)
    /app/series/prev/replay.jsonl.gz  the recording (eo-series-replay/1, core/replayworld.py): the match's episode
                                      reduced to the rows a replay reads, the header naming the world seed the match
                                      played (never the hidden seed or its salt) and the seat this seat played. `game
                                      replay open` loads it into a replay world of the development world's service;
                                      where the task gives the practice sandbox, `ro_practice.replay()` plays it back
                                      in the seat's own process.

Which match is the previous one: the fixture's carry_in names, per seat, its line and the Run whose carry-out it
carries (from_run); the seat it played there is the seat of the same line in that Run's fixture (a seat may change
sides between matches), else the seat the snapshot's store record names. A seat at position 1, or without a from_run, gets no feed. The feed is the platform's: it is written outside
the carried paths (/app/output, $HOME) and never counts against the carried-state cap, and it is rebuilt from the
previous Run's sealed files for every match (nothing the seat changes there carries over).

Seeds: a hidden seed's world seed is a keyed hash of the seed and its salt (core/seeds.py world_seed), so telling it
reveals neither; a persistent line never plays a seed twice (framework/competition/persistent.py), so the previous
match's world seed tells nothing about a coming match. The runner resolves the previous fixture's hidden seed on its
own host (tools/seeds.py resolve) only to write that world seed.

The sport's extra statistics: sports/<sport>/series_stats.py, if present, defines series_stats(ctx) -> dict (JSON),
called with {"events": [every world event row's events, with k and t], "sides": {seat: side}, "you": seat,
"you_side": side, "header": the episode header's cfg, "dt", "final": the world's final.json, "goal_attribution": the
goals credited by the ball's path (goal_attribution(); None without the Run's goal chains)}; it returns public facts
only (what both sides saw: never a seat's reviews, deploys or usage, which final.json also holds). A failing hook is
recorded as its error and never stops the feed. The world's own public summary, final.json `sport_fields`, is copied
as it is (up to 256 KiB).
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import canon

SCHEMA = "eo-series-prev/1"
REPLAY_FORMAT = "eo-series-replay/1"
SEAT_DIR = "/app/series/prev"          # where the backends put a seat's feed
REPLAYED = ("header", "cmd", "resume", "forfeit", "retire", "end")
STRIP = ("ts", "wall", "src", "trust")
QUIET_EVENTS = {"released", "set", "playing", "ball_free"}     # restarts of play: kept in the timeline, not counted per robot
WORLD_SEED_SCHEME = "ro-world-seed/1"     # = core/seeds.py WORLD (the framework does not import core)
WORLD_BITS = 62
REPO = Path(__file__).resolve().parents[2]
SPORT_FIELDS_MAX = 256 << 10
MD_SPORT_MAX = 8000                    # stats.md: the sport statistics part (the rest: stats.json)


def world_seed(sport: str, seed: int, salt: str = "") -> int:
    """= core/seeds.py world_seed (tested against it): the seed the world of a hidden-seed match plays."""
    if not salt:
        return int(seed)
    h = hashlib.sha256(f"{WORLD_SEED_SCHEME}|{sport}|{int(seed)}|{salt}".encode()).digest()
    return (1 << WORLD_BITS) | (int.from_bytes(h[:8], "big") >> (64 - WORLD_BITS))


# ---------------------------------------------------------------------------------------------- which previous match
def previous(fixture: dict, store, runs_dir: Path) -> dict:
    """{seat: {"run_dir", "run_id", "seat" (the seat it played then), "position" (of the previous match)}} for every
    seat of a persistent fixture that carries a snapshot from an earlier Run whose directory is here."""
    out = {}
    if fixture.get("continuity") != "persistent":
        return out
    for s, c in (fixture.get("carry_in") or {}).items():
        if not isinstance(c, dict) or not c.get("from_run") or c.get("snapshot") in (None, "empty"):
            continue
        rd = Path(runs_dir) / c["from_run"]
        if not (rd / "world").is_dir():
            continue
        prev_seat = None
        prev_fx = canon.read_json(rd / "fixture.json") or {}
        for ps, pc in (prev_fx.get("carry_in") or {}).items():     # the seat of the same line then (exact)
            if isinstance(pc, dict) and c.get("line") and pc.get("line") == c.get("line"):
                prev_seat = ps
        if prev_seat is None:               # else the seat that produced the snapshot (identical states of two seats
            try:                            # give one snapshot: then this seat's own name if it is among them)
                meta = store.meta(c["snapshot"]) or {}
            except ValueError:
                meta = {}
            cands = [p["seat"] for p in meta.get("produced_by") or []
                     if p.get("run_id") == c["from_run"] and p.get("seat")]
            prev_seat = s if (s in cands or len(set(cands)) != 1) else cands[0]
        pos = c.get("position")
        out[s] = {"run_dir": rd, "run_id": c["from_run"], "seat": prev_seat,
                  "position": (int(pos) - 1) if isinstance(pos, int) and pos > 1 else None}
    return out


def _episode_path(run_dir: Path) -> Path | None:
    for name in ("episode.jsonl", "episode.jsonl.gz"):
        p = Path(run_dir) / "world" / name
        if p.is_file():
            return p
    return None


def _lines(p: Path):
    with (gzip.open(p, "rt") if p.suffix == ".gz" else open(p)) as f:
        for line in f:
            if line.strip():
                yield line


def resolve_world_seed(run_dir: Path, head: dict) -> int | None:
    """The world seed of a hidden-seed episode: its fixture's hidden seed resolved on this host (tools/seeds.py
    resolve), then the keyed hash; None when it cannot be resolved here."""
    hid = head.get("seed_hidden") or {}
    fx = canon.read_json(Path(run_dir) / "fixture.json") or {}
    seed = fx.get("seed") or {}
    if seed.get("kind") == "dev":
        return int(seed["value"])
    ref = seed.get("ref")
    task = (fx.get("task") or {}).get("key")
    if not ref or not task:
        return None
    from . import tasks  # noqa: PLC0415
    try:
        cell, idx, level = tasks.parse_hidden_ref(ref)
        tv = tasks.resolve(task)
    except (ValueError, FileNotFoundError):
        return None
    cmd = [sys.executable, str(REPO / "tools" / "seeds.py"), "resolve", str(tv.path), str(idx)]
    if level is not None:
        cmd += ["--level", str(level)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return None
    value, _, salt = r.stdout.strip().partition(" ")
    sport = head.get("sport") or (head.get("cfg") or {}).get("sport", "")
    if hid.get("world") == WORLD_SEED_SCHEME:
        return world_seed(sport, int(value), salt)
    return int(value)


# ---------------------------------------------------------------------------------------------- one pass over a Run
class _Pass:
    """Everything the feed needs from a Run's episode, read once (the file streams; it may be gigabytes)."""

    def __init__(self, run_dir: Path, tmp_dir: Path):
        self.run_dir = Path(run_dir)
        self.path = _episode_path(self.run_dir)
        if self.path is None:
            raise FileNotFoundError(f"{run_dir}: no world/episode.jsonl")
        self.head, self.events, self.rows = None, [], defaultdict(list)
        self.match_start = self.end_row = None
        self.units = []                      # unit_over rows
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)     # never the previous Run's (sealed) directory
        self.tmp = Path(tmp_dir) / f".replay-{hashlib.sha256(str(self.run_dir).encode()).hexdigest()[:12]}.jsonl.gz"
        own_rows = ("ready", "deploy", "review_missing", "refused_invalid", "seat_status", "harness_exit")
        with gzip.open(self.tmp, "wt", compresslevel=6) as g:
            for line in _lines(self.path):
                head40 = line[:48]
                if '"ev": "act_received"' in head40 or '"ev": "effect"' in head40 or '"ev": "observe"' in head40:
                    continue                 # the bulk diagnostic rows: never needed here
                r = json.loads(line)
                ev = r.get("ev")
                if ev == "header":
                    self.head = r
                    continue                 # written per seat (its own header)
                if ev in REPLAYED:
                    if ev == "cmd":
                        row = {"ev": "cmd", "k": r["k"], "seat": r["seat"], "cmd": r["cmd"]}
                    else:
                        row = {k: v for k, v in r.items() if k not in STRIP}
                    g.write(json.dumps(row, separators=(",", ":")) + "\n")
                    if ev == "end":
                        self.end_row = r
                    continue
                if ev == "event":
                    for x in r.get("events") or []:
                        if isinstance(x, dict):
                            self.events.append({"k": r.get("k"), **x})
                elif ev == "match_start":
                    self.match_start = r
                elif ev == "unit_over":
                    self.units.append(r)
                elif ev in own_rows:
                    self.rows[ev].append(r)
        if self.head is None:
            raise ValueError(f"{self.path}: no header row")
        self.cfg = self.head.get("cfg") or {}
        self.dt = None
        ks = [(e.get("k"), e.get("t")) for e in self.events if isinstance(e.get("k"), int) and
              isinstance(e.get("t"), (int, float)) and e.get("k")]
        if ks:
            self.dt = ks[-1][1] / ks[-1][0]
        else:                                # the task's control step (the Run keeps its taskspec.json)
            ts = canon.read_json(self.run_dir / "task" / "taskspec.json") or {}
            dt = (ts.get("timing") or {}).get("control_dt_s")
            self.dt = float(dt) if isinstance(dt, (int, float)) and dt > 0 else None

    def t_of(self, k):
        return None if k is None or self.dt is None else round(float(k) * self.dt, 2)


def side_map(cfg: dict) -> dict:
    """{seat: side} of an episode header's cfg (sides absent: each seat its own side)."""
    seats = list(cfg.get("seats") or [])
    sides = cfg.get("sides")
    if isinstance(sides, dict):
        return {s: str(sides.get(s, s)) for s in seats}
    if isinstance(sides, list) and len(sides) == len(seats):
        return {s: str(d) for s, d in zip(seats, sides)}
    return {s: s for s in seats}


def owner_side(x: dict, sides: list) -> str | None:
    """The side an event belongs to: its team / side / seat, else the side its robot's label starts with."""
    for key in ("team", "side", "seat", "at_fault", "player"):
        v = x.get(key)
        if isinstance(v, str) and v in sides:
            return v
    rob = x.get("robot") or x.get("entity")
    if isinstance(rob, str):
        for s in sorted(sides, key=len, reverse=True):
            if rob.startswith(s):
                return s
    return None


# ---------------------------------------------------------------------------------------------- the statistics
def build_stats(p: _Pass, seat: str, *, position=None, run_id=None) -> dict:
    """The eo-series-prev/1 statistics of `seat` (the seat it played) in the Run read by `p`."""
    cfg = p.cfg
    verdict = canon.read_json(p.run_dir / "verdict.json") or {}
    final = canon.read_json(p.run_dir / "world" / "final.json") or {}
    fixture = canon.read_json(p.run_dir / "fixture.json") or {}
    smap = side_map(cfg) or side_map({"seats": list((final.get("cfg") or {}).get("seats") or fixture.get("seats") or []),
                                      "sides": final.get("sides")})
    others = set()                           # a side without a seat (a platform opponent): from the result's records
    for rec in (verdict.get("sides"), verdict.get("scores"), final.get("scores")):   # (the verdict's names first;
        if isinstance(rec, dict):                                                    # the world may spell them
            low = {x.lower() for x in others | set(smap.values())}                   # in another case)
            others |= {str(k) for k in rec if str(k).lower() not in low}
    sides = sorted(set(smap.values()) | others)
    me = smap.get(seat, seat)

    def who(side):
        return "you" if side == me else ("opponent" if side else None)

    # the score timeline: every event that carries a score that changed
    timeline, last = [], {s: 0 for s in sides}
    for e in p.events:
        sc = e.get("score")
        if not isinstance(sc, dict):
            continue
        sc = {str(k): v for k, v in sc.items()}
        if e.get("ev") == "end":
            continue
        gained = [s for s in sc if isinstance(sc.get(s), (int, float)) and sc[s] > (last.get(s) or 0)]
        if not gained and e.get("ev") not in ("goal", "point"):
            last.update(sc)
            continue
        side = gained[0] if gained else owner_side(e, sides)
        how = e.get("how") or e.get("why") or e.get("reason") or e.get("kind")
        if e.get("own_goal"):
            how = "own goal" + (f" ({how})" if how else "")
        unit = {"k": e.get("k"), "t": e.get("t") if e.get("t") is not None else p.t_of(e.get("k")),
                "event": e.get("ev"), "scored_by": who(side), "side": side, "score": sc,
                "score_you_opp": [sc.get(me), max((v for s, v in sc.items() if s != me), default=None)]}
        if e.get("robot"):
            unit["robot"] = e["robot"]
        if how:
            unit["how"] = how
        for key in ("clock", "period"):
            if e.get(key) is not None:
                unit[key] = e[key]
        timeline.append(unit)
        last.update(sc)

    units = _analysis_units(p.run_dir, seat)          # the post-match analysis's scoring units (framework/analyze):
    if units:                                          # one oriented reading of every sport's score events
        timeline = [{"t": u.get("sim_t"), "scored_by": "you" if u.get("won") else "opponent",
                     "score_you_opp": [u.get("for"), u.get("against")], "how": u.get("how"),
                     **({"robot": u["by"]} if u.get("by") else {}), **({"own_goal": True} if u.get("own_goal") else {})}
                    for u in units]
        pts = ((final.get("sport_fields") or {}).get("points") if isinstance(final.get("sport_fields"), dict)
               else None) or final.get("points")
        if isinstance(pts, list) and len(pts) == len(timeline) and all(u["t"] is None for u in timeline):
            for u, x in zip(timeline, pts):          # per-point records with their step (no times in the events)
                if isinstance(x, dict) and isinstance(x.get("step"), int):
                    u["t"] = p.t_of(x["step"])

    # per robot and per side: every public event the world recorded (counts), removals with their durations
    per_robot: dict = defaultdict(Counter)
    per_side: dict = {s: Counter() for s in sides}
    kinds: dict = {s: Counter() for s in sides}
    removals, open_rm = [], {}
    for e in p.events:
        name = e.get("ev") or e.get("kind") or e.get("type")
        scored = isinstance(e.get("score"), (dict, list)) or isinstance((e.get("extra") or {}).get("score"), list)
        if not name or name in QUIET_EVENTS or name in ("end", "unit_over") or scored:
            continue
        side = owner_side(e, sides)
        rob = e.get("robot") if isinstance(e.get("robot"), str) else None
        if rob:
            per_robot[rob][name] += 1
        if side:
            per_side[side][name] += 1
            sub = e.get("kind") or e.get("why")
            if isinstance(sub, str):
                kinds[side][f"{name}:{sub}"] += 1
        if name in ("penalty", "removal", "removed") and rob:
            r = {"robot": rob, "side": who(side), "t": e.get("t"), "why": e.get("why") or e.get("kind"),
                 "seconds": e.get("seconds")}
            removals.append(r)
            open_rm[rob] = r
        elif name in ("penalty_over", "removal_over", "returned") and rob and rob in open_rm:
            r = open_rm.pop(rob)
            if isinstance(e.get("t"), (int, float)) and isinstance(r.get("t"), (int, float)):
                r["out_s"] = round(e["t"] - r["t"], 2)

    def robots_of(side):
        rows = {}
        for rob, c in sorted(per_robot.items()):
            if owner_side({"robot": rob}, sides) == side:
                rows[rob] = dict(sorted(c.items()))
        return rows

    get_up = {}
    for s in sides:
        c = per_side[s]
        att, ok = c.get("get_up_attempt", 0), c.get("get_up", 0)
        if att or ok or c.get("fall"):
            get_up[who(s)] = {"falls": c.get("fall", 0), "get_up_attempts": att, "get_ups": ok,
                              "get_up_failed": c.get("get_up_failed", 0)}

    # this seat only: its program versions and launches, reviews, invalid acts, model usage
    ms = p.match_start or {}
    t0 = ms.get("ts")

    def since(r):
        return None if t0 is None or r.get("ts") is None else round(r["ts"] - t0, 1)
    deploys = [{"n": r.get("n"), "k": r.get("first_k"), "t": p.t_of(r.get("first_k")), "wall_since_start_s": since(r),
                "program_sha": r.get("program_sha"), "program": (r.get("proc") or {}).get("program"),
                "launch": (r.get("proc") or {}).get("launch"), "argv": (r.get("proc") or {}).get("argv")}
               for r in p.rows["deploy"] if r.get("seat") == seat]
    versions = []
    for d in deploys:
        if d["program_sha"] and d["program_sha"] not in versions:
            versions.append(d["program_sha"])
    launches, other = [], Counter()          # `game program` launches (the seat's /app/output/.ro_program record)
    played = {d["program"] for d in deploys if d.get("program")} or {"main"}
    lf = p.run_dir / "seats" / seat / "output" / ".ro_program" / "launches.jsonl"
    if lf.is_file():
        for line in lf.read_text(errors="replace").splitlines():
            try:
                x = json.loads(line)
            except ValueError:
                continue
            if x.get("name") in played:
                launches.append({"name": x.get("name"), "n": x.get("n"), "cmd": x.get("cmd"),
                                 "wall_since_start_s": None if t0 is None or not isinstance(x.get("t"), (int, float))
                                 else round(x["t"] - t0, 1)})
            else:
                other[str(x.get("name"))] += 1
    reviews = [{"unit": r.get("unit"), "t": since(r), "why": r.get("why"), "plan": r.get("plan"),
                "source": r.get("source")}
               for r in p.rows["ready"] if r.get("seat") == seat and (r.get("unit") or 0) > 0]
    missing = [r.get("unit") for r in p.rows["review_missing"] if r.get("seat") == seat]
    refused = [r for r in p.rows["refused_invalid"] if r.get("seat") == seat]
    ref_kinds = Counter(str(r.get("error"))[:120] for r in refused)
    seat_counts = ((final.get("seats") or {}).get(seat) or {}) if isinstance(final.get("seats"), dict) else {}
    acts = {k: seat_counts[k] for k in ACT_COUNTS if isinstance(seat_counts.get(k), int)}
    usage = canon.read_json(p.run_dir / "world" / f"think_usage_{seat}.json") or {}
    usage = {k: usage[k] for k in ("model_calls_completed", "input_tokens", "cached_input_tokens", "output_tokens",
                                   "reasoning_tokens", "failed_model_calls") if k in usage}

    scores = verdict.get("scores") or final.get("scores") or {}
    sides_v = verdict.get("sides") or {}
    winner = verdict.get("winner") or final.get("winner")
    if isinstance(winner, str) and winner in smap:
        winner_side = smap[winner]
    else:
        winner_side = winner
    solo = [s for s in sides if s != me] == []      # one side only (a time trial, a trick show): no opponent
    if solo:
        winner_side = None
        result = "finished" if verdict.get("valid") or final else None
    else:
        result = ("won" if winner_side == me else "lost" if winner_side else
                  "draw" if verdict.get("valid") or final else None)
    final_score = {}
    for s in sides:
        v = (sides_v.get(s) or {}).get("score") if isinstance(sides_v.get(s), dict) else None
        final_score[s] = v if v is not None else (scores.get(s) if isinstance(scores, dict) else None)
    end = p.end_row or {}
    endev = next((e for e in reversed(p.events) if e.get("ev") == "end"), {})
    out = {
        "schema": SCHEMA,
        "match": position, "run": run_id, "sport": p.head.get("sport"), "format": cfg.get("format"),
        "you": {"seat": seat, "side": me, "side_index": sides.index(me) if me in sides else None}, "seats": smap,
        "opponent": {s: (fixture.get("codes") or {}).get(s) for s in smap if smap[s] != me},
        "result": {"you": result, "winner": "you" if winner_side == me else ("opponent" if winner_side else None),
                   "score": final_score, "score_you_opp": [final_score.get(me),
                                                           max((v for s, v in final_score.items()
                                                                if s != me and v is not None), default=None)],
                   "how": endev.get("how") or end.get("reason") or verdict.get("termination"),
                   "valid": verdict.get("valid"), "end_k": end.get("k"), "end_t": p.t_of(end.get("k")),
                   **({"solo": True} if solo else {})},
        "score_timeline": timeline,
        "events": {
            "per_side": {who(s): dict(sorted(per_side[s].items())) for s in sides},
            "per_side_detail": {who(s): dict(sorted(kinds[s].items())) for s in sides if kinds[s]},
            "per_robot": {who(s): robots_of(s) for s in sides},
            "get_up": get_up,
            "removals": removals,
            "units": len(p.units),
        },
        "your_seat": {
            "program_versions": versions, "deploys": deploys, "launches": launches,
            "launches_in_match": sum(1 for x in launches if (x.get("wall_since_start_s") or -1) > 0),
            "other_programs_launched": dict(other.most_common(20)),
            "reviews": reviews, "reviews_missing": missing,
            "acts": acts,
            "invalid_acts": {"count": len(refused), "kinds": dict(ref_kinds.most_common(10)),
                             **refusal_reasons(refused, p.t_of),
                             "first": [{"k": r.get("k"), "error": r.get("error")} for r in refused[:5]]},
            "model_usage": usage,
        },
        "replay": {"file": f"{SEAT_DIR}/replay.jsonl.gz", "format": REPLAY_FORMAT,
                   "open": "game replay open (then seek / step / observe / view / truth)"},
        "notes": ["t: match (simulation) seconds from the match's start; wall_since_start_s: wall seconds",
                  "you / opponent: your side and the other side(s) of that match; robots are the world's labels",
                  "facts recorded by the platform; nothing of the opponent's seat beyond what the world showed"],
    }
    sf = final.get("sport_fields")
    if isinstance(sf, dict):                 # the world's public summary of the match (both sides' facts)
        raw = json.dumps(sf, default=str)
        out["sport_fields"] = sf if len(raw) <= SPORT_FIELDS_MAX else {
            "truncated": True, "keys": sorted(sf), "note": f"over {SPORT_FIELDS_MAX} bytes: see the replay"}
    extra = sport_extra(p, seat, smap, final)
    if extra is not None:
        out["sport_stats"] = extra
    return out


# The refused acts' reasons (PERSISTBRIEF, Chi 11-03): the world's own refusal text (core.sport.Refused, written per
# refused act as episode `refused_invalid`), grouped. A reason is the text with its indices generalized (`q[7]` ->
# `q[i]`, `robot 3` -> `robot N`); its exact texts are kept per reason. The class is a coarse reading of that text
# (the core's own messages and the common refusals of every sport); a text no class matches is "other".
ACT_COUNTS = ("attempts", "applied", "refused", "refused_invalid", "dropped")
REFUSAL_CLASSES = (
    ("robot unavailable (penalized, removed or fallen)",
     r"penali[sz]ed|\bremoved\b|\bfallen\b|\bis down\b|off the (pitch|field|court|table)|not in play|\bretired\b|"
     r"\bdisabled\b|\bincapable\b"),
    ("value out of range",
     r"must be (in|within|between|at most|at least|positive|non-negative|<=?|>=?)[\s\[(]|out of range|\bexceeds\b|"
     r"\btoo (large|small|high|low|fast|far|long|short)\b"),
    ("malformed",
     r"invalid action|could not read|must be an? |unknown (field|command|kind|type|robot|entity)|\bmissing\b|"
     r"\brequired\b|malformed|\bexpected\b|not a (number|list)|you command robot"),
    ("not at this moment",
     r"not your turn|the match is over|not started|in flight|\bbusy\b|too many|wrong time|\bwhile\b"),
)
REASONS_MAX = 20


def refusal_class(text: str) -> str:
    for name, rx in REFUSAL_CLASSES:
        if re.search(rx, text, re.IGNORECASE):
            return name
    return "other"


def refusal_reason(text: str) -> str:
    s = re.sub(r"\[\d+\]", "[i]", text)
    return re.sub(r"\b(robot|player|entity|joint|car|drone|arm) \d+\b", r"\1 N", s)


def refusal_reasons(refused: list, t_of) -> dict:
    """{"by_class": {class: count}, "by_reason": [{reason, class, count, t_first, t_last, exact?}]} of a seat's
    refused acts (episode rows `refused_invalid`), the most frequent reasons first."""
    by: dict = {}
    for r in refused:
        err = str(r.get("error") or "(no reason recorded)")[:200]
        key = refusal_reason(err)
        x = by.get(key)
        if x is None:
            x = by[key] = {"reason": key, "class": refusal_class(err), "count": 0, "t_first": t_of(r.get("k")),
                           "t_last": None, "exact": Counter()}
        x["count"] += 1
        x["t_last"] = t_of(r.get("k"))
        x["exact"][err] += 1
    rows = sorted(by.values(), key=lambda x: -x["count"])
    for x in rows:
        ex = x.pop("exact")
        if len(ex) > 1 or next(iter(ex)) != x["reason"]:
            x["exact"] = dict(ex.most_common(8))
    classes = Counter()
    for x in rows:
        classes[x["class"]] += x["count"]
    out = {"by_class": dict(classes.most_common()), "by_reason": rows[:REASONS_MAX]}
    if len(rows) > REASONS_MAX:
        out["other_reasons"] = {"reasons": len(rows) - REASONS_MAX,
                                "count": sum(x["count"] for x in rows[REASONS_MAX:])}
    return out


def _analysis_units(run_dir: Path, seat: str) -> list | None:
    """The scoring units of `seat` from the analysis of one Run (framework/analyze/single.py; its own reading of the
    episode, which skips the bulk rows): [{sim_t, for, against, won, how, by, own_goal}], None when it has none."""
    try:
        from framework.analyze import load as aload, single  # noqa: PLC0415
        a = single.analyze(aload.load(str(run_dir)))
        units = (((a.get("seats") or {}).get(seat) or {}).get("score") or {}).get("units")
        return units or None
    except Exception:  # noqa: BLE001  (the feed's own reading of the events stays)
        return None


def goal_attribution(run_dir: Path) -> list | None:
    """The goals of a Run credited by the ball's path (framework/analyze/goal_attribution.py, from the goal chains the
    world recorded, else a replayed goal trace): [{k, t, team (scoring side), by (credited robot), own_goal, kind,
    last_touch, deflected_by}], None without them. The analysis's score timeline reads the same chains."""
    try:
        from framework.analyze import goal_attribution as ga  # noqa: PLC0415
        tr = ga.load(run_dir)
    except Exception:  # noqa: BLE001
        return None
    if tr is None or tr.get("rejected"):                # no chains, or a replay that missed the match: last touch
        return None
    out = []
    for g in tr.get("goals") or []:
        a = g["attribution"]
        out.append({"k": g.get("k_goal", g.get("k")), "t": g.get("t"), "team": g.get("team"), "by": a.get("by"),
                    "own_goal": bool(a.get("own_goal")), "kind": a.get("kind"), "last_touch": a.get("last_touch"),
                    "deflected_by": a.get("deflected_by") or []})
    return out


def sport_extra(p: _Pass, seat: str, smap: dict, final: dict | None = None):
    """The sport's own statistics (sports/<sport>/series_stats.py series_stats(ctx)), or None without a hook."""
    sport = p.head.get("sport") or p.cfg.get("sport")
    f = REPO / "sports" / str(sport) / "series_stats.py"
    if not sport or not f.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(f"series_stats_{sport}", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out = mod.series_stats({"events": list(p.events), "sides": dict(smap), "you": seat,
                                "you_side": smap.get(seat, seat), "header": dict(p.cfg), "dt": p.dt,
                                "final": dict(final or {}), "goal_attribution": goal_attribution(p.run_dir)})
        json.dumps(out)
        return out
    except Exception as e:  # noqa: BLE001  (information only: the feed goes on without it)
        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}


def stats_md(st: dict) -> str:
    """A short Markdown view of the statistics (facts only)."""
    r = st["result"]
    so = r.get("score_you_opp") or [None, None]
    head = (f"- Result: your score {_n(so[0])} (no opponent in this event)" if r.get("solo") else
            f"- Result: you {r.get('you')}, {so[0]}:{so[1]} (you : opponent)")
    lines = [f"# Your previous match (match {st.get('match') or '?'} of this series)", "",
             head
             + (f", ended by {r['how']}" if r.get("how") else "")
             + (f" at t = {r['end_t']} s" if r.get("end_t") is not None else "") + ".",
             f"- You played seat {st['you']['seat']} (side {st['you']['side']}, side {st['you'].get('side_index')} "
             "where the world counts sides from 0)."]
    tl = st.get("score_timeline") or []
    if tl:
        lines += ["", "## Score timeline (match time)", ""]
        for u in tl:
            so = u.get("score_you_opp") or [None, None]
            lines.append(f"- t = {u.get('t')} s: {u.get('scored_by')} scored"
                         + (f" ({u['robot']})" if u.get("robot") else "")
                         + (f", {u['how']}" if u.get("how") else "") + f" -> {so[0]}:{so[1]}")
    ev = st.get("events") or {}
    if any((ev.get("per_side") or {}).values()) or ev.get("get_up"):   # no heading over nothing (a solo event)
        lines += ["", "## Events per side", ""]
        for who_, c in ev["per_side"].items():
            if c:
                lines.append(f"- {who_}: " + ", ".join(f"{k} {v}" for k, v in c.items()))
    if ev.get("get_up"):
        for who_, g in ev["get_up"].items():
            lines.append(f"- {who_}: falls {g['falls']}, get-up attempts {g['get_up_attempts']}, get-ups "
                         f"{g['get_ups']}, failed {g['get_up_failed']}")
    if ev.get("removals"):
        lines += ["", "## Removals", ""]
        for x in ev["removals"]:
            lines.append(f"- t = {x.get('t')} s: {x.get('robot')} ({x.get('side')}), {x.get('why')}"
                         + (f", out {x['out_s']} s" if x.get("out_s") is not None else ""))
    ys = st.get("your_seat") or {}
    lines += ["", "## Your seat", "",
              f"- Program versions in the match: {len(ys.get('program_versions') or [])}; deploys "
              f"{len(ys.get('deploys') or [])}; launches of the match program {len(ys.get('launches') or [])} "
              f"({ys.get('launches_in_match', 0)} after the start).",
              f"- Reviews written: {len(ys.get('reviews') or [])}; missing: {len(ys.get('reviews_missing') or [])}.",
              f"- Invalid acts refused: {_n((ys.get('invalid_acts') or {}).get('count', 0))}"
              + (" (by reason below)." if (ys.get("invalid_acts") or {}).get("by_reason") else ".")]
    acts = dict(ys.get("acts") or {})
    if acts.get("refused") == acts.get("refused_invalid"):
        acts.pop("refused_invalid", None)
    if acts:
        lines.append("- Acts, the world's counts: " + ", ".join(f"{_label(k)} {_n(v)}" for k, v in acts.items())
                     + " (attempts: acts that passed the checks; refused: acts refused before that).")
    ia = ys.get("invalid_acts") or {}
    if ia.get("by_reason"):
        lines += ["", "## Your refused acts by reason", "",
                  "- By kind: " + "; ".join(f"{k} {_n(v)}" for k, v in (ia.get("by_class") or {}).items()) + "."]
        for x in ia["by_reason"]:
            t0_, t1_ = x.get("t_first"), x.get("t_last")
            when = ("" if t0_ is None or t1_ is None else f", at t = {_n(t0_)} s" if t0_ == t1_ else
                    f", t = {_n(t0_)} to {_n(t1_)} s")
            ex = x.get("exact") or {}
            lines.append(f"- {_n(x['count'])} × `{x['reason']}` ({x['class']}{when})"
                         + ((": " + "; ".join(f"`{e}` {_n(c)}" for e, c in ex.items())) if ex else ""))
        if ia.get("other_reasons"):
            o = ia["other_reasons"]
            lines.append(f"- {_n(o['count'])} more in {o['reasons']} other reasons (stats.json has the first ones).")
    if st.get("sport_stats"):
        lines += ["", "## Sport statistics", ""] + md_block(st["sport_stats"])
    lines += ["", "Details: stats.json. The recording: `game replay open`, then `game replay seek T`, `step N`, "
              "`observe`, `view`, `truth` (see `game` help)."]
    return "\n".join(lines) + "\n"


def _n(v) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{v:,}"


def _scalar(v) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def _label(k) -> str:
    return str(k).replace("_", " ")


def _table(rows: list[tuple[str, dict]], first: str) -> list[str]:
    cols = []
    for _, r in rows:
        cols += [c for c in r if c not in cols]
    out = ["| " + " | ".join([first] + [_label(c) for c in cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, r in rows:
        out.append("| " + " | ".join([str(name)] + ["" if r.get(c) is None else _n(r[c]) for c in cols]) + " |")
    return out


def md_block(obj, level: int = 3, budget: int = MD_SPORT_MAX) -> list[str]:
    """A sport hook's statistics (any JSON) as Markdown, generically: scalars as one bullet line, a dict of flat
    dicts or a list of flat dicts as a table, a deeper dict as a heading per key; what does not fit the budget
    is left to stats.json."""
    lines: list[str] = []
    if isinstance(obj, dict):
        flat = {k: v for k, v in obj.items() if _scalar(v)}
        if flat:
            lines.append("- " + ", ".join(f"{_label(k)}: {_n(v)}" for k, v in flat.items()))
        for k, v in obj.items():
            if _scalar(v):
                continue
            if isinstance(v, list) and all(_scalar(x) for x in v):
                lines.append(f"- {_label(k)}: " + ", ".join(_n(x) for x in v))
                continue
            lines += ["", "#" * min(level, 6) + f" {_label(k)}", ""]
            if isinstance(v, dict) and v and all(isinstance(x, dict) and all(_scalar(y) for y in x.values())
                                                 for x in v.values()):
                lines += _table(list(v.items()), "")
            elif isinstance(v, list) and v and all(isinstance(x, dict) and all(_scalar(y) for y in x.values())
                                                   for x in v):
                lines += _table([(str(i + 1), x) for i, x in enumerate(v)], "#")
            else:
                sub = md_block(v, level + 1, budget)
                lines += sub[1:] if sub[:1] == [""] else sub
    elif isinstance(obj, list):
        lines += ["- " + (_n(x) if _scalar(x) else json.dumps(x, default=str)) for x in obj]
    else:
        lines.append(f"- {_n(obj)}")
    if sum(len(x) + 1 for x in lines) > budget:
        keep, n = [], 0
        for x in lines:
            n += len(x) + 1
            if n > budget:
                break
            keep.append(x)
        lines = keep + ["", "(more in stats.json `sport_stats`)"]
    return lines


# ---------------------------------------------------------------------------------------------- the feed of a seat
def write_feed(p: _Pass, seat: str, out_dir: Path, *, position=None, run_id=None, world_seed_value=None) -> dict:
    """Write stats.json, stats.md and replay.jsonl.gz of `seat` (the seat it played in the Run read by `p`)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = build_stats(p, seat, position=position, run_id=run_id)
    canon.write_json(out_dir / "stats.json", st)
    (out_dir / "stats.md").write_text(stats_md(st))
    head = {k: v for k, v in p.head.items() if k not in STRIP and k != "seed_hidden"}
    cfg = dict(p.head.get("cfg") or {})
    replay_ok = True
    if p.head.get("seed_hidden"):
        if world_seed_value is None:
            replay_ok = False                   # the world seed could not be resolved here: no recording
        else:
            cfg["seed"] = int(world_seed_value)
    head["cfg"] = cfg
    head["series"] = {"format": REPLAY_FORMAT, "you": seat, "match": position}
    rp = out_dir / "replay.jsonl.gz"
    if replay_ok:
        with gzip.open(rp, "wt", compresslevel=6) as g, gzip.open(p.tmp, "rt") as src:
            g.write(json.dumps(head, separators=(",", ":")) + "\n")
            shutil.copyfileobj(src, g, 1 << 20)
    else:
        st["replay"] = {"file": None, "why": "the previous match's world seed could not be resolved on this host"}
        canon.write_json(out_dir / "stats.json", st)
    files = {f.name: {"bytes": f.stat().st_size, "sha256": _sha256(f)} for f in sorted(out_dir.iterdir())
             if f.is_file()}
    return {"seat_then": seat, "run": run_id, "match": position, "files": files, "replay": replay_ok}


def _sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as x:
        for b in iter(lambda: x.read(1 << 20), b""):
            h.update(b)
    return "sha256:" + h.hexdigest()


def prepare(fixture: dict, store, runs_dir: Path, out_root: Path, log=None) -> dict:
    """Each seat's feed directory of a persistent fixture ({seat: Path}), written under out_root/<seat>/ (the Run's
    series/ directory), plus out_root/feed.json (what each seat got: files, sizes, digests; never the world seed).
    Information only: a failure leaves that seat without a feed and is recorded, never raised."""
    log = log or (lambda *a: None)
    prev = previous(fixture, store, runs_dir)
    if not prev:
        return {}
    out_root = Path(out_root)
    record, dirs, passes = {}, {}, {}
    for s, pv in sorted(prev.items()):
        try:
            key = str(pv["run_dir"])
            if key not in passes:
                passes[key] = _Pass(pv["run_dir"], out_root)
            p = passes[key]
            ws = resolve_world_seed(pv["run_dir"], p.head) if p.head.get("seed_hidden") else None
            info = write_feed(p, pv["seat"], out_root / s, position=pv["position"], run_id=pv["run_id"],
                              world_seed_value=ws)
            record[s] = info
            dirs[s] = out_root / s
        except Exception as e:  # noqa: BLE001
            record[s] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "run": pv.get("run_id")}
            log(f"series feed for seat {s}: {record[s]['error']}")
    for p in passes.values():
        p.tmp.unlink(missing_ok=True)
    canon.write_json(out_root / "feed.json", {"schema": "eo-series-feed/1", "seat_dir": SEAT_DIR, "seats": record})
    return dirs
