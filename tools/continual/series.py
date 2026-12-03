#!/usr/bin/env python3
"""One Continual Learning series: K matches of a persistent Task played back to back, each entrant keeping its
workspace from match to match (version k = the program it carried out of match k), as the v1.0.1 Wheeled Soccer
series ran. The series driver on top of the Runner and the existing backends (compose, or apptainer with Slurm or
directly on this machine); it adds no rule of its own to a match: every match is an ordinary persistent Fixture
(framework/run/fixture.py), judged and recorded by the Runner as `eo run` does.

    ./eo series check  SERIES.json                  validate the series file
    ./eo series plan   SERIES.json                  the matches: seats, seed kind, level
    ./eo series run    SERIES.json --state DIR [--runs-dir DIR] [--backend apptainer
                       --scheduler slurm|local --site SITE.toml] [--credential NAME:VAR=FILE[:V]]
                       [--entry-record FILE|DIR] [--preflight dev|official] [--video]
    ./eo series status --state DIR [--json]
    ./eo series retry  --state DIR --match K [--note TEXT]   clear match K's tries (no_result, void or stopped)
                       so the next run plays it again; noted in its history; refused once a later match has
                       started (its successors ran on the line without it: start a new series instead)
    touch DIR/STOP                                    stop before the next match
(`./eo series ...` runs this file; `python3 tools/continual/series.py ...` is the same command.)

Exit codes of `run`: 0 the series is done (at least K - 1 valid matches); 2 refused to start (a bad series file, a
Task that is not there, a state directory of another series or other inputs, another driver on the same state
directory); 3 stopped at a match without a result ("no_result": "stop"); 4 the series is void (fewer than K - 1
valid matches); 5 the STOP file is present (remove it to go on); 6 stopped by an error that is no match result (the
backend could not be made, the Runner raised: a wrong site file, a missing image, docker missing, ...; the try does
not count; fix the cause and start the same command again); 130 stopped by the operator (SIGINT / SIGTERM; the
interrupted try does not count). Only a Run the Runner judged void counts as a try. `check`, `plan`, `status`,
`retry`: 0, or 2 with one line on stderr.

What one series does (state in --state DIR: state.json, series.log, fixtures/, manifests/):
  - match k's seats: with two entrants, entrant 1 takes seat A in matches 1, 3, 5, ... and seat B in 2, 4, ...
    (seats "alternate", the default; "fixed" keeps them); one entrant plays its Task's one seat (a match against the
    platform's opponent, e.g. the champion software: "level": 4 in soccer_ssl, tools/continual/champion_task.py);
  - match k's carry-in: each entrant's own line L-<name>, carried by entrant whichever seat it played before: the
    snapshot of the previous VALID Run of the series (match 1: empty), position k of K (the seats are told "match k
    of K" from match 1); each line keeps its opponent code;
  - match k's seed: the k-th of the series file's public dev seeds (an ad-hoc, unofficial fixture) or of its hidden
    seed REFERENCES (hidden-pool/<cell>/<i>, an official fixture of the named competition; the Runner resolves a
    reference from the operator's private seed set, RO_SEEDS_DIR; this driver never reads a seed value);
  - a void match (the Runner's reruns of the Fixture used up) is played again from the same carry-in on the same
    seed, up to max_tries Fixtures (an operator's interrupt is not a try); then, as the Open Ranking Protocol (v1.5
    section 5.3 rule 7)
    says, the match is recorded as no_result and skipped (the lines stay at their last valid match; "no_result":
    "skip", the default), or the series stops there ("no_result": "stop", as the v1.0.1 series were operated); a
    finished series with fewer than K - 1 valid matches ends with status "void" (the protocol replays it once from
    the fresh state: a new state directory);
  - after a valid match: the state records it first, then a sha256 manifest of its fixture directory goes under
    manifests/ (the Run is never written to); a driver that died between the Run and the state finds the sealed Run
    of its pending Fixture when started again and adopts it (a valid Run is never played twice);
  - resuming: the state records the series file, the Task release and the entries it started with; a start with
    other ones is refused (a new series needs a new state directory), and one driver at a time holds the state
    directory (DIR/.lock);
  - the series feed between matches (framework/run/series_feed.py: the previous match's broadcast video, statistics
    and own records at /app/series) is the Runner's option: "series_feed": "on" (default, as `eo run`) or "off";
  - "save_everything" (default true): every match keeps the seats' file captures and raw model traffic
    (framework/run/fullsave.py), as an official fixture does.
A credential follows its entrant: --credential NAME:VAR=FILE[:VARIABLE] gives entrant NAME's seat of each match VAR
from FILE (paths only; the backend reads the value). The driver runs the matches itself, one at a time; run it where
`eo run` would run (a host with docker: --scheduler slurm submits each match to the cluster, local runs it here).
Standard library only (plus this repository).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "eo-series/1"
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,40}$")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,60}$")
KEYS = {"schema", "id", "title", "task", "matches", "entrants", "seats", "first", "seeds", "level", "platform_cpus",
        "draws", "series_feed", "save_everything", "max_runs", "max_tries", "no_result", "competition_record", "notes"}
TEXT_KEYS = ("title", "notes")          # free text: changing them does not change the series (resume compares the rest)
NOT_STARTED_WARN = 3      # consecutive stops of one match before its start: the line then says the outage goes on
EXIT_DONE, EXIT_REFUSED, EXIT_STOPPED, EXIT_VOID, EXIT_STOP_FILE, EXIT_ERROR, EXIT_INTERRUPTED = 0, 2, 3, 4, 5, 6, 130


class SeriesError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------- the series file
def load(path: Path) -> dict:
    try:
        s = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SeriesError(f"{path}: {e}") from e
    probs = check(s)
    if probs:
        raise SeriesError(f"{path}: " + "; ".join(probs))
    s["_dir"] = str(Path(path).resolve().parent)
    return s


def resolve_task(ref: str):
    """The Task of a series, or a one-line SeriesError naming the next command."""
    from framework.run import tasks  # noqa: PLC0415
    try:
        return tasks.resolve(ref)
    except (FileNotFoundError, ValueError) as e:
        hint = ("write it first: python3 tools/continual/champion_task.py" if ref.endswith("__opponent-sumatra") else
                "a variant Task (with '__') is written by its own script first" if "__" in ref else
                "write its package with: python3 tools/generate.py ensure <task directory>")
        raise SeriesError(f"task {ref}: not found or not usable ({str(e).splitlines()[0][:200]}); {hint}") from e


def resolve_entries(s: dict, keep: Path | None = None) -> dict:
    """name -> EntryView for the series' entrants, or a one-line SeriesError."""
    from framework.run import entries  # noqa: PLC0415
    out = {}
    for e in s["entrants"]:
        try:
            ev = entries.resolve(e["entry"], keep) if keep else entries.resolve(e["entry"])
        except Exception as x:  # noqa: BLE001  (an unknown id, an unreadable file: one line)
            raise SeriesError(f"entrant {e['name']}: entry {e['entry']!r} not found or not usable "
                              f"({str(x).splitlines()[0][:160] if str(x) else type(x).__name__}); a players.toml id "
                              "(python3 players/players.py list) or an eo-entry/1 file") from None
        if keep:
            entries.keep(ev, keep)
        out[e["name"]] = ev
    return out


def check_resolved(s: dict) -> list[str]:
    """What `check` adds to the file check: the Task exists and allows persistent matches, its seats match the
    entrants, and every entry resolves (no package is written)."""
    from framework.run import tasks  # noqa: PLC0415
    bad = []
    try:
        tv = tasks.view(tasks.locate(s["task"]))
    except (FileNotFoundError, ValueError) as e:
        hint = ("write it first: python3 tools/continual/champion_task.py" if s["task"].endswith("__opponent-sumatra")
                else "a Task id (tasks/<id>) or task key")
        bad.append(f"task {s['task']}: not found ({str(e).splitlines()[0][:120]}); {hint}")
        tv = None
    if tv is not None:
        cont = tv.continuity if isinstance(tv.continuity, (list, tuple)) else [tv.continuity]
        if "persistent" not in cont:
            bad.append(f"task {s['task']}: not a persistent Task (continuity {tv.continuity}); use its "
                       "-persistent- form")
        if len(tv.seats) != len(s["entrants"]):
            bad.append(f"task {s['task']}: {len(tv.seats)} seat(s) {list(tv.seats)} for {len(s['entrants'])} entrant(s)")
        dev = (s.get("seeds") or {}).get("dev") or []
        off = sorted({x for x in dev[:s["matches"]] if tv.dev_seeds and x not in tv.dev_seeds})
        if off:
            bad.append(f"seeds.dev: {off} are not the Task's public dev seeds {list(tv.dev_seeds)}")
        bad += [f"seeds.hidden: {w}" for w in hidden_problems(s, tv)]
    try:
        resolve_entries(s)
    except SeriesError as e:
        bad.append(str(e))
    why = competition_problem(s)
    if why:
        bad.append(why)
    return bad


def hidden_problems(s: dict, task) -> list[str]:
    """The series' hidden references on its Task: each resolvable there, and no two binding the same seed (the cell and
    index the Runner resolves: duel/1, duel/01 and duel/l1/1 are one seed on a duel without levels)."""
    from framework.run import tasks  # noqa: PLC0415
    bad, seen = [], {}
    lv = s.get("level")
    declared = [str(c) for c in (getattr(task, "hidden_cells", None) or
                                 ([task.seed_cell] if getattr(task, "seed_cell", None) else []))]
    fixed = sorted({f for f in (tasks._fmt_level(c)[1] for c in declared) if f is not None})
    if _int(lv) and fixed and lv not in fixed:
        bad.append(f"level {lv}: the Task plays its hidden cell at level {', '.join(map(str, fixed))} only (the series' "
                   "level is the run's RCB_LEVEL; it must be the seeds' level)")
    for x in ((s.get("seeds") or {}).get("hidden") or [])[:s["matches"]]:
        key, why = tasks.resolve_hidden_cell(x, task)
        if why:
            bad.append(why)
            continue
        try:
            ref_level = tasks.parse_hidden_ref(x)[2]
        except ValueError:
            ref_level = None
        if _int(lv) and ref_level is not None and ref_level != lv:
            bad.append(f"{x!r}: a level-{ref_level} seed, but the series plays level {lv} (its RCB_LEVEL): the "
                       "seed reference's level must be the series' level")
            continue
        seen.setdefault(key, []).append(x)
    rep = [v for v in seen.values() if len(v) > 1]
    if rep:
        bad.append("repeated seed: " + ", ".join(" = ".join(v) for v in rep) + " resolve to the same seed on this Task "
                   "(an official series never uses a seed twice)")
    return bad


def inputs_of(s: dict, task, ents: dict) -> dict:
    """What a resumed series must have in common with the one recorded in its state: the series file (without
    its free text), the Task release and the entries."""
    body = {k: v for k, v in s.items() if k not in TEXT_KEYS and k != "_dir"}
    out = {"series_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
           "task": {"key": task.key, "release": task.release},
           "entries": {n: ev.ref for n, ev in sorted(ents.items())}}
    p = competition_path(s)
    if p is not None:            # its CONTENT (its brief reaches every seat), never just its path
        why = competition_problem(s)
        if why:
            raise SeriesError(why)
        out["competition_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check(s) -> list[str]:
    """Problems with a series file (empty: valid). Types are strict (JSON booleans, integers, strings), and a series
    never repeats a hidden seed reference. Never a seed value other than a public dev seed. Only the file is checked:
    `plan` also resolves the Task and the entries."""
    if not isinstance(s, dict):
        return [f"the series file must be a JSON object (an {SCHEMA} record), not a {type(s).__name__}"]
    bad = []
    if s.get("schema") != SCHEMA:
        bad.append(f"schema must be {SCHEMA}")
    extra = sorted(set(s) - KEYS - {"_dir"})
    if extra:
        bad.append(f"unknown keys {extra}")
    if not (isinstance(s.get("id"), str) and ID_RE.match(s["id"])):
        bad.append("id: a string of letters, digits and '-' (at most 41)")
    if not (isinstance(s.get("task"), str) and s["task"]):
        bad.append("task: a Task id (tasks/<id>) or key, as a string")
    for kk in ("title", "notes", "competition_record", "first"):
        if s.get(kk) is not None and not isinstance(s[kk], str):
            bad.append(f"{kk}: a string")
    k = s.get("matches")
    if not _int(k) or k < 1:
        bad.append("matches: the series' number of matches K, an integer >= 1")
        k = 0
    ents = s.get("entrants")
    if not isinstance(ents, list) or len(ents) not in (1, 2) or not all(isinstance(e, dict) for e in ents):
        bad.append("entrants: a list of one (a match against the platform's opponent) or two (a duel) objects "
                   '{"name", "entry"}')
        ents = []
    names = [e.get("name") for e in ents]
    for e, n in zip(ents, names):
        if not (isinstance(n, str) and NAME_RE.match(n)):
            bad.append(f"entrant name {n!r}: a string of letters, digits, '_', '.' and '-'")
        if not (isinstance(e.get("entry"), str) and e["entry"]):
            bad.append(f"entrant {n}: entry (a players.toml id or an eo-entry/1 file), as a string")
        if set(e) - {"name", "entry"}:
            bad.append(f"entrant {n}: unknown keys {sorted(set(e) - {'name', 'entry'})}")
    if len({str(n) for n in names}) != len(names):
        bad.append("entrant names must differ")
    if s.get("seats", "alternate") not in ("alternate", "fixed"):
        bad.append("seats: alternate | fixed")
    seeds = s.get("seeds")
    if not isinstance(seeds, dict) or set(seeds) - {"dev", "hidden", "competition"} \
            or bool(seeds.get("dev")) == bool(seeds.get("hidden")):
        bad.append('seeds: {"dev": [public dev seeds]} or {"hidden": ["hidden-pool/<cell>/<i>", ...], '
                   '"competition": ID}')
    elif seeds.get("dev"):
        dev = seeds["dev"]
        if not isinstance(dev, list) or not all(_int(x) and 0 < x < 100000 for x in dev):
            bad.append("seeds.dev: a list of public dev seeds, small positive integers (never a hidden seed)")
        elif len(dev) < k:
            bad.append(f"seeds.dev: {len(dev)} seeds for {k} matches")
        if "competition" in seeds:
            bad.append("seeds.competition: only with hidden seed references (a dev-seed series is unofficial)")
    else:
        refs = seeds["hidden"]
        from framework.run import tasks as _tasks  # noqa: PLC0415  (the Runner's own reading of a reference)
        probs = [p for x in (refs if isinstance(refs, list) else [None])
                 if (p := (_tasks.hidden_ref_problem(x) if isinstance(x, str) else f"{x!r} is not a string"))]
        if not isinstance(refs, list) or probs:
            bad.append("seeds.hidden: a list of references hidden-pool/<cell>[/l<level>]/<index> only"
                       + (f" ({probs[0]})" if probs else ""))
        else:
            if len(refs) < k:
                bad.append(f"seeds.hidden: {len(refs)} references for {k} matches")
            seen: dict = {}
            for x in refs[:k]:                      # repeated after canonicalisation: the seed the Runner resolves
                seen.setdefault(_tasks.hidden_seed_key(x), []).append(x)
            rep = [v for v in seen.values() if len(v) > 1]
            if rep:
                bad.append(f"seeds.hidden: repeated seed: {', '.join(' = '.join(v) for v in rep)} resolve to the same seed (the Runner "
                           "reads the index and level only; an official series never uses a seed twice)")
        if not (isinstance(seeds.get("competition"), str) and seeds["competition"]):
            bad.append("seeds.hidden: an official fixture names its competition (seeds.competition, a string)")
    if s.get("level") is not None and not _int(s["level"]):
        bad.append("level: an integer (the run's RCB_LEVEL)")
    if s.get("platform_cpus") is not None and not (_int(s["platform_cpus"]) and s["platform_cpus"] > 0):
        bad.append("platform_cpus: a positive integer")
    for kk in ("draws", "save_everything"):
        if kk in s and not isinstance(s[kk], bool):
            bad.append(f"{kk}: true or false (a JSON boolean, not {json.dumps(s[kk])})")
    if s.get("series_feed", "on") not in ("on", "off"):
        bad.append("series_feed: on | off")
    if s.get("no_result", "skip") not in ("skip", "stop"):
        bad.append("no_result: skip | stop")
    for kk in ("max_runs", "max_tries"):
        if s.get(kk) is not None and not (_int(s[kk]) and s[kk] >= 1):
            bad.append(f"{kk}: a positive integer")
    return bad


def warnings(s: dict) -> list[str]:
    """What a valid series file does that a reader may not expect (printed by `check`, never an error)."""
    out = []
    dev = (s.get("seeds") or {}).get("dev") or []
    rep = sorted({x for x in dev[:s["matches"]] if dev[:s["matches"]].count(x) > 1})
    if rep:
        out.append(f"dev seeds {rep} repeat within the {s['matches']} matches (a practice series only; an official "
                   "series never repeats a seed)")
    return out


def seats_of(s: dict, k: int, task_seats: list[str]) -> dict:
    """seat -> entrant name for match k (1-based)."""
    names = [e["name"] for e in s["entrants"]]
    if len(names) != len(task_seats):
        raise SeriesError(f"{len(names)} entrant(s) for the Task's {len(task_seats)} seat(s) {task_seats}")
    if len(names) == 2 and s.get("seats", "alternate") == "alternate" and k % 2 == 0:
        names = names[::-1]
    return dict(zip(sorted(task_seats), names))


def seed_of(s: dict, k: int) -> tuple[str, object]:
    seeds = s["seeds"]
    if seeds.get("dev"):
        return "dev", int(seeds["dev"][k - 1])
    return "hidden", str(seeds["hidden"][k - 1])


def plan(s: dict, task_seats: list[str]) -> list[dict]:
    out = []
    for k in range(1, s["matches"] + 1):
        kind, v = seed_of(s, k)
        out.append({"match": k, "of": s["matches"], "seats": seats_of(s, k, task_seats),
                    "seed": f"dev {v}" if kind == "dev" else f"hidden reference {v}",
                    "level": s.get("level"), "series_feed": s.get("series_feed", "on")})
    return out


# ------------------------------------------------------------------------------------------------- the carry-in
def carry_in(s: dict, k: int, seat_names: dict, prev_dir: Path | None, ents: dict) -> tuple[dict, dict | None]:
    """Each seat's carry_in for match k: its entrant's line, carried from the seat that entrant played in the previous
    valid Run of the series (match 1: empty); and the codes kept per line (None at match 1)."""
    from framework.run import canon, carry  # noqa: PLC0415
    n = int(s["matches"])
    if prev_dir is None:
        return ({seat: {"line": f"L-{name}", "position": 1, "of": n, "snapshot": "empty", "from_run": None}
                 for seat, name in seat_names.items()}, None)
    prev = canon.read_json(prev_dir / "run.json")
    prev_fx = canon.read_json(prev_dir.parent / "fixture.json")
    if not prev or not prev_fx:
        raise SeriesError(f"{prev_dir}: no run.json / fixture.json of the previous match")
    adv = carry.advanceable(prev)
    by_line = {(c or {}).get("line"): ps for ps, c in (prev_fx.get("carry_in") or {}).items()}
    cin, codes = {}, {}
    for seat, name in seat_names.items():
        ps = by_line.get(f"L-{name}")
        if ps is None:
            raise SeriesError(f"{prev.get('run_id')}: no seat of line L-{name}")
        failed = ((prev.get("carry") or {}).get(ps) or {}).get("out_failed")
        if failed:
            raise SeriesError(f"{prev.get('run_id')}: seat {ps}'s carry-out was not collected ({failed}); collect it "
                              f"first (eo collect {prev.get('run_id')})")
        if ps not in adv:
            raise SeriesError(f"{prev.get('run_id')}: no advanceable snapshot for seat {ps} (only a valid Run's "
                              "snapshots advance)")
        pc = prev_fx["carry_in"][ps]
        pos = int(pc.get("position", 0)) + 1
        cin[seat] = {"line": f"L-{name}", "position": pos, "of": max(pos, int(pc.get("of") or 0), n),
                     "snapshot": adv[ps], "from_run": prev.get("run_id")}
        if ps in (prev_fx.get("codes") or {}):
            codes[seat] = prev_fx["codes"][ps]
    return cin, (codes or None)


def make_fixture(s: dict, k: int, task, ents: dict, seat_names: dict, prev_dir: Path | None) -> dict:
    from framework.run import fixture as fx  # noqa: PLC0415
    cin, codes = carry_in(s, k, seat_names, prev_dir, ents)
    rerun = dict(fx.DEFAULT_RERUN)
    rerun["max_runs"] = int(s.get("max_runs") or rerun.get("max_runs") or 2)
    over = {}
    if s.get("level") is not None:
        over["RCB_LEVEL"] = str(s["level"])
    if s.get("platform_cpus"):
        over["RCB_PLATFORM_CPUS"] = f"last:{int(s['platform_cpus'])}"
        over["RO_PLATFORM_UNDERSIZE"] = "allow"
    kind, v = seed_of(s, k)
    kw = ({"kind": "adhoc", "seed": int(v)} if kind == "dev" else
          {"kind": "official", "seed": {"kind": "hidden", "ref": v}, "competition": s["seeds"]["competition"]})
    seats = {seat: ents[name] for seat, name in seat_names.items()}
    return fx.make(task, seats, first=s.get("first"), continuity="persistent", carry_in=cin, codes=codes,
                   rerun=rerun, labels={"series": s["id"], "match": str(k), "of": str(s["matches"])},
                   created_by="tools/continual/series.py", overrides=over or None, draws=bool(s.get("draws")), **kw)


def competition_path(s: dict) -> Path | None:
    """The competition record's file: an absolute path, or one relative to the series file's directory."""
    cr = s.get("competition_record")
    if not cr:
        return None
    return Path(cr) if Path(cr).is_absolute() else Path(s.get("_dir", ".")) / cr


def competition_problem(s: dict) -> str | None:
    """One sentence when the series' competition record cannot be read where the driver looks for it."""
    p = competition_path(s)
    if p is None:
        return None
    if not p.is_file():
        return (f"competition_record {s['competition_record']}: no file at {p.resolve()} (a relative path is read "
                "relative to the series file's directory; copy the record with the series file or give its full path)")
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"competition_record {p}: not readable ({e})"
    if not isinstance(rec, dict) or rec.get("schema") != "eo-competition/1":
        return f"competition_record {p}: not an eo-competition/1 record"
    return None


def state_problem(st) -> str | None:
    """One sentence when a state.json that parses is not a series state: an object with an object of matches, each
    match an object with an integer tries count."""
    if not isinstance(st, dict):
        return f"not a series state (a JSON object; it holds a {type(st).__name__})"
    ms = st.get("matches", {})
    if not isinstance(ms, dict):
        return "its matches are not a JSON object of match numbers"
    for k, r in ms.items():
        if not str(k).isdigit():
            return f"its match {k!r} is not a match number"
        if not isinstance(r, dict):
            return f"its match {k} is not a JSON object"
        if "tries" in r and not _int(r["tries"]):
            return f"its match {k} has no integer tries"
    return None


def read_state(sp: Path) -> dict:
    """state.json read and checked (state_problem), or a one-line SeriesError."""
    try:
        st = json.loads(Path(sp).read_text())
    except OSError as e:
        raise SeriesError(f"{sp}: not readable ({e.strerror or e})") from None
    except ValueError as e:
        raise SeriesError(f"{sp}: not readable ({e})") from None
    why = state_problem(st)
    if why:
        raise SeriesError(f"{sp}: {why}; restore it from a copy, or use a new state directory")
    return st


def records_without_state(d: Path) -> list[str]:
    """What a state directory holds of a series although its state.json is missing (fixtures/, manifests/,
    series.log)."""
    d = Path(d)
    out = [n for n in ("fixtures", "manifests") if (d / n).is_dir() and any((d / n).iterdir())]
    if (d / "series.log").is_file() and (d / "series.log").stat().st_size:
        out.append("series.log")
    return out


def valid_runs_of_match(runs_dir: Path, series_id: str, k: int) -> tuple[list[str], int]:
    """(the run ids of judged valid Runs in RUNS_DIR whose Fixture is match K of series SERIES_ID (its labels), the
    number of fixture.json files that could not be read)."""
    from framework.run import canon  # noqa: PLC0415
    out, unread = [], 0
    for fx in sorted(Path(runs_dir).glob("*/fixture.json")):
        f = canon.read_json(fx)
        if not isinstance(f, dict):
            unread += 1
            continue
        lab = f.get("labels") or {}
        if lab.get("series") != series_id or str(lab.get("match")) != str(k):
            continue
        for r in sorted(fx.parent.glob("run-*/run.json")):
            rec = canon.read_json(r) or {}
            if rec.get("state") == "judged" and (rec.get("outcome") or {}).get("valid"):
                out.append(rec.get("run_id") or str(r.parent))
    return out, unread


def competition_for(s: dict, task, ents: dict) -> dict | None:
    """The series' eo-competition/1 record (its brief goes into every seat's instruction), with this series' Task,
    entrants and pair filled in."""
    p = competition_path(s)
    if p is None:
        return None
    why = competition_problem(s)
    if why:
        raise SeriesError(why)
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec = dict(rec)
    rec["tasks"] = [{"equivalence_class": task.key, "ref": {"key": task.key, "release": task.release}}]
    rec["entrants"] = [{"entrant": ev.entrant, "entry": ev.ref} for _, ev in sorted(ents.items())]
    sched = dict(rec.get("schedule") or {})
    sched["params"] = dict(sched.get("params") or {}, pairs=[[ents[n].entrant for n in sorted(ents)]])
    rec["schedule"] = sched
    if not (s.get("seeds") or {}).get("hidden"):     # a dev-seed series is ad hoc: its seats are never told otherwise
        rec["official"] = False
    return rec                               # its "official" decides the brief's "(official results)" line


def manifest(fixture_dir: Path, out: Path) -> int:
    rows = []
    for p in sorted(x for x in fixture_dir.rglob("*") if x.is_file()):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        rows.append(f"{h.hexdigest()}  {p.relative_to(fixture_dir)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(rows) + "\n")
    tmp.replace(out)
    return len(rows)


def write_atomic(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def sealed_runs(runs_dir: Path, fixture_id: str) -> list[dict]:
    """The Runs of one Fixture that carry a final verdict (state "judged"), oldest first. A Run record exists from its
    creation with outcome.valid false, so only the judged state says the outcome is a result; a Run left created,
    running or sealing is no result, and a refused one is no try. A Run left sealed with its verdict.json written (the
    driver died between the two) is completed from that verdict first (runner.finish_judging): it is the result."""
    from framework.run import canon, carry, runner  # noqa: PLC0415
    d = Path(runs_dir) / fixture_id
    out = []
    for r in sorted(d.glob("run-*"), key=lambda x: int(x.name[4:]) if x.name[4:].isdigit() else 0):
        try:                           # a record or verdict that cannot be read stops here: never a silent replay
            if (runner.read_record_file(r / "run.json") or {}).get("state") == "sealed":
                runner.finish_judging(r, carry.SnapshotStore(Path(runs_dir) / "_snapshots"))
        except runner.RunnerError as e:
            raise SeriesError(f"{e} (series stopped: the operator decides)") from None
        rec = canon.read_json(r / "run.json")
        if rec and rec.get("state") == "judged" and rec.get("outcome") is not None:
            out.append(dict(rec, _dir=str(r)))
    return out


def running_jobs(runs_dir: Path, fixture_id: str) -> list[tuple]:
    """(run_id, job id, scheduler) of each Run of the Fixture that a backend submitted as a job (platform/events.jsonl:
    job_submitted) and whose record never got past running: its driver died (SIGHUP on a dropped ssh session, an OOM
    kill, a reboot) without cancelling or collecting it, so the job may still be playing the match."""
    from framework.run import canon  # noqa: PLC0415
    out = []
    for r in sorted((Path(runs_dir) / fixture_id).glob("run-*")):
        rec = canon.read_json(r / "run.json") or {}
        if rec.get("state") not in ("created", "provisioning", "running", "sealing"):
            continue
        jobs = []
        try:
            for line in (r / "platform" / "events.jsonl").read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict) and e.get("ev") == "job_submitted" and e.get("job"):
                    jobs.append((str(e["job"]), e.get("scheduler")))
        except OSError:
            continue
        if jobs:
            out.append((rec.get("run_id") or r.name, *jobs[-1]))
    return out


def promote(runs_dir: Path, run: dict) -> None:
    """Make a judged valid Run's carry-out snapshots advanceable, as the Runner does right after judging (idempotent):
    a driver that died between the verdict and that step leaves the next match's carry-in otherwise refused."""
    from framework.run import carry  # noqa: PLC0415
    if run.get("state") != "judged" or not (run.get("outcome") or {}).get("valid"):
        return
    store = carry.SnapshotStore(Path(runs_dir) / "_snapshots")
    for c in (run.get("carry") or {}).values():
        if c.get("out_candidate") and c.get("carried", True) and store.meta(c["out_candidate"]) is not None:
            store.mark_advanceable(c["out_candidate"], run["run_id"])


def lock_dir(d: Path):
    """An exclusive lock on DIR/.lock (the open file; closing it releases the lock), or a one-line SeriesError."""
    f = open(Path(d) / ".lock", "a+", encoding="utf-8")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.seek(0)
        holder = f.read().strip() or "another process"
        f.close()
        raise SeriesError(f"{d}: another driver holds this state directory ({holder}); wait for it or stop it "
                          "first") from None
    f.seek(0)
    f.truncate()
    f.write(f"pid {os.getpid()} on {os.uname().nodename}\n")
    f.flush()
    return f


def driver_alive(d: Path) -> bool:
    """Whether a driver holds the state directory's lock now (a state "running" without one is stale)."""
    lk = Path(d) / ".lock"
    if not lk.is_file():
        return False
    with open(lk, "a+", encoding="utf-8") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
        return False


def retry(state_dir: Path, k: int, note: str | None = None) -> str:
    """Clear match k's tries so the next run plays it again (a no_result, void or stopped match whose voids came from
    the operator's side: a broken backend, a missing image). Every later match that has started is cleared with it,
    so the lines are played again from match k on; that is refused when any of them holds a valid verdict (a written
    verdict stays final, and a valid match is never cleared) or a Fixture not reconciled yet. Returns one line."""
    d = Path(state_dir)
    sp = d / "state.json"
    if not sp.is_file():
        raise SeriesError(f"no series state in {d} (no state.json)")
    try:
        f = lock_dir(d)
    except OSError as e:
        raise SeriesError(f"{d}: the state directory cannot be written ({e.strerror or e})") from None
    try:
        st = read_state(sp)
        rec = (st.get("matches") or {}).get(str(k))
        if rec is None:
            raise SeriesError(f"match {k}: not started in {d}; nothing to clear")
        if rec.get("status") == "valid":
            raise SeriesError(f"match {k} is valid ({rec.get('run_id')}); a valid match is never played again")
        if rec.get("pending"):
            raise SeriesError(f"match {k} has a Fixture whose result is not recorded yet ({rec['pending']}); start "
                              "the series again first, so its Runs are reconciled (a valid one is adopted)")
        later = sorted((kk for kk, r in st["matches"].items()
                        if int(kk) > k and (r.get("status") or r.get("history") or r.get("pending"))), key=int)
        valid_later = [kk for kk in later if st["matches"][kk].get("status") == "valid"]
        if valid_later:
            raise SeriesError(f"match {k}: later matches {valid_later} hold a valid verdict, played on the lines "
                              "without it; a written verdict stays final, so match "
                              f"{k} cannot be played again under them; to play this line again, start a new series")
        pend_later = [kk for kk in later if st["matches"][kk].get("pending")]
        if pend_later:
            raise SeriesError(f"match {k}: later matches {pend_later} have a Fixture whose result is not recorded yet; "
                              "start the series again first, so its Runs are reconciled")
        cleared = []
        for kk in [str(k)] + later:          # K and every later match (none holds a valid verdict): played again
            r = st["matches"][kk]
            was = {"status": r.get("status"), "tries": r.get("tries", 0)}
            for x in ("status", "pending", "pending_error", "run_dir", "run_id", "manifest_files", "not_started_stops"):
                r.pop(x, None)
            r["tries"] = 0
            r.setdefault("history", []).append({"reset": True, "was": was, "note": note or "",
                                                "with_match": k if kk != str(k) else None, "ended": time.time()})
            cleared.append((kk, was))
        st["status"] = "reset"
        st.pop("valid_matches", None)
        st.pop("error", None)
        write_atomic(sp, json.dumps(st, indent=1, sort_keys=True) + "\n")
        with open(d / "series.log", "a", encoding="utf-8") as lf:
            for kk, was in cleared:
                lf.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + f"match {kk}: tries cleared (was {was['status']}, "
                         f"{was['tries']} tries){' with match ' + str(k) if kk != str(k) else ''}"
                         f"{': ' + note if note else ''}\n")
    finally:
        f.close()
    kk0, was0 = cleared[0]
    more = f"; later matches {[kk for kk, _ in cleared[1:]]} cleared with it (none held a valid verdict)" \
        if len(cleared) > 1 else ""
    return (f"match {k}: cleared (was {was0['status'] or 'pending'}, {was0['tries']} tries){more}; the next run plays "
            "it")


# --------------------------------------------------------------------------------------------------- the driver
class Series:
    def __init__(self, s: dict, state_dir: Path, runs_dir: Path, backend_factory, *, options: dict | None = None,
                 credentials: list | None = None, log=None, runner_kw: dict | None = None,
                 abandon_running: bool = False, abandon_unverified: bool = False, job_state=None):
        self.s, self.dir, self.runs_dir = s, Path(state_dir), Path(runs_dir)
        self.abandon_running = bool(abandon_running)  # --abandon-running: a Run left running counts as no result,
        self.abandon_unverified = bool(abandon_unverified)  # once its job is gone (asked: job_state; or, when the
        self.job_state = job_state                    # scheduler cannot tell, --abandon-unverified)
        self.backend_factory = backend_factory        # credentials rows (seat-bound) -> a backend
        self.options = dict(options or {})
        self.credentials = list(credentials or [])    # [{"entrant", "var", "file", "from"}]
        self.runner_kw = dict(runner_kw or {})
        self.state_p, self.log_p = self.dir / "state.json", self.dir / "series.log"
        self._log = log
        self._lock = None

    def log(self, *a):
        line = time.strftime("%Y-%m-%dT%H:%M:%S ") + " ".join(map(str, a))
        with open(self.log_p, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self._log:
            self._log(line)

    def lock(self) -> None:
        """One driver per state directory: an exclusive lock on DIR/.lock, held until the process ends."""
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._lock = lock_dir(self.dir)
        except OSError as e:
            raise SeriesError(f"{self.dir}: the state directory cannot be written ({e.strerror or e}): give a "
                              "--state directory you can write") from None

    def unlock(self) -> None:
        if self._lock:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def load_state(self, inputs: dict | None = None) -> dict:
        """The recorded state; with `inputs`, refused unless the series file, Task release and entries are the ones
        it started with (a state written before inputs were recorded takes them now)."""
        if self.state_p.is_file():
            st = read_state(self.state_p)
            if st.get("series") != self.s["id"]:
                raise SeriesError(f"{self.state_p} belongs to series {st.get('series')}, not {self.s['id']}: use a "
                                  "new state directory")
            old = st.get("inputs")
            if inputs is not None and old is None and st.get("matches"):
                raise SeriesError(f"{self.state_p}: a state with matches but no recorded inputs (an older driver's): "
                                  "its series file, Task and entries cannot be checked; use a new state directory")
            if inputs is not None and old is not None and old != inputs:
                what = [k for k in ("series_sha256", "task", "entries", "competition_sha256")
                        if old.get(k) != inputs.get(k)]
                names = {"series_sha256": "the series file", "task": "the Task release", "entries": "the entries",
                         "competition_sha256": "the competition record's content"}
                verb = "differs" if len(what) == 1 else "differ"
                raise SeriesError(f"{self.state_p}: {', '.join(names[w] for w in what)} {verb} from the ones this "
                                  "series started with; a changed series is a new series (a new state directory)")
            return st
        held = records_without_state(self.dir)
        if held:
            raise SeriesError(f"{self.dir}: state.json is missing, but this directory holds a series' records "
                              f"({', '.join(held)}): restore state.json, or use a new --state directory (a new state "
                              "here would play every match again)")
        return {"schema": "eo-series-state/1", "series": self.s["id"], "matches": {}}

    def save(self, st: dict):
        write_atomic(self.state_p, json.dumps(st, indent=1, sort_keys=True) + "\n")

    def reconcile(self, k: int, rec: dict) -> Path | None:
        """A try recorded as started but never finished (the driver died between starting the Run and saving its
        result): a valid sealed Run of that Fixture is adopted (never played twice), sealed void Runs count the try,
        no sealed Run at all does not count it. Returns the run directory when adopted."""
        fid = rec.get("pending")
        for rid, jid, sched in (running_jobs(self.runs_dir, fid) if fid else []):
            if not self.abandon_running:
                raise SeriesError(
                    f"match {k}: Run {rid} may still be running as {sched or 'scheduler'} job {jid}: its driver stopped "
                    f"without collecting it, and a second Run would play the match beside it. Cancel it (scancel {jid}) "
                    "or let it end; once the job is gone, start the same command again with --abandon-running (that "
                    "Run then counts as no result and the match is played again from the same carry-in)")
            try:
                state = str(self.job_state(jid, sched)) if self.job_state else "UNKNOWN"
            except Exception:  # noqa: BLE001  (the submit side unreachable: nothing known)
                state = "UNKNOWN"
            if state in ("PENDING", "RUNNING", "SUSPENDED"):
                raise SeriesError(f"match {k}: --abandon-running, but job {jid} of Run {rid} is still {state} per the "
                                  f"scheduler: the job must be gone first (scancel {jid}, then wait until squeue no "
                                  "longer lists it)")
            if state != "DONE" and not self.abandon_unverified:
                raise SeriesError(f"match {k}: --abandon-running, but the scheduler cannot tell whether job {jid} of Run "
                                  f"{rid} is gone ({state}): the job must be gone; check it yourself (squeue -j {jid}) "
                                  "and add --abandon-unverified")
        fid = rec.pop("pending", None)
        errored = rec.pop("pending_error", None)
        if not fid:
            return None
        runs = sealed_runs(self.runs_dir, fid)
        last = runs[-1] if runs else None
        if last and (last.get("outcome") or {}).get("valid"):
            rec["tries"] = int(rec.get("tries", 0)) + 1
            run_dir = Path(last["_dir"])
            promote(self.runs_dir, last)
            rec.setdefault("history", []).append({"fixture": fid, "valid": True, "runs": [r.get("run_id") for r in runs],
                                                  "faults": [], "ended": time.time(), "recovered": True})
            rec.update(status="valid", run_dir=str(run_dir), run_id=last.get("run_id"))
            self.log(f"match {k}: the pending Fixture {fid} has a sealed valid Run {last.get('run_id')}: adopted")
            return run_dir
        if runs and not errored:
            rec["tries"] = int(rec.get("tries", 0)) + 1
            rec["status"] = "void"
            rec.setdefault("history", []).append({"fixture": fid, "valid": False, "runs": [r.get("run_id") for r in runs],
                                                  "ended": time.time(), "recovered": True})
            self.log(f"match {k}: the pending Fixture {fid} ended void (sealed Runs only): that try counts")
        else:
            rec.setdefault("history", []).append({"fixture": fid, "valid": False, "unfinished": True,
                                                  "ended": time.time()})
            self.log(f"match {k}: the pending Fixture {fid} left no judged Run: that try does not count")
        return None

    def run_dir_of(self, run: dict) -> Path:
        return self.runs_dir / run["fixture"]["id"] / f"run-{run['attempt']}"

    def faults_of(self, run: dict) -> list[str]:
        from framework.run import canon  # noqa: PLC0415
        v = canon.read_json(self.run_dir_of(run) / "verdict.json") or {}
        return [f"{f.get('class')}:{f.get('code')}" for f in v.get("faults") or []]

    def never_started(self, run: dict) -> bool:
        """A judged void Run whose match never started (no match_start in its timeline) and whose every fault is the
        platform's and the whole match's (a provisioning error, a world that would not start): an infrastructure
        outage. A fault scoped to a seat or a side (platform:no_session, a seat whose harness or login never comes up;
        a no-show) is that entrant's problem and counts as a try, as before."""
        from framework.run import canon  # noqa: PLC0415
        if (run.get("outcome") or {}).get("valid") or "match_start" in (run.get("timeline") or {}):
            return False
        v = canon.read_json(self.run_dir_of(run) / "verdict.json") or {}
        faults = v.get("faults") or []
        return bool(faults) and all(f.get("class") == "platform" and f.get("scope", "match") == "match"
                                    and not f.get("seat") for f in faults)

    def commit_valid(self, k: int, rec: dict, st: dict, run_dir: Path) -> None:
        """Record a valid match before anything else can fail, then its manifest."""
        self.save(st)
        if not (self.dir / "manifests" / f"m{k}.sha256").is_file() or rec.get("manifest_files") is None:
            rec["manifest_files"] = manifest(run_dir.parent, self.dir / "manifests" / f"m{k}.sha256")
            self.save(st)

    def run(self) -> int:
        self.lock()
        try:
            return self._run()
        finally:
            self.unlock()

    def _run(self) -> int:
        from framework.run import canon, entries, runner  # noqa: PLC0415
        s = self.s
        task = resolve_task(s["task"])
        probs = hidden_problems(s, task)
        if probs:
            raise SeriesError("seeds.hidden: " + "; ".join(probs))
        if "persistent" not in (task.continuity if isinstance(task.continuity, (list, tuple)) else [task.continuity]):
            raise SeriesError(f"{task.key}: not a persistent Task (continuity {task.continuity})")
        ents = resolve_entries(s, self.runs_dir / "_entries")
        options = dict(self.options)
        options["series_feed"] = s.get("series_feed", "on")
        options.setdefault("save_everything", bool(s.get("save_everything", True)))
        comp = competition_for(s, task, ents)
        if comp:
            options["competition"] = comp
        inputs = inputs_of(s, task, ents)
        st = self.load_state(inputs)
        if (self.dir / "STOP").exists():
            st["status"] = "stopped_by_operator"
            self.save(st)
            self.log(f"series {s['id']}: the STOP file {self.dir / 'STOP'} is present; remove it (rm "
                     f"{self.dir / 'STOP'}) and start the same command again to go on")
            return EXIT_STOP_FILE
        st.setdefault("inputs", inputs)
        rd = str(self.runs_dir.resolve())
        if "runs_dir" not in st and any((r.get("history") or r.get("pending") or r.get("status"))
                                        for r in (st.get("matches") or {}).values()):
            raise SeriesError(f"{self.state_p}: this series has started but its state does not record its Runs "
                              "directory, so another directory could play its matches again: refused. Check where "
                              "its Runs are, add \"runs_dir\": \"<that directory>\" to state.json, and start again")
        if st.setdefault("runs_dir", rd) != rd:
            raise SeriesError(f"{self.state_p}: this series' Runs are in {st['runs_dir']}, not {rd}: resume with "
                              f"--runs-dir {st['runs_dir']} (another runs directory would play its matches again)")
        st.update(status="running", task=dict(inputs["task"]), started_by=os.uname().nodename)
        self.save(st)
        self.log(f"series {s['id']}: {task.key}, {s['matches']} matches, feed {options['series_feed']}")
        prev_dir = None
        max_tries = int(s.get("max_tries") or 2)
        for k in range(1, s["matches"] + 1):
            rec = st["matches"].setdefault(str(k), {"tries": 0})
            had_pending = "pending" in rec
            adopted = self.reconcile(k, rec)
            if adopted:
                self.commit_valid(k, rec, st, adopted)
            elif had_pending:
                self.save(st)
            if rec.get("status") == "valid":
                prev_dir = Path(rec["run_dir"])
                if rec.get("manifest_files") is None:          # a valid match whose manifest was never written
                    self.commit_valid(k, rec, st, prev_dir)
                continue
            if rec.get("status") == "no_result":
                continue
            seat_names = seats_of(s, k, list(task.seats))
            while True:
                if (self.dir / "STOP").exists():
                    st["status"] = "stopped_by_operator"
                    self.save(st)
                    self.log(f"match {k}: STOP file, the series stops before it (rm {self.dir / 'STOP'} and start the "
                             "same command again to go on)")
                    return EXIT_STOP_FILE
                if rec["tries"] >= int(rec.get("max_tries") or max_tries):
                    if s.get("no_result", "skip") == "stop":
                        st["status"] = "stopped"
                        self.save(st)
                        self.log(f"match {k}: {rec['tries']} void tries, series stopped")
                        return EXIT_STOPPED
                    rec["status"] = "no_result"
                    self.save(st)
                    self.log(f"match {k}: {rec['tries']} void tries: no_result, skipped (the lines keep their last "
                             "valid match)")
                    break
                held, unread = valid_runs_of_match(self.runs_dir, s["id"], k)   # before EVERY new Fixture: never
                if held:                                                       # a match beside a valid Run of it
                    raise SeriesError(
                        f"match {k}: {self.runs_dir} already holds a valid Run of match {k} of series {s['id']} "
                        f"({held[0]}) that this state does not record (a lost or older state.json): it is never "
                        "played beside it; restore the state.json this series last wrote, or use a new --runs-dir "
                        "(a replayed series)" + (f"; {unread} fixture.json file(s) there could not be read"
                                                 if unread else ""))
                if unread:
                    self.log(f"match {k}: {unread} fixture.json file(s) in {self.runs_dir} could not be read; "
                             "they were not looked at for a valid Run of this match")
                rec["attempts"] = int(rec.get("attempts", rec["tries"])) + 1
                fixture = make_fixture(s, k, task, ents, seat_names, prev_dir)
                write_atomic(self.dir / "fixtures" / f"{s['id']}-m{k}-t{rec['attempts']}.json",
                             json.dumps(fixture, indent=1, sort_keys=True) + "\n")
                rec.update(seats=seat_names, fixture=fixture["fixture_id"], pending=fixture["fixture_id"],
                           started=time.time(), carry_from=str(prev_dir) if prev_dir else None)
                self.save(st)
                self.log(f"match {k} of {s['matches']} try {rec['tries'] + 1}: fixture {fixture['fixture_id']}, seats "
                         + ", ".join(f"{x}={n}" for x, n in sorted(seat_names.items())))
                creds = [{"seat": next(x for x, n in seat_names.items() if n == c["entrant"]),
                          **{kk: c[kk] for kk in ("var", "file", "from")}}
                         for c in self.credentials if c["entrant"] in seat_names.values()]
                try:
                    r = runner.Runner(self.backend_factory(creds), runs_dir=self.runs_dir, options=options,
                                      **self.runner_kw)
                    runs = r.run(fixture)
                except KeyboardInterrupt as e:  # SIGTERM / SIGINT (RunnerInterrupted, or a stop during the
                    # Runner's wait after a refusal, or after the verdict: a plain KeyboardInterrupt). A Run of this
                    # Fixture judged valid before the stop is the match's result (adopted now, never replayed); a void
                    # or unstarted one is the operator's interrupt, not a try.
                    rec["pending_error"] = True
                    adopted = self.reconcile(k, rec)
                    st["status"] = "interrupted"
                    if adopted:
                        self.commit_valid(k, rec, st, adopted)
                        self.log(f"match {k}: stopped by the operator ({e}) after its Run was judged valid: that Run "
                                 "is the match's result; start the same command again to go on")
                        return EXIT_INTERRUPTED
                    rec["status"] = "void"
                    rec.setdefault("history", []).append({"fixture": fixture["fixture_id"], "valid": False,
                                                          "interrupted": True, "ended": time.time()})
                    self.save(st)
                    self.log(f"match {k}: stopped by the operator ({e}); the try does not count; start the same "
                             "command again to play the match from the same carry-in")
                    return EXIT_INTERRUPTED
                except Exception as e:  # noqa: BLE001  (RunnerError, a backend that cannot be made, docker missing)
                    # no judged Run came back: not a try. The pending Fixture stays, so a Run it sealed is still found
                    # on the next start (a valid one adopted; a void one not counted: pending_error).
                    cause = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
                    rec["pending_error"] = True
                    st.update(status="error", error=f"match {k}: {cause}")
                    rec.setdefault("history", []).append({"fixture": fixture["fixture_id"], "valid": False,
                                                          "error": cause, "ended": time.time()})
                    self.save(st)
                    self.log(f"match {k}: stopped by an error that is no match result ({cause}); the try does not "
                             "count; fix the cause and start the same command again")
                    return EXIT_ERROR
                judged = [x for x in runs if x.get("state") == "judged"]
                if runs and not judged:         # refused before the start (admission, pre-start check): no match
                    rec["pending_error"] = True
                    cause = "the Run was refused before it started (see the runner's lines above)"
                    st.update(status="error", error=f"match {k}: {cause}")
                    rec.setdefault("history", []).append({"fixture": fixture["fixture_id"], "valid": False,
                                                          "refused": True, "error": cause, "ended": time.time()})
                    self.save(st)
                    self.log(f"match {k}: {cause}; the try does not count; fix the cause and start the same command "
                             "again")
                    return EXIT_ERROR
                runs = judged
                if not any(x["outcome"]["valid"] for x in runs) and all(self.never_started(x) for x in runs):
                    # every Run of this try ended before its match started, on a platform fault (a provisioning
                    # error, a container that would not start): an infrastructure outage, no try. The pending Fixture
                    # stays (pending_error), so the next start plays the match again from the same carry-in.
                    rec["pending_error"] = True
                    rec["not_started_stops"] = int(rec.get("not_started_stops", 0)) + 1
                    faults = sorted({f for x in runs for f in self.faults_of(x)})
                    cause = (f"Run {runs[-1]['run_id']} ended before its match started ({', '.join(faults) or 'a platform '
                             'fault'}): an infrastructure fault, not a match result")
                    if rec["not_started_stops"] >= NOT_STARTED_WARN:
                        cause += (f"; this match has now stopped {rec['not_started_stops']} times in a row before its "
                                  "start: the infrastructure is still failing (check the site, its images and its "
                                  "nodes before starting again)")
                    st.update(status="error", error=f"match {k}: {cause}")
                    rec.setdefault("history", []).append({"fixture": fixture["fixture_id"], "valid": False,
                                                          "not_started": True, "faults": faults,
                                                          "runs": [x["run_id"] for x in runs], "ended": time.time()})
                    self.save(st)
                    self.log(f"match {k}: {cause}; the try does not count; fix the cause and start the same command "
                             "again")
                    return EXIT_ERROR
                rec.pop("pending", None)
                rec.pop("not_started_stops", None)          # a try counted: the outage run of this match is over
                rec["tries"] += 1
                last = runs[-1] if runs else None
                valid = bool(last and last["outcome"]["valid"])
                run_dir = (self.runs_dir / last["fixture"]["id"] / f"run-{last['attempt']}") if last else None
                verdict = (canon.read_json(run_dir / "verdict.json") or {}) if run_dir else {}
                faults = [f"{f.get('class')}:{f.get('code')}" for f in verdict.get("faults") or []]
                rec.setdefault("history", []).append({"fixture": fixture["fixture_id"], "valid": valid,
                                                      "runs": [x["run_id"] for x in runs], "faults": faults,
                                                      "ended": time.time()})
                self.log(f"match {k} try {rec['tries']}: valid {valid}" + (f", {last['run_id']}" if last else "")
                         + (f", faults {', '.join(faults)}" if faults and not valid else ""))
                if valid:
                    rec.update(status="valid", run_dir=str(run_dir), run_id=last["run_id"], manifest_files=None)
                    self.commit_valid(k, rec, st, run_dir)
                    prev_dir = run_dir
                    break
                rec["status"] = "void"
                self.save(st)
        valid = sum(1 for r in st["matches"].values() if r.get("status") == "valid")
        need = max(1, int(s["matches"]) - 1)
        st.pop("error", None)
        st.update(status="done" if valid >= need else "void", valid_matches=valid)
        self.save(st)
        self.log(f"series {s['id']}: {st['status']} ({valid} of {s['matches']} matches valid; at least {need} needed)")
        return EXIT_DONE if st["status"] == "done" else EXIT_VOID


# ------------------------------------------------------------------------------------------------------ the CLI
def entrant_credentials(specs, names) -> list[dict]:
    """--credential NAME:VAR=FILE[:VARIABLE] -> [{"entrant", "var", "file", "from"}] (paths and names only)."""
    out = []
    for spec in specs or []:
        name, _, rest = spec.partition(":")
        var, _, fv = rest.partition("=")
        m = re.fullmatch(r"(.+?)(?::([A-Za-z_][A-Za-z0-9_]*))?", fv)
        if name not in names or not var or not m:
            raise SeriesError(f"--credential {spec!r}: NAME:VAR=FILE[:VARIABLE] with NAME one of {names}")
        out.append({"entrant": name, "var": var, "file": m.group(1), "from": m.group(2) or var})
    return out


def main(argv=None, prog: str | None = None) -> int:
    ap = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("check", "plan"):
        q = sub.add_parser(c)
        q.add_argument("series")
    q = sub.add_parser("run")
    q.add_argument("series")
    q.add_argument("--state", required=True)
    q.add_argument("--runs-dir", default=None)
    q.add_argument("--backend", default="compose", choices=("compose", "apptainer"))
    q.add_argument("--scheduler", default=None, choices=("slurm", "local"))
    q.add_argument("--site", default=None)
    q.add_argument("--credential", action="append", default=None)
    q.add_argument("--env-file", default=None)
    q.add_argument("--entry-record", action="append", default=None)
    q.add_argument("--preflight", default=None, choices=("official", "dev"))
    q.add_argument("--video", action="store_true")
    q.add_argument("--abandon-running", action="store_true",
                   help="a Run left running as a job by a driver that died: count it as no result; the job must be "
                        "gone (scancel it first): the scheduler is asked, and a job still listed is refused")
    q.add_argument("--abandon-unverified", action="store_true",
                   help="with --abandon-running, when the scheduler cannot tell whether the job is gone: you checked "
                        "it yourself (squeue -j JOB)")
    q = sub.add_parser("status")
    q.add_argument("--state", required=True)
    q.add_argument("--json", action="store_true")
    q = sub.add_parser("retry")
    q.add_argument("--state", required=True)
    q.add_argument("--match", type=int, required=True)
    q.add_argument("--note", default=None)
    a = ap.parse_args(argv)
    try:
        return _main(a)
    except SeriesError as e:
        print(f"series: {e}", file=sys.stderr)
        return EXIT_REFUSED


def _main(a) -> int:
    if a.cmd == "retry":
        print(retry(Path(a.state), a.match, a.note))
        return 0
    if a.cmd == "status":
        sp = Path(a.state) / "state.json"
        if not sp.is_file():
            raise SeriesError(f"no series state in {a.state} (no state.json); start a series there with: "
                              f"./eo series run SERIES.json --state {a.state}")
        st = read_state(sp)
        status = st.get("status")
        if status == "running" and not driver_alive(Path(a.state)):
            status = "stopped (no driver holds the state directory: the last one ended without recording how; start "
            status += "the same run command again)"
        if a.json:
            print(json.dumps(dict(st, driver_alive=driver_alive(Path(a.state))), indent=1, sort_keys=True))
        else:
            print(f"series {st.get('series')}: {status}" + (f" ({st['error']})" if st.get("error") else "")
                  + (f" ({st['valid_matches']} valid)" if "valid_matches" in st else "")
                  + ("  [STOP file present]" if (Path(a.state) / "STOP").exists() else ""))
            for k, r in sorted((st.get("matches") or {}).items(), key=lambda x: int(x[0])):
                print(f"  match {k}: {r.get('status', 'pending')} tries {r.get('tries')} "
                      + ", ".join(f"{x}={n}" for x, n in sorted((r.get("seats") or {}).items()))
                      + (f"  {r['run_id']}" if r.get("run_id") else ""))
        return 0
    s = load(Path(a.series))
    if a.cmd == "check":
        probs = check_resolved(s)
        if probs:
            raise SeriesError(f"{a.series}: " + "; ".join(probs))
        print(f"{a.series}: ok ({s['id']}, {s['matches']} matches; the file, its Task and its entries)")
        for w in warnings(s):
            print(f"{a.series}: note: {w}")
        return 0
    task = resolve_task(s["task"])
    if a.cmd == "plan":
        print(json.dumps(plan(s, list(task.seats)), indent=1))
        return 0
    runs_dir = Path(a.runs_dir or os.environ.get("EO_RUNS_DIR") or REPO / "runs").resolve()
    os.environ["EO_RUNS_DIR"] = str(runs_dir)
    if a.entry_record:
        from framework.cli import _keep_entry_records  # noqa: PLC0415
        _keep_entry_records(a.entry_record)
    if s.get("save_everything", True):
        os.environ.setdefault("EO_SAVE_EVERYTHING", "1")
    names = [e["name"] for e in s["entrants"]]
    creds = entrant_credentials(a.credential, names)
    from framework.run import credperm  # noqa: PLC0415
    why = credperm.check(credperm.files_of(a.env_file, creds))
    if why:
        raise SeriesError(why)

    def backend_factory(rows):
        from framework.backends import make  # noqa: PLC0415
        if a.backend == "apptainer":
            return make("apptainer", site=a.site, scheduler=a.scheduler, env_file=a.env_file, credentials=rows,
                        keep=False, video=a.video)
        return make("compose", keep=False, video=a.video, env_file=a.env_file, credentials=rows)
    opts = {"preflight_mode": a.preflight} if a.preflight else {}

    def job_state(jid, scheduler):
        """A job's state from the site's scheduler (the consolidated poll): PENDING | RUNNING | SUSPENDED | DONE |
        UNKNOWN; UNKNOWN without an apptainer site."""
        if a.backend != "apptainer":
            return "UNKNOWN"
        from framework.backends import apptainer_site as asite  # noqa: PLC0415
        site = asite.Site.load(a.site, scheduler=a.scheduler or scheduler)
        return asite.Scheduler(site, asite.Transport(site)).state(str(jid))
    from framework.run import runner  # noqa: PLC0415
    runner.stop_on_signals()
    return Series(s, Path(a.state), runs_dir, backend_factory, options=opts, credentials=creds,
                  log=lambda line: runner.say(line), abandon_running=a.abandon_running,
                  abandon_unverified=a.abandon_unverified, job_state=job_state).run()


if __name__ == "__main__":
    sys.exit(main())
