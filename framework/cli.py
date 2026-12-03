"""The `eo` command line (`eo run --task … --entry …` makes an ad-hoc Fixture and hands it to
the Runner). Subcommands of the other framework packages register themselves: a module framework/<pkg>/cli.py with
register(subparsers) is picked up here, so no package edits this file to add its own.

    eo run --task TASK --entry ENTRY [--entry ENTRY ...] [--backend compose|harbor|apptainer] [--seed N] [--first SIDE]
           [--scheduler slurm|local] [--site SITE.toml]
           [--persistent [--carry-from RUN_ID]] [--max-runs N] [--grace S] [--level L] [--slowdown S]
           [--inject-fault FAULT@SECONDS] [--runs-dir DIR] [--keep] [--video] [--env-file FILE]
           [--credential SEAT:VAR=FILE[:VARIABLE] ...] [--seat-env SEAT:VAR=VALUE ...] [--json]
    eo run --fixture FIXTURE.json [--backend compose|harbor] [--runs-dir DIR] [--env-file FILE] [--credential ...]
           [--competition-record FILE] [--entry-record FILE ...] [--preflight official|dev] [--json]
                                     a sealed fixture as it is (an official one: hidden seed, official pre-start
                                     check, frozen release; nothing of it can be overridden). A Competition's
                                     fixture played away from its state directory: --competition-record gives the
                                     Runner the competition's definition (its brief in every seat's instruction,
                                     Part B in `game rules`, as `eo comp run` does), --entry-record the eo-entry/1
                                     records its seats name (entries outside players/players.toml), --preflight dev
                                     an explicit dev-mode pre-start check (waivable rows waived and recorded: the
                                     result is unofficial)
    eo show RUN_DIR|RUN_ID           the Run record, its verdict and its evidence check (exit 1 when verdict.json
                                     disagrees with the record)
    eo analyze RUN_DIR [--compare RUN_DIR...]   post-match analysis (analysis.json + analysis.md; eo run writes it
                                     after every Run unless --no-analysis)
    eo fixture FIXTURE.json          validate a fixture against its task (no run)
    eo collect RUN_DIR|RUN_ID [--site SITE.toml] [--keep]
                                     collect what a Run's collect could not (a copy or a carry-out that failed even
                                     after the retries): the backend kept the remote run directory for it
                                     (remote_kept.json); removed once everything is here. A Persistent line goes on
                                     from such a Run only after this succeeded.

Entries: a players/players.toml id (oracle, opus, ...), an Entry ID (oracle@v1) or an eo-entry/1 JSON file; one per
entrant seat in the task's seat order, one for every seat, one per entrant side, or SEAT=ENTRY / SIDE=ENTRY.
Ad-hoc fixtures use the task's public dev seeds only (default: the first) and their results are unofficial.
A path the command cannot read or write (a missing file, a read-only runs directory): one line on stderr, exit 1 or 2
(EO_TRACEBACK=1 shows where).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

PACKAGES = ("task", "entry", "world", "judge", "competition", "analyze", "ckpt", "growth", "series")


def _public_entry_ids() -> list[str]:
    """The entries a newcomer is meant to use: players/players.toml's board entrants and built-in players (its
    sections' headers), not its test seats and earlier configurations."""
    import re  # noqa: PLC0415
    p = Path(__file__).resolve().parents[1] / "players" / "players.toml"
    out, keep = [], False
    try:
        lines = p.read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        if line.startswith("# ") and line[2:3].isupper() and ":" in line:
            keep = line[2:].startswith(("Board entrants", "Built-in players"))
        m = re.match(r'^id\s*=\s*"([^"]+)"', line)
        if m and keep:
            out.append(m.group(1))
    return out


def _resolve_entry(entries_mod, spec: str):
    try:
        return entries_mod.resolve(spec)
    except KeyError:
        pub = _public_entry_ids()
        raise SystemExit(f"eo run: no entry {spec!r} in players/players.toml"
                         + (f"; for example {', '.join(pub)}" if pub else "")
                         + " (every row: python3 players/players.py list)") from None
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"eo run: entry {spec!r}: {str(e).splitlines()[0][:200]}") from None


def _resolve_task(tasks_mod, ref: str):
    try:
        return tasks_mod.resolve(ref)
    except FileNotFoundError:
        raise SystemExit(f"eo run: no task {ref!r}: a directory name under tasks/ (ls tasks/), its task key "
                         "(taskspec.json task_key), or an Athlete task key such as soccer-hsl-duel-athlete (written on "
                         "demand into build/tasks/; every task: python3 tools/generate.py machine)") from None
    except ValueError as e:
        raise SystemExit(f"eo run: task {ref!r}: {str(e).splitlines()[0][:200]}") from None


def _assign(task, specs: list[str], entries_mod) -> dict:
    seats, sides = list(task.seats), task.sides
    named = [s for s in specs if "=" in s]
    if named and len(named) != len(specs):
        raise SystemExit("eo run: give every --entry as SEAT=ENTRY / SIDE=ENTRY, or none of them")
    out = {}
    if named:
        for spec in named:
            k, _, v = spec.partition("=")
            if k in seats:
                out[k] = v
            elif k in set(sides.values()):
                out.update({s: v for s in seats if sides.get(s) == k})
            else:
                raise SystemExit(f"eo run: {k} is neither a seat {seats} nor a side of {task.key}")
    elif len(specs) == len(seats):
        out = dict(zip(seats, specs))
    elif len(specs) == 1:
        out = {s: specs[0] for s in seats}
    elif len(specs) == len(task.side_ids) - len(task.platform_sides):
        ent_sides = [x for x in task.side_ids if x not in {p["side"] for p in task.platform_sides}]
        by_side = dict(zip(ent_sides, specs))
        out = {s: by_side[sides[s]] for s in seats}
    else:
        raise SystemExit(f"eo run: {task.key} has entrant seats {seats}: give one entry per seat, one for all, "
                         f"one per side, or SEAT=ENTRY")
    missing = [s for s in seats if s not in out]
    if missing:
        raise SystemExit(f"eo run: no entry for seat(s) {missing}")
    return {s: _resolve_entry(entries_mod, out[s]) for s in seats}


def _sealed_fixture(a):
    """`eo run --fixture FILE`: a sealed Fixture (eo-fixture/1 JSON, e.g. an official one a Competition wrote) as it
    is. Nothing of it can be changed here: the options that would (seed, first side, persistence, level, slowdown,
    reruns) are refused; an official one also takes no grace, wall-cap or fault-injection override."""
    from framework.run import fixture as fx, tasks  # noqa: PLC0415
    if a.task or a.entry:
        raise SystemExit("eo run: --fixture runs the sealed fixture as it is; drop --task / --entry")
    fixed = [n for n in ("seed", "first", "carry_from", "series_of", "max_runs", "level", "slowdown")
             if getattr(a, n) is not None] + (["persistent"] if a.persistent else [])
    if fixed:
        raise SystemExit(f"eo run: --fixture is sealed; these options would change it: {', '.join(fixed)}")
    try:
        f = fx.load(Path(a.fixture))
    except fx.FixtureError as e:
        raise SystemExit(f"eo run: {e}") from e
    if f.get("kind") == "official":
        over = [n for n in ("grace", "wall_cap", "inject_fault", "seat_env") if getattr(a, n)]
        if over:
            raise SystemExit(f"eo run: an official fixture runs under its Task's conditions; drop {', '.join(over)}")
    try:
        task = tasks.resolve(f"{f['task']['key']}@{f['task']['release']}")
    except (KeyError, FileNotFoundError, ValueError) as e:
        raise SystemExit(f"eo run: the fixture's task: {e}") from e
    probs = fx.validate(f, task)
    if probs:
        raise SystemExit("eo run: the fixture does not validate: " + "; ".join(probs))
    return f, task


def _keep_entry_records(paths) -> list:
    """--entry-record FILE|DIR: every eo-entry/1 record in the files (a directory: its *.json files) kept in the
    Runner's Entry store (<runs>/_entries, by digest), so a fixture's EntryRef resolves to exactly that record: how an
    entrant that players/players.toml does not list (a new model, a frozen entry from elsewhere) plays a sealed
    fixture. A record whose entry_digest does not match its content is refused."""
    if not paths:
        return []
    from framework.run import entries, runner  # noqa: PLC0415
    files = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.json")) if p.is_dir() else [p]
    kept = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise SystemExit(f"eo run: --entry-record {f}: {e}") from e
        for rec in data if isinstance(data, list) else [data]:
            if not (isinstance(rec, dict) and rec.get("schema") == "eo-entry/1"):
                continue
            try:
                ev = entries.from_record(rec)
            except ValueError as e:
                raise SystemExit(f"eo run: --entry-record {f}: {e}") from e
            kept.append(entries.keep(ev, runner.runs_root() / "_entries"))
    if not kept:
        raise SystemExit(f"eo run: --entry-record: no eo-entry/1 record in {', '.join(map(str, paths))}")
    return kept


def _competition_record(path: str, fixture: dict) -> dict:
    """--competition-record FILE|STATE_DIR: the eo-competition/1 definition the fixture belongs to (a JSON or YAML file
    holding it, or a competition state directory's competition.json). A sealed official fixture names its competition:
    the record must be that one. An ad-hoc fixture takes only a definition with official false (its brief then tells
    the seats about the series; the result stays unofficial)."""
    p = Path(path)
    if p.is_dir():
        p = p / "competition.json"
    try:
        from framework.competition import records as recs  # noqa: PLC0415
        found = [r for r in recs.load_file(p) if r.get("schema") == "eo-competition/1"]
    except ImportError:
        found = [r for r in [json.loads(p.read_text(encoding="utf-8"))] if r.get("schema") == "eo-competition/1"]
    except (OSError, ValueError) as e:
        raise SystemExit(f"eo run: --competition-record {p}: {e}") from e
    if len(found) != 1:
        raise SystemExit(f"eo run: --competition-record {p}: {len(found)} eo-competition/1 records (one is needed)")
    rec = found[0]
    if fixture.get("kind") == "official":
        if rec.get("competition_id") != fixture.get("competition"):
            raise SystemExit(f"eo run: --competition-record is {rec.get('competition_id')}, the fixture belongs to "
                             f"{fixture.get('competition')}")
    elif rec.get("official"):
        raise SystemExit("eo run: an ad-hoc fixture takes only a competition record with official: false")
    return rec


def cmd_run(a) -> int:
    import os  # noqa: PLC0415
    from framework.run import canon, entries, fixture as fx, runner, tasks  # noqa: PLC0415
    if a.runs_dir:
        rd = Path(a.runs_dir).resolve()
        try:
            rd.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise SystemExit(f"eo run: cannot make the runs directory {rd} ({e.strerror}): give a writable --runs-dir")
        if not os.access(rd, os.W_OK | os.X_OK):
            raise SystemExit(f"eo run: the runs directory {rd} is not writable: give a writable --runs-dir")
        os.environ["EO_RUNS_DIR"] = str(rd)
    if getattr(a, "carry_from", None) and not a.persistent:
        raise SystemExit("eo run: --carry-from continues a Persistent line: give --persistent with it")
    _keep_entry_records(a.entry_record)
    if a.fixture:
        fixture, task = _sealed_fixture(a)
        return _execute(a, fixture, task, None)
    if not a.task or not a.entry:
        raise SystemExit("eo run: give --task and --entry (an ad-hoc fixture), or --fixture FILE (a sealed one)")
    task = _resolve_task(tasks, a.task)
    ents = _assign(task, a.entry, entries)
    runs_dir = runner.runs_root()
    for ev in ents.values():
        entries.keep(ev, runs_dir / "_entries")
    overrides = {}
    if a.level is not None:
        overrides["RCB_LEVEL"] = a.level
    if a.slowdown is not None:
        overrides["RCB_SLOWDOWN"] = a.slowdown
    carry_in = None
    codes = None
    continuity = "persistent" if a.persistent else "fresh"
    if a.persistent:
        if a.carry_from:
            prev = _load_run(a.carry_from, runs_dir)
            from framework.run import carry  # noqa: PLC0415
            adv = carry.advanceable(prev)
            prev_fx = canon.read_json(runs_dir / prev["fixture"]["id"] / "fixture.json") or {}
            carry_in = {}
            for s in task.seats:
                failed = ((prev.get("carry") or {}).get(s) or {}).get("out_failed")
                if failed:
                    raise SystemExit(f"eo run: {prev['run_id']}: seat {s}'s carry-out was not collected ({failed}); "
                                     f"the line cannot go on without it. Collect it first: "
                                     + ((prev.get("remote_kept") or {}).get("retry") or f"eo collect {a.carry_from}"))
                if s not in adv:
                    raise SystemExit(f"eo run: {prev['run_id']} has no advanceable snapshot for seat {s} "
                                     "(only a valid Run's snapshots advance)")
                pc = (prev_fx.get("carry_in") or {}).get(s) or {}
                pos = int(pc.get("position", 0)) + 1
                carry_in[s] = {"line": pc.get("line") or f"adhoc-{s}", "position": pos,
                               "of": max(pos, int(pc.get("of") or 0), a.series_of or 0),
                               "snapshot": adv[s], "from_run": prev["run_id"]}
            # a line keeps its code: the seats see the same opponent under the same alias match after
            # match (drawn once, at the line's first match; never derived from a name)
            codes = {s: c for s, c in (prev_fx.get("codes") or {}).items() if s in task.seats} or None
        else:
            carry_in = {s: {"line": f"adhoc-{s}-{ents[s].entrant}", "position": 1, "of": a.series_of or 1,
                            "snapshot": "empty", "from_run": None} for s in task.seats}
    rerun = dict(fx.DEFAULT_RERUN)
    if a.max_runs:
        rerun["max_runs"] = a.max_runs
    try:
        fixture = fx.make(task, ents, seed=a.seed, first=a.first, continuity=continuity, carry_in=carry_in,
                          codes=codes, rerun=rerun, created_by="cli", overrides=overrides or None,
                          draws=bool(getattr(a, "draws", False)))
    except fx.FixtureError as e:
        raise SystemExit(f"eo run: {e}") from e
    return _execute(a, fixture, task, ents)


def _execute(a, fixture: dict, task, ents) -> int:
    """Hand the fixture to the Runner on the chosen backend and print each Run's outcome."""
    from framework.backends import make  # noqa: PLC0415
    from framework.run import canon, credperm, runner  # noqa: PLC0415
    why = credperm.check(credperm.files_of(a.env_file, a.credential))
    if why:
        raise SystemExit(f"eo run: {why}")
    opts = {"keep": a.keep, "video": a.video}
    if a.backend == "harbor":
        backend = make("harbor", env_file=a.env_file)
    elif a.backend == "compose":
        backend = make("compose", **opts, env_file=a.env_file, credentials=_credentials(a.credential))
    elif a.backend == "apptainer":
        backend = make("apptainer", site=a.site, scheduler=a.scheduler, env_file=a.env_file,
                       credentials=_credentials(a.credential), **opts)
    else:
        backend = make(a.backend, **opts)
    ropts = {}
    if getattr(a, "competition_record", None):
        ropts["competition"] = _competition_record(a.competition_record, fixture)
    if getattr(a, "preflight", None):
        ropts["preflight_mode"] = a.preflight
        if a.preflight == "dev" and fixture["kind"] == "official":
            print("eo run: --preflight dev: unmet waivable rows of the pre-start check are waived and recorded; the "
                  "result is unofficial", file=sys.stderr, flush=True)
    if a.seat_env:
        from framework.run.legacy import seat_env_of  # noqa: PLC0415
        ropts["seat_env"] = seat_env_of(a.seat_env)
    if a.grace is not None:
        ropts["grace_s"] = a.grace
    if a.wall_cap is not None:
        ropts["wall_cap_s"] = a.wall_cap
    if a.float_mode is not None:
        ropts["float_mode"] = a.float_mode
    inject = []
    for f in a.inject_fault or []:
        name, _, after = f.partition("@")
        inject.append({"fault": name, "after_s": float(after or 60), "attempts": [1]})
    r = runner.Runner(backend, options=ropts)
    seed = fixture["seed"]

    def who(s: str) -> str:
        if ents and s in ents:
            return ents[s].entry_id
        ref = fixture["seats"][s]
        return str(ref.get("entry") if isinstance(ref, dict) else ref)
    seats = ", ".join(f"{s}={who(s)} ({fixture['codes'][s]})" for s in fixture["seats"])
    kind = "official" if fixture["kind"] == "official" else "ad-hoc, unofficial"
    print(f"fixture {fixture['fixture_id']} ({kind}): task {task.key} release {task.release}, seed "
          + (f"dev {seed.get('value')}" if seed.get("kind") == "dev" else f"hidden {seed.get('ref')}")
          + f", seats {seats}", flush=True)
    runner.stop_on_signals()
    try:
        runs = r.run(fixture, inject=inject)
    except runner.RunnerError as e:
        raise SystemExit(f"eo run: {e}") from e
    except KeyboardInterrupt as e:
        print(f"eo run: stopped ({e})", file=sys.stderr)
        return 130
    rows = []
    for rec in runs:
        v = canon.read_json(runner.runs_root() / rec["fixture"]["id"] / f"run-{rec['attempt']}" / "verdict.json") or {}
        rows.append({"run_id": rec["run_id"], "state": rec["state"], "valid": rec["outcome"]["valid"],
                     "rerun": rec["outcome"]["rerun"], "winner": v.get("winner"),
                     "scores": {s: (x or {}).get("score") for s, x in (v.get("sides") or {}).items()},
                     "faults": [f"{f['class']}:{f['code']}" for f in v.get("faults") or []],
                     "official": (v.get("official") or {}).get("eligible"),
                     "remote_kept": (rec.get("remote_kept") or {}).get("retry"),
                     "dir": str(runner.runs_root() / rec["fixture"]["id"] / f"run-{rec['attempt']}")})
    if a.json:
        print(json.dumps({"fixture": fixture["fixture_id"], "runs": rows}, indent=1))
    else:
        for x in rows:
            print(f"{x['run_id']}: {x['state']} valid={x['valid']} winner={x['winner']} scores={x['scores']} "
                  f"faults={x['faults']} rerun={x['rerun']} "
                  f"{'official' if x['official'] else 'unofficial'}  {x['dir']}")
            if x["remote_kept"]:
                print(f"  {x['run_id']}: not everything was collected; the remote run directory is kept. Retry: "
                      f"{x['remote_kept']}")
    if not getattr(a, "no_analysis", False):
        _analyze_runs([x["dir"] for x in rows])
    return 0 if rows and rows[-1]["valid"] else 1


def _analyze_runs(dirs) -> None:
    """After every Run: its post-match analysis (analysis.json + analysis.md, framework/analyze) next to it. An
    analysis that fails never changes the Run or the exit code."""
    try:
        from framework.analyze.cli import run_one  # noqa: PLC0415
    except ImportError:
        return
    for d in dirs:
        try:
            run_one(d)
            print(f"analysis: {d}/analysis.md", file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"analysis: {d}: failed ({type(e).__name__}: {e})", file=sys.stderr)


def _credentials(specs) -> list:
    """--credential SEAT:VAR=FILE[:VARIABLE] -> [{"seat", "var", "file", "from"}]: seat SEAT's metering proxy gets
    VAR from FILE (its VARIABLE, default VAR). Only the path and the names are kept; docker compose reads the value."""
    import re  # noqa: PLC0415
    out = []
    for spec in specs or []:
        seat, _, rest = spec.partition(":")
        var, _, fv = rest.partition("=")
        m = re.fullmatch(r"(.+?)(?::([A-Za-z_][A-Za-z0-9_]*))?", fv)
        if not (seat and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", var or "") and m):
            raise SystemExit(f"eo run: --credential {spec!r}: expected SEAT:VAR=FILE[:VARIABLE]")
        out.append({"seat": seat, "var": var, "file": m.group(1), "from": m.group(2) or var})
    return out


def _find_run(ref: str, runs_dir: Path) -> Path:
    """A Run directory from RUN_DIR, FIXTURE/run-N or a fixture directory (its last Run), as a path or under the runs
    directory (a leading runs/ is the runs directory itself)."""
    cands = [Path(ref)]
    rel = Path(ref)
    if rel.parts and not rel.is_absolute() and rel.parts[0] == Path(runs_dir).name:
        rel = Path(*rel.parts[1:]) if len(rel.parts) > 1 else Path(".")
    cands.append(Path(runs_dir) / rel)
    for c in cands:
        if (c / "run.json").is_file():
            return c
        runs = sorted((x for x in c.glob("run-*") if (x / "run.json").is_file()),
                      key=lambda x: int(x.name[4:]) if x.name[4:].isdigit() else 0) if c.is_dir() else []
        if runs:
            return runs[-1]
    return cands[-1]


def _load_run(ref: str, runs_dir: Path) -> dict:
    from framework.run import canon  # noqa: PLC0415
    p = _find_run(ref, runs_dir)
    d = canon.read_json(p / "run.json")
    if not d:
        raise SystemExit(f"eo: no Run {ref} ({p})")
    return d


def _run_dir(ref: str) -> Path:
    from framework.run import runner  # noqa: PLC0415
    p = _find_run(ref, runner.runs_root())
    if not (p / "run.json").is_file():
        raise SystemExit(f"eo: no Run {ref} ({p})")
    return p


def cmd_collect(a) -> int:
    """eo collect: backend.retry_collect on the Run's kept remote run directory (runner.late_collect)."""
    from framework.backends import make  # noqa: PLC0415
    from framework.run import canon, runner  # noqa: PLC0415
    rd = _run_dir(a.run)
    kept = canon.read_json(rd / "remote_kept.json")
    if not isinstance(kept, dict):
        raise SystemExit(f"eo collect: {rd}: nothing kept (no remote_kept.json): its collect left nothing behind")
    try:
        backend = make(kept.get("backend") or "apptainer", site=a.site or kept.get("site"),
                       scheduler=kept.get("scheduler"), keep=a.keep)
        out = runner.late_collect(rd, backend)
    except RuntimeError as e:             # BackendError, the site's SiteError
        raise SystemExit(f"eo collect: {e}") from e
    if out.get("already"):
        print(f"{rd}: already collected ({(out.get('remote_kept') or {}).get('collected_at')})")
        return 0
    print(json.dumps({"run": str(rd), "collected": out["collected"],
                      "failed": [{"what": r["what"], "error": r.get("error")} for r in out["failed"]],
                      "carry_out": {s: o.get("digest") for s, o in (out.get("carry_out") or {}).items()},
                      "remote_removed": out.get("removed")}, indent=1))
    return 1 if out["failed"] else 0


def cmd_show(a) -> int:
    from framework.run import canon, evidence, record, runner  # noqa: PLC0415
    d = _load_run(a.run, runner.runs_root())
    p = _find_run(a.run, runner.runs_root())        # the Run directory whose run.json was read (anywhere)
    v = canon.read_json(p / "verdict.json") or {}
    rp, ep = record.validate(d), evidence.verify(p)
    vp = verdict_problems(d, v, p)
    if getattr(a, "json", False):
        print(json.dumps({"run": d, "verdict": {k: v.get(k) for k in ("valid", "termination", "winner", "ranking",
                                                                       "faults", "official", "checks")},
                          "record_problems": rp, "evidence_problems": ep, "verdict_problems": vp}, indent=1))
        return 1 if vp else 0
    print("\n".join(show_summary(d, v, p, rp, ep, canon.read_json(p.parent / "fixture.json") or {}, vp)))
    return 1 if vp else 0


def verdict_problems(d: dict, v: dict, p: Path) -> list[str]:
    """Where verdict.json and the Run record disagree (a judged Run whose verdict file is missing, unreadable, of
    another Run, or of the other validity); [] when they agree or the Run has no verdict yet."""
    if d.get("state") != "judged":
        return [f"verdict.json exists but the record says {d.get('state')}"] if v and d.get("state") != "sealed" \
            else []
    if not v:
        return ["the record says judged but verdict.json is missing or unreadable"
                + (" (it exists)" if (p / "verdict.json").exists() else "")]
    out = []
    if v.get("run_id") not in (None, d.get("run_id")):
        out.append(f"verdict.json is for {v.get('run_id')}")
    if bool(v.get("valid")) != bool((d.get("outcome") or {}).get("valid")):
        out.append(f"verdict.json says {'valid' if v.get('valid') else 'void'}, the record says "
                   f"{'valid' if (d.get('outcome') or {}).get('valid') else 'void'}")
    return out


def _read_json(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def show_summary(d: dict, v: dict, p: Path, record_problems: list, evidence_problems: list,
                 fx: dict | None = None, verdict_problems: list | None = None) -> list[str]:
    """`eo show`'s first screen: the result, its validity and faults, the seats, where the files are."""
    sides = v.get("sides") or {}
    score = "  ".join(f"{s} {(x or {}).get('score')}" for s, x in sides.items()) or "none"
    faults = ", ".join(f"{f.get('class')}:{f.get('code')}" for f in v.get("faults") or []) or "none"
    fx = fx or {}
    seats = ", ".join(f"{s}={((c or {}).get('entry') if isinstance(c, dict) else c)}"
                      for s, c in sorted((fx.get("seats") or {}).items())) or \
        ", ".join(f"{s}={e}" for x in sides.values() for s, e in sorted(((x or {}).get("entries") or {}).items()))
    gone = _read_json(p / "platform" / "abandoned.json")
    if gone and not v:                              # its driver ended; the next driver closed it (eo comp run)
        by = gone.get("by") or {}
        result = (f"abandoned: its driver ended with the Run {gone.get('state_left') or d.get('state')}; closed at "
                  f"{gone.get('at')} by pid {by.get('pid')} on {by.get('host')} ({gone.get('checked')}); not an "
                  "attempt of the fixture")
    elif not v:
        result = f"no verdict (state {d.get('state')})"
    else:
        result = (f"{'valid' if v.get('valid') else 'VOID'}, {v.get('termination')}, winner {v.get('winner')}, "
                  f"score {score}")
    task = fx.get("task") or {}
    return [f"run      {d.get('run_id')}  (state {d.get('state')}, attempt {d.get('attempt')})",
            f"result   {result}",
            f"faults   {faults}",
            f"seats    {seats}",
            f"task     {task.get('key', '?')}  release {str(task.get('release') or d.get('task_release') or '?')[:19]}..."
            f"  seed {fx.get('seed')}",
            f"checks   record {'ok' if not record_problems else '; '.join(map(str, record_problems))[:200]}, "
            f"evidence {'ok' if not evidence_problems else '; '.join(map(str, evidence_problems))[:200]}, "
            f"verdict {'agrees with the record' if not verdict_problems else 'DISAGREES: ' + '; '.join(verdict_problems)}",
            f"files    {p}/  (run.json, verdict.json, evidence.json, world/, seats/; `eo show --json` prints the "
            "record and the verdict)"]


def cmd_fixture(a) -> int:
    from framework.run import fixture as fx, tasks  # noqa: PLC0415
    try:
        f = fx.load(Path(a.fixture))
    except fx.FixtureError as e:
        raise SystemExit(f"eo fixture: {e}") from None
    probs = fx.validate(f, tasks.resolve(f["task"]["key"]))
    print(json.dumps({"fixture": f.get("fixture_id"), "problems": probs}, indent=1))
    return 1 if probs else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="eo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run an ad-hoc fixture (public dev seed, unofficial) or a sealed fixture file")
    p.add_argument("--task", default=None)
    p.add_argument("--entry", action="append", default=None)
    p.add_argument("--fixture", default=None, help="a sealed eo-fixture/1 file (e.g. an official one): run it as is")
    p.add_argument("--backend", default="compose", choices=("compose", "harbor", "apptainer"))
    p.add_argument("--scheduler", default=None, choices=("slurm", "local"),
                   help="apptainer: run the match's job under Slurm or directly on this machine (default: the site's)")
    p.add_argument("--site", default=None, help="apptainer: the site file (TOML; template "
                   "framework/backends/apptainer_site.example.toml; default $EO_APPTAINER_SITE)")
    p.add_argument("--seed", type=int, default=None, help="a public dev seed of the task (default: its first)")
    p.add_argument("--first", default=None)
    p.add_argument("--persistent", action="store_true")
    p.add_argument("--draws", action="store_true", help="the fixture allows a draw (as a round-robin fixture of a "
                   "Task with a draw point: a level match ends at full time; core 0.5.2)")
    p.add_argument("--carry-from", default=None, help="persistent: carry each seat's snapshot of this valid Run")
    p.add_argument("--series-of", type=int, default=None, help="persistent: the line's planned number of matches")
    p.add_argument("--max-runs", type=int, default=None)
    p.add_argument("--grace", type=float, default=None, help="seconds the seats live on after the match")
    p.add_argument("--wall-cap", type=float, default=None)
    p.add_argument("--float-mode", default=None, choices=("portable", "native"),
                   help="the world's float mode (default $EO_FLOAT_MODE, else portable: bit-identical across CPUs)")
    p.add_argument("--level", default=None, help="gen-1 tasks: the scripted opponent's level (unofficial)")
    p.add_argument("--slowdown", default=None, help="gen-1 tasks: a run-time slowdown (unofficial)")
    p.add_argument("--inject-fault", action="append", default=None, help="tests: kill_world@SECONDS on run 1")
    p.add_argument("--runs-dir", default=None)
    p.add_argument("--keep", action="store_true", help="compose: leave the stack up; apptainer: keep the remote run "
                   "directory and the node's scratch")
    p.add_argument("--video", action="store_true", help="render the spectator video")
    p.add_argument("--env-file", default=None, help="the credentials file of the model seats: harbor interpolates it; "
                   "compose reads each model seat's declared variables from it, each for that seat's proxy alone")
    p.add_argument("--credential", action="append", default=None, metavar="SEAT:VAR=FILE[:VARIABLE]",
                   help="compose / apptainer: seat SEAT's credential VAR from FILE (its VARIABLE, default VAR); "
                   "apptainer: FILE may be remote:PATH (a file on the site's submit side); repeatable")
    p.add_argument("--seat-env", action="append", default=None, metavar="SEAT:VAR=VALUE",
                   help="a per-seat setting of the generated compose (no secret: e.g. A:AZURE_DEPLOYMENTS=...)")
    p.add_argument("--competition-record", default=None, metavar="FILE|STATE_DIR",
                   help="the eo-competition/1 definition of the fixture's competition: its brief goes into every "
                   "seat's instruction and its Part B into `game rules` (as `eo comp run` does)")
    p.add_argument("--entry-record", action="append", default=None, metavar="FILE|DIR",
                   help="eo-entry/1 records (JSON; a directory: its *.json) kept in the Runner's Entry store first, "
                   "for entrants players/players.toml does not list; repeatable")
    p.add_argument("--preflight", default=None, choices=("official", "dev"),
                   help="the pre-start check's mode (default: official for an official fixture, else dev); dev waives "
                   "and records the waivable rows (certification, resource shape, GPU model): an unofficial result")
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-analysis", action="store_true", help="skip the post-match analysis (eo analyze) of each Run")
    p.set_defaults(f=cmd_run)
    p = sub.add_parser("show", help="a Run's result, validity, seats and files (--json: the record and the verdict)")
    p.add_argument("run")
    p.add_argument("--json", action="store_true", help="the record, the verdict and the checks as JSON")
    p.set_defaults(f=cmd_show)
    p = sub.add_parser("fixture", help="validate a fixture file")
    p.add_argument("fixture")
    p.set_defaults(f=cmd_fixture)
    p = sub.add_parser("collect", help="collect what a Run's collect left on the remote side (its kept run "
                       "directory), then remove that directory")
    p.add_argument("run", help="the Run directory or RUN_ID")
    p.add_argument("--site", default=None, help="apptainer: the site file (default: the one the Run used)")
    p.add_argument("--keep", action="store_true", help="leave the remote run directory in place after the collect")
    p.set_defaults(f=cmd_collect)
    for pkg in PACKAGES:                      # the other packages' subcommands, when they ship framework/<pkg>/cli.py
        try:
            mod = importlib.import_module(f"framework.{pkg}.cli")
        except ImportError:
            continue
        reg = getattr(mod, "register", None)
        if reg:
            reg(sub)
    return ap


def main(argv=None) -> int:
    """Exit codes: 0 done, 1 a check failed or a Run had no valid result (each command says), 2 a file or directory
    the command was given cannot be read or written (one line; EO_TRACEBACK=1 shows where)."""
    import os  # noqa: PLC0415
    a = build_parser().parse_args(argv)
    try:
        return a.f(a)
    except (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError) as e:
        if os.environ.get("EO_TRACEBACK") == "1":
            raise
        what = f"{e.strerror}: {e.filename}" if getattr(e, "filename", None) else str(e)
        print(f"eo {a.cmd}: {what}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
