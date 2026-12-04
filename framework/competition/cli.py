"""`eo comp`: the Competition layer's command line.

    eo comp check DEF                       validate a competition definition (schema, rules, strategy) and stop
    eo comp plan DEF [--state DIR]          freeze it into a state directory, open the ledger, draw the codes, plan
                                            the fixtures and seal the playable ones
    eo comp status STATE [--public]         fixture states, runs, lines, codes (hidden with --public until revealed)
    eo comp run STATE [--runner framework|dryrun] [--backend compose|harbor|apptainer] [--max N]
                [--scheduler slurm|local] [--site SITE.toml] [--env-file FILE] [--credentials FILE] [--keep] [--video]
                                            hand playable fixtures to the Runner, record, advance, until none is left;
                                            every backend gives each seat the competition's brief in its instruction
                                            and Part B in `game rules`; apptainer: one job per fixture under the
                                            site's scheduler (the site file is the operator's, outside the repository)
    eo comp advance STATE [--runs DIR]      record results the Runner already wrote, make the next fixtures
    eo comp aggregate STATE [--public]      standings (pairwise matrix, Bradley-Terry, win rates, points) per Task
    eo comp league-stats STATE --runs DIR [--gait-replay [--repo CODE]]
                                            league_table@1: fouls, cards and gait records of every resolved fixture
                                            (world/final.json, world/gait.json of its final run) into the state's
                                            league_stats.json; --gait-replay first writes the missing gait.json files
                                            (framework/competition/gait_replay.py, docker, the code that played)
    eo comp admit STATE --entry ENTRY       admit an entrant to an open board (an Entry id or an eo-entry/1 file)
    eo comp rotate STATE GROUP              open board: switch to the next committed seed group
    eo comp close STATE                     no more fixtures; codes may be revealed (aliasing.reveal)
    eo comp control STATE --role R --id ID --task KEY@RELEASE   a control competition's definition (persistent)
    eo comp export STATE... --out DIR [--check]   every record, for the spec checker
    eo comp dryrun OUT [--check]            the demo scenario with stand-in reference players (no model, no simulator)
    eo comp define --board arena|persistent --task KEY|DIR --entrant ENTRY ... --id ID --seeds SPEC [--matches N]
                   [--format rr|rr+ko] [--seat-orders both|one] [--draws allowed|decided] [--reruns 1] [--out FILE]
                                            one release board's definition for one Task (define.py; --board
                                            open_arena = arena, olympics_championship / championship = persistent)
    eo comp taxonomy DEF|STATE [--new-style]
                                            the definition's layered taxonomy (context, continuity, format, structure,
                                            ranking; framework/competition/taxonomy.py), or the same definition
                                            written new-style (a taxonomy block in place of the versioned ids)

DEF is a JSON or YAML file holding one eo-competition/1 record (other records in the file, such as Task releases and
Entries, join the catalog). Task releases and Entries come from --records files or directories and from this
repository (tasks/<key>/ files, players/players.toml through the Runner package when present). The state directory
defaults to $EO_COMPETITIONS_DIR/<competition_id> (else competitions/<competition_id> in the repository).

Registered as `eo comp` (alias `eo competition`) by framework/cli.py; also `python3 -m framework.competition`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import canon, model, persistent as persistent_mod, records as records_mod, taxonomy as taxonomy_mod
from .ledger import LedgerError
from .driver import Driver, driver_alive, export, lock_state, release_state

REPO = Path(__file__).resolve().parents[2]


def state_root() -> Path:
    return Path(os.environ.get("EO_COMPETITIONS_DIR") or REPO / "competitions")


def _catalog(a, extra: list | None = None) -> model.Catalog:
    rs = records_mod.RecordSet(extra or [])
    for _, rec in records_mod.load_paths(getattr(a, "records", None) or []):
        rs.add(rec)
    cats = [model.RecordCatalog(rs, source="--records")]
    if not getattr(a, "no_repo", False):
        cats.append(model.RepoCatalog(REPO))
    return model.ChainCatalog(*cats)


def _out(a, data, text: str) -> None:
    if getattr(a, "json", False):
        print(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False, default=str))
    else:
        print(text)


def _driver(a) -> Driver:
    p = Path(a.state)
    if not (p / "competition.json").is_file() and (state_root() / a.state / "competition.json").is_file():
        p = state_root() / a.state
    return Driver(p, catalog=_catalog(a))


def _runner(a, d: Driver):
    if a.runner == "dryrun":
        from .dryrun import SimulatedRunner  # noqa: PLC0415
        faults = {}
        for f in a.fault or []:
            fid, _, rest = f.partition("@")
            n, _, cc = rest.partition("=")
            cls, _, code = cc.partition(":")
            faults.setdefault(fid, {})[int(n)] = (cls, code or "injected")
        return SimulatedRunner(Path(a.runs or d.dir / "runs-dryrun"), d.catalog, faults=faults,
                               void_all=set(a.void_all or []))
    from .runner_port import FrameworkRunner, load_credentials  # noqa: PLC0415
    # the competition's definition rides to the backends: they compose its brief into each seat's instruction and
    # add its Part B to `game rules` (framework/competition/brief.py; the unified instruction of 10-30)
    creds = load_credentials(a.credentials) if getattr(a, "credentials", None) else None
    from framework.run import credperm  # noqa: PLC0415
    why = credperm.check(credperm.files_of(getattr(a, "env_file", None),
                                           [c for sets in (creds or {}).values() for rows in sets for c in rows]))
    if why:
        raise SystemExit(f"eo comp run: {why}")
    recs = [i.record for i in d.entry_infos().values() if i is not None and i.record]
    return FrameworkRunner(a.backend, runs_dir=a.runs, disk=(d.comp.persistent or {}).get("disk"),
                           options={"competition": d.comp.rec}, backend_options=backend_options(a),
                           credentials=creds, entry_records=recs)


def backend_options(a) -> dict:
    """The backend's options from `eo comp run`'s flags, as `eo run` makes them (framework/cli.py _execute)."""
    kind = getattr(a, "backend", "compose")
    env_file = getattr(a, "env_file", None)
    if kind == "harbor":
        return {"env_file": env_file}
    opts = {"keep": bool(getattr(a, "keep", False)), "video": bool(getattr(a, "video", False)), "env_file": env_file}
    if kind == "apptainer":
        opts.update(site=getattr(a, "site", None), scheduler=getattr(a, "scheduler", None))
    return opts


# ------------------------------------------------------------------ commands
def cmd_check(a) -> int:
    comp, extra = model.load_competition(a.definition)
    cat = _catalog(a, extra)
    from . import validate  # noqa: PLC0415
    tasks = {r["key"]: cat.task(r) for r in comp.task_refs}
    entries = {e["entrant"]: cat.entry(e["entry"]) for e in comp.entrants}
    rep = validate.check(comp, tasks, entries)
    tx = comp.taxonomy(tasks)
    lines = [f"{comp.id}: {'ok' if rep.ok else 'NOT OK'} ({comp.strategy}, {comp.mode}, "
             f"{'official' if comp.official else 'unofficial'})", f"  taxonomy: {taxonomy_line(tx)}"]
    lines += [f"  error: {e}" for e in rep.errors] + [f"  warning: {w}" for w in rep.warnings]
    _out(a, {"competition_id": comp.id, **rep.as_dict(), "policies": comp.policies.as_dict(), "taxonomy": tx},
         "\n".join(lines))
    return 0 if rep.ok else 1


def cmd_plan(a) -> int:
    comp, extra = model.load_competition(a.definition)
    cat = _catalog(a, extra)
    state = Path(a.state) if a.state else state_root() / comp.id
    codes = dict(x.split("=", 1) for x in a.code or [])
    from . import validate  # noqa: PLC0415
    rep = validate.check(comp, {r["key"]: cat.task(r) for r in comp.task_refs},
                         {e["entrant"]: cat.entry(e["entry"]) for e in comp.entrants})
    if not rep.ok:                          # refused before the state directory is touched
        raise model.CompetitionError(f"{comp.id}: " + "; ".join(rep.errors))
    d = Driver.create(comp, state, cat)
    out = d.plan(codes=codes or None)
    st = d.state
    text = [f"{comp.id}: planned {len(out['planned'])} fixture(s), made {len(out['made'])} ({state})",
            f"  counts {st.counts()}", f"  codes {[f'{e}={st.code(e)}' for e in st.entrants()]}"]
    text += [f"  warning: {w}" for w in out["warnings"]]
    _out(a, {"state": str(state), **out, "counts": st.counts()}, "\n".join(text))
    return 0


def cmd_status(a) -> int:
    d = _driver(a)
    s = d.status(public=a.public)
    lines = [f"{s['competition_id']} ({s['strategy']}, {s['mode']}, {'official' if s['official'] else 'unofficial'}"
             f"{', closed' if s['closed'] else ''}): {s['counts']}", f"  taxonomy: {taxonomy_line(s['taxonomy'])}"]
    for f in s["fixtures"]:
        lines.append(f"  {f['fixture_id']:<16} {f['status']:<9} {f['seed']:<26} "
                     f"{' '.join(f'{k}={v}' for k, v in f['seats'].items())}  "
                     f"{' '.join(f['runs'])}  {f['summary'] or ''}".rstrip())
    for ln in s["lines"]:
        lines.append(f"  line {ln['line']}: next position {ln['position']}, carry {ln['snapshot']}, "
                     f"{ln['commits']} commit(s)")
    s["driver"] = driver_alive(d.dir)
    if s["driver"]:
        lines.append(f"  driver: running ({s['driver']})")
    elif any(f["status"] == "running" for f in s["fixtures"]):
        lines.append("  driver: none running; a fixture shown running was left by a driver that stopped: `eo comp "
                     "run` closes the Runs it left once nothing of them still plays, then plays the fixture on")
    _out(a, s, "\n".join(lines))
    return 0


def taxonomy_line(tx: dict) -> str:
    """context · continuity · format[/control] · structure · ranking[ (n attempts, no result excluded|counts 0)]."""
    fmt = (tx.get("format") or "?") + (f"/{tx['control']}" if tx.get("control") else "")
    att = tx.get("attempts") or {}
    tail = (f" ({att['n']} attempts, no result {att['no_result'].replace('_', ' ')})"
            if att.get("n") and att.get("no_result") else "")
    return " · ".join(str(x) for x in (tx.get("context"), tx.get("continuity"), fmt, tx.get("structure"),
                                       tx.get("ranking"))) + tail


def cmd_taxonomy(a) -> int:
    p = Path(a.definition)
    if p.is_dir() or not p.exists():                # a state directory or a competition id: its frozen definition
        d = _driver(argparse.Namespace(**{**vars(a), "state": a.definition}))
        comp, tasks = d.comp, d.tasks
    else:
        comp, extra = model.load_competition(p)
        cat = _catalog(a, extra)
        tasks = {r["key"]: cat.task(r) for r in comp.task_refs}
    if a.new_style:
        rec = taxonomy_mod.new_style(comp.rec, tasks)
        _out(a, rec, json.dumps(rec, indent=1, ensure_ascii=False))
        return 0
    tx = comp.taxonomy(tasks)
    _out(a, {"competition_id": comp.id, "taxonomy": tx}, f"{comp.id}: {taxonomy_line(tx)}\n"
         f"  ids: {tx['ids']['strategy']}, {tx['ids']['rule']}, {tx['ids']['mode']}"
         + (f"\n  declared: {', '.join(tx['declared'])}" if tx["declared"] else "\n  (derived: no taxonomy block)"))
    return 0


def cmd_run(a) -> int:
    d = _driver(a)
    lock = lock_state(d.dir, takeover=getattr(a, "takeover", False))   # one driver per competition (until it ends)
    if lock.taken_over:
        print(f"[comp] {d.dir}: the previous driver ({lock.taken_over}) did not end cleanly; this one takes over",
              file=sys.stderr, flush=True)
    try:
        return _run_locked(a, d, lock)
    finally:
        release_state(lock)


def _run_locked(a, d, lock) -> int:
    try:                                           # an operator stop (SIGTERM / SIGINT) reaches every running Runner:
        from framework.run.runner import stop_on_signals  # noqa: PLC0415   each tears down its stack and frees its
        stop_on_signals(cooperative=True)                 # pool-ledger booking, the Run is sealed and judged void
    except ImportError:
        pass
    if d.state.competition_id is None:
        d.plan()
    runner = _runner(a, d)
    if hasattr(runner, "claim"):                   # a guard beside the lock: one driver per fixture, and the Runs an
        runner.driver = lock.me                    # ended driver left under way closed only once nothing plays them
        runner.takeover = bool(getattr(a, "takeover", False))
        runner.abandon_running = bool(getattr(a, "abandon_running", False))
        runner.abandon_unverified = bool(getattr(a, "abandon_unverified", False))
    out = d.run(runner, max_fixtures=a.max, log=lambda m: print(f"[comp] {m}", file=sys.stderr, flush=True))
    rep = d.aggregate()
    _out(a, {**out, "standings": rep["standings"]},
         f"{d.comp.id}: ran {len(out['ran'])}, failed {len(out['failed'])}: {out['counts']}" +
         "".join(f"\n  failed {k}: {v}" for k, v in out["failed"].items()))
    return 1 if out["failed"] else 0


def cmd_advance(a) -> int:
    d = _driver(a)
    from .runner_port import DirRunner, FrameworkRunner  # noqa: PLC0415
    runner = DirRunner(a.runs) if a.runs else FrameworkRunner()
    out = d.advance(runner)
    d.aggregate()
    _out(a, out, f"{d.comp.id}: recorded {len(out['recorded'])}, planned {len(out['planned'])}, "
                 f"made {len(out['made'])}: {d.state.counts()}")
    return 0


def _table_text(rep: dict) -> str:
    lines = [f"{rep['competition_id']}: {rep['rule']} as of {rep['as_of']}"]
    for t in ([rep["ladder"]] if rep.get("ladder") else []) + rep["tables"]:
        head = f"  [{t.get('group')}{' / ' + t['seed_group'] if t.get('seed_group') else ''}] {t['rule']}"
        if t.get("fixtures"):
            head += f"  fixtures {t['fixtures']}"
        lines.append(head)
        for r in t["rows"]:
            bits = [f"{r['rank']:>2}. {r['entrant']:<20} played {r.get('played', '-')}"]
            if r.get("won") is not None:
                bits.append(f"won {r['won']}")
            if r.get("points") is not None:
                ci = r.get("points_ci95")
                bits.append(f"points {r['points']}" + (f" [{ci[0]}, {ci[1]}]" if ci else ""))
            if r.get("rating") is not None:
                bits.append(f"rating {r['rating']} ± {r.get('rating_se')}")
            if r.get("note"):
                bits.append(f"({r['note']})")
            lines.append("    " + "  ".join(bits))
        for x, row in (t.get("matrix") or {}).items():
            lines.append(f"    {x:<20} " + "  ".join(f"{y} {v}" for y, v in row.items()))
        for n in t.get("notes") or []:
            lines.append(f"    note: {n}")
    return "\n".join(lines)


def cmd_aggregate(a) -> int:
    d = _driver(a)
    rep = d.aggregate(write=not a.no_write)
    if a.public:
        rep = {**rep, "ledger": d.ledger_record(rep, public=True)}
    _out(a, rep, _table_text(rep))
    return 0


def cmd_league_stats(a) -> int:
    from . import league  # noqa: PLC0415
    d = _driver(a)
    runs = Path(a.runs)
    if a.gait_replay:
        from . import gait_replay  # noqa: PLC0415
        sport = None
        for row in d.state.ordered_rows():
            if row.status != "resolved" or not row.final_run:
                continue
            wdir = runs / row.fixture_id / row.final_run.rsplit("/", 1)[-1] / "world"
            if (wdir / "gait.json").exists() or not (wdir / "episode.jsonl").exists():
                continue
            task = d.tasks.get(row.task)
            sport = (task.taskspec or {}).get("sport") if task is not None else sport
            rc = gait_replay.docker_run(sport, wdir, Path(a.repo).resolve() if a.repo else
                                        Path(__file__).resolve().parents[2], None)
            if rc != 0:
                raise SystemExit(f"eo comp league-stats: the gait replay of {row.final_run} failed ({rc})")
    stats = league.collect(d.state, runs)
    canon.write_json(d.dir / league.LEAGUE_STATS_FILE, stats)
    gaits = sum(1 for r in stats.values() for s in r["sides"].values() if s.get("gait"))
    _out(a, {"runs": len(stats), "gait_records": gaits}, f"{d.comp.id}: league stats of {len(stats)} run(s), "
                                                          f"{gaits} side gait record(s)")
    return 0


def cmd_admit(a) -> int:
    d = _driver(a)
    p = Path(a.entry)
    if p.is_file():
        rec = records_mod.load_file(p)[0]
        ref = {"entry": rec["entry_id"], "entry_digest": rec["entry_digest"]}
        d.catalog = model.ChainCatalog(model.RecordCatalog(records_mod.RecordSet([rec])), d.catalog)
    else:
        info = d.catalog.entry({"entry": a.entry})
        if info is None:
            raise SystemExit(f"eo comp admit: Entry {a.entry} is not in the catalog (give its eo-entry/1 file)")
        ref = info.ref
    entrant = a.entrant or model.entrant_of(ref["entry"])
    out = d.admit(entrant, ref, at=a.at)
    _out(a, out, f"{d.comp.id}: admitted {ref['entry']} as {entrant} ({d.state.code(entrant)}); planned "
                 f"{len(out['planned'])}, made {len(out['made'])}")
    return 0


def cmd_rotate(a) -> int:
    d = _driver(a)
    d.rotate_seed_group(a.group)
    print(f"{d.comp.id}: seed group {a.group}")
    return 0


def cmd_close(a) -> int:
    d = _driver(a)
    d.close()
    d.aggregate()
    print(f"{d.comp.id}: closed")
    return 0


def cmd_control(a) -> int:
    d = _driver(a)
    if d.comp.mode != "persistent":
        raise SystemExit("eo comp control: controls belong to a persistent competition")
    key, _, rel = a.task.partition("@")
    task = d.tasks[d.comp.task_refs[0]["key"]]
    req = persistent_mod.control_requirements(d.comp, d.state, task)
    ref = {"key": key, "release": rel}
    rec = persistent_mod.control_definition(d.comp, d.state, task, role=a.role, competition_id=a.id, task_ref=ref,
                                            equivalence_class=a.equivalence, control_task=d.catalog.task(ref))
    if a.out:
        canon.write_json(a.out, rec)
    _out(a, {"requirements": req, "definition": rec},
         json.dumps(rec, indent=1, ensure_ascii=False) + f"\n# the {a.role} role needs: {req[a.role]}")
    return 0


def cmd_export(a) -> int:
    drivers = [Driver(Path(s), catalog=_catalog(a)) for s in a.states]
    runs = list(a.runs or [])
    runners = [_DirRecords(runs[i]) if i < len(runs) else None for i in range(len(drivers))]
    extra = [r for f in a.extra or [] for r in records_mod.load_file(f)]
    files = export(a.out, drivers, runners=runners, extra=extra)
    out = {"files": [str(f) for f in files]}
    if a.check:
        from . import checker  # noqa: PLC0415
        res = checker.run(a.out)
        out["check"] = {"errors": res["errors"], "warnings": res["warnings"]}
        print(res["output"], file=sys.stderr)
    _out(a, out, "\n".join(out["files"]))
    return 1 if out.get("check", {}).get("errors") else 0


class _DirRecords:
    """Run records the Runner wrote (<runs>/<fixture>/run-<n>/{run,evidence,verdict}.json) for an export."""

    def __init__(self, runs_dir):
        self.dir = Path(runs_dir)

    def records(self, fixture_id: str) -> list:
        out = []
        fdir = self.dir / fixture_id
        for p in sorted(fdir.glob("run-*"), key=lambda p: int(p.name.split("-")[1])) if fdir.is_dir() else []:
            for name in ("run.json", "evidence.json", "world_report.json", "verdict.json"):
                r = canon.read_json(p / name)
                if isinstance(r, dict) and r.get("schema"):
                    out.append(r)
        return out


def cmd_dryrun(a) -> int:
    from .dryrun import scenario  # noqa: PLC0415
    res = scenario(a.out_dir, check=a.check, log=lambda m: print(m, file=sys.stderr))
    summary = {cid: {"counts": s["counts"], "runs": s["runs"]} for cid, s in res["summary"].items()}
    _out(a, {"summary": summary, "check": {k: v for k, v in (res.get("check") or {}).items() if k != "output"}},
         "\n".join(f"{cid}: {s['counts']} runs={s['runs']}" for cid, s in summary.items()))
    return 1 if (res.get("check") or {}).get("errors") else 0


def cmd_define(a) -> int:
    from . import define as define_mod, validate  # noqa: PLC0415
    extra = []
    ents = []
    for e in a.entrant:
        if Path(e).is_file():
            recs = [r for r in records_mod.load_file(e) if r.get("schema") == "eo-entry/1"]
            extra += recs
            ents += [model.EntryInfo.from_record(r, source=e) for r in recs]
    cat = _catalog(a, extra)
    for e in a.entrant:
        if not Path(e).is_file():
            info = cat.entry({"entry": e})
            if info is None:
                raise SystemExit(f"eo comp define: Entry {e} is not in the catalog (give its eo-entry/1 file)")
            ents.append(info)
    try:
        from framework.run import tasks as run_tasks  # noqa: PLC0415
        view = run_tasks.resolve(a.task)
        ref = {"key": view.key, "release": view.release}
    except (ImportError, FileNotFoundError, ValueError, KeyError) as exc:
        raise SystemExit(f"eo comp define: task {a.task}: {exc}") from exc
    task = cat.task(ref)
    rec = define_mod.define(board=a.board, task=task, entrants=ents, comp_id=a.id, seeds=a.seeds, matches=a.matches,
                            seat_orders=a.seat_orders, draws=a.draws, reruns=a.reruns, concurrency=a.concurrency,
                            fmt=a.format,
                            rule=a.rule, season=a.season, title=a.title, code=a.code, official=not a.unofficial,
                            side_scores=a.side_scores)
    comp = model.Competition(rec)
    rep = validate.check(comp, {ref["key"]: task}, {e.entrant: e for e in ents})
    if a.out:
        canon.write_json(a.out, rec)
    text = [f"{rec['competition_id']}: {'ok' if rep.ok else 'NOT OK'} ({comp.strategy}, {comp.mode}, "
            f"{'official' if comp.official else 'unofficial'}){' -> ' + a.out if a.out else ''}"]
    text += [f"  error: {x}" for x in rep.errors] + [f"  warning: {x}" for x in rep.warnings]
    _out(a, {"definition": rec, **rep.as_dict()}, "\n".join(text) if a.out else
         json.dumps(rec, indent=1, ensure_ascii=False) + "\n" + "\n".join(text))
    return 0 if rep.ok else 1


# ------------------------------------------------------------------ parser
def add_commands(p: argparse.ArgumentParser) -> None:
    sub = p.add_subparsers(dest="comp_cmd", required=True)

    def common(q, state=True):
        if state:
            q.add_argument("state", help="state directory (or a competition id under $EO_COMPETITIONS_DIR)")
        q.add_argument("--records", action="append", default=None, help="record files or directories (repeatable)")
        q.add_argument("--no-repo", action="store_true", help="do not look tasks and entries up in this repository")
        q.add_argument("--json", action="store_true")

    q = sub.add_parser("check", help="validate a competition definition")
    q.add_argument("definition")
    common(q, state=False)
    q.set_defaults(comp_f=cmd_check)
    q = sub.add_parser("plan", help="freeze, open the ledger, plan and seal the playable fixtures")
    q.add_argument("definition")
    q.add_argument("--state", default=None)
    q.add_argument("--code", action="append", default=None, help="ENTRANT=Opponent-N (reproduce a published draw)")
    common(q, state=False)
    q.set_defaults(comp_f=cmd_plan)
    q = sub.add_parser("status", help="fixtures, runs, lines")
    q.add_argument("--public", action="store_true", help="hide the code table until it may be revealed")
    common(q)
    q.set_defaults(comp_f=cmd_status)
    q = sub.add_parser("run", help="hand playable fixtures to the Runner until none is left")
    q.add_argument("--runner", choices=("framework", "dryrun"), default="framework")
    q.add_argument("--backend", choices=("compose", "harbor", "apptainer"), default="compose")
    q.add_argument("--scheduler", default=None, choices=("slurm", "local"),
                   help="apptainer: run each fixture's job under Slurm or directly on this machine (default: the site's)")
    q.add_argument("--site", default=None, help="apptainer: the site file (TOML; template "
                   "framework/backends/apptainer_site.example.toml; default $EO_APPTAINER_SITE)")
    q.add_argument("--env-file", default=None, help="the credentials file of the model seats (names only are read here)")
    q.add_argument("--credentials", default=None, metavar="FILE",
                   help="compose / apptainer: each entrant's own credentials, JSON entrant -> [\"VAR=FILE[:VARIABLE]\""
                   ", ...] (or a list of such sets, used in turn); every seat gets only its entrant's")
    q.add_argument("--keep", action="store_true", help="compose: leave each stack up; apptainer: keep the remote run "
                   "directories")
    q.add_argument("--video", action="store_true", help="render the spectator video")
    q.add_argument("--runs", default=None, help="the Runner's runs directory")
    q.add_argument("--max", type=int, default=None, help="at most this many fixtures")
    q.add_argument("--fault", action="append", default=None, help="dryrun: FIXTURE@ATTEMPT=CLASS:CODE (void it)")
    q.add_argument("--void-all", action="append", default=None, help="dryrun: FIXTURE void on every attempt")
    q.add_argument("--takeover", action="store_true", help="the last driver did not end cleanly on another host and "
                   "you checked there that it no longer runs: take its competition and fixtures over")
    q.add_argument("--abandon-running", action="store_true", help="a Run its ended driver left as a scheduler job: "
                   "once the job is gone, close it as a void attempt and play on (as `eo series`)")
    q.add_argument("--abandon-unverified", action="store_true", help="with --abandon-running (or for a compose Run "
                   "when docker does not answer): you checked yourself that nothing of the left Run still runs")
    common(q)
    q.set_defaults(comp_f=cmd_run)
    q = sub.add_parser("advance", help="record results already written by the Runner; make the next fixtures")
    q.add_argument("--runs", default=None)
    common(q)
    q.set_defaults(comp_f=cmd_advance)
    q = sub.add_parser("aggregate", help="standings per Task")
    q.add_argument("--public", action="store_true")
    q.add_argument("--no-write", action="store_true")
    common(q)
    q.set_defaults(comp_f=cmd_aggregate)
    q = sub.add_parser("league-stats", help="league_table@1: fouls, cards and gait records from the match records")
    q.add_argument("--runs", required=True, help="the Runner's runs directory (<fixture>/run-<n>/world/...)")
    q.add_argument("--gait-replay", action="store_true", help="replay the matches without world/gait.json first")
    q.add_argument("--repo", default=None, help="the code that played (default: this repository)")
    common(q)
    q.set_defaults(comp_f=cmd_league_stats)
    q = sub.add_parser("admit", help="admit an entrant to an open board")
    q.add_argument("--entry", required=True, help="Entry id (entrant@vN) or an eo-entry/1 file")
    q.add_argument("--entrant", default=None)
    q.add_argument("--at", default=None, help="join time (UTC); default now")
    common(q)
    q.set_defaults(comp_f=cmd_admit)
    q = sub.add_parser("rotate", help="open board: the next committed seed group")
    q.add_argument("group")
    common(q)
    q.set_defaults(comp_f=cmd_rotate)
    q = sub.add_parser("close", help="no more fixtures")
    common(q)
    q.set_defaults(comp_f=cmd_close)
    q = sub.add_parser("control", help="a control competition of a persistent competition")
    q.add_argument("--role", required=True, choices=model.CONTROL_ROLES)
    q.add_argument("--id", required=True, help="the control competition's id")
    q.add_argument("--task", required=True, help="KEY@sha256:... of the control's Task release")
    q.add_argument("--equivalence", default=None)
    q.add_argument("--out", default=None)
    common(q)
    q.set_defaults(comp_f=cmd_control)
    q = sub.add_parser("export", help="every record of some competitions, for the spec checker")
    q.add_argument("states", nargs="+")
    q.add_argument("--out", required=True)
    q.add_argument("--runs", action="append", default=None, help="the Runner's runs directory per state, in order")
    q.add_argument("--extra", action="append", default=None, help="more record files (a Season)")
    q.add_argument("--check", action="store_true")
    q.add_argument("--records", action="append", default=None)
    q.add_argument("--no-repo", action="store_true")
    q.add_argument("--json", action="store_true")
    q.set_defaults(comp_f=cmd_export)
    q = sub.add_parser("define", help="one release board's definition for one Task")
    q.add_argument("--board", required=True, choices=("arena", "persistent", "open_arena", "olympics_championship",
                                                      "championship"),
                   help="arena (= open_arena) or persistent (= olympics_championship, championship)")
    q.add_argument("--task", required=True, help="task key or directory")
    q.add_argument("--entrant", action="append", required=True, help="Entry id or eo-entry/1 file (repeatable)")
    q.add_argument("--id", required=True, help="the competition id")
    q.add_argument("--seeds", default=None, help="indices:I,J | cell:C;indices:I | draw:REVEAL:N | dev:N,M")
    q.add_argument("--matches", type=int, default=None, help="persistent: rounds (matches per line)")
    q.add_argument("--format", default="rr", choices=("rr", "rr+ko"),
                   help="persistent duel: rr (round_robin_serial@1, --matches rounds) or rr+ko (a single round robin, "
                        "then semi-finals 1v4 2v3, final and bronze: round_robin_knockout_serial@1)")
    q.add_argument("--seat-orders", default="both", choices=("both", "one"))
    q.add_argument("--draws", default=None, choices=("allowed", "decided"),
                   help="default: the sport's own rule for a level round-robin match of a Task with a draw point "
                        "(framework/competition/schedule.py round_robin_draws: allowed for football, 3x3 "
                        "basketball and tennis, decided for American football by its overtime), else decided")
    q.add_argument("--reruns", type=int, default=1, help="reruns after a void Run (max_runs = 1 + reruns)")
    q.add_argument("--concurrency", type=int, default=None)
    q.add_argument("--rule", default=None, help="aggregation rule (default: by the Task's slots)")
    q.add_argument("--season", default=None)
    q.add_argument("--title", default=None)
    q.add_argument("--code", default=None)
    q.add_argument("--unofficial", action="store_true", help="official: false (public dev seeds)")
    q.add_argument("--side-scores", default="higher", choices=("higher", "lower"),
                   help="direction of the side scores (lower: billiards' balls left); points_table@1's score difference")
    q.add_argument("--out", default=None)
    common(q, state=False)
    q.set_defaults(comp_f=cmd_define)
    q = sub.add_parser("taxonomy", help="the layered taxonomy of a definition (or its new-style form)")
    q.add_argument("definition", help="a definition file, a state directory or a competition id")
    q.add_argument("--new-style", action="store_true", help="print the definition with a taxonomy block in place of "
                   "schedule.strategy, aggregate.rule and continuity.mode")
    common(q, state=False)
    q.set_defaults(comp_f=cmd_taxonomy)
    q = sub.add_parser("dryrun", help="the demo scenario with stand-in reference players")
    q.add_argument("out_dir")
    q.add_argument("--check", action="store_true")
    q.add_argument("--json", action="store_true")
    q.set_defaults(comp_f=cmd_dryrun)


def _dispatch(a) -> int:
    try:
        return a.comp_f(a)
    except (model.CompetitionError, records_mod.RecordError, LedgerError, FileNotFoundError) as e:
        print(f"eo comp: {e}", file=sys.stderr)
        return 2


def register(subparsers) -> None:
    """Hook for framework/cli.py: adds `comp` (alias `competition`)."""
    p = subparsers.add_parser("comp", aliases=["competition"], help="Competition: plan, run, advance, aggregate",
                              description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_commands(p)
    p.set_defaults(f=_dispatch)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="eo comp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_commands(ap)
    return _dispatch(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
