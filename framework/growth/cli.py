"""eo checkpoint: Checkpoint Evaluation, the Persistent growth re-test (framework/growth/__init__.py); `eo growth` is
the same command under its earlier name.

    eo checkpoint check [SPORT ...] [--cards DIR]     check the retest.toml files (and write the card JSON)
    eo checkpoint lines CELL_DIR ... --sport S --tree TREE [--label ENTRANT=NAME ...] --out LINES.json
    eo checkpoint lines RUN_DIR ... --runs --sport S --tree TREE --out LINES.json   (single team matches: side lines)
    eo checkpoint lines STATE_DIR --series --sport S --tree . --out LINES.json   (a series you ran with `eo series`:
                   one line per model entrant, its valid matches in order)
    eo checkpoint lines COMP_DIR --competition --sport S --tree TREE --out LINES.json   (a release competition's
                   collected fixtures: one line per entrant, its seat per match from fixture.json)
    eo checkpoint plan --lines LINES.json --out JOBS.jsonl [--config RETEST.toml | --config-dir DIR] [--tiers middle,...]
                   [--seeds 2 | 9101,9102]
                   [--drill-cases 1] [--no-drills] [--units ID,...] [--seat-cpus N]
    eo checkpoint run JOBS.jsonl ... --work DIR --sites SITES.json [--python PY]
    eo checkpoint status JOBS.jsonl ... --work DIR
    eo checkpoint collect JOBS.jsonl ... --work DIR --out RES.json [--no-events]
    eo checkpoint figs RES.json --out-dir DIR [--langs en,...]

The retest.toml of plan / collect / figs (unless --config names one) is the one of the TREE the line ran on
(config.for_tree: TREE's own file when it fits TREE's tasks and levels, else a corrected one from --config-dir /
$EO_GROWTH_CONFIG_DIR, else this tool's file when that fits): a release tree and a later one may number the
platform's levels differently.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import collect as CO, config as C, plan as P, queue as Q


def _cfg(sport_or_path):
    return C.load(sport_or_path)


def _cfg_tree(name: str, tree, explicit=None, fixes=None) -> dict:
    """config.for_tree (the module text), its notes on stderr."""
    if not tree:
        return C.load(explicit or name)
    cfg, notes = C.for_tree(name, tree, explicit, fixes)
    for n in notes:
        print(f"config: {n}", file=sys.stderr)
    print(f"config: {cfg['_path']}", file=sys.stderr)
    return cfg


def cmd_check(a) -> int:
    cfgs = C.all_configs()
    unknown = [s for s in a.sports or [] if s not in cfgs]
    if unknown:
        print(f"eo checkpoint check: no retest.toml for {', '.join(unknown)} (sports with one: "
              f"{', '.join(sorted(cfgs))})", file=sys.stderr)
        return 2
    bad = 0
    for s, c in sorted(cfgs.items()):
        if a.sports and s not in a.sports:
            continue
        errs = C.check(c)
        st = c.get("status", "filled")
        print(f"{s:20s} {st:8s} {c['kind']:5s} {'ok' if not errs else str(len(errs)) + ' problem(s)'}")
        for e in errs:
            print(f"    - {e}")
        bad += bool(errs) and st == "filled"
    if a.cards:
        names = C.dump_cards(Path(a.cards))
        print(f"card JSON: {len(names)} sport(s) -> {a.cards}")
    return 1 if bad else 0


def cmd_lines(a) -> int:
    labels = dict(x.split("=", 1) for x in a.label or [])
    try:
        if getattr(a, "series", False) or (len(a.cells) == 1 and (Path(a.cells[0]) / "state.json").is_file()):
            if len(a.cells) != 1:
                print("eo checkpoint lines: --series takes one series state directory", file=sys.stderr)
                return 2
            d = P.series_lines(a.cells[0], a.sport, a.tree, labels)
        elif a.competition:
            if len(a.cells) != 1:
                print("eo checkpoint lines: --competition takes one competition directory", file=sys.stderr)
                return 2
            d = P.competition_lines(a.cells[0], a.sport, a.tree, labels)
        else:
            d = P.runs_lines(a.cells, a.sport, a.tree, labels) if a.runs else \
                P.discover(a.cells, a.sport, a.tree, labels)
    except (OSError, ValueError, KeyError) as e:
        print(f"eo checkpoint lines: {str(e).splitlines()[0][:300] if str(e) else type(e).__name__}", file=sys.stderr)
        return 2
    if not d["lines"]:
        print("eo checkpoint lines: no line: no valid match of a model player in the given directories (built-in "
              "players are no line; a series: --series STATE_DIR; one saved program: eo replay-controller RUN "
              "--seat A --seeds 2)", file=sys.stderr)
        return 1
    Path(a.out).write_text(json.dumps(d, indent=1))
    for ln in d["lines"]:
        who = f"side {ln['side']} seats {','.join(ln['seats'])}" if ln.get("seats") else f"seat {ln['seat']}"
        if ln.get("seat") is None and ln["matches"] and isinstance(ln["matches"][0], dict):
            who = "seats " + ",".join(str(m.get("seat") or m.get("side")) for m in ln["matches"])
        print(f"{ln['id']}: {ln['label']} {who}, {len(ln['matches'])} match(es)")
    return 0 if d["lines"] else 1


def cmd_plan(a) -> int:
    lines = json.loads(Path(a.lines).read_text())
    cfg = _cfg_tree(lines["sport"], lines.get("tree"), a.config, a.config_dir)
    seeds = None
    if a.seeds:
        seeds = cfg["retest"]["seeds"][:int(a.seeds)] if a.seeds.isdigit() and len(a.seeds) < 3 else \
            [int(x) for x in a.seeds.split(",")]
    jobs = P.plan(lines, cfg, tiers=a.tiers.split(",") if a.tiers else None, seeds=seeds, drills=not a.no_drills,
                  drill_cases=a.drill_cases, units=a.units.split(",") if a.units else None,
                  seat={"cpus": a.seat_cpus} if a.seat_cpus else None)
    with open(a.out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j, sort_keys=True) + "\n")
    kinds = {}
    for j in jobs:
        kinds[j["kind"]] = kinds.get(j["kind"], 0) + 1
    print(f"{len(jobs)} job(s) {kinds} -> {a.out}")
    return 0


def cmd_run(a) -> int:
    def log(m):
        import time  # noqa: PLC0415
        print(time.strftime("%H:%M:%S ") + m, flush=True)
    return Q.run(a.jobs, a.work, a.sites, python=a.python, log=log)


def cmd_status(a) -> int:
    try:
        Q.check_plan(Path(a.work), Q.jobs_of(a.jobs))
    except Q.OtherPlan as e:
        print(f"eo checkpoint status: {e}", file=sys.stderr)
        return 2
    print(json.dumps(Q.summary(Path(a.work), a.jobs)))
    return 0


def cmd_collect(a) -> int:
    jobs = Q.jobs_of(a.jobs)
    cfg = _cfg_tree(jobs[0]["sport"], jobs[0].get("tree"), a.config, a.config_dir)
    try:
        res = CO.collect(a.jobs, a.work, cfg, events=not a.no_events)
    except Q.OtherPlan as e:
        print(f"eo checkpoint collect: {e}", file=sys.stderr)
        return 2
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(f"{len(res['rows'])} row(s), excluded {({k: len(v) for k, v in res['excluded'].items()})}, "
          f"gateway {res['gateway']}, gpu_needed {res['gpu_needed']}")
    for line, cps in res["scores"].items():
        for cp, v in cps.items():
            o = v["overall"]
            dep = res["tree"].get(line, {}).get(cp, {}).get("depth")
            print(f"  {line} {cp}: {o.get('mean')} [{o.get('lo')}, {o.get('hi')}] n={o.get('n')} depth={dep}")
    return 0


def cmd_figs(a) -> int:
    try:
        import matplotlib  # noqa: F401, PLC0415   (only the figures need it: requirements.txt does not install it)
    except ImportError:
        print("eo checkpoint figs draws with matplotlib, which requirements.txt does not install: "
              "pip install matplotlib", file=sys.stderr)
        return 2
    from . import figures as F  # noqa: PLC0415
    res = json.loads(Path(a.res).read_text())
    cfg = _cfg(a.config or (res.get("config") if res.get("config") and Path(res["config"]).is_file() else None)
               or res["sport"])
    out = Path(a.out_dir)
    for lang in a.langs.split(","):
        sfx = "" if lang == "en" else f"_{lang}"
        print(F.growth(res, out / f"growth_{res['sport']}{sfx}.png", lang))
        print(F.climb(res, cfg, out / f"climb_{res['sport']}{sfx}.png", lang))
    return 0


def register(sub) -> None:
    p = sub.add_parser("checkpoint", aliases=["growth"],
                       help="Checkpoint Evaluation: saved programs, frozen and without model access, re-tested against "
                       "fixed opponents; growth curve and capability tree (alias: growth)")
    s = p.add_subparsers(dest="growth_cmd", required=True)
    q = s.add_parser("check", help="check the retest.toml files")
    q.add_argument("sports", nargs="*")
    q.add_argument("--cards", default=None, help="also write each sport's card JSON into this directory")
    q.set_defaults(f=cmd_check)
    q = s.add_parser("lines", help="the lines of collected series cells")
    q.add_argument("cells", nargs="+")
    q.add_argument("--sport", required=True)
    q.add_argument("--tree", required=True, help="the code tree the series ran on")
    q.add_argument("--label", action="append", help="ENTRANT=display name")
    q.add_argument("--runs", action="store_true", help="the arguments are Run directories of single team matches "
                   "(one line per side and match: the team format's post-match re-test)")
    q.add_argument("--series", action="store_true", help="the argument is one series state directory of `eo series` "
                   "(also taken when the directory holds a state.json)")
    q.add_argument("--competition", action="store_true", help="the argument is one collected competition directory "
                   "of the release driver (<comp>/<fixture>/run-N): one line per entrant, seat per match")
    q.add_argument("--out", required=True)
    q.set_defaults(f=cmd_lines)
    q = s.add_parser("plan", help="lines x retest.toml -> jobs")
    q.add_argument("--lines", required=True)
    q.add_argument("--config", default=None, help="a retest.toml (default: the lines' tree's own, config.for_tree)")
    q.add_argument("--config-dir", default=None, help="corrected <name>.toml files tried after the tree's own "
                   "(default $EO_GROWTH_CONFIG_DIR)")
    q.add_argument("--out", required=True)
    q.add_argument("--tiers", default=None)
    q.add_argument("--seeds", default=None, help="the first N seeds, or a list")
    q.add_argument("--drill-cases", type=int, default=None, help="each drill: the first N cases, one seed")
    q.add_argument("--no-drills", action="store_true")
    q.add_argument("--units", default=None)
    q.add_argument("--seat-cpus", type=int, default=None)
    q.set_defaults(f=cmd_plan)
    q = s.add_parser("run", help="run jobs on the sites of a SITES file (resumable; touch WORK/STOP to drain)")
    q.add_argument("jobs", nargs="+")
    q.add_argument("--work", required=True)
    q.add_argument("--sites", required=True)
    q.add_argument("--python", default=None, help="the python that runs runjob.py in the job's tree")
    q.set_defaults(f=cmd_run)
    q = s.add_parser("status")
    q.add_argument("jobs", nargs="+")
    q.add_argument("--work", required=True)
    q.set_defaults(f=cmd_status)
    q = s.add_parser("collect", help="results -> RES.json (scores, CIs, paired differences, capability tree)")
    q.add_argument("jobs", nargs="+")
    q.add_argument("--work", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--config", default=None)
    q.add_argument("--config-dir", default=None, help="as plan's")
    q.add_argument("--no-events", action="store_true")
    q.set_defaults(f=cmd_collect)
    q = s.add_parser("figs", help="growth curve + capability climb (English text; names in each of --langs)")
    q.add_argument("res")
    q.add_argument("--out-dir", required=True)
    q.add_argument("--config", default=None)
    q.add_argument("--langs", default="en")
    q.set_defaults(f=cmd_figs)


def main(argv=None) -> int:
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser(prog="python -m framework.growth.cli")
    register(ap.add_subparsers(dest="cmd", required=True))
    a = ap.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
