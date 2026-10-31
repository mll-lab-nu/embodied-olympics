"""The old runners' entry into the Runner (tools/olympiad/run_{single,duel,team,race}.sh, run_round.py): their
command lines, kept as they were, become one Fixture run by the Runner on HarborBackend (the default; EO_BACKEND=compose
for built-in seats). The scripts keep only what touches credential files (the per-seat ChatGPT / SOL accounts, which
they export as before); everything derivable from players/players.toml (the legal entrants, the seat arguments, the
model lock, the shell markers, the route) is the Runner's.

    python3 -m framework.run.legacy --script duel --task TASK --seat A=opus --seat B=astra [--seed N|hidden:I]
        [--first A] [--level L] [--slowdown S] [--tag TAG] [--seat-env A:VAR=VALUE ...] [--env-file .env]
        [--max-runs N] [--competition NAME]

Seeds: a public dev seed of the task (its tests/contract.json official.seeds; the old scripts' default 1 is one) makes
an ad-hoc fixture; hidden:I makes an official fixture of competition NAME (--competition, else $EO_COMPETITION) bound
to the hidden pool cell of the task's format (and level), which the Runner resolves on this host. NAME must be an
existing official competition that lists the task: its state directory ($EO_COMPETITIONS_DIR/NAME, else
competitions/NAME, or NAME as a path) holds the frozen definition competition.json (`eo comp plan`); without one,
hidden:I is refused (no official fixture under a made-up competition). Any other number is refused.
The last line on stdout stays `<job>: <reward.json>` (the job: the Harbor job of the last Run, also linked as
jobs/<job>); each trial still gets its MatchRun record (tools/olympiad/matchrun.py) next to the Run record.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import canon, entries as entmod, fixture as fx, runner, tasks

REPO = Path(__file__).resolve().parents[2]


def seat_env_of(specs) -> dict:
    """--seat-env SEAT:VAR=VALUE -> {SEAT: {VAR_SEAT: VALUE}}. The old scripts name the seat's variable without the
    seat (Harbor's own --seat-env set VAR inside that seat); the Runner's seat variables are the compose file's
    per-seat names (VAR_<SEAT>, framework/run/entries.py seat_env), so the value only wins over the entry's when it
    carries the suffix (FWTEST2 10-20: LUNA_ROUTE=azure's THINK_OPENAI_ROUTE never reached THINK_OPENAI_ROUTE_A, and
    Luna ran on OpenRouter)."""
    out: dict = {}
    for spec in specs or []:
        seat, _, kv = spec.partition(":")
        k, _, v = kv.partition("=")
        if not k.endswith("_" + seat):
            k = f"{k}_{seat}"
        out.setdefault(seat, {})[k] = v
    return out


def parse(argv):
    ap = argparse.ArgumentParser(prog="framework.run.legacy")
    ap.add_argument("--script", required=True, choices=("single", "duel", "team", "race"))
    ap.add_argument("--task", required=True)
    ap.add_argument("--seat", action="append", default=[], help="SEAT=ENTRANT (players.toml id)")
    ap.add_argument("--seed", default=None)
    ap.add_argument("--first", default=None)
    ap.add_argument("--level", default=None)
    ap.add_argument("--slowdown", default=None)
    ap.add_argument("--tag", default="eo")
    ap.add_argument("--seat-env", action="append", default=[], help="SEAT:VAR=VALUE (wins over the entry's)")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--max-runs", type=int, default=int(os.environ.get("EO_MAX_RUNS", "2")))
    ap.add_argument("--watch", action="append", default=[], choices=("snapshots", "audit"),
                    help="record-only diagnostics on the Harbor job: tools/snapshot_watch.py, tools/pkg1_audit.py")
    ap.add_argument("--competition", default=os.environ.get("EO_COMPETITION") or None,
                    help="with --seed hidden:I: an existing official competition (state directory) that lists the task")
    ap.add_argument("--backend", default=os.environ.get("EO_BACKEND", "harbor"), choices=("harbor", "compose"))
    return ap.parse_args(argv)


def build_fixture(a, task):
    seats = dict(x.split("=", 1) for x in a.seat)
    if set(seats) != set(task.seats):
        raise SystemExit(f"{task.key} has seats {task.seats}: give one entrant per seat (got {sorted(seats)})")
    legal = entmod.legal_ids()
    bad = [p for p in seats.values() if p not in legal]
    if bad:
        raise SystemExit(f"unknown entrant(s) {bad}: the entrants are players/players.toml's ({', '.join(legal)})")
    ents = {s: entmod.resolve(seats[s]) for s in task.seats}
    overrides = {}
    if a.level not in (None, ""):
        overrides["RCB_LEVEL"] = str(a.level)
    if a.slowdown not in (None, ""):
        overrides["RCB_SLOWDOWN"] = str(a.slowdown)
    rerun = {"max_runs": a.max_runs, "on_faults": ["plugin", "platform", "external", "undetermined"]}
    first = a.first or (task.first_choices[0] if task.first_choices else None)
    labels = {"script": a.script, "tag": a.tag}
    seed = str(a.seed) if a.seed is not None else None
    if seed and seed.startswith("hidden:"):
        cell = task.seed_cell or task.format
        if a.level not in (None, "") and "/" not in cell:
            cell = f"{task.format}/L{a.level}"
        comp = competition_of(a.competition, task)
        return fx.make(task, ents, kind="official", competition=comp,
                       seed={"kind": "hidden", "ref": tasks.hidden_ref(cell, int(seed.split(":", 1)[1]))},
                       first=first, rerun=rerun, labels=labels, created_by=f"{a.script} (legacy runner)",
                       fixture_id=_official_id(a, task), overrides={k: v for k, v in overrides.items()
                                                                   if k != "RCB_LEVEL"} or None), ents
    if seed is not None and int(seed) not in task.dev_seeds:
        raise SystemExit(f"seed {seed}: not one of {task.key}'s public dev seeds {task.dev_seeds}; use one of them, "
                         "or hidden:I for the hidden pool")
    return fx.make(task, ents, seed=int(seed) if seed is not None else None, first=first, rerun=rerun,
                   labels=labels, created_by=f"{a.script} (legacy runner)", overrides=overrides or None), ents


def competition_of(name, task) -> str:
    """The competition id an official fixture of --seed hidden:I is made under: `name` must be an existing official
    competition (its state directory holds the frozen definition, competition.json) that lists the task; SystemExit
    otherwise, so a hidden seed is never played under a made-up competition."""
    if not name:
        raise SystemExit("--seed hidden:I makes an official fixture: name its competition with --competition NAME (or "
                         "$EO_COMPETITION), an official competition planned with `eo comp plan`")
    from framework.competition import cli as comp_cli, driver  # noqa: PLC0415
    p = Path(name)
    state = p if (p / driver.COMPETITION_FILE).is_file() else comp_cli.state_root() / str(name)
    rec = canon.read_json(state / driver.COMPETITION_FILE)
    if not isinstance(rec, dict):
        raise SystemExit(f"--seed hidden:I: no competition {name!r} (no {driver.COMPETITION_FILE} in {state}; "
                         "plan it with `eo comp plan`, or set EO_COMPETITIONS_DIR)")
    cid = str(rec.get("competition_id") or "")
    if not rec.get("official"):
        raise SystemExit(f"--seed hidden:I: competition {cid or name!r} is not official (official: false plays the "
                         "task's public dev seeds only)")
    keys = {str(((t or {}).get("ref") or {}).get("key")) for t in rec.get("tasks") or []}
    if task.key not in keys:
        raise SystemExit(f"--seed hidden:I: competition {cid!r} does not list task {task.key} ({sorted(keys)})")
    return cid


def _official_id(a, task) -> str:
    import secrets  # noqa: PLC0415
    import time  # noqa: PLC0415
    tag = "".join(c for c in str(a.tag).upper() if c.isalnum())[:8] or "LEGACY"
    sport = "".join(c for c in task.key.split("-")[0].upper() if c.isalnum())[:12]
    return f"{tag}-{sport}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{secrets.token_hex(2)}"   # <= 48 chars


def main(argv=None) -> int:
    a = parse(argv if argv is not None else sys.argv[1:])
    try:
        task = tasks.resolve(a.task)
    except (FileNotFoundError, ValueError) as e:
        print(f"no task {a.task}: {e}", file=sys.stderr)
        return 2
    fixture, ents = build_fixture(a, task)
    seat_env = seat_env_of(a.seat_env)
    from framework.backends import make  # noqa: PLC0415
    if a.env_file and all(e.builtin for e in ents.values()):
        a.env_file = None                    # built-in seats need no credentials file (and a checkout may have none)
    backend = make("harbor", env_file=a.env_file) if a.backend == "harbor" else make("compose", env_file=a.env_file)
    watchers = []
    py = sys.executable
    if "snapshots" in a.watch:
        watchers.append([py, str(REPO / "tools" / "snapshot_watch.py"), "--job-dir", "{job_dir}", "--runner-pid", "{pid}"])
    if "audit" in a.watch:
        for s in (task.seats if len(task.seats) > 1 else [None]):
            watchers.append([py, str(REPO / "tools" / "pkg1_audit.py"), "--job-dir", "{job_dir}", "--runner-pid",
                             "{pid}", *(["--seat", s] if s else [])])
    # the old scripts' matches are unofficial whatever their seed (an uncertified backend, a candidate release): the
    # pre-start check runs in dev mode (unmet certification / service guarantee waived and recorded) and the host
    # roster is not required; a void Run is rerun after the pauses the old round script made
    r = runner.Runner(backend, rerun_delay=rerun_delay, options={"seat_env": seat_env, "env_file": a.env_file,
                                                                 "watchers": watchers, "preflight_mode": "dev"})
    runner.stop_on_signals()
    try:
        runs = r.run(fixture)
    except runner.RunnerError as e:
        print(f"{e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt as e:
        print(f"stopped ({e})", file=sys.stderr)
        return 130
    last = runs[-1] if runs else {}
    run_dir = runner.runs_root() / fixture["fixture_id"] / f"run-{last.get('attempt', 1)}"
    job = None
    hdir = run_dir / "platform" / "harbor"
    jobs = sorted(p for p in hdir.glob("*") if p.is_dir()) if hdir.is_dir() else []
    if jobs:
        job = jobs[0].name
        link = REPO / "jobs" / job
        link.parent.mkdir(exist_ok=True)
        if not link.exists():
            link.symlink_to(jobs[0])
        cmd = [sys.executable, str(REPO / "tools" / "olympiad" / "matchrun.py"), "--job-dir", str(jobs[0]),
               "--task", str(task.path), "--seed-tag", _seed_tag(fixture)]
        cmd += [f"--seat={s}={ents[s].entrant}" for s in task.seats]
        if last.get("rerun_of"):
            cmd += ["--rerun-of", last["rerun_of"], "--rerun-reason", str(last.get("rerun_reason") or "")]
        subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    reward = canon.read_json(run_dir / "judge" / "legacy" / "reward.json")
    print(json.dumps({"fixture": fixture["fixture_id"], "runs": [x.get("run_id") for x in runs],
                      "valid": bool((last.get("outcome") or {}).get("valid")), "run_dir": str(run_dir)}),
          file=sys.stderr)
    print(f"{job or last.get('run_id', fixture['fixture_id'])}: {reward if reward else 'NO-REWARD'}")
    return 0


DELAYS = {"pool": 300.0, "env": 120.0, "rate": 1800.0}


def rerun_delay(verdict: dict, run: dict) -> float:
    """The pause before the rerun of a void Run (the old run_round.py's waits): the host out of docker network
    address pools 300 s, the environment not coming up 120 s, a model account at its limit (HTTP 429) 1800 s.
    EO_RERUN_DELAYS="pool=300,env=120,rate=1800" overrides; 0 = none."""
    d = dict(DELAYS)
    for kv in filter(None, os.environ.get("EO_RERUN_DELAYS", "").split(",")):
        k, _, v = kv.partition("=")
        if k in d:
            d[k] = float(v or 0)
    run_dir = runner.runs_root() / run["fixture"]["id"] / f"run-{run['attempt']}"
    text = ""
    for f in (run_dir / "platform" / "harbor.log", run_dir / "platform" / "abort.json"):
        try:
            text += f.read_text(errors="ignore")[-200000:]
        except OSError:
            pass
    if "address pools have been fully subnetted" in text or "network_address_pool" in text:
        return d["pool"]
    if "Could not resolve container for compose service" in text:
        return d["env"]
    for f in (run_dir / "world").glob("think_calls_*.jsonl"):
        if '"status": 429' in f.read_text(errors="ignore"):
            return d["rate"]
    return 0.0


def _seed_tag(f: dict) -> str:
    s = f["seed"]
    return str(s.get("value")) if s["kind"] == "dev" else f"h{tasks.parse_hidden_ref(s['ref'])[1]}"


if __name__ == "__main__":
    sys.exit(main())
