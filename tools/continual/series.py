#!/usr/bin/env python3
"""One Continual Learning series: K matches of a persistent Task played back to back, each entrant keeping its
workspace from match to match (version k = the program it carried out of match k), as the v1.0.1 Wheeled Soccer
series ran. The series driver on top of the Runner and the existing backends (compose, or apptainer with Slurm or
directly on this machine); it adds no rule of its own to a match: every match is an ordinary persistent Fixture
(framework/run/fixture.py), judged and recorded by the Runner as `eo run` does.

    python3 tools/continual/series.py check  SERIES.json                  validate the series file
    python3 tools/continual/series.py plan   SERIES.json                  the matches: seats, seed kind, level
    python3 tools/continual/series.py run    SERIES.json --state DIR [--runs-dir DIR] [--backend apptainer
                                             --scheduler slurm|local --site SITE.toml] [--credential NAME:VAR=FILE[:V]]
                                             [--entry-record FILE|DIR] [--preflight dev|official] [--video]
    python3 tools/continual/series.py status --state DIR [--json]
    touch DIR/STOP                                                          stop before the next match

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
  - a void match (the Runner's reruns of the Fixture used up, or the run interrupted) is played again from the same
    carry-in on the same seed, up to max_tries Fixtures; then, as the Open Ranking Protocol (v1.5 section 5.3 rule 7)
    says, the match is recorded as no_result and skipped (the lines stay at their last valid match; "no_result":
    "skip", the default), or the series stops there ("no_result": "stop", as the v1.0.1 series were operated); a
    finished series with fewer than K - 1 valid matches ends with status "void" (the protocol replays it once from
    the fresh state: a new state directory);
  - after a valid match: a sha256 manifest of its fixture directory under manifests/ (the Run is never written to);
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
HIDDEN_REF_RE = re.compile(r"^hidden-pool/[a-z0-9_-]+/[0-9]+$")
KEYS = {"schema", "id", "title", "task", "matches", "entrants", "seats", "first", "seeds", "level", "platform_cpus",
        "draws", "series_feed", "save_everything", "max_runs", "max_tries", "no_result", "competition_record", "notes"}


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


def check(s: dict) -> list[str]:
    """Problems with a series file (empty: valid). Never a seed value other than a public dev seed."""
    bad = []
    if s.get("schema") != SCHEMA:
        bad.append(f"schema must be {SCHEMA}")
    extra = sorted(set(s) - KEYS - {"_dir"})
    if extra:
        bad.append(f"unknown keys {extra}")
    if not ID_RE.match(str(s.get("id", ""))):
        bad.append("id: letters, digits and '-' (at most 41)")
    if not s.get("task"):
        bad.append("task: a Task id (tasks/<id>) or key")
    k = s.get("matches")
    if not isinstance(k, int) or k < 1:
        bad.append("matches: the series' number of matches K (>= 1)")
        k = 0
    ents = s.get("entrants")
    if not isinstance(ents, list) or len(ents) not in (1, 2):
        bad.append("entrants: one (a match against the platform's opponent) or two (a duel)")
        ents = []
    names = [str((e or {}).get("name", "")) for e in ents]
    for e, n in zip(ents, names):
        if not NAME_RE.match(n):
            bad.append(f"entrant name {n!r}")
        if not (e or {}).get("entry"):
            bad.append(f"entrant {n}: entry (a players.toml id or an eo-entry/1 file)")
    if len(set(names)) != len(names):
        bad.append("entrant names must differ")
    if s.get("seats", "alternate") not in ("alternate", "fixed"):
        bad.append("seats: alternate | fixed")
    seeds = s.get("seeds") or {}
    if set(seeds) - {"dev", "hidden", "competition"} or bool(seeds.get("dev")) == bool(seeds.get("hidden")):
        bad.append('seeds: {"dev": [public dev seeds]} or {"hidden": ["hidden-pool/<cell>/<i>", ...], '
                   '"competition": ID}')
    elif seeds.get("dev"):
        if not all(isinstance(x, int) and 0 < x < 100000 for x in seeds["dev"]):
            bad.append("seeds.dev: public dev seeds are small positive integers (never a hidden seed)")
        if len(seeds["dev"]) < k:
            bad.append(f"seeds.dev: {len(seeds['dev'])} seeds for {k} matches")
    else:
        refs = seeds["hidden"]
        if not all(isinstance(x, str) and HIDDEN_REF_RE.match(x) for x in refs):
            bad.append("seeds.hidden: references hidden-pool/<cell>/<index> only")
        if len(refs) < k:
            bad.append(f"seeds.hidden: {len(refs)} references for {k} matches")
        if not seeds.get("competition"):
            bad.append("seeds.hidden: an official fixture names its competition (seeds.competition)")
    if s.get("level") is not None and not isinstance(s["level"], int):
        bad.append("level: an integer (the run's RCB_LEVEL)")
    if s.get("platform_cpus") is not None and not (isinstance(s["platform_cpus"], int) and s["platform_cpus"] > 0):
        bad.append("platform_cpus: a positive integer")
    if s.get("series_feed", "on") not in ("on", "off"):
        bad.append("series_feed: on | off")
    if s.get("no_result", "skip") not in ("skip", "stop"):
        bad.append("no_result: skip | stop")
    for kk in ("max_runs", "max_tries"):
        if s.get(kk) is not None and not (isinstance(s[kk], int) and s[kk] >= 1):
            bad.append(f"{kk}: a positive integer")
    return bad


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


def competition_for(s: dict, task, ents: dict) -> dict | None:
    """The series' eo-competition/1 record (its brief goes into every seat's instruction), with this series' Task,
    entrants and pair filled in."""
    p = s.get("competition_record")
    if not p:
        return None
    p = Path(p) if Path(p).is_absolute() else Path(s.get("_dir", ".")) / p
    rec = json.loads(p.read_text(encoding="utf-8"))
    if rec.get("schema") != "eo-competition/1":
        raise SeriesError(f"{p}: not an eo-competition/1 record")
    rec = dict(rec)
    rec["tasks"] = [{"equivalence_class": task.key, "ref": {"key": task.key, "release": task.release}}]
    rec["entrants"] = [{"entrant": ev.entrant, "entry": ev.ref} for _, ev in sorted(ents.items())]
    sched = dict(rec.get("schedule") or {})
    sched["params"] = dict(sched.get("params") or {}, pairs=[[ents[n].entrant for n in sorted(ents)]])
    rec["schedule"] = sched
    return rec                               # as given: its "official" decides the brief's "(official results)" line


def manifest(fixture_dir: Path, out: Path) -> int:
    rows = []
    for p in sorted(x for x in fixture_dir.rglob("*") if x.is_file()):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        rows.append(f"{h.hexdigest()}  {p.relative_to(fixture_dir)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rows) + "\n")
    return len(rows)


# --------------------------------------------------------------------------------------------------- the driver
class Series:
    def __init__(self, s: dict, state_dir: Path, runs_dir: Path, backend_factory, *, options: dict | None = None,
                 credentials: list | None = None, log=None, runner_kw: dict | None = None):
        self.s, self.dir, self.runs_dir = s, Path(state_dir), Path(runs_dir)
        self.backend_factory = backend_factory        # credentials rows (seat-bound) -> a backend
        self.options = dict(options or {})
        self.credentials = list(credentials or [])    # [{"entrant", "var", "file", "from"}]
        self.runner_kw = dict(runner_kw or {})
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_p, self.log_p = self.dir / "state.json", self.dir / "series.log"
        self._log = log

    def log(self, *a):
        line = time.strftime("%Y-%m-%dT%H:%M:%S ") + " ".join(map(str, a))
        with open(self.log_p, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self._log:
            self._log(line)

    def load_state(self) -> dict:
        if self.state_p.is_file():
            st = json.loads(self.state_p.read_text())
            if st.get("series") != self.s["id"]:
                raise SeriesError(f"{self.state_p} belongs to series {st.get('series')}")
            return st
        return {"schema": "eo-series-state/1", "series": self.s["id"], "matches": {}}

    def save(self, st: dict):
        tmp = self.state_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1, sort_keys=True) + "\n")
        tmp.replace(self.state_p)

    def run(self) -> int:
        from framework.run import entries, runner, tasks  # noqa: PLC0415
        s = self.s
        task = tasks.resolve(s["task"])
        if "persistent" not in (task.continuity if isinstance(task.continuity, (list, tuple)) else [task.continuity]):
            raise SeriesError(f"{task.key}: not a persistent Task (continuity {task.continuity})")
        ents = {}
        for e in s["entrants"]:
            ev = entries.resolve(e["entry"], self.runs_dir / "_entries")
            entries.keep(ev, self.runs_dir / "_entries")
            ents[e["name"]] = ev
        options = dict(self.options)
        options["series_feed"] = s.get("series_feed", "on")
        options.setdefault("save_everything", bool(s.get("save_everything", True)))
        comp = competition_for(s, task, ents)
        if comp:
            options["competition"] = comp
        st = self.load_state()
        st.update(status="running", task={"key": task.key, "release": task.release}, started_by=os.uname().nodename)
        self.save(st)
        self.log(f"series {s['id']}: {task.key}, {s['matches']} matches, feed {options['series_feed']}")
        prev_dir = None
        max_tries = int(s.get("max_tries") or 2)
        for k in range(1, s["matches"] + 1):
            rec = st["matches"].setdefault(str(k), {"tries": 0})
            if rec.get("status") == "valid":
                prev_dir = Path(rec["run_dir"])
                continue
            if rec.get("status") == "no_result":
                continue
            seat_names = seats_of(s, k, list(task.seats))
            while True:
                if (self.dir / "STOP").exists():
                    st["status"] = "stopped_by_operator"
                    self.save(st)
                    self.log(f"match {k}: STOP file, series stops before it")
                    return 0
                if rec["tries"] >= int(rec.get("max_tries") or max_tries):
                    if s.get("no_result", "skip") == "stop":
                        st["status"] = "stopped"
                        self.save(st)
                        self.log(f"match {k}: {rec['tries']} void tries, series stopped")
                        return 3
                    rec["status"] = "no_result"
                    self.save(st)
                    self.log(f"match {k}: {rec['tries']} void tries: no_result, skipped (the lines keep their last "
                             "valid match)")
                    break
                rec["tries"] += 1
                fixture = make_fixture(s, k, task, ents, seat_names, prev_dir)
                fpath = self.dir / "fixtures" / f"{s['id']}-m{k}-t{rec['tries']}.json"
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_text(json.dumps(fixture, indent=1, sort_keys=True) + "\n")
                rec.update(seats=seat_names, fixture=fixture["fixture_id"], started=time.time(),
                           carry_from=str(prev_dir) if prev_dir else None)
                self.save(st)
                self.log(f"match {k} of {s['matches']} try {rec['tries']}: fixture {fixture['fixture_id']}, seats "
                         + ", ".join(f"{x}={n}" for x, n in sorted(seat_names.items())))
                creds = [{"seat": next(x for x, n in seat_names.items() if n == c["entrant"]),
                          **{kk: c[kk] for kk in ("var", "file", "from")}}
                         for c in self.credentials if c["entrant"] in seat_names.values()]
                r = runner.Runner(self.backend_factory(creds), runs_dir=self.runs_dir, options=options,
                                  **self.runner_kw)
                try:
                    runs = r.run(fixture)
                except getattr(runner, "RunnerInterrupted", KeyboardInterrupt) as e:   # SIGTERM / SIGINT: the Run is void
                    rec["status"] = "void"
                    st["status"] = "interrupted"
                    rec.setdefault("history", []).append({"fixture": fixture["fixture_id"], "valid": False,
                                                          "interrupted": True, "ended": time.time()})
                    self.save(st)
                    self.log(f"match {k} try {rec['tries']}: stopped by the operator ({e}); start the series again to "
                             "play the match again from the same carry-in")
                    return 130
                except runner.RunnerError as e:
                    runs = []
                    self.log(f"match {k}: runner error {e}")
                last = runs[-1] if runs else None
                valid = bool(last and last["outcome"]["valid"])
                run_dir = (self.runs_dir / last["fixture"]["id"] / f"run-{last['attempt']}") if last else None
                from framework.run import canon  # noqa: PLC0415
                verdict = (canon.read_json(run_dir / "verdict.json") or {}) if run_dir else {}
                faults = [f"{f.get('class')}:{f.get('code')}" for f in verdict.get("faults") or []]
                rec.setdefault("history", []).append({"fixture": fixture["fixture_id"], "valid": valid,
                                                      "runs": [x["run_id"] for x in runs], "faults": faults,
                                                      "ended": time.time()})
                self.log(f"match {k} try {rec['tries']}: valid {valid}" + (f", {last['run_id']}" if last else "")
                         + (f", faults {', '.join(faults)}" if faults and not valid else ""))
                if valid:
                    n = manifest(run_dir.parent, self.dir / "manifests" / f"m{k}.sha256")
                    rec.update(status="valid", run_dir=str(run_dir), run_id=last["run_id"], manifest_files=n)
                    self.save(st)
                    prev_dir = run_dir
                    break
                rec["status"] = "void"
                self.save(st)
        valid = sum(1 for r in st["matches"].values() if r.get("status") == "valid")
        need = max(1, int(s["matches"]) - 1)
        st.update(status="done" if valid >= need else "void", valid_matches=valid)
        self.save(st)
        self.log(f"series {s['id']}: {st['status']} ({valid} of {s['matches']} matches valid; at least {need} needed)")
        return 0 if st["status"] == "done" else 4


# ------------------------------------------------------------------------------------------------------ the CLI
def entrant_credentials(specs, names) -> list[dict]:
    """--credential NAME:VAR=FILE[:VARIABLE] -> [{"entrant", "var", "file", "from"}] (paths and names only)."""
    out = []
    for spec in specs or []:
        name, _, rest = spec.partition(":")
        var, _, fv = rest.partition("=")
        m = re.fullmatch(r"(.+?)(?::([A-Za-z_][A-Za-z0-9_]*))?", fv)
        if name not in names or not var or not m:
            raise SystemExit(f"series: --credential {spec!r}: NAME:VAR=FILE[:VARIABLE] with NAME one of {names}")
        out.append({"entrant": name, "var": var, "file": m.group(1), "from": m.group(2) or var})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    q = sub.add_parser("status")
    q.add_argument("--state", required=True)
    q.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        st = json.loads((Path(a.state) / "state.json").read_text())
        if a.json:
            print(json.dumps(st, indent=1, sort_keys=True))
        else:
            print(f"series {st['series']}: {st.get('status')}")
            for k, r in sorted(st["matches"].items(), key=lambda x: int(x[0])):
                print(f"  match {k}: {r.get('status', 'pending')} tries {r.get('tries')} "
                      + ", ".join(f"{x}={n}" for x, n in sorted((r.get("seats") or {}).items()))
                      + (f"  {r['run_id']}" if r.get("run_id") else ""))
        return 0
    try:
        s = load(Path(a.series))
    except SeriesError as e:
        print(f"series: {e}", file=sys.stderr)
        return 2
    if a.cmd == "check":
        print(f"{a.series}: ok ({s['id']}, {s['matches']} matches)")
        return 0
    from framework.run import tasks  # noqa: PLC0415
    task = tasks.resolve(s["task"])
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

    def backend_factory(rows):
        from framework.backends import make  # noqa: PLC0415
        if a.backend == "apptainer":
            return make("apptainer", site=a.site, scheduler=a.scheduler, env_file=a.env_file, credentials=rows,
                        keep=False, video=a.video)
        return make("compose", keep=False, video=a.video, env_file=a.env_file, credentials=rows)
    opts = {"preflight_mode": a.preflight} if a.preflight else {}
    from framework.run import runner  # noqa: PLC0415
    runner.stop_on_signals()
    return Series(s, Path(a.state), runs_dir, backend_factory, options=opts, credentials=creds,
                  log=lambda line: print(line, flush=True)).run()


if __name__ == "__main__":
    sys.exit(main())
