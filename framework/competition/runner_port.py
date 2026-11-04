"""What the Competition needs from the Runner (fw_pattern_1020.md §3.3: Competition depends on Run, Run does not know the
Competition). The Runner runs one Fixture until it has a valid result or its reruns are used up (reruns belong to
the Runner, per Fixture, same seed, same carry-in) and the Competition only reads the outcome:

    class RunnerPort(Protocol):
        def run(self, fixture: dict) -> FixtureReport          # execute (blocking), then report every attempt
        def collect(self, fixture_id: str) -> FixtureReport | None   # report what already ran, execute nothing

A FixtureReport lists the attempts in order; each carries the Run's state, the Verdict (eo-verdict/1) when judged,
the Runner's rerun decision (none | scheduled | exhausted) and each seat's carry {in, out_candidate}.

FrameworkRunner adapts the Runner of framework/run (IMPL-RUN: Runner(backend).run(fixture) -> eo-run/1 records, files
<runs>/<fixture>/run-<n>/{run,verdict}.json); it is imported only when used. dryrun.SimulatedRunner is the stand-in
for tests and dry runs.
"""
from __future__ import annotations

import importlib
import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from . import canon
from .model import entrant_of


@dataclass
class Attempt:
    run_id: str
    attempt: int
    state: str                                  # eo-run/1 state: judged, refused, aborted, ...
    valid: bool | None                          # the Verdict's validity (None: no verdict)
    rerun: str = "none"                         # none | scheduled | exhausted
    next_run: str | None = None
    verdict: dict | None = None
    carry: dict = field(default_factory=dict)   # seat -> {"in": ..., "out_candidate": ...}

    @property
    def executed(self) -> bool:
        return self.state != "refused"

    @property
    def faults(self) -> list[str]:
        return [f"{f.get('class')}:{f.get('code')}" for f in (self.verdict or {}).get("faults") or []]

    def as_event(self) -> dict:
        v = self.verdict or {}
        return {"run_id": self.run_id, "attempt": self.attempt, "state": self.state, "valid": self.valid,
                "rerun": self.rerun, "next_run": self.next_run,
                "verdict_digest": canon.digest(canon.without(v, "meta")) if v else None,
                "termination": v.get("termination"), "faults": self.faults,
                "carry": {s: {"in": c.get("in"), "out_candidate": c.get("out_candidate")}
                          for s, c in (self.carry or {}).items()}}


@dataclass
class FixtureReport:
    fixture_id: str
    attempts: list = field(default_factory=list)

    @property
    def executed(self) -> list:
        return [a for a in self.attempts if a.executed]

    @property
    def final(self) -> Attempt | None:
        ex = self.executed
        return ex[-1] if ex and ex[-1].valid else None

    @property
    def status(self) -> str:
        """resolved (the last executed attempt is valid), no_result (it is void and not rerun), else incomplete."""
        ex = self.executed
        if not ex or ex[-1].valid is None:
            return "incomplete"
        if ex[-1].valid:
            return "resolved"
        return "incomplete" if ex[-1].rerun == "scheduled" else "no_result"


class RunnerPort(Protocol):
    def run(self, fixture: dict) -> FixtureReport: ...

    def collect(self, fixture_id: str) -> FixtureReport | None: ...


FINISHED = ("judged", "refused")       # a Run's last states: the Runner writes nothing more of it


def report_from_dir(runs_dir: Path, fixture_id: str) -> FixtureReport | None:
    """The finished attempts recorded under <runs_dir>/<fixture>/run-<n>/ (run.json and verdict.json, the Runner's
    layout), in order, up to the first one still under way: `eo comp advance --runs DIR` may read a runs directory
    while another process is still playing a fixture there, and an attempt recorded half-way (state provisioning or
    running) would be skipped for good once it is finished (the ledger records each attempt once)."""
    fdir = Path(runs_dir) / fixture_id
    if not fdir.is_dir():
        return None
    out = []
    for p in sorted((p for p in fdir.glob("run-*") if (p / "run.json").is_file()),
                    key=lambda p: int(p.name.split("-")[1])):
        run = canon.read_json(p / "run.json") or {}
        if run.get("state") not in FINISHED:      # a Run still under way (another process is playing it): nothing
            break                                 # of it, nor of later attempts, is recorded yet
        verdict = canon.read_json(p / "verdict.json")
        oc = run.get("outcome") or {}
        valid = None
        if run.get("state") == "judged" and isinstance(verdict, dict):
            valid = bool(verdict.get("valid"))
        out.append(Attempt(run_id=run.get("run_id") or f"{fixture_id}/{p.name}", attempt=int(run.get("attempt") or 0),
                           state=run.get("state", "created"), valid=valid, rerun=oc.get("rerun") or "none",
                           next_run=oc.get("next_run"), verdict=verdict if isinstance(verdict, dict) else None,
                           carry=run.get("carry") or {}))
    return FixtureReport(fixture_id, out) if out else None


class FrameworkRunner:
    """The Runner of framework/run with one of its backends (compose, harbor). The persistent disk's soft cap of a
    persistent competition (its `disk` rule, the same for every entrant) is the Task's (its persistent TaskSpec's
    seat_resources.disk, read by the Runner); validate.py checks the competition's disk.cap against it. `disk` is kept
    for the callers and not passed on."""

    def __init__(self, backend: str = "compose", runs_dir: Path | str | None = None, options: dict | None = None,
                 backend_options: dict | None = None, disk: dict | None = None, credentials: dict | None = None,
                 entry_records: list | None = None):
        self.backend = backend
        self.backend_options = dict(backend_options or {})
        self.options = dict(options or {})
        self.disk = dict(disk or {})
        self._runs_dir = Path(runs_dir) if runs_dir else None
        # entrant -> a list of credential sets, each [{"var", "file", "from"}] (load_credentials); a fixture's seat
        # gets its entrant's next set in turn (several accounts of one model share the load)
        self.credentials = {k: list(v) for k, v in (credentials or {}).items()}
        self._turn: dict = {}
        self.entry_records = list(entry_records or [])
        self._lock = threading.Lock()

    @property
    def runs_dir(self) -> Path:
        if self._runs_dir is not None:
            return self._runs_dir
        runner = importlib.import_module("framework.run.runner")
        return Path(runner.runs_root())

    def seat_credentials(self, fixture: dict) -> list:
        """eo run --credential rows for this fixture: each seat its entrant's next credential set (none: [])."""
        out = []
        with self._lock:
            for seat, ref in sorted((fixture.get("seats") or {}).items()):
                entrant = entrant_of(str((ref or {}).get("entry", "")))
                sets = self.credentials.get(entrant) or []
                if not sets:
                    continue
                k = self._turn.get(entrant, 0)
                self._turn[entrant] = k + 1
                out += [{"seat": seat, **c} for c in sets[k % len(sets)]]
        return out

    def keep_entries(self) -> None:
        """The competition's Entry records in the Runner's Entry store (entrants players.toml does not list)."""
        if not self.entry_records:
            return
        entries = importlib.import_module("framework.run.entries")
        for rec in self.entry_records:
            entries.keep(entries.from_record(rec), self.runs_dir / "_entries")

    def run(self, fixture: dict) -> FixtureReport:
        runner = importlib.import_module("framework.run.runner")
        backends = importlib.import_module("framework.backends")
        self.keep_entries()
        opts = dict(self.backend_options)
        creds = self.seat_credentials(fixture)
        if creds:
            if self.backend == "harbor":
                raise RuntimeError("per-entrant credentials need the compose or apptainer backend (harbor: --env-file)")
            opts["credentials"] = list(opts.get("credentials") or []) + creds
        r = runner.Runner(backends.make(self.backend, **opts), runs_dir=self.runs_dir, options=self.options)
        r.run(fixture)
        return self.collect(fixture["fixture_id"]) or FixtureReport(fixture["fixture_id"], [])

    def collect(self, fixture_id: str) -> FixtureReport | None:
        return report_from_dir(self.runs_dir, fixture_id)


CRED = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.+?)(?::([A-Za-z_][A-Za-z0-9_]*))?$")


def load_credentials(path) -> dict:
    """`eo comp run --credentials FILE`: a JSON object entrant -> credential specs, each "VAR=FILE[:VARIABLE]" (as
    `eo run --credential`, without the seat): a list of specs (one set) or a list of lists (several sets, used in turn
    by the entrant's fixtures: one model on several accounts). Only paths and variable names are read here; the
    backend reads each value from its file for that seat alone."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: an object entrant -> credential specs")
    out = {}
    for entrant, v in data.items():
        sets = v if v and all(isinstance(x, list) for x in v) else [v]
        parsed = []
        for one in sets:
            rows = []
            for spec in one or []:
                m = CRED.match(str(spec))
                if not m:
                    raise ValueError(f"{path}: {entrant}: {spec!r} is not VAR=FILE[:VARIABLE]")
                rows.append({"var": m.group(1), "file": m.group(2), "from": m.group(3) or m.group(1)})
            parsed.append(rows)
        out[entrant] = parsed
    return out


class DirRunner:
    """Reads results other processes produced (`eo comp advance --runs DIR`); runs nothing."""

    def __init__(self, runs_dir: Path | str):
        self.runs_dir = Path(runs_dir)

    def run(self, fixture: dict) -> FixtureReport:
        raise RuntimeError("DirRunner only collects: run the fixture with the Runner, then advance")

    def collect(self, fixture_id: str) -> FixtureReport | None:
        return report_from_dir(self.runs_dir, fixture_id)
