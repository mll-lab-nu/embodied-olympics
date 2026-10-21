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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from . import canon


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


def report_from_dir(runs_dir: Path, fixture_id: str) -> FixtureReport | None:
    """The attempts recorded under <runs_dir>/<fixture>/run-<n>/ (run.json and verdict.json, the Runner's layout)."""
    fdir = Path(runs_dir) / fixture_id
    if not fdir.is_dir():
        return None
    out = []
    for p in sorted((p for p in fdir.glob("run-*") if (p / "run.json").is_file()),
                    key=lambda p: int(p.name.split("-")[1])):
        run = canon.read_json(p / "run.json") or {}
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
                 backend_options: dict | None = None, disk: dict | None = None):
        self.backend = backend
        self.backend_options = dict(backend_options or {})
        self.options = dict(options or {})
        self.disk = dict(disk or {})
        self._runs_dir = Path(runs_dir) if runs_dir else None

    @property
    def runs_dir(self) -> Path:
        if self._runs_dir is not None:
            return self._runs_dir
        runner = importlib.import_module("framework.run.runner")
        return Path(runner.runs_root())

    def run(self, fixture: dict) -> FixtureReport:
        runner = importlib.import_module("framework.run.runner")
        backends = importlib.import_module("framework.backends")
        r = runner.Runner(backends.make(self.backend, **self.backend_options), runs_dir=self.runs_dir,
                          options=self.options)
        r.run(fixture)
        return self.collect(fixture["fixture_id"]) or FixtureReport(fixture["fixture_id"], [])

    def collect(self, fixture_id: str) -> FixtureReport | None:
        return report_from_dir(self.runs_dir, fixture_id)


class DirRunner:
    """Reads results other processes produced (`eo comp advance --runs DIR`); runs nothing."""

    def __init__(self, runs_dir: Path | str):
        self.runs_dir = Path(runs_dir)

    def run(self, fixture: dict) -> FixtureReport:
        raise RuntimeError("DirRunner only collects: run the fixture with the Runner, then advance")

    def collect(self, fixture_id: str) -> FixtureReport | None:
        return report_from_dir(self.runs_dir, fixture_id)
