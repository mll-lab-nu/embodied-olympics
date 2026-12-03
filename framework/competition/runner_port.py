"""What the Competition needs from the Runner (Competition depends on Run, Run does not know the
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
import os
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
    state: str                                  # eo-run/1 state: judged, refused, aborted, ...; abandoned
    valid: bool | None                          # the Verdict's validity (None: no verdict)
    rerun: str = "none"                         # none | scheduled | exhausted
    next_run: str | None = None
    verdict: dict | None = None
    carry: dict = field(default_factory=dict)   # seat -> {"in": ..., "out_candidate": ...}

    @property
    def executed(self) -> bool:                 # a refusal or an abandoned Run played nothing that counts
        return self.state not in ("refused", "abandoned")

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
ABANDONED = "platform/abandoned.json"  # a Run its ended driver left under way, closed by the next one (FrameworkRunner)
CLAIM = "driver.json"                  # <runs>/<fixture>/driver.json: the driver that plays the fixture (claimed
#                                        exclusively; a guard that does not rest on the competition's lock)
UNDER_WAY = ("created", "provisioning", "running", "sealing", "aborted")


class Refused(RuntimeError):
    """This driver may not play the fixture now (another driver claims it, or a Run of it may still be playing)."""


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
        if run.get("state") not in FINISHED and (p / ABANDONED).is_file():   # closed by the next driver (its own
            out.append(Attempt(run_id=run.get("run_id") or f"{fixture_id}/{p.name}",   # driver ended): recorded,
                               attempt=int(run.get("attempt") or 0), state="abandoned", valid=None,   # not a try
                               carry=run.get("carry") or {}))
            continue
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
        self._claims: set = set()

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

    # ------------------------------------------------------------------ one driver per fixture, left Runs
    driver: dict | None = None                  # this driver ({"pid", "host", "start"}); None: no claims (a library use)
    takeover = abandon_running = abandon_unverified = False

    def claim(self, fixture_id: str) -> None:
        """Claim the fixture for this driver: <runs>/<fixture>/driver.json created exclusively. Another driver's claim
        stands while that driver may run (this host: it runs; another host: unknown unless --takeover); it is taken
        over when that driver has ended. Refused (one sentence) otherwise."""
        if self.driver is None:
            return
        drv = importlib.import_module("framework.competition.driver")
        fdir = self.runs_dir / fixture_id
        fdir.mkdir(parents=True, exist_ok=True)
        f = fdir / CLAIM
        mine = json.dumps(self.driver, sort_keys=True)
        try:
            fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "w") as w:
                w.write(mine + "\n")
            self._claims.add(f)
            return
        except FileExistsError:
            pass
        try:
            other = json.loads(f.read_text())
        except (OSError, ValueError):
            other = {}
        if (other.get("pid"), other.get("host")) == (self.driver["pid"], self.driver["host"]):
            self._claims.add(f)
            return
        gone = drv.driver_gone(other) if other else True
        if not (gone or (gone is None and self.takeover)):
            raise Refused(f"{fixture_id}: another driver, {drv.driver_text(other)}, plays this fixture ({f}); "
                          + ("it still runs" if gone is False else f"check on {other.get('host')} that it no longer "
                             "runs, then start again with --takeover") + " (two drivers would play it twice)")
        tmp = f.with_name(f".{CLAIM}.{os.getpid()}")
        tmp.write_text(mine + "\n")
        os.replace(tmp, f)
        try:                                        # another driver may have taken it over at the same moment:
            now = json.loads(f.read_text())         # go on only while the claim names this driver
        except (OSError, ValueError):
            now = {}
        if (now.get("pid"), now.get("host")) != (self.driver["pid"], self.driver["host"]):
            raise Refused(f"{fixture_id}: another driver took this fixture over at the same moment "
                          f"({drv.driver_text(now) if now else f}); start again once it has ended")
        self._claims.add(f)

    def release_claims(self) -> None:
        """A clean end: this driver's fixture claims go (the next driver, from any host, needs no --takeover)."""
        for f in list(getattr(self, "_claims", ())):
            try:
                if json.loads(f.read_text()).get("pid") == (self.driver or {}).get("pid"):
                    f.unlink()
            except (OSError, ValueError):
                pass
        self._claims = set()

    def close_abandoned(self, fixture_id: str) -> list:
        """The fixture's Runs left under way by a driver that ended, closed as void attempts (ABANDONED written next
        to the record; the record itself is left as its driver left it), once nothing of them can still play:
        a scheduler job (job_submitted) only with --abandon-running and the job gone (DONE; UNKNOWN needs
        --abandon-unverified), as `eo series` does; compose containers only once docker answers that the Run's
        project has none (docker silent: --abandon-unverified); an in-process Run (fake) at once. Refused otherwise.
        Returns the run ids closed."""
        closed = []
        fdir = self.runs_dir / fixture_id
        for p in sorted(fdir.glob("run-*"), key=lambda q: int(q.name[4:]) if q.name[4:].isdigit() else 0):
            rec = canon.read_json(p / "run.json") or {}
            if rec.get("state") not in UNDER_WAY or (p / ABANDONED).is_file():
                continue
            rid = rec.get("run_id") or f"{fixture_id}/{p.name}"
            how = self._gone(p, rid, rec)
            (p / "platform").mkdir(exist_ok=True)
            canon.write_json(p / ABANDONED, {"run_id": rid, "state_left": rec.get("state"), "at": canon.utc_now(),
                                             "by": self.driver, "why": "its driver ended without closing it",
                                             "checked": how})
            closed.append(rid)
        return closed

    def _gone(self, p: Path, rid: str, rec: dict) -> str:
        jobs = []
        try:
            for line in (p / "platform" / "events.jsonl").read_text().splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict) and e.get("ev") == "job_submitted" and e.get("job"):
                    jobs.append((str(e["job"]), e.get("scheduler")))
        except OSError:
            pass
        if jobs:
            jid, sched = jobs[-1]
            if not self.abandon_running:
                raise Refused(f"Run {rid} may still be running as {sched or 'scheduler'} job {jid}: its driver ended "
                              f"without collecting it, and a second Run would play the match beside it. Cancel it "
                              f"(scancel {jid}) or let it end; once the job is gone, start again with "
                              "--abandon-running (that Run then counts as a void attempt)")
            state = self._job_state(jid, sched)
            if state in ("PENDING", "RUNNING", "SUSPENDED"):
                raise Refused(f"--abandon-running, but job {jid} of Run {rid} is still {state} per the scheduler: the "
                              f"job must be gone first (scancel {jid}, then wait until squeue no longer lists it)")
            if state != "DONE" and not self.abandon_unverified:
                raise Refused(f"--abandon-running, but the scheduler cannot tell whether job {jid} of Run {rid} is "
                              f"gone ({state}): check it yourself (squeue -j {jid}) and add --abandon-unverified")
            return f"job {jid} {state}"
        kind = str((rec.get("backend") or {}).get("kind") or "")
        if kind in ("compose", "harbor"):
            proj = self._project(kind, rid)
            left = self._containers(proj)
            if left is None and not self.abandon_unverified:
                raise Refused(f"Run {rid} was left under way and docker does not answer whether its containers "
                              f"(compose project {proj}) are gone: check `docker ps --filter "
                              f"label=com.docker.compose.project={proj}` and start again (add --abandon-unverified "
                              "once you checked)")
            if left:
                raise Refused(f"Run {rid} was left under way and its containers still run: `docker compose -p {proj} "
                              "down -v`, then start again")
            return f"no containers of {proj}" if left is not None else "unverified (--abandon-unverified)"
        return f"in-process ({kind or 'unknown'} backend)"

    @staticmethod
    def _project(kind: str, rid: str) -> str:
        if kind == "harbor":
            h = importlib.import_module("framework.backends.harbor")
            return h.compose_project(h.job_name(rid))
        return importlib.import_module("framework.backends.compose").project_name(rid)

    @staticmethod
    def _containers(project: str):
        """The running containers of a compose project ([] none), None when docker does not answer."""
        import subprocess  # noqa: PLC0415
        try:
            r = subprocess.run(["docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={project}"],
                               capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):   # no docker on PATH, a timeout: nothing known
            return None
        return r.stdout.split() if r.returncode == 0 else None

    def _job_state(self, jid: str, scheduler) -> str:
        if self.backend != "apptainer":
            return "UNKNOWN"
        try:
            asite = importlib.import_module("framework.backends.apptainer_site")
            site = asite.Site.load(self.backend_options.get("site"),
                                   scheduler=self.backend_options.get("scheduler") or scheduler)
            return str(asite.Scheduler(site, asite.Transport(site)).state(str(jid)))
        except Exception:  # noqa: BLE001  (the site file or the submit side: nothing known)
            return "UNKNOWN"

    def run(self, fixture: dict) -> FixtureReport:
        runner = importlib.import_module("framework.run.runner")
        backends = importlib.import_module("framework.backends")
        self.claim(fixture["fixture_id"])           # before any Run of it: one driver per fixture, then what an
        self.close_abandoned(fixture["fixture_id"])  # ended driver left under way is closed (or the start refused)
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
