"""The Runner: Run(Fixture), the basic execution capability.

Given a Fixture, the Runner creates a Run (its ID is ours: <fixture>/run-<n>), resolves the frozen Task release and the
Entries the Fixture names (their digests must match), admits the host (load, GPUs), asks the Backend to check and
reserve whole cores and GPUs, provisions and starts the match, waits for the world to end it (seat containers live on
until the match is over plus the grace period: a harness that exits is an event, not a withdrawal), collects, seals the
evidence (every file with its sha256), calls the Judge, and decides on a rerun: a void Run whose fault class the Fixture
lists gets a new Run of the SAME Fixture (same seed, same carry-in), up to rerun.max_runs executions. A refused Run
(admission or the pre-start check) executed nothing and does not count; the Runner waits and tries again. Before
every start, reruns included, each model seat's delivered credentials are probed once (credprobe.py): a seat whose
account rejects them refuses the start (credentials stale; the Runner stops, or waits credential_wait_s for the files
to be re-delivered), so a rerun never plays on the credentials that lost a match its access.

Persistent: the backend loads each seat's carry-in snapshot before the start and takes a carry-out snapshot when the
seat is reclaimed (credential paths excluded, size cap checked, digest recorded). Only after the Judge rules the Run
valid are its snapshots marked advanceable; which one the next fixture of a line carries is the Competition's policy.

Ad-hoc fixtures (`eo run`) use public dev seeds only and the Runner never resolves the hidden pool for them.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

from framework import ckpt
from . import admission, canon, carry, entries as entmod, evidence, fingerprint, fixture as fxmod, ids, judging, stop, tasks
from . import credprobe, fullsave
from . import monitor as monmod
from .record import RunRecord

REPO = Path(__file__).resolve().parents[2]
GRACE_IN_SLACK_S = 300.0      # the default grace (framework/task/defaults.toml timing.grace_s) WAIT_SLACK_S covers
WAIT_SLACK_S = 900.0          # beyond the wall cap: the world's own finalisation (replay check) and the grace period
T0_WAIT_DEFAULT_S = 1800.0    # the start barrier's wait when the TaskSpec does not say (gen-1 START_TIMEOUT_S)


def runs_root() -> Path:
    return Path(os.environ.get("EO_RUNS_DIR") or REPO / "runs")


# core.seeds.SEED_RANGE: every registered hidden seed is six digits, so a public dev seed (1, 2, 3, ...), a held-out
# diagnostic seed (e.g. 9101) or a practice world (1 000 000 + S) is never one (the framework does not import core).
HIDDEN_SEED_RANGE = (100000, 999999)


def official_seed_problem(value, salt) -> str | None:
    """Why a resolved (seed, salt) cannot be an official match's seed, None when it can: the seed in the hidden range
    and a 32-hex salt (the world is keyed from it)."""
    try:
        v = int(str(value))
    except ValueError:
        return f"seed {value!r} is not an integer"
    lo, hi = HIDDEN_SEED_RANGE
    if not lo <= v <= hi:
        return f"seed {v} is outside the hidden range {lo}..{hi} (a public dev, diagnostic or practice seed)"
    if not (len(str(salt)) == 32 and all(c in "0123456789abcdef" for c in str(salt))):
        return "no 32-hex salt (the world would not be keyed)"
    return None


ABANDONED = "platform/abandoned.json"   # a Run its ended driver left under way, closed by the next driver (eo comp run)
REFUSED_FOR_GOOD = ("credentials.", "build_context.", "host_capacity",   # pre-start rows whose refusal no retry cures (the
                    "seat_adapters", "harbor_pinned_fork", "task_package", "image.", "seat_spec.", "launch.",
                    "release_frozen", "backend_certified", "termination_bounds", "seats", "isolation", "no_internet",
                    "observation_whitelist")
#   operator must fix them: a seat's credentials, the clone's permissions, the seat adapters' Harbor fork, the Task's
#   package or images, the backend's own capabilities); only live capacity (whole_cores, networks, GPUs, the host's
#   load) is waited for and tried again


# fixtures the platform makes for its own checks (framework/ckpt/replay.py one_match: the post-match playable check,
# the controller re-tests; framework/growth/runjob.py re-tests): never a series match, so never held to the series
# video (Runner.series_video_on)
NOT_SERIES = ("replay-controller", "growth-retest")


def read_record_file(p: Path):
    """A Run's run.json or verdict.json: None when it does not exist; its content when it reads as a JSON object;
    else RunnerError. A file that exists but cannot be read (a read error, a truncated or corrupt file) may hold a
    result: it is never taken as "no result" (that would play the match again), the operator decides."""
    p = Path(p)
    try:
        text = p.read_text()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise RunnerError(f"{p}: exists but cannot be read ({e.strerror or type(e).__name__}): it may hold a result, "
                          "so nothing is played again; restore it (or move the Run aside after checking it) and start "
                          "again") from None
    try:
        data = json.loads(text)
    except ValueError as e:
        data, err = None, str(e)[:80]
    else:
        err = "not a JSON object"
    if not isinstance(data, dict):
        raise RunnerError(f"{p}: exists but is not readable JSON ({err}): it may hold a result, so nothing is played "
                          "again; restore it (or move the Run aside after checking it) and start again")
    return data


def finish_judging(run_dir: Path, store=None) -> dict | None:
    """Complete a Run whose Judge ruled but whose record never said so: the process died (or was stopped) between
    writing verdict.json (atomic, over the sealed evidence) and the record's move to `judged`. That verdict is final:
    the record takes it (verdict view, outcome.valid, state judged) and, when valid, its carry-out snapshots are made
    advanceable in STORE (also for a Run already judged: a crash between the verdict and that step). Judging the
    sealed evidence again or playing the Fixture again could only give the match a second verdict. The verdict must be
    this Run's (its run id, Fixture and evidence digest). Returns the record's data when the Run is judged (now or
    before), else None (no verdict was written). A run.json or verdict.json that exists but cannot be read, or a
    verdict of another Run, raises RunnerError (read_record_file): never a silent replay."""
    data = read_record_file(Path(run_dir) / "run.json")
    if data is None:
        return None
    rec = RunRecord(run_dir, data)
    if rec.data.get("state") == "judged":
        if (rec.data.get("outcome") or {}).get("valid"):
            _promote(rec, store)
        return rec.data
    if rec.data.get("state") != "sealed":
        return None
    verdict = read_record_file(Path(run_dir) / "verdict.json")
    if verdict is None:
        return None
    if "valid" not in verdict:
        raise RunnerError(f"{run_dir}/verdict.json: no verdict in it (no 'valid'): restore it and start again")
    want = {"run_id": rec.run_id, "fixture_id": (rec.data.get("fixture") or {}).get("id"),
            "evidence_digest": (rec.data.get("evidence") or {}).get("digest")}
    other = [k for k, v in want.items() if v is not None and verdict.get(k) != v]
    if other:
        raise RunnerError(f"{run_dir}/verdict.json is not this Run's verdict ({', '.join(other)} differ): nothing is "
                          "adopted or played again; check the Run directory")
    rec.data["verdict"] = judging.verdict_view(verdict)
    rec.data["outcome"]["valid"] = bool(verdict.get("valid"))
    rec.to("judged", judged=ids.utc_now())
    if verdict.get("valid"):
        _promote(rec, store)
    return rec.data


def _promote(rec, store) -> None:
    if store is None:
        return
    for c in (rec.data.get("carry") or {}).values():
        if c.get("out_candidate") and c.get("carried", True) and store.meta(c["out_candidate"]) is not None:
            store.mark_advanceable(c["out_candidate"], rec.run_id)


class RunnerError(RuntimeError):
    pass


class Runner:
    def __init__(self, backend, runs_dir: Path | None = None, judge=None, log=None, max_refusals: int | None = None,
                 refused_wait_s: float | None = None, rerun_delay=None, options: dict | None = None):
        self.backend = backend
        self.runs_dir = Path(runs_dir or runs_root())
        self.store = carry.SnapshotStore(self.runs_dir / "_snapshots")
        self.judge = judge or judging.judge
        self.log = log or (lambda *a: say("[eo]", *a, file=sys.stderr))
        self.max_refusals = int(os.environ.get("EO_MAX_REFUSALS", 6)) if max_refusals is None else max_refusals
        self.refused_wait_s = float(os.environ.get("EO_REFUSED_WAIT_S", 300)) if refused_wait_s is None \
            else refused_wait_s
        self.rerun_delay = rerun_delay or (lambda verdict, run: 0.0)
        self.options = dict(options or {})
        # the float mode of the world, its replay and the platform's opponents (fingerprint.PORTABLE_ENV)
        self.float_mode = str(self.options.get("float_mode") or os.environ.get("EO_FLOAT_MODE")
                              or fingerprint.DEFAULT_FLOAT_MODE)
        fingerprint.float_env(self.float_mode)          # ValueError: not a float mode

    # ------------------------------------------------------------------ the fixture
    def resolve(self, fixture: dict):
        """(TaskView, {seat: EntryView}) of a fixture, or RunnerError: the fixture must be intact, name the package's
        release, fill exactly the task's entrant seats with entries whose digests match, and (persistent) carry in
        only snapshots a valid Run made advanceable."""
        try:
            task = tasks.resolve(fixture["task"]["key"])
        except (FileNotFoundError, ValueError) as e:
            raise RunnerError(f"task: {e}") from e
        problems = fxmod.validate(fixture, task)
        if problems:
            raise RunnerError("fixture: " + "; ".join(problems))
        try:
            ents = {s: entmod.resolve(ref, self.runs_dir / "_entries") for s, ref in fixture["seats"].items()}
        except (KeyError, ValueError) as e:
            raise RunnerError(f"entries: {e}") from e
        if fixture["continuity"] == "persistent":
            bad = self.store.check_carry_in(fixture["carry_in"])
            if bad:
                raise RunnerError("carry_in: " + "; ".join(bad))
            if self.series_video_on(fixture):
                # the series waits for the platform's video; a line whose previous match has no complete
                # broadcast video does not go on (loud: the operator re-draws it, series_feed.video_check)
                from . import series_feed  # noqa: PLC0415
                missing = series_feed.video_problems(fixture, self.runs_dir)
                if missing:
                    raise RunnerError("series video: " + "; ".join(missing))
        return task, ents

    def series_video_on(self, fixture: dict | None = None) -> bool:
        """Does a persistent Run here draw (and its next match need) the complete broadcast video? Only a real series
        match: the series feed on (Runner option series_feed, default on), a backend that delivers the feed (not
        Harbor's), and a fixture that is not one of the platform's own checks (NOT_SERIES: the post-match playable
        check and the controller re-tests play a one-match line of their own; such a check was once held to the
        video rule and sealed void)."""
        if self.options.get("series_feed", "on") == "off" or not getattr(self.backend, "delivers_series_feed", True):
            return False
        return ((fixture or {}).get("created") or {}).get("by") not in NOT_SERIES

    def statelog_on(self) -> bool:
        """Does a match without the series video record its StateLog (RCB_RENDER_VIDEO=live)? Yes
        unless the Runner option statelog is off or the backend draws every match's video anyway (its `video`
        option: RCB_RENDER_VIDEO=1, which records the StateLog as well)."""
        if self.options.get("statelog", "on") == "off":
            return False
        return not (getattr(self.backend, "video", False) or getattr(self.backend, "render_video", False))

    def run(self, fixture: dict, *, inject=None, hooks=None) -> list[dict]:
        """Run the fixture until it has a valid result or its reruns are used up; the Run records (dicts)."""
        task, ents = self.resolve(fixture)
        fid = fixture["fixture_id"]
        fdir = self.runs_dir / fid
        old = canon.read_json(fdir / "fixture.json")
        if old and old.get("fixture_digest") != fixture["fixture_digest"]:
            raise RunnerError(f"{fdir}/fixture.json holds another fixture with this id")
        fxmod.save(fixture, fdir / "fixture.json")
        prior = sorted((p for p in fdir.glob("run-*") if (p / "run.json").is_file()),
                       key=lambda p: int(p.name.split("-")[1]))
        records = []
        n = len(prior)
        executed, last, last_reason = 0, None, None
        for p in prior:
            d = read_record_file(p / "run.json") or {}       # unreadable: RunnerError, never "no result"
            if d.get("state") in ("sealed", "judged"):  # ruled, the record perhaps not saying so: that verdict is final
                was = d.get("state")
                d = finish_judging(p, self.store) or d
                if was == "sealed" and d.get("state") == "judged":
                    self.log(f"{d.get('run_id')}: its verdict was written before the record said judged: completed")
            if d.get("state") == "refused" or (p / ABANDONED).is_file():   # an abandoned Run (its driver ended; closed
                continue                                                   # by the next one) played no try
            executed += 1
            last, last_reason = d.get("run_id"), (canon.read_json(p / "verdict.json") or {}).get("rerun", {}).get("reason")
            if (d.get("outcome") or {}).get("valid"):
                self.log(f"{fid}: already has a valid result ({d.get('run_id')})")
                return [d]
        max_runs = int(fixture["rerun"]["max_runs"])
        refusals = 0
        mine: set = set()
        while executed < max_runs:
            stop.check()                               # an operator stop between Runs (eo comp run: worker threads)
            other = self._valid_elsewhere(fdir, mine)  # before EVERY new Run (after a refusal's wait, before a rerun):
            if other is not None:                      # another Runner of this fixture got a valid result meanwhile
                self.log(f"{fid}: already has a valid result ({other.get('run_id')}, played by another Runner): "
                         "adopted, not played again")
                return records + [other]
            while True:                                # run-N claimed exclusively: another Runner's directory is
                n += 1                                 # never shared, the next number is taken
                rid = ids.run_id(fid, n)
                try:
                    rec = RunRecord.create(fdir / f"run-{n}", rid, fixture, attempt=n, rerun_of=last,
                                           rerun_reason=last_reason, backend=self.backend.descriptor())
                    break
                except FileExistsError:
                    continue
            mine.add(rec.dir.name)
            self.log(f"{rid}: start ({self.backend.kind}, task {task.key}, release {task.release[:19]}…)")
            todo = [i for i in (inject or []) if executed + 1 in (i.get("attempts") or [1])]
            self._one(rec, fixture, task, ents, todo, hooks or {})
            records.append(rec.data)
            if rec.state == "refused":
                bad = self._stale_credentials(rec.dir)
                if bad:
                    seats = ", ".join(f"{p['seat']} ({p['route']} {p.get('status')})" for p in bad)
                    wait = credprobe.wait_s(self.options)
                    refusals += 1
                    if wait > 0 and refusals <= self.max_refusals and credprobe.await_redelivery(
                            [f for p in bad for f in p["files"]], wait, stop.pause):
                        self.log(f"{rid}: refused: credentials stale for seat(s) {seats}; re-delivered: trying again")
                        continue
                    self.log(f"{rid}: refused: credentials stale for seat(s) {seats}: re-deliver them (event "
                             f"{credprobe.STALE_EVENT}) and start the fixture again; not retried")
                    break
                if self._refused_for_good(rec.dir):
                    self.log(f"{rid}: refused for a reason waiting cannot fix (above); not retried")
                    break
                refusals += 1
                if refusals > self.max_refusals:
                    self.log(f"{rid}: refused {refusals} times, giving up")
                    break
                self.log(f"{rid}: refused; trying again in {self.refused_wait_s:g} s")
                stop.pause(self.refused_wait_s)
                continue
            executed += 1
            verdict = canon.read_json(rec.dir / "verdict.json") or {}
            if verdict.get("valid"):
                self.log(f"{rid}: valid ({_summary(verdict)})")
                break
            want = bool((verdict.get("rerun") or {}).get("recommended"))
            if (canon.read_json(rec.dir / "platform" / "abort.json") or {}).get("reason") == "image_build":
                self.log(f"{rid}: an image of the Task does not build (the same build fails again): not rerun; "
                         "see the build's lines above (platform/abort.json)")
                want = False                             # a deterministic build failure: no rerun cures it
            creds = monmod.credential_stop(rec.dir)      # a seat's gateway could not authenticate: no rerun cures it
            want = want and creds is None
            lost = monmod.seat_auth_lost(rec.dir)        # an account lost mid-session: the rerun's probe waits for new ones
            if lost:
                self.log(f"{rid}: seat {lost.get('seat')} lost its account mid-session ({lost.get('count')} calls in a "
                         "row rejected): the rerun starts only once its credentials pass the pre-start probe")
            if want and executed < max_runs:
                nxt = ids.run_id(fid, n + 1)
                rec.data["outcome"].update(rerun="scheduled", next_run=nxt)
                rec.save()
                last, last_reason = rid, (verdict.get("rerun") or {}).get("reason")
                delay = float(self.rerun_delay(verdict, rec.data) or 0)
                self.log(f"{rid}: void ({last_reason}); rerun {nxt} of the same fixture"
                         + (f" in {delay:g} s" if delay else ""))
                if delay:
                    stop.pause(delay)
                continue
            rec.data["outcome"].update(rerun="exhausted" if want else "none", next_run=None)
            rec.save()
            self.log(f"{rid}: void, " + ("reruns used up: no result" if want else
                                          "not rerun (a seat's gateway could not authenticate: fix its credentials)"
                                          if creds else "not rerun (the fault is a result)"))
            break
        return records

    @staticmethod
    def _valid_elsewhere(fdir: Path, mine: set) -> dict | None:
        """The record of a judged, valid Run of the fixture that this call did not make (another Runner's), or None.
        Only a judged Run counts: a sealed one is still its own Runner's to judge."""
        for p in sorted(fdir.glob("run-*"), key=lambda q: int(q.name.split("-")[1]) if q.name[4:].isdigit() else 0):
            if p.name in mine or not (p / "run.json").is_file():
                continue
            d = canon.read_json(p / "run.json") or {}
            if d.get("state") == "judged" and (d.get("outcome") or {}).get("valid"):
                return d
        return None

    def _probe_credentials(self, run_dir: Path, pre: dict, ents: dict, mode: str) -> None:
        """The live credential check (framework/run/credprobe.py): one probe call per model seat with its delivered
        credentials; a seat whose account rejects them adds an unmet row credentials.<seat>.live (never waived) and the
        start is refused (the event credentials_stale in the refused Run's platform/events.jsonl)."""
        from framework.backends.base import finish_row  # noqa: PLC0415
        probes = credprobe.check(self.backend, ents, self.options)
        if not probes:
            return
        for p in probes:
            self.log(f"credential probe: seat {p['seat']} ({p['route']}): {p['result']}"
                     + (f" ({p['status']})" if p.get("status") is not None else ""))
        pre["checks"] = list(pre.get("checks") or []) + [finish_row(credprobe.row(p), mode) for p in probes]
        credprobe.record(run_dir, probes)
        if credprobe.stale(probes):
            pre["result"] = "refuse"

    @staticmethod
    def _stale_credentials(run_dir: Path) -> list:
        """The seats whose account rejected the pre-start probe of this refused Run: [{seat, route, status, files}]."""
        d = canon.read_json(Path(run_dir) / "platform" / "credential_probe.json") or {}
        return credprobe.stale(d.get("probes"))

    @staticmethod
    def _refused_for_good(run_dir: Path) -> bool:
        """The pre-start check refused the Run for a row that waiting does not change (a seat's credentials not set:
        REFUSED_FOR_GOOD); the Runner then stops instead of trying again every refused_wait_s."""
        pre = canon.read_json(Path(run_dir) / "preflight.json") or {}
        return any(str(r.get("name", "")).startswith(REFUSED_FOR_GOOD) and not (r.get("ok") or r.get("waived"))
                   for r in pre.get("checks") or [])

    # ------------------------------------------------------------------ one Run
    @staticmethod
    def _level(fixture: dict) -> str | None:
        """The opponent level this Run plays, when the Fixture fixes one: its RCB_LEVEL override, else the level of
        its hidden seed's cell (hidden-pool/match/l4/3 -> "4"); None otherwise."""
        lv = (fixture.get("overrides") or {}).get("RCB_LEVEL")
        if lv not in (None, ""):
            return str(lv)
        seed = fixture.get("seed") or {}
        if seed.get("kind") != "dev" and seed.get("ref"):
            try:
                level = tasks.parse_hidden_ref(seed["ref"])[2]
            except ValueError:
                return None
            return None if level is None else str(level)
        return None

    def _seed_env(self, fixture: dict, task) -> dict:
        seed = fixture["seed"]
        if seed["kind"] == "dev":
            v = str(int(seed["value"]))
            return {"DUEL_SEED": v, "RCB_SEED": v, "RCB_SEED_SALT": "", "RCB_SEED_INDEX": ""}
        if fixture["kind"] != "official":                       # never reached: validate() refuses it first
            raise RunnerError("an ad-hoc fixture never touches the hidden seed pool")
        cell, idx, level = tasks.parse_hidden_ref(seed["ref"])
        cmd = [sys.executable, str(REPO / "tools" / "seeds.py"), "resolve", str(task.path), str(idx)]
        if level is not None:
            cmd += ["--level", str(level)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise RunnerError(f"hidden seed {seed['ref']}: not resolved on this host ({r.stderr.strip()[-200:]})")
        value, _, salt = r.stdout.strip().partition(" ")
        problem = official_seed_problem(value, salt)
        if problem:
            raise RunnerError(f"hidden seed {seed['ref']}: {problem}; an official run plays registered hidden seeds only")
        return {"DUEL_SEED": value, "RCB_SEED": value, "RCB_SEED_SALT": salt, "RCB_SEED_INDEX": str(idx),
                **({"RCB_LEVEL": str(level)} if level is not None else {})}

    def _plan(self, rec: RunRecord, fixture, task, ents, pre, inject, hooks):
        from framework.backends.base import Plan  # noqa: PLC0415
        from framework.backends import model_seats as ms  # noqa: PLC0415
        first = fixture["first"]
        world_env = {**self._seed_env(fixture, task), "FIRST_PLAYER": first, "FIRST_RECEIVER": first,
                     "FIRST_KICKOFF": first,
                     "RO_SEAT_CODES": ",".join(f"{s}={c}" for s, c in fixture["codes"].items())}
        if fixture.get("draws"):            # core 0.5.2: the fixture allows a draw (RO_DRAWS, a fixture variable)
            world_env["RO_DRAWS"] = "1"
        world_env.update({k: str(v) for k, v in (fixture.get("overrides") or {}).items()})
        world_env.update(fingerprint.float_env(self.float_mode))   # the run setting (recorded by the fingerprint)
        seat_env = {}
        for s, ev in ents.items():
            seat_env[s] = entmod.seat_env(ev, s)
            seat_env[s].update((self.options.get("seat_env") or {}).get(s) or {})
        cin, paths = {}, {}
        persistent = fixture["continuity"] == "persistent"
        for s, ev in ents.items():
            paths[s] = {"include": list(ev.persistence.get("snapshot_include") or ["/app/output", "$HOME"]),
                        "exclude": list(ev.persistence.get("snapshot_exclude") or []),
                        "skip": list(ev.persistence.get("snapshot_skip") or [])}
            c = fixture["carry_in"].get(s)
            if persistent and isinstance(c, dict) and c.get("snapshot") not in (None, "empty"):
                cin[s] = {"tar": self.store.tar(c["snapshot"]), "digest": c["snapshot"]}
        cap = self._snapshot_cap(fixture, task) if persistent else None
        feed = {}
        video_wait = 0.0
        grace_s = float(self.options.get("grace_s") if self.options.get("grace_s") is not None else task.grace_s)
        if persistent and self.series_video_on(fixture):
            # the series feed: each seat's earlier matches as a spectator and a
            # referee saw them plus its own record (framework/run/series_feed.py); written under the Run's series/
            # and sealed with its evidence. This match's broadcast video for the next one: drawn whole by the world
            # after the match while the seats' post-match window runs; the Run (and so the line's next match) waits
            # for it after the seats' reclaim (video_wait_s)
            from . import series_feed  # noqa: PLC0415
            feed = series_feed.prepare(fixture, self.store, self.runs_dir, rec.dir / "series", log=self.log)
            if feed:
                self.log(f"{rec.run_id}: series feed for seat(s) {', '.join(sorted(feed))}")
            world_env.update(series_feed.video_env((task.taskspec or {}).get("sport")))   # a sport's own size
            video_wait = series_feed.video_wait_s()
        elif self.statelog_on():
            # every other match records its spectator states live too (core 0.5.28 StateLog,
            # /data/spectator_states.pkl, ~0.05 ms a frame), with no post-match video, so the live channel can draw
            # it; a core before 0.5.28 reads "live" as no video and no StateLog
            world_env["RCB_RENDER_VIDEO"] = "live"
        world_env["RO_CONTINUITY"] = json.dumps(continuity_for_host(fixture, paths, cap), sort_keys=True,
                                                separators=(",", ":"))
        save = fullsave.settings(fixture, self.options)     # 11-05 "save everything" (framework/run/fullsave.py)
        if save["think_raw"]:
            world_env["RO_THINK_RAW"] = "1"
        # a competition's fixture (option `competition`, its eo-competition/1 definition): the brief composed into
        # each seat's instruction and Part B added to `game rules`, once, here; every backend delivers this text
        # (model_seats.seat_brief) and the Run keeps it with its digests (task/brief/, sealed with the evidence)
        brief = ms.seat_brief(task.path, list(ents), self.options.get("competition"))
        ms.write_brief(brief, rec.dir / "task")
        return Plan(run_id=rec.run_id, run_dir=rec.dir, task=task, fixture=fixture, entries=ents, brief=brief,
                    world_env=world_env, seat_env=seat_env, reservation=(pre or {}).get("reservation") or {},
                    carry_in=cin, carry_out=persistent, snapshot_paths=paths, snapshot_store=self.store,
                    snapshot_cap=cap,
                    wall_cap_s=float(self.options.get("wall_cap_s") or task.wall_cap_s),
                    grace_s=grace_s, video_wait_s=video_wait,
                    inject=inject, hooks=hooks, options=self.options,
                    controllers=ckpt.config(task, self.runs_dir, self.options), series_feed=feed, save=save)

    @staticmethod
    def _snapshot_cap(fixture: dict, task) -> int:
        """The persistent disk's soft cap of this Run, the same for every entrant: the Task's (its TaskSpec's
        seat_resources.disk, else the Task package's default, 20 GiB; a Competition's persistent `disk.cap` must equal
        it). Over it the snapshot is still taken (snapshot_over_cap) but not carried (carry.<seat>.carried false); the
        line goes on from its last commit (the Competition's side): these hosts cannot enforce a disk quota yet."""
        return int(task.snapshot_quota)

    def _one(self, rec: RunRecord, fixture, task, ents, inject, hooks) -> None:
        run_dir = rec.dir
        persistent = fixture["continuity"] == "persistent"
        pre, h, plan = None, None, None
        collected, delivered = {}, {}
        abort, interrupted = None, False
        mode = self.options.get("preflight_mode") or ("official" if fixture["kind"] == "official" else "dev")
        cin = {s: {"tar": self.store.tar(c["snapshot"]), "digest": c["snapshot"]}
               for s, c in fixture["carry_in"].items()
               if persistent and isinstance(c, dict) and c.get("snapshot") not in (None, "empty")}
        fxmod.save(fixture, run_dir / "fixture.json")   # the Run directory is self-contained: sealed as evidence
        try:
            req = task.requirements(persistent)
            level = self._level(fixture)                   # core 0.5.13: the platform seat sized for this Run's level
            if level is not None:
                req["level"] = level
            if persistent:
                req.update(snapshot_quota=self._snapshot_cap(fixture, task), snapshot_store=str(self.store.root))
            pre = self.backend.check(rec.run_id, req, ents, task=task, mode=mode, carry_in=cin)
            if pre.get("result") == "accept":     # every start, reruns too: do the seats' accounts take their credentials?
                self._probe_credentials(run_dir, pre, ents, mode)
            canon.write_json(run_dir / "preflight.json", pre)
            gpus = [v for k, v in ((pre.get("reservation") or {}).get("env") or {}).items()
                    if k.startswith("RCB_POOL_GPU_")]
            adm = admission.admit(gpus=gpus, official=mode == "official",    # the roster binds official runs
                                  executes_here=self.backend.executes_here())
            canon.write_json(run_dir / "admission.json", adm)
            rec.update(admission=admission.schema_view(adm),
                       preflight={"ref": "preflight.json", "result": pre["result"]})
            if pre["result"] != "accept" or adm["decision"] != "admit":
                self.backend.release_reservation(pre)
                why = [r["name"] for r in pre["checks"] if not (r["ok"] or r.get("waived"))] + adm.get("reasons", [])
                self.log(f"{rec.run_id}: refused before the start: {why}")
                for r in pre["checks"]:          # the credentials rows say which seat lacks which variable (names only);
                    if not (r["ok"] or r.get("waived")) and (    # whole_cores names who holds the cores
                            str(r.get("name", "")).startswith(REFUSED_FOR_GOOD) or r.get("name") == "whole_cores"):
                        self.log(f"{rec.run_id}: {r['name']}: {r.get('offer')}")
                rec.to("refused")
                return
            plan = self._plan(rec, fixture, task, ents, pre, inject, hooks)
            keep_task_files(task, run_dir / "task")
            rec.to("provisioning")
            h = self.backend.provision(plan)
            rec.stamp(provisioned=ids.utc_now())
            self.backend.start(h)
            rec.to("running")
            timers = [self._arm_fault(h, f) for f in inject]
            mon = self._arm_breach_monitor(h, task, fixture)
            if hooks.get("running"):
                hooks["running"](self.backend, h)
            end = self.backend.wait(h, time.time() + outer_bound_s(task, plan.wall_cap_s))
            for t in timers:
                t.cancel()
            if mon is not None:
                mon.set()
            canon.write_json(run_dir / "platform" / "end.json", end)
        except Exception as e:  # noqa: BLE001  (provisioning or the match failed: the Run is aborted, still judged)
            abort = f"{type(e).__name__}: {str(e)[:2500 if 'image build failed' in str(e) else 500]}"
            self.log(f"{rec.run_id}: aborted: {abort}")
            canon.write_json(run_dir / "platform" / "abort.json",
                             {"reason": _abort_code(e), "detail": abort, "at": ids.utc_now(), "state": rec.state})
            if rec.state in ("created", "provisioning", "running"):
                rec.to("aborted")
        except KeyboardInterrupt:       # the operator stopped the runner (SIGINT, or SIGTERM via stop_on_signals)
            interrupted = True
            self.log(f"{rec.run_id}: interrupted by the operator; cleaning up, sealing and judging it (void)")
            canon.write_json(run_dir / "platform" / "abort.json",
                             {"reason": "operator_interrupt", "detail": "the runner was stopped by its operator",
                              "at": ids.utc_now(), "state": rec.state})
            if rec.state in ("created", "provisioning", "running"):
                rec.to("aborted")
        finally:
            if h is not None:
                try:
                    collected = self.backend.collect(h, run_dir) or {}
                except Exception as e:  # noqa: BLE001
                    collected = {"error": f"{type(e).__name__}: {e}"}
                    self.log(f"{rec.run_id}: collect failed: {e}")
                try:
                    delivered = self.backend.release(h) or {}
                except Exception as e:  # noqa: BLE001
                    delivered = {"error": f"{type(e).__name__}: {e}"}
                    self.log(f"{rec.run_id}: release failed: {e}")
            elif pre is not None:
                self.backend.release_reservation(pre)
        if h is not None and plan is not None:
            try:                                # the raw logs and node captures recompressed, platform/fullsave.json
                fullsave.finalize(run_dir, None, plan.save)
            except Exception as e:  # noqa: BLE001
                self.log(f"{rec.run_id}: fullsave finalize failed: {e}")
        if rec.state == "refused":
            return
        self._record(rec, fixture, task, ents, plan, collected, delivered)
        if plan is not None and plan.video_wait_s and _provisioned(rec):
            self._series_video(rec)
        if plan is not None and _provisioned(rec):
            self._video_record(rec, plan)
        rec.to("sealing")
        ev = evidence.seal(run_dir, rec.run_id, fixture["fixture_id"], fixture["task"]["release"],
                           missing=collected.get("missing"), seats=list(ents), carry=persistent)
        rec.data["evidence"] = {"ref": evidence.FILE, "digest": ev["evidence_digest"]}
        rec.to("sealed", sealed=ev["sealed_at"])
        verdict = self.judge(run_dir, fixture=fixture, run=rec.data, evidence=ev, task=task)
        canon.write_json(run_dir / "verdict.json", verdict)
        rec.data["verdict"] = judging.verdict_view(verdict)
        rec.data["outcome"]["valid"] = bool(verdict.get("valid"))
        rec.to("judged", judged=ids.utc_now())
        if verdict.get("valid") and persistent:
            for s, c in rec.data["carry"].items():
                if c.get("out_candidate") and c.get("carried", True):   # over the soft cap: taken, never advanced
                    self.store.mark_advanceable(c["out_candidate"], rec.run_id)
        if verdict.get("valid"):
            self._post_match(rec, task, ents)
        if interrupted:
            raise RunnerInterrupted(f"{rec.run_id}: stopped by the operator (the Run is sealed and judged void)")

    def _series_video(self, rec: RunRecord) -> None:
        """A persistent Run's broadcast video (always complete): platform/series_video.json (sealed with the
        Run) says whether the world drew the whole match, checked, and how long the series waited for it. Without
        it the series step is invalid, loudly: the line's next match is refused until the video is there."""
        from . import series_feed  # noqa: PLC0415
        c = series_feed.video_check(rec.dir)
        waits = [e for e in _events(rec.dir) if e.get("ev") == "series_video"]
        out = {"schema": "eo-series-video/1", "required": True, "valid": bool(c["ok"]), "why": c["why"],
               **c["facts"], **({"waited_s": waits[-1].get("waited_s"), "state": waits[-1].get("state")}
                                if waits else {})}
        canon.write_json(rec.dir / "platform" / "series_video.json", out)
        if c["ok"]:
            self.log(f"{rec.run_id}: series video complete ({c['facts'].get('frames')} frames at "
                     f"{c['facts'].get('fps')} fps" + (f", the series waited {out['waited_s']} s)" if waits else ")"))
        else:
            self.log(f"{rec.run_id}: ERROR: SERIES VIDEO MISSING: {c['why']}. The series step is invalid: the line's "
                     "next match will not start until this match's complete video is in world/ (platform/"
                     "series_video.json)")

    def _video_record(self, rec: RunRecord, plan) -> None:
        """platform/video.json (framework/run/video.py, sealed with the Run): the match's video, or why it has none and
        the render job that draws it (a fresh match: by design only the StateLog, no video on the match machine).
        Never fails the Run."""
        from . import video  # noqa: PLC0415
        try:
            v = video.record(rec.dir, persistent=plan.fixture.get("continuity") == "persistent",
                             series_video=bool(plan.video_wait_s),
                             statelog=plan.world_env.get("RCB_RENDER_VIDEO") == "live", task_dir=plan.task.path,
                             sport=(plan.task.taskspec or {}).get("sport") or plan.task.sport,
                             run=rec.data, fixture=plan.fixture)
        except Exception as e:  # noqa: BLE001
            self.log(f"{rec.run_id}: video record failed: {type(e).__name__}: {e}")
            return
        if v.get("video") == "recorded" and v.get("complete"):
            return
        self.log(f"{rec.run_id}: video: none ({v.get('reason') or v.get('why')}), "
                 + ("render job available (platform/video.json; python3 -m framework.run.video "
                    f"{rec.dir} --command docker --out DIR)" if v.get("render_job") else "NO render job: "
                    + str(v.get("why"))))

    def _post_match(self, rec: RunRecord, task, ents) -> None:
        """The post-match step's check (framework/ckpt/postmatch.py, decided 10-24), after the verdict: each model
        seat's controller.toml from the post-match window, its playable check in a clean seat, the fallback to the
        last deploy's program; controllers/postmatch.json. Never part of the evidence or the verdict, never raises.
        Runner option post_match_check (else $EO_POST_MATCH_CHECK): inline (the replay matches run now, on this
        backend's kind) | record (the submission only; the check is deferred: `eo post-match RUNS...` runs every
        pending one later, in a batch) | off. Default (postmatch.default_mode): inline when the match ran on this
        machine, record when a batch scheduler or a remote host ran it (backend.executes_here() False: each check
        would be one more scheduler job, and the Run would wait for it in the queue)."""
        from framework.ckpt import postmatch  # noqa: PLC0415
        mode = str(self.options.get("post_match_check") or os.environ.get("EO_POST_MATCH_CHECK")
                   or postmatch.default_mode(self.backend))
        if mode == "off" or postmatch.settings(task) is None or not (rec.dir / "controllers").is_dir():
            return
        seats = [s for s, ev in ents.items() if not ev.builtin]
        if not seats:
            return
        kw = {"backend": "compose"}
        if getattr(self.backend, "kind", None) == "apptainer":       # the replays run where the match ran
            kw = {"backend": "apptainer", "site": getattr(self.backend, "site", None)}
        try:
            out = postmatch.run(rec.dir, seats, task, run_check=mode == "inline", log=self.log, **kw)
            self.log(f"{rec.run_id}: post-match step: " + "; ".join(
                f"{s} {r.get('submitted')} playable={r.get('playable')}"
                + (f" fallback={r['fallback'].get('playable')}" if (r.get("fallback") or {}).get("used") else "")
                for s, r in out["seats"].items()))
        except Exception as e:  # noqa: BLE001  (a diagnostic: the Run is judged already)
            self.log(f"{rec.run_id}: post-match step failed: {type(e).__name__}: {e}")

    def _arm_breach_monitor(self, h, task, fixture):
        """framework/run/monitor.py, on every Run with an eo-taskspec Task. integrity.abort = at_breach (decided 10-21,
        on by default): it ends the match through the Host's management channel once the world's lag spike, a seat's
        lost model access or the world-progress heartbeat is past the Task's tolerance, so a void match stops holding
        its seats; off only for a Task without at_breach, or a non-official fixture with the Runner option
        integrity_abort="off" (EO_INTEGRITY_ABORT=off). Safeguard (b) always: no seat arrived by the barrier's wait
        plus the preparation window, the Run ends."""
        if not isinstance(getattr(task, "taskspec", None), dict) or not task.taskspec:
            return None
        guard = monmod.enabled(task, fixture, self.options)
        return monmod.Monitor(self.backend, h, task.taskspec, self.log, guard=guard).start()

    def _arm_fault(self, h, f: dict):
        def fire():
            try:
                out = self.backend.inject(h, f["fault"])
                self.log(f"fault injected: {f['fault']} ({out})")
            except Exception as e:  # noqa: BLE001
                self.log(f"fault injection {f['fault']} failed: {e}")
        t = threading.Timer(float(f.get("after_s", 60)), fire)
        t.daemon = True
        t.start()
        return t

    def _record(self, rec: RunRecord, fixture, task, ents, plan, collected: dict, delivered: dict) -> None:
        """Fill the Run record from what the backend collected and delivered (actual values only)."""
        run_dir = rec.dir
        world = run_dir / "world"
        final = canon.read_json(world / "final.json") or {}
        world_env = (collected.get("world_env") or {})
        overrides = dict(fixture.get("overrides") or {})
        images, built = tasks.lock_images(task, collected.get("images") or {})
        fp = fingerprint.build(self.backend.descriptor(), task, images, world_env, world,
                               list(ents), extra_numeric=collected.get("numeric"), overrides=overrides)
        if built:
            fp["images_built"] = built                       # the seat image built from the locked context
        if getattr(task, "verified", None):                  # the Task package's check at the start, whole
            fp["task_package"] = task.verified
        if collected.get("seat_runtime"):                    # what ran each seat: adapter, harness version, install
            fp["seat_runtime"] = collected["seat_runtime"]   # egress cut, credential names (ComposeBackend)
        opened = {s: canon.read_json(run_dir / "seats" / s / "agent" / "resume.json") for s in ents}
        if any(opened.values()):                             # how each seat's harness opened (persistent: the Entry's
            fp["resume"] = {s: r for s, r in opened.items() if r}   # resume policy; the adapter's own record)
        canon.write_json(run_dir / "fingerprint.json", fp)
        rec.data["execution_fingerprint"] = fingerprint.schema_view(fp)
        t0 = final.get("t0") or {}
        lag = final.get("sim_lag") or {}
        integ = final.get("integrity") if isinstance(final.get("integrity"), dict) else {}

        def reading(k, old=None):                # core 0.4.0's integrity report, else the gen-1 sim_lag reading
            v = integ.get(k)
            return v if v is not None else old
        rec.data["delivered"] = {
            "world": _world_view(delivered.get("world") or {}),
            "seats": {s: _seat_view(v) for s, v in (delivered.get("seats") or {}).items()},
            "timing": {"t0_source": t0.get("source"),
                       "slowdown_measured": (round(lag["run_wall_s"] / lag["run_sim_s"], 3)
                                             if lag.get("run_sim_s") else None),
                       "world_lag_max_s": reading("world_lag_max_s", lag.get("late_max_s")),
                       "world_lag_p99_s": reading("world_lag_p99_s"),
                       "late_step_p99_s": reading("late_step_p99_s", lag.get("late_p99_s")),
                       "render_miss_fraction": reading("render_miss_fraction"),
                       "plan_miss_fraction": reading("plan_miss_fraction")}}
        access = model_access_of(world, list(ents), evs_end(collected.get("events") or []))
        if access:                       # each seat's time lost to model-service failures (the Judge recomputes it)
            rec.data["delivered"]["model_access"] = access
        evs = collected.get("events") or []
        sessions = {}
        arrivals = t0.get("arrivals") or {}
        for s in ents:
            a = arrivals.get(s)
            sessions[s] = {"arrived": ids.utc_of(a) if isinstance(a, (int, float)) else None,
                           "harness_exits": [{"at": e["at"], "code": e.get("code")} for e in evs
                                             if e.get("ev") == "harness_exit" and e.get("seat") == s]}
            rc = [e["at"] for e in evs if e.get("ev") == "seat_reclaimed" and e.get("seat") == s]
            if rc:
                sessions[s]["reclaimed"] = rc[-1]
        rec.data["sessions"] = sessions
        if isinstance(t0.get("epoch"), (int, float)):
            rec.data["timeline"]["t0"] = ids.utc_of(t0["epoch"])
        for k_ev, k_tl in (("match_start", "match_start"), ("match_end", "match_end")):
            e = [x for x in evs if x.get("ev") == k_ev]
            if e:
                rec.data["timeline"][k_tl] = e[-1]["at"]
        if delivered.get("released_at"):
            rec.data["timeline"]["released"] = delivered["released_at"]
        rec.data["safeguards"] = safeguards_of(evs, delivered, bool(rec.data["timeline"].get("match_start")))
        cout = collected.get("carry_out") or {}
        cfail = collected.get("carry_failed") or {}
        persistent = fixture["continuity"] == "persistent"
        for s, c in rec.data["carry"].items():
            o = cout.get(s) or {}
            c["out_candidate"] = o.get("digest")
            _carry_fields(c, o, ((plan.snapshot_paths.get(s) or {}).get("exclude") if plan else None) or [])
            why = cfail.get(s) or (collected.get("error") if persistent and not o and _provisioned(rec) else None)
            if why:                        # not collected: the line cannot go on before `eo collect RUN` takes it
                c["out_failed"] = str(why)[:300]
        if delivered.get("remote_kept"):
            rec.data["remote_kept"] = delivered["remote_kept"]
        rec.save()


def safeguards_of(events: list, delivered: dict, started: bool) -> dict:
    """run.schema `safeguards` (decided 10-21, the three that make "allocated at the start, released at the end" hold):
    when the seats were reclaimed after the match (its end + grace; null: never started), whether the Run ended
    because no seat arrived, what the release removed (the Run's own containers, by its compose project)."""
    ended = [e["t"] for e in events if e.get("ev") == "match_end" and isinstance(e.get("t"), (int, float))]
    after = [e["at"] for e in events if e.get("ev") == "seat_reclaimed" and
             (not ended or (e.get("t") or 0) >= min(ended))]
    rm = delivered.get("removed") or {}
    return {"seats_reclaimed": after[0] if (started and after) else None,
            "no_arrival_end": any(e.get("ev") == "no_arrival" for e in events),
            "containers_removed": {"at": rm.get("at") or delivered.get("released_at") or ids.utc_now(),
                                   "count": int(rm.get("count") or 0), "leftover": int(rm.get("leftover") or 0)}}


def evs_end(events: list) -> float | None:
    """The match end (epoch) the backend saw, for the calls that count; None: every call."""
    t = [e.get("t") for e in events if e.get("ev") == "match_end" and isinstance(e.get("t"), (int, float))]
    return min(t) if t else None


def model_access_of(world: Path, seats: list, end: float | None) -> dict:
    """run.schema delivered.model_access: per seat with a gateway log, the time lost to model-service failures
    (framework/judge/gateway.py model_access: {lost_s, gateway_s, provider_s, unknown_s}) of the calls started before
    the match end."""
    from framework.judge import evidence as jev, gateway  # noqa: PLC0415
    out = {}
    for s in seats:
        f = Path(world) / f"think_calls_{s}.jsonl"
        if f.is_file() and f.stat().st_size:
            out[s] = gateway.model_access(jev.read_jsonl(f), end)
    return out


def _world_view(w: dict) -> dict:
    """eo-run/1 delivered.world: what the world container got (the full record stays in platform/delivered.json)."""
    from . import alloc  # noqa: PLC0415
    out = {"cpuset": w.get("cpuset") or "", "whole_cores": int(w.get("whole_cores") if w.get("whole_cores") is not None
                                                                else alloc.whole_cores(w.get("cpuset") or "")),
           "memory": w.get("memory") or "0MiB"}
    if w.get("host"):
        out["host"] = w["host"]
    return out


SEAT_KEYS = ("cpuset", "whole_cores", "memory", "gpu", "pids", "memory_layout", "network", "egress_cut")


def _seat_view(v: dict) -> dict:
    out = {k: v[k] for k in SEAT_KEYS if v.get(k) is not None}
    out["gpu"] = v.get("gpu")
    out.setdefault("memory_layout", "per_container")
    for k, d in (("cpuset", ""), ("whole_cores", 0), ("memory", "0MiB"), ("network", "unknown")):
        out.setdefault(k, d)
    return out


def _provisioned(rec: RunRecord) -> bool:
    """The Run got as far as a match (a carry-out was due): provisioned."""
    return bool(rec.data["timeline"].get("provisioned"))


def _events(run_dir: Path) -> list:
    """The Run's platform events (platform/events.jsonl), [] without the file."""
    out = []
    try:
        for line in (Path(run_dir) / "platform" / "events.jsonl").read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return out


def _carry_fields(c: dict, o: dict, declared: list) -> None:
    """A seat's run.schema carry fields from its carry-out snapshot record (base.snapshot_streams)."""
    if "bytes" in o:
        c["out_bytes"] = o["bytes"]
        c["disk_bytes"] = o["bytes"]   # the persistent disk's use, counted as the snapshot counts it (credentials
        #                                and what the harness reinstalls not counted; game status counts the same)
        c["carried"] = bool(o.get("digest")) and not o.get("over_cap")   # the soft cap (decided 10-21)
    if "excluded" in o:            # the declared credential paths that were present and left out
        c["excluded"] = _declared(o["excluded"], declared or [], o.get("home"))
    if o.get("taken_at"):
        c["taken_at"] = o["taken_at"]


def late_collect(run_dir, backend, log=None) -> dict:
    """`eo collect RUN`: what the backend's collect left on the remote side (its kept run directory) collected now
    (backend.retry_collect). A carry-out taken now fills the Run's carry (out_candidate, collected_late; out_failed
    gone) and, the Run being valid, becomes advanceable, so the line can go on; the Run's evidence and verdict stay
    as they were sealed. remote_kept follows the retry (what is still missing; collected_at once nothing is)."""
    log = log or (lambda *a: say("[eo]", *a, file=sys.stderr))
    rec = RunRecord.load(Path(run_dir))
    out = backend.retry_collect(Path(run_dir))
    valid = rec.state == "judged" and bool((rec.data.get("outcome") or {}).get("valid"))
    now = ids.utc_now()
    for s, o in (out.get("carry_out") or {}).items():
        c = rec.data["carry"].get(s)
        if c is None:
            continue
        c["out_candidate"] = o.get("digest")
        _carry_fields(c, o, o.get("declared") or [])
        c.pop("out_failed", None)
        c["collected_late"] = now
        if valid and c.get("out_candidate") and c.get("carried", True):
            carry.SnapshotStore(Path(o["store"])).mark_advanceable(c["out_candidate"], rec.run_id)
            log(f"{rec.run_id}: seat {s}: carry-out {c['out_candidate']} collected, advanceable")
    for r in out.get("failed") or []:
        if r.get("kind") == "carry_out" and r.get("seat") in rec.data["carry"]:
            rec.data["carry"][r["seat"]]["out_failed"] = str(r.get("error"))[:300]
    rec.data["remote_kept"] = out.get("remote_kept")
    rec.save()                           # the one change to a judged record: the carry-out it was waiting for
    return out


def _declared(paths, patterns, home) -> list:
    """The adapter's declared credential paths ($HOME form) that matched a path left out of the snapshot."""
    from . import entries as entmod  # noqa: PLC0415
    out = []
    for pat in patterns:
        exp = entmod.expand_home([pat], home or "/root")[0].rstrip("/")
        if any(p == exp or p.startswith(exp + "/") for p in paths):
            out.append(pat)
    return out or list(paths)


def outer_bound_s(task, wall_cap_s: float) -> float:
    """Seconds from the start after which the Runner stops waiting whatever happens: the preparation, the start
    barrier's wait and the wall cap (the Host's own cap counts from t0, the backend's fallback a margin after it; the
    preparation give-back may move both by up to its cap), plus the world's finalisation and the
    grace period."""
    timing = (task.taskspec or {}).get("timing") or {} if isinstance(getattr(task, "taskspec", None), dict) else {}
    from framework.judge import gateway  # noqa: PLC0415
    integ = (task.taskspec or {}).get("integrity") if isinstance(getattr(task, "taskspec", None), dict) else None
    giveback = gateway.giveback_cap(((integ or {}).get("tolerance") or {}).get("model_access_lost"))
    t0_wait = ((timing.get("start_barrier") or {}).get("t0_wait_s")) or T0_WAIT_DEFAULT_S
    # WAIT_SLACK_S holds the default grace (300 s); a longer one (a persistent Task's post-match window) adds the rest
    extra = max(0.0, float(timing.get("grace_s") or 0) - GRACE_IN_SLACK_S)
    cont = getattr(task, "continuity", None)
    if isinstance(cont, (tuple, list)) and tuple(cont) == ("persistent",):   # the series video, after the grace
        from . import series_feed  # noqa: PLC0415
        extra += series_feed.video_wait_s()
    return float(task.prepare_s or 0) + float(t0_wait) + float(wall_cap_s) + giveback + WAIT_SLACK_S + extra


def continuity_for_host(fixture: dict, paths: dict, cap: int | None, warn_at: float | None = None) -> dict:
    """What the Host tells each seat in the spec's `continuity` (seat-protocol.schema.yaml): the mode, and for a
    persistent fixture each seat's position and line length (from its carry_in), what is carried (workspace = the
    seat's /app/output, home = $HOME, from the Entry's snapshot paths), the persistent disk's soft cap (`disk`: cap
    bytes, the warning fraction) and each seat's snapshot paths (`paths`: include / exclude / skip, so that `game
    status` counts the use as the snapshot will). Passed as RO_CONTINUITY."""
    out = {"mode": fixture["continuity"]}
    if fixture["continuity"] == "persistent":
        seats = {}
        for s, c in (fixture.get("carry_in") or {}).items():
            if isinstance(c, dict):
                inc = (paths.get(s) or {}).get("include") or []
                carried = [k for k, p in (("workspace", "/app/output"), ("home", "$HOME")) if p in inc]
                if any(p not in ("/app/output", "$HOME") for p in inc):
                    carried.append("harness_state")          # the harness's own sessions and memory (its state dirs)
                p = paths.get(s) or {}
                seats[s] = {"position": c.get("position"), "of": c.get("of"), "carried": carried,
                            "paths": {k: list(p.get(k) or []) for k in ("include", "exclude", "skip")}}
        out.update(seats=seats, disk={"cap_bytes": int(cap), "warn_at": float(warn_at if warn_at is not None
                                                                              else tasks.disk_warn_at())} if cap else None)
    return out


class RunnerInterrupted(KeyboardInterrupt):
    """The operator stopped the runner during a Run: the Run was cleaned up, sealed and judged; no rerun follows."""


def say(*a, file=None) -> None:
    """print() for a terminal that may be gone (a dropped ssh session): a write error is dropped, never raised into
    the cleanup that has to seal the Run and release the backend."""
    try:
        print(*a, file=file or sys.stdout, flush=True)
    except (OSError, ValueError):
        pass


def detach_terminal() -> None:
    """After a hang-up: flush what Python holds, then point those of fds 1 and 2 that are a terminal at /dev/null
    (every write to a hung-up terminal fails with EIO, which would break the cleanup that seals the Run, releases the
    backend and cancels its job). A file or pipe (nohup's nohup.out, a redirect) is left as it is."""
    for name in ("stdout", "stderr"):
        f = getattr(sys, name, None)
        try:
            if f is not None:
                f.flush()
        except (OSError, ValueError):
            pass
    ttys = []
    for fd in (1, 2):            # a terminal is a character device (isatty() itself fails once it has hung up);
        try:                     # a file or a pipe is not
            if stat.S_ISCHR(os.fstat(fd).st_mode):
                ttys.append(fd)
        except OSError:
            pass
    if not ttys:
        return
    try:
        null = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return
    for fd in ttys:
        try:
            os.dup2(null, fd)
        except OSError:
            pass
    os.close(null)
    for name, fd in (("stdout", 1), ("stderr", 2)):
        f = getattr(sys, name, None)
        if fd in ttys and f is not None:
            try:
                f.flush()
            except (OSError, ValueError):      # bytes still buffered for the dead terminal: drop them
                try:
                    setattr(sys, name, open(os.devnull, "w"))
                except OSError:
                    pass


def stop_on_signals(cooperative: bool = False) -> None:
    """SIGTERM, SIGHUP and SIGINT stop the runner cleanly (KeyboardInterrupt in the main thread: the backend collects
    and releases the Run's containers, networks and reservation, the Run is sealed and judged void). A SIGHUP inherited
    as ignored (nohup) stays ignored: the runner plays on. SIGINT is restored too: a runner started in the background
    by a non-interactive shell ignores it otherwise. cooperative (eo comp run, Runners in worker threads): the signal
    sets framework.run.stop.STOP instead, and every Runner stops at its next check (the backends' wait loops, the
    pause before a retry) through the same path."""
    import signal  # noqa: PLC0415

    def stop_now(signum, frame):
        stop.STOP.set()
        if signum == signal.SIGHUP:      # the terminal is gone: the clean stop must not die on a print to it, nor
            detach_terminal()             # on the further hang-ups the kernel sends (one stop is enough)
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        raise KeyboardInterrupt(f"signal {signum}")

    def stop_later(signum, frame):
        if signum == signal.SIGHUP:
            detach_terminal()
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        stop.STOP.set()
    handler = stop_later if cooperative else stop_now
    signal.signal(signal.SIGTERM, handler)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:   # nohup ignores it: the runner then plays on, as asked
        signal.signal(signal.SIGHUP, handler)    # a dropped ssh session: stop cleanly (cancel the job), never die
    signal.signal(signal.SIGINT, handler if cooperative else signal.default_int_handler)


def keep_task_files(task, tdir: Path) -> list[str]:
    """The Task release's files the match ran under, copied into task/ of the Run directory (sealed as evidence, read
    by the Judge before the package): taskspec.json, instruction.md, manifest.lock.json and the release record (the
    registry's record when the release is registered, else the package's release.json; a gen-1 task gets a stub
    record of the Runner's release digest), plus the legacy verifier's contract.json and scoring hook sport_grade.py."""
    src = Path(task.path)
    tdir.mkdir(parents=True, exist_ok=True)
    wrote = []

    def put(name: str, p: Path):
        if p.is_file():
            shutil.copyfile(p, tdir / name)
            wrote.append(name)
    try:
        spec = tasks._taskspec_file(src)
    except FileNotFoundError:
        spec = None
    if spec is not None:
        put("taskspec.json", spec)
    put("instruction.md", src / "instruction.md")
    put("manifest.lock.json", src / "manifest.lock.json")
    put("contract.json", src / "tests" / "contract.json")
    put("sport_grade.py", src / "tests" / "sport_grade.py")
    trel, _ = tasks._task_package()
    reg = trel.lookup(task.release) if trel is not None and (src / "manifest.lock.json").is_file() else None
    if reg:
        canon.write_json(tdir / "release.json", reg)
        wrote.append("release.json")
    elif (src / "release.json").is_file():
        put("release.json", src / "release.json")
    else:
        canon.write_json(tdir / "release.json", {"schema": "eo-task-release/1", "task_key": task.key,
                                                 "release": task.release, "preimage": task.preimage,
                                                 "status": task.status, "stub": True})
        wrote.append("release.json")
    return wrote


def _abort_code(e: Exception) -> str:
    text = str(e).lower()
    for needle, code in (("address pool", "network_address_pool"), ("fully subnetted", "network_address_pool"),
                         ("no room", "capacity"), ("is not the carry-in snapshot", "carry_in_mismatch"),
                         ("not the locked one", "image_not_locked"), ("compose up failed", "environment_start"),
                         ("carry-in", "carry_in_failed"), ("harness install", "seat_setup"),
                         ("image build failed", "image_build")):
        if needle in text:
            return code
    return f"backend:{type(e).__name__}"


def _summary(v: dict) -> str:
    sides = v.get("sides") or {}
    score = ":".join(str((sides.get(s) or {}).get("score")) for s in sides)
    return f"winner {v.get('winner')}, {score}"
