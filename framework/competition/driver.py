"""The Competition driver: plan, admit, run (through a RunnerPort), record, advance, aggregate, export. It owns one
state directory:

    competition.json       the frozen definition (its digest opens the ledger; a changed definition is refused)
    catalog.json           the Task release and Entry records the competition was planned with
    fixtures/<id>.json     the sealed Fixtures (eo-fixture/1), written when a planned row can be played
    ledger.events.jsonl    the append-only ledger (ledger.py)
    ledger.json            the ledger materialized as eo-competition-ledger/1, with the standings
    standings.json         every table of the aggregation (aggregate.py)

The three operations of the draft (fwspec §7): plan (make the fixtures), advance (read Verdicts, commit persistent
snapshots, make the next fixtures), aggregate. Execution stays with the Runner: `run` hands each playable Fixture to
a RunnerPort and records what it reports; `advance` collects results another process produced.
"""
from __future__ import annotations

import fcntl
import os
import secrets
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from . import aggregate as agg, canon, fixtures as fixtures_mod, league, model, persistent, records as records_mod, \
    schedule, validate
from .ledger import Ledger, LedgerError

COMPETITION_FILE = "competition.json"
CATALOG_FILE = "catalog.json"
FIXTURES_DIR = "fixtures"
LEDGER_FILE = "ledger.json"
STANDINGS_FILE = "standings.json"


def _run_word(run: dict) -> str:
    if run.get("valid") is None:
        return str(run.get("state"))
    return "valid" if run["valid"] else "void"


def draw_code(taken, rng=None) -> str:
    """An anonymous code Opponent-<1..999> not yet taken (drawn without replacement, never derived from a name)."""
    free = [i for i in range(1, 1000) if f"Opponent-{i}" not in set(taken)]
    if not free:
        raise model.CompetitionError("all 999 codes are taken")
    return f"Opponent-{(rng or secrets.SystemRandom()).choice(free)}"



def stop_requested() -> bool:
    """The operator asked to stop (eo comp run: SIGTERM / SIGINT set framework.run.stop.STOP); False without the
    Runner package (a dry run)."""
    try:
        from framework.run import stop  # noqa: PLC0415
    except ImportError:
        return False
    return stop.requested()

LOCK_FILE = ".lock"


def proc_start(pid) -> str | None:
    """The start time of process PID on this host (/proc/<pid>/stat field 22), or None (gone, or no /proc)."""
    try:
        s = Path(f"/proc/{int(pid)}/stat").read_text()
        return s[s.rfind(")") + 2:].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def this_driver() -> dict:
    """This process as a competition driver: {"pid", "host", "start"} (the start time tells a reused pid apart)."""
    return {"pid": os.getpid(), "host": os.uname().nodename, "start": proc_start(os.getpid())}


def driver_text(d: dict) -> str:
    return f"pid {d.get('pid')} on {d.get('host')}" + (f" (start {d['start']})" if d.get("start") else "")


def parse_driver(text: str) -> dict | None:
    import re  # noqa: PLC0415
    m = re.search(r"pid (\d+) on (\S+)(?: \(start (\S+)\))?", text or "")
    return {"pid": int(m.group(1)), "host": m.group(2), "start": m.group(3)} if m else None


def driver_gone(d: dict) -> bool | None:
    """True: a driver of this host that has ended (its pid gone, or now another process); False: it runs; None: it
    ran on another host (this host cannot tell)."""
    if d.get("host") != os.uname().nodename:
        return None
    now = proc_start(d.get("pid"))
    return now is None or (d.get("start") is not None and now != d.get("start"))


def lock_state(state_dir, takeover: bool = False) -> "object":
    """One `eo comp run` per competition: an exclusive lock on STATE/.lock (the open file; closing it, or the process
    ending however it ends, releases it), the holder ("pid N on HOST (start T)") written into it and cleared by a clean
    end (release_state). Refused in one CompetitionError sentence: a lock held now; a file system without locks; a
    driver that did not end cleanly on ANOTHER host (this host cannot tell whether it runs: --takeover once checked);
    one of this host that still runs (the lock did not hold it out). A driver of this host that ended is taken over.
    The lock keeps drivers apart only where flock works across the hosts that run them (KNOWN_ISSUES)."""
    import errno  # noqa: PLC0415
    f = open(Path(state_dir) / LOCK_FILE, "a+", encoding="utf-8")
    f.seek(0)
    text = f.read().strip()
    before = parse_driver(text)
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        f.close()
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
            raise model.CompetitionError(f"{state_dir}: another `eo comp run` holds this competition "
                                         f"({text or 'a driver'}); wait for it to end or stop it first (one driver "
                                         "per competition: two would play a fixture twice)") from None
        raise model.CompetitionError(f"{state_dir}: its file system refuses file locks ({e.strerror}); `eo comp run` "
                                     "needs one to keep a second driver out: put the competition's state on a file "
                                     "system with working (cluster-wide) flock, e.g. a local disk "
                                     "(EO_COMPETITIONS_DIR or eo comp plan --state)") from None
    me = this_driver()
    if before and (before["pid"], before["host"]) != (me["pid"], me["host"]):
        gone = driver_gone(before)
        why = None
        if gone is None and not takeover:
            why = (f"the last driver of this competition, {driver_text(before)}, did not end cleanly and this host "
                   f"cannot tell whether it still runs: check on {before['host']} that no `eo comp run` of it runs "
                   "there, then start again with --takeover")
        elif gone is False:
            why = (f"its last driver, {driver_text(before)}, still runs on this host although the lock is free (a file "
                   "system whose locks do not hold): stop it first")
        if why:
            fcntl.flock(f, fcntl.LOCK_UN)
            f.close()
            raise model.CompetitionError(f"{state_dir}: {why}")
    f.seek(0)
    f.truncate()
    f.write(driver_text(me) + "\n")
    f.flush()
    f.taken_over = driver_text(before) if before else None    # the driver that ended without a clean end
    f.me = me
    return f


def release_state(f) -> None:
    """A clean end of the driver: its text cleared (the next driver, from any host, starts without --takeover)."""
    try:
        f.seek(0)
        f.truncate()
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)
    except (OSError, ValueError):
        pass
    finally:
        f.close()


def driver_alive(state_dir) -> str | None:
    """The holder ("pid N on HOST ...") when a driver holds the competition's lock now, else None."""
    import errno  # noqa: PLC0415
    lk = Path(state_dir) / LOCK_FILE
    if not lk.is_file():
        return None
    with open(lk, "a+", encoding="utf-8") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            f.seek(0)
            if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                return f"unknown (no file locks here: {e.strerror})"
            return f.read().strip() or "a driver"
        fcntl.flock(f, fcntl.LOCK_UN)
        return None


class Driver:
    def __init__(self, state_dir: Path | str, *, catalog: model.Catalog | None = None, clock=None, alias_rng=None):
        self.dir = Path(state_dir)
        rec = canon.read_json(self.dir / COMPETITION_FILE)
        if not isinstance(rec, dict):
            raise model.CompetitionError(f"{self.dir}: no {COMPETITION_FILE} (create the state with Driver.create)")
        self.comp = model.Competition(rec, source=str(self.dir / COMPETITION_FILE))
        snap = canon.read_json(self.dir / CATALOG_FILE) or []
        own = model.RecordCatalog(records_mod.RecordSet(snap), source=str(self.dir / CATALOG_FILE))
        self.catalog = model.ChainCatalog(own, catalog) if catalog is not None else own
        self.clock = clock or canon.utc_now
        self.rng = alias_rng
        self.ledger = Ledger(self.dir, clock=self.clock)
        self.tasks = {r["key"]: self.catalog.task(r) for r in self.comp.task_refs}
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- creation
    @classmethod
    def create(cls, comp: model.Competition, state_dir: Path | str, catalog: model.Catalog, **kw) -> "Driver":
        """Freeze `comp` into a state directory (an existing state must hold the same definition)."""
        d = Path(state_dir)
        old = canon.read_json(d / COMPETITION_FILE)
        opened = (d / "ledger.events.jsonl").is_file()
        if isinstance(old, dict) and canon.digest(old) != comp.digest:
            if opened:
                raise model.CompetitionError(f"{d} holds another definition of {old.get('competition_id')} (a frozen "
                                             "competition does not change; use a new state directory)")
            old = None                      # never planned: the definition is not frozen yet and may be replaced
        d.mkdir(parents=True, exist_ok=True)
        if not isinstance(old, dict):
            canon.write_json(d / COMPETITION_FILE, comp.rec)
            (d / CATALOG_FILE).unlink(missing_ok=True)
        snap = canon.read_json(d / CATALOG_FILE) or []
        have = {canon.digest(r) for r in snap}
        for ref in comp.task_refs:
            t = catalog.task(ref)
            if t is not None:
                for r in (t.release_record, t.taskspec, t.lock):
                    if isinstance(r, dict) and r.get("schema") and canon.digest(r) not in have:
                        snap.append(r)
                        have.add(canon.digest(r))
        for e in comp.entrants:
            info = catalog.entry(e["entry"])
            if info is not None and info.record and canon.digest(info.record) not in have:
                snap.append(info.record)
                have.add(canon.digest(info.record))
        canon.write_json(d / CATALOG_FILE, snap)
        return cls(d, catalog=catalog, **kw)

    # ---------------------------------------------------------------- reading
    @property
    def state(self):
        return self.ledger.state

    def entrants(self) -> list:
        return self.state.entrants() or self.comp.entrant_names

    def entry_infos(self) -> dict:
        out = {}
        for e in self.comp.entrants:
            out[e["entrant"]] = self.catalog.entry(e["entry"])
        for a in self.state.admitted:
            if not a.get("initial"):
                out[a["entrant"]] = self.catalog.entry(a["entry"])
        return out

    def check(self) -> validate.Report:
        rep = validate.check(self.comp, self.tasks, self.entry_infos(), entrants=self.entrants(),
                             opened=self.state.competition_id is not None)
        if self.state.competition_digest and self.state.competition_digest != self.comp.digest:
            rep.error("the ledger was opened for another definition of this competition")
        return rep

    def fixture(self, fixture_id: str) -> dict | None:
        return canon.read_json(self.dir / FIXTURES_DIR / f"{fixture_id}.json")

    def _ctx(self) -> schedule.Context:
        return schedule.Context(comp=self.comp, tasks=self.tasks, entrants=self.entrants(), state=self.state)

    # ---------------------------------------------------------------- plan
    def plan(self, *, codes: dict | None = None) -> dict:
        """Open the ledger, admit the starting entrants, draw their codes (or take `codes`, entrant -> Opponent-<n>,
        e.g. to reproduce a published draw), plan every fixture the strategy knows now and make the playable ones.
        Idempotent."""
        with self._lock:
            rep = self.check()
            if not rep.ok:
                raise model.CompetitionError(f"{self.comp.id}: " + "; ".join(rep.errors))
            st = self.state
            if st.competition_id is None:
                self.ledger.append("open", competition_id=self.comp.id, competition_digest=self.comp.digest,
                                   strategy=self.comp.strategy, mode=self.comp.mode, official=self.comp.official,
                                   policies=self.comp.policies.as_dict())
            for k, e in enumerate(self.comp.entrants):
                if not any(a["entrant"] == e["entrant"] and a["entry"] == e["entry"] for a in self.state.admitted):
                    self.ledger.append("admit", entrant=e["entrant"], entry=dict(e["entry"]),
                                       joined=e.get("joined") or self.clock(), index=k, initial=True)
            self._codes(codes)
            planned = []
            if not self.state.rows:
                strat = schedule.get(self.comp.strategy)
                planned = self._append_rows(strat.plan(self._ctx()))
            made = self._make("plan")
            return {"planned": planned, "made": made, "warnings": rep.warnings}

    def _codes(self, preset: dict | None = None) -> None:
        for e in self.state.entrants():
            if self.state.code(e) is None:
                taken = [c for c, _ in self.state.aliases.values()]
                code = (preset or {}).get(e) or draw_code(taken, self.rng)
                if not model.OPPONENT_CODE.match(code):
                    raise model.CompetitionError(f"code {code!r} is not Opponent-<1..999>")
                self.ledger.append("alias", entrant=e, code=code)

    def _append_rows(self, rows: list) -> list:
        out = []
        for r in rows:
            ev = r.as_event()
            ev["entries"] = {e: dict(self.state.entry_of(e)) for e in dict.fromkeys(r.seats.values())}
            self.ledger.append("plan", **ev)
            out.append(r.fixture_id)
        return out

    def _make(self, how: str) -> list:
        """Seal every planned row whose predecessors have their results (fresh rows at once)."""
        made = []
        strat = self.comp.strategy
        by = strat if self.comp.mode == "fresh" else f"{strat} ({how})"   # as the draft's examples write it
        for row in self.state.ordered_rows():
            if not persistent.can_make(self.state, row):
                continue
            row = self.state.rows[row.fixture_id]
            task = self.tasks.get(row.task)
            entries = {e: row.entries.get(e) or self.state.entry_of(e) for e in row.seats.values()}
            codes = {e: self.state.code(e) for e in row.seats.values()}
            fx = fixtures_mod.build(self.comp, task, row, entries=entries, codes=codes,
                                    carry_in=persistent.carry_in(self.comp, self.state, row),
                                    created_at=self.clock(), created_by=by)
            canon.write_json(self.dir / FIXTURES_DIR / f"{row.fixture_id}.json", fx)
            self.ledger.append("fixture", fixture_id=row.fixture_id, fixture_digest=fx["fixture_digest"])
            made.append(row.fixture_id)
        return made

    # ---------------------------------------------------------------- open boards
    def admit(self, entrant: str, entry_ref: dict, at: str | None = None) -> dict:
        """Admit an entrant (or a new version of one) to an open board and plan its fixtures."""
        with self._lock:
            strat = schedule.get(self.comp.strategy)
            adm = self.comp.admission or {}
            if not strat.admits or not adm.get("open"):
                raise model.CompetitionError(f"{self.comp.id} admits no entrants after the start "
                                             f"({self.comp.strategy}, admission.open {adm.get('open')})")
            if self.comp.mode != "fresh":
                raise model.CompetitionError("admission over time is for fresh competitions only")
            if self.state.competition_id is None:
                raise model.CompetitionError("plan the competition before admitting entrants")
            if not model.ENTRY_ID.match(str(entry_ref.get("entry", ""))) or \
                    model.entrant_of(entry_ref["entry"]) != entrant:
                raise model.CompetitionError(f"{entry_ref.get('entry')} is not an Entry of {entrant}")
            info = self.catalog.entry(entry_ref)
            if info is None and self.comp.official:
                raise model.CompetitionError(f"{entry_ref['entry']} is not in the catalog (official boards check the "
                                             "Entry's digest and kind)")
            if info is not None:
                if info.digest != entry_ref.get("entry_digest"):
                    raise model.CompetitionError(f"{entry_ref['entry']}: digest {entry_ref.get('entry_digest')} but "
                                                 f"the record has {info.digest}")
                if self.comp.official and info.kind != "agent":
                    raise model.CompetitionError(f"{entry_ref['entry']}: a {info.kind} Entry on an official board")
            versions = [a for a in self.state.admitted if a["entrant"] == entrant]
            if versions:
                if self.comp.policies.open_board_new_version == "new_seed_set_after_period":
                    played = {r.labels.get("seed_group") for r in self.state.rows.values()
                              if r.labels.get("entrant") == entrant}
                    groups = (self.comp.params.get("seed_groups") or [])
                    active = self.state.seed_group or (groups[0]["id"] if groups else None)
                    if active in played:
                        raise model.CompetitionError(
                            f"{entrant} already played seed group {active or '(the only one)'}: a new version enters "
                            "only with the next seed group (policy open_board_new_version, decision 12)")
            if info is not None and info.record:
                self._remember([info.record])
            index = len(self.state.admitted)
            self.ledger.append("admit", entrant=entrant, entry=dict(entry_ref), joined=at or self.clock(),
                               index=index, initial=False)
            self._codes()
            planned = self._append_rows(strat.admit(self._ctx(), entrant, index))
            made = self._make("admit")
            return {"planned": planned, "made": made}

    def _remember(self, recs: list) -> None:
        """Add records (an admitted Entry) to the state's catalog snapshot, so later commands find them."""
        snap = canon.read_json(self.dir / CATALOG_FILE) or []
        have = {canon.digest(r) for r in snap}
        new = [r for r in recs if canon.digest(r) not in have]
        if not new:
            return
        snap += new
        canon.write_json(self.dir / CATALOG_FILE, snap)
        own = model.RecordCatalog(records_mod.RecordSet(snap), source=str(self.dir / CATALOG_FILE))
        rest = self.catalog.catalogs[1:] if isinstance(self.catalog, model.ChainCatalog) else []
        self.catalog = model.ChainCatalog(own, *rest)

    def rotate_seed_group(self, group: str) -> None:
        ids = [g["id"] for g in self.comp.params.get("seed_groups") or []]
        if group not in ids:
            raise model.CompetitionError(f"seed group {group!r} is not one of {ids}")
        self.ledger.append("seed_group", group=group)

    def close(self) -> None:
        self.ledger.append("close")

    # ---------------------------------------------------------------- run, record, advance
    def playable(self, resume: bool = True) -> list:
        """Rows that can go to the Runner now, in plan order (ready; running too when resuming after a stop)."""
        ok = ("ready", "running") if resume else ("ready",)
        return [r for r in self.state.ordered_rows() if r.status in ok]

    def record(self, report) -> dict:
        """Record what the Runner reports for one fixture: every new attempt, persistent commits, the final result or
        no_result. Idempotent (attempts already recorded are skipped)."""
        with self._lock:
            fid = report.fixture_id
            row = self.state.rows.get(fid)
            if row is None:
                raise model.CompetitionError(f"{fid} is not a fixture of {self.comp.id}")
            if row.terminal:
                return {"fixture_id": fid, "status": row.status, "new_runs": 0}
            fx = self.fixture(fid)
            if fx is None:
                raise model.CompetitionError(f"{fid}: not made yet (no sealed fixture)")
            if self.comp.mode == "persistent":    # nothing of a report whose valid Run's carry-out is missing
                bad = [m for att in report.attempts if att.run_id not in row.run_ids
                       for m in persistent.incomplete_carry(att)]
                if bad:
                    raise persistent.CarryIncomplete("; ".join(bad))
            new = 0
            for att in report.attempts:
                if att.run_id in self.state.rows[fid].run_ids:
                    continue
                if att.verdict is not None and att.verdict.get("fixture_id") != fid:
                    raise model.CompetitionError(f"{att.run_id}: the verdict is for {att.verdict.get('fixture_id')}")
                self.ledger.append("run", fixture_id=fid, **att.as_event())
                new += 1
                if self.comp.mode == "persistent" and att.executed and att.valid is not None:
                    for ev in persistent.commits_for(self.comp, self.state, self.state.rows[fid], fx, att):
                        self.ledger.append("commit", **ev)
            status = report.status
            row = self.state.rows[fid]
            runs = row.runs
            if status == "resolved":
                res = agg.result_from_verdict(report.final.verdict, row, self.tasks.get(row.task))
                self.ledger.append("resolve", fixture_id=fid, final_run=report.final.run_id, result=res,
                                   summary=agg.summary_line(res, runs))
            elif status == "no_result":
                last = report.executed[-1] if report.executed else None
                self.ledger.append("no_result", fixture_id=fid, summary=agg.summary_line(None, runs),
                                   reason=(f"{last.run_id}: void, rerun {last.rerun}" if last else "no execution"))
                if self.comp.mode == "persistent" and row.seed.get("kind") == "hidden":
                    self.ledger.append("retire_seed", fixture_id=fid, seed_ref=row.seed["ref"],
                                       lines=sorted(persistent.lines_of(self.state, row).values()))
            return {"fixture_id": fid, "status": self.state.rows[fid].status, "new_runs": new}

    def _climb(self) -> list:
        strat = schedule.get(self.comp.strategy)
        return self._append_rows(strat.advance(self._ctx()))

    def advance(self, runner=None) -> dict:
        """Collect results the Runner already has for ready / running fixtures (when a runner is given), then plan
        the next rows (ladder climb) and make every fixture that became playable (persistent lines)."""
        recorded, blocked = [], {}
        if runner is not None:
            for row in self.playable(resume=True):
                rep = runner.collect(row.fixture_id)
                if rep is not None and rep.attempts:
                    try:
                        recorded.append(self.record(rep))
                    except persistent.CarryIncomplete as e:   # its lines wait; the other fixtures go on
                        blocked[row.fixture_id] = str(e)
                    except (model.CompetitionError, LedgerError) as e:   # one fixture's bad record never stops
                        blocked[row.fixture_id] = f"{type(e).__name__}: {e}"   # the others (reported, not recorded)
        with self._lock:
            planned = self._climb()
            made = self._make("advance")
        return {"recorded": recorded, "planned": planned, "made": made, **({"blocked": blocked} if blocked else {})}

    def run(self, runner, *, max_fixtures: int | None = None, resume: bool = True, log=None) -> dict:
        """Hand playable fixtures to the Runner until nothing is playable: at most schedule.concurrency in flight,
        a freed slot is refilled as soon as a fixture comes back (its result recorded, the fixtures it unblocks
        made). A persistent line is never in flight twice: its next fixture is made only after this one's result.
        Only this thread writes the ledger; the Runner calls run in worker threads."""
        log = log or (lambda *_: None)
        done, failed, inflight = [], {}, {}
        started = 0

        def one(fid):
            try:
                return runner.run(self.fixture(fid)), None
            except Exception as e:  # noqa: BLE001  (a Runner refusal stops this fixture, not the competition)
                return None, f"{type(e).__name__}: {e}"
            except KeyboardInterrupt as e:            # the operator stopped the run: the Runner cleaned up its Run
                return None, f"stopped by the operator ({e})"

        try:
            self._run_pool(runner, one, done, failed, inflight, max_fixtures, resume, log)
        finally:                                    # a clean end gives back this driver's fixture claims
            if hasattr(runner, "release_claims"):
                runner.release_claims()
        return {"ran": done, "failed": failed, "counts": self.state.counts()}

    def _run_pool(self, runner, one, done, failed, inflight, max_fixtures, resume, log) -> None:
        started = 0
        with ThreadPoolExecutor(max_workers=self.comp.concurrency) as pool:
            while True:
                while len(inflight) < self.comp.concurrency and (max_fixtures is None or started < max_fixtures) \
                        and not stop_requested():          # an operator stop: nothing new is handed out
                    nxt = next((r for r in self.playable(resume) if r.fixture_id not in failed
                                and r.fixture_id not in inflight and r.fixture_id not in done), None)
                    if nxt is None:
                        break
                    if nxt.status == "ready":
                        self.ledger.append("start", fixture_id=nxt.fixture_id)
                    inflight[nxt.fixture_id] = pool.submit(one, nxt.fixture_id)
                    started += 1
                if not inflight:
                    break
                finished, _ = wait(list(inflight.values()), return_when=FIRST_COMPLETED)
                for fid in [f for f, fut in inflight.items() if fut in finished]:
                    rep, err = inflight.pop(fid).result()
                    if err:
                        failed[fid] = err
                        log(f"{fid}: {err}")
                        continue
                    try:
                        out = self.record(rep)
                    except persistent.CarryIncomplete as e:   # the next match of its lines never starts empty
                        failed[fid] = f"carry-out incomplete, the line waits: {e}"
                        log(f"{fid}: {failed[fid]}")
                        continue
                    except (model.CompetitionError, LedgerError) as e:   # e.g. another driver recorded it first:
                        failed[fid] = str(e)                              # one sentence, the others go on
                        log(f"{fid}: {failed[fid]}")
                        continue
                    log(f"{fid}: {out['status']} ({len(rep.attempts)} run(s))")
                    done.append(fid)
                    if out["status"] not in ("resolved", "no_result"):   # the Runner stopped without a result
                        failed[fid] = f"no result yet ({rep.status}: refused, or stopped before its reruns ended)"
                self.advance()

    # ---------------------------------------------------------------- results
    def league_stats(self) -> dict | None:
        """The league-stats file next to the ledger (league_table@1; written by `eo comp league-stats`)."""
        return canon.read_json(self.dir / league.LEAGUE_STATS_FILE)

    def aggregate(self, *, write: bool = True) -> dict:
        report = agg.aggregate(self.comp, self.state, self.tasks, as_of=self.clock(), league_stats=self.league_stats())
        if write:
            canon.write_json(self.dir / STANDINGS_FILE, report)
            canon.write_json(self.dir / LEDGER_FILE, self.ledger_record(report))
        return report

    def ledger_record(self, report: dict | None = None, *, public: bool = False) -> dict:
        report = report or agg.aggregate(self.comp, self.state, self.tasks, as_of=self.clock(),
                                         league_stats=self.league_stats())
        reveal = not public or (self.state.closed and self.comp.aliasing.get("reveal", "after_competition")
                                == "after_competition")
        return self.state.to_record(report["standings"], reveal_aliases=reveal)

    def status(self, *, public: bool = False) -> dict:
        st = self.state
        reveal = not public or (st.closed and self.comp.aliasing.get("reveal") == "after_competition")
        rows = []
        for r in st.ordered_rows():
            rows.append({"fixture_id": r.fixture_id, "status": r.status, "task": r.task, "seats": dict(r.seats),
                         "seed": r.seed["ref"] if r.seed.get("kind") == "hidden" else f"dev {r.seed['value']}",
                         "first": r.first, "runs": [f"{x['run_id']}:{_run_word(x)}" for x in r.runs],
                         "summary": r.summary, "depends_on": r.depends_on, "labels": dict(r.labels),
                         "lines": dict(r.lines)})
        return {"competition_id": self.comp.id, "strategy": self.comp.strategy, "mode": self.comp.mode,
                "taxonomy": self.comp.taxonomy(self.tasks), "official": self.comp.official, "closed": st.closed,
                "counts": st.counts(),
                "entrants": [{"entrant": e, "code": st.code(e) if reveal else None} for e in st.entrants()],
                "lines": [{"line": ln.line, "entrant": ln.entrant, "position": ln.position, "snapshot": ln.snapshot,
                           "commits": len(ln.commits)} for ln in st.lines.values()],
                "fixtures": rows}

    def records(self) -> list[dict]:
        """This competition's own records: the definition, every sealed fixture, the ledger."""
        out = [self.comp.rec]
        for r in self.state.ordered_rows():
            fx = self.fixture(r.fixture_id)
            if fx is not None:
                out.append(fx)
        out.append(self.ledger_record())
        return out

    def catalog_records(self) -> list[dict]:
        """The Task release and Entry records this competition uses (for an export the spec checker can read)."""
        out = []
        for t in self.tasks.values():
            if t is not None:
                out += [r for r in (t.taskspec, t.lock, t.release_record) if isinstance(r, dict) and r.get("schema")]
        refs = [e["entry"] for e in self.comp.entrants] + [a["entry"] for a in self.state.admitted]
        for ref in refs:
            info = self.catalog.entry(ref)
            if info is not None and info.record:
                out.append(info.record)
        return out


def export(out_dir: Path | str, drivers: list, *, runners: list | None = None, extra: list | None = None) -> list:
    """Write the records of several competitions as YAML files the spec checker reads (one record per document, each
    record once): 00_common.yaml (entries, task releases, extra records such as a Season) and one file per
    competition (definition, fixtures, runs, evidence, world reports, verdicts, ledger)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen: set = set()

    def fresh(recs):
        keep = []
        for r in recs:
            d = canon.digest(r)
            if d not in seen:
                seen.add(d)
                keep.append(r)
        return keep

    common = []
    for d in drivers:
        common += d.catalog_records()
    common += list(extra or [])
    files = [out / "00_common.yaml"]
    _write_yaml(files[0], fresh(common))
    for i, d in enumerate(drivers):
        recs = d.records()
        runner = (runners or [None] * len(drivers))[i]
        if runner is not None and hasattr(runner, "records"):
            ledger = recs.pop()
            for r in d.state.ordered_rows():
                recs += runner.records(r.fixture_id)
            recs.append(ledger)
        f = out / f"{d.comp.id}.yaml"
        _write_yaml(f, fresh(recs))
        files.append(f)
    return files


def _write_yaml(path: Path, recs: list) -> None:
    import json  # noqa: PLC0415
    text = "".join("---\n" + json.dumps(r, sort_keys=False, ensure_ascii=False) + "\n" for r in recs)
    path.write_text(text, encoding="utf-8")


__all__ = ["Driver", "export", "draw_code", "LedgerError"]
