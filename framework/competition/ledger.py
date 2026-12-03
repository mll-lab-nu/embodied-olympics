"""The Competition's ledger: an append-only event log (ledger.events.jsonl) and the state it replays to, materialized as
an eo-competition-ledger/1 record (fwspec competition-ledger.schema.yaml).

Events (one JSON object per line, `seq` from 1, `at` UTC):
    open        competition_id, competition_digest, strategy, mode, official, policies
    alias       entrant, code                   the entrant's anonymous code, drawn once, fixed in this competition
    admit       entrant, entry, joined, index, initial
    plan        fixture_id, task, seats {seat: entrant}, entries {entrant: EntryRef}, seed, first, labels, lines,
                depends_on                                                                    -> row `planned`
    fixture     fixture_id, fixture_digest      the sealed Fixture exists                       -> `ready`
    start       fixture_id                      handed to the Runner                            -> `running`
    run         fixture_id, run_id, attempt, state, valid, rerun, next_run, verdict_digest, faults, carry, termination
                                                one execution as the Runner reports it (void runs and their reruns
                                                stay listed; a refused run executed nothing)
    resolve     fixture_id, final_run, result, summary                                         -> `resolved`
    no_result   fixture_id, summary, reason     reruns used up (or a void the Runner does not rerun) -> `no_result`
    commit      line, entrant, position, fixture_id, run_id, carry_in, carry_out, committed, seed_ref
                                                persistent: a valid run's carry-out becomes the line's next carry-in;
                                                a void run's candidate is recorded with committed false
    retire_seed fixture_id, seed_ref, lines     persistent no_result: the seed is spent for both lines
    seed_group  group                           open board: the active seed group (all groups committed up front)
    close                                       no more fixtures; aliases may be revealed (aliasing.reveal)

Row states: planned -> ready -> running -> resolved | no_result. Every transition is checked when an event is
appended and again when the log is replayed; a log that breaks a rule does not load.
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

from . import canon

EVENTS_FILE = "ledger.events.jsonl"
TERMINAL = ("resolved", "no_result")
NOT_EXECUTED = ("refused", "abandoned")   # attempts that are recorded but played nothing that counts: a refusal,
#                                          and a Run its driver left under way, closed by the next driver


class LedgerError(ValueError):
    pass


@dataclass
class Row:
    fixture_id: str
    task: str
    seats: dict
    seed: dict
    first: str
    labels: dict = field(default_factory=dict)
    lines: dict = field(default_factory=dict)
    depends_on: list = field(default_factory=list)
    entries: dict = field(default_factory=dict)     # entrant -> EntryRef bound at planning
    draws: bool = False                             # core 0.5.2: the fixture allows a draw (round robin)
    order: int = 0
    status: str = "planned"
    fixture_digest: str | None = None
    runs: list = field(default_factory=list)        # run events, in order
    final_run: str | None = None
    result: dict | None = None
    summary: str | None = None

    @property
    def run_ids(self) -> list:
        return [r["run_id"] for r in self.runs]

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL


@dataclass
class Commit:
    position: int
    fixture_id: str
    run_id: str
    carry_in: str
    carry_out: str | None
    committed: bool
    seed_ref: str | None = None

    def as_record(self) -> dict:
        out = {"position": self.position, "fixture_id": self.fixture_id, "run_id": self.run_id,
               "carry_in": self.carry_in, "carry_out": self.carry_out, "committed": self.committed}
        if self.seed_ref:
            out["seed_ref"] = self.seed_ref
        return out


@dataclass
class Line:
    line: str
    entrant: str
    commits: list = field(default_factory=list)

    @property
    def committed(self) -> list:
        return [c for c in self.commits if c.committed]

    @property
    def position(self) -> int:
        """The position the line's next fixture takes."""
        return 1 + len(self.committed)

    @property
    def snapshot(self) -> str:
        c = self.committed
        return c[-1].carry_out if c else "empty"

    @property
    def from_run(self) -> str | None:
        c = self.committed
        return c[-1].run_id if c else None


@dataclass
class LedgerState:
    competition_id: str | None = None
    competition_digest: str | None = None
    opened: dict = field(default_factory=dict)
    seq: int = 0
    aliases: dict = field(default_factory=dict)      # entrant -> (code, at)
    admitted: list = field(default_factory=list)     # admit events, in order
    rows: dict = field(default_factory=dict)         # fixture_id -> Row (plan order)
    lines: dict = field(default_factory=dict)        # line -> Line
    retired: dict = field(default_factory=dict)      # line -> [seed refs]
    seed_group: str | None = None
    closed: bool = False

    # ---------------------------------------------------------------- reading
    def entrants(self) -> list:
        """Entrant names in admission order (initial entrants first)."""
        out = []
        for a in self.admitted:
            if a["entrant"] not in out:
                out.append(a["entrant"])
        return out

    def entry_of(self, entrant: str) -> dict | None:
        """The entrant's current EntryRef (its latest admission)."""
        refs = [a["entry"] for a in self.admitted if a["entrant"] == entrant]
        return refs[-1] if refs else None

    def index_of(self, entrant: str) -> int:
        return self.entrants().index(entrant)

    def code(self, entrant: str) -> str | None:
        a = self.aliases.get(entrant)
        return a[0] if a else None

    def ordered_rows(self) -> list:
        return sorted(self.rows.values(), key=lambda r: r.order)

    def counts(self) -> dict:
        out = {s: 0 for s in ("planned", "ready", "running", "resolved", "no_result")}
        for r in self.rows.values():
            out[r.status] += 1
        return out

    # ---------------------------------------------------------------- applying events
    def apply(self, ev: dict) -> None:
        """Check one event against the state, then apply it (nothing changes when the check fails)."""
        t = ev.get("type")
        fn = getattr(self, f"_ev_{t}", None)
        if fn is None:
            raise LedgerError(f"event {ev.get('seq')}: unknown type {t!r}")
        if t != "open" and self.competition_id is None:
            raise LedgerError(f"event {ev.get('seq')} ({t}): the log must start with an open event")
        fn(ev, check=True)
        fn(ev, check=False)
        self.seq = int(ev.get("seq") or self.seq + 1)

    def _row(self, ev) -> Row:
        r = self.rows.get(ev.get("fixture_id"))
        if r is None:
            raise LedgerError(f"event {ev.get('seq')} ({ev['type']}): no planned fixture {ev.get('fixture_id')!r}")
        return r

    def _ev_open(self, ev, check):
        if check:
            if self.competition_id is not None:
                raise LedgerError("the log is already open")
            return
        self.competition_id = ev["competition_id"]
        self.competition_digest = ev.get("competition_digest")
        self.opened = {k: v for k, v in ev.items() if k not in ("type", "seq", "at")}

    def _ev_alias(self, ev, check):
        if check:
            if ev["entrant"] in self.aliases:
                raise LedgerError(f"{ev['entrant']} already has the code {self.aliases[ev['entrant']][0]}")
            if any(c == ev["code"] for c, _ in self.aliases.values()):
                raise LedgerError(f"code {ev['code']} is taken (codes are drawn without replacement)")
            return
        self.aliases[ev["entrant"]] = (ev["code"], ev.get("at"))

    def _ev_admit(self, ev, check):
        if check:
            if self.closed:
                raise LedgerError("the competition is closed")
            if any(a["entrant"] == ev["entrant"] and a["entry"] == ev["entry"] for a in self.admitted):
                raise LedgerError(f"{ev['entry']['entry']} is already admitted")
            return
        self.admitted.append({k: ev[k] for k in ("entrant", "entry", "joined", "index", "initial") if k in ev})

    def _ev_plan(self, ev, check):
        if check:
            if ev["fixture_id"] in self.rows:
                raise LedgerError(f"fixture {ev['fixture_id']} is already planned")
            for d in ev.get("depends_on") or []:
                if d not in self.rows:
                    raise LedgerError(f"{ev['fixture_id']} depends on unknown fixture {d}")
            if self.closed:
                raise LedgerError("the competition is closed")
            return
        self.rows[ev["fixture_id"]] = Row(fixture_id=ev["fixture_id"], task=ev["task"], seats=dict(ev["seats"]),
                                          seed=dict(ev["seed"]), first=ev["first"], labels=dict(ev.get("labels") or {}),
                                          lines=dict(ev.get("lines") or {}), depends_on=list(ev.get("depends_on") or []),
                                          entries=dict(ev.get("entries") or {}), order=len(self.rows),
                                          draws=bool(ev.get("draws")))

    def _ev_fixture(self, ev, check):
        r = self._row(ev)
        if check:
            if r.status != "planned":
                raise LedgerError(f"{r.fixture_id}: a fixture is made once (status {r.status})")
            for d in r.depends_on:
                if not self.rows[d].terminal:
                    raise LedgerError(f"{r.fixture_id}: made before {d} has its result")
            return
        r.fixture_digest = ev["fixture_digest"]
        r.status = "ready"

    def _ev_start(self, ev, check):
        r = self._row(ev)
        if check:
            if r.status not in ("ready", "running"):
                raise LedgerError(f"{r.fixture_id}: cannot start from {r.status}")
            return
        r.status = "running"

    def _ev_run(self, ev, check):
        r = self._row(ev)
        if check:
            if r.status in TERMINAL:
                raise LedgerError(f"{r.fixture_id}: {ev.get('run_id')} was reported after the fixture's result was "
                                  f"recorded ({r.status}): another driver played it too; that run is not recorded "
                                  "(one `eo comp run` per competition)")
            if r.status not in ("ready", "running"):
                raise LedgerError(f"{r.fixture_id}: a run reported while {r.status}")
            if ev["run_id"] in r.run_ids:
                raise LedgerError(f"{ev['run_id']} is already recorded")
            if not str(ev["run_id"]).startswith(r.fixture_id + "/run-"):
                raise LedgerError(f"{ev['run_id']} is not a run of {r.fixture_id}")
            prev = [x for x in r.runs if x.get("state") not in NOT_EXECUTED]
            if prev and prev[-1].get("valid"):
                raise LedgerError(f"{r.fixture_id}: a run after a valid run ({prev[-1]['run_id']})")
            return
        r.runs.append({k: v for k, v in ev.items() if k not in ("type", "seq", "at", "fixture_id")})
        r.status = "running"

    def _ev_resolve(self, ev, check):
        r = self._row(ev)
        if check:
            if r.terminal:
                raise LedgerError(f"{r.fixture_id}: already {r.status}")
            done = [x for x in r.runs if x.get("state") not in NOT_EXECUTED]
            if not done or not done[-1].get("valid") or done[-1]["run_id"] != ev["final_run"]:
                raise LedgerError(f"{r.fixture_id}: resolved only by its last run, which must be valid")
            return
        r.status, r.final_run, r.result, r.summary = "resolved", ev["final_run"], ev.get("result"), ev.get("summary")

    def _ev_no_result(self, ev, check):
        r = self._row(ev)
        if check:
            if r.terminal:
                raise LedgerError(f"{r.fixture_id}: already {r.status}")
            done = [x for x in r.runs if x.get("state") not in NOT_EXECUTED]
            if done and (done[-1].get("valid") or done[-1].get("rerun") == "scheduled"):
                raise LedgerError(f"{r.fixture_id}: no_result needs a last void run that is not rerun")
            return
        r.status, r.final_run, r.result, r.summary = "no_result", None, None, ev.get("summary")

    def _ev_commit(self, ev, check):
        ln = self.lines.get(ev["line"])
        if check:
            if ln is not None and ln.entrant != ev["entrant"]:
                raise LedgerError(f"line {ev['line']} belongs to {ln.entrant}, not {ev['entrant']}")
            pos = ln.position if ln else 1
            snap = ln.snapshot if ln else "empty"
            if ev["position"] != pos:
                raise LedgerError(f"line {ev['line']}: commit at position {ev['position']}, expected {pos} "
                                  "(a void run and its rerun share a position)")
            if ev["carry_in"] != snap:
                raise LedgerError(f"line {ev['line']} position {pos}: carry_in {ev['carry_in']} is not the last "
                                  f"committed snapshot {snap}")
            if ev["committed"] and not ev.get("carry_out"):
                raise LedgerError(f"line {ev['line']}: a committed run needs its carry-out snapshot")
            seed = ev.get("seed_ref")
            if ev["committed"] and seed and ln is not None and seed in [c.seed_ref for c in ln.committed]:
                raise LedgerError(f"line {ev['line']}: seed {seed} again (no hidden seed twice in a line)")
            return
        if ln is None:
            ln = self.lines[ev["line"]] = Line(ev["line"], ev["entrant"])
        ln.commits.append(Commit(ev["position"], ev["fixture_id"], ev["run_id"], ev["carry_in"], ev.get("carry_out"),
                                 bool(ev["committed"]), ev.get("seed_ref")))

    def _ev_retire_seed(self, ev, check):
        if check:
            return
        for ln in ev.get("lines") or []:
            self.retired.setdefault(ln, []).append(ev["seed_ref"])

    def _ev_seed_group(self, ev, check):
        if check:
            return
        self.seed_group = ev["group"]

    def _ev_close(self, ev, check):
        if check:
            return
        self.closed = True

    # ---------------------------------------------------------------- the spec record
    def to_record(self, standings: dict | None = None, *, reveal_aliases: bool = True) -> dict:
        """The eo-competition-ledger/1 record of this state."""
        rec = {"schema": "eo-competition-ledger/1", "competition_id": self.competition_id,
               "aliases": ([{"entrant": e, "code": c, "assigned_at": at} for e, (c, at) in self.aliases.items()]
                           if reveal_aliases else [])}
        later = [a for a in self.admitted if not a.get("initial")]
        if later:
            rec["entrants"] = [{"entrant": a["entrant"], "entry": a["entry"], "joined": a["joined"]} for a in later]
        rows = []
        for r in self.ordered_rows():
            row = {"fixture_id": r.fixture_id, "status": r.status, "runs": r.run_ids, "final_run": r.final_run,
                   "summary": r.summary}
            if r.result is not None:
                row["result"] = r.result
            if r.status == "planned":
                planned = {"seats": dict(r.seats)}
                if r.seed.get("kind") == "hidden":
                    planned["seed_ref"] = r.seed["ref"]
                row["planned"] = planned
            if r.labels:
                row["labels"] = {k: v for k, v in r.labels.items() if isinstance(v, (str, int, float))
                                 and not isinstance(v, bool)}
            rows.append(row)
        rec["fixtures"] = rows
        rec["lines"] = [{"line": ln.line, "entrant": ln.entrant, "commits": [c.as_record() for c in ln.commits]}
                        for ln in self.lines.values()]
        rec["standings"] = standings or {"rule": "", "as_of": canon.utc_now(), "rows": []}
        return rec


class Ledger:
    """The event log of one competition (thread- and process-safe appends)."""

    def __init__(self, directory: Path | str, clock=None):
        self.dir = Path(directory)
        self.path = self.dir / EVENTS_FILE
        self.clock = clock or canon.utc_now
        self._lock = threading.RLock()
        self.state = LedgerState()
        if self.path.is_file():
            self._replay()

    def _replay(self) -> None:
        st = LedgerState()
        for n, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError as e:
                raise LedgerError(f"{self.path}:{n}: not JSON ({e})") from e
            if ev.get("seq") != st.seq + 1:
                raise LedgerError(f"{self.path}:{n}: seq {ev.get('seq')} after {st.seq}")
            try:
                st.apply(ev)
            except LedgerError as e:
                raise LedgerError(f"{self.path}:{n}: {e}") from e
        self.state = st

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    def append(self, type_: str, **data) -> dict:
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a+", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                try:
                    f.seek(0)
                    if sum(1 for line in f if line.strip()) != self.state.seq:
                        self._replay()               # another process appended: catch up first
                    ev = {"seq": self.state.seq + 1, "at": data.pop("at", None) or self.clock(), "type": type_,
                          **data}
                    probe = copy.deepcopy(self.state)
                    probe.apply(ev)                  # raises before anything is written
                    f.seek(0, os.SEEK_END)
                    f.write(json.dumps(ev, sort_keys=True, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    self.state = probe
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)
            return ev

    def events(self) -> list[dict]:
        if not self.path.is_file():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]
