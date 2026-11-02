"""Contract ③ (docs/framework_zh.md §4.3): the episode log (episode.jsonl) and the fresh-process replay.

episode.jsonl is append-only, one JSON object per line. Rows the replay reads (everything else is information):
  {"ev": "header", "cfg": MatchConfig, "sport", "revision", "protocol", "source_sha", "versions"}
                                                               (+ realtime, core 0.2.23: "timing": {effect_delay_steps,
                                                               layer_delay_steps}; core 0.5.0: no reaction_delay_steps)
  {"ev": "cmd", "k": K, "seat": S, "cmd": LOW_LEVEL_COMMAND}   applied before control step K (turn: as action K);
                                                               a delayed command is logged at its effect step; a
                                                               realtime act's row also has "seen" (core 0.2.23)
  {"ev": "resume", "k": K}                                     a review ended before step K
  {"ev": "forfeit", "k": K, "seat": S, "why": W}               a core decision that ends the match
  {"ev": "retire", "k": K, "seat": S, "side": D, "why": W}     a side leaves, the match goes on (N sides)
  {"ev": "end", "k": K, "reason": R}
Diagnostic rows (core 0.2.25; core/diaglog.py lists them: observe, act_received, effect, act_dropped, event,
team_delivered) are information only, like every row not listed above: the replay never reads them.
Core 0.3.0: every row also carries `src` (who wrote what the row says: core | seat | runner) and `trust` (observed:
the platform saw it; sampled: the platform sampled it, the runner's files; claim: the agent's statement; declared:
metadata the seat declares), from ROW_SCHEMA; inside a row the fields the agent supplies are listed there as
"declared" or "claim" (the field names are unchanged; analysis tools read the table). New rows (never replayed):
`session` (a seat's first arrival), `t0` (the start barrier: epoch, source, arrivals), `act_duplicate` (a resent request
id), `seat_status` (every change). Records without src / trust (before 0.3.0) replay the same.
Replay (python -m core.episode PLUGIN DIR) rebuilds the match from the header, re-applies the rows at their steps and
writes DIR/replay_check.json: state_sha, scores, winner, ranking, k, commands_sha, source_sha, the continuous
score by side (sport.toml [score], core 0.2.14; null without one) and the reaction report (core 0.2.23,
reaction_report: the same numbers as final.json `reaction`).
Reply images are a pure function of the replayed match (core 0.2.8): python -m core.episode PLUGIN DIR --reply N
draws the reply image of the N-th command row (1-based) into DIR/reply_N.png (+ reply_N.json: the tiles).
Core 0.5.1 (core/floatmode.py): the header records the world's float mode ("numeric": {float_mode, env}); replay()
refuses to run in another one, and python -m core.episode restarts itself under the recorded settings (an episode of
an earlier core: the Run's fingerprint.json next to DIR; `--float-mode portable | native | ignore` forces one).
replay_check.json carries the float mode it ran under ("numeric").
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import threading
import time
from pathlib import Path

from . import floatmode
from . import score as score_mod
from . import seeds as seeds_mod
from . import spec as spec_mod
from .outcome import decide
from .sport import FINISHED, MatchConfig, sha_json

REPLAYED = ("header", "cmd", "resume", "forfeit", "retire", "end")
# core 0.3.0: ev -> (src, trust, {"declared": fields, "claim": fields}); "*" = the whole row. Every other row: core,
# observed, nothing supplied by the agent. Files the runner writes (snapshots, audit samples): runner, sampled.
ROW_SCHEMA: dict = {
    "act_received": ("core", "observed", {"declared": ("client", "actor", "deploy", "request_id")}),
    "act_duplicate": ("core", "observed", {"declared": ("request_id",)}),
    "deploy": ("seat", "declared", {"declared": "*"}),
    "ready": ("core", "observed", {"claim": ("why", "plan"), "declared": ("source",)}),
    "review": ("core", "observed", {"claim": ("why", "plan"), "declared": ("source",)}),
    "team": ("seat", "claim", {"claim": "*"}),
}
ROW_DEFAULT = ("core", "observed", {})
TRUST = ("observed", "sampled", "claim", "declared")
RUNNER_FILES = ("runner", "sampled")         # snapshots and audit samples (tools/snapshot_watch.py)


def envelope(ev: str) -> dict:
    """The `src` and `trust` of a row of kind `ev` (ROW_SCHEMA)."""
    src, trust, _ = ROW_SCHEMA.get(ev, ROW_DEFAULT)
    return {"src": src, "trust": trust}


def source_sha(*dirs) -> str:
    """Every file under the given directories (path + bytes), so a changed simulator invalidates old episodes."""
    h = hashlib.sha256()
    for d in dirs:
        d = Path(d)
        for p in sorted(x for x in d.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
            h.update(str(p.relative_to(d)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def load_plugin(path: str):
    """The plugin module at `path` (its directory goes first on sys.path, so its simulator modules import)."""
    path = os.path.abspath(path)
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location("ro_plugin", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SPORT


class Episode:
    """The episode writer. Core 0.4.0 (the world thread's cost, fw_pattern 原则 4): the file stays open and
    commands_sha is kept as rows arrive, the same digest as sha_json(commands) (sport.sha_json: a JSON list with these
    separators is "[" + ",".join(items) + "]"), so the mid-match final.json no longer hashes the whole list again under
    the lock.

    background=True (the match service): write() only formats the row and queues its line; a writer thread of its own
    appends the lines in order and flushes, so the world thread (which logs every act it applies) never waits for the
    disk (an 11 v 11 match: boundaries of 0.3-3 s while the host's writeback was busy). flush() returns once every
    queued line is in the file (the service calls it before its fresh-process replay); close() flushes. The bytes of
    the file and the digest are those of the synchronous writer: the row (its ts and wall too) is made in write().
    background=False (the default: core/local.py, tests): every row is in the file when write returns, as before."""

    def __init__(self, path, background: bool = False):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        # core 0.5.16 (REPLAYOOM): no list of the replayed rows (an 11 v 11 match: 400 000-700 000 command rows of
        # ~1.4 kB, several GB in the world's process); their count, the digest and the reaction report's four fields
        self.n_commands = 0                  # the replayed rows written (header excepted)
        self._sha = hashlib.sha256(b"[")     # sha_json(the replayed rows) without its closing "]"
        self.reactions = ReactionLog()       # (seat, k, seen, received_step) of every command row with `seen`
        self._f = None
        self.background = bool(background)
        self._queue: list[str] = []          # lines not yet in the file (background writer)
        self._queued = self._done = 0        # lines queued / written (flush waits for done == queued)
        self._cv = threading.Condition(threading.Lock())
        self._writer = None
        self._stop = False
        if self.background:                  # rows written after the last flush (e.g. at shutdown) reach the file
            import atexit
            atexit.register(self.flush, 30.0)
            _LIVE[_key(self.path)] = self    # read_rows of this file in this process waits for its writer

    def write(self, ev: str, **row):
        rec = {"ev": ev, "ts": round(time.time(), 3), "wall": round(time.monotonic() - self.t0, 4), **envelope(ev),
               **row}
        line = json.dumps(rec, default=float) + "\n"
        with self.lock:
            if ev in REPLAYED and ev != "header":
                cmd = {k: v for k, v in rec.items() if k not in ("ts", "wall")}
                if self.n_commands:
                    self._sha.update(b",")
                self._sha.update(json.dumps(cmd, sort_keys=True, separators=(",", ":"), default=float).encode())
                self.n_commands += 1
                if ev == "cmd" and "seen" in cmd:
                    self.reactions.add(cmd)
            if self.background:
                with self._cv:                   # in the order of write(): the queue keeps the file's order
                    self._queue.append(line)
                    self._queued += 1
                    if self._writer is None or not self._writer.is_alive():
                        self._writer = threading.Thread(target=self._drain, name="episode-writer", daemon=True)
                        self._writer.start()
                    self._cv.notify_all()
                return
            if self._f is None or self._f.closed:
                self._f = self.path.open("a", buffering=1)
            self._f.write(line)

    def _drain(self):
        """The background writer: appends the queued lines in order (a batch at a time) and flushes the file."""
        while True:
            with self._cv:
                while not self._queue and not self._stop:
                    self._cv.wait()
                batch, self._queue = self._queue, []
                stop = self._stop and not batch
            if stop:
                return
            if self._f is None or self._f.closed:
                self._f = self.path.open("a")
            self._f.write("".join(batch))
            self._f.flush()
            with self._cv:
                self._done += len(batch)
                self._cv.notify_all()

    def flush(self, timeout: float | None = None) -> bool:
        """Every row written so far is in the file (background: wait for the writer). True when done in time."""
        if not self.background:
            return True
        end = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            target = self._queued
            while self._done < target:
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._cv.wait(left if left is not None else 1.0)
        return True

    def commands_sha(self) -> str:
        with self.lock:
            h = self._sha.copy()
        h.update(b"]")
        return h.hexdigest()

    def close(self):
        self.flush()
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._writer is not None:
            self._writer.join(timeout=60)
        with self.lock:
            if self._f is not None and not self._f.closed:
                self._f.close()


def reaction_report(rows, seats, effect_delay: int = 0, plan: int = 0) -> dict:
    """The reaction report (core 0.2.23; report only, no effect on validity or grading). A realtime act's command row
    carries `seen` = s, the step of the latest world state the service had sent to the seat when the act arrived (any
    reply's `now`), and (core 0.4.0) `received_step` = r, the step at which the service admitted it; it is logged at
    its effect step k. Core 0.5.0 (decided 10-28; no reaction delay D): an act received at r is due at r + L (L the
    planning budget, + the action layer's effect delay, 0 in every sport); it took effect on time when
    k <= r + L + effect_delay, else it was late by the difference (planning or the world ran late). Rows without
    received_step (episodes before 0.4.0) count from s: k - s <= effect_delay. Per seat: acts (rows with a known r or
    s), on_time, share = on_time / acts (None without acts), program_latency_steps {median, p90 (nearest rank), max}
    of k - s (a diagnostic: the act's whole latency from the state it answered, the program's own compute and
    transport time included; None without), late (acts after their due step), late_steps_max, unseen (act rows
    without s). Rows without `seen` (layer ticks) are not acts here."""
    acc = Reaction(seats, effect_delay, plan)
    for r in rows:
        acc.add(r)
    return acc.report()


class Reaction:
    """reaction_report one row at a time (core 0.5.16): add(row) for every row, in any order (every number of the
    report is a count, a maximum or a sorted list), then report(). It keeps two small integers per act."""

    def __init__(self, seats, effect_delay: int = 0, plan: int = 0):
        self.lags: dict = {s: [] for s in seats}
        self.acts = {s: 0 for s in seats}
        self.unseen = {s: 0 for s in seats}
        self.on_time = {s: 0 for s in seats}
        self.late = {s: [] for s in seats}
        self.plan, self.effect_delay = int(plan), int(effect_delay)
        self.lead = int(plan) + int(effect_delay)

    def add(self, r):
        if r.get("ev") != "cmd" or "seen" not in r:
            return
        lags, late, acts, unseen, on_time = self.lags, self.late, self.acts, self.unseen, self.on_time
        seat = r["seat"]
        for d, v in ((lags, []), (late, []), (acts, 0), (unseen, 0), (on_time, 0)):
            d.setdefault(seat, v)
        if r["seen"] is None:
            unseen[seat] += 1
        else:
            lags[seat].append(int(r["k"]) - int(r["seen"]))
        if r.get("received_step") is not None:           # core 0.4.0: due at r + L
            acts[seat] += 1
            over = int(r["k"]) - int(r["received_step"]) - self.lead
            if over > 0:
                late[seat].append(over)
            else:
                on_time[seat] += 1
        elif r["seen"] is not None:                      # before 0.4.0: from the state the seat had seen
            acts[seat] += 1
            if int(r["k"]) - int(r["seen"]) <= self.effect_delay:
                on_time[seat] += 1

    def report(self) -> dict:
        lags, late, acts, unseen, on_time = self.lags, self.late, self.acts, self.unseen, self.on_time
        by_seat = {}
        for seat, v in lags.items():
            x, n = sorted(v), acts[seat]
            by_seat[seat] = {"acts": n, "on_time": on_time[seat], "share": round(on_time[seat] / n, 6) if n else None,
                             "program_latency_steps": {"median": float(statistics.median(x)),
                                                       "p90": x[math.ceil(0.9 * len(x)) - 1], "max": x[-1]}
                             if x else None,
                             "late": len(late[seat]), "late_steps_max": max(late[seat], default=0),
                             "unseen": unseen[seat]}
        return {"policy": "report_only", "layer_delay_steps": self.plan, "effect_delay_steps": self.effect_delay,
                "rule": "on time: effect step - received step <= layer_delay_steps + effect_delay_steps (the delay "
                        "counts from the server's receipt; rows before core 0.4.0: from the state the seat had seen); "
                        "program_latency_steps: effect step - the step of the state the seat had seen (a diagnostic)",
                "by_seat": by_seat}


_NONE = -(2 ** 63)                      # ReactionLog: a field that is None


class ReactionLog:
    """What the reaction report reads of the command rows that carry `seen` (seat, k, seen, received_step), packed in
    four integer arrays (32 bytes a row; core 0.5.16: the live Episode kept every command row instead). rows() gives
    them back as rows for Reaction.add; a row whose fields are not integers is kept as it is (never in practice)."""

    def __init__(self):
        from array import array
        self.seats: list = []
        self._idx: dict = {}
        self.cols = tuple(array("q") for _ in range(4))
        self.odd: list = []

    def add(self, row):
        try:
            seen, rs = row["seen"], row.get("received_step")
            vals = (int(row["k"]), _NONE if seen is None else int(seen), _NONE if rs is None else int(rs))
            if (seen is not None and vals[1] != seen) or (rs is not None and vals[2] != rs) or vals[0] != row["k"]:
                raise ValueError("not an integer")
            seat = row["seat"]
            i = self._idx.get(seat)
            if i is None:
                i = self._idx[seat] = len(self.seats)
                self.seats.append(seat)
        except Exception:  # noqa: BLE001  (Reaction.add reads it as before)
            self.odd.append({k: row.get(k) for k in ("ev", "seat", "k", "seen", "received_step") if k in row})
            return
        for c, v in zip(self.cols, (i, *vals)):
            c.append(v)

    def __len__(self):
        return len(self.cols[0]) + len(self.odd)

    def copy(self) -> "ReactionLog":
        from array import array
        out = ReactionLog.__new__(ReactionLog)
        out.seats, out._idx, out.odd = list(self.seats), dict(self._idx), list(self.odd)
        out.cols = tuple(array("q", c) for c in self.cols)
        return out

    def rows(self):
        seats = self.seats
        for i, k, seen, rs in zip(*self.cols):
            yield {"ev": "cmd", "seat": seats[i], "k": k, "seen": None if seen == _NONE else seen,
                   "received_step": None if rs == _NONE else rs}
        yield from self.odd


def _dispatch(match, row, forfeits, retired, on_cmd=None):
    if row["ev"] == "cmd":
        info = match.apply(row["seat"], row["cmd"]) or {}
        if on_cmd is not None:
            on_cmd(match, row, info)
    elif row["ev"] == "resume":
        match.resume()
    elif row["ev"] == "forfeit":
        match.forfeit(row["seat"], row["why"])
        forfeits.append(row)
    elif row["ev"] == "retire":
        match.retire(row["side"], row["why"])
        retired.append(row["side"])


def header_cfg(head: dict) -> MatchConfig:
    """The match configuration of an episode header. A hidden official seed (core/seeds.py; core 0.2.14) is written
    as -1 with its commitment: the seed comes from the environment (RO_SEED, RO_SEED_SALT: the sim service's own, or
    `tools/seeds.py resolve` on the official run host) and must give that commitment. A header that names the world
    seed's scheme (seed_hidden.world, core 0.4.4) replays the world seed of the seed and salt (seeds.world_seed)."""
    d = dict(head["cfg"])
    hid = head.get("seed_hidden")
    if hid:
        from . import taskspec                    # the one reader of the environment (core 0.4.0)
        seed, salt = taskspec.setting("RO_SEED", ""), taskspec.setting("RO_SEED_SALT", "")
        if not seed or not salt:
            raise ValueError("a hidden-seed episode: set RO_SEED and RO_SEED_SALT (tools/seeds.py resolve)")
        if seeds_mod.commitment(head.get("sport", d.get("sport", "")), int(seed), salt) != hid.get("commitment"):
            raise ValueError("a hidden-seed episode: RO_SEED / RO_SEED_SALT do not give its commitment")
        d["seed"] = int(seed)
        if hid.get("world") == seeds_mod.WORLD:
            d["seed"] = seeds_mod.world_seed(head.get("sport", d.get("sport", "")), int(seed), salt)
        elif hid.get("world"):
            raise ValueError(f"a hidden-seed episode of an unknown world seed scheme {hid['world']!r}")
    return MatchConfig.from_json(d)


def replay(sport, rows, observer=None, on_cmd=None, decl: dict | None = None,
           float_check: bool = True) -> dict:
    """observer(match): called with the initial state, after every turn-protocol row and after every realtime step
    (spectator video; it must not change the match). on_cmd(match, row, info): right after each command row took
    effect, with what Match.apply returned (reply images; it must not change the match either). With the sport's
    declarations (`decl`, sport.toml), also the continuous score of every side (core/score.py, core 0.2.14).
    Core 0.5.1: a header that records its float mode (`numeric`) is replayed only in that mode (ValueError otherwise:
    a 1-ulp difference turns a humanoid match into another game); float_check=False when the caller made sure.

    Core 0.5.16 (REPLAYOOM): `rows` is a list of rows or anything that gives them afresh at each iteration in the
    file's order (EpisodeRows: streamed from the file, the replayed rows only). The rows are walked, never held: a
    first pass finds the end row, the last step and whether the steps never go back; the second applies each row at
    its step and folds it into commands_sha and the reaction report as it goes. Rows whose steps go back (never
    written by the service) are grouped by step in memory as before. Same results as before, row for row."""
    head = _first(rows, lambda r: r["ev"] == "header")
    if head is None:
        raise StopIteration("an episode without a header")
    if float_check and head.get("numeric"):
        why = floatmode.mismatch(floatmode.recorded(head))
        if why:
            raise ValueError(why)
    cfg = header_cfg(head)
    match = sport.build(cfg)

    def replayed():
        return (r for r in rows if r["ev"] in REPLAYED and r["ev"] != "header")
    realtime = sport.protocol != "turn"
    if realtime:
        end, k_max, ordered, k_last = None, None, True, None
        for r in replayed():
            k = int(r["k"])
            if end is None and r["ev"] == "end":
                end = r
            k_max = k if k_max is None else max(k_max, k)
            if k_last is not None and k < k_last:
                ordered = False
            k_last = k
        k_end = int(end["k"]) if end else (k_max if k_max is not None else 0)
    digest = _Digest()
    react = Reaction(cfg.seats, *(int((head.get("timing") or {}).get(k) or 0)
                                  for k in ("effect_delay_steps", "layer_delay_steps"))) if realtime else None

    def fold(r):
        digest.add(r)
        if react is not None:
            react.add(r)
    forfeits: list[dict] = []
    retired: list[str] = []
    seen = observer or (lambda m: None)
    seen(match)
    if not realtime:
        for r in replayed():
            _dispatch(match, r, forfeits, retired, on_cmd)
            if r["ev"] == "cmd":
                seen(match)
            fold(r)
    elif not ordered:                                   # steps that go back: by step, in memory (the old way)
        rep = list(replayed())
        at: dict[int, list] = {}
        for r in rep:
            at.setdefault(int(r["k"]), []).append(r)
        while True:
            for r in at.pop(match.k, []):
                _dispatch(match, r, forfeits, retired, on_cmd)
            if match.phase().state == FINISHED or match.k >= k_end:
                break
            match.step()
            seen(match)
        if at:
            raise ValueError(f"rows after the end of the match at steps {sorted(at)[:5]}")
        for r in rep:
            fold(r)
    else:                                               # streamed: each row at its step
        it = replayed()
        nxt = next(it, None)
        left: set = set()                               # steps the match never stopped at (as `at` kept them)
        while True:
            kk = match.k
            while nxt is not None and int(nxt["k"]) <= kk:
                if int(nxt["k"]) == kk:
                    _dispatch(match, nxt, forfeits, retired, on_cmd)
                else:
                    left.add(int(nxt["k"]))
                fold(nxt)
                nxt = next(it, None)
            if match.phase().state == FINISHED or match.k >= k_end:
                break
            match.step()
            seen(match)
        while nxt is not None:
            left.add(int(nxt["k"]))
            fold(nxt)
            nxt = next(it, None)
        if left:
            raise ValueError(f"rows after the end of the match at steps {sorted(left)[:5]}")
    fo = forfeits[0] if forfeits else None
    out = decide(match, fo["seat"] if fo else None, fo["why"] if fo else None, cfg.side_list(), cfg.side_of,
                 retired, draw_after=cfg.draws)
    return {"state_sha": match.state_digest(), "scores": match.scores(), "winner": out.winner,
            "ranking": out.ranking, "decided_by": out.decided_by, "k": match.k,
            "finished": match.phase().state == FINISHED,
            "commands_sha": digest.hexdigest(),
            "source_sha": head.get("source_sha"), "revision": head.get("revision"), "cfg": head["cfg"],
            "continuous": _continuous(match, decl, cfg, fo, retired),
            "reaction": None if not realtime else react.report()}


class _Digest:
    """sha_json of the replayed rows without ts / wall, one row at a time (a JSON list with these separators is
    "[" + ",".join(items) + "]", as Episode keeps it)."""

    def __init__(self):
        self.h, self.n = hashlib.sha256(b"["), 0

    def add(self, r):
        if self.n:
            self.h.update(b",")
        self.h.update(json.dumps({k: v for k, v in r.items() if k not in ("ts", "wall")}, sort_keys=True,
                                 separators=(",", ":"), default=float).encode())
        self.n += 1

    def hexdigest(self) -> str:
        h = self.h.copy()
        h.update(b"]")
        return h.hexdigest()


def _first(rows, pred):
    """The first row of `rows` with pred(row), None without one (a streamed file is closed at once)."""
    it = iter(rows)
    try:
        return next((r for r in it if pred(r)), None)
    finally:
        close = getattr(it, "close", None)
        if close is not None:
            close()


def _continuous(match, decl, cfg, fo, retired):
    """The replayed continuous score by side (as Service.continuous), None without a declaration."""
    if not decl:
        return None
    gone = list(retired) + ([cfg.side_of(fo["seat"])] if fo else [])
    c = score_mod.compute(match, decl, cfg.side_list(), gone)
    return c and c["by_side"]


_LIVE: dict = {}        # resolved path -> the background Episode writing it in this process (the latest one)


def _key(path) -> str:
    return str(Path(path).resolve())


def read_rows(path) -> list[dict]:
    """The rows of an episode file. A background Episode of this process writing that file is flushed first, so a
    reader in the same process (the service's own checks, the tests) sees every row written before the call."""
    ep = _LIVE.get(_key(path))
    if ep is not None:
        ep.flush(30.0)
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


_PREFIX = '{"ev": "'                     # how Episode.write begins every line (json.dumps of {"ev": ..., ...})


class EpisodeRows:
    """The replayed rows of an episode file (REPLAYED: the header, cmd, resume, forfeit, retire, end), read from the
    file at every iteration, one line at a time (core 0.5.16, REPLAYOOM: read_rows held the whole text, its lines and
    every row, the diagnostic rows too: a 2 GB episode of a 2 500 s SSL match took more than the world's 8 GiB). The
    other rows are skipped from their first bytes without being parsed; a line that does not begin as Episode.write
    begins it is parsed to find its kind. A background Episode of this process writing the file is flushed first, as
    read_rows does."""

    def __init__(self, path, kinds=REPLAYED):
        self.path = Path(path)
        self.kinds = frozenset(kinds)

    def __iter__(self):
        ep = _LIVE.get(_key(self.path))
        if ep is not None:
            ep.flush(30.0)
        kinds, n = self.kinds, len(_PREFIX)
        with open(self.path) as f:
            for line in f:
                if line.startswith(_PREFIX):
                    j = line.find('"', n)
                    if j > n and line[n:j] not in kinds and "\\" not in line[n:j]:
                        continue
                elif not line.strip():
                    continue
                row = json.loads(line)
                if row.get("ev") in kinds:
                    yield row


def reply_image(plugin: str, rows, n: int, float_check: bool = True) -> dict | None:
    """The reply image of the n-th command row (1-based), drawn from the replayed match as the live service drew it
    (the same job, the task's renderer of the header's cfg, the players' scene): {"png", "tiles", ...} or None."""
    from . import spec as spec_mod
    from .observe import CameraWorker, players_scene, reply_job
    sport = load_plugin(plugin)
    columns = int((spec_mod.load(plugin).get("observation") or {}).get("columns", 2))
    got, count = [], [0]

    def on_cmd(match, row, info):
        count[0] += 1
        if count[0] == n and hasattr(match, "reply_views"):
            got.append(reply_job(match, match.reply_views(row["seat"], row["cmd"], info), columns))
    replay(sport, rows, on_cmd=on_cmd, float_check=float_check)
    if not got or got[0] is None:
        return None
    cfg = header_cfg(_first(rows, lambda r: r["ev"] == "header"))
    return CameraWorker(players_scene(sport, plugin, cfg), cfg.renderer).draw_job(got[0])


def read_header(path) -> dict:
    """The header row of an episode file (its first row; the whole file is read only when the first is not)."""
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("ev") == "header":
                    return row
                break
    return next(r for r in read_rows(path) if r["ev"] == "header")


def main(argv):
    fmode, argv = floatmode.parse_mode(argv)
    plugin, d = argv[0], Path(argv[1])
    want = floatmode.wanted(fmode, read_header(d / "episode.jsonl"), d)
    floatmode.ensure(want, "core.episode")       # restarts this process under the recorded float mode when it differs
    if "--reply" in argv:
        n = int(argv[argv.index("--reply") + 1])
        img = reply_image(plugin, EpisodeRows(d / "episode.jsonl"), n, float_check=False)
        if img is None:
            print(json.dumps({"reply": n, "image": False}))
            return
        (d / f"reply_{n}.png").write_bytes(img["png"])
        (d / f"reply_{n}.json").write_text(json.dumps({k: v for k, v in img.items() if k != "png"}))
        print(json.dumps({"reply": n, "image": str(d / f"reply_{n}.png"), "tiles": len(img["tiles"])}))
        return
    sport = load_plugin(plugin)
    rows = EpisodeRows(d / "episode.jsonl")          # core 0.5.16: streamed, never held (REPLAYOOM)
    out = replay(sport, rows, decl=spec_mod.load(plugin), float_check=False)
    out["numeric"] = {**floatmode.current(), "recorded": want and want.get("source")}
    hid = _first(rows, lambda r: r["ev"] == "header").get("seed_hidden")
    if hid:                                   # the commitment the replay's seed gave (never the seed)
        out["seed_commitment"] = hid["commitment"]
    (d / "replay_check.json").write_text(json.dumps(out, default=float))
    print(json.dumps({k: out[k] for k in ("state_sha", "scores", "winner", "k")}, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
