"""The practice service's operation journal (core 0.5.36; Chi 11-05, "save everything"): every operation a seat makes
on its practice worlds, written by the practice service in its own container (PRACTICE_JOURNAL, default
/tmp/eo_practice/journal.jsonl), where the seat cannot reach it: the seat talks to the service over HTTP only. The
backends copy it out after the match to the Run's world/practice_<seat>.jsonl. Never part of the match record, the
replay or any score.

One JSON line per record, hash-chained: "prev" = sha256 of the previous line's bytes (the first line's: of
"eo-practice-journal/1:<seat>:<epoch>"), so a copy that lost or changed a line shows it (verify()). Records:
    start   the service started: seat, format, the opponents it offers, access window, max worlds
    new     a world opened (or refused): world, seed, opponent (none / self / practice_player / ...), scene, first,
            realtime and its pace, code, the seats it gives, error
    set     the sport's /set: world, the fields (JSON, cut at FIELDS_MAX bytes with their sha256), code, error
    steps   a batch of the step / observe / truth calls and the realtime world's proxied calls of one world, written
            when another operation of that world comes, when it ends, after BATCH_S seconds or BATCH_CALLS calls:
            calls, steps (sum of n), acts, observes, truths, rt (proxied calls by endpoint), errors (by code),
            t_first / t_last, last (the last reply's done, result and the generic keys of its `now`)
    end     a world closed: why (close / idle / ended / gate / service_stop / error), its last result summary
    refused a call the service refused before any world (closed or paused access window, malformed): call, code, why
No sport name: the summaries take generic keys only (NOW_KEYS).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time

FORMAT = "eo-practice-journal/1"
BATCH_S = 5.0
BATCH_CALLS = 1000
FIELDS_MAX = 16 << 10
NOW_KEYS = ("t", "time", "game_t", "step", "phase", "score", "scores", "done", "result", "winner", "state", "unit")


def _cut(obj, limit=FIELDS_MAX):
    """obj as stored: itself when its JSON is at most `limit` bytes, else {"cut": the first bytes, "sha256", "bytes"}."""
    try:
        raw = json.dumps(obj, sort_keys=True, default=str)
    except (TypeError, ValueError):
        raw = json.dumps(str(obj))
    if len(raw) <= limit:
        return obj
    return {"cut": raw[:limit], "sha256": hashlib.sha256(raw.encode()).hexdigest(), "bytes": len(raw)}


def summary(out) -> dict:
    """The short result summary of a reply: done, result and the generic keys of its `now`."""
    if not isinstance(out, dict):
        return {}
    s = {}
    if "done" in out:
        s["done"] = out.get("done")
    if out.get("result") is not None:
        s["result"] = _cut(out.get("result"), 4096)
    now = out.get("now")
    if isinstance(now, dict):
        n = {k: now[k] for k in NOW_KEYS if k in now}
        if n:
            s["now"] = _cut(n, 4096)
    if out.get("error"):
        s["error"] = str(out["error"])[:300]
    return s


class Journal:
    """The journal of one practice service. Thread-safe; a write failure is printed once and never fails a call."""

    def __init__(self, path: str | None, seat: str, epoch: str | None = None):
        self.path, self.seat = path or "", seat
        self.epoch = epoch or hashlib.sha256(f"{os.getpid()}:{time.time()}".encode()).hexdigest()[:16]
        self.prev = hashlib.sha256(f"{FORMAT}:{seat}:{self.epoch}".encode()).hexdigest()
        self.lock = threading.Lock()
        self.n = 0
        self.batches: dict = {}                 # world -> its open step batch
        self.last: dict = {}                    # world -> the last result summary
        self.failed = False
        if self.path:
            try:
                os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
                self._resume()
            except OSError:
                self.failed = True

    def _resume(self) -> None:
        """A service restarted in the same container goes on with the file's chain (its next line's prev is the
        sha256 of the file's last line)."""
        if not os.path.isfile(self.path) or os.path.getsize(self.path) == 0:
            return
        with open(self.path, "rb") as f:
            f.seek(max(0, os.path.getsize(self.path) - (1 << 20)))
            lines = [x for x in f.read().split(b"\n") if x]
        if lines:
            self.prev = hashlib.sha256(lines[-1]).hexdigest()
            try:
                self.n = int(json.loads(lines[-1]).get("i", 0)) + 1
            except (ValueError, AttributeError):
                self.n = 1

    # ------------------------------------------------------------------ writing
    def _write(self, rec: dict) -> None:
        if not self.path or self.failed:
            return
        rec = {"format": FORMAT if self.n == 0 else None, "i": self.n, "t": round(time.time(), 3),
               "seat": self.seat, **rec, "prev": self.prev}
        if rec["format"] is None:
            rec.pop("format")
        line = json.dumps(rec, sort_keys=False, default=str)
        try:
            with open(self.path, "a") as f:
                f.write(line + "\n")
        except OSError as e:
            self.failed = True
            print(f"practice: journal {self.path} not writable ({e}); no journal from now on", flush=True)
            return
        self.prev = hashlib.sha256(line.encode()).hexdigest()
        self.n += 1

    def record(self, op: str, **fields) -> None:
        with self.lock:
            w = fields.get("world")
            if w is not None:
                self._flush(w)
            self._write({"op": op, **fields})

    def _flush(self, world) -> None:
        b = self.batches.pop(world, None)
        if b:
            self._write({"op": "steps", "world": world, **b})

    # ------------------------------------------------------------------ the operations
    def start(self, **info) -> None:
        self.record("start", epoch=self.epoch, pid=os.getpid(), **info)

    def new(self, body: dict, code: int, out) -> None:
        out = out if isinstance(out, dict) else {}
        rec = {"world": out.get("id"), "seed": body.get("seed", 0), "opponent": body.get("opponent", "none"),
               "scene": _cut(body.get("scene")), "first": body.get("first"), "realtime": bool(body.get("realtime")),
               "code": code}
        extra = {k: v for k, v in body.items() if k not in ("seed", "opponent", "scene", "first", "realtime")}
        if extra:
            rec["options"] = _cut(extra, 4096)
        if out.get("seats") is not None:
            rec["seats"] = out.get("seats")
        if code != 200:
            rec["error"] = str(out.get("error", ""))[:300]
        self.record("new", **rec)

    def set(self, body: dict, code: int, out) -> None:
        self.record("set", world=str(body.get("id")), fields=_cut({k: v for k, v in body.items() if k != "id"}),
                    code=code, **({"error": str((out or {}).get("error", ""))[:300]} if code != 200 else {}))

    def call(self, op: str, world, body: dict | None, code: int, out) -> None:
        """A step / observe / truth call, or a realtime world's proxied call (op "rt:<endpoint>"), into its batch."""
        now = time.time()
        with self.lock:
            b = self.batches.get(world)
            if b is None:
                b = self.batches[world] = {"calls": 0, "steps": 0, "acts": 0, "observes": 0, "truths": 0, "rt": {},
                                           "errors": {}, "t_first": round(now, 3)}
            b["calls"] += 1
            b["t_last"] = round(now, 3)
            body = body if isinstance(body, dict) else {}
            if op == "step":
                n = body.get("n", 1)
                b["steps"] += n if isinstance(n, int) and not isinstance(n, bool) else 1
                acts = body.get("acts")
                b["acts"] += (len(acts) if isinstance(acts, list) else
                              sum(len(v) for v in acts.values() if isinstance(v, list)) if isinstance(acts, dict) else 0)
            elif op == "observe":
                b["observes"] += 1
            elif op == "truth":
                b["truths"] += 1
            elif op.startswith("rt:"):
                b["rt"][op[3:]] = b["rt"].get(op[3:], 0) + 1
            if body.get("truth") and op != "truth":
                b["truths"] += 1
            if code != 200:
                b["errors"][str(code)] = b["errors"].get(str(code), 0) + 1
            s = summary(out) if isinstance(out, dict) else {}
            if s:
                b["last"] = s
                self.last[world] = s
            if s.get("done") or b["calls"] >= BATCH_CALLS or now - b["t_first"] >= BATCH_S:
                self._flush(world)

    def end(self, world, why: str, code: int | None = None) -> None:
        with self.lock:
            self._flush(world)
            self._write({"op": "end", "world": world, "why": why, **({"code": code} if code is not None else {}),
                         "last": self.last.pop(world, None)})

    def refused(self, call: str, code: int, why: str, world=None) -> None:
        self.record("refused", call=call, code=code, why=str(why)[:300], **({"world": world} if world else {}))

    def tick(self) -> None:
        """Write the batches older than BATCH_S (the service's reaper calls it every second)."""
        now = time.time()
        with self.lock:
            for w in [w for w, b in self.batches.items() if now - b["t_first"] >= BATCH_S]:
                self._flush(w)

    def close_all(self, why: str = "service_stop") -> None:
        with self.lock:
            for w in list(self.batches):
                self._flush(w)
            self._write({"op": "stop", "why": why})


def verify(path: str) -> dict:
    """{"lines", "ok", "broken_at"?}: whether every line's prev is the sha256 of the line before it."""
    prev, n = None, 0
    with open(path, "rb") as f:
        for raw in f:
            line = raw.rstrip(b"\n")
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                return {"lines": n, "ok": False, "broken_at": n, "why": "not JSON"}
            if n == 0:
                want = hashlib.sha256(f"{FORMAT}:{rec.get('seat')}:{rec.get('epoch')}".encode()).hexdigest()
                if rec.get("op") != "start" or rec.get("prev") != want:
                    return {"lines": n, "ok": False, "broken_at": 0, "why": "first line"}
            elif rec.get("prev") != prev:
                return {"lines": n, "ok": False, "broken_at": n, "why": "chain"}
            prev = hashlib.sha256(line).hexdigest()
            n += 1
    return {"lines": n, "ok": True}
