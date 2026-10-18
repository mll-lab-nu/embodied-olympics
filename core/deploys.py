"""The deployment record (D3, pilot 2026-10-18): which program version played which part of the match. Record only:
never scored, never replayed, in no hash (the rows are diagnostics, core/diaglog.py).

The seat's side (core/client.py and the `game` command, core/game.py) sends with every act the identity of the calling
program in request headers:
    X-RO-Program-Sha    sha256[:16] of the seat's program files under /app/output (RO_PROGRAM_DIR): every file with
                        a program extension (tools/snapshot_watch.py PROG_EXT, + Makefile), path and content, cached
                        by mtime / size, at most MAX_FILES files and MAX_HASH_BYTES hashed per call (beyond: the file's
                        size and mtime stand for its content)
    X-RO-Program-Files  how many program files that hash covers
    X-RO-Proc           JSON {"pid", "start" (/proc/<pid>/stat starttime, clock ticks after boot), "argv" (at most 8
                        arguments of at most 200 characters), "via" ("game" | "client"), "interactive" (true: the
                        caller is the agent's own shell, not a program)}: the program process = the nearest process,
                        from the caller up, that is not a command wrapper (sh -c, env, timeout, nohup, ...; for `game`
                        the walk starts at its parent)
A program that speaks HTTP itself sends none of them: its acts count as one unidentified version (program_sha None).

The sim builds `deploys` (final.json): one row per seat and distinct version, in order of appearance,
    {"seat", "n" (1, 2, ... per seat), "program_sha", "source": "client" | "onboard", "proc" (client rows),
     "first_k" (the step when the version's first act arrived; onboard: when the core first met the version),
     "effect_k" (the effect step of its first applied act, None if none took effect), "acts", "last_k"}
A client version is (program_sha, pid, start): a new program file hash or a new program process is a new row.
"onboard" rows come from the skill in the loop (skilleval/inloop.py): the sha256 of the on-board controller's files,
for the commands its step() or a contract call produced. At most MAX_ROWS rows (then final.json `deploys_overflow`
counts the versions left out).
"""
from __future__ import annotations

import json
import threading

MAX_ROWS = 400
_local = threading.local()


def _clean_proc(raw: str | None) -> dict | None:
    if not raw or len(raw) > 4096:
        return None
    try:
        p = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(p, dict):
        return None
    out = {}
    for k in ("pid", "start"):
        v = p.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2 ** 63:
            out[k] = v
    argv = p.get("argv")
    if isinstance(argv, list):
        out["argv"] = [str(a)[:200] for a in argv[:8]]
    if p.get("via") in ("game", "client"):
        out["via"] = p["via"]
    if isinstance(p.get("interactive"), bool):
        out["interactive"] = p["interactive"]
    return out or None


def from_headers(headers) -> dict | None:
    """The calling program's identity from an act's request headers (None if the client sent none)."""
    get = headers.get
    sha, n, proc = get("X-RO-Program-Sha"), get("X-RO-Program-Files"), _clean_proc(get("X-RO-Proc"))
    if sha is None and proc is None:
        return None
    sha = str(sha)[:64] if sha and all(c in "0123456789abcdef" for c in str(sha)[:64]) else None
    try:
        n = int(n) if n is not None else None
    except ValueError:
        n = None
    return {"program_sha": sha, "program_files": n, "proc": proc}


def bind(ident: dict | None):
    """The HTTP layer (core/http.py), per request thread: the identity of the request being handled."""
    _local.ident = ident


def current() -> dict | None:
    return getattr(_local, "ident", None)


class Deploys:
    """The deployment rows of a match (with the service's lock held)."""

    def __init__(self):
        self.rows: list[dict] = []
        self.keys: dict = {}            # (seat, source, key) -> row
        self.n: dict = {}
        self.overflow = 0

    def _row(self, seat, source, key, k, **fields) -> dict | None:
        row = self.keys.get((seat, source, key))
        if row is None:
            if len(self.rows) >= MAX_ROWS:
                self.overflow += 1
                return None
            self.n[seat] = self.n.get(seat, 0) + 1
            row = {"seat": seat, "n": self.n[seat], "source": source, **fields, "first_k": int(k),
                   "effect_k": None, "acts": 0, "last_k": None}
            self.rows.append(row)
            self.keys[seat, source, key] = row
        return row

    def client(self, seat, ident: dict | None, k) -> dict | None:
        """An act arrived at step k from `ident` (None: no headers): its version's row (new if unseen)."""
        ident = ident or {}
        proc = ident.get("proc") or None
        key = (ident.get("program_sha"), (proc or {}).get("pid"), (proc or {}).get("start"))
        fields = {"program_sha": ident.get("program_sha"), "program_files": ident.get("program_files")}
        if proc:
            fields["proc"] = proc
        return self._row(seat, "client", key, k, **fields)

    def effect(self, row: dict | None, k):
        """That version's act took effect before step k."""
        if row is None:
            return
        if row["effect_k"] is None:
            row["effect_k"] = int(k)
        row["acts"] += 1
        row["last_k"] = int(k)

    def onboard(self, seat, sha, k, first_k=None) -> dict | None:
        """A command of the on-board controller with files `sha` took effect before step k."""
        if not sha:
            return None
        row = self._row(seat, "onboard", sha, k if first_k is None else first_k, program_sha=sha)
        self.effect(row, k)
        return row

    def new_rows(self, since: int) -> list[dict]:
        return self.rows[since:]

    def final(self) -> list[dict]:
        return [dict(r) for r in self.rows]
