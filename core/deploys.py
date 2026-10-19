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

The source of a command (core 0.2.38, one action interface: the agent's own commands and its deployed programs use the
same act endpoint, realtime.ARBITRATION): every row has an `actor`,
    "agent"        the act came from the agent's own shell: `game act ...` run by the harness (X-RO-Proc interactive:
                   the program-process walk ended at the agent's shell / harness, core/client.py AGENT_SHELLS)
    "program"      a program process the agent wrote and runs (via `game` from that program, or core/client.py)
    "program_raw"  no identity headers: `game` and the client module always send them, so this is a program speaking
                   HTTP itself (one row per seat; its version is unknown, program_sha None)
    "onboard"      the on-board controller (skill in the loop): tasks of the older framework only; the new framework
                   (open control, the user's decision of 2026-10-19) has no on-board controller: every act goes
                   through /act
and final.json `control_sources` = {seat: {actor: applied acts}} (Deploys.sources).

The sim builds `deploys` (final.json): one row per seat and distinct version, in order of appearance,
    {"seat", "n" (1, 2, ... per seat), "program_sha", "source": "client" | "onboard", "actor", "proc" (client rows),
     "first_k" (the step when the version's first act arrived; onboard: when the core first met the version),
     "effect_k" (the effect step of its first applied act, None if none took effect), "acts", "last_k"}
A client version is (program_sha, pid, start): a new program file hash or a new program process is a new row.
"onboard" rows come from the skill in the loop (skilleval/inloop.py): the sha256 of the on-board controller's files,
for the commands its step() or a contract call produced. At most MAX_ROWS rows (then final.json `deploys_overflow`
counts the versions left out).
"""
from __future__ import annotations

import os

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
        fields = {"program_sha": ident.get("program_sha"), "program_files": ident.get("program_files"),
                  "actor": actor_of(ident)}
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
        row = self._row(seat, "onboard", sha, k if first_k is None else first_k, program_sha=sha, actor="onboard")
        self.effect(row, k)
        return row

    def new_rows(self, since: int) -> list[dict]:
        return self.rows[since:]

    def final(self) -> list[dict]:
        return [dict(r) for r in self.rows]

    def sources(self) -> dict:
        """final.json `control_sources`: {seat: {actor: applied acts}} over the rows (core 0.2.38)."""
        out: dict = {}
        for r in self.rows:
            mine = out.setdefault(r["seat"], {})
            mine[r["actor"]] = mine.get(r["actor"], 0) + r["acts"]
        return out


ACTORS = ("agent", "program", "program_raw", "onboard")

# The review from the agent's own shell (the user's decision of 2026-10-19, core 0.2.39 on pilot-pkg1): a review
# (`game ready "WHY" "PLAN"`) is accepted from a model seat only when the request's process identity (X-RO-Proc, sent by
# `game` and the client module) says the caller is the agent's own interactive shell (the program-process walk ended at
# the harness: core/client.py AGENT_SHELLS / HARNESS_PREFIXES). A program's ready, or one without identity headers, is
# refused (403) and the review deadline keeps running, so the agent can still send it. RO_READY_FROM_SHELL = "1" turns
# it on (generated tasks; the sim's environment); built-in players (PLAYER_MODE oracle / builtin) are never refused.
READY_SHELL_MSG = ("the review must be written by you, from your own shell, not by your program: send "
                   "`game ready \"WHY\" \"PLAN\"` from your shell yourself (the review deadline keeps running)")


def review_refusal(seat_state) -> str | None:
    """READY_SHELL_MSG if this review request (the request thread's identity, bind()) must be refused, else None."""
    if os.environ.get("RO_READY_FROM_SHELL", "0") != "1":
        return None
    if getattr(seat_state, "mode", "model") != "model":
        return None
    proc = (current() or {}).get("proc") or {}
    return None if proc.get("interactive") is True else READY_SHELL_MSG


def actor_of(ident: dict | None) -> str:
    """The source of a client act (see the module text): agent | program | program_raw."""
    if not ident:
        return "program_raw"
    proc = ident.get("proc") or {}
    return "agent" if proc.get("interactive") is True else "program"
