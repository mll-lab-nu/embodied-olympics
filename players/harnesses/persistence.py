"""The persistent format inside a seat adapter: how a match of a persistent line opens (the Entry's resume policy) and
the record of what the adapter did.

The backend passes the Entry's policy as the seat kwarg `resume` in a persistent match only (absent: a fresh match):
    none   a new session; the carried workspace, home and the harness's own memory are there for it to read
    last   continue the previous session (Claude Code --continue, Codex exec resume --last, minish its session file);
           a new session when the carried state holds none (the first match of a line)
The harness keeps its memory on in a persistent match (it is part of what the line carries) and off in a fresh one.
Each adapter writes what it did to /logs/agent/resume.json ({"policy", "resumed", "why", "session"}); the backend
collects it with the seat's logs and the Runner copies it into fingerprint.json (`resume`).
"""
from __future__ import annotations

import json
import shlex
import time

POLICIES = ("none", "last")
ALIASES = {"resume_session": "last", "new_session_with_memory": "none"}
RECORD = "/logs/agent/resume.json"

# per harness: the newest previous session in the carried state (a command printing its path, or nothing)
CLAUDE_SESSION = "ls -t /logs/agent/sessions/projects/*/*.jsonl 2>/dev/null | head -1; true"
CODEX_SESSION = "find /logs/agent/sessions -name 'rollout-*.jsonl' 2>/dev/null | sort | tail -1; true"
# Codex copies its sessions out of CODEX_HOME only when its session ends; a session cut off at match end + grace left
# them in /tmp/codex-home/sessions (carried too): merge them where Harbor's Codex resumes from
CODEX_MERGE = ("if [ -d /tmp/codex-home/sessions ]; then mkdir -p /logs/agent/sessions && "
               "cp -Rn /tmp/codex-home/sessions/. /logs/agent/sessions/ 2>/dev/null; fi; true")
MINISH_STATE = "/logs/agent/minish-state"
MINISH_SESSION_FILE = MINISH_STATE + "/session.json"
MINISH_SESSION = f"test -s {MINISH_SESSION_FILE} && echo {MINISH_SESSION_FILE}; true"


def pop_policy(kwargs: dict) -> str | None:
    """The `resume` seat kwarg out of an adapter's kwargs: none | last, or None in a fresh match."""
    v = kwargs.pop("resume", None)
    if v in (None, "", "fresh"):
        return None
    v = ALIASES.get(str(v).strip().lower(), str(v).strip().lower())
    if v not in POLICIES:
        raise ValueError(f"resume policy {v!r}: one of {', '.join(POLICIES)}")
    return v


async def _sh(agent, environment, command: str) -> str:
    r = await agent.exec_as_agent(environment, command=command, timeout_sec=120)
    return str(getattr(r, "stdout", "") or "")


async def open_session(agent, environment, policy: str | None, probe: str, prepare: str | None = None) -> dict:
    """Decide how this match opens and record it: `last` resumes when `probe` names a previous session in the carried
    state. Returns the record ({"policy", "resumed", "why", "session"}). Never raises: a failed probe opens a new
    session (and says so)."""
    rec = {"policy": policy or "fresh", "resumed": False, "session": None, "at": round(time.time(), 3)}
    try:
        if prepare:
            await _sh(agent, environment, prepare)
        if policy == "last":
            prev = [x for x in (await _sh(agent, environment, probe)).splitlines() if x.strip()]
            if prev:
                rec.update(resumed=True, session=prev[-1].strip(), why="continues the previous session")
            else:
                rec["why"] = "no previous session in the carried state (a line's first match): a new session"
        elif policy == "none":
            rec["why"] = "the Entry opens a new session; the carried files and memory are there"
        else:
            rec["why"] = "a fresh match"
    except Exception as exc:  # noqa: BLE001
        rec.update(resumed=False, why=f"probe failed ({type(exc).__name__}): a new session")
    try:
        await _sh(agent, environment, "mkdir -p /logs/agent && printf %s " + shlex.quote(json.dumps(rec)) +
                  f" > {RECORD}")
    except Exception:  # noqa: BLE001
        pass
    log = getattr(agent, "logger", None)
    if log:
        log.info("session: %s", rec)
    return rec
