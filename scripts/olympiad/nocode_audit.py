"""The no-code audit of direct play (docs/benchmarks/roboolympics-modes.md, play switch `direct`), shared by every
sport: the generator copies it into tests/ of every task with declared switches; a grader applies it when final.json
says `play` = "direct".

Every tool call of every model response of the session (think_calls.jsonl, recorded by the metering proxy) must be a
literal `game` command or the opening of a saved camera image (or a planning note); anything else - a program, a
script, another shell command, a pipe, a redirection, command substitution, a file edit - forfeits the contest: a
valid trial that is lost (decided 2026-10-06), reported as `nocode_violations` with the calls in nocode_audit.json.
"""
import json
import re
from pathlib import Path

VIEWS = re.compile(r"^/app/output/views/[A-Za-z0-9_.-]+\.png$")
WORD = re.compile(r"^[A-Za-z0-9_.+\-:/=,%]+$")
PLAN_TOOLS = {"TodoWrite", "update_plan"}


def literal_game(cmd: str) -> bool:
    """`game WORD ...` with literal arguments only: quoted texts may hold anything but $, ` and \\; outside quotes only
    plain words (no ; | & < > $ ` ( ) { } newline ...)."""
    words, cur, quote, quoted = [], "", None, False
    for ch in cmd.strip():
        if quote:
            if ch == quote:
                quote = None
            elif quote == '"' and ch in '$`\\':
                return False
            else:
                cur += ch
            continue
        if ch in "\"'":
            quote, quoted = ch, True
        elif ch in " \t":
            if cur or quoted:
                words.append(cur)
            cur, quoted = "", False
        elif WORD.match(ch):
            cur += ch
        else:
            return False
    if quote:
        return False
    if cur or quoted:
        words.append(cur)
    return len(words) >= 2 and words[0] == "game"


def _args(tool):
    a = tool.get("input") or tool.get("arguments") or tool.get("action") or (tool.get("function") or {}).get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            return {"_raw": a}
    return a if isinstance(a, dict) else {"_raw": a}


def _shell(cmd):
    """The command a shell tool runs: codex wraps it as [bash, -lc, CMD]."""
    if isinstance(cmd, list):
        if len(cmd) == 3 and cmd[0] in ("bash", "sh", "/bin/bash", "/bin/sh") and cmd[1] in ("-lc", "-c"):
            return cmd[2]
        return None
    return cmd if isinstance(cmd, str) else None


def allowed(tool) -> bool:
    name = tool.get("name") or (tool.get("function") or {}).get("name") or tool.get("type")
    a = _args(tool)
    if name in PLAN_TOOLS:
        return True
    if name in ("Read", "view_image"):
        return isinstance(a.get("file_path", a.get("path")), str) and bool(VIEWS.match(a.get("file_path", a.get("path"))))
    if name in ("Bash", "shell", "exec_command", "local_shell_call", "container.exec", "shell_command"):
        cmd = _shell(a.get("command", a.get("cmd")))
        return isinstance(cmd, str) and literal_game(cmd)
    return False


def nocode_audit(path):
    """(tool calls, violations [(seq, tool name, arguments excerpt)]) of the session's model responses."""
    n, bad = 0, []
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return 0, []
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        for tool in rec.get("tool_calls") or []:
            n += 1
            if not allowed(tool):
                bad.append({"seq": rec.get("seq"), "tool": tool.get("name") or (tool.get("function") or {}).get("name")
                            or tool.get("type"), "args": json.dumps(_args(tool))[:300]})
    return n, bad
