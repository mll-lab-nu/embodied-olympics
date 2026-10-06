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
    """`game WORD ...` with literal arguments only: quoted texts may hold anything but an unescaped $ or ` inside double
    quotes (a backslash there only makes the next character literal); outside quotes only plain words (no ; | & < > $
    ` ( ) { } newline ...)."""
    words, cur, quote, quoted, esc = [], "", None, False, False
    for ch in cmd.strip():
        if quote:
            if esc:
                cur += ch; esc = False
            elif quote == '"' and ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            elif quote == '"' and ch in '$`':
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


# Codex 0.158 with GPT-6 has no direct shell tool: every tool use is an `exec` cell of JavaScript that calls tools
# (tools.exec_command, tools.view_image). JavaScript is code, so only the two one-call cells below are allowed (a
# literal `game` command, or opening a saved camera image, and printing its result); anything else in a cell (loops,
# several calls, computation, other tools) is a violation.
_JS_LIT = r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|-?\d+(?:\.\d+)?'
_JS_CALL = re.compile(r'^\s*const\s+(\w+)\s*=\s*await\s+tools\.(\w+)\(\{(.*)\}\)\s*;?\s*$', re.S)
_JS_PAIR = re.compile(r'\s*(\w+)\s*:\s*(' + _JS_LIT + r')\s*(?:,|$)', re.S)
# the parameters each allowed tool may take (all literal), and what it must be called with
_JS_TOOLS = {"exec_command": {"cmd", "workdir", "max_output_tokens", "yield_time_ms"},
             "view_image": {"path", "detail"},
             "write_stdin": {"session_id", "chars", "yield_time_ms", "max_output_tokens"}}


def _js_value(lit):
    if lit[0] in "\"'":
        body = lit[1:-1]
        if lit[0] == "'":
            body = body.replace("\\'", "'").replace('"', '\\"')
        try:
            return json.loads('"' + body + '"')
        except ValueError:
            return None
    return float(lit)


def _js_print_ok(stmt, var):
    """Printing the call's result, nothing else: text(r.output), text(JSON.stringify(r)), text("..." + JSON.stringify(r)),
    image(r.image_url[, "detail"])."""
    v = re.escape(var)
    lit = r'(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\')'
    pats = (rf'text\(\s*{v}\.output\s*\)', rf'text\(\s*JSON\.stringify\(\s*{v}\s*\)\s*\)',
            rf'text\(\s*{lit}\s*\+\s*JSON\.stringify\(\s*{v}\s*\)\s*\)', rf'image\(\s*{v}\.image_url\s*(?:,\s*{lit}\s*)?\)')
    return any(re.fullmatch(p + r'\s*;?\s*', stmt) for p in pats)


def codex_exec_ok(src) -> bool:
    """One literal tool call (a `game` command, opening a camera image, or polling that command's output) and printing
    its result; no other code."""
    if not isinstance(src, str):
        return False
    lines = [x for x in src.strip().split("\n") if x.strip()]
    if not lines:
        return False
    m = _JS_CALL.match(lines[0])
    if not m or m.group(2) not in _JS_TOOLS:
        return False
    var, tool, body = m.group(1), m.group(2), m.group(3)
    args, pos = {}, 0
    while pos < len(body.strip()):
        pm = _JS_PAIR.match(body, pos)
        if not pm:
            return False
        args[pm.group(1)] = _js_value(pm.group(2)); pos = pm.end()
    if not set(args) <= _JS_TOOLS[tool] or any(v is None for v in args.values()):
        return False
    if not all(_js_print_ok(x.strip(), var) for x in lines[1:]):
        return False
    if tool == "exec_command":
        return isinstance(args.get("cmd"), str) and literal_game(args["cmd"])
    if tool == "view_image":
        return isinstance(args.get("path"), str) and bool(VIEWS.match(args["path"]))
    return args.get("chars", "") == ""            # write_stdin: only polling a running command, never input


def allowed(tool) -> bool:
    name = tool.get("name") or (tool.get("function") or {}).get("name") or tool.get("type")
    a = _args(tool)
    if name in PLAN_TOOLS:
        return True
    if name == "exec" and tool.get("type") == "custom_tool_call":         # Codex code mode (see above)
        return codex_exec_ok(tool.get("input"))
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
