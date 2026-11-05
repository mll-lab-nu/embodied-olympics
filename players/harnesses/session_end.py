"""How a harness session ended: normally (the model ended its turn, or stopped by itself) or abnormally (the harness
process failed, the provider refused or blocked a reply, a fatal API error). Chi 11-05: a seat whose session ends
abnormally during the preparation is woken once more (seat_session.run_seat, wake.prep_prompt); a normal end is never
woken there.

Two kinds of evidence, the same for every adapter:
  * the exit: the adapter's harness coroutine raised (Harbor's exec raises on a non-zero exit code:
    NonZeroAgentExitCodeError and its ApiError classes; any other exception of the adapter) -> abnormal, "exit:<class>";
  * the harness's own event stream (END_STREAM, an adapter class attribute: (seat path, kind, appended)) when the exit
    code says nothing: the last terminal event of this run, read with STREAMS[kind] -> a reason, or None (normal).

Per harness (the stream's terminal events, checked on the pinned versions' real transcripts):
  claude-code  stream-json, the closing {"type": "result"}: is_error true (Claude Code then also exits 1: an API error,
               a usage-limit stop, a refusal) or an error subtype (error_max_turns, error_during_execution)
  codex        `codex exec --json`: the last turn's {"type": "turn.failed"} (Codex then also exits 1); the
               {"type": "error", "message": "Reconnecting... n/5 ..."} lines of a retried stream are not an end
  antigravity  agy --output-format stream-json, the run's {"event": "result"}: a status other than SUCCESS, or a SUCCESS
               whose whole response is the provider's block notice ("This request was blocked by Gemini's filters";
               GEMRERUN 11-05: agy ends its session on it with exit code 0, so only the stream tells)
  dsh          DeepSeek Harness --json: the run's last {"type": "status", "phase": "turn_end"} with a reason kind other
               than "completed" (dsh exits 1 then too), or a {"type": "error"} line
Where no stream is declared (Kimi Code, Grok Build, Muse Code, the stub seats without a stream) only the exit counts: an
exit code 0 is a normal end (the conservative choice: no re-wake without clear evidence).
"""
from __future__ import annotations

import json
import re

TAIL_BYTES = 262144                 # the end of the stream holds the terminal event; a long line is cut, never parsed
REASON_CHARS = 200
# a provider's block notice that agy prints as its whole answer (GEMRERUN 11-05, Antigravity CLI 1.4.12 on Gemini)
BLOCK_NOTICES = (re.compile(r"^\s*This request was blocked by Gemini'?s filters", re.I),)


def _events(text: str):
    for line in (text or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict):
            yield d


def _cut(s) -> str:
    return " ".join(str(s or "").split())[:REASON_CHARS]


def claude_code(text: str) -> str | None:
    last = None
    for d in _events(text):
        if d.get("type") == "result":
            last = d
    if last is None:
        return None
    sub = str(last.get("subtype") or "")
    if last.get("is_error") is True or sub.startswith("error"):
        return f"claude-code result {sub or 'error'}: {_cut(last.get('result') or last.get('error'))}".rstrip(": ")
    return None


def codex(text: str) -> str | None:
    last = None
    for d in _events(text):
        if d.get("type") in ("turn.started", "turn.completed", "turn.failed"):
            last = d
    if last is not None and last.get("type") == "turn.failed":
        err = last.get("error")
        return f"codex turn.failed: {_cut(err.get('message') if isinstance(err, dict) else err)}".rstrip(": ")
    return None


def antigravity(text: str) -> str | None:
    last = None
    for d in _events(text):
        if d.get("event") == "result" and isinstance(d.get("result"), dict):
            last = d["result"]
    if last is None:
        return None
    status = str(last.get("status") or "")
    if status and status != "SUCCESS":
        return f"antigravity result {status}: {_cut(last.get('error') or last.get('finished_reason'))}".rstrip(": ")
    resp = str(last.get("response") or "")
    if any(p.search(resp) for p in BLOCK_NOTICES):
        return f"antigravity provider block: {_cut(resp)}"
    return None


def dsh(text: str) -> str | None:
    end, err = None, None
    for d in _events(text):
        if d.get("type") == "status" and d.get("phase") == "turn_end":
            end = d
        elif d.get("type") == "error":
            err = d
    if err is not None:
        return f"dsh error: {_cut(err.get('message'))}".rstrip(": ")
    if end is not None:
        reason = end.get("reason") if isinstance(end.get("reason"), dict) else {}
        kind = str(reason.get("kind") or "")
        if kind and kind != "completed":
            e = reason.get("error") if isinstance(reason.get("error"), dict) else {}
            return f"dsh turn_end {kind}: {_cut(' '.join(str(x) for x in (e.get('code'), e.get('message')) if x))}" \
                .rstrip(": ")
    return None


STREAMS = {"claude-code": claude_code, "codex": codex, "antigravity": antigravity, "dsh": dsh}


def classify(kind: str, text: str) -> str | None:
    """The abnormal-end reason a stream of `kind` shows, None for a normal end (or a stream with no terminal event)."""
    f = STREAMS.get(kind)
    return f(text) if f else None


def from_exit(exc: BaseException | None) -> str | None:
    """An exception of the harness coroutine is an abnormal end; None (exit code 0) says nothing by itself."""
    return None if exc is None else f"exit:{type(exc).__name__}"


def stream_of(agent) -> tuple | None:
    """The adapter's END_STREAM (seat path, kind, appended), None when it declares none (or a kind not known here)."""
    s = getattr(agent, "END_STREAM", None)
    if not isinstance(s, (tuple, list)) or len(s) < 2 or s[1] not in STREAMS:
        return None
    return (str(s[0]), str(s[1]), bool(s[2]) if len(s) > 2 else False)


def offset_command(path: str) -> str:
    return f"stat -c %s {path} 2>/dev/null || echo 0"


def tail_command(path: str, offset: int = 0) -> str:
    """The stream since `offset` (an appended stream: this run's part), at most its last TAIL_BYTES."""
    start = f"tail -c +{int(offset) + 1} {path}" if offset > 0 else f"cat {path}"
    return f"{start} 2>/dev/null | tail -c {TAIL_BYTES}; true"
