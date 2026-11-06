"""How a harness session ended: normally (the model ended its turn, or stopped by itself) or abnormally (the harness
process failed, the provider refused or blocked a reply, a fatal API error). A seat whose session ends during the
preparation is woken again (seat_session.run_seat, wake.prep_prompt): after an abnormal end always, after a normal end
while its seat has not sent `game start`; the reason found here is recorded with the exit. A provider's content / safety
block that ends the turn is an abnormal end (retryable), and every block notice the run's stream shows is counted
(blocks(): the step, and its wall time where the adapter declares STEP_TIMES, a file of the harness's own with the
steps' times).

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
               whose last answer is the provider's block notice ("This request was blocked by Gemini's filters": the
               last agent_response step's text, or the result's last line; agy ends its session on it with exit
               code 0 and joins the session's answers into one response, so only the stream tells); blocks: every
               agent_response step whose text is the notice
  dsh          DeepSeek Harness --json: the run's last {"type": "status", "phase": "turn_end"} with a reason kind other
               than "completed" (dsh exits 1 then too), or a {"type": "error"} line
  zcode        ZCode --output-format=stream-json: the run's last turn event, a {"type": "turn.failed"} (zcode exits 1 then
               too; its payload.error names the provider's refusal or the API error) or another end than turn.completed
Where no stream is declared (Kimi Code, Grok Build, Muse Code, the stub seats without a stream) only the exit counts: an
exit code 0 is a normal end (the conservative choice: no re-wake without clear evidence).
"""
from __future__ import annotations

import json
import re
import shlex

TAIL_BYTES = 262144                 # the end of the stream holds the terminal event; a long line is cut, never parsed
REASON_CHARS = 200
# a provider's block notice that agy prints as its whole answer (Antigravity CLI 1.4.12 on Gemini)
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
    tail = [x for x in resp.splitlines() if x.strip()]
    steps = _agy_answers(text)
    final = steps[-1]["text"] if steps else ""
    for cand in (final, tail[-1] if tail else ""):
        if _is_block(cand):
            return f"antigravity provider block: {_cut(cand)}"
    return None


def _is_block(text: str) -> bool:
    return any(p.search(text or "") for p in BLOCK_NOTICES)


def _agy_answers(text: str) -> list:
    """The run's agent_response steps with text, in order: [{"step", "text"}]."""
    steps: dict = {}
    order: list = []
    for d in _events(text):
        if d.get("event") != "step_update" or not isinstance(d.get("step_update"), dict):
            continue
        u = d["step_update"]
        i = u.get("step_index")
        if i not in steps:
            steps[i] = {"step": i, "type": u.get("step_type"), "text": ""}
            order.append(i)
        if isinstance(u.get("text_delta"), str):
            steps[i]["text"] += u["text_delta"]
    return [steps[i] for i in order if steps[i]["type"] == "agent_response" and steps[i]["text"].strip()]


def antigravity_blocks(text: str) -> list:
    return [a["step"] for a in _agy_answers(text) if _is_block(a["text"])]


def antigravity_times(text: str) -> dict:
    """agy's trajectory (antigravity-cli.trajectory.jsonl, collected after every run): {step_index: epoch} of the
    lines given (the block notices' lines, times_command)."""
    from datetime import datetime  # noqa: PLC0415
    out = {}
    for d in _events(text):
        i, at = d.get("step_index"), d.get("created_at")
        if isinstance(i, int) and isinstance(at, str):
            try:
                out[i] = round(datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp(), 3)
            except ValueError:
                continue
    return out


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


def zcode(text: str) -> str | None:
    last = None
    for d in _events(text):
        if str(d.get("type") or "").startswith("turn.") and d.get("type") != "turn.started":
            last = d
    if last is None or last.get("type") == "turn.completed":
        return None
    p = last.get("payload") if isinstance(last.get("payload"), dict) else {}
    e = p.get("error") if isinstance(p.get("error"), dict) else {}
    return f"zcode {last.get('type')}: {_cut(' '.join(str(x) for x in (e.get('code'), e.get('message')) if x))}" \
        .rstrip(": ")


STREAMS = {"claude-code": claude_code, "codex": codex, "antigravity": antigravity, "dsh": dsh, "zcode": zcode}
# the streams whose provider block notices are known (the steps that show one); the others report none
BLOCKS = {"antigravity": antigravity_blocks}
# where a harness keeps the steps' wall times (an adapter's STEP_TIMES: (seat path, kind)): when each block happened
TIMES = {"antigravity": antigravity_times}
NOTICE_GREP = "This request was blocked"        # the lines of a STEP_TIMES file that times_command reads


def classify(kind: str, text: str) -> str | None:
    """The abnormal-end reason a stream of `kind` shows, None for a normal end (or a stream with no terminal event)."""
    f = STREAMS.get(kind)
    return f(text) if f else None


def blocks(kind: str, text: str, times: dict | None = None) -> list:
    """The provider block notices a stream of `kind` shows in this run: [{"step", "at"}] (at: the epoch the adapter's
    STEP_TIMES gives for that step, else None); [] for a kind with no known notice."""
    f = BLOCKS.get(kind)
    try:
        return [{"step": i, "at": (times or {}).get(i)} for i in (f(text) if f else [])]
    except Exception:  # noqa: BLE001  (evidence only: never fails the seat)
        return []


def times_of(agent) -> tuple | None:
    """The adapter's STEP_TIMES (seat path, kind), None when it declares none (or a kind not known here)."""
    s = getattr(agent, "STEP_TIMES", None)
    if not isinstance(s, (tuple, list)) or len(s) < 2 or s[1] not in TIMES:
        return None
    return (str(s[0]), str(s[1]))


def times_command(path: str) -> str:
    return f"grep -F {shlex.quote(NOTICE_GREP)} {path} 2>/dev/null | tail -c {TAIL_BYTES}; true"


def step_times(kind: str, text: str) -> dict:
    f = TIMES.get(kind)
    try:
        return f(text) if f else {}
    except Exception:  # noqa: BLE001
        return {}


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
