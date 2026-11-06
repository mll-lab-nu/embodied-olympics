"""Re-waking a seat whose harness has exited (decided 10-24): the
same rule for every harness. A seat whose session is still running is never woken (it gets the world's own review
prompt, as before). A seat whose harness has exited while the match runs is woken, on its own session (Codex `exec
resume --last`, Claude Code `--continue`: the prompt cache keeps the history cheap), at each review window due from it
and once at full time when the world makes a post-match request (core 0.4.7's `post_match`).

Event-driven: between wakes no model is called. wake_watch.py runs in the seat and blocks on the world's own `wait`
(it returns when the world freezes for this seat's review or the match ends); the adapter waits for that one command.

The wake prompt (wake_prompt) is short and the same for every harness: why it was woken, the score, the world's
events since the last wake (goals, removals, fouls, ...), the seat's programs (new ones since the last wake), where the
logs are, the review deadline, this wake's budget, and that a short review saying nothing changes is a valid review.

Bounds (settings, per task: the TaskSpec's review.wake, passed by the backend as the adapter kwarg `wake`; defaults
DEFAULTS): at most `max_wakes` review wakes per match; each wake ends when the harness ends its session, or after
`max_calls` model calls (counted on the seat's model guard), or `after_window_s` after the review window closes (at
most `max_wall_s` in all); the harness is then stopped (its own processes only: the agent's programs keep running).

Record: /logs/agent/harness_wakes.jsonl, one line per wake {"n", "why", "step", "t_sim", "start", "end", "calls",
"stopped", "review_sent", "prompt_chars", "events"}; the transcripts a re-run would overwrite (TRANSCRIPTS) are copied
to <name>.before-wake-<n> first. framework/analyze joins the lines with the world's reviews (woken / in-session /
missed) and the harness transcripts (tokens per wake).

The preparation wake: a seat whose harness session ends while the match is still in its preparation is woken again on
its own session with prep_prompt (the same text for every harness and every reason), so it can go on preparing:
  * after a normal end (the model ended its turn) while its seat has not sent `game start` (the world's own view:
    `ready` of a realtime match, `turn` of a turn-based one); a seat that has started is not woken after a normal end;
  * after an abnormal end (the harness failed, the provider refused or blocked a reply: a content / safety block that
    ends the turn is retryable; session_end.py tells, per harness), started or not.
Limits (the same settings as above, per task): at most `prep_wakes` per match (0 = off), each at least
`prep_min_gap_s` after the previous session started (a session that ends sooner waits for the rest of the gap; the
seat's status is read again after it), never with less than `prep_min_left_s` of the preparation left. Nothing is
woken this way after the kick-off (play has the wakes above). The woken session is the seat's session again: it is held
and reclaimed like the first one (seat_session.run_seat), with no call or wall budget of its own. Its record is a
harness_wakes.jsonl line with why "prepare" (+ "reason": the abnormal end that woke it, or "normal end before start",
"started", "prepare_left_s", "exit": how the woken session ended), and every harness exit is a harness_exits.jsonl
line ({"at", "status", "end": "normal" | "abnormal", "reason", "phase", "started", "provider_blocks": [{"step",
"at"}]}: the provider's block notices in that session, with their wall time where the harness keeps one).
The nudge states the time left and the start rule only: never how to play.
"""
from __future__ import annotations

import asyncio
import json
import shlex
import time
from pathlib import Path

DEFAULTS = {"on": ["review", "full_time"], "max_wakes": 16, "max_calls": 24, "after_window_s": 120.0,
            "max_wall_s": 600.0, "watch_s": 3000.0,
            "prep_wakes": 8,            # session ends in the preparation woken at most this often per match
            "prep_min_gap_s": 60.0,     # ... each at least this long after the previous session started
            "prep_min_left_s": 60.0}    # ... while at least this much preparation is left (None left: no limit)
WATCH_REMOTE = "/tmp/eo_wake/wake_watch.py"
STATE = "/tmp/eo_wake/state.json"
RECORD = "/logs/agent/harness_wakes.jsonl"
GUARD_LOG = "/logs/agent/model_guard.log"
TRANSCRIPTS = ("codex.txt", "claude-code.txt")      # Harbor's harnesses tee their transcript into /logs/agent
# the harness's own processes (Harbor's command lines), never the agent's programs
HARNESS_MARKS = ("--dangerously-bypass-approvals-and-sandbox", "--output-format=stream-json",
                 "--eo-stub-harness")                           # + the platform test seat (stub_wake.py)
STOP = ("python3 -c " + shlex.quote(
    "import os,signal\n"
    f"marks={HARNESS_MARKS!r}\n"
    "for p in os.listdir('/proc'):\n"
    "  if not p.isdigit() or int(p)==os.getpid(): continue\n"
    "  try: a=open('/proc/'+p+'/cmdline','rb').read().replace(b'\\0',b' ').decode(errors='replace')\n"
    "  except OSError: continue\n"
    "  if any(m in a for m in marks) and 'wake_watch' not in a:\n"
    "    try: os.kill(int(p),signal.SIGTERM)\n"
    "    except OSError: pass\n") + "; true")
CALLS = f"grep -c '\"method\": \"POST\"' {GUARD_LOG} 2>/dev/null || echo 0"


def settings(agent) -> dict | None:
    """The seat's wake settings (DEFAULTS updated by the adapter kwarg `wake`), None when waking is off."""
    own = getattr(agent, "_wake", None)
    if own is False or own == "off":
        return None
    s = dict(DEFAULTS)
    if isinstance(own, dict):
        s.update(own)
    on = s.get("on")
    s["on"] = [x.strip() for x in on.split(",") if x.strip() not in ("", "off")] if isinstance(on, str) else \
        list(on or [])
    return s if s["on"] else None


def prep_settings(agent) -> dict | None:
    """The seat's preparation-wake settings (DEFAULTS updated by the adapter kwarg `wake`), None when it is off: waking
    off altogether (`wake` false) or prep_wakes 0. Independent of `on` (a turn-based task has no review wakes, its
    preparation is woken all the same). prep_min_gap_s / prep_min_left_s: numbers (a bad value: the default)."""
    own = getattr(agent, "_wake", None)
    if own is False or own == "off":
        return None
    s = dict(DEFAULTS)
    if isinstance(own, dict):
        s.update(own)
    try:
        n = int(float(s.get("prep_wakes") or 0))
    except (TypeError, ValueError):
        n = 0
    if n <= 0:
        return None
    s["prep_wakes"] = n
    for k in ("prep_min_gap_s", "prep_min_left_s"):
        try:
            s[k] = max(0.0, float(s.get(k) if s.get(k) is not None else DEFAULTS[k]))
        except (TypeError, ValueError):
            s[k] = DEFAULTS[k]
    return s


def prep_prompt(left_s, started: bool | None = None) -> str:
    """The preparation wake's prompt: the same text for every harness and every reason (module text); `started`: the
    seat has sent `game start` (None: not known)."""
    if left_s is None:
        left = "Preparation time remains (`game time` shows how much)."
    else:
        m = int(max(0.0, float(left_s)) // 60)
        left = (f"About {m} minute{'s' if m != 1 else ''} of preparation remain" if m >= 1 else
                "Less than a minute of preparation remains") + " (`game time` shows the exact time)."
    rule = "deploy your program and send `game start` before the preparation ends, or your side loses (no-show)."
    if started is True:
        start = "Your seat has already sent `game start`; the match begins when every seat has started."
    elif started is False:
        start = "Your seat has not sent `game start` yet: " + rule
    else:
        start = "If your seat has not sent `game start` yet, " + rule
    return ("Your session ended during the preparation, before the match started. The platform has woken you on the "
            "same session so that you can continue. " + left + " " + start + " Your files in /app/output are as you "
            "left them and `game program status` shows what runs. Continue preparing where you left off.")


def pop_kwargs(kwargs: dict):
    """The adapter kwarg `wake` (a dict of settings, or false = off) and flat `wake_<setting>` kwargs (the form a seat
    argument can carry, e.g. wake_max_wakes=6), removed from the harness's kwargs."""
    w = kwargs.pop("wake", None)
    flat = {k[5:]: kwargs.pop(k) for k in list(kwargs) if k.startswith("wake_")}
    if str(w).strip().lower() in ("0", "false", "off", "no"):
        return False
    if flat:
        w = dict(w) if isinstance(w, dict) else {}
        for k, v in flat.items():
            try:
                w[k] = v if k == "on" else float(v)
            except (TypeError, ValueError):
                w[k] = v
    return w


def _summary(events: list, total: int) -> str:
    if not events:
        return "nothing recorded"
    counts: dict = {}
    for e in events:
        counts[e.get("ev", "?")] = counts.get(e.get("ev", "?"), 0) + 1
    head = ", ".join(f"{k} x{v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
    lines = []
    for e in events[-8:]:
        bits = [str(e.get("ev"))]
        if e.get("t") is not None:
            bits.append(f"t={float(e['t']):.0f}s")
        for k in ("robot", "team", "by", "scorer", "how", "why"):
            if e.get(k) not in (None, ""):
                bits.append(f"{k}={str(e[k])[:60]}")
        lines.append(" ".join(bits))
    more = f" ({total} in all; the latest {len(events)} listed)" if total > len(events) else ""
    return head + more + "; latest: " + "; ".join(lines)


def wake_prompt(w: dict, s: dict, kind: str = "review") -> str:
    """The wake's prompt, the same for every harness (module text)."""
    budget = (f"This wake ends when you end your session, after {int(s['max_calls'])} model calls, or "
              f"{int(s['after_window_s'])} s after the review window closes.")
    if kind == "full_time":
        pm = w.get("post_match")
        text = pm.get("text") if isinstance(pm, dict) else pm
        return str(text or "").strip()              # #364: the world's post-match text is the whole prompt
    left = w.get("review_left_s")
    unit = w.get("review_unit")                       # core 0.5.32: the unit this window reviews (`game ready --unit`)
    cmd = f"game ready --unit {unit} \"WHY\" \"PLAN\"" if isinstance(unit, int) else "game ready \"WHY\" \"PLAN\""
    score = w.get("score")
    progs = w.get("programs") or {}
    run = "; ".join(" ".join(p) for p in (progs.get("running") or [])[:4]) or "none"
    new = "; ".join(" ".join(p) for p in (progs.get("new") or [])[:4]) or "none"
    return (f"Your session had ended; the platform woke you because a review is due from your seat. The match is "
            f"still running and frozen for this review"
            + (f": {float(left):.0f} s left to send `{cmd}`." if left is not None else
               (f"; send `{cmd}`." if isinstance(unit, int) else "."))
            + f" Score: {json.dumps(score) if score is not None else 'see game status'}"
            + (f" (game time {float(w['t_sim']):.0f} s)." if w.get("t_sim") is not None else ".")
            + f" Since your last session: {_summary(w.get('events') or [], int(w.get('events_total') or 0))}."
            + f" Your programs running: {run} (new since then: {new})."
            + " Your files and logs are in /app/output; `game status` shows the full state."
            + " If you have nothing to change, a short review that says so is a valid review. "
            + budget + " You are woken again at the next review window.")


async def _x(agent, environment, command: str, timeout: float = 120) -> str:
    try:
        r = await agent.exec_as_agent(environment, command=command, timeout_sec=int(timeout))
        return str(getattr(r, "stdout", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def _last_json(text: str) -> dict | None:
    for line in reversed((text or "").strip().splitlines()):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict):
            return d
    return None


async def _install(agent, environment) -> None:
    await _x(agent, environment, "mkdir -p /tmp/eo_wake /logs/agent", 60)
    up = getattr(environment, "upload_file", None)
    if up is not None:
        try:
            await up(Path(__file__).with_name("wake_watch.py"), WATCH_REMOTE)
        except Exception:  # noqa: BLE001
            pass


async def _calls(agent, environment) -> int:
    try:
        return int((await _x(agent, environment, CALLS, 60)).strip().splitlines()[-1])
    except (ValueError, IndexError):
        return 0


async def _record(agent, environment, rec: dict) -> None:
    await _x(agent, environment, f"mkdir -p /logs/agent && printf '%s\\n' {shlex.quote(json.dumps(rec))} >> {RECORD}",
             60)


async def _one_wake(agent, environment, rerun, s: dict, n: int, w: dict, kind: str) -> dict:
    """Run the harness once on its session with the wake prompt, within the wake's budget; its record."""
    prompt = wake_prompt(w, s, kind)
    keep = "; ".join(f"[ -f /logs/agent/{f} ] && cp -f /logs/agent/{f} /logs/agent/{f}.before-wake-{n}"
                     for f in TRANSCRIPTS)
    await _x(agent, environment, keep + "; true", 60)
    base = await _calls(agent, environment)
    start = time.time()
    if kind == "full_time":
        pm = w.get("post_match")
        # the post-match request's own time left (#364: post_match.left_s), else its window, else the margin
        wall = (float(pm.get("left_s") if pm.get("left_s") is not None else (pm.get("window_s") or s["after_window_s"]))
                if isinstance(pm, dict) else float(s["after_window_s"]))
    else:
        wall = float(w.get("review_left_s") or 0.0) + float(s["after_window_s"])
    wall = min(wall, float(s["max_wall_s"]))
    log = getattr(agent, "logger", None)
    if log:
        log.info("seat woken (%d, %s): budget %d calls, %.0f s", n, kind, int(s["max_calls"]), wall)
    task = asyncio.ensure_future(rerun(prompt))
    stopped, used = None, 0
    while not task.done():
        await asyncio.wait({task}, timeout=float(s.get("check_s", 5.0)))
        if task.done():
            break
        used = await _calls(agent, environment) - base
        if used >= int(s["max_calls"]):
            stopped = "calls"
        elif time.time() - start >= wall:
            stopped = "wall"
        if stopped:
            await _x(agent, environment, STOP, 60)
            try:
                await asyncio.wait_for(asyncio.shield(task), 30)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                task.cancel()
            break
    exc = None
    if task.done() and not task.cancelled():
        exc = task.exception()
    used = max(used, await _calls(agent, environment) - base)
    after = _last_json(await _x(agent, environment, "game status 2>/dev/null | python3 -c 'import json,sys; d=json.load("
                                "sys.stdin); n=d.get(\"now\", d); print(json.dumps({\"ready\": n.get(\"ready\"), "
                                "\"phase\": n.get(\"phase\"), \"step\": n.get(\"step\")}))'", 60)) or {}
    # tokens per wake: framework/analyze joins the harness's timestamped responses (its session files) with the
    # wake's start / end; a resumed Codex turn reports the session's running total, not this wake's
    usage = None
    sent = None
    if kind == "review" and isinstance(after.get("ready"), dict):
        # sent: this seat is ready in the same window, or the world moved on at once (an early resume); a wake the
        # budget stopped saw the window's deadline resume it, which is no sign of a review (the world's rows decide)
        sent = bool(after["ready"].get(w.get("seat"))) or (after.get("step") != w.get("step") and not stopped)
    rec = {"n": n, "why": kind, "step": w.get("step"), "t_sim": w.get("t_sim"), "start": round(start, 3),
           "end": round(time.time(), 3), "calls": used, "stopped": stopped, "review_sent": sent,
           "prompt_chars": len(prompt), "events": int(w.get("events_total") or 0), "usage": usage,
           **({"exception": type(exc).__name__} if exc is not None and not stopped else {})}
    await _record(agent, environment, rec)
    return rec


async def after_exit(agent, environment, rerun, s: dict, deadline: float | None = None, n0: int = 0) -> str:
    """The harness has exited (ok) and the match runs: wake it at each review window due from its seat (at most
    max_wakes) and once at full time (a post-match request), until the match is over. Returns "over" (the match ended),
    "turn" (a turn-based world: no wakes) or "error" (no watch in this seat: the caller holds the seat as before).
    `deadline` (monotonic): the latest time this may run (the adapter's own hold). `n0`: the wakes this match had
    before (the preparation wake): the numbering goes on from it, the cap counts the review wakes only."""
    await _install(agent, environment)
    n = 0
    while True:
        left = float(s["watch_s"]) if deadline is None else min(float(s["watch_s"]), deadline - time.monotonic())
        if left <= 0:
            return "over"
        out = await _x(agent, environment, f"python3 {WATCH_REMOTE} {STATE} {left:.0f}", left + 120)
        w = _last_json(out)
        if not w or w.get("why") == "error":
            return "error"
        why = w.get("why")
        if why == "turn":
            return "turn"
        if why == "timeout":
            continue
        if why == "review":
            if n >= int(s["max_wakes"]) or "review" not in s["on"]:
                continue                                  # the cap: the window passes; the watch marks it seen
            n += 1
            await _one_wake(agent, environment, rerun, s, n0 + n, w, "review")
            continue
        if why == "over":
            pm = w.get("post_match")
            if "full_time" in s["on"] and pm and not (isinstance(pm, dict) and pm.get("pending") and not pm.get("text")):
                n += 1
                await _one_wake(agent, environment, rerun, s, n0 + n, w, "full_time")
            return "over"
