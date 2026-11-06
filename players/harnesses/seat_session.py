"""The seat's lifecycle around a harness (core 0.3.0 start barrier).

open_seat_session(): every harness adapter calls it right before it starts its harness: `python3 -m ro_client
--session` in the seat container returns once every seat of the match has arrived (or the barrier's wait ran out), so
that every seat's preparation starts at the same moment t0. A failure (an older task without the endpoint, a seat image
without ro_client, a service that never answers) is only logged: the harness starts all the same.

run_seat(): the complete system stays in the match (decided rule 3, both ways). The harness is the agent's interface,
not the entrant: when it exits, that is an event (logged, and written to /logs/agent/harness_exit.json in the seat),
and the seat lives on until the world reports the match over (the agent's own programs may still be playing), then
for the grace period. A harness still running at match end + grace is reclaimed: its processes in the seat are stopped
(the seat user's processes: TERM, then KILL), /logs/agent/harness_reclaimed.json records it (an event, neither the
agent's fault nor the platform's), and the adapter returns, so a lingering session no longer keeps the trial (its
cores, its model seat) until the agent timeout. The world is read with `game status` from inside the seat every
RO_SEAT_POLL_S seconds (default 15): only the match state's own phase / done count (the reply's observation may hold
sport fields of the same names); RO_SEAT_GRACE_S (default 60) is the grace period; a world that stays unreachable for
RO_SEAT_LOST_S (default 300) counts as over, and so does a match past RO_SEAT_HOLD_MAX_S (the backend's outer bound).
Re-wake (wake.py, decided 10-24): an adapter that passes `rerun` (its harness again, on its own session, with a
prompt) has an exited harness woken at each review window due from its seat and once at full time, event-driven (the
seat's watch blocks on the world), within the wake settings (the adapter's `_wake`; off: the plain lifecycle).
Preparation wake: a harness session that ends while the world is still in its preparation is run again on its
session with wake.prep_prompt, as the seat's session (held, reclaimed, its exit noted like the first one's): after an
abnormal end (session_end.py: the exit, else the adapter's END_STREAM; a provider's content / safety block included),
and after a normal end while the seat has not sent `game start` (the world's own view), within the wake settings'
limits (wake.py: prep_wakes, prep_min_gap_s, prep_min_left_s); any end after the kick-off is not.

carry_in(): the persistent format on HarborBackend (framework/backends/harbor.py): before the
harness is installed, the seat's include paths are emptied and the carry-in snapshot is unpacked into them (as root),
then the state is read back (a tar of the include paths without the declared credential paths) to the run's carry
directory, where the Runner checks its digest against the snapshot's. The carry-out snapshot is taken by the backend
from the stopped seat container after the trial (Harbor keeps the containers: keep_containers). The kwargs come from
the backend: carry_in (the snapshot tar), carry_dir, carry_seat, carry_include, carry_exclude ($HOME as is).
"""
from __future__ import annotations

import asyncio
import json
import os
import shlex
import time
from pathlib import Path

try:
    from . import session_end
    from . import wake as wake_mod
except ImportError:                        # loaded outside the package (the tests load this file by path)
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("ro_wake", Path(__file__).with_name("wake.py"))
    wake_mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(wake_mod)
    _spec = _ilu.spec_from_file_location("ro_session_end", Path(__file__).with_name("session_end.py"))
    session_end = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(session_end)

SESSION_COMMAND = "python3 -m ro_client --session"
SESSION_TIMEOUT_S = 960          # > T0_WAIT_S (600 s) + the client's connect wait; RO_SESSION_WAIT_S bounds the client
STATUS_COMMAND = "game status 2>/dev/null"          # the whole reply: its top-level phase / done come first
# the seat's own name (the realtime status' `ready` is per seat): its client settings, as wake_watch.py reads them
SEAT_COMMAND = ("python3 -c 'import json, ro_client; print(json.dumps({\"seat\": ro_client.settings()[\"seat\"]}))' "
                "2>/dev/null; true")
NOT_STARTED, STARTED = "start", "waiting for the opponent to start"   # a turn-based seat's `turn` in the preparation
NORMAL_BEFORE_START = "normal end before start"     # a preparation wake's reason after a normal end
OVER_PHASES = ("over", "finished")
RECLAIM_COMMAND = "kill -TERM -1 2>/dev/null; sleep 5; kill -KILL -1 2>/dev/null; true"   # the seat user's processes
RECLAIM_WAIT_S = 30.0            # after the reclaim, how long the adapter waits for its cancelled harness to return


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


async def open_seat_session(agent, environment) -> bool:
    """Run SESSION_COMMAND as the agent user; True when the match has opened. Never raises."""
    log = getattr(agent, "logger", None)
    try:
        result = await agent.exec_as_agent(environment, command=f"{SESSION_COMMAND} 2>&1 | tail -c 2000",
                                           timeout_sec=SESSION_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001
        if log:
            log.warning("seat session not opened (the harness starts anyway): %r", exc)
        return False
    out = str(getattr(result, "stdout", "") or "")
    ok = '"session": true' in out
    if log:
        (log.info if ok else log.warning)("seat session: %s", out.strip()[-500:])
    return ok


def status_view(text: str, seat: str | None = None) -> dict:
    """`game status`'s output -> {"answered", "over", "phase", "prepare_left_s", "started"}: the match state's own
    `phase` / `done`, where the reply keeps it: at the top (a realtime reply is the state), under `now` (earlier cores)
    or under `state` (a turn-based reply: {"state", "deadlines"}); the reply's own `deadlines` (core 0.5.14). Deeper
    fields of the same names (a sport's observation, the seat's finished requests) never count, and a reply that does
    not parse is no answer. started: this seat has sent `game start` (a turn-based state's own `turn`; a realtime
    state's `ready` of `seat`, which is the start in the preparation), None when the reply does not tell."""
    out = {"answered": False, "over": False, "phase": None, "prepare_left_s": None, "started": None}
    t = text or ""
    i = t.find("{")
    if i < 0:
        return out
    try:
        d, _ = json.JSONDecoder().raw_decode(t[i:])
    except ValueError:
        return out
    if not isinstance(d, dict):
        return out
    out["answered"] = True
    n = d if ("phase" in d or "done" in d) else next((d[k] for k in ("now", "state") if isinstance(d.get(k), dict)),
                                                      None)
    if not isinstance(n, dict):
        return out
    out["phase"] = str(n.get("phase") or "") or None
    out["over"] = n.get("done") is True or str(n.get("phase") or "") in OVER_PHASES
    ready = n.get("ready")
    if n.get("turn") in (NOT_STARTED, STARTED) and (seat is None or n.get("seat") in (None, seat)):
        out["started"] = n["turn"] == STARTED
    elif seat is not None and isinstance(ready, dict) and isinstance(ready.get(seat), bool):
        out["started"] = ready[seat] if out["phase"] == "prepare" else True
    dl = d.get("deadlines") if isinstance(d.get("deadlines"), dict) else {}
    try:
        out["prepare_left_s"] = float(dl["prepare_left_s"]) if dl.get("prepare_left_s") is not None else None
    except (TypeError, ValueError):
        pass
    return out


def match_state(text: str) -> tuple[bool, bool]:
    """(the world answered, the match is over) from `game status`'s output (status_view)."""
    v = status_view(text)
    return v["answered"], v["over"]


def match_over(text: str) -> bool:
    return match_state(text)[1]


async def wait_match_over(agent, environment) -> str:
    """Until the world reports the match over ("over"), stays unreachable for RO_SEAT_LOST_S ("lost"), or the match
    has outlived its outer bound RO_SEAT_HOLD_MAX_S from the seat's start ("bound": preparation + start barrier + wall
    cap + margin, set by the backend; a reply this module cannot read never holds the seat past it)."""
    poll, lost_s, hold_max = _f("RO_SEAT_POLL_S", 15), _f("RO_SEAT_LOST_S", 300), _f("RO_SEAT_HOLD_MAX_S", 0)
    last_ok = start = time.monotonic()
    while True:
        if hold_max > 0 and time.monotonic() - start > hold_max:
            return "bound"
        try:
            r = await agent.exec_as_agent(environment, command=STATUS_COMMAND, timeout_sec=60)
            out = str(getattr(r, "stdout", "") or "")
        except Exception:  # noqa: BLE001
            out = ""
        answered, over = match_state(out)
        if over:
            return "over"
        if answered:
            last_ok = time.monotonic()
        elif time.monotonic() - last_ok > lost_s:
            return "lost"
        await asyncio.sleep(poll)


async def _over_now(agent, environment) -> bool:
    """Is the match already over (the harness stayed in session until full time)? An unreadable reply: no."""
    try:
        r = await agent.exec_as_agent(environment, command=STATUS_COMMAND, timeout_sec=60)
    except Exception:  # noqa: BLE001
        return False
    return match_over(str(getattr(r, "stdout", "") or ""))


async def _note_exit(agent, environment, status: str, reason: str | None = None, woken: str | None = None,
                     at: float | None = None, blocks: list | None = None, view: dict | None = None) -> None:
    rec = {"at": time.time() if at is None else at, "status": status, "end": "abnormal" if reason else "normal",
           "reason": reason, **({"woken": woken} if woken else {})}
    if view and view.get("answered"):                # where the match stood (the preparation wake's evidence)
        rec.update(phase=view.get("phase"), started=view.get("started"))
    if blocks:                                       # the provider's block notices in this session
        rec["provider_blocks"] = blocks
    log = getattr(agent, "logger", None)
    if log:
        log.info("harness exited (%s, %s%s)%s", status, rec["end"], f": {reason}" if reason else "",
                 ": woken again to continue its preparation" if woken else
                 ": the seat stays in the match until it is over")
    try:
        await agent.exec_as_agent(environment, command="mkdir -p /logs/agent && printf %s "
                                  + json.dumps(json.dumps(rec)) + " > /logs/agent/harness_exit.json && printf '%s\\n' "
                                  + shlex.quote(json.dumps(rec)) + " >> /logs/agent/harness_exits.jsonl",
                                  timeout_sec=60)   # every exit (a re-woken harness exits more than once)
    except Exception:  # noqa: BLE001
        pass


async def _stream_offset(agent, environment) -> int:
    """The size of the adapter's appended END_STREAM now (where the next run's part starts); 0: none / overwritten."""
    st = session_end.stream_of(agent)
    if st is None or not st[2]:
        return 0
    try:
        r = await agent.exec_as_agent(environment, command=session_end.offset_command(st[0]), timeout_sec=60)
        return int(str(getattr(r, "stdout", "") or "0").strip().splitlines()[-1])
    except Exception:  # noqa: BLE001  (no stream yet, an unreadable reply: from the start)
        return 0


async def _end_info(agent, environment, exc, offset: int = 0) -> tuple:
    """(reason, blocks): why the harness session ended abnormally (session_end.py), None for a normal end: its
    exception, else its stream's terminal event (since `offset` for an appended stream); the provider block notices
    its stream shows in this run (with their wall times where the adapter declares STEP_TIMES). Never raises."""
    reason = session_end.from_exit(exc)
    st = session_end.stream_of(agent)
    if st is None:
        return reason, []
    try:
        out = await agent.exec_as_agent(environment, command=session_end.tail_command(st[0], offset if st[2] else 0),
                                        timeout_sec=60)
        text = str(getattr(out, "stdout", "") or "")
    except Exception:  # noqa: BLE001  (an unreadable stream: no evidence, a normal end)
        return reason, []
    blocks = session_end.blocks(st[1], text)
    tm = session_end.times_of(agent) if blocks else None
    if tm is not None:
        try:
            r = await agent.exec_as_agent(environment, command=session_end.times_command(tm[0]), timeout_sec=60)
            blocks = session_end.blocks(st[1], text, session_end.step_times(tm[1], str(getattr(r, "stdout", "") or "")))
        except Exception:  # noqa: BLE001
            pass
    return reason or session_end.classify(st[1], text), blocks


async def _own_seat(agent, environment) -> str | None:
    """This seat's name (SEAT_COMMAND, kept on the adapter once read), None when the seat does not tell."""
    name = getattr(agent, "_eo_seat_name", None)
    if name:
        return name
    try:
        r = await agent.exec_as_agent(environment, command=SEAT_COMMAND, timeout_sec=60)
        d = wake_mod._last_json(str(getattr(r, "stdout", "") or "")) or {}
    except Exception:  # noqa: BLE001
        return None
    name = d.get("seat") if isinstance(d.get("seat"), str) and d.get("seat") else None
    if name:
        try:
            agent._eo_seat_name = name
        except AttributeError:
            pass
    return name


async def _prep_view(agent, environment) -> dict | None:
    """The world's view for the preparation wake (status_view with this seat's start), None when unreadable."""
    seat = await _own_seat(agent, environment)
    try:
        r = await agent.exec_as_agent(environment, command=STATUS_COMMAND, timeout_sec=60)
    except Exception:  # noqa: BLE001
        return None
    return status_view(str(getattr(r, "stdout", "") or ""), seat)


def _prep_ok(ps: dict, used: int, reason: str | None, v: dict | None) -> bool:
    """A preparation wake is due on this view: still in the preparation, enough of it left, the per-match count not
    spent, and an abnormal end or a seat that has not started (a seat whose start is not known counts as not started:
    the nudge then says "if")."""
    if v is None or not v["answered"] or v["over"] or v["phase"] != "prepare" or used >= int(ps["prep_wakes"]):
        return False
    left = v["prepare_left_s"]
    if left is not None and left < float(ps.get("prep_min_left_s") or 0):
        return False
    return bool(reason) or v["started"] is not True


async def _prep_due(agent, environment, ps: dict | None, used: int, reason: str | None = None,
                    since: float | None = None, watch=None) -> tuple:
    """(due, view): whether a preparation wake is due now (_prep_ok), and the world's view (None: not read). A session
    that ended less than prep_min_gap_s after it started (`since`, monotonic) waits for the rest of the gap first (the
    match's end, `watch`, ends the wait: no wake), and the view is read again after it."""
    if ps is None:
        return False, None
    v = await _prep_view(agent, environment)
    if not _prep_ok(ps, used, reason, v):
        return False, v
    wait = (since + float(ps.get("prep_min_gap_s") or 0) - time.monotonic()) if since is not None else 0.0
    if wait > 0:
        log = getattr(agent, "logger", None)
        if log:
            log.info("preparation wake due: waiting %.0f s (the minimum gap between sessions)", wait)
        if watch is not None:
            await asyncio.wait({watch}, timeout=wait)
            if watch.done():
                return False, v
        else:
            await asyncio.sleep(wait)
        v = await _prep_view(agent, environment)
        if not _prep_ok(ps, used, reason, v):
            return False, v
    return True, v


async def _prep_wake(agent, environment, rerun, n: int, reason: str | None, view: dict):
    """Start the preparation wake n: the transcripts kept (as before a review wake), the harness run again on its
    session with wake.prep_prompt. Returns (its task, its record so far)."""
    reason = reason or NORMAL_BEFORE_START
    keep = "; ".join(f"[ -f /logs/agent/{f} ] && cp -f /logs/agent/{f} /logs/agent/{f}.before-wake-{n}"
                     for f in wake_mod.TRANSCRIPTS)
    try:
        await agent.exec_as_agent(environment, command=keep + "; true", timeout_sec=60)
    except Exception:  # noqa: BLE001
        pass
    base = await wake_mod._calls(agent, environment)
    prompt = wake_mod.prep_prompt(view.get("prepare_left_s"), view.get("started"))
    log = getattr(agent, "logger", None)
    if log:
        log.info("seat woken (%d, prepare) after its session ended (%s); %s s of preparation left", n, reason,
                 view.get("prepare_left_s"))
    rec = {"n": n, "why": "prepare", "step": None, "t_sim": None, "start": round(time.time(), 3), "reason": reason,
           "started": view.get("started"), "prepare_left_s": view.get("prepare_left_s"), "prompt_chars": len(prompt),
           "events": 0, "usage": None, "review_sent": None, "_base": base}
    return asyncio.ensure_future(rerun(prompt)), rec


async def _end_prep_wake(agent, environment, rec: dict, stopped: str | None, end: str | None) -> None:
    """The preparation wake's record (harness_wakes.jsonl): how long, its model calls, how its session ended."""
    base = rec.pop("_base", 0)
    rec.update(end=round(time.time(), 3), calls=max(0, await wake_mod._calls(agent, environment) - base),
               stopped=stopped, exit=end or "normal")
    await wake_mod._record(agent, environment, rec)


async def _reclaim(agent, environment, task, why: str, grace: float) -> None:
    """Match end + grace with the harness still running: stop its processes in the seat, record the event, give up
    on the cancelled harness after RECLAIM_WAIT_S (an exec that ignores the cancellation must not hold the trial)."""
    log = getattr(agent, "logger", None)
    if log:
        log.info("match %s; the harness still ran after the %s s grace period: reclaimed (an event)", why, grace)
    rec = {"at": time.time(), "why": f"match {why} + grace {grace:g} s", "harness_running": True}
    try:
        await agent.exec_as_agent(environment, command="mkdir -p /logs/agent && printf %s "
                                  + shlex.quote(json.dumps(rec)) + " > /logs/agent/harness_reclaimed.json",
                                  timeout_sec=60)
    except Exception:  # noqa: BLE001
        pass
    task.cancel()
    try:
        await asyncio.wait_for(agent.exec_as_agent(environment, command=RECLAIM_COMMAND, timeout_sec=60), 90)
    except Exception:  # noqa: BLE001  (the processes may take the exec down with them)
        pass
    try:
        await asyncio.wait_for(asyncio.shield(task), RECLAIM_WAIT_S)
    except (asyncio.CancelledError, asyncio.TimeoutError, Exception):  # noqa: BLE001
        pass


async def run_seat(agent, environment, harness, rerun=None) -> None:
    """Run `harness` (the adapter's own harness coroutine) under the seat lifecycle above; `rerun` (optional): a
    coroutine function of a prompt that runs the harness again on its own session (the re-wake, wake.py)."""
    if getattr(environment, "holds_seat", False):     # ComposeBackend holds the seat and reclaims it itself
        return await harness_only(agent, environment, harness, rerun)
    grace = _f("RO_SEAT_GRACE_S", 60)
    start = time.monotonic()
    ps = wake_mod.prep_settings(agent) if rerun is not None else None     # the preparation wake
    offset = await _stream_offset(agent, environment)
    first = task = asyncio.ensure_future(harness)
    since = time.monotonic()                     # the current session's start (the preparation wake's gap)
    watch = asyncio.ensure_future(wait_match_over(agent, environment))
    prep, preps = None, 0                        # the running preparation wake's record; how many this match had
    try:
        while True:
            done, _ = await asyncio.wait({task, watch}, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                at = time.time()
                exc = task.exception()
                reason, blocks = await _end_info(agent, environment, exc, offset)
                due, view = await _prep_due(agent, environment, ps, preps, reason, since, watch)
                await _note_exit(agent, environment, "ok" if exc is None else type(exc).__name__, reason,
                                 "prepare" if due else None, at=at, blocks=blocks, view=view)
                if prep is not None:
                    await _end_prep_wake(agent, environment, prep, None, reason)
                    prep = None
                if due:                                  # in the preparation: again, on its session
                    preps += 1
                    offset = await _stream_offset(agent, environment)
                    since = time.monotonic()
                    task, prep = await _prep_wake(agent, environment, rerun, preps, reason, view)
                    continue
                ws = wake_mod.settings(agent) if rerun is not None else None   # an error exit is woken too
                if ws is not None and await _over_now(agent, environment):
                    ws = None                            # it stayed until full time: never woken
                hold_max = _f("RO_SEAT_HOLD_MAX_S", 0)
                woke = None
                if ws is not None:
                    watch.cancel()
                    woke = await wake_mod.after_exit(agent, environment, rerun, ws,
                                                     deadline=start + hold_max if hold_max > 0 else None, n0=preps)
                if woke != "over":
                    if watch.cancelled():
                        watch = asyncio.ensure_future(wait_match_over(agent, environment))
                    await watch                          # the seat stays until the match is over
                await asyncio.sleep(grace)
            else:
                why = watch.result()
                try:                                     # the match is over and the harness still runs: grace,
                    await asyncio.wait_for(asyncio.shield(task), grace)
                except asyncio.TimeoutError:             # then the seat is reclaimed
                    if prep is not None:
                        await _end_prep_wake(agent, environment, prep, "reclaimed", None)
                    await _reclaim(agent, environment, task, why, grace)
                    return
                except Exception:  # noqa: BLE001  (the woken session ended in an error in the grace: recorded
                    if prep is None:               # below; the first session's error propagates as before)
                        raise
                if prep is not None:
                    e = task.exception() if not task.cancelled() else None
                    await _end_prep_wake(agent, environment, prep, None, session_end.from_exit(e))
            break
        if first.done() and not first.cancelled() and first.exception() is not None:
            raise first.exception()
    finally:
        watch.cancel()
        if not task.done():
            task.cancel()


CARRY_KWARGS = ("carry_in", "carry_dir", "carry_seat", "carry_include", "carry_exclude", "carry_skip")
NEVER_CLEAR = {"/", "/usr", "/bin", "/sbin", "/etc", "/lib", "/lib64", "/var", "/opt", "/srv", "/data", "/proc", "/sys",
               "/dev", "/boot", "/tmp", "/app", "/home"}


def carry_kwargs(kwargs: dict) -> dict:
    """Pop the persistent-format kwargs (HarborBackend passes them as seat kwargs) from an adapter's kwargs."""
    return {k: kwargs.pop(k, None) for k in CARRY_KWARGS}


async def _run(agent, environment, command: str, root: bool = False, timeout_sec: int = 600):
    if root:
        return await environment.exec(command=command, user="root", timeout_sec=timeout_sec)
    if hasattr(agent, "exec_as_agent"):
        return await agent.exec_as_agent(environment, command=command, timeout_sec=timeout_sec)
    return await environment.exec(command=command, timeout_sec=timeout_sec)


def _roots_present(tar: str, roots: list) -> list:
    """The declared roots the snapshot holds (the root itself or something under it); all of them when the tar
    cannot be read here."""
    import tarfile  # noqa: PLC0415
    try:
        with tarfile.open(tar, "r|*") as tf:
            names = {"/" + m.name.strip("/") for m in tf}
    except (OSError, tarfile.TarError):
        return list(roots)
    return [r for r in roots if r in names or any(n.startswith(r + "/") for n in names)]


async def carry_in(agent, environment, spec: dict) -> bool:
    """Load the carry-in snapshot into the seat (see the module text); False when there is none to load."""
    tar, d, seat = spec.get("carry_in"), spec.get("carry_dir"), spec.get("carry_seat")
    if not tar or not d or not seat:
        return False
    log = getattr(agent, "logger", None)
    r = await _run(agent, environment, 'printf "%s %s:%s" "$HOME" "$(id -u)" "$(id -g)"')
    home, _, owner = str(getattr(r, "stdout", "") or "/root 0:0").strip().partition(" ")
    home = home or "/root"
    include = [p.replace("$HOME", home).rstrip("/") for p in str(spec.get("carry_include") or "").split(",") if p]
    exclude = [p.replace("$HOME", home).rstrip("/") for p in str(spec.get("carry_exclude") or "").split(",") if p]
    skip = [p.replace("$HOME", home).rstrip("/") for p in str(spec.get("carry_skip") or "").split(",") if p]
    for p in include:
        if p in NEVER_CLEAR or not p.startswith("/") or p.count("/") < 1:
            raise RuntimeError(f"carry-in: refusing to clear {p!r}")
    # the seat starts from exactly the snapshot's state: every declared root the snapshot holds is emptied and loaded;
    # a root it does not hold (the seat had none then, e.g. /tmp/codex-home/sessions after a session that ended on
    # its own) is not made now, so the read-back can equal the snapshot
    roots = _roots_present(tar, include)
    for p in roots:
        # missing parents made by the agent user (a harness state dir such as /tmp/codex-home/sessions: the harness
        # writes next to it), then the root emptied as root
        await _run(agent, environment, f"mkdir -p {shlex.quote(os.path.dirname(p))} 2>/dev/null; true")
        await _run(agent, environment, f"mkdir -p {shlex.quote(p)} && find {shlex.quote(p)} -mindepth 1 -maxdepth 1 "
                                       "-exec rm -rf {} +", root=True)
    await environment.upload_file(tar, "/tmp/eo_carry_in.tar")
    r = await _run(agent, environment, "tar -xpf /tmp/eo_carry_in.tar -C / && rm -f /tmp/eo_carry_in.tar", root=True)
    if getattr(r, "return_code", 0) != 0:
        raise RuntimeError(f"carry-in: unpacking failed: {str(getattr(r, 'stderr', ''))[-300:]}")
    if owner and owner != "0:0" and roots:           # the agent user owns its workspace and home again
        await _run(agent, environment, "chown -R " + owner + " " + " ".join(shlex.quote(p) for p in roots), root=True)
    excl = " ".join("--exclude=" + shlex.quote(e.lstrip("/")) for e in exclude + skip)
    rel = " ".join(shlex.quote(p.lstrip("/")) for p in roots) or "-T /dev/null"
    await _run(agent, environment, f"tar -cf /tmp/eo_carry_state.tar {excl} -C / {rel}", root=True)
    Path(d).mkdir(parents=True, exist_ok=True)
    await environment.download_file("/tmp/eo_carry_state.tar", Path(d) / f"{seat}.in.state.tar")
    await _run(agent, environment, "rm -f /tmp/eo_carry_state.tar", root=True)
    if log:
        log.info("carry-in loaded into seat %s (%s)", seat, ", ".join(include))
    return True


async def harness_only(agent, environment, harness, rerun=None) -> None:
    """run_seat on a backend that holds the seat itself (its environment says `holds_seat`: ComposeBackend's
    SeatEnvironment). The harness runs; its exit is noted as an event (/logs/agent/harness_exit.json, as above) and
    the adapter returns. The backend keeps the seat container until match end + grace and reclaims a harness still
    running then, so the adapter neither polls the world nor stops anything (decided rule 3, both ways, kept in one
    place: the backend, which reads the match end from the world's own report)."""
    ps = wake_mod.prep_settings(agent) if rerun is not None else None     # the preparation wake
    offset = await _stream_offset(agent, environment)
    since = time.monotonic()
    failed = None
    try:
        await harness
    except Exception as exc:  # noqa: BLE001  (a harness that ended in an error is woken too; its error is kept)
        failed = exc
    exc, prep, preps = failed, None, 0
    while True:                           # in the preparation: again, on its session (the backend reclaims a woken
        at = time.time()                  # session at match end + grace, as the first one)
        reason, blocks = await _end_info(agent, environment, exc, offset)
        due, view = await _prep_due(agent, environment, ps, preps, reason, since)
        await _note_exit(agent, environment, "ok" if exc is None else type(exc).__name__, reason,
                         "prepare" if due else None, at=at, blocks=blocks, view=view)
        if prep is not None:
            await _end_prep_wake(agent, environment, prep, None, reason)
            prep = None
        if not due:
            break
        preps += 1
        offset = await _stream_offset(agent, environment)
        since = time.monotonic()
        task, prep = await _prep_wake(agent, environment, rerun, preps, reason, view)
        exc = None
        try:
            await task
        except Exception as e:  # noqa: BLE001
            exc = e
    ws = wake_mod.settings(agent) if rerun is not None else None
    if ws is not None and await _over_now(agent, environment):
        ws = None                         # the session stayed until full time: never woken (nor at full time)
    if ws is not None:                    # the re-wake: the backend still holds the seat (and stops this driver at
        await wake_mod.after_exit(agent, environment, rerun, ws, n0=preps)   # match end + grace)
    if failed is not None:
        raise failed
