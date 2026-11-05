"""The seat-side watch of the re-wake (seat_session.py): run in the seat as the agent's user, after its harness has
exited, it blocks on the world's own `wait` (the long poll every realtime seat has: it returns at once when the world
freezes for a review due from this seat, when the match is over, or after one game second) until one of those events,
then prints one JSON line and exits. No model call is made while it waits.

    python3 wake_watch.py STATE_FILE MAX_WALL_S

STATE_FILE (JSON, kept between calls): {"since_k": the step of the last wake (or of the harness's exit), "woken":
[steps of the review windows that woke the seat], "programs": {pid: argv} seen at the last wake}.
Output: {"why": "review" | "over" | "timeout" | "turn" | "error", "seat", "phase", "step", "t_sim", "score",
"review_left_s", "review_unit" (core 0.5.32), "events": [world events after since_k, at most MAX_EVENTS], "programs": {"running": [...],
"new": [...]}, "post_match": the world's post-match request when it has one}. After the match, while the world says
its post-match step is pending (core 0.5.25: the platform draws a persistent series' video first), the watch goes on
waiting until the request opens.

Standard library and the seat's ro_client only (it is uploaded into the seat; the repository is not there).
"""
from __future__ import annotations

import json
import os
import sys
import time

MAX_EVENTS = 40
HARNESS_MARKS = ("--dangerously-bypass-approvals-and-sandbox", "--output-format=stream-json", "--eo-stub-harness",
                 "wake_watch.py")


def score_of(n: dict):
    for k in ("score",):
        if isinstance(n.get(k), dict):
            return n[k]
    ref = n.get("referee")
    if isinstance(ref, dict) and isinstance(ref.get("score"), dict):
        return ref["score"]
    return None


def programs() -> dict:
    """The seat user's processes that run something under /app/output (the agent's programs), by pid."""
    out, me = {}, os.getpid()
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == me:
            continue
        try:
            if os.stat(f"/proc/{p}").st_uid != os.getuid():
                continue
            argv = [a.decode(errors="replace") for a in open(f"/proc/{p}/cmdline", "rb").read().split(b"\0") if a]
        except OSError:
            continue
        line = " ".join(argv)
        if argv and "/app/output" in line and not any(m in line for m in HARNESS_MARKS):
            out[p] = [a[:120] for a in argv[:4]]
    return out


def main(argv) -> int:
    state_file, max_s = argv[0], float(argv[1])
    try:
        st = json.load(open(state_file))
    except (OSError, ValueError):
        st = {}
    since, woken, seen_prog = int(st.get("since_k") or 0), set(st.get("woken") or []), dict(st.get("programs") or {})
    try:
        import ro_client
        cf = ro_client.settings()
        seat = cf["seat"]
        c = ro_client.Seat(cf["sim_url"], seat, timeout=600)
        if str(c.call("spec").get("protocol", "")).startswith("eai-standard-turn"):
            print(json.dumps({"why": "turn", "seat": seat}))
            return 0
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"why": "error", "error": repr(exc)[:300]}))
        return 0
    events, keys, end = [], set(), time.monotonic() + max_s
    out = {"why": "timeout", "seat": seat}
    while time.monotonic() < end:
        try:
            r = c.call("wait", {"dt": 1.0})
        except Exception as exc:  # noqa: BLE001  (a dropped reply: once more after a pause)
            time.sleep(2)
            r = {"error": repr(exc)[:200]}
        n = r.get("now") if isinstance(r.get("now"), dict) else (r if "phase" in r else None)
        if not isinstance(n, dict):
            time.sleep(1)
            continue
        for e in n.get("events") or []:
            k = e.get("k") if isinstance(e, dict) else None
            key = json.dumps(e, sort_keys=True)
            if isinstance(k, int) and k > since and key not in keys:
                keys.add(key)
                events.append(e)
        phase, step = str(n.get("phase") or ""), n.get("step")
        ready = n.get("ready") if isinstance(n.get("ready"), dict) else {}
        out = {"why": "timeout", "seat": seat, "phase": phase, "step": step, "t_sim": n.get("t_sim"),
               "score": score_of(n)}
        if n.get("done") is True or phase in ("over", "finished"):
            pm = n.get("post_match")
            if isinstance(pm, dict) and pm.get("pending") and not pm.get("text"):
                time.sleep(2)               # core 0.5.25: the platform still draws the match's video; the post-match
                continue                    # step opens (with its text) once it is ready: wait for it
            out["why"] = "over"
            if pm:
                out["post_match"] = pm
            break
        if phase == "review" and ready.get(seat) is False:
            if step not in woken:
                out["why"] = "review"
                left = (r.get("deadlines") or {}).get("review_left_s")
                if left is None:              # the reply that saw the freeze had no deadlines (a running-phase wait
                    try:                      # returns at the unit's end): a frozen wait owed by this seat answers at
                        left = (c.call("wait", {"dt": 1.0}).get("deadlines") or {}).get("review_left_s")   # once
                    except Exception:  # noqa: BLE001
                        left = None
                out["review_left_s"] = left
                if isinstance(n.get("review_unit"), int):   # core 0.5.32: the unit this window reviews
                    out["review_unit"] = n["review_unit"]
                break
            time.sleep(2)                       # this window woke the seat already: wait for it to end
        elif phase in ("review", "prepare"):
            time.sleep(1)                       # frozen and nothing due from this seat (wait returned at once)
    now = programs()
    out["programs"] = {"running": list(now.values())[:8],
                       "new": [v for p, v in now.items() if p not in seen_prog][:8]}
    out["events"] = events[-MAX_EVENTS:]
    out["events_total"] = len(events)
    if out["why"] in ("review", "over"):
        if out["why"] == "review":
            woken.add(out.get("step"))
        st = {"since_k": out.get("step") or since, "woken": sorted(x for x in woken if x is not None),
              "programs": now}
        try:
            tmp = state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(st, f)
            os.replace(tmp, state_file)
        except OSError:
            pass
    print(json.dumps(out, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
