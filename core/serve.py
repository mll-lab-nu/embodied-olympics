"""Entry point of a generated task's sim service: python3 -m core.serve (cwd = the directory holding core/).

Configuration (core 0.4.0): core/taskspec.py, the one reader of the task and the environment. The match configuration
comes from the TaskSpec (taskspec.json; the allowed environment overrides RO_SPORT, RO_FORMAT, RO_SEATS, RO_SIDES,
RO_LEVEL, RCB_ACTION_LEVEL, RCB_PLAY, RO_PARAMS, RO_RENDERER, RO_SLOWDOWN are recorded when they differ from the file)
and the Run's binding (taskspec.fixture: RO_SEED, RO_SEED_SALT, RO_FIRST, the player modes, the opponent codes); the
deployment from RO_PLUGIN, RCB_DATA, SEAT_HOSTS, RCB_PORT. The runner's own names (DUEL_SEED, FIRST_PLAYER, ...) are
mapped onto these by the task's compose file.
"""
from __future__ import annotations

import json
import os
import signal
import threading
from pathlib import Path

from . import taskspec
from .episode import load_plugin
from .http import make_server
from .realtime import RealtimeService
from .sport import MatchConfig
from .turn import TurnService


def config_from_env(ts=None, protocol: str | None = None) -> MatchConfig:
    """The match configuration (kept for its callers): taskspec.match_config of the task's TaskSpec and the Run's
    binding, the one path (core 0.4.0)."""
    ts = ts if ts is not None else taskspec.load()
    m = ts.match
    return taskspec.match_config(ts, taskspec.fixture(tuple(m.get("seats") or ("A", "B"))), protocol)


_events_read = [0]


def session_events(data: Path) -> list | None:
    """The Backend's session events since the last signal: JSON lines {"seat", "event": "harness_exit", "code"?,
    "at"?} appended to RO_SESSION_EVENTS (default <data>/session_events.jsonl); None when there are none (Harbor's
    collect: every session has ended)."""
    path = Path(taskspec.setting("RO_SESSION_EVENTS") or data / "session_events.jsonl")
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    new, _events_read[0] = lines[_events_read[0]:], len(lines)
    out = []
    for x in new:
        try:
            e = json.loads(x)
        except ValueError:
            continue
        if isinstance(e, dict) and e.get("seat"):
            out.append(e)
    return out or None


def abort_request(data: Path) -> dict:
    """Why the platform stops the match (SIGUSR2): {"reason", "where"} from RO_ABORT_FILE (default <data>/abort.json),
    else a plain stop."""
    path = Path(taskspec.setting("RO_ABORT_FILE") or data / "abort.json")
    try:
        d = json.loads(path.read_text())
        return {"reason": str(d.get("reason") or "aborted"), "where": d.get("where")}
    except (OSError, ValueError, AttributeError):
        return {"reason": "aborted", "where": "platform"}


def main():
    plugin = os.path.abspath(taskspec.setting("RO_PLUGIN"))
    from .workers import leave_platform_cpus, pin_host_threads
    world_cpus = leave_platform_cpus()              # core 0.5.6: before any thread or process (a platform seat's CPUs)
    # X1RT 11-02: and, with the world thread on its own CPU (RO_WORLD_CPU), every other thread of this process on the
    # host CPUs (core 0.5.5's pin_host_threads, never called here before: the HTTP handlers, the frame threads and the
    # reporter ran on the world's CPU and on the drawing processes' CPUs, where a thread holding the GIL waited for a
    # CPU while the world thread waited for the GIL)
    pin_host_threads()
    sport = load_plugin(plugin)
    ts = taskspec.load()
    cfg = config_from_env(ts, sport.protocol)
    if cfg.action_level not in ("high", "low") or cfg.play not in ("program", "direct"):
        raise ValueError("RCB_ACTION_LEVEL must be high or low, RCB_PLAY program or direct")
    data = Path(taskspec.setting("RCB_DATA"))
    svc = (RealtimeService if sport.protocol == "realtime" else TurnService)(sport, plugin, cfg, data, ts=ts)
    svc.world_cpus = world_cpus
    hosts = taskspec.pairs(taskspec.setting("SEAT_HOSTS"))
    # SIGUSR1: harness sessions ended (an event only, core 0.4.0; the Backend's per-seat lines in RO_SESSION_EVENTS,
    # else every session); SIGUSR2: the platform ends the match (a platform fault; RO_ABORT_FILE may name why)
    signal.signal(signal.SIGUSR1, lambda *a: threading.Thread(target=lambda: svc.collect(session_events(data)),
                                                              daemon=True).start())
    signal.signal(signal.SIGUSR2, lambda *a: threading.Thread(target=lambda: svc.abort(**abort_request(data)),
                                                              daemon=True).start())
    svc.write_final()
    (data / "server.pid").write_text(str(os.getpid()))
    threading.Thread(target=svc.loop, daemon=True).start()
    print(f"{sport.name} {cfg.format} service ready ({svc.protocol_id})", flush=True)
    make_server(svc, cfg.seats, hosts, int(taskspec.setting("RCB_PORT"))).serve_forever()


if __name__ == "__main__":
    main()
