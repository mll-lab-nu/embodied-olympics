"""Entry point of a generated task's sim service: python3 -m core.serve (cwd = the directory holding core/).

Configuration (core 0.4.0): core/taskspec.py, the one reader of the task and the environment. The match configuration
comes from the TaskSpec (taskspec.json; the allowed environment overrides RO_SPORT, RO_FORMAT, RO_SEATS, RO_SIDES,
RO_LEVEL, RCB_ACTION_LEVEL, RCB_PLAY, RO_PARAMS, RO_RENDERER, RO_SLOWDOWN are recorded when they differ from the file)
and the Run's binding (taskspec.fixture: RO_SEED, RO_SEED_SALT, RO_FIRST, the player modes, the opponent codes); the
deployment from RO_PLUGIN, RCB_DATA, SEAT_HOSTS, RCB_PORT. The runner's own names (DUEL_SEED, FIRST_PLAYER, ...) are
mapped onto these by the task's compose file.
"""
from __future__ import annotations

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


def main():
    plugin = os.path.abspath(taskspec.setting("RO_PLUGIN"))
    sport = load_plugin(plugin)
    ts = taskspec.load()
    cfg = config_from_env(ts, sport.protocol)
    if cfg.action_level not in ("high", "low") or cfg.play not in ("program", "direct"):
        raise ValueError("RCB_ACTION_LEVEL must be high or low, RCB_PLAY program or direct")
    data = Path(taskspec.setting("RCB_DATA"))
    svc = (RealtimeService if sport.protocol == "realtime" else TurnService)(sport, plugin, cfg, data, ts=ts)
    hosts = taskspec.pairs(taskspec.setting("SEAT_HOSTS"))
    signal.signal(signal.SIGUSR1, lambda *a: threading.Thread(target=svc.collect, daemon=True).start())
    svc.write_final()
    (data / "server.pid").write_text(str(os.getpid()))
    threading.Thread(target=svc.loop, daemon=True).start()
    print(f"{sport.name} {cfg.format} service ready ({svc.protocol_id})", flush=True)
    make_server(svc, cfg.seats, hosts, int(taskspec.setting("RCB_PORT"))).serve_forever()


if __name__ == "__main__":
    main()
