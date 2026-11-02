"""The scripted team as a player seat (core 0.5.6, core/platform_seat.py; SCRIPTSEAT, Chi 10-31): in format match the
scripted yellow team's program (plugin.ScriptedSeat) runs in a process of its own and its commands come back through
the core's act path. Without a wall clock (core/local.py) every reply is received at its observation's step, so the
match is the in-world decision's match: the same yellow commands at the same steps and the same state. The episode
records the commands as rows of side "opponent" and replays without the program.
Run: python3 sports/soccer_ssl/tests/test_platform_seat.py"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT))
for d in (ROOT, os.path.dirname(SPORT), os.path.join(ROOT, "framework"), SPORT):   # the repo, or the simulator
    if d not in sys.path:
        sys.path.insert(0, d)
if os.path.isdir(os.path.join(ROOT, "framework", "skilleval")):    # the repo: the platform seat's process needs it too
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [os.path.join(ROOT, "framework"),
                                                             os.environ.get("PYTHONPATH")]))

from core import local  # noqa: E402
from core.episode import load_plugin, read_rows, replay  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = os.path.join(SPORT, "plugin.py")
STEPS = 1500


def _play(seat_mode: bool, data=None):
    S = load_plugin(PLUGIN)
    g = type(S).build.__globals__
    log = []
    orig = g["SSLMatch"].execute

    def ex(self, team, cmd):
        if team == "yellow":
            log.append([self.w.k, json.loads(json.dumps(cmd, default=float))])
        return orig(self, team, cmd)
    g["SSLMatch"].execute = ex
    try:
        cfg = MatchConfig(sport="soccer_ssl", format="match", seats=("A",), seed=5, first="A", level=2,
                          **({} if seat_mode else {"platform_seat": {}}))
        r = local.play(S, cfg, local.make_players(S, cfg, {"A": "reference"}, plugin=PLUGIN), data=data,
                       render=False, plugin=PLUGIN, max_steps=STEPS)
    finally:
        g["SSLMatch"].execute = orig
    return r, log, S


def test_seat_is_the_in_world_match_and_replays():
    data = Path(tempfile.mkdtemp(prefix="ssl-pseat-"))
    seat, log_seat, S = _play(True, data)
    old, log_old, _ = _play(False)
    assert seat["platform_seat"]["opponent"]["mode"] == "process", seat.get("platform_seat")
    assert log_seat and log_seat == log_old, "the scripted team's commands differ"
    assert seat["digest"] == old["digest"] and seat["k"] == old["k"] == STEPS
    rows = read_rows(data / "episode.jsonl")
    # the sport's measured size (sport.toml [platform_seat] cpus, PLATSEAT 11-01: 2 for L1-L3), not the track's 16
    import tomllib
    decl = tomllib.loads(Path(SPORT, "sport.toml").read_text())
    assert rows[0]["cfg"]["platform_seat"]["cpus"] == decl["platform_seat"]["cpus"] == 2
    assert any(x["ev"] == "cmd" and x["seat"] == "opponent" for x in rows)
    rp = replay(load_plugin(PLUGIN), rows)
    assert rp["state_sha"] == seat["digest"], (rp["state_sha"], seat["digest"])


if __name__ == "__main__":
    test_seat_is_the_in_world_match_and_replays()
    print("ok   test_seat_is_the_in_world_match_and_replays")
