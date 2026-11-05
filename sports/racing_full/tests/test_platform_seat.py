"""The scripted defender as a platform seat (racing-full-4; core 0.5.6, core/platform_seat.py; framework v0.1 rule 1.4):
in format passing the defender's program (plugin.DefenderSeat = world.Defender) runs in a process of its own and its
commands come back through the core's act path. Without a wall clock (core/local.py) every reply is received at its
observation's step, so the match is the in-world decision's match: the same defender commands at the same steps and
the same state. The episode records the commands as rows of side "opponent" and replays without the program; the
defender sees your car L steps late (the camera latency) and its own car now.
Run: python3 sports/racing_full/tests/test_platform_seat.py"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT))
for d in (ROOT, SPORT):
    if d not in sys.path:
        sys.path.insert(0, d)

from core import local  # noqa: E402
from core.episode import load_plugin, read_rows, replay  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = os.path.join(SPORT, "plugin.py")
STEPS = 1500


def _play(seat_mode: bool, data=None, seed=2, level=2):
    S = load_plugin(PLUGIN)
    W = type(S).build.__globals__["WD"]
    log = []
    orig = W.World.set_command

    def sc(self, cmd, seat="A"):
        if seat == "B":
            log.append([self.k, json.loads(json.dumps(cmd, default=float))])
        return orig(self, cmd, seat)
    W.World.set_command = sc
    orig_step = W.World.step

    def st(self):                                   # the in-world decision writes commands['B'] directly
        before = dict(self.commands.get("B") or {})
        out = orig_step(self)
        if not seat_mode and self.passing and self.commands.get("B") != before:
            log.append([self.k - 1, dict(self.commands["B"])])
        return out
    W.World.step = st
    try:
        cfg = MatchConfig(sport="racing_full", format="passing", seats=("A",), seed=seed, first="A", level=level,
                          action_level="low", **({} if seat_mode else {"platform_seat": {}}))
        r = local.play(S, cfg, local.make_players(S, cfg, {"A": "reference"}, plugin=PLUGIN), data=data,
                       render=False, plugin=PLUGIN, max_steps=STEPS)
    finally:
        W.World.set_command, W.World.step = orig, orig_step
    return r, log, S


def test_defender_seat_is_the_in_world_match_and_replays():
    data = Path(tempfile.mkdtemp(prefix="rf-pseat-"))
    seat, log_seat, S = _play(True, data)
    old, log_old, _ = _play(False)
    assert seat["platform_seat"]["opponent"]["mode"] == "process", seat.get("platform_seat")
    rep = seat["platform_seat"]["opponent"]
    assert rep["replies"] == rep["observations"] > 1000 and rep["dropped_replies"] == 0, rep
    assert rep["receipt_steps"]["max"] == 0, rep                            # no clock: received at its own step
    assert log_seat and len(log_seat) > 1000, len(log_seat)
    assert seat["digest"] == old["digest"] and seat["k"] == old["k"], (seat["digest"], old["digest"])
    rows = read_rows(data / "episode.jsonl")
    assert rows[0]["cfg"]["platform_seat"]["mode"] == "process"             # recorded: a replay builds the same match
    assert any(x["ev"] == "cmd" and x["seat"] == "opponent" for x in rows)
    rp = replay(load_plugin(PLUGIN), rows)
    assert rp["state_sha"] == seat["digest"], (rp["state_sha"], seat["digest"])


def test_defender_sees_your_car_late():
    S = load_plugin(PLUGIN)
    W = type(S).build.__globals__["WD"]
    cfg = MatchConfig(sport="racing_full", format="passing", seats=("A",), seed=1, first="A", level=1,
                      action_level="low", platform_seat={"cpus": 8, "mode": "inline"},
                      timing={"layer_delay_steps": 0, "camera_latency_steps": 2, "state_latency_steps": 0})
    m = S.build(cfg)
    assert m.platform_seats() == ["opponent"] and m.w.view_lag == 2
    seen = []
    for k in range(40):
        m.apply("A", {"type": "drive", "throttle": 0.6, "brake": 0.0, "steer": 0.0, "gear": 1})
        o = m.platform_observe("opponent", m.k)
        seen.append((m.k, o["view"]["att"]["k"] if o["view"]["att"] else None, o["info_steps"]))
        m.step()
    assert seen[0][1] is None and seen[1][1] is None                     # nothing L steps back yet
    assert all(a == k - 2 for k, a, _ in seen[2:]), seen[:5]
    assert all(i["state"] == k for k, _, i in seen)
    m2 = S.build(MatchConfig(sport="racing_full", format="time_trial", seats=("A",), seed=1, first="A",
                             action_level="low", platform_seat={"cpus": 8, "mode": "inline"}))
    assert m2.platform_seats() == []                                       # no defender in a time trial
    assert W.PACE == {1: 0.80, 2: 0.88, 3: 0.94, 4: 0.96}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
