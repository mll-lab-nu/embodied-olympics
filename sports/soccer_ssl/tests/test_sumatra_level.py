"""Level 4, TIGERs Sumatra (opponents/sumatra.py; Chi 11-01: an evaluation opponent; since Chi 11-02 the same Sumatra is also the
champion practice player, practice_player/champion.py, which shares no file with it):
the match refuses it without a platform seat or without Sumatra in the image; it is private (never in a seat, the
practice sandbox or a practice world); the bridge maps the SSL simulation protocol's RobotCommand onto the Engineer
track's commands (dribbler_speed in rpm). Sumatra itself is not needed (it is only in the eao-ssl-tigers image).
Run: python3 sports/soccer_ssl/tests/test_sumatra_level.py"""

from __future__ import annotations

import os
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT))
for d in (ROOT, os.path.dirname(SPORT), os.path.join(ROOT, "framework"), SPORT):
    if d not in sys.path:
        sys.path.insert(0, d)

from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = os.path.join(SPORT, "plugin.py")
DECL = tomllib.loads(open(os.path.join(SPORT, "sport.toml")).read())


def _cfg(level, platform_seat=None):
    return MatchConfig(sport="soccer_ssl", format="match", seats=("A",), seed=1, level=level,
                       platform_seat=platform_seat)


def test_level4_needs_a_platform_seat_and_sumatra():
    S = load_plugin(PLUGIN)
    from opponents import sumatra as SB
    for ps, why in ((None, "platform seat"), ({"cpus": 16, "mode": "process"}, "eao-ssl-tigers")):
        if ps is not None and SB.available():
            continue                                   # in the Sumatra image the second case builds a real match
        try:
            S.build(_cfg(4, ps))
        except ValueError as exc:
            assert why in str(exc), exc
        else:
            raise AssertionError(f"level 4 without {why} was accepted")


def test_level4_is_private_and_never_a_practice_opponent():
    assert "opponents" in DECL["package"]["private_official"]           # opponents/sumatra.py never leaves the world
    assert 4 not in DECL["formats"]["match"]["levels"]                    # not a level a task offers
    assert set(DECL["devworld"]["opponents"]) <= {"none", "self", "practice_player", "champion"}   # champion: the practice
    # player's variant (practice_player/champion.py, Chi 11-02), its own copy of the bridge in its own container
    S = load_plugin(PLUGIN)
    g = type(S).build.__globals__
    assert g["SUMATRA_LEVEL"] == 4 and g["SUMATRA_LEVEL"] not in g["LEVELS"]


def test_bridge_sends_robot_control_as_it_is():
    """the bridge forwards Sumatra's RobotControl unchanged (the Engineer track's act is the SSL simulation protocol):
    it parses as one RobotControl of the low level, robots off the field left out (needs protobuf; skipped without)."""
    try:
        from google.protobuf import json_format  # noqa: F401
        from opponents import sumatra as SB
        _, RC, _, _, _ = SB._pb()
    except ImportError:
        print("skip: no SSL protobuf modules in this image")
        return
    import threading
    b = SB.Bridge.__new__(SB.Bridge)
    b.lock, b.n = threading.Lock(), dict(kicks=0)
    c3 = RC.RobotCommand(id=3, kick_speed=5.0, kick_angle=0.0, dribbler_speed=3.0)
    c3.move_command.local_velocity.forward, c3.move_command.local_velocity.left = 1.5, -0.5
    c4 = RC.RobotCommand(id=4, kick_speed=0.0)
    b.cmd = {3: c3, 4: c4}
    rc = b.robot_control(lambda rid: rid == 3)
    assert [x["id"] for x in rc["robot_commands"]] == [3], rc
    assert rc["robot_commands"][0]["move_command"]["local_velocity"]["forward"] == 1.5
    assert rc["robot_commands"][0]["dribbler_speed"] == 4092.6                  # 3 m/s of bar surface (TIGERs) -> rpm
    import lowlevel_api as LL
    assert LL.is_robot_control(rc)


def test_dribbler_speed_is_tigers_surface_speed():
    """Sumatra fills the protocol's dribbler_speed (rpm) with TIGERs' firmware unit, the bar's surface speed in m/s
    (KickerDribblerCommands; dribblerSpecs defaultSpeed 3.0): the bridge converts it to our 14 mm bar's rpm."""
    from opponents import sumatra as SB
    assert round(SB.dribbler_rpm(3.0)) == 4093
    assert SB.dribbler_rpm(0.0) == 0.0 and SB.dribbler_rpm(-1.0) == 0.0
    assert round(SB.dribbler_rpm(7.875)) == 10743 and SB.dribbler_rpm(20.0) == SB.RPM_MAX   # TIGERs' max; clipped


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
