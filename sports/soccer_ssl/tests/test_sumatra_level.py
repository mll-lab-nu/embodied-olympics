"""Level 4, TIGERs Sumatra (opponents/sumatra.py; Chi 11-01: a held-out evaluation opponent, never a practice player):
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
    assert set(DECL["devworld"]["opponents"]) <= {"none", "self", "practice_player"}
    S = load_plugin(PLUGIN)
    g = type(S).build.__globals__
    assert g["SUMATRA_LEVEL"] == 4 and g["SUMATRA_LEVEL"] not in g["LEVELS"]


class _Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def HasField(self, k):  # noqa: N802 (the protobuf API)
        return self.__dict__.get(k) is not None


class _Move(_Msg):
    def WhichOneof(self, _):  # noqa: N802
        return "local_velocity" if self.__dict__.get("local_velocity") is not None else None


def _bridge_with(cmds):
    from opponents import sumatra as SB
    b = SB.Bridge.__new__(SB.Bridge)            # no sockets: only the mapping
    import threading
    b.lock, b.cmd, b.sent_kick, b.sent_drib = threading.Lock(), dict(cmds), {}, {}
    b.n = dict(unknown_move=0, kicks=0)
    return b


def test_bridge_maps_robot_commands():
    mv = _Move(local_velocity=_Msg(forward=4.0, left=-0.5, angular=1.0))
    b = _bridge_with({3: _Msg(id=3, move_command=mv, kick_speed=5.0, kick_angle=0.0, dribbler_speed=9000.0),
                      4: _Msg(id=4, move_command=None, kick_speed=4.0, kick_angle=45.0, dribbler_speed=None)})
    out = b.commands(lambda rid: True)
    vel = [c for c in out if c["type"] == "vel"]
    assert vel == [{"type": "vel", "entity": "3", "vx": 3.0, "vy": -0.5, "omega": 1.0, "hold_s": 0.1}], vel
    kicks = {c["entity"]: c for c in out if c["type"] == "kick"}
    assert kicks["3"]["mode"] == "flat" and kicks["3"]["speed"] == 5.0
    assert kicks["4"]["mode"] == "chip" and kicks["4"]["speed"] == 4.0
    drib = [c for c in out if c["type"] == "dribble"]
    assert drib == [{"type": "dribble", "entity": "3", "rpm": 9000.0}], drib     # rpm, the protocol's unit
    assert b.commands(lambda rid: True) and not [c for c in b.commands(lambda rid: True) if c["type"] == "dribble"]
    b.cmd[3] = _Msg(id=3, move_command=mv, kick_speed=0.0, kick_angle=0.0, dribbler_speed=9000.0)
    again = b.commands(lambda rid: rid == 3)
    assert {"type": "kick", "entity": "3", "speed": 0.0} in again                  # disarmed after an armed kick
    assert not [c for c in again if c["entity"] == "4"]                             # robot 4 off the field


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
