"""soccer_ssl's practice player (Chi 11-03: TIGERs Sumatra is the default and only one; sport.toml
[devworld.practice_player], practice_player/champion.py: Sumatra behind its own bridge; 11-02 to 11-03 the variant
"champion" of the scripted coach): the opponent "practice_player" builds the duel's world with
Sumatra on the other team at the Engineer level; the champion imports no official module and shares no file with the
held-out level 4 (opponents/sumatra.py); in the eai-olympiad-ssl-sumatra image a practice world against it plays (its
RobotControl acts pass the action layer, none refused, no fault), it runs no faster than real time, and closing the
world stops its JVM. Without Sumatra in the image the world is refused with the reason (409).

Run: python3 sports/soccer_ssl/tests/test_champion.py [name ...]   (the sport's image; the full check in eai-olympiad-ssl-sumatra)"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import time
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT_DIR))
for d in (ROOT, os.path.join(ROOT, "framework"), SPORT_DIR, os.path.join(SPORT_DIR, "practice_player")):
    if d not in sys.path:
        sys.path.insert(0, d)
if os.path.isdir(os.path.join(ROOT, "framework", "skilleval")):
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [os.path.join(ROOT, "framework")] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])

from core.sport import MatchConfig, Refused  # noqa: E402

PLUGIN = os.path.join(SPORT_DIR, "plugin.py")
DECL = tomllib.loads(open(os.path.join(SPORT_DIR, "sport.toml")).read())
CHAMP = os.path.join(SPORT_DIR, "practice_player", "champion.py")


def _cfg(fmt="match", seats=("A",), level=2, action_level="high"):
    return MatchConfig(sport="soccer_ssl", format=fmt, seats=seats, seed=3, action_level=action_level, level=level)


def test_declared_as_the_practice_player():
    pp = DECL["devworld"]["practice_player"]
    assert pp["player"] == "champion:Champion" and pp["level"] == "low" and pp["every"] == 2, pp
    assert pp["official"] is False and "variants" not in pp, pp            # the only practice player (Chi 11-03)
    assert pp["resources"]["cpuset"] == "seat" and pp["resources"]["cpus"] <= 8, pp["resources"]
    assert "Sumatra" in pp["describe"] and "black box" in pp["describe"] and "vCPU" in pp["describe"], pp["describe"]
    assert DECL["devworld"]["opponents"] == ["none", "self", "practice_player"], DECL["devworld"]["opponents"]
    for f, opp in DECL["devworld"]["opponents_by_format"].items():
        assert "practice_player" in opp and "champion" not in opp and not any(str(x).startswith("L") for x in opp), \
            (f, opp)


def test_practice_config_practice_player():
    from core.episode import load_plugin
    sp = load_plugin(PLUGIN)
    c = sp.practice_config(_cfg(), "A", "practice_player", 4, None)
    assert c.format == "duel" and c.seats == ("A", "B") and c.level is None, c
    assert c.params["practice_opponent"] == "practice_player" and sp.practice_seats(c, "A") == ("A",)
    try:
        sp.practice_config(_cfg(), "A", "champion", 4, None)
        raise AssertionError("the former variant name champion was accepted")
    except Refused:
        pass


def test_imports_no_official_module_and_shares_no_file():
    tree = ast.parse(open(CHAMP).read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert not mods & {"opponents", "sumatra", "builtin_players", "grade", "plugin", "sim"}, mods
    h = hashlib.sha256(open(CHAMP, "rb").read()).hexdigest()
    for root, _, files in os.walk(os.path.join(SPORT_DIR, "opponents")):
        for f in files:
            if f.endswith(".py"):
                assert hashlib.sha256(open(os.path.join(root, f), "rb").read()).hexdigest() != h


def _world(opponent="practice_player"):
    from core import practice, taskspec
    os.environ["PRACTICE_PLAYER_LOCAL"] = "champion:Champion"
    taskspec.reset()
    return practice.PracticeWorld(PLUGIN, _cfg(), "A", opponent, 2, first="opponent")


def test_refused_without_sumatra_else_plays():
    import champion
    from core import taskspec
    try:
        if not champion.available():
            try:
                _world()
                raise AssertionError("a champion world without Sumatra in the image was accepted")
            except Refused as exc:
                assert exc.code == 409 and "eai-olympiad-ssl-sumatra" in str(exc), exc
            print("skip (no Sumatra in this image): refused with the reason, as it should be")
            return
        w = _world()
        assert w.pp_seats == ("B",) and w.pp_name == "practice_player"
        ch = w.pp.players[(w.pp_world, "B")]
        t0 = time.monotonic()
        r = None
        for _ in range(6):                     # 3 s of game time
            r = w.step({"acts": [], "n": 50})
        wall = time.monotonic() - t0
        pp = r["practice_player"]
        assert pp["acts"] >= 100 and pp["refused"] == 0 and pp["faults"] == 0, pp      # every 2 steps: 150
        assert wall >= 2.7, wall                                                         # paced: no faster than real time
        st = ch.stats()
        assert st["robot_control"] > 0 and st["packets"] > 0, st
        pid = ch.proc.pid
        w.close()
        assert ch.closed and ch.proc.poll() is not None, pid                           # its JVM is gone
        w1 = _world()                           # one Sumatra at a time per container (PRACTICE_CHAMPION_MAX = 1)
        try:
            _world()
            raise AssertionError("a second champion world while one is open")
        except Refused as exc:
            assert exc.code == 409 and "at a time" in str(exc), exc
        w1.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def main(argv=None):
    names = (argv if argv is not None else sys.argv[1:]) or [k for k in globals() if k.startswith("test_")]
    bad = 0
    for n in names:
        try:
            globals()[n]()
            print("ok", n)
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAIL", n)
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
