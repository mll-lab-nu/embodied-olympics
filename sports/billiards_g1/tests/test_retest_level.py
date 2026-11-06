"""The retest-only opponent level 21 of format eightball (sport.toml [devworld.practice_player] platform_levels; plugin.py
RETEST_LEVELS, PPOpponent): the practice player, mode strong, plays the platform's turns.

  - never offered to a seat: not in [formats.eightball] or [official] levels; a level that is neither refused;
  - a rack whose opponent breaks (the break is played at build): the practice player's whole stroke of joint rows,
    in the world's process (no platform seat, core/local.py) and in its platform seat's own process;
  - the re-test's record metrics (retest_metrics.py) on a made-up shot log.
Its turn is capped at PP_WALL_S = 20 s here (60 s in a re-test: PPOpponent.THINK_S, billiards_g1-10). Run in the sport's image:
python3 sports/billiards_g1/tests/test_retest_level.py
"""
from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("PP_WALL_S", "20")            # read when the practice player is imported (plugin: lazily)
os.environ.setdefault("PP_WORKERS", "1")

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
ROOT = SPORT_DIR.parent.parent
for p in (str(ROOT / "framework"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import platform_seat  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

SP = load_plugin(str(SPORT_DIR / "plugin.py"))
G = type(SP).build.__globals__                      # the plugin's module globals
TOML = tomllib.loads((SPORT_DIR / "sport.toml").read_text())


def _cfg(seed: int, level: int, mode: str | None):
    cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=seed, level=level)
    if mode is None:
        return replace(cfg, platform_seat={})
    os.environ["RO_PLATFORM_SEAT"] = mode
    try:
        return platform_seat.config(cfg, G["DECL"])
    finally:
        os.environ.pop("RO_PLATFORM_SEAT", None)


def _opp_breaks() -> int:
    for s in range(1, 40):
        cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=s, level=21)
        if G["breaker"](cfg) == G["OPP"]:
            return s
    raise AssertionError("no seed where the opponent breaks")


def test_not_offered_to_a_seat():
    assert TOML["devworld"]["practice_player"]["platform_levels"] == sorted(G["RETEST_LEVELS"]) == [21]
    assert 21 not in TOML["formats"]["eightball"]["levels"]
    assert 21 not in TOML["official"]["levels"]
    try:
        SP.build(_cfg(1, 5, None))
    except ValueError as e:
        assert "level must be one of" in str(e)
    else:
        raise AssertionError("level 5 was not refused")


def _check_break(m):
    g = m.g
    assert g.k >= 1 and g.shots[0]["player"] == 1, g.shots[:1]
    assert g.decisions[0]["type"] == "stroke", g.decisions[0]          # whole strokes of joint rows, as a seat's
    assert g.shots[0].get("stroke") is not None


def test_practice_player_breaks_in_process():
    m = SP.build(_cfg(_opp_breaks(), 21, None))
    _check_break(m)
    assert m.mt.pp is not None and m.mt.pp.mode == "strong"
    print("  in process: shots", m.g.k, "first", m.g.shots[0].get("foul") or m.g.shots[0].get("potted"))


def test_practice_player_breaks_in_its_platform_seat():
    m = SP.build(_cfg(_opp_breaks(), 21, "process"))
    try:
        _check_break(m)
        assert m.pseat is not None and m.pseat.worker.proc.pid != os.getpid()
    finally:
        ts = platform_seat.TurnSeats(m)
        rep = ts.report()[G["OPP"]]
        ts.close()
    assert rep["mode"] == "process" and rep["decisions"] >= 1 and not rep["failed"], rep
    print("  platform seat: shots", m.g.k, "decisions", rep["decisions"], "program_s", rep["program_s"])


def test_retest_metrics():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bg_retest_metrics", SPORT_DIR / "retest_metrics.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    sh = lambda p, **kw: {"player": p, "potted": [], "foul": None, "call": None, **kw}  # noqa: E731
    shots = [sh(1, potted=["2"]), sh(0, potted=["9"]), sh(0, potted=["10"]), sh(0, call="safety"),
             sh(1, foul="cue ball potted"), sh(0, potted=["11", "12"], foul="wrong ball first"),
             sh(1, void=True), sh(1), sh(0, foul="shot clock: the robot fell (WPA 3.14)")]
    f = M.features({"sport_fields": {"shots": shots}}, [], "A")
    assert f == {"shots": 5, "legal": 3, "falls": 1, "no_fall": False, "pots_legal": 2, "runs2": 1,
                 "safeties": 1, "safety_ok": 1}, f
    assert M.features({"sport_fields": {"shots": shots}}, [], "B")["shots"] == 3
    assert M.features({}, [], "A") == {}


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("ok  ", name)
