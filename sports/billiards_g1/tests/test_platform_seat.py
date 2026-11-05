"""The scripted opponent as a turn platform seat (our branch; core/platform_seat.py TurnSeat, Chi's question 53 assumed
answered yes): in its own process it decides what it decides in the world's process.

  - a rack whose opponent breaks (and runs while it pots, at build): the same state in process mode, inline mode and
    without a platform seat (a recording made before), levels 1 (looks and detector) and 4 (the BOSS: trial strokes);
  - the seat's process is not the world's, it reports its decisions, and it ends when closed;
  - a copy of the match (a clone) holds no process and decides here: the same state.
Run in the sport's image: python3 sports/billiards_g1/tests/test_platform_seat.py
"""
from __future__ import annotations

import copy
import os
import sys
import traceback
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT_DIR = HERE.parent
ROOT = SPORT_DIR.parent.parent
for p in (str(ROOT / "framework"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import platform_seat  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(SPORT_DIR / "plugin.py")
SP = load_plugin(PLUGIN)
PG = type("PluginGlobals", (), type(SP).build.__globals__)       # the plugin's module globals (DECL, OPP, breaker)


def _cfg(seed: int, level: int, mode: str | None):
    cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=seed, level=level)
    if mode is None:
        return replace(cfg, platform_seat={})                       # no platform seat: decides in-process
    os.environ["RO_PLATFORM_SEAT"] = mode
    try:
        return platform_seat.config(cfg, PG.DECL)
    finally:
        os.environ.pop("RO_PLATFORM_SEAT", None)


def _opp_breaks(level: int) -> int:
    for s in range(1, 40):
        if PG.__dict__["breaker"](MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=s, level=level)) == PG.OPP:
            return s
    raise AssertionError("no seed where the opponent breaks")


def _close(m):
    ts = platform_seat.TurnSeats(m)
    rep = ts.report()
    ts.close()
    return rep


def test_seat_decides_as_in_process():
    for level in (1, 4):
        s = _opp_breaks(level)
        ms = {mode: SP.build(_cfg(s, level, mode)) for mode in ("process", "inline", None)}
        dig = {mode: m.state_digest() for mode, m in ms.items()}
        assert len(set(dig.values())) == 1, (level, s, dig)
        assert ms["process"].g.k >= 1, "the opponent broke"
        rep = _close(ms["process"])[PG.OPP]
        assert rep["mode"] == "process" and rep["decisions"] >= 1 and not rep["failed"], rep
        assert _close(ms["inline"])[PG.OPP]["mode"] == "inline"
        assert not platform_seat.TurnSeats(ms[None])
        print("  level", level, "seed", s, "shots", ms["process"].g.k, "decisions", rep["decisions"],
              "program_s", rep["program_s"])


def test_seat_process_and_copy():
    s = _opp_breaks(1)
    m = SP.build(_cfg(s, 1, "process"))
    seat = m.pseat
    assert seat is not None and seat.worker.proc.pid != os.getpid()
    c = copy.deepcopy(m)                                             # a clone decides in this process
    assert c.pseat is None and c.mt.seat is None and c.state_digest() == m.state_digest()
    _close(m)
    assert seat.worker.proc.poll() is not None                       # its process ended


def main():
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("ok  ", name)
            except Exception:  # noqa: BLE001
                bad += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
