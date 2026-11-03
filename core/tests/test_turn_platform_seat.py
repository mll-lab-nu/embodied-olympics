"""Turn platform seats (our branch, pingyue 11-03; Chi's question 53 assumed answered yes; core/platform_seat.py
TurnSeat): a turn sport's platform side decides in a process of its own, pinned to the platform seat's CPUs, and the
world waits for its reply, so

  - the match is the one the in-process decision played (same digest), deterministic, and a replay is identical;
  - mode "inline" (RO_PLATFORM_SEAT) plays the same match in this process;
  - a match without cfg.platform_seat (a recording made before) decides in-process, as before;
  - local play reports the seat (decisions, mode, its CPUs) and closes its process; a clone decides in-process.
Run in the sim image (or any Python 3.11+ with numpy):
    python3 core/tests/test_turn_platform_seat.py
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from core import local, platform_seat  # noqa: E402
from core.episode import load_plugin, read_rows, replay  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(HERE / "fixture_turnseat" / "plugin.py")


def _sport():
    return load_plugin(PLUGIN)


def _players():
    return {"A": _sport().players()["reference"](None, "A", 1)}


def _cfg(**kw):
    return MatchConfig(sport="fixture_turnseat", format="match", seats=("A",), seed=3, level=2, **kw)


def test_turn_process_seat_is_the_inline_match_and_replays():
    data = Path(tempfile.mkdtemp(prefix="tpseat-local-"))
    r = local.play(_sport(), _cfg(), _players(), data=data, render=False, plugin=PLUGIN)
    rows = read_rows(data / "episode.jsonl")
    assert rows[0]["cfg"]["platform_seat"] == {"cpus": platform_seat.TRACK_CPUS["athlete"], "mode": "process"}
    rep = r["platform_seat"]["P"]
    assert rep["mode"] == "process" and rep["decisions"] == 4 and not rep["failed"], rep
    assert rep["cpus"], rep                                            # its CPUs, from its first reply
    old = local.play(_sport(), _cfg(platform_seat={}), _players(), data=None, render=False, plugin=PLUGIN)
    assert "platform_seat" not in old and old["digest"] == r["digest"], (old["digest"], r["digest"])
    again = local.play(_sport(), _cfg(), _players(), data=None, render=False, plugin=PLUGIN)
    assert again["digest"] == r["digest"]                               # deterministic
    rp = replay(_sport(), rows)
    assert rp["state_sha"] == r["digest"], (rp["state_sha"], r["digest"])
    os.environ["RO_PLATFORM_SEAT"] = "inline"
    try:
        inl = local.play(_sport(), _cfg(), _players(), data=None, render=False, plugin=PLUGIN)
    finally:
        os.environ.pop("RO_PLATFORM_SEAT")
    assert inl["platform_seat"]["P"]["mode"] == "inline" and inl["digest"] == r["digest"]


def test_turn_seat_runs_in_its_own_process_and_closes():
    cfg = platform_seat.config(_cfg(), {"formats": {"match": {"opponent": True}}, "platform_seat": {}})
    m = _sport().build(cfg)
    m.apply("A", {"type": "add", "v": 0.4})
    seat = m.p.seat
    assert seat is not None and m.p.pids and m.p.pids[0] != os.getpid(), m.p.pids
    c = copy.deepcopy(m)                                                # a clone decides in this process
    assert c.p.seat is None and c.state_digest() == m.state_digest()
    assert copy.deepcopy({"seat": seat})["seat"] is None                # a TurnSeat copies as None (no process)
    m.apply("A", {"type": "add", "v": 0.2})
    c.apply("A", {"type": "add", "v": 0.2})
    assert c.state_digest() == m.state_digest()
    ts = platform_seat.TurnSeats(m)
    assert ts and ts.report()["P"]["decisions"] == 2
    ts.close()
    assert seat.worker.proc.poll() is not None                         # its process ended
    assert not platform_seat.TurnSeats(_sport().build(_cfg()))          # no cfg.platform_seat: none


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
