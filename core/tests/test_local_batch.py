"""Core 0.5.26: in-process play (core/local.py) takes a player's act batch as the live service does, and a realtime
player's own cadence (`local_every_s`), on the synthetic realtime fixture (core/tests/fixture: two entities per seat).

    python3 core/tests/test_local_batch.py          (repository root)

A seat with several entities that must each be commanded every step (a coach seat whose robots walk on the program's
own walker) needs both: one batch {"acts": [...]} per call (core/acts.py batch_of; each act names its entity, one act
per entity, an act the layer refuses refused alone: core 0.5.18) and a call every step. Without local_every_s and with
single acts, local play is what it was (test_actionqueue.py compares it with the legacy loop)."""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import local  # noqa: E402
from core.episode import load_plugin, read_rows  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixture"


def plugin_path() -> str:
    d = Path(tempfile.mkdtemp(prefix="lb-fixture-"))
    for f in ("plugin.py", "sport.toml"):
        shutil.copy(FIXTURE / f, d / f)
    return str(d / "plugin.py")


class Batch:
    """At its first call: one batch for both entities (and later nothing); `bad`: one act out of range, `twice`: an
    entity named twice."""

    def __init__(self, bad=False, twice=False):
        self.bad, self.twice, self.calls = bad, twice, []

    def act(self, view):
        self.calls.append(view["state"]["step"])
        if len(self.calls) > 1:
            return None
        e1 = {"type": "move", "v": 5.0 if self.bad else -0.25, "entity": "e0" if self.twice else "e1"}
        return {"acts": [{"type": "move", "v": 0.5, "entity": "e0"}, e1]}


class Counter:
    """Counts its calls (the steps it was called at); acts never."""

    def __init__(self, every_s=None):
        self.calls = []
        if every_s is not None:
            self.local_every_s = every_s

    def act(self, view):
        self.calls.append(view["state"]["step"])
        return None


def play(players, every=5, data=None):
    p = plugin_path()
    sport = load_plugin(p)
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=3, slowdown=1.0)
    return local.play(sport, cfg, players, data=data, render=False, plugin=p, every=every)


def test_a_batch_takes_effect_at_one_boundary():
    data = Path(tempfile.mkdtemp(prefix="lb-play-"))
    a = Batch()
    res = play({"A": a, "B": Counter()}, every=1, data=data)
    rows = [r for r in read_rows(data / "episode.jsonl") if r.get("ev") == "cmd" and r.get("seat") == "A"]
    assert [r["k"] for r in rows] == [0, 0] and {r["cmd"]["entity"] for r in rows} == {"e0", "e1"}, rows
    assert res["rejected"] == {} and res["k"] == 90, res
    # both velocities from step 0: e0 + e1 over 90 steps (the score is the sum of a side's positions)
    assert abs(res["scores"]["A"] - (0.5 - 0.25) * 90) < 1e-6, res["scores"]


def test_a_batch_act_the_layer_refuses_is_refused_alone():
    a = Batch(bad=True)
    res = play({"A": a, "B": Counter()}, every=1)
    assert res["rejected"] == {"A": 1} and abs(res["scores"]["A"] - 0.5 * 90) < 1e-6, res


def test_a_batch_naming_an_entity_twice_is_refused_whole():
    a = Batch(twice=True)
    res = play({"A": a, "B": Counter()}, every=1)
    assert res["rejected"] == {"A": 1} and res["scores"]["A"] == 0.0, res


def test_a_player_keeps_its_own_cadence():
    fast, slow = Counter(every_s=0.02), Counter()  # the fixture's step is 0.01 s: every 2 steps; the caller's 5
    play({"A": fast, "B": slow}, every=5)
    assert fast.calls[:6] == [0, 2, 4, 6, 8, 10] and slow.calls[:4] == [0, 5, 10, 15], (fast.calls[:6], slow.calls[:4])
    assert local.cadence(Counter(every_s=0.001), 5, 0.01) == 1 and local.cadence(Counter(), 7, 0.01) == 7


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for name, f in tests:
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
