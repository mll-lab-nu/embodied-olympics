"""The training-ground drill `trial` (drill.py): the circuit set is what drill_trial.json says (seed space, verified
rounds), the drill event flies the fixed circuit for 2 rounds with the scatter only in the wind, the scene shows the
drill circuit, and the match is unchanged when no drill is selected. Runs in the sport's simulator image:
PYTHONPATH=<repo> python3 sports/drone/tests/test_drill.py (or pytest)."""
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

S = load_plugin(str(HERE.parent / "plugin.py"))
import drill  # noqa: E402
import race as R  # noqa: E402


def cfg(seed, level=2):
    return MatchConfig(sport="drone", format="racing", seats=("A",), seed=seed, first="A", action_level="low",
                       level=level)


def test_circuit_set():
    d = drill.load_set()
    lo, hi = d["seed_space"]
    assert d["matches"] == list(range(drill.CIRCUITS)) and d["rounds"] == drill.ROUNDS == 2
    for lv in ("1", "2", "3"):
        rows = d["levels"][lv]
        assert len(rows) == drill.CIRCUITS and [r["case"] for r in rows] == list(range(drill.CIRCUITS))
        for r in rows:
            assert lo <= r["seed"] <= hi and r["seed"] >= 2_000_000_000          # not official / hidden / practice
            assert [v["finished"] for v in r["verified"]] == [True, True]
            assert len(R.course(r["seed"], int(lv))) == r["gates"]


def _drill_match(seed, case, level=2):
    os.environ["RCB_DRILL"], os.environ["RCB_DRILL_CASE"] = "trial", str(case)
    try:
        c = cfg(seed, level)
        return S.build(c), S.scene(c)
    finally:
        os.environ.pop("RCB_DRILL"), os.environ.pop("RCB_DRILL_CASE")


def test_drill_event_circuit_rounds_scatter():
    m, scene = _drill_match(5, 3)
    want = drill.load_set()["levels"]["2"][3]["seed"]
    assert m.ev.seed == want and m.ev.rounds == 2
    gates = R.course(want, 2)
    assert scene.xml == R.camera_lite(R.scene_xml(gates, R.panels_for(gates, want, 2), R.shutters_for(gates, want, 2, 1),
                                                  drone=False, dressed=True))
    m2, _ = _drill_match(6, 3)
    a, b = m.ev.heat.races["A"], m2.ev.heat.races["A"]
    assert [s.phase for s in a.shutters] == [s.phase for s in b.shutters]       # the scenario: fixed
    assert not np.allclose(a.wind_phase, b.wind_phase)                          # the scatter: the seed's
    n = 0
    while not m.ev.over:                                                        # idle: both rounds end, then over
        if m.review:
            m.resume()
        m.step()
        n += 1
    rows = m.final_fields()["drill"]["rows"]
    assert [r["round"] for r in rows] == [1, 2] and all(r["circuit_seed"] == want for r in rows)
    assert S.spec(cfg(5), "A", m)["event_format"]["rounds"] == 2


def test_no_drill_is_the_match():
    m = S.build(cfg(1))
    assert m.ev.seed == 1 and not hasattr(m.ev, "rounds") and "drill" not in m.final_fields()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
