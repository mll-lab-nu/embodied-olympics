"""Core 0.5.27 (a six-car race format, decided by the owner 11-04):

  - outcome.tiebreak_order: a format's own [formats.<f>] tiebreaks_order, else the sport's [tiebreaks] order (every
    sport that declares none: unchanged; framework/task rules.format_decl gives it to the format's texts, tested in
    framework/task/tests/test_task.py);
  - the testkit's tiebreaks_declared row compares each format's tiebreak names with its own order;
  - stage 4 of a grid format ([fairness.grid]): grid_verdict judges each seat's share of the series points, never the
    grid slot (reported as information);
  - observe.camera_opts passes [observation.camera_lod] `cull` and `far_lod` to the renderer (renderers/mujoco draws
    them: renderers/test_renderers.py).
Standard library only:
    python3 core/tests/test_format_rules.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import outcome, testkit  # noqa: E402

DECL = {"sport": {"name": "fixture"}, "tiebreaks": {"order": ["pass"], "text": "the attacker wins with a pass"},
        "formats": {"duel": {"seats": ["A", "B"]},
                    "race": {"seats": ["A", "B", "C"], "tiebreaks_order": ["points", "last_race", "count_back"],
                             "tiebreaks_text": "the classification decides every place"}}}


def test_tiebreak_order_per_format():
    assert outcome.tiebreak_order(DECL, "race") == ["points", "last_race", "count_back"]
    assert outcome.tiebreak_order(DECL, "duel") == ["pass"]                  # the sport's one order: unchanged
    assert outcome.tiebreak_order(DECL, None) == ["pass"]
    assert outcome.tiebreak_order({"formats": {"x": {}}}, "x") is None


def series(points_by_seat, grid, race1, winner1):
    return {"i": 0, "grid": grid, "points": points_by_seat, "race1": race1, "winner1": winner1, "races": [grid] * 3}


def test_grid_verdict_judges_seats_not_slots():
    # the pole always wins race 1, and the lot rotates who is on pole: every seat gets the same share
    seats = ["A", "B", "C"]
    xs = []
    for i in range(30):
        grid = seats[i % 3:] + seats[:i % 3]
        r1 = {grid[0]: 25.0, grid[1]: 18.0, grid[2]: 15.0}
        xs.append(series(dict(r1), grid, r1, grid[0]))
    r = testkit.grid_verdict("race", xs, 5.0)
    assert r["ok"] and not r["warn"], r
    assert r["grid_slots_info"][0]["race1_wins"] == 30 and r["grid_slots_info"][0]["race1_share_pp"] > 5  # info only
    # seat A wins every series whatever its slot: a seat advantage, FAIL
    ys = [series({"A": 75.0, "B": 54.0, "C": 45.0}, x["grid"], x["race1"], x["winner1"]) for x in xs]
    r = testkit.grid_verdict("race", ys, 5.0)
    assert not r["ok"] and r["seats"]["A"]["advantage_pp"] > 5, r


def test_grid_decl():
    d = {"fairness": {"grid": {"formats": ["race"], "param": "grid", "series": 3}}}
    assert testkit.grid_decl(d, "race")["series"] == 3
    assert testkit.grid_decl(d, "duel") is None and testkit.grid_decl({}, "race") is None


def test_camera_opts_pass_cull_and_far_lod():
    from core import observe  # noqa: PLC0415
    lod = {"cull": True, "far_lod": {"distance_m": 25.0, "group": 4}, "msaa": 0}
    assert observe.camera_opts({"observation": {"camera_lod": lod}}) == lod
    assert observe.camera_opts({"observation": {"camera_lod": {"meshes": "lod"}}}) == {}     # not a renderer option
    assert observe.camera_opts({}) == {}


def main():
    fails = 0
    for name, fn in [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]:
        try:
            fn()
            print("ok  ", name)
        except Exception:  # noqa: BLE001
            fails += 1
            print("FAIL", name)
            traceback.print_exc()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
