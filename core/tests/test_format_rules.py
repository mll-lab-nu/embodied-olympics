"""Core 0.5.26 (racing_full race, decided by the owner 11-04):

  - outcome.tiebreak_order: a format's own [formats.<f>] tiebreaks_order, else the sport's [tiebreaks] order (every
    sport that declares none: unchanged); rules.format_decl gives the format's order to the format's texts;
  - the testkit's tiebreaks_declared row compares each format's tiebreak names with its own order;
  - stage 4 of a grid format ([fairness.grid]): grid_verdict judges each seat's share of the series points, never the
    grid slot (reported as information);
  - renderers/mujoco camera_lod `cull` draws the same pixels as without it; `far_lod` draws a body's far look (its
    geoms of the declared group) only beyond the distance, its own geoms only within it (MUJOCO_GL=osmesa).
Run in the sim image:
    docker run --rm -e MUJOCO_GL=osmesa -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_format_rules.py
"""
from __future__ import annotations

import os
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


def test_format_decl_gives_the_format_its_order():
    sys.path.insert(0, str(ROOT / "framework" / "task"))
    from framework.task.rules import format_decl  # noqa: PLC0415
    d = format_decl(DECL, "race")
    assert d["tiebreaks"]["order"] == ["points", "last_race", "count_back"]
    assert d["tiebreaks"]["text"] == "the classification decides every place"
    assert format_decl(DECL, "duel")["tiebreaks"]["order"] == ["pass"]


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


SCENE = """<mujoco><visual><global offwidth="320" offheight="240"/></visual><worldbody>
<light pos="0 0 10" dir="0 0 -1"/><geom name="floor" type="plane" size="50 50 1" rgba=".3 .3 .3 1"/>
<geom type="box" pos="5 0 .5" size=".5 .5 .5" rgba="1 0 0 1"/>
<geom type="box" pos="-5 0 .5" size=".5 .5 .5" rgba="0 1 0 1"/>
<geom type="sphere" pos="0 6 .5" size=".5" rgba="0 0 1 1"/>
<geom type="box" pos="4 1.2 .5" size=".3 .3 .3" rgba="1 1 0 1"/>
<body name="car" pos="12 2.5 .5"><geom type="box" size=".5 .5 .5" rgba="1 0 1 1" group="2"/>
<geom type="sphere" size=".6" rgba="0 1 1 1" group="4"/></body>
</worldbody></mujoco>"""


def _render(opts, cam):
    from renderers.base import Scene  # noqa: PLC0415
    from renderers.mujoco import MujocoRenderer  # noqa: PLC0415
    r = MujocoRenderer(Scene(xml=SCENE), **opts)
    try:
        return r.render({}, [cam])[0], r
    finally:
        r.close()


def test_renderer_cull_is_pixel_identical_and_far_lod_switches():
    try:
        import mujoco  # noqa: F401,PLC0415
    except ImportError:
        print("skip: no mujoco here (run in the sim image)")
        return
    import numpy as np  # noqa: PLC0415
    from renderers.base import CameraDef  # noqa: PLC0415
    for look in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0.7, 0.7, -0.1]):
        cam = CameraDef(name="c", pos=[0, 0, 1], lookat=list(np.add([0, 0, 1], look)), up=[0, 0, 1], fovy_deg=60,
                        width=160, height=120)
        a, _ = _render({}, cam)
        b, r = _render({"cull": True}, cam)
        assert np.array_equal(a, b), look
        assert int((r.m.geom_group == r.HIDDEN).sum()) == 0          # restored after the job
    far = CameraDef(name="c", pos=[0, 0, 1], lookat=[1, 0, 1], up=[0, 0, 1], fovy_deg=60, width=160, height=120)
    near = CameraDef(name="c", pos=[9, 0, 1], lookat=[10, 0, 1], up=[0, 0, 1], fovy_deg=60, width=160, height=120)
    lod = {"far_lod": {"distance_m": 8.0, "group": 4}}
    for cam, want in ((far, "far"), (near, "near")):
        img, _ = _render(lod, cam)
        plain, _ = _render({}, cam)
        cyan = int(((img[..., 0] < 40) & (img[..., 1] > 150) & (img[..., 2] > 150)).sum())
        if want == "far":                                            # 12 m away: the far look (cyan sphere)
            assert cyan > 0 and not np.array_equal(img, plain)
        else:                                                        # 3 m away: its own look, as without far_lod
            assert cyan == 0 and np.array_equal(img, plain)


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
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    sys.exit(main())
