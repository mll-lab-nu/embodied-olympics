"""The base path is one parameter (field.BASE): every position derived from it moves with it. The bases
(field.base_xy), the default stations (field.default_stations), /spec bases and the built-in players' base path
(builtin_players.base_path, from /spec), and the seat's robot_sim first baseman's place (from field.py)."""
import importlib
import math
import sys
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))
HIGH = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
sys.path.insert(0, str(HERE / "seat" / "lib"))

import builtin_players as BP  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
import field as F  # noqa: E402
import match as M  # noqa: E402
import robot_sim as RS  # noqa: E402


def positions() -> dict:
    """Every position derived from the base path at the current field.BASE (robot_sim reloaded: its places are
    module constants)."""
    importlib.reload(RS)
    spec = SPORT.spec(HIGH, "A", None)
    ref = BP.Reference(spec, "A")
    return {"bases": [F.base_xy(b) for b in (1, 2, 3)], "stations": F.default_stations(), "spec": spec["bases"],
            "player": (ref.first.tolist(), ref.bases, ref.cover.tolist(), ref.run_to.tolist()),
            "seat": RS.PLACES["fielder"]}


def test_the_base_path_is_one_parameter():
    now = positions()
    base = F.BASE
    try:
        F.BASE = 12.0
        moved = positions()
    finally:
        F.BASE = base
    assert positions() == now                                   # restored: robot_sim reloaded at 10 m again
    r, k = 12.0 / math.sqrt(2), F.BAG / math.sqrt(2)
    assert moved["bases"] == [(r, -r + k), (2 * r, 0.0), (r, r - k)]
    assert all(a != b for a, b in zip(moved["stations"], now["stations"]))
    assert not any(F.station_problem(*p) for p in moved["stations"])       # still where a fielder may stand
    assert moved["stations"][2] == (2 * r + 4.5, 0.0)
    assert moved["spec"] == {n: [round(v, 3) for v in xy] for n, xy in zip(("first", "second", "third"),
                                                                           moved["bases"])}
    first, after, cover, run_to = moved["player"]
    sp = moved["spec"]
    assert first == sp["first"] and after == {1: tuple(sp["second"]), 2: tuple(sp["third"]), 3: (BP.ZONE_X, 0.0)}
    assert np.allclose(cover, BP.cover_spot(first, (BP.ZONE_X, 0.0))[0]) and np.allclose(run_to, first - 0.12 * BP.FAIR)
    (x, y), yaw = moved["stations"][0], M.facing_home(*moved["stations"][0])
    assert moved["seat"] == (x, y, yaw) != now["seat"]          # the match's place of the first baseman


def test_the_toml_texts_state_the_base_path():
    """sport.toml's texts that state the base path (rewritten by hand when field.BASE changes): [sport] summary,
    [spec] field (the bases' centres) and D1's text (the base path and its scale), as field.py has them now."""
    import tomllib
    decl = tomllib.loads((HERE / "sport.toml").read_text())
    (x1, y1), (x2, _), (x3, y3) = (F.base_xy(b) for b in (1, 2, 3))
    assert f"bases {F.BASE:g} m apart" in decl["sport"]["summary"]
    assert f"bases {F.BASE:.1f} m apart: first ({x1:.3f}, {y1:.3f}), second ({x2:.3f}, 0), third ({x3:.3f}, {y3:.3f})" \
        in decl["spec"]["field"]
    d1 = next(d for d in decl["deviations"] if d["id"] == "D1")["text"]
    assert f"bases {F.BASE:.1f} m apart" in d1


def test_the_acts_reach_the_whole_field():
    """The high level's points (skill_api: move, glove, scoop) take every base, every default station and the field
    from the backstop net to the fence (on the 10 m diamond x stopped at 25 m: Little League's second base, 25.9 m,
    was out of a move's range and the reference's forced runners never left first)."""
    import skill_api as SA
    x, y = SA.XY["x"], SA.XY["y"]
    pts = [F.base_xy(b) for b in (1, 2, 3)] + F.default_stations() + [(F.BACKSTOP, 0.0), (F.FENCE, 0.0)]
    assert all(x["min"] <= px <= x["max"] and y["min"] <= py <= y["max"] for px, py in pts)
    assert SA.POCKET == {k: {**v, "doc": SA.POCKET[k]["doc"]} for k, v in SA.XY.items()}

