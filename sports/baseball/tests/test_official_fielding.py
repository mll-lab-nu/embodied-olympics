"""baseball's official opponent's fielding (scripted.py, task 54): its fielders chase at FIELD_V at least, the shaded
centre fielder's station clear of the base paths at every angle, a standing fielder's scoop aimed for the turn and sit
back its crouch brings, and the peers' sight of a ball it no longer sees rolling to a stop. Run alone: PYTHONPATH=framework python -m pytest sports/baseball/tests/test_official_fielding.py."""
import math
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))

import ball as BL  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
import field as F  # noqa: E402
import fielding  # noqa: E402
import scripted  # noqa: E402


def test_fielders_chase_at_two_metres_a_second_at_least():
    """Every level's fielders walk at FIELD_V at least, within the runner's caps; its runners keep the level's
    speed."""
    cap = scripted.runner_caps(scripted.RUNNER_LEGS)[0]
    for level, (v, _, _) in scripted.RUNNER.items():
        assert scripted.FIELD_V <= scripted.field_speed(level) <= cap
        assert scripted.field_speed(level) == min(max(v, scripted.FIELD_V), cap)


def test_shaded_centre_station_clear_of_the_base_paths():
    """The shaded centre fielder's station at any angle up to SHADE_MAX: a station the match takes (field.
    station_problem: the align refused one on the second-to-third path, 11-03) and SHADE_CLEAR off every base path."""
    for deg in range(-35, 36):
        x, y = scripted.shade_spot(math.radians(deg))
        assert F.station_problem(x, y) is None, deg
        assert min(F._to_segment((x, y), F.base_xy(b), F.base_xy(b + 1)) for b in range(4)) >= scripted.SHADE_CLEAR
        assert math.hypot(x, y) <= scripted.SHADE_R + 1e-9


def test_standing_scoop_aimed_for_its_crouch_turn():
    """Standing, the scoop's middle of reach is the crouched one turned back by CROUCH_TURN and moved CROUCH_BACK
    forwards (the crouch turns the pelvis left and sits it back: aimed for, the ball ends in reach)."""
    m = SPORT.build(MatchConfig(sport="baseball", format="match", seats=("A",), seed=1, level=scripted.TOP,
                                action_level="low"))
    t = m.scripted
    f0, l0 = t.geo["scoop_reach"]
    for role in ("first", "short", "centre"):
        f, s = t.reach_offset(role)
        a = scripted.CROUCH_TURN
        fc, sc = (f + scripted.CROUCH_BACK) * math.cos(a) + s * math.sin(a), \
            -(f + scripted.CROUCH_BACK) * math.sin(a) + s * math.cos(a)
        assert math.isclose(fc, f0, abs_tol=1e-9) and math.isclose(sc, l0, abs_tol=1e-9), role


def test_a_ball_no_longer_seen_rolls_to_a_stop():
    """The peers' sight (scripted.Track): a ball seen rolling at 7 m/s, then not seen, is predicted slowing at
    fielding.ROLL_DECEL to a stop where the world's grass stops it (on at its last speed, L1-L3's chaser walked after
    it to the outfield fence and over the power cap there: 11-03)."""
    assert BL.GRASS_K == 0.0                             # (scripted.rolled has no grass drag)
    tr = scripted.Track("play")
    for j in range(16):                                  # a look every 0.02 s (each within JUMP of the way's fit)
        t = 0.02 * j
        tr.add(t, (10.0 + 7.0 * t, 0.0, BL.RADIUS))
    x = 10.0 + 7.0 * 0.3
    p, v = tr.at(0.3 + 30.0)
    assert abs(p[0] - (x + 7.0 ** 2 / (2 * fielding.ROLL_DECEL))) < 0.05 and abs(p[1]) < 1e-6
    assert np.linalg.norm(v) < 1e-9
    p, v = tr.at(0.3 + 1.0)
    assert abs(p[0] - (x + 7.0 - 0.5 * fielding.ROLL_DECEL)) < 0.05 and abs(v[0] - (7.0 - fielding.ROLL_DECEL)) < 0.05
