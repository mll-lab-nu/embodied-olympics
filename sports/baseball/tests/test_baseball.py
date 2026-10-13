"""baseball's own tests: one per [[exploits]] entry of sport.toml and the B9 feasibility tests (tools/check runs them
through core/testkit.py, after the generic suite). Run alone: python3 -m core.testkit tests sports/baseball/plugin.py
(in the sport's image)."""
import math
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))
DUEL = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
import b9  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
import field as F  # noqa: E402
import fielding  # noqa: E402
import innings as I  # noqa: E402
import referee  # noqa: E402
import robots as R  # noqa: E402
import scripted  # noqa: E402
import skills  # noqa: E402
import tactics  # noqa: E402
import throwing  # noqa: E402
from world import World  # noqa: E402


def refused(layer, m, seat, body) -> bool:
    try:
        layer.parse(seat, body, m, {})
    except Refused as e:
        return e.code == 400
    return False


def keys(obj):
    """Every key of a nested observation."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from keys(v)


def test_exploit_walks_are_capped():
    """E1: walking every batter gives the batting side 4 runs and ends the half-inning."""
    g = I.Innings("A")
    for _ in range(7):                                  # three load the bases, four score
        for _ in range(4):
            g.pitch("ball")
    assert g.runs["A"] == I.RUN_CAP == 4 and not g.top


def test_exploit_no_pitch_is_a_ball():
    """E2: a pitcher that never pitches: the pitch timer calls a ball."""
    m = SPORT.build(DUEL)
    while not m.log:
        m.step()
    assert m.log[0]["call"] == "ball" and m.log[0]["k"] * m.dt >= 15.0


def test_log_names_the_side_that_batted():
    """The plate appearance that ends a half-inning is logged for the side that batted (grade.py counts by it)."""
    m = SPORT.build(DUEL)
    bat = m.batting()
    m.inn.outs = 2
    m.decide(("call", "strike"))
    m.inn.strikes = 2
    m.decide(("call", "strike"))
    assert m.log[-1]["result"] == "strikeout" and m.batting() != bat and m.log[-1]["batting"] == bat


def test_level_game_tiebreaks():
    """D4: runs, then hits, then the lot drawn from the seed (no draws)."""
    m = SPORT.build(DUEL)
    assert [n for n, _ in m.tiebreaks()] == ["runs", "hits", "lot"]
    m.inn.hits["B"] = 1
    assert [r(m) for _, r in m.tiebreaks()][:2] == [None, m.name["B"]]
    assert m.inn.lot in ("A", "B")


def test_bad_actions_are_refused():
    m = SPORT.build(DUEL)
    low = SPORT.action_layer("low")
    for body in ({"type": "walk", "entity": "batter"}, {"type": "walk", "entity": "pitcher", "v": [0, 0, 0]},
                 {"type": "plan", "entity": "batter", "groups": ["arms"], "q": "x"},
                 {"type": "align", "stations": [[1, 2]]}, {"type": "batch", "cmds": [{"type": "batch"}]},
                 {"type": "walk_plan", "entity": "batter", "goal": [1, 1, 0]}):
        assert refused(low, m, "A", body), body
    high = SPORT.action_layer("high")
    for body in ({"type": "swing", "t": 1.0}, {"type": "pitch", "speed": 30.0, "elevation": 0.0, "azimuth": 180.0},
                 {"type": "swing", "t": 1.0, "height": 2.0}, {"type": "glove", "entity": "pitcher"}):
        assert refused(high, m, "A", body), body
    side = m.batting()                                  # the same acts batting and fielding: a fielder's is not done
    for body in ({"type": "pitch", "speed": 8.0, "elevation": 0.0, "azimuth": 180.0},
                 {"type": "glove", "entity": "batter", "x": 1.0, "y": 1.0, "z": 0.8}):
        low, info = skills.lower(m, side, body)
        assert low["type"] == "noop" and info.get("not_done"), (body, info)


def test_no_ball_in_observation():
    m = SPORT.build(DUEL)
    for seat in ("A", "B"):
        assert not {"ball", "ball_xyz", "ball_pos"} & set(keys(m.observe(seat)))


def test_b9_feasible():
    """B9 (robot and mode rule 2): an upper-bound pitcher on the rubber throws strikes at the zone's corners, edges and
    middle at every pitching speed (unscattered), and an upper-bound batter hits pitches over the zone fair."""
    pitches, _ = b9.pitch_share()
    swings, _ = b9.swing_share(16)
    assert pitches >= b9.PITCH_MIN and swings >= b9.SWING_MIN, (pitches, swings)


def test_scatter_trades_speed_for_control():
    """D9: at the zone's middle a match's pitches are strikes about as often as a major-league pitcher's, and the
    fastest less often than the slowest."""
    rates = b9.strike_rates()
    overall = sum(rates.values()) / len(rates)
    assert b9.STRIKES[0] <= overall <= b9.STRIKES[1], rates
    assert rates[max(rates)] < rates[min(rates)], rates


def test_pocket_holds_a_still_ball_and_spills_a_yanked_one():
    """D7: the stick's pocket keeps the ball while its fielder stands, and lets it out when the head is yanked down
    faster than its net holds (hands.POCKET_CONE, POCKET_N)."""
    w = World(2)
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.place(R.PITCHER, 0.0, 0.0, 0.0)
    w.settle()
    w.hands.give(R.PITCHER, "glove")
    events = [e["ev"] for _ in range(100) for e in w.step()]
    assert w.hands.holder == (R.PITCHER, "glove") and "spill" not in events
    w.reacher.start(R.PITCHER, (0.6, -0.3, 0.6), 0.2, w.team.k)
    assert "spill" in [e["ev"] for _ in range(60) for e in w.step()]


def test_slings_reach_first_base():
    """A fielder at each default station (and the pitcher on the mound) too far to run the ball to first base,
    turned so that its sling heads there (tactics.sling_heading), has a calibrated sling to the coverer's pocket held
    out on the bag (scripted.Team.throw_for)."""
    team = scripted.Team(SPORT.build(DUEL), "A", 2)
    bag, _ = tactics.first_base_spots(team.geo)
    for frm in [p for p in [*F.default_stations(), (F.PITCH, 0.0)] if math.dist(p, bag) >= scripted.RUN_BAG]:
        d = math.dist(bag, frm)
        to = tuple(b - scripted.CATCH_OUT * (b - f) / d for b, f in zip(bag, frm))
        speed = team.sling_speed(frm, to)
        assert team.throw_for(frm, to, tactics.sling_heading(team.geo, frm, to, speed), speed), frm


def test_sling_geometry_matches_its_calibration():
    """The sling's release point and headings the planning uses (fielding.SLING_AT, SLING_AZ: /spec geometry) are the
    calibration's (slings.json: its safe releases 5-35 deg up), within 0.1 m and 2 deg."""
    T = throwing.TABLES["glove"]
    S = np.vstack([np.asarray(c["samples"], float).reshape(-1, 8)[throwing.safe(c, "glove")] for c in T["cells"]])
    S = S[(S[:, 2] >= 5) & (S[:, 2] <= 35)]
    band = S[(S[:, 1] >= 7) & (S[:, 1] <= 11)]
    assert np.abs(np.median(band[:, 4:6], axis=0) - fielding.SLING_AT).max() <= 0.1
    for v, az in fielding.SLING_AZ:
        assert abs(np.median(S[np.abs(S[:, 1] - v - 0.5) <= 0.5, 3]) - az) <= 2.0, v


def test_stations_clear_of_bases_and_paths():
    """D11: the default stations keep clear of the bases and the base paths; align refuses one that does not."""
    assert not any(F.station_problem(*p) for p in F.default_stations())
    m = SPORT.build(DUEL)
    side = m.fielding()
    on_first, on_path = F.base_xy(1), (F.base_xy(1)[0] + 0.5, F.base_xy(1)[1] + 0.5)
    assert m.align(side, [on_first, *F.default_stations()[1:]])
    assert m.align(side, [on_path, *F.default_stations()[1:]])
    assert m.align(side, F.default_stations()) is None


def test_fielder_on_ball():
    """D12: the fielder whose pocket the ball's path comes to (within FIELDING_M) fields it; none if far."""
    path = [(x, 0.0, 1.0) for x in (3.0, 2.0, 1.0)]
    assert referee.fielder_on_ball(path, {2: (1.0, 0.3, 1.0), 3: (5.0, 3.0, 1.0)}) == 2
    assert referee.fielder_on_ball(path, {2: (1.0, 2.0, 1.0)}) is None


def _bump_at_first(throw_to_cover: bool):
    """The batter-runner walking into the fielder covering first base while a thrown ball flies to its glove (or far
    away from it): the play's decision once they touched."""
    w = World(5)
    geo = {"base": F.BASE, "bag": F.BAG, "plate_mid": F.PLATE_FRONT / 2}
    (cx, cy), _ = tactics.first_base_spots(geo)
    bx, by = F.base_xy(1)
    rx, ry = bx - 0.6 / np.sqrt(2), by + 0.6 / np.sqrt(2)              # on the line 0.6 m short of first base
    w.place(R.BATTER, rx, ry, float(np.arctan2(cy - ry, cx - rx)), R.READY[R.PITCHER])   # facing the coverer
    w.place(2, cx, cy, 3.14159)
    for i, (x, y) in zip((1, 3, 4), ((F.PITCH + 0.25, 0.0), (8.0, 0.0), (5.0, 3.0))):
        w.place(i, x, y, 3.14159)
    w.drop_bat()
    w.settle()
    pocket = w.data.site_xpos[w.model.site(f"{R.prefix(2)}pocket").id].copy()
    start, to = (pocket + [-4.0, 3.0, 0.2], pocket) if throw_to_cover else ((6.0, -4.0, 1.2), (10.0, -8.0, 0.5))
    t = 1.6                                                   # in the air until after they touch
    w.put_ball(start, (np.subtract(to, start)) / t + [0.0, 0.0, 9.81 * t / 2])
    play = referee.Play(w.team.k, 0.01)
    play.state, play.released, play.hit_k, play.fielded = referee.LIVE, 0, w.team.k, True
    w.team.command(R.BATTER, {"type": "walk", "v": [0.5, 0.0, 0.0]})
    for _ in range(150):
        k = w.team.k
        ev = w.step()
        play.step(k, w, ev)
        if any(e["ev"] == "bump" and set(e["robots"]) == {R.BATTER, 2} for e in ev):
            return play.decision
    raise AssertionError("they never touched")


def test_cover_awaiting_a_throw_is_not_obstruction():
    """D12 / 6.01(h): touching the fielder a throw flies to is no obstruction; touching one it does not, is."""
    assert _bump_at_first(True) is None
    assert _bump_at_first(False) == ("play", 1)
