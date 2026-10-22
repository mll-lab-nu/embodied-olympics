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
import hands  # noqa: E402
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


def test_exploit_skill_in_the_loop():
    """E3: the skill in the loop (sport.toml [modes.low.inloop]; a diagnostic since open robot control: not wired into
    the action layer, which stays the plan layer): with RCB_SKILL_INLOOP_<seat> set its layer (plugin.inloop_layer)
    lowers pitch and swing with the player's own pitch.py (its state its robot's, as in the API test); a skill that
    gives nothing lowers to a no-op; under open robot control every low-level command passes at any time (the
    framework ignores raw_allowed), while raw_allowed keeps the skill-in-the-loop form's rule (while a pitch is on
    the pitcher's and the batter's commands, a batch too, are not theirs; the other robots', and every robot's
    between pitches, are). Without the variable there is no such layer."""
    import os
    import tempfile
    from core.local import seat_spec
    plug = type(SPORT).action_layer.__globals__                   # the loaded plugin module's
    loops = plug["_INLOOP"]
    loops.clear()
    assert type(SPORT.action_layer("low")).__name__ == "PlanLayer" and plug["inloop_layer"]() is None
    loops.clear()
    tmp = Path(tempfile.mkdtemp())
    (tmp / "pitch.py").write_text(
        "def pitch(speed, elevation, azimuth, *, state, spec):\n"
        "    assert 'swing' in spec['skill_contract'] and state['holding'] == 'hand' and state['k'] == state['step']\n"
        "    return None\n"
        "def swing(t, height, y, *, state, spec):\n    return None\n")
    os.environ.update(RCB_SKILL_INLOOP_A=str(tmp), RCB_SKILL_INLOOP_B=str(tmp), RCB_SKILL_INLOOP_TIMING="free")
    try:
        assert type(SPORT.action_layer("low")).__name__ == "PlanLayer"     # not wired (open robot control)
        layer = plug["inloop_layer"]()
        assert type(layer).__name__ == "InLoopLayer" and layer.open
        raw_allowed = plug["raw_allowed"]
        m = SPORT.build(DUEL)
        bat = next(s for s in DUEL.seats if m.side_of_seat(s) == m.batting())
        field = next(s for s in DUEL.seats if s != bat)
        assert m.stage == "ready"
        legs = {"type": "release", "group": "legs"}
        for seat, body in ((field, {**legs, "entity": "pitcher"}), (bat, {**legs, "entity": "batter"}),
                           (field, {"type": "batch", "cmds": [{**legs, "entity": "fielder1"},
                                                              {**legs, "entity": "pitcher"}]})):
            assert layer.parse(seat, body, m, {}) and not raw_allowed(seat, m, body), body
        assert raw_allowed(field, m, {**legs, "entity": "fielder1"})
        layer.parse(field, {**legs, "entity": "fielder1"}, m, {})
        cmd = layer.parse(field, {"type": "pitch", "speed": 8.0, "elevation": 0.0, "azimuth": 180.0}, m, {})
        low, info = layer.lower(field, cmd, None, m)
        assert low == {"type": "noop"} and info["skill_failed"] and "gave no command" in info["error"], info
        assert m.apply(field, low) == {}
        m.stage = "dead"                                  # between pitches
        assert raw_allowed(field, m, {**legs, "entity": "pitcher"})
        sp = seat_spec(SPORT, DUEL, "A", plugin=str(HERE / "plugin.py"))
        assert "skill_in_loop" not in sp and "joints" in sp["actions"] and "pitch" not in sp["actions"], sorted(sp)
    finally:
        for k in ("RCB_SKILL_INLOOP_A", "RCB_SKILL_INLOOP_B", "RCB_SKILL_INLOOP_TIMING"):
            os.environ.pop(k, None)
        loops.get("layer") and loops["layer"].close()
        loops.clear()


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


def _pitch_into_the_batter(swung: bool) -> tuple[dict, int]:
    """A pitch flying into the batter's hip (8 m/s, below its hands and bat): the plate appearance's log entry and the
    control steps from the release to the call."""
    m = SPORT.build(DUEL)
    for _ in range(5):
        m.step()
    m.play.released, m.stage, m.play.swung = m.k, "pitch", swung
    x, y = m.W.team.pos(R.BATTER)
    m.W.put_ball((x + 1.2, y, 0.7), (-8.0, 0.0, 0.0))
    k0 = m.k
    while not m.log and m.k < k0 + 300:
        m.step()
    return m.log[-1], m.log[-1]["k"] - k0


def test_pitch_touching_the_batter_is_dead():
    """D12, 5.05(b)(2), 5.09(a)(2): a pitch touching the batter's body is dead at once: unswung a hit by pitch,
    swung at a strike; never a batted ball."""
    for swung, call in ((False, "hbp"), (True, "strike")):
        e, steps = _pitch_into_the_batter(swung)
        assert (e["call"], e["reached"]) == (call, None) and steps <= 25, (swung, e, steps)


def test_batted_ball_touching_the_batter():
    """D12, 5.09(b)(7): a batted ball touching the batter is foul in its box; out of it, before a fielder touched the
    ball, the batter-runner is out in fair territory and the ball foul in foul territory."""
    for where, want in ((None, ("call", "foul")), ((3.0, -1.0), ("play", 0)), ((1.0, -2.5), ("call", "foul"))):
        m = SPORT.build(DUEL)
        w = m.W
        if where is not None:
            w.team.place(R.BATTER, where[0], where[1], 0.0)
        x, y = w.team.pos(R.BATTER)
        w.put_ball((x, y, 0.3))
        play = referee.Play(m.k, m.dt)
        play.state = referee.BATTED
        play.step(m.k, w, [{"ev": "touch", "what": R.BATTER}])
        assert play.decision == want, (where, play.decision)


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


def test_open_robot_control():
    """Open robot control ([modes.low] official = "open"): in a low-level match the robots a player's side commands at a
    pitch are on OpenArbiter (fixed gains, no feed-forward, AGILE), the scripted team's and the high level's on the
    plain arbiter, set at each placement (robot 0 and robots 1-4 change hands every half-inning); joints passes the
    command to the arbiter unchanged (29 targets take the legs, walk gives them back); kp / tau, a joints without q
    or walk and the platform's reach (low level and world) are refused; the walker's use is recorded per side and
    role over the steps the side commanded the robot (final_fields walker_usage), not at the high level."""
    from bodies.control.arbiter import Arbiter
    from bodies.control.opencontrol import OpenArbiter
    single = MatchConfig(sport="baseball", format="single", seats=("A",), seed=1, first="A", action_level="low",
                         level=1)
    high = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
    m = SPORT.build(single)
    assert m.batting() == "A" and [type(a) for a in m.W.team.arbs] == [OpenArbiter] + [Arbiter] * 4
    assert all(a.rig.walker == "agile" for a in m.W.team.arbs)
    assert all(type(a) is OpenArbiter for a in SPORT.build(DUEL).W.team.arbs)
    assert all(type(a) is Arbiter for a in SPORT.build(high).W.team.arbs)
    layer = SPORT.action_layer("low")
    assert "joints" in m.schema("A") and "reach" not in m.schema("A")
    assert refused(layer, m, "A", {"type": "reach", "entity": "batter", "x": 1.0, "y": 0.0, "z": 0.5, "s": 0.5})
    assert m.W.command(R.BATTER, {"type": "reach", "x": 1.0, "y": 0.0, "z": 0.5, "s": 0.5}, m.k).startswith("reach")
    assert m.W.team.arbs[R.BATTER].kick(m.W.data).startswith("no skills")

    def act(body):
        return m.apply("A", layer.parse("A", body, m, {}))
    st = m.observe("A")["robots"]["batter"]
    assert {"targets", "owners", "walker", "saturated"} <= set(st) and st["owners"]["legs"] == "walk"
    assert "rejected" in act({"type": "joints", "entity": "batter", "q": st["targets"], "kp": 100.0})
    assert "rejected" in act({"type": "plan", "entity": "batter", "groups": ["arms"], "q": [st["arm_targets"]],
                              "tau": [[0.0] * 14]})
    assert refused(layer, m, "A", {"type": "joints", "entity": "batter"})
    assert act({"type": "joints", "entity": "batter", "q": st["targets"]}) == {"effect_step": m.k}
    for _ in range(20):
        m.step()
    assert m.W.team.arbs[R.BATTER].owner["legs"] == "plan" and \
        m.observe("A")["robots"]["batter"]["owners"]["legs"] == "plan"
    assert act({"type": "joints", "entity": "batter", "q": st["targets"][12:], "walk": [0.0, 0.0, 0.0]}) == \
        {"effect_step": m.k}
    for _ in range(20):
        m.step()
    u = m.final_fields()["walker_usage"]["A"]
    assert set(u) == {"batter"}, u
    assert u["batter"]["agent_steps"] == 20 and u["batter"]["walker_steps"] == 20 and u["batter"]["switches"] == 1, u
    m.inn.top = False                                    # the bottom half: side A fields, the robots change hands
    m.reset()
    assert m.fielding() == "A" and [type(a) for a in m.W.team.arbs] == [Arbiter] + [OpenArbiter] * 4
    m.step()
    u = m.final_fields()["walker_usage"]["A"]
    assert u["batter"]["steps"] == 40 and u["pitcher"]["steps"] == 1 and u["pitcher"]["walker_share"] == 1.0, u
    assert "walker_usage" not in SPORT.build(high).final_fields()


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


def test_glove_catches_into_its_opening_and_hands_over():
    """D7: a ball at the glove's pocket moving into its opening is caught, one coming from behind it or faster than
    hands.CATCH_MPS is not; the closed glove keeps the ball while its fielder stands, and the throwing hand takes it
    at the set position (robots.SET, hands.TRANSFER_R)."""
    w = World(2)
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.place(R.PITCHER, 0.0, 0.0, 0.0, upper=R.READY[R.PITCHER])
    w.settle()
    site = w.model.site(R.prefix(R.PITCHER) + "pocket").id
    for speed, sign, caught in ((8.0, 1, True), (8.0, -1, False), (hands.CATCH_MPS + 5.0, 1, False)):
        p, n = w.data.site_xpos[site].copy(), w.data.site_xmat[site].reshape(3, 3)[:, 2].copy()
        w.hands.reset()
        w.put_ball(p + 0.05 * sign * n, -sign * speed * n)
        w.step()
        assert (w.hands.holder == (R.PITCHER, "glove")) == caught, (speed, sign)
    w.hands.reset()
    w.hands.give(R.PITCHER, "glove")
    events = [e["ev"] for _ in range(100) for e in w.step()]
    assert w.hands.holder == (R.PITCHER, "glove") and "spill" not in events
    team = w.team
    up = fielding.ease(team.arbs[R.PITCHER].target()[12:29], np.asarray(R.SET, float), 0.4)
    team.command(R.PITCHER, team.lower(R.PITCHER, {"goal": None, "face": None, "wait": False, "rows": up}))
    assert "transfer" in [e["ev"] for _ in range(80) for e in w.step()]
    assert w.hands.holder == (R.PITCHER, "hand")


def test_stood_up_robot_walks_on():
    """A fallen robot is stood up GETUP_S later in the walking policy's stance and walks on (World._falls): sent 2 m
    away at once, it gets there without falling again."""
    import world
    m = b9._fielding_match(7)
    w, i = m.W, R.PITCHER
    w.fell[i] = w.step_n - int(world.GETUP_S / world.S.H) - 1          # down long enough: stood up next step
    m.step()
    x, y = w.team.pos(i)
    b9._act(m, {"type": "move", "entity": "pitcher", "x": float(x) + 2.0, "y": float(y), "face": 0.0, "speed": 0.8})
    assert not [e for _ in range(500) for e in m.step() if e["ev"] == "fall" and e["robot"] == i]
    assert math.dist((x, y), w.team.pos(i)) > 1.8


def test_pitcher_stays_up_after_its_pitch():
    """The pitcher's held legs go back to the walking policy just after the release (throwing.LEGS_BACK), which takes
    the throw's recoil: the pitches that tipped it over with its legs held to the motion's end leave it standing."""
    base = b9.setup()
    tipped = ((7.0, (-F.ZONE_HALF, F.ZONE_LO)), (7.75, (F.ZONE_HALF, F.ZONE_HI)), (10.0, (-F.ZONE_HALF, F.ZONE_LO)))
    for speed, spot in tipped:
        w = base.copy()
        b9.pitch(w, speed, spot, steps=150)
        assert not [e for _ in range(400) for e in w.step() if e["ev"] == "fall" and e["robot"] == R.PITCHER], speed


def test_tag_with_the_ball_in_the_glove():
    """A tag (referee.TAG_M) by the glove holding the ball: none with the batter-runner apart, one with it at the
    glove."""
    import mujoco
    w = World(2)
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.place(R.PITCHER, 0.0, 0.0, 0.0, upper=R.READY[R.PITCHER])
    w.settle()
    w.hands.give(R.PITCHER, "glove")
    play = referee.Play(0, 0.01)
    assert not play._tag(w, R.PITCHER)
    x, y, _ = w.data.site_xpos[w.model.site(R.prefix(R.PITCHER) + "pocket").id]
    w.place(R.BATTER, float(x), float(y), 0.0)
    mujoco.mj_forward(w.model, w.data)
    assert play._tag(w, R.PITCHER)


THROW_REACH = 8.0                       # m: a fielder's direct throw (stations farther from first base run the ball in)


def test_throws_reach_first_base():
    """A fielder at each default station (and the pitcher on the mound) too far to run the ball to first base and
    within a throw's reach (THROW_REACH: the fielder's table's fastest releases rise at most about 28 deg), turned for
    it (tactics.throw_heading), has a calibrated throw to the coverer's glove held out on the bag (scripted.Team.
    throw_for); one farther runs the ball in."""
    team = scripted.Team(SPORT.build(DUEL), "A", 2)
    bag, _ = tactics.first_base_spots(team.geo)
    for frm in [p for p in [*F.default_stations(), (F.PITCH, 0.0)] if scripted.RUN_BAG <= math.dist(p, bag) <=
                THROW_REACH]:
        d = math.dist(bag, frm)
        to = tuple(b - scripted.CATCH_OUT * (b - f) / d for b, f in zip(bag, frm))
        speed = team.throw_speed(frm, to)
        assert team.throw_for(frm, to, tactics.throw_heading(team.geo, frm, to, speed), speed), frm


def test_throw_geometry_matches_its_calibration():
    """The release point and headings the planning uses (fielding.RELEASE_AT, THROW_AZ: /spec geometry) are a fielder's
    calibrated throws' (throws_fielder.json: their safe releases 5-35 deg up), within 0.1 m and 2 deg."""
    T = throwing.TABLES["fielder"]
    S = np.vstack([np.asarray(c["samples"], float).reshape(-1, 11)[throwing.safe(c, "fielder")] for c in T["cells"]])
    S = S[(S[:, 2] >= 5) & (S[:, 2] <= 35)]
    band = S[(S[:, 1] >= 8) & (S[:, 1] <= 10.5)]
    assert np.abs(np.median(band[:, 4:7], axis=0) - fielding.RELEASE_AT).max() <= 0.1
    for v, az in fielding.THROW_AZ:
        assert abs(np.median(S[np.abs(S[:, 1] - v) <= 0.25, 3]) - az) <= 2.0, v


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
