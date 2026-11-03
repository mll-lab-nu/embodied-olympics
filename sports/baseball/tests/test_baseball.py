"""baseball's own tests: one per [[exploits]] entry of sport.toml, the B9 feasibility tests, and the 5-a-side world's
umpire (referee.Umpire: one test at least per event it reports to the rules engine, rules.py) and robots (the slots,
parking, placing). tools/check runs them through core/testkit.py, after the generic suite. Run alone: python3 -m
core.testkit tests sports/baseball/plugin.py (in the sport's image), or pytest with framework on the path."""
import copy
import math
import sys
from pathlib import Path
from unittest import mock

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))
DUEL = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
HIGH = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
import b9  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
import field as F  # noqa: E402
import fielding  # noqa: E402
import hands  # noqa: E402
import referee  # noqa: E402
import robots as R  # noqa: E402
import scene  # noqa: E402
import rules  # noqa: E402
import scripted  # noqa: E402
import skills  # noqa: E402
import tactics  # noqa: E402
import throwing  # noqa: E402
from world import DT, GROUND, SUB, World, bat_radius, swept_touch  # noqa: E402
import ball as BL  # noqa: E402

_BASE: dict = {}


def match(cfg=HIGH):
    """A fresh match of cfg placed for its first pitch (built once, then copied: a build stands nine robots 3 s)."""
    key = repr(cfg)
    if key not in _BASE:
        _BASE[key] = SPORT.build(cfg)
    return copy.deepcopy(_BASE[key], {id(mod): mod for mod in list(sys.modules.values()) if mod is not None})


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


def kinds(m, n0=0) -> list:
    return [d["kind"] for d in m.game.log[n0:]]


def t(m) -> float:
    return round(m.k * DT, 3)


def walk(m):
    """Four balls in the rules engine (no physics) and the next pitch placed: the batter on first."""
    for _ in range(4):
        m.report(t(m), "pitch_released")
        m.report(t(m), "pitch_result", "ball")
        m.report(t(m), "time")
    m.end_pitch()
    m.reset()


def in_play(m, fair: bool | None = True):
    """The pitch released and hit (the umpire's flags as after a contact), judged fair (or foul, or left in the air)."""
    u = m.ump
    m.report(t(m), "pitch_released")
    u.released = u.crossed = m.k
    u.reached = u.judged = True
    m.report(t(m), "pitch_result", "in_play")
    u.batted, m.stage = True, "play"
    if fair is not None:
        m.report(t(m), "fair" if fair else "foul")


def steps(m, n, events=None):
    """n control steps of the match (an umpire's step fed extra events on the first)."""
    for j in range(n):
        if j == 0 and events:
            m.ump.step(m.k, m.W, events)
        m.step()


def foot_on(m, i, b):
    """Robot i placed standing on base b (its pelvis over the bag's middle), facing home."""
    x, y = F.base_xy(b) if b < rules.HOME else (F.PLATE_FRONT / 2, 0.0)
    m.W.place(i, x, y, math.atan2(-y, -x), bat=False)
    m.W.settle()


def test_extra_inning_places_its_runner_on_second():
    """D3: level after the two innings, the extra inning's first pitch is placed with a robot on 2nd (the half's last
    due batter, LL Tournament Rule 14) and the next batter at the plate."""
    m = match()
    g = m.game
    for _ in range(4 * 3 * 3):                          # 0-0 after the two innings: every batter struck out looking
        for e in ("pitch_released", "pitch_reached_batter", ("pitch_result", "called_strike"), ("catcher_caught", True),
                  "time"):
            m.report(t(m), *((e,) if isinstance(e, str) else e))
    assert (g.over, g.inning, g.top, g.runs) == (False, 3, True, {"A": 0, "B": 0})
    m.reset()
    (base, rid), = [(b, r) for b, r in enumerate(g.bases(), 1) if r is not None]
    assert base == 2 and rid == (g.next_batter() - 1) % rules.LINEUP
    s = m.slots[rid]
    assert np.linalg.norm(m.W.team.pos(s) - np.asarray(F.base_xy(2))) < 0.6 and m.slots[g.next_batter()] != s


# ---------------------------------------------------------------------------------------------- exploits
def test_exploit_walks_are_capped():
    """E1: walking every batter gives the batting side 5 runs and ends the half-inning (rules.py D1)."""
    m = match()
    side = m.batting()
    for _ in range(8):                                  # three load the bases, five score
        walk(m)
    assert m.game.runs[m.inv(side)] == rules.RUN_CAP == 5 and m.batting() != side and "half_over" in kinds(m)
    assert list(m.slots) == [m.game.batter]                # its robots left the field: the new side bats


def test_exploit_no_pitch_is_a_ball():
    """E2: a pitcher that never pitches: the pitch timer calls a ball; on DELAY_WARN pitches in a row a warning, from
    DELAY_AWARD on each one the batter to first (D10, rules.py D14)."""
    m = match(DUEL)
    while not m.pitches:
        m.step()
    p = m.pitches[0]
    assert p["result"] == "ball" and "timer" in p.get("why", "") and p["k"] * m.dt >= referee.PITCH_CLOCK, p
    seen, b = m.ump, m.game.batter
    while m.game.delays < rules.DELAY_AWARD + 1 and m.k < 4000:
        if m.ump is not seen and m.stage == "ready":
            seen = m.ump
            seen.k0 -= round(referee.PITCH_CLOCK / DT)          # the next timers run out at once
        m.step()
    awards = [d["who"] for d in m.game.log if d["kind"] == "award" and "delay of game" in d["text"]]
    assert [len(m.pitches), kinds(m).count("warning")] == [rules.DELAY_AWARD - 1, 1] and awards[0] == b, awards
    assert len(awards) == 2 and not m.errors and not m.game.over


def test_exploit_dropping_the_ball_is_no_pitch_or_a_balk():
    """E5: a pitcher letting the ball drop (a release slower than SLIP_MPS towards the plate, D17, rules.py D12): no
    pitch with the bases empty, a balk with a runner on (each runner one base), dead, the pitch timer running on at the
    next placing, a delay (rules.py D14); over a foul line within PITCH_S a ball."""
    m = match()
    k0 = m.ump.k0
    steps(m, 1, [{"ev": "release", "robot": R.PITCHER}])  # (its hand still holds the ball: a release at 0 m/s)
    assert m.ump.slipped is not None and m.ump.released is None
    while m.stage != "dead" and m.k < 1000:
        m.step()
    assert "no_pitch" in kinds(m) and m.game.delays == 1 and m.ump.slipped * DT + referee.PITCH_S < m.k * DT
    while m.stage == "dead":
        m.step()
    assert m.stage == "ready" and m.ump.k0 == k0 and not m.pitches and m.game.count() == (0, 0, 0)
    walk(m)                                               # lineup 0 on first: a runner on (the timer's 18 s)
    assert m.game.bases()[0] == 0 and m.game_view(m.fielding())["pitch_clock_s"] == referee.PITCH_CLOCK_ON
    n0 = len(m.game.log)
    steps(m, 1, [{"ev": "release", "robot": R.PITCHER}])
    while m.stage != "dead" and m.k < 2000:
        m.step()
    assert kinds(m, n0)[:2] == ["balk", "award"] and m.game.bases()[1] is not None and m.game.delays == 1
    m = match()
    m.W.hands.reset()
    m.W.put_ball(np.array([3.0, 4.0, 0.3]), np.array([0.5, 0.0, 0.0]))    # foul territory
    steps(m, 2, [{"ev": "release", "robot": R.PITCHER}])
    assert m.ump.info["result"] == "ball" and "foul line" in m.ump.info["why"] and m.game.delays == 1


def test_exploit_skill_in_the_loop():
    """E3: the skill in the loop (sport.toml [modes.low.inloop]; a diagnostic since open robot control: not wired into
    the action layer, which stays the plan layer): with RCB_SKILL_INLOOP_<seat> set its layer (plugin.inloop_layer)
    lowers pitch and swing with the player's own pitch.py (its state its robot's, as in the API test); a skill that
    gives nothing lowers to a no-op; raw_allowed keeps the skill-in-the-loop form's rule (while a pitch is on the
    pitcher's and the batter's commands, a batch too, are not theirs; the other robots', and every robot's between
    pitches, are). Without the variable there is no such layer."""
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
        m = match(DUEL)
        bat = next(s for s in DUEL.seats if m.side_of_seat(s) == m.batting())
        field = next(s for s in DUEL.seats if s != bat)
        assert m.stage == "ready"
        legs = {"type": "release", "group": "waist"}           # a raw command (no walking policy: not the legs)
        for seat, body in ((field, {**legs, "entity": "pitcher"}), (bat, {**legs, "entity": "b1"}),
                           (field, {"type": "batch", "cmds": [{**legs, "entity": "first"},
                                                              {**legs, "entity": "pitcher"}]})):
            assert layer.parse(seat, body, m, {}) and not raw_allowed(seat, m, body), body
        assert raw_allowed(field, m, {**legs, "entity": "first"})
        layer.parse(field, {**legs, "entity": "first"}, m, {})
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


# ---------------------------------------------------------------------------------------------- the game
def test_level_game_tiebreaks():
    """rules.py D3: runs, then hits, then fewer walks issued, then the lot drawn from the seed (no draws); the same
    order as sport.toml [tiebreaks] and the referee's (core.outcome decides by Match.tiebreaks)."""
    import match as M
    m = match()
    assert [n for n, _ in m.tiebreaks()] == ["runs", "hits", "walks", "lot"] == M.DECL["tiebreaks"]["order"]
    m.game.walks["A"] = 1                   # A drew a walk: B issued one, A none
    assert [r(m) for _, r in m.tiebreaks()][:3] == [None, None, m.name["A"]]
    m.game.hits["B"] = 1
    assert [r(m) for _, r in m.tiebreaks()][:2] == [None, m.name["B"]]
    assert m.game.lot in ("A", "B")


def test_slots_parking_and_placing():
    """Robots: the batter takes an offence slot with the bat, the others are parked (no contacts, frozen under the
    ground, no motor torque); a walk puts it on first at the next placing and the next batter in another slot; an out
    parks its robot at once; the observation names the lineup."""
    m = match()
    W = m.W
    b = m.game.batter
    s = m.slots[b]
    assert list(m.slots) == [b] and W.bat_held(s) and all(W.parked(i) for i in R.OFFENCE if i != s)
    p = next(i for i in R.OFFENCE if W.parked(i))
    z0 = float(W.data.xpos[W.team.pelvis[p]][2])
    assert z0 < -1.0 and not W.model.geom_contype[W.robot_geoms[p]].any() and not W.data.ctrl[W.team.arbs[p].aid].any()
    steps(m, 20)
    assert abs(float(W.data.xpos[W.team.pelvis[p]][2]) - z0) < 1e-9
    walk(m)
    on1 = m.game.bases()[0]
    assert on1 == b and m.slots[b] == s and not W.bat_held(s) and len(m.slots) == 2
    assert referee.touching(1, *m.ump.feet(W, s)[0]) and W.bat_held(m.slots[m.game.batter])
    side = m.batting()
    obs = m.observe(next(seat for seat in m.cfg.seats if m.side_of_seat(seat) == side))
    assert obs["game"]["bases"]["1"] == f"b{b + 1}" and set(obs["robots"]) == {f"b{b + 1}", obs["game"]["batter"]}
    in_play(m, None)
    m.report(t(m), "fly_caught", "centre")              # the batter out: its robot leaves the field at once
    assert m.game.batter is None and len(m.slots) == 1 and W.parked(s) is False


def test_pitch_called_by_the_zone():
    """Definitions: Strike, Ball: a pitch through the zone at the plate's middle unswung is a called strike, one
    outside it a ball (field.in_zone), the catcher's catch reported."""
    for z, want in ((0.53, "called_strike"), (1.1, "ball")):
        m = match()
        m.W.hands.reset()
        m.report(t(m), "pitch_released")
        m.ump.released = m.k
        m.W.put_ball((2.0, 0.0, z + 0.05), (-10.0, 0.0, -0.3))
        m.stage = "pitch"
        for _ in range(60):
            m.ump.step(m.k, m.W, m.W.step())
            m.k += 1
            if m.ump.judged:
                break
        assert m.ump.info["result"] == want, (z, m.ump.info)


def _pitch_into_the_batter(swung: bool, moved: float = 0.0) -> dict:
    """A pitch flying into the batter's hip (8 m/s, below its hands and bat, outside the zone): the umpire's record.
    moved: the batter's trunk this much nearer the pitch's line at the release (it moved away since)."""
    m = match()
    m.report(t(m), "pitch_released")
    m.ump.released, m.stage, m.ump.swung = m.k, "pitch", swung
    b = m.batter_slot()
    x, y = m.W.team.pos(b)
    m.W.hands.reset()
    p, v = np.array([x + 1.2, y, 0.7]), np.array([-8.0, 0.0, 0.0])
    m.W.put_ball(p, v)
    q = m.W.data.xpos[m.W.team.torso[b]].copy()
    off = (q - p) * (0.0, 1.0, 1.0)                    # the trunk from the pitch's line, across it
    m.ump.at_release = (b, q - moved * off / np.linalg.norm(off), p, v)
    for _ in range(30):
        m.ump.step(m.k, m.W, m.W.step())
        m.k += 1
        if m.ump.judged:
            break
    return {**m.ump.info, "kinds": kinds(m), "phase": m.game.phase}


def test_pitch_touching_the_batter_is_dead():
    """D12, 5.05(b)(2), 5.06(c)(1): a pitch touching the batter's body is dead at once, never a batted ball: swung at,
    a strike; outside the zone a hit by pitch (the batter awarded first) only if the batter tried to avoid it (its
    trunk moved referee.AVOID_M away from the pitch's line), else a ball (no award)."""
    e = _pitch_into_the_batter(False)
    assert e["result"] == "ball" and e["touched"] and "award" not in e["kinds"] and e["phase"] == "dead", e
    e = _pitch_into_the_batter(False, moved=2 * referee.AVOID_M)
    assert e["result"] == "hbp" and "award" in e["kinds"], e
    e = _pitch_into_the_batter(False, moved=referee.AVOID_M / 2)
    assert e["result"] == "ball", e
    e = _pitch_into_the_batter(True, moved=2 * referee.AVOID_M)
    assert e["result"] == "swinging_strike" and e["phase"] == "dead", e


def test_pitch_touching_the_batter_in_the_zone_is_a_strike():
    """5.05(b)(2), Definitions: Strike (g): a pitch touching the batter in the strike zone is a strike, the attempt to
    avoid it or not; judged where its flight before the touch would cross the plate's middle plane (the batter over
    the plate, or in front of it, cannot turn strikes into balls); a pitch off the ground never."""
    m = match()
    u, b = m.ump, m.batter_slot()
    mid = (F.ZONE_LO + F.ZONE_HI) / 2
    for at, bounced, want in (((1.5, 0.0, mid), False, "called_strike"),          # in front of the plate, in the zone
                              ((1.5, 0.0, mid), True, "ball"),                    # the same off the ground
                              ((1.5, 0.9, mid), False, "ball")):                  # in the batter's box
        u.crossed, u.zone, u.prev_ball = None, None, np.array(at)
        u.prev_flight = (np.array([-8.0, 0.0, 0.0]), np.zeros(3))
        assert u._touched_batter(m.W, b, bounced) == want, (at, bounced)


def test_avoiding_the_pitch_is_moving_the_trunk_away_from_its_line():
    """5.05(b)(2)(B): the batter tried to avoid the pitch if its trunk moved referee.AVOID_M away from the pitch's line
    (across it) between the release and the touch; standing still or moving into the pitch did not."""
    m = match()
    u, b = m.ump, m.batter_slot()
    q = m.W.data.xpos[m.W.team.torso[b]].copy()
    p, v = q + (3.0, -0.6, 0.0), np.array([-8.0, 0.0, 0.0])          # a pitch passing 0.6 m on the plate's side
    for moved, want in ((0.0, False), (0.02, False), (0.1, True), (-0.1, False)):   # +: away from the plate
        u.at_release = (b, q - (0.0, moved, 0.0), p, v)
        assert u._avoided(m.W, b) is want, moved


def test_bail_avoids_a_pitch_at_the_batter():
    """D18 with the platform's bail (skills bail: calibrate.py bail): a pitch from the rubber into the batter's hip out
    of the zone, the batter bailing at its release: the trunk moves calibrate.BAIL_M within BAIL_BY and the batter
    stays up; touched, the pitch is a hit by pitch (the trunk moved referee.AVOID_M away from its line). Standing
    still, the same pitch is a ball."""
    import batting
    assert batting.BAIL is not None
    for bail in (False, True):
        m = match()
        b, side = m.batter_slot(), m.batting()
        x, y = m.W.team.pos(b)
        p, tf = np.array([F.PITCH - 0.5, y - 0.05, 1.2]), 0.7
        v = np.array([(x - p[0]) / tf, 0.0, (0.6 - p[2] + 4.905 * tf * tf) / tf])     # 0.6 m up at the batter
        m.report(t(m), "pitch_released")
        m.ump.released, m.stage = m.k, "pitch"
        m.W.hands.reset()
        m.W.put_ball(p, v)
        q0 = m.W.data.xpos[m.W.team.torso[b]].copy()
        m.ump.at_release = (b, q0, p, v)
        if bail:
            low, why = skills.lower(m, side, {"type": "bail"})
            assert not why and not m.do(side, low).get("rejected"), why
        moved, fell = 0.0, False
        for k in range(int(1.5 / DT)):
            m.ump.step(m.k, m.W, m.W.step())
            m.k += 1
            fell = fell or m.W.fallen(b)
            if k + 1 == round(0.4 / DT):
                moved = float(np.linalg.norm(m.W.data.xpos[m.W.team.torso[b]] - q0))
        e = m.ump.info
        assert not fell and m.ump.judged, e
        if bail:
            assert moved >= 0.1 and (e["result"] == "hbp" and e["avoid_m"] >= referee.AVOID_M or
                                     e["result"] == "ball" and not e.get("touched")), (moved, e)
        else:
            assert e["result"] == "ball" and e.get("touched"), e


def test_bat_meets_the_ball_on_the_step():
    """world._off_the_bat meets the ball on the physics step's motion (world.swept_touch): a ball met square at the
    barrel is met when its flight's line first touches it, its normal straight back along the flight, off the middle
    the normal the touch's (not the step's end, deep in the barrel); a ball passing through the barrel between two
    physics steps, clear of it at both, is met (at the step's end only it went through), the ball put at the touch
    and parting from the bat there at the bat's restitution (the impulse's lever on the ball its radius)."""
    knob, a, s = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), 0.55     # a bat along y, its barrel at s
    p, rho = knob + s * a, bat_radius(s) + BL.RADIUS
    x, z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    tau, s1, g = swept_touch(p + 0.10 * x, knob, a, p + 0.02 * x, knob, a)        # square: met at x = rho
    assert abs(tau - (0.10 - rho) / 0.08) < 1e-9 and abs(s1 - s) < 1e-9 and np.allclose(g, rho * x, atol=1e-9)
    tau, _, g = swept_touch(p + 0.10 * x + 0.03 * z, knob, a, p + 0.02 * x + 0.03 * z, knob, a)   # 0.03 m high
    xt = math.sqrt(rho * rho - 0.03 * 0.03)
    assert abs(tau - (0.10 - xt) / 0.08) < 1e-9 and np.allclose(g, xt * x + 0.03 * z, atol=1e-9)
    assert swept_touch(p + 0.10 * x + 0.07 * z, knob, a, p - 0.10 * x + 0.07 * z, knob, a) is None   # passes over it
    w = b9.setup()                                     # the batter holding the bat in its stance
    knob, a = w.bat_axis()
    n0 = np.cross(a, z)
    n0 /= np.linalg.norm(n0)
    u = np.cross(n0, a)
    p = knob + s * a
    c0, c1 = p + 0.08 * n0 + 0.05 * u, p - 0.08 * n0 + 0.05 * u                   # through the barrel in one step
    assert min(np.linalg.norm(c - p) for c in (c0, c1)) > rho
    for last in (None, (c0, knob, a)):
        v = w.copy()
        v.hands.reset()
        v.put_ball(c1, 20.0 * (c1 - c0) / np.linalg.norm(c1 - c0))   # 20 m/s (the step's 0.16 m: the test's)
        v.bat_last = last
        hit = v._off_the_bat()
        if last is None:
            assert hit is None                         # at the step's end only: through
        else:
            xt = math.sqrt(rho * rho - 0.05 * 0.05)
            assert hit is not None and abs(hit["s"] - s) < 1e-3, hit
            n = (xt * n0 + 0.05 * u) / rho
            assert np.allclose(v.ball_pos(), p + rho * n, atol=1e-3)               # put out at the touch's normal
            q = p + bat_radius(s) * n                                             # parting there at its restitution
            rel = (BL._jac(v.model, v.data, v.ball, q) - BL._jac(v.model, v.data, v.bat, q)) @ v.data.qvel
            assert abs(rel @ n - hit["cor"] * 20.0 * (n0 @ n)) < 0.01, (rel @ n, hit)


def test_batted_ball_fair_foul_and_caught():
    """Definitions: Fair Ball, Foul Ball; 5.09(a)(1): a batted ball first landing beyond the bases in fair territory is
    fair, in foul territory foul; one a glove catches before it touched anything is caught (the batter out)."""
    for at, events, want in (((14.0, 2.0, 0.04), [{"ev": "touch", "what": GROUND}], "batter_runner"),
                             ((12.0, -14.0, 0.04), [{"ev": "touch", "what": GROUND}], "count"),
                             ((12.0, 2.0, 1.0), [{"ev": "catch", "robot": 4}], "out")):
        m = match()
        in_play(m, None)
        n = len(m.game.log)
        m.W.hands.reset()
        m.W.put_ball(at, (0.0, 0.0, 0.0))
        m.ump.step(m.k, m.W, events)
        assert want in kinds(m, n), (at, want, m.game.log[n:])


def test_foul_tip():
    """Definitions: Foul Tip: a contact held by the catcher before it touches anything else within FOUL_TIP_S is a
    foul tip (a strike, the ball live); one that touches the ground first is a batted ball."""
    for events, want in (([{"ev": "catch", "robot": R.CATCHER}], "foul_tip"), ([{"ev": "touch", "what": GROUND}],
                                                                                "in_play")):
        m = match()
        m.report(t(m), "pitch_released")
        m.ump.released, m.stage = m.k, "pitch"
        m.ump.step(m.k, m.W, [{"ev": "bat", "exit": [-5.0, 0.0, 1.0]}])
        assert m.ump.contact is not None and not m.ump.judged
        m.ump.step(m.k + 1, m.W, events)
        assert m.ump.info["result"] == want, m.ump.info


def test_third_strike_not_caught():
    """LL 6.09(b): a third strike the catcher does not hold (the pitch touched the ground) with first base empty: the
    batter may run; held clean: out."""
    for clean, want in ((False, "batter_runner"), (True, "out")):
        m = match()
        m.game.strikes = 2
        m.report(t(m), "pitch_released")
        u = m.ump
        u.released, m.stage, u.swung = m.k, "pitch", True
        u.pitch_touched = None if clean else GROUND
        m.W.hands.reset()
        m.W.put_ball((-1.0, 0.0, 0.3), (-5.0, 0.0, 0.0))     # past the batter
        n = len(m.game.log)
        u.step(m.k, m.W, [{"ev": "catch", "robot": R.CATCHER}] if clean else [])
        u.step(m.k + 1, m.W, [])
        assert want in kinds(m, n), (clean, m.game.log[n:])


def test_runner_touches_bases_and_leaves_early():
    """The runners' feet on the bags: leaving first before the pitch reached the batter is flagged (LL 7.13); the
    batter-runner reaching first is credited with it (base_touched)."""
    m = match()
    walk(m)
    s = m.slots[m.game.bases()[0]]
    m.ump.step(m.k, m.W, [])                                # its touches as placed
    m.W.place(s, F.base_xy(1)[0] + 1.0, F.base_xy(1)[1] + 1.0, 0.0, bat=False)   # off the bag, the pitch not thrown
    m.W.settle()
    m.ump.step(m.k, m.W, [])
    assert "left_early" in kinds(m), m.game.log[-3:]
    m = match()
    in_play(m)
    rid = m.game.runners()[0]["rid"]
    foot_on(m, m.slots[rid], 1)
    m.ump.step(m.k, m.W, [])
    assert m.game.runners()[0]["base"] == 1


def test_force_out_at_first():
    """OBR 5.09(a)(10): a fielder holding the ball with a foot on first before the batter-runner touches it: out."""
    m = match()
    in_play(m)
    m.W.place(m.batter_slot() if m.batter_slot() is not None else m.slots[m.game.runners()[0]["rid"]], 5.0, -4.0, 0.0,
              bat=False)
    foot_on(m, 2, 1)
    m.W.hands.give(2, "glove")
    n = len(m.game.log)
    m.ump.step(m.k, m.W, [])
    assert any(d["kind"] == "out" and "1st" in d["text"] for d in m.game.log[n:]), m.game.log[n:]


def test_tag_out_off_base():
    """OBR 5.09(b)(4): a fielder's glove holding the ball touching a runner off its base: out; none apart."""
    m = match()
    in_play(m)
    rid = m.game.runners()[0]["rid"]
    s = m.slots[rid]
    m.W.place(2, 10.0, -2.0, 0.0, upper=R.READY[R.PITCHER])
    m.W.place(s, 4.0, -2.0, 0.0, bat=False)
    m.W.settle()
    m.W.hands.give(2, "glove")
    n = len(m.game.log)
    m.ump.step(m.k, m.W, [])
    assert "out" not in kinds(m, n)
    x, y, _ = m.W.data.site_xpos[m.W.model.site(R.prefix(2) + "pocket").id]
    m.W.place(s, float(x), float(y), 0.0, bat=False)
    import mujoco
    mujoco.mj_forward(m.W.model, m.W.data)
    m.ump.step(m.k, m.W, [])
    assert any(d["kind"] == "out" and "tagged" in d["text"] for d in m.game.log[n:]), m.game.log[n:]


def test_home_run_and_thrown_out_of_play():
    """5.05(a)(5): a batted ball leaving the field fair over the fence in flight is a home run (everyone scores, their
    robots parked); 5.06(b)(4)(G): a thrown ball out of play awards two bases from the throw."""
    m = match()
    walk(m)
    in_play(m, None)
    m.W.hands.reset()
    m.W.put_ball((F.FENCE * 0.72, F.FENCE * 0.72, 2.0), (5.0, 5.0, -1.0))
    n = len(m.game.log)
    m.ump.step(m.k, m.W, [])
    assert kinds(m, n).count("run") == 2 and not m.slots, m.game.log[n:]
    m = match()
    in_play(m)
    m.ump.throw_released(m.k)
    m.W.hands.reset()
    m.W.put_ball((F.BACKSTOP - 1.0, 0.0, 0.5), (-3.0, 0.0, 0.0))
    n = len(m.game.log)
    m.ump.step(m.k, m.W, [])
    assert any(d["kind"] == "award" and d.get("base") == 2 for d in m.game.log[n:]), m.game.log[n:]


def test_time_when_the_play_has_stopped():
    """D8 (time): a fielder holding the ball in the infield and no runner moving for TIME_S: time (the next pitch)."""
    m = match()
    m.report(t(m), "pitch_released")
    u = m.ump
    u.released, u.reached, m.stage = m.k, True, "pitch"
    u._result(m.k, "ball")
    m.stage = "play"
    m.W.hands.reset()
    m.W.hands.give(R.CATCHER, "glove")
    unit = m.n_unit
    steps(m, int(referee.TIME_S / DT) + 5)
    assert m.n_unit == unit + 1 and m.game.phase == rules.PITCH and m.game.count()[0] == 1


def test_infield_fly():
    """Definitions: Infield Fly: a fair fly high over the infield with runners on first and second and none out: the
    umpire's call at its apex (the batter out if fair)."""
    m = match()
    walk(m)
    walk(m)
    in_play(m, None)
    m.W.hands.reset()
    m.W.put_ball((8.0, 1.0, 4.0), (0.0, 0.0, 0.0))
    m.ump.prev_ball = m.W.ball_pos()
    m.ump.step(m.k, m.W, [])
    assert "infield_fly" in kinds(m), m.game.log[-3:]


def test_batted_ball_touching_the_batter():
    """D12, 5.09(b)(7): a batted ball touching the batter is foul in its box; out of it, before a fielder touched the
    ball, the batter-runner is out in fair territory (interference) and the ball foul in foul territory."""
    for where, want in ((None, "count"), ((3.0, -1.0), "out"), ((1.0, -2.5), "count")):
        m = match()
        in_play(m, None)
        s = m.slots[m.game.runners()[0]["rid"]]
        if where is not None:
            m.W.place(s, where[0], where[1], 0.0, bat=False)
        x, y = m.W.team.pos(s)
        m.W.hands.reset()
        m.W.put_ball((x, y, 0.3))
        n = len(m.game.log)
        m.ump.step(m.k, m.W, [{"ev": "touch", "what": s}])
        assert want in kinds(m, n), (where, m.game.log[n:])


def _bump(throw_to_cover: bool) -> list:
    """The batter-runner walking into the first baseman covering first while a thrown ball flies to its glove (or far
    away from it): the decisions once they touched."""
    m = match()
    in_play(m)
    w = m.W
    s = m.slots[m.game.runners()[0]["rid"]]
    geo = {"base": F.BASE, "bag": F.BAG, "plate_mid": F.PLATE_FRONT / 2}
    (cx, cy), _ = tactics.first_base_spots(geo)
    bx, by = F.base_xy(1)
    rx, ry = bx - 0.6 / np.sqrt(2), by + 0.6 / np.sqrt(2)              # on the line 0.6 m short of first base
    w.place(s, rx, ry, float(np.arctan2(cy - ry, cx - rx)), R.READY[R.PITCHER], bat=False)   # facing the coverer
    w.place(2, cx, cy, 3.14159)
    w.settle()
    w.hands.reset()
    pocket = w.data.site_xpos[w.model.site(f"{R.prefix(2)}pocket").id].copy()
    start, to = (pocket + [-4.0, 3.0, 0.2], pocket) if throw_to_cover else ((6.0, -4.0, 1.2), (10.0, -14.0, 0.5))
    tt = 1.6                                                  # in the air until after they touch
    w.put_ball(start, (np.subtract(to, start)) / tt + [0.0, 0.0, 9.81 * tt / 2])
    m.ump.fielded = True
    w.team.command(s, {"type": "walk", "v": [0.5, 0.0, 0.0]})
    n = len(m.game.log)
    for _ in range(150):
        ev = w.step()
        m.ump.step(m.k, w, ev)
        m.k += 1
        if any(e["ev"] == "bump" and set(e["robots"]) == {s, 2} for e in ev):
            return kinds(m, n)
    raise AssertionError("they never touched")


def test_cover_awaiting_a_throw_is_not_obstruction():
    """D12 / 6.01(h): touching the fielder a throw flies to is no obstruction; touching one it does not, is (the
    runner awarded the next base)."""
    assert "award" not in _bump(True)
    assert "award" in _bump(False)


def _bat_meets_catcher(batter_at=None, catcher_at=None, swung: bool = False, strikes: int = 0):
    """After the release, before the pitch reaches the plate: the batter (with the bat) or the catcher (standing: the
    bat's height) placed where the bat touches the catcher; the umpire's result and the rules' decisions."""
    m = match()
    m.game.strikes = strikes
    m.report(t(m), "pitch_released")
    m.ump.released, m.stage, m.ump.swung = m.k, "pitch", swung
    if batter_at:
        m.W.place(m.batter_slot(), *batter_at, F.BATTER_SPOT[2], bat=True)
    if catcher_at:
        m.W.place(R.CATCHER, *catcher_at, 0.0, stand=False)
    m.W.settle()
    n = len(m.game.log)
    m.ump._contact(m.k, m.W, [])
    return m.ump.info.get("result"), m.game.log[n:]


def test_exploit_bat_on_the_catcher_is_the_batters():
    """6.03(a)(3): the batter leaving its box to put the bat on the catcher at its station before the pitch arrives is
    batter's interference, the batter out, never catcher's interference (first base); its swing already square, a
    strike only (6.03(a)(3) Comment)."""
    out = (-0.08, -0.53)                                # behind the plate: the bat's barrel on the catcher
    res, log = _bat_meets_catcher(out, F.CATCHER[:2])
    assert res == "batter_interference" and [d["kind"] for d in log] == ["out"], log
    res, log = _bat_meets_catcher(out, F.CATCHER[:2], swung=True)
    assert res == "swinging_strike" and not any(d["kind"] in ("award", "out") for d in log), log
    res, log = _bat_meets_catcher(out, F.CATCHER[:2], swung=True, strikes=2)
    assert res == "swinging_strike" and "strikeout" in log[-1]["text"], log


def test_catchers_interference():
    """6.01(c): the catcher reaching into the batter's box onto the bat before the pitch arrives: the batter is awarded
    first. The batter's area: its box and over the plate."""
    res, log = _bat_meets_catcher(catcher_at=(-0.31, 0.49))
    assert res == "catcher_interference" and any(d["kind"] == "award" and "interference" in d["text"] for d in log), log
    assert referee.batters_area(0.2, 0.0) and referee.batters_area(0.0, 1.0) and not referee.batters_area(-0.5, -0.4)


def test_bad_actions_are_refused():
    m = match(DUEL)
    low = SPORT.action_layer("low")
    for body in ({"type": "walk", "entity": "b1"}, {"type": "walk", "entity": "pitcher", "v": [0, 0, 0]},
                 {"type": "plan", "entity": "b1", "groups": ["arms"], "q": "x"},
                 {"type": "align", "stations": [[1, 2]]}, {"type": "batch", "cmds": [{"type": "batch"}]},
                 {"type": "walk_plan", "entity": "b1", "goal": [1, 1, 0]}):
        assert refused(low, m, "A", body), body
    side = m.batting()
    seat = next(s for s in DUEL.seats if m.side_of_seat(s) == side)
    off = next(e for e in ("b1", "b2", "b3", "b4", "b5") if m.robot_of(side, e) is None)
    assert "not on the field" in m.do(side, {"type": "walk", "entity": off, "v": [0.0, 0.0, 0.0]})["rejected"]
    assert refused(low, m, seat, {"type": "walk", "entity": "catcher", "v": [0, 0, 0]})
    hm = match()
    high = SPORT.action_layer("high")
    for body in ({"type": "swing", "t": 1.0}, {"type": "pitch", "speed": 30.0, "elevation": 0.0, "azimuth": 180.0},
                 {"type": "swing", "t": 1.0, "height": 2.0}, {"type": "glove", "entity": "pitcher"}):
        assert refused(high, hm, "A", body), body
    side = hm.batting()                                 # the same acts batting and fielding: a fielder's is not done
    for body in ({"type": "pitch", "speed": 8.0, "elevation": 0.0, "azimuth": 180.0},
                 {"type": "glove", "entity": "b1", "x": 1.0, "y": 1.0, "z": 0.8}):
        low_, info = skills.lower(hm, side, body)
        assert low_["type"] == "noop" and info.get("not_done"), (body, info)


def test_open_robot_control():
    """Open robot control ([modes.low] official = "open"; [seat.low] policies = []): in a low-level match the robots a
    player's side commands at a pitch are on OwnLegs (the OpenArbiter with no walking policy: the player's gains and
    feed-forward torques, the legs always the player's), a peer level's on the OpenArbiter with the platform's runner
    on the legs (the BOSS's on the plain arbiter: test_opponents.py), the high level's on the plain arbiter with
    FALCON, set at each placement; the batter, the pitcher and the catcher are placed with their legs the player's,
    held at the stance with the stance gains and the static torques fed forward (they stand still); joints passes the
    command to the arbiter unchanged (any non-negative gain and torques taken, a negative gain refused); a joints
    without q, a joints with walk, walk, walk_plan, the legs' release and the platform's reach are refused; the
    walker's use is recorded per side and robot over the steps the side commanded it (final_fields walker_usage: never
    the walker), not at the high level."""
    from bodies.control.arbiter import Arbiter
    from bodies.control.opencontrol import OpenArbiter
    from g1team import OwnLegs
    single = MatchConfig(sport="baseball", format="single", seats=("A",), seed=1, first="A", action_level="low",
                         level=1)
    m = match(single)
    s = m.batter_slot()
    a = m.W.team.arbs[s]
    assert m.batting() == "A" and type(a) is OwnLegs and (a.gains_mode, a.feedforward) == ("capped", True)
    assert all(type(m.W.team.arbs[i]) is OpenArbiter and type(m.W.team.arbs[i].rig.policy).__name__ == "Runner"
               for i in R.DEFENCE)                  # level 1, a peer: the players' arbiter, the runner's legs
    assert all(type(match(DUEL).W.team.arbs[i]) is OwnLegs for i in R.DEFENCE)
    assert all(type(a) is Arbiter and type(a.rig.policy).__name__ == "Falcon" for a in match(HIGH).W.team.arbs)
    layer = SPORT.action_layer("low")
    assert "joints" in m.schema("A") and not {"reach", "walk", "walk_plan"} & set(m.schema("A"))
    assert "walk" not in m.schema("A")["joints"]
    assert {"tau", "kp", "kd"} <= set(m.schema("A")["joints"])
    assert refused(layer, m, "A", {"type": "reach", "entity": "b1", "x": 1.0, "y": 0.0, "z": 0.5, "s": 0.5})
    assert m.W.command(s, {"type": "reach", "x": 1.0, "y": 0.0, "z": 0.5, "s": 0.5}, m.k).startswith("reach")
    ent = m.entity_of(s)

    def act(body):
        return m.apply("A", layer.parse("A", body, m, {}))
    st = m.observe("A")["robots"][ent]
    assert {"targets", "owners", "walker", "saturated", "gains", "tau_ff"} <= set(st)
    assert st["owners"]["legs"] == "plan" and st["gains"]["kp"][:12] == R.HOLD_KP[:12].tolist()
    assert np.allclose(st["tau_ff"][:12], R.stance_torques("batter", tuple(R.READY[R.BATTER])), atol=1e-3)
    caps = R.HOLD_KP.tolist()
    assert "rejected" in act({"type": "joints", "entity": ent, "q": st["targets"], "kp": -1.0})   # negative: refused
    assert refused(layer, m, "A", {"type": "joints", "entity": ent})
    assert refused(layer, m, "A", {"type": "walk", "entity": ent, "v": [0.5, 0.0, 0.0]})
    assert refused(layer, m, "A", {"type": "walk_plan", "entity": ent, "v": [0.5, 0.0, 0.0]})
    assert refused(layer, m, "A", {"type": "release", "entity": ent, "group": "legs"})
    assert refused(layer, m, "A", {"type": "joints", "entity": ent, "q": st["targets"][12:], "walk": [0.0, 0.0, 0.0]})
    assert a.walk(m.W.data, [0.5, 0.0, 0.0]) and st["walker"]["name"] is None
    assert act({"type": "joints", "entity": ent, "q": st["targets"], "kp": caps, "kd": R.HOLD_KD.tolist(),
                "tau": st["tau_ff"]}) == {"effect_step": m.k}
    for _ in range(20):
        m.step()
    st2 = m.observe("A")["robots"][ent]
    assert st2["owners"]["legs"] == "plan" and abs(st2["z"] - st["z"]) < 0.01
    u = m.final_fields()["walker_usage"]["A"]
    assert set(u) == {ent}, u
    assert u[ent]["agent_steps"] == 20 and u[ent]["walker_steps"] == 0 and u[ent]["switches"] == 0, u
    assert "walker_usage" not in match(HIGH).final_fields()


def test_placed_stances_stand_still():
    """The batter, the pitcher and the catcher are placed in their stance (robots.STANDS) with their legs held
    (World.stand_ready): the player's at the stance with the caps' gains and its static torques fed forward, the
    scripted team's at the caps; standing 5 s they keep their place (1 cm) and height (1 cm), none falls."""
    for on in (True, False):
        w = World(6, looks=False)
        for i in range(6):
            w.set_control(i, on)
        for i in R.FIELDERS:
            w.place(i, 20.0, -8.0 + 3 * i, 0.0)
        w.place(R.BATTER, *F.BATTER_SPOT, bat=True)
        w.place(R.PITCHER, *F.MOUND)
        w.place(R.CATCHER, *F.CATCHER)
        w.settle()
        w.hands.give(R.PITCHER, "hand")
        w.stand_ready()
        t = w.team
        start = {i: (t.pos(i).copy(), float(w.data.xpos[t.pelvis[i]][2])) for i in (R.BATTER, R.PITCHER, R.CATCHER)}
        falls = [e for _ in range(500) for e in w.step() if e["ev"] == "fall"]
        assert not falls, (on, falls)
        for i, (p, z) in start.items():
            assert np.linalg.norm(t.pos(i) - p) < 0.01 and abs(float(w.data.xpos[t.pelvis[i]][2]) - z) < 0.01, (on, i)
            assert t.arbs[i].owner["legs"] == "plan"
        assert abs(float(w.data.xpos[t.pelvis[R.CATCHER]][2]) - R.STANDS["catcher"]["z"]) < 0.02


def test_no_ball_in_observation():
    m = match(DUEL)
    for seat in ("A", "B"):
        o = m.observe(seat)
        assert not {"ball", "ball_xyz", "ball_pos"} & set(keys(o))
        assert {"game", "robots"} <= set(o) and len(m.cameras(seat)) == len(o["robots"]) + 2


# ---------------------------------------------------------------------------------------------- B9, the platform's acts
def test_b9_feasible():
    """B9 (robot and mode rule 2): an upper-bound pitcher on the rubber throws strikes at the zone's corners, edges and
    middle at every pitching speed, and an upper-bound batter hits pitches over the zone fair: a peer
    level's robots, their joint sensing on (two of b9.SENSES here; b9.py pitches|swings: all four)."""
    pitches, _ = b9.pitch_share(b9.SENSES[:2])
    swings, _ = b9.swing_share(16, senses=b9.SENSES[:2], first=True)   # (the first fair swing found: the share alike)
    assert pitches >= b9.PITCH_MIN and swings >= b9.SWING_MIN, (pitches, swings)


def test_pitch_table_by_the_joint_sensing():
    """throwing.hand: a pitcher with its joint sensing on (the open-control arbiter: a player's and every official
    level's robots) pitches from the peers' table, one without (the plain arbiter: the high level's own robots) from
    the platform's; at 2 ms two tables, at 1 ms throws.json for both."""
    import simplify
    peer, plain = (b9.setup(sense=x).team.arbs[R.PITCHER] for x in (1, None))
    assert peer.sense is not None and plain.sense is None
    assert throwing.hand(False) is throwing.TABLES["hand"]
    if simplify.PHYS_MS == 2:
        assert throwing.hand(True) is throwing.TABLES["hand_peer"] is not None
        assert throwing.TABLES["hand_peer"]["cells"] != throwing.TABLES["hand"]["cells"]
    else:
        assert throwing.hand(True) is throwing.TABLES["hand"]


def test_aim_pitch_faster_than_the_table():
    """A pitch asked faster than every hand-table release reaching the plate (levels 3-4: 10.5 m/s) is aimed from the
    band about the nearest speed one has, each spot its own release crossing the zone's plane in the air near it (it
    was the table's first release, or one landing before the plate, for every spot alike)."""
    team, i = b9.setup(sense=None).team, R.PITCHER
    X = throwing.crossings_at(team.pos(i), team.heading(i))
    fastest = X["speed"][X["cross"][:, 1] > -1.0].max()
    got = [throwing.aim_pitch(10.5, spot, team.pos(i), team.heading(i)) for spot in ((-0.2, 0.4), (0.2, 0.7))]
    assert all(abs(c["speed"] - fastest) <= 0.5 and miss < 0.1 for _, _, c, miss in got), got
    assert got[0][2] != got[1][2]


def _released(base, ms: float):
    """A pitch (b9's pitcher, the zone's middle at 9.25 m/s) released `ms` off its instant: (the release's physics
    step, the ball's state at each physics step from 2 before the scheduled one: position and velocity)."""
    w = base.copy()
    team, i = w.team, R.PITCHER
    T = throwing.hand(team.arbs[i].sense is not None)
    el, az, c, _ = throwing.aim_pitch(9.25, (0.0, 0.53), team.pos(i), team.heading(i), T=T)
    (plan, n, _), _ = throwing.plan(c["speed"], el, math.degrees(az), team.heading(i), team.k, team.arbs[i],
                                    team.arbs[i].target()[12:29], T)
    for cmd in throwing.commands(team, i, plan):
        team.command(i, cmd)
    n = b9.phys_steps(n)                                    # the table's 1 ms rows in the world's physics steps
    w.release_after(i, n, plan["k0"], ms / (1000.0 * hands.SIGMA_T))
    at = w.step_n + (plan["k0"] - team.k) * SUB + n
    states, rel = {}, []
    while not rel or w.step_n < rel[0] + 2:
        rel += [e["n"] for e in w.step(lambda k: states.__setitem__(k, (w.ball_pos(), w.ball_vel()))
                                       if k >= at - 2 else None) if e["ev"] == "release"]
    return at, rel[0], states, w


def test_release_timing_scatter():
    """D9: a release comes off its instant by its draw x hands.SIGMA_T, the ball leaving with the held ball's state at
    that instant (interpolated within the physics step, then flown freely to its end); the releasing robot's glove and
    hands meet the ball again only hands.CLEAR_S later; at the zone's middle a match's pitches are strikes about as
    often as a major-league pitcher's (0.63) at every pitching speed."""
    base = b9.setup()
    at, n0, S0, _ = _released(base, 0.0)
    H = 1000.0 * scene.H                                    # ms: the physics step
    _, n1, S1, w = _released(base, H)                       # a step late: still held at `at`, let go a step later
    _, nh, Sh, _ = _released(base, 0.4 * H)
    assert (n0, n1, nh) == (at, at + 1, at + 1)
    assert np.allclose(S0[at][1], S1[at][1]) and not np.allclose(S0[at + 1][1], S1[at + 1][1])
    dt = 0.6 * scene.H                                      # released at at + 0.4: 0.6 of a step's free flight to at + 1
    v = S1[at][1] + 0.4 * (S1[at + 1][1] - S1[at][1]) + dt * hands.G
    p = S1[at][0] + 0.4 * (S1[at + 1][0] - S1[at][0]) + dt * (S1[at][1] + 0.4 * (S1[at + 1][1] - S1[at][1]))
    assert np.allclose(Sh[at + 1][1], v, atol=1e-9) and np.allclose(Sh[at + 1][0], p + 0.5 * dt * dt * hands.G,
                                                                    atol=1e-9)
    gs = w.hands.clear_geoms[R.PITCHER]
    assert gs and not any(w.model.geom_conaffinity[gs] & scene.BALL)          # just after the release: cleared
    for _ in range(int(round(hands.CLEAR_S / DT))):
        w.step()
    assert all(w.model.geom_conaffinity[gs] & scene.BALL)
    rates = b9.strike_rates(senses=b9.SENSES[:2])           # (b9.py scatter: all four seeds)
    overall = sum(rates.values()) / len(rates)
    assert b9.STRIKES[0] <= overall <= b9.STRIKES[1] and all(0.5 <= r <= 0.75 for r in rates.values()), rates


def test_quick_throw_reaches_a_receiver_on_the_hop():
    """throwing.quick_throw (the glove quick sling after fielding): the selection's flights hop as the world's ball
    does (HOP_FIT: at 12 m, after its hop at 11.2 m, within 0.1 m and 0.03 s); a peer level's fielder (on the runner,
    placed held: match.hand_over; a player's robot has no walking policy since UPDATE v0.1) throws to a
    receiver 12 m away, the ball let go at release_k, through the receiver's
    reach (throwing._caught) where the plan predicted it (within 0.3 m). Its step: the throw, the closed-loop aim at
    aim_k, the aim kept on every TRACK_EVERY steps to the release (throwing.TRACK), nothing else."""
    w = World(2, looks=False)
    w.place(R.BATTER, -20.0, 15.0, 0.0)
    w.place(R.PITCHER, -20.0, -15.0, 0.0)
    w.settle()
    p, v, spin = np.array([0.0, 0.0, 0.9]), 10.4 * np.array([math.cos(0.63), 0.0, math.sin(0.63)]), (0.0, -18.0, -16.0)
    w.put_ball(p, v, spin)
    P = []
    for _ in range(230):
        w.step(lambda n: P.append(w.ball_pos().copy()))
    P = np.array(P)
    j = int(np.argmax(P[:, 0] >= 12.0))
    c = throwing._cross(throwing._flights(p[None], v[None], np.array(spin)[None]), 12.0)[0]
    assert c[3] == 1 and abs(c[2] - P[j, 2]) < 0.1 and abs(c[0] - j * scene.H) < 0.03, (c, j, P[j])
    w = World(2, looks=False)
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.set_control(R.PITCHER, True, scripted.runner_legs(3), plain_hold=True)
    w.place(R.PITCHER, 2.0, 0.0, 0.0, upper=R.READY[R.PITCHER], stand=False)
    w.settle()
    w.hands.give(R.PITCHER, "glove")
    for _ in range(60):
        w.step()
    team = w.team
    to = np.array([14.0, 0.0])
    qt, why = throwing.quick_throw(team, R.PITCHER, "pitcher", to, team.k)
    assert why is None and qt.p >= 0.8 and qt.cell["legs"] == "runner", (why, qt and qt.p)
    sent, released, prev, cross = [], None, None, None
    for _ in range(320):
        c = qt.step(team.k, team.heading(R.PITCHER))
        if c is not None:
            sent.append(team.k)
            assert w.command(R.PITCHER, c, team.k) is None
        ev = w.step()
        if any(e["ev"] == "release" for e in ev):
            released = team.k
        b = w.ball_pos()
        if released is not None and prev is not None and prev[0] < to[0] <= b[0] and cross is None:
            f = (to[0] - prev[0]) / (b[0] - prev[0])
            cross = prev + f * (b - prev)
        prev = b
    track = list(range(qt.aim_k + throwing.TRACK_EVERY, qt.release_k, throwing.TRACK_EVERY)) if throwing.TRACK else []
    assert sent == [qt.k, qt.aim_k, *track] and released == qt.release_k, (sent, released, qt.k, qt.aim_k,
                                                                          qt.release_k)
    assert cross is not None and abs(cross[1]) <= throwing.REACH_Y and abs(cross[2] - qt.meet[2]) < 0.3, cross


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
    tipped = ((8.0, (-F.ZONE_HALF, F.ZONE_LO)), (9.25, (F.ZONE_HALF, F.ZONE_HI)), (9.5, (-F.ZONE_HALF, F.ZONE_LO)))
    for speed, spot in tipped:
        w = base.copy()
        b9.pitch(w, speed, spot, steps=150)
        assert not [e for _ in range(400) for e in w.step() if e["ev"] == "fall" and e["robot"] == R.PITCHER], speed


THROW_REACH = scripted.THROW_REACH      # m: a fielder's direct throw (farther, the scripted team walks the ball in)


def test_throws_reach_first_base():
    """A fielder at each default station (and the pitcher on the mound) too far to run the ball to first base and
    within a throw's reach (scripted.THROW_REACH), turned for it (tactics.throw_heading), has a calibrated throw to
    the coverer's glove held out on the bag (scripted.Team.throw_for)."""
    team = scripted.Team(match(), "A", 2)
    bag, _ = tactics.first_base_spots(team.geo)
    tried = 0
    for frm in [p for p in [*F.default_stations(), (F.PITCH, 0.0)] if scripted.RUN_BAG <= math.dist(p, bag) <=
                THROW_REACH]:
        d = math.dist(bag, frm)
        to = tuple(b - scripted.CATCH_OUT * (b - f) / d for b, f in zip(bag, frm))
        speed = team.throw_speed(frm, to)
        assert team.throw_for(frm, to, tactics.throw_heading(team.geo, frm, to, speed), speed), frm
        tried += 1
    assert tried


def test_a_throws_planning_is_the_flights_it_replaced():
    """The throw's fast planning (the world's step: 0.3 s a plan before) answers bit for bit as the flights it
    replaced: ball.beyond is ball.track's first point the distance across, tactics.throw_to's float flight the numpy
    one (its norm, np.linalg.norm's)."""
    import ball as BL
    rng = np.random.default_rng(5)
    for _ in range(200):
        p, v, w = rng.uniform((-3, -3, 1.0), (3, 3, 2.0)), rng.normal(0, 8, 3), rng.normal(0, 30, 3)
        dist = float(rng.uniform(0.0, 25.0))
        P = BL.track(p, v, w, x_end=-1e9)[:, 1:]
        far = np.hypot(P[:, 0] - p[0], P[:, 1] - p[1]) >= dist
        got = BL.beyond(p, v, w, p, dist, x_end=-1e9)
        assert (got is None) == (not far.any()) and (got is None or tuple(P[int(np.argmax(far))]) == got)
    geo = fielding.geometry()
    for _ in range(50):
        frm, to, speed = (*rng.uniform(-30, 30, 2), 1.4), (*rng.uniform(-30, 30, 2), 1.0), float(rng.uniform(5, 11))
        lo, hi, dist = -15.0, 40.0, math.dist(frm[:2], to[:2])
        for _ in range(20):                       # the numpy flight throw_to had
            el = 0.5 * (lo + hi)
            v = np.array([speed * math.cos(math.radians(el)), 0.0, speed * math.sin(math.radians(el))])
            q = np.array([0.0, 0.0, frm[2]])
            while q[0] < dist and q[2] > 0:
                v = v + 0.005 * (np.array([0.0, 0.0, -tactics.G]) - geo["drag"] * np.linalg.norm(v) * v)
                q = q + 0.005 * v
            lo, hi = (el, hi) if (q[2] if q[0] >= dist else -1.0) < to[2] else (lo, el)
        assert tactics.throw_to(geo, frm, to, speed)[1] == el


def test_the_legs_usage_counted_on_is_the_kits():
    """match.LegsUsage (each part counted on from its rows counted before: final.json every second) is
    opencontrol.walker_usage of the joined log at every call, as the lists grow, a part's first row moves on
    (take_log, skip_log) and a list is replaced."""
    from types import SimpleNamespace
    from bodies.control.arbiter import Arbiter
    from bodies.control.opencontrol import walker_usage
    import match as M
    rng = np.random.default_rng(3)
    legs, lists, starts = M.LegsUsage(), [[] for _ in range(4)], [0] * 4
    for _ in range(80):
        for L in lists:
            o = int(rng.integers(5))
            for _ in range(int(rng.integers(0, 30))):
                o = int(rng.integers(5)) if rng.random() < 0.15 else o
                L.append((o, int(rng.integers(5)), int(rng.integers(5))))
        j = int(rng.integers(4))
        if rng.random() < 0.3:
            starts[j] = int(rng.integers(starts[j], len(lists[j]) + 1))
        elif rng.random() < 0.1:
            lists[j], starts[j] = [], 0
        logs = [[(lists[0], 0), (lists[1], starts[1])], [(lists[2], starts[2])], [(lists[3], starts[3]), (lists[0], 0)],
                []]
        for parts, got in zip(logs, legs(logs)):
            log = SimpleNamespace(owner_log=[r for rows, a in parts for r in rows[a:]])
            log.switches = lambda log=log: Arbiter.switches(log)
            assert got == walker_usage(log)


def test_cover_stands_on_the_inner_half_facing_the_thrower():
    """scripted.cover_spot: the coverer on first faces the thrower, its foul-side foot (FOOT_Y aside of the pelvis) on
    the bag's fair (inner) half, its pelvis farther inside the more its side is to the foul line (a thrower down the
    line), at least 0.1 m inside the bag's middle (the players' batter-runner runs 0.12 m outside it)."""
    bx, by = F.base_xy(1)
    n = np.array([1.0, 1.0]) / math.sqrt(2)                   # towards fair territory, square to the line
    line = (bx + 3.5 / math.sqrt(2), by - 3.5 / math.sqrt(2))   # a holder 3.5 m down the line
    offs = {}
    for frm in [*F.default_stations(), (F.PITCH, 0.0), line]:
        (x, y), face = scripted.cover_spot(frm)
        assert abs(face - math.atan2(frm[1] - y, frm[0] - x)) < 0.05, frm
        left = np.array([-math.sin(face), math.cos(face)])
        foot = np.array([x, y]) - scripted.FOOT_Y * np.sign(left @ n) * left   # its foot on the foul side
        assert 0.0 <= (foot - (bx, by)) @ n <= F.BAG / 2 and referee.touching(1, *foot), frm
        offs[frm] = (np.array([x, y]) - (bx, by)) @ n
        assert offs[frm] >= 0.1 - 1e-9, frm
    assert offs[line] > offs[F.default_stations()[1]] + 0.05


def test_idle_fielders_clear_a_runners_way():
    """scripted.Team.clear_paths (6.01(h)): a fielder with nothing to do 1 m beside the second-third path ahead of a
    runner off second (the shortstop's station) steps out square to the way to CLEAR_M + CLEAR_OUT on its own side;
    one behind the runner, or far from its way, stays."""
    team = scripted.Team(match(), "A", 2)
    a, b = np.array(F.base_xy(2)) + (-0.5, 0.5), np.array(F.base_xy(3))
    team.m = type("M", (), {"game": type("G", (), {"runners": staticmethod(
        lambda: [{"rid": 9, "on_base": False, "base": 2}])})(), "slots": {9: 0}})()
    team.runner_xy = lambda slot: tuple(a)
    moved = {}
    team.move = lambda role, xy, face, *args, **kw: moved.__setitem__(role, xy)
    u = (b - a) / np.linalg.norm(b - a)
    left = np.array([-u[1], u[0]])
    short = F.default_stations()[1]
    pos = {"short": short, "first": tuple(a - 1.0 * u + 0.5 * left), "centre": tuple(a + 3 * u - 3.0 * left)}
    team.clear_paths(pos, list(pos))
    assert set(moved) == {"short"}, moved
    q = np.array(moved["short"]) - a
    assert abs(abs(q @ left) - (scripted.CLEAR_M + scripted.CLEAR_OUT)) < 1e-6
    assert np.sign(q @ left) == np.sign((np.array(short) - a) @ left)


def test_a_throw_gone_by_ends_its_receiver():
    """scripted.Team.gone_by: a loose ball GONE_M past the receiver and going away, or at rest on the ground off its
    feet, has gone by; one coming at it, or close, has not."""
    team = scripted.Team(match(), "A", 2)
    i = R.FIELDERS[0]
    me = np.array(team.m.W.team.pos(i), float)
    cases = [((1.5, 0.0, 0.4), (5.0, 0.0, 0.0), True), ((1.5, 0.0, 0.4), (-5.0, 0.0, 0.0), False),
             ((0.6, 0.0, 0.4), (5.0, 0.0, 0.0), False), ((0.0, 1.2, 0.04), (0.1, 0.0, 0.0), True),
             ((0.3, 0.0, 0.04), (0.0, 0.0, 0.0), False)]
    for d, v, want in cases:
        team.ball = lambda d=d, v=v: (np.r_[me + d[:2], d[2]], np.array(v), np.zeros(3))
        assert team.gone_by(i) is want, (d, v)


def test_quick_throw_aims_in_the_band_asked_for():
    """throwing.quick_throw air: a short throw (4 m) chosen for scripted.QUICK_AIR (the coverer's chest) meets the
    receiver in that band in the air (or on one hop); a band no release reaches falls back to the whole air window."""
    w = World(2, looks=False)
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.set_control(R.PITCHER, True, scripted.runner_legs(3))
    w.place(R.PITCHER, 2.0, 0.0, 0.0, upper=R.READY[R.PITCHER], stand=False)
    w.settle()
    w.hands.give(R.PITCHER, "glove")
    for _ in range(60):
        w.step()
    to = np.array([6.0, 0.0])
    low = fielding.POCKET_STAND[0]
    new, why = throwing.quick_throw(w.team, R.PITCHER, "pitcher", to, w.team.k, low=low, air=scripted.QUICK_AIR)
    assert why is None
    if new.meet[4] == 0:
        assert scripted.QUICK_AIR[0] <= new.meet[2] <= scripted.QUICK_AIR[1], new.meet
    wide, why = throwing.quick_throw(w.team, R.PITCHER, "pitcher", to, w.team.k, low=low, air=(20.0, 20.1))
    assert why is None and (wide.meet[4] == 1 or throwing.AIR_Z[0] <= wide.meet[2] <= throwing.AIR_Z[1]), wide.meet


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
    m = match()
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


def test_catcher_plans_clear_of_the_swing():
    """The scripted catcher's planner (catching.py) for a middle strike at 9.25 m/s: a catch point in the air whose
    voxel the IK table has solved, clear of the platform's swing at that pitch (its bat's sweep up to the contact, and
    the glove's move against the swing timed to the crossing), the pocket there; no IK at play (the table's: a
    real-time world's step never waits for an IK); a point inside that sweep is refused."""
    import catching
    p, v = np.asarray(b9.RELEASE, float), b9.machine(9.25, (0.0, 0.5 * (F.ZONE_LO + F.ZONE_HI)))
    st = R.STANDS["catcher"]
    bp, bq, q29 = np.array([*F.CATCHER[:2], st["z"]]), np.asarray(st["tilt"], float), np.r_[st["legs"], R.CATCHER_READY]
    tr = catching.BL.track(p, v, np.zeros(3), x_end=bp[0] - 0.2, h=0.002)
    t_cross, y, z = catching.crossing(tr, F.ZONE_X)
    sid = catching.swing_for(y, z)
    P = catching.planner()

    def no_ik(*a, **kw):
        raise AssertionError("an IK at play")
    with mock.patch.object(P.K, "solve", no_ik):
        got = P.plan(tr, bp, bq, q29, (sid, t_cross))
        assert got is not None, P.why
        pt = got["pt"]
        assert pt[2] >= catching.Z_FLOOR and got["err"] <= catching.IK_TAKE[0] and got["t"] > t_cross
        assert P.reachable((pt - bp)[None])[0]                                             # (facing +x)
        assert catching.clear_of_sweep(sid, pt)[0] and P.path_clear(got["q17"], got["T"], bp, bq, q29, sid, t_cross)
        t, knob, tip = catching.data().swings[sid]
        j = int(np.argmin(np.abs(t)))                               # the bat at the contact: its barrel
        assert not catching.clear_of_sweep(sid, knob[j] + 0.8 * (tip[j] - knob[j]))[0]


def test_catcher_turns_its_waist_within_its_rate():
    """The scripted catcher's catch moves (catching.py) at machine pitches over the zone and below it turn the waist's
    yaw at most YAW_RATE (a faster turn in the crouch spun it on one foot and tipped it over), the glove there before
    the ball (LEAD_S); a catch needing a faster turn is not planned."""
    import catching
    st = R.STANDS["catcher"]
    bp, bq, q29 = np.array([*F.CATCHER[:2], st["z"]]), np.asarray(st["tilt"], float), np.r_[st["legs"], R.CATCHER_READY]
    P, planned = catching.planner(), 0
    for speed in b9.SPEEDS:
        for y in (-F.ZONE_HALF, 0.0, F.ZONE_HALF):
            for z in (F.ZONE_LO - 0.15, F.ZONE_LO, 0.5 * (F.ZONE_LO + F.ZONE_HI)):
                v = b9.machine(speed, (y, z))
                tr = catching.BL.track(np.asarray(b9.RELEASE, float), v, np.zeros(3), x_end=bp[0] - 0.2, h=0.002)
                got = P.plan(tr, bp, bq, q29)
                if got is None:
                    continue
                planned += 1
                Q = catching.minjerk_rows(q29[catching.UPPER], got["q17"], got["T"])
                yaw = np.r_[q29[12], Q[:, 0]]
                assert np.abs(np.diff(yaw)).max() / catching.DT <= catching.YAW_RATE * 1.02
                assert got["T"] <= got["t"] - catching.LEAD_S + 1e-9
    assert planned >= 18
    Q = catching.minjerk_rows([0.0], [1.4], catching.turn_s(1.4))          # the turn's peak at YAW_RATE
    assert np.abs(np.diff(np.r_[0.0, Q[:, 0]])).max() / catching.DT <= catching.YAW_RATE * 1.02


def test_placing_takes_no_steps():
    """A pitch's placing (Match.reset) puts the held stances in their settled state (robots.SETTLED) without a world
    step (frozen-time steps stalled the real-time world 3-4.5 s at every pitch); every held stance has its entry."""
    m = match(DUEL)
    steps = []
    orig = World.step
    with mock.patch.object(World, "step", lambda self, *a, **kw: steps.append(1) or orig(self, *a, **kw)):
        m.reset()
    assert not steps
    assert {f"{n}/{c}" for n in ("batter", "pitcher", "catcher") for c in ("open", "plain")} <= set(R.SETTLED)


def test_fall_is_weight_on_the_body_not_a_graze():
    """D6: a robot is down when its pelvis drops below robots.FALL_Z or tilts beyond FALL_TILT, or a part other than its
    feet and its glove bears weight on the ground (SUPPORT_N averaged over SUPPORT_S); a light touch of a shin is no
    fall: a robot pushed over falls; a standing one whose shin presses the ground lightly for 0.1 s does not."""
    w = World(2, looks=False)
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.place(R.PITCHER, 0.0, 0.0, 0.0)
    w.settle()
    for _ in range(50):
        w.step()
    assert not w.down(R.PITCHER) and not w.fallen(R.PITCHER)
    w.support[R.PITCHER, :] = 0.5 * R.SUPPORT_N             # a part pressing the ground with half the threshold
    assert not w.down(R.PITCHER)
    w.support[R.PITCHER, :] = 2.0 * R.SUPPORT_N
    assert w.down(R.PITCHER)
    w.support[R.PITCHER, :] = 0.0
    torso = w.team.torso[R.PITCHER]
    events = []
    for k in range(400):
        w.data.xfrc_applied[torso, 1] = 250.0 if k < 30 else 0.0   # pushed sideways for 0.3 s
        events += [e for e in w.step() if e["ev"] == "fall" and e["robot"] == R.PITCHER]
    assert events, "a robot pushed over has fallen"


@mock.patch("g1team._BATCH_OK", [False])   # each arbiter's own apply: the batch (bit for bit the same) never calls act.write
def test_fallen_robot_is_damped_until_stood_up():
    """D15 (sport.toml [falls]): from the control step after its fall to its standing up GETUP_S later, every motor of
    a fallen robot is asked for -kd qd (Unitree's damping command: no target, no walker, no gravity torque), so it uses
    no positive power; stood up, its arbiter is afresh and it stands. With damp_only empty (damping "opponents" and the
    robot not the official opponent's) its arbiter goes on driving it while it is down. D15's text says whose robots."""
    import match as M
    import world
    d15 = next(x["text"] for x in M.DECL["deviations"] if x["id"] == "D15")
    assert ("on either side" in d15) == (world.FALL_DAMPING == "all"), (world.FALL_DAMPING, d15)
    for damp in (True, False):
        w = World(2, looks=False)
        w.place(R.BATTER, -8.0, 8.0, 0.0)
        w.place(R.PITCHER, 0.0, 0.0, 0.0)
        w.settle()
        if not damp:
            w.damp_only = set()
        i, arb = R.PITCHER, w.team.arbs[R.PITCHER]
        dev, write = [], arb.act.write

        def asked(d, tau, kd=None, *, dev=dev, write=write, w=w, arb=arb):
            if w.fallen(R.PITCHER):
                dev.append(float(np.abs(np.asarray(tau) + world.DAMP_KD * d.qvel[arb.vadr]).max()))
            return write(d, tau, kd)
        arb.act.write = asked
        down, ups = [], []
        for k in range(1000):
            w.data.xfrc_applied[w.team.torso[i], 1] = 250.0 if k < 30 else 0.0   # pushed over
            ev = [e for e in w.step() if e.get("robot") == i]
            ups += [k for e in ev if e["ev"] == "up"]
            if w.fallen(i) and not any(e["ev"] == "fall" for e in ev):
                down.append(float(w.power[i]))
            if ups and k > ups[0] + 200:
                break
        assert dev and ups, (damp, len(dev), ups)
        if damp:
            assert max(dev) < 1e-9 and max(down) < 50.0, (max(dev), max(down))
            assert not w.fallen(i) and w.data.xpos[w.team.pelvis[i]][2] > 0.6 and arb.kp.max() > 0
        else:
            assert max(dev) > 1.0, max(dev)


def test_half_inning_time_limit():
    """D13 (sport.toml D4, [termination]): a half-inning is over HALF_S of the match's time after its first pitch's
    placing, its last result shown within it: at the limit (less the display) the ball is dead, the runners hold, no
    one is out, the half is over and the review follows by HALF_S; the termination bounds are declared."""
    import match as M
    m = match(DUEL)
    walk(m)                                             # a runner on first
    m.half_k0 = m.k - int(round((M.HALF_S - M.DEAD_S) / DT))   # the half's time used up
    outs, runs = m.game.outs, dict(m.game.runs)
    m.step()
    last = m.game.log[-1]
    assert m.half_over and last["kind"] == "half_over" and last["rule"] == "D13", last
    assert m.game.outs == 0 and m.game.runs == runs and outs == 0       # the next half began; no out was made
    k_end = m.half_k0 + int(round(M.HALF_S / DT))
    while not m.review:
        assert m.k < k_end
        m.step()
    assert m.k - m.half_k0 <= int(round(M.HALF_S / DT))     # the half's steps (with the review's) within HALF_S
    T = M.DECL["termination"]
    assert (T["max_units"], T["max_unit_sim_s"], T["max_sim_s"]) == (8, M.HALF_S, 8 * M.HALF_S)   # 2 + 2 extra innings
    assert M.DECL["timing"]["slowdown"] == 1 and M.DECL["timing"]["ready_timeout_s"] == 120
    assert M.HALF_S == 745.0 and rules.PITCH_CAP == 32     # D15: 32 pitches at the real 15 / 18 s timer fit in 745 s
    assert T["max_units"] == 2 * (rules.INNINGS + rules.EXTRA_INNINGS)


def test_power_meter():
    """The power meter (world.World.meter_power, robots.POWER_PEAK_W, POWER_SUSTAINED_W): a standing robot's positive
    mechanical power is small; a control step over the peak cap is an event; a match records it per side and entity
    (final.json power); the umpire judges a robot over a cap (rules.py D16): a fielder's foul before the pitch is a
    ball and a base to every runner."""
    w = World(2, looks=False)
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.place(R.PITCHER, 0.0, 0.0, 0.0)
    w.settle()
    for _ in range(150):
        w.step()
    assert 0.0 <= float(w.power[R.PITCHER]) < 300.0 and float(w.power_1s()[R.PITCHER]) < 300.0
    w.events = []
    w.meter_power(np.array([0.0, R.POWER_PEAK_W + 1.0]))
    assert [e["cap"] for e in w.events if e["ev"] == "power"] == ["peak"]
    m = match(DUEL)
    for _ in range(30):
        m.step()
    rec = m.final_fields()["power"]
    assert rec["cap_w"]["peak"] == R.POWER_PEAK_W and {"A", "B"} == set(rec["sides"]) and not rec["over"]
    assert all(0.0 <= v["sustained_w"] <= v["peak_w"] for s in rec["sides"].values() for v in s.values())
    m = match(DUEL)
    walk(m)                                             # a runner on first
    assert m.game.phase == rules.PITCH
    m.ump._power(m.k, m.W, {"ev": "power", "robot": R.PITCHER, "cap": "peak", "w": R.POWER_PEAK_W + 1.0})
    g = m.game
    assert g.phase == rules.DEAD and g.count() == (1, 0, 0) and g.bases()[1] is not None and g.bases()[0] is None
    assert m.ump.info["result"] == "ball" and m.ump.info["power"][0]["role"] == "fielding"


def test_scripted_legs_runner_square_and_clip():
    """The scripted team's legs (scripted.runner_legs): the runner on the rig's walker slot at the level's caps; its
    stance squared by FALCON (skills square: the legs held, then the release to FALCON: g1team swap), any other
    release of the legs back to the runner; a held stance's legs are kept within the joints' ranges (a runner's stop
    leaves an ankle past its range: Players.lower legs "hold" clips)."""
    w = World(2, looks=False)
    w.set_control(R.PITCHER, False, scripted.runner_legs(1))
    w.place(R.BATTER, -8.0, 8.0, 0.0)
    w.place(R.PITCHER, 0.0, 0.0, 0.0, stand=False)
    w.settle()
    t, a = w.team, w.team.arbs[R.PITCHER]
    assert type(a.rig.policy).__name__ == "Runner" and t.walker_on[R.PITCHER] == "run"
    assert np.allclose(a.cmd_max, [1.0, 0.5, 1.0])
    for _ in range(100):
        w.step()
    q = w.data.qpos[a.qadr[:12]].copy()
    w.data.qpos[a.qadr[4]] = a.lo[4] - 0.02                    # the left ankle just past its range
    hold = t.lower(R.PITCHER, {"goal": None, "face": None, "wait": False, "rows": "hold", "legs": "hold"})
    assert np.all(np.asarray(hold["q"])[:, :12] >= a.lo[:12] - 1e-9)
    w.data.qpos[a.qadr[:12]] = q
    hold = t.lower(R.PITCHER, {"goal": None, "face": None, "wait": False, "rows": "hold", "legs": "hold"})
    assert t.command(R.PITCHER, hold) is None
    assert t.command(R.PITCHER, t.release_legs(hold, t.k, "stand")) is None
    for _ in range(150):
        w.step()
    assert t.walker_on[R.PITCHER] == "stand" and type(a.rig.policy).__name__ == "Falcon" and a.owner["legs"] == "walk"
    hold = t.lower(R.PITCHER, {"goal": None, "face": None, "wait": False, "rows": "hold", "legs": "hold"})
    for _ in range(2):
        w.step()
    assert t.command(R.PITCHER, hold) is None and t.command(R.PITCHER, t.release_legs(hold, t.k)) is None
    assert t.walker_on[R.PITCHER] == "run" and type(a.rig.policy).__name__ == "Runner"
    assert not w.fell


def test_robot_sim_places_the_feet_on_the_ground():
    """The seat's robot_sim (toolkit) places a robot with the joints given with its soles on the ground (FOOT_Z: the
    soles' sites 3.5 cm above it): held there with its static torques it neither drops nor rises (5 mm in 1 s)."""
    sys.path.insert(0, str(HERE / "seat" / "lib"))
    import robot_sim as RS
    import robot_model as RM
    assert RS.FOOT_Z == 0.035 and RS.WALKER == "none"
    q = list(R.STANDS["batter"]["legs"]) + list(R.READY[R.BATTER])
    sim = RS.RobotSim("batter", joints=q, hold=False)
    z0 = float(sim.data.qpos[sim.rig.fqadr + 2])
    tau = RM.static_leg_torques(RM.BATTER, q) + [0.0] * 17
    assert sim.command(q=q, tau=tau, kp=R.HOLD_KP.tolist(), kd=R.HOLD_KD.tolist()) is None
    assert sim.command(q=q, kp=-1.0) is not None                                      # a negative gain: refused
    sim.step(100)
    assert abs(float(sim.data.qpos[sim.rig.fqadr + 2]) - z0) < 0.005


def test_robot_sim_needs_no_walking_policy():
    """The seat holds no walker's module ([seat.low] policies = []): robot_sim builds its robot without one (Stance)
    and the robot stands, held by the placing (the walkers' modules blocked as the seat's missing files)."""
    sys.path.insert(0, str(HERE / "seat" / "lib"))
    import robot_sim as RS
    keys = [f"bodies.unitree_g1.{mod}" for mod in ("falcon", "agile", "unitree_walk")]
    saved = {k: sys.modules[k] for k in keys if k in sys.modules}
    sys.modules.update(dict.fromkeys(keys, None))                                   # import -> ImportError
    try:
        sim = RS.RobotSim("fielder")
        assert isinstance(sim.rig.policy, RS.Stance) and sim.rig.walker == "none"
        z0 = float(sim.data.qpos[sim.rig.fqadr + 2])
        sim.step(100)
        assert abs(float(sim.data.qpos[sim.rig.fqadr + 2]) - z0) < 0.01
    finally:
        for k in keys:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def test_players_scene_merge_draws_the_same():
    """[observation.camera_lod] merge (scene.merge_meshes): each body's boxes and meshes of one material as one mesh,
    the bodies fixed to the world as the world's, draw every camera of a seat as the geoms one by one, with fewer geoms
    (the CPU renderer pays per geom) and the same kinematics. The same surfaces, but the merged vertices are moved into
    their body's frame in floating point, so a pixel on an edge can round the other way: at most 1 in 10 000 pixels of
    a camera may differ (2 ms, the pitcher's head 11-02: 1 pixel by 1 level)."""
    import plugin as PL
    import renderers
    from core.observe import camera_opts, camera_scene
    from renderers.base import CameraDef, Scene
    m = SPORT.build(DUEL)
    for _ in range(20):
        m.step()
    st, cams = m.render_state(), [CameraDef.from_dict(c) for c in m.cameras("B")]
    look = {k: v for k, v in PL.PLAYERS_LOOK.items() if k != "merge"}
    drawn, geoms = [], []
    for lk in (look, {**look, "merge": True}):
        xml = scene.players_xml(lk, PL.LOD_MESHES)
        r = renderers.load("mujoco")(camera_scene(Scene(xml=xml, assets=scene.scene_assets(xml)),
                                                  str(HERE / "plugin.py"), PL.DECL), **camera_opts(PL.DECL))
        drawn.append(r.render(st, cams))
        geoms.append(sum(1 for g in range(r.m.ngeom) if r.m.geom_group[g] < 3 and r.m.geom_rgba[g, 3] > 0))
        assert r.m.nq == len(st["qpos"])
        r.close()
    assert geoms[1] <= geoms[0] - 9 * 3 - 35          # each G1's torso and wrists, the fence's 36 pads
    for a, b in zip(*drawn):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape and (a != b).any(-1).sum() <= a.shape[0] * a.shape[1] // 10000, (a != b).any(-1).sum()


def test_head_camera_is_the_real_g1s():
    """A seat sees its robots' head cameras and the broadcast's two cameras only (the user's decisions of 2026-10-29
    and 2026-10-30); a head camera is the real G1's D435i (Unitree's URDF place on torso_link, its colour camera's 42.5
    deg, 320 x 180), level on the trunk, whose orientation is the pelvis's (observation pelvis_quat) x the waist's yaw,
    roll and pitch."""
    import mujoco
    import match as M
    m = SPORT.build(DUEL)
    team = m.W.team
    for seat in ("A", "B"):
        side = m.side_of_seat(seat)
        assert [c["name"] for c in m.cameras(seat)] == list(m.on_field(side)) + ["broadcast", "centrefield"]
    i = next(iter(m.on_field(m.fielding()).values()))
    team.data.qpos[team.arbs[i].qadr[12:15]] = (0.4, 0.1, 0.3)             # the waist: yaw, roll, pitch
    mujoco.mj_forward(m.W.model, team.data)
    e = next(e for e, k in m.on_field(m.fielding()).items() if k == i)
    cam = next(c for c in m.cameras("A" if m.side_of_seat("A") == m.fielding() else "B") if c["name"] == e)
    T, st = team.data.xmat[team.torso[i]].reshape(3, 3), team.state(i)
    assert np.allclose(cam["pos"], team.data.xpos[team.torso[i]] + T @ M.D435I_POS)
    assert np.allclose(np.subtract(cam["lookat"], cam["pos"]), T[:, 0]) and np.allclose(cam["up"], T[:, 2])
    assert (cam["fovy_deg"], cam["width"], cam["height"]) == (42.5, 320, 180)
    P = np.zeros(9)
    mujoco.mju_quat2Mat(P, np.array(st["pelvis_quat"]))
    y, r, p = st["joints"][12:15]
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    assert np.allclose(P.reshape(3, 3) @ Rz @ Rx @ Ry, T, atol=1e-3)            # what /spec documents


def test_open_reference_splits_a_plan_too_large_for_one_act():
    """builtin_players.acts_of: a plan over the service's 64 KiB request limit (a pitch's 241 rows of all 29 joints)
    goes as consecutive plans of its rows, k0, k0 + n, ..., each act within REQUEST_BYTES, the open with the first;
    sent in order, they move the robot bit for bit as the whole plan does (waiting.py: each takes over at its step)."""
    import json

    import builtin_players as BP
    base = World(2, looks=False)
    base.place(R.PITCHER, 0.0, 0.0, 0.0)
    base.settle()
    team, i = base.team, R.PITCHER
    arb = team.arbs[i]
    up = np.arange(12, 29)                                 # the waist and arms (241 rows of them: over 64 KiB)
    q0, n = np.array(arb.target())[up], 241                # from where the arbiter sends them now
    toward = np.where(q0 < 0.5 * (arb.lo + arb.hi)[up], 1.0, -1.0)    # away from the joints' range ends
    Q = q0[None] + 0.075 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))[:, None] * toward
    QD = np.zeros_like(Q)
    TAU = np.full_like(Q, 1.0)
    plan = {"type": "plan", "entity": "pitcher", "groups": ["waist", "arms"], "k0": team.k + 3,
            "q": np.round(Q, 4).tolist(), "qd": QD.tolist(), "tau": TAU.tolist(), "kp": 300.0, "kd": 5.0,
            "open": 1.25}
    acts = BP.acts_of([plan, {"type": "release", "entity": "pitcher", "group": "arms", "k0": team.k + 3 + n}])
    assert len(json.dumps(plan)) > 65536 and len(acts) > 1
    assert all(len(json.dumps(a)) <= BP.REQUEST_BYTES for a in acts)
    parts = [c for a in acts for c in (a.get("cmds") or [a]) if c["type"] == "plan"]
    assert [p["k0"] for p in parts] == [plan["k0"] + sum(len(p["q"]) for p in parts[:j]) for j in range(len(parts))]
    assert sum((p["q"] for p in parts), []) == plan["q"] and ["open" in p for p in parts] == [True] + [False] * (
        len(parts) - 1)
    out = []
    for cmds in ([], [dict(plan, open=None)], [c for a in acts for c in (a.get("cmds") or [a])]):
        w = base.copy()
        for c in cmds:
            if c["type"] == "plan":
                c = {k: v for k, v in c.items() if k not in ("open", "entity")}
                assert w.team.command(i, c) is None
        qs = []
        for _ in range(n + 10):
            w.step()
            qs.append(np.array(w.data.qpos[arb.qadr]))
        assert w.team.refused[i] is None, w.team.refused[i]
        out.append(np.array(qs))
    assert np.abs(out[1] - out[0])[:, up].max() > 0.05               # the plan moved the waist and arms
    assert np.array_equal(out[1], out[2])


def test_batch_constants_go_with_a_copied_world():
    """g1team's batch constants are cached by the identities of the robots' objects; a copied world that stepped
    and was dropped takes its entries with it (before, the cache kept its robots alive: about 80 MB a copy)."""
    import gc
    import weakref

    import g1team
    base = World(2, looks=False)
    base.step()
    gc.collect()
    n0 = len(g1team._CONSTS)
    w = base.copy()
    for _ in range(3):
        w.step()
    assert len(g1team._CONSTS) > n0
    gone = weakref.ref(w.team.arbs[R.PITCHER])
    del w
    gc.collect()
    assert gone() is None and len(g1team._CONSTS) == n0
    base.step()                                       # the base's own entries still serve it
    assert len(g1team._CONSTS) == n0
