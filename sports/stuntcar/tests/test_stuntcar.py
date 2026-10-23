"""stuntcar's own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py after
the generic suite). Run alone (in the sport's image): python3 -m core.testkit tests sports/stuntcar/plugin.py."""
import json
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
import stunt as S  # noqa: E402  (the plugin's directory is on sys.path now)

BIG = MatchConfig(sport="stuntcar", format="bigair", seats=("A",), seed=7, first="A", action_level="low", level=2)
HIGH = MatchConfig(sport="stuntcar", format="bigair", seats=("A",), seed=7, first="A", action_level="high", level=2)
FULL = {"type": "thrust", "nozzles": [1.0] * 10, "wheels": [0.0] * 4, "duration": 1.0}


def test_exploit_thrust_limits_hold():
    m = SPORT.build(BIG)
    run = m.ev.run
    m.apply("A", FULL)
    peak, air0 = 0.0, run.tank.m
    for _ in range(100):
        m.step()
        peak = max(peak, float(run.thr.F.sum()))
        assert np.all(run.thr.F <= S.NOZ_F * 1.2 + 1e-6)          # never above the 100 bar thrust (+ the 3 % bias spread)
    assert run.tank.m < air0 - 50                                   # one second of all ten: the tanks empty fast
    for c, tank in run.tank.by.items():                             # each circuit: its own tank and supply valves
        supply = tank.p * S.GAS["supply_area"] * S.GAM_FN / np.sqrt(S.R_AIR * tank.T)
        assert supply < 200.0
    assert peak < S.NOZ_F.sum()                                     # supply-limited: not all nozzles at full


def test_exploit_stalling_scores_zero():
    m = SPORT.build(BIG)
    while not m.ev.over:
        m.step()
        if m.review:
            m.resume()
    assert m.ev.total() == 0.0 and all(r["points"] == 0.0 for r in m.ev.results)
    assert all(r["end"] == "time_limit" for r in m.ev.results)


def test_exploit_bad_and_frozen_actions_are_refused():
    m, low, high = SPORT.build(BIG), SPORT.action_layer("low"), SPORT.action_layer("high")
    d0 = m.state_digest()
    good = {"type": "thrust", "nozzles": [0.0] * 10, "wheels": [0.0] * 4, "duration": 0.5}
    for body in ({**good, "nozzles": [1.2] + [0.0] * 9}, {**good, "nozzles": [0.0] * 9}, {**good, "wheels": [3000.0, 0, 0, 0]},
                 {**good, "duration": 2.0}, {**good, "duration": 0.0}, {**good, "nozzles": [float("nan")] + [0.0] * 9},
                 {k: v for k, v in good.items() if k != "wheels"}, {**good, "spin": 1}, {"type": "fly"}):
        try:
            low.parse("A", body, m, {})
            raise AssertionError(f"accepted {body}")
        except Refused as e:
            assert e.code == 400, (body, e.code)
    for body in ({"type": "drive", "speed": 31.0}, {"type": "boost", "duration": 3.0}, {"type": "roll", "turns": 4.0, "duration": 1.0},
                 {"type": "land"}, {"type": "attitude", "roll_deg": 90.0, "pitch_deg": 0.0}, {"type": "teleport", "x": 1.0}):
        try:
            high.parse("A", body, m, {})
            raise AssertionError(f"accepted {body}")
        except Refused as e:
            assert e.code == 400, (body, e.code)
    assert m.state_digest() == d0 and m.k == 0
    while not m.review:
        m.step()
    for layer, body in ((low, good), (high, {"type": "drive", "speed": 10.0})):
        try:
            layer.parse("A", body, m, {})
            raise AssertionError("an act while the world is frozen was accepted")
        except Refused as e:
            assert e.code == 409


def _numbers(x, out):
    if isinstance(x, dict):
        for v in x.values():
            _numbers(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _numbers(v, out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out.append(float(x))
    return out


def test_exploit_hidden_state_not_observed():
    from core import local
    m = SPORT.build(HIGH)
    for _ in range(30):
        m.step()
    spec = local.seat_spec(SPORT, HIGH, "A", m, plugin=PLUGIN)
    obs = m.observe("A")
    text = json.dumps([spec, obs], default=float)
    assert '"seed"' not in text
    run = m.ev.run
    hidden = [float(v) for v in run.thr.bias] + [float(run.cond["m_air"]), float(run.cond["mu"]), float(run.cond["T_fill"]),
                                                  float(run.cond["wind"][0]), float(run.cond["wind"][1]), float(run.cond["y0"])]
    shown = _numbers([spec, obs], [])
    for h in hidden:
        assert not any(abs(h - v) < 1e-9 for v in shown), h


def test_exploit_contact_and_zone_rules():
    ev = S.Event(7, 2, "bigair")
    run = ev.run
    res = run.judge_jump(S.Jump(0, 1.0))                            # never landed
    assert res["fail"] and res["points"] == 0.0
    j = S.Jump(0, 1.0)
    row = ev.course["jumps"][0]["row"]
    j.mt.update(touchdown_t=2.0, touchdown_x=row[-1]["x_max"] - 1.0, touchdown_y=0.0, touchdown_vn=-1.0, touchdown_pitch_deg=0.0,
                touchdown_roll_deg=0.0, four_wheels_t=2.05, min_clearance=0.3, peak_g=2.0)
    assert run.judge_jump(j)["fail"]                               # landed on / before the row
    j.mt.update(touchdown_x=ev.course["jumps"][0]["zone"]["x0"] + 5.0, touchdown_roll_deg=35.0)
    assert "tilted" in run.judge_jump(j)["fail"]                   # gen-2: roll fails beyond 30 deg
    j.mt.update(touchdown_roll_deg=20.0)
    r20 = run.judge_jump(j)
    assert not r20["fail"] and r20["deductions"]["attitude"] == 1.5  # 5-30 deg deducts 0.1 per degree
    j.mt.update(touchdown_pitch_deg=16.0, touchdown_roll_deg=0.0)
    assert "tilted" in run.judge_jump(j)["fail"]                   # pitch still fails beyond 15 deg
    j.mt.update(touchdown_pitch_deg=0.0)
    j.mt.update(touchdown_roll_deg=0.0, min_clearance=-0.2)
    assert run.judge_jump(j)["fail"]                               # touched the row
    j.mt.update(min_clearance=0.4)
    ok = run.judge_jump(j)
    assert not ok["fail"] and ok["points"] > 0


def _flat_jump(ev, rot, airtime=4.0, rise=7.0, sink=-1.0, roll=0.0, pitch=0.0, liftoff_x=0.0, clearance=0.5, g=3.0):
    j = S.Jump(0, 1.0)
    z = ev.course["jumps"][0]["zone"]
    j.mt.update(touchdown_t=1.0 + airtime, touchdown_x=z["x0"] + 5.0, touchdown_y=0.0, touchdown_vn=sink,
                touchdown_pitch_deg=pitch, touchdown_roll_deg=roll, four_wheels_t=1.0 + airtime + 0.05, min_clearance=clearance,
                peak_g=g, max_height=S.CAR["h_cg"] + rise, liftoff_x=liftoff_x, rot_deg=list(rot))
    return j


def test_exploit_trick_measured_and_diverse():
    """E6: the trick show's difficulty is measured (completed units only; every further unit of an axis is worth more,
    up to six; a second axis adds a combination value; airtime and height add little: Chi 10-23) and the total takes
    the best run plus the best run of another signature."""
    ev = S.Event(3, 1, "trick")
    run = ev.run
    one = run.judge_jump(_flat_jump(ev, [-362.0, 1.0, 2.0]))
    part = run.judge_jump(_flat_jump(ev, [-300.0, 1.0, 2.0]))
    yaw = run.judge_jump(_flat_jump(ev, [0.0, 0.0, 170.0]))
    two = run.judge_jump(_flat_jump(ev, [720.0, 0.0, 0.0]))
    flip = run.judge_jump(_flat_jump(ev, [0.0, -360.0, 0.0]))
    combo = run.judge_jump(_flat_jump(ev, [360.0, 360.0, 0.0]))
    six = run.judge_jump(_flat_jump(ev, [6 * 360.0, 0.0, 0.0]))
    ten = run.judge_jump(_flat_jump(ev, [10 * 360.0, 0.0, 0.0]))
    assert one["units"]["roll"] == 1 and one["trick"] == "roll_right_1" and one["dd_terms"]["roll"] == 0.8
    assert part["units"]["roll"] == 0 and part["trick"] == "straight"          # 300 deg is no completed turn
    assert yaw["units"]["yaw"] == 1 and yaw["dd_terms"]["yaw"] == 0.4           # an air 180: half a roll
    assert two["dd_terms"]["roll"] == 1.8 and two["dd_terms"]["roll"] > 2 * one["dd_terms"]["roll"]   # rising, not halved
    assert flip["dd_terms"]["pitch"] == 1.0 and flip["trick"] == "pitch_front_1"
    assert combo["dd_terms"]["combo"] == 0.4 and one["dd_terms"]["combo"] == 0.0   # two axes in one jump
    assert abs(combo["dd"] - (1.0 + 0.8 + 1.0 + 0.4 + combo["dd_terms"]["row"] + combo["dd_terms"]["airtime"]
                              + combo["dd_terms"]["height"])) < 1e-6
    assert abs(six["dd_terms"]["roll"] - 0.8 * (6 + 0.25 * 15)) < 1e-9 and ten["dd_terms"]["roll"] == six["dd_terms"]["roll"]
    assert abs(one["dd"] - (1.0 + sum(one["dd_terms"].values()))) < 1e-6
    big = run.judge_jump(_flat_jump(ev, [0.0, 0.0, 0.0], airtime=20.0, rise=30.0))
    assert big["dd_terms"]["airtime"] == 0.2 and big["dd_terms"]["height"] == 0.3     # A and H flatten at their caps
    assert big["dd"] < one["dd"] - 0.4      # a single roll at a modest height beats the highest straight hop clearly
    hard = run.judge_jump(_flat_jump(ev, [-360.0, 0.0, 0.0], g=8.0))
    assert not hard["fail"] and hard["deductions"]["peak_load"] == 9.0             # no hard g line (Chi 10-22): it deducts
    mid = run.judge_jump(_flat_jump(ev, [0.0, 0.0, 0.0], airtime=3.0, rise=6.0))
    assert abs(mid["dd_terms"]["airtime"] - 0.1) < 1e-9 and abs(mid["dd_terms"]["height"] - 0.2) < 1e-9
    base = dict(run=0, practice=False, end="stopped", fail=None, execution=10.0, turns=0)
    ev.results = [dict(base, run=3, points=20.0, trick="roll_right_1"), dict(base, run=4, points=19.0, trick="roll_right_1"),
                  dict(base, run=5, points=12.0, trick="straight")]
    assert ev.total() == 32.0                                                   # the same trick twice counts once
    ev.results[2]["trick"] = "roll_left_1"
    ev.results[2]["points"] = 18.0
    assert ev.total() == 38.0                                                   # another direction: another trick
    ev2 = S.Event(3, 1, "trickopen")                                           # trickopen: the three best signatures
    assert ev2.f == {"practice": 2, "scored": 5}
    ev2.results = [dict(base, run=3, points=20.0, trick="roll_right_1"), dict(base, run=4, points=25.0, trick="roll_right_1"),
                   dict(base, run=5, points=12.0, trick="straight"), dict(base, run=6, points=18.0, trick="yaw_left_180"),
                   dict(base, run=7, points=30.0, trick="roll_right_1+yaw_left_180")]
    assert ev2.total() == 25.0 + 30.0 + 18.0                                   # a repeated signature adds nothing


def test_practice_worlds_log_their_tricks(tmp_path=None):
    """The practice world (Sport.practice_config) appends every finished run's trick to the practice trick log."""
    import tempfile
    g = type(SPORT).practice_config.__globals__                                # the plugin module's globals
    path = Path(tempfile.mkdtemp()) / "tricks.jsonl"
    old = g["PRACTICE_TRICK_LOG"]
    g["PRACTICE_TRICK_LOG"] = str(path)
    try:
        cfg = MatchConfig(sport="stuntcar", format="trickopen", seats=("A",), seed=4, first="A", action_level="low", level=2)
        cfg_p = SPORT.practice_config(cfg, "A", "none", 7, None)
        assert cfg_p.level == 2 and cfg_p.params["practice_trick_log"] == str(path)
        m = SPORT.build(cfg_p)
        while not m.review:
            m.step()
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        assert len(rows) == 1 and rows[0]["format"] == "trickopen" and rows[0]["run"] == 1
        assert SPORT.build(cfg).trick_log is None                              # a match never logs
    finally:
        g["PRACTICE_TRICK_LOG"] = old


def test_exploit_longjump_rules():
    """E7: the long jump measures from the take-off line; a take-off past it or a hard landing scores 0."""
    ev = S.Event(3, 1, "longjump")
    run = ev.run
    ok = run.judge_jump(_flat_jump(ev, [0.0, 0.0, 0.0], liftoff_x=-1.0))
    assert not ok["fail"] and ok["points"] == ok["distance_m"] == round(ev.course["jumps"][0]["zone"]["x0"] + 5.0, 3)
    assert "take-off line" in run.judge_jump(_flat_jump(ev, [0.0, 0.0, 0.0], liftoff_x=0.4))["fail"]
    assert "hard landing" in run.judge_jump(_flat_jump(ev, [0.0, 0.0, 0.0], liftoff_x=-1.0, sink=-3.5))["fail"]


def test_exploit_safe_state_after_silence():
    """E8: a command that runs out leaves the valves closed, the motors off and the brakes on."""
    m = SPORT.build(MatchConfig(sport="stuntcar", format="trick", seats=("A",), seed=5, first="A", action_level="low", level=1))
    run = m.ev.run
    m.apply("A", {"type": "thrust", "nozzles": [0.0] * 10, "wheels": [2500.0] * 4, "duration": 0.6})
    for _ in range(60):
        m.step()
    v0 = float(run.d.qvel[0])
    assert v0 > 2.0
    for _ in range(150):
        m.step()
    assert run.cmd["brake"] == 1.0 and float(run.thr.F.sum()) == 0.0
    assert abs(float(run.d.qvel[0])) < 0.05                                     # braked to a stop
    fs = m.failsafe("A", "stop")
    assert fs["brake"] == 1.0 and not any(fs["nozzles"])


def test_b9_reference_flies_flat_cases():
    """Robot and mode rule 2 (B9) under open control (gen-2): our reference program (builtin_players.FlatReference,
    /spec and its INS only) flies sample events of both flat formats through the low level's parser with the match's
    timing (an act takes effect 3 steps after the state it answers, one in flight, a decision every 5 steps): no
    command is refused, and every event passes its format's success line."""
    import builtin_players as bp
    low = SPORT.action_layer("low")
    for fmt, level, seed in (("trick", 1, 2), ("longjump", 3, 1)):
        cfg = MatchConfig(sport="stuntcar", format=fmt, seats=("A",), seed=seed, first="A", action_level="low", level=level)
        m = SPORT.build(cfg)
        spec = SPORT.spec(cfg, "A", m)
        spec["action_level"] = "low"
        pl = bp.Oracle(spec, "A", seed)
        assert isinstance(pl, bp.FlatReference)
        pending = []
        while not m.ev.over:
            if m.review:
                m.resume()
                pending = []
                continue
            k = m.k
            for c in [c for (kk, c) in pending if kk <= k]:
                m.apply("A", low.lower("A", c, None, m)[0])
            pending = [(kk, c) for (kk, c) in pending if kk > k]
            if k % 5 == 0 and not pending:
                st = m.observe("A")
                st["world"] = "running"
                a = pl.act({"state": st, "observation": {}})
                if a is not None:
                    pending = [(k + 3, low.parse("A", a, m, {}))]       # raises Refused on any bad command
            m.step()
        assert m.ev.success() == 1, (fmt, level, seed, m.ev.total())


def test_exploit_start_bounce_is_no_jump():
    """E9: a wheelie / bounce at the start (full rear bells and full wheel torque from standing: the car leaves the
    floor for ~0.5 s but its CG rises < 0.1 m) is no jump: it neither ends the run's jump nor scores; a real hop after
    it still counts (trick, trickopen, longjump)."""
    for fmt in ("trick", "trickopen", "longjump"):
        ev = S.Event(1, 2, fmt)
        run = ev.run
        u = np.zeros(S.NN)
        u[S.GROUPS["main"]] = 1.0
        free = longest = 0
        for _ in range(250):
            run.set_command(u, np.full(4, 2500.0), 0.02)
            run.step()
            free = free + 1 if not any(run.contacts()[0]) else 0
            longest = max(longest, free)
        run.set_command(np.zeros(S.NN), np.zeros(4), 0.01)                  # then the safe state: it settles
        for _ in range(150):
            run.step()
        assert longest >= S.SCORE["airborne_steps"], (fmt, longest)          # the bounce did leave the floor
        assert run.jumps == [], (fmt, [(j.airborne_t, j.mt["touchdown_t"]) for j in run.jumps])
        lift = np.zeros(S.NN)
        lift[S.GROUPS["lift"]] = 1.0
        run.set_command(lift, np.zeros(4), 0.5)                             # then a real hop: it is the jump
        for _ in range(150):
            run.step()
        assert len(run.jumps) == 1 and run.jumps[0].mt["max_height"] - run.jumps[0].z0 > 1.0, fmt
