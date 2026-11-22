"""stuntcar's own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py after
the generic suite). Run alone (in the sport's image): python3 -m core.testkit tests sports/stuntcar/plugin.py."""
import json
import math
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
    for body in ({**good, "nozzles": [1.2] + [0.0] * 9}, {**good, "nozzles": [0.0] * 9}, {**good, "wheels": [6000.0, 0, 0, 0]},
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
    # stuntcar-19 (LEAKAUDIT 11-04): the gas gauges are instruments with a per-run bias, noise and a resolution: neither
    # the air fill nor a circuit's regulator set point (both hidden) can be estimated from many readings. Over 16
    # events, the mean of 60 readings at rest (step 0 on: the regulator already holds its set point) misses the true
    # value by an RMS error of at least half the hidden value's own spread across events (and at least 2 kg / 2 bar)
    est_fill, true_fill, est_reg, true_reg = [], [], [], []
    for seed in range(1, 17):
        ev = S.Event(seed, 2, "trickopen")
        run = ev.run
        reads = []
        for _ in range(60):
            run.step()
            reads.append(run.ins())
        est_fill.append(float(np.mean([r["air_kg"] for r in reads])))
        true_fill.append(float(run.cond["m_air"]))
        est_reg += [float(np.mean([r["manifold_bar"] for r in reads])), float(np.mean([r["main_manifold_bar"] for r in reads]))]
        true_reg += [run.thr.p_reg["flight"] / 1e5, run.thr.p_reg["thrust"] / 1e5]
    for est, true, floor in ((est_fill, true_fill, 2.0), (est_reg, true_reg, 2.0)):
        rms = float(np.sqrt(np.mean((np.array(est) - np.array(true)) ** 2)))
        assert rms >= max(floor, 0.5 * float(np.std(true))), (rms, float(np.std(true)))


def test_exploit_contact_and_zone_rules():
    ev = S.Event(7, 2, "bigair")
    run = ev.run
    res = run.judge_jump(S.Jump(0, 1.0))                            # never landed
    assert res["fail"] and res["points"] == 0.0
    j = S.Jump(0, 1.0)
    row = ev.course["jumps"][0]["row"]
    j.mt.update(touchdown_t=2.0, touchdown_x=row[-1]["x_max"] - 1.0, touchdown_y=0.0, touchdown_vn=-1.0, touchdown_pitch_deg=0.0,
                touchdown_roll_deg=0.0, four_wheels_t=2.05, min_clearance=0.3, peak_g=2.0)
    j.over = {v["name"] for v in row}                               # some part of the car passed over every vehicle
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


def test_exploit_row_bypass_clears_nothing():
    """E12 (stuntcar-12, EXPLOIT-STUNT 11-02 #2): the row is cleared only by a jump that lifted off before it and passed
    some part of the car over every vehicle; driving round the row on the floor and hopping past it (no vehicle under
    the flight: its clearance never measured), or flying past one vehicle beside it, clears nothing."""
    ev = S.Event(3, 2, "trickopen")
    run, row = ev.run, ev.course["jumps"][0]["row"]
    names = {v["name"] for v in row}
    j = _flat_jump(ev, [0.0, 0.0, 0.0])
    assert not run.judge_jump(j)["fail"]
    j.over = set()                                                  # went round the whole row
    j.mt.update(min_clearance=1e9, liftoff_x=row[-1]["x_max"] + 5.0)
    r = run.judge_jump(j)
    assert r["fail"].startswith("did not clear the row") and r["points"] == 0.0 and not r["cleared"]
    j.mt.update(liftoff_x=-3.0)                                     # lifted off before the row, beside the vehicles
    r = run.judge_jump(j)
    assert "never over" in r["fail"] and set(r["not_over"]) == names
    j.over = names - {row[0]["name"]}                               # beside one vehicle
    assert run.judge_jump(j)["not_over"] == [row[0]["name"]]
    j.over = set(names)
    j.mt.update(min_clearance=0.5, liftoff_x=row[0]["x_min"] + 0.5)  # over every vehicle but lifted off past the first
    assert "lifted off past" in run.judge_jump(j)["fail"]
    j.mt.update(liftoff_x=-3.0)
    assert not run.judge_jump(j)["fail"]
    # in the world: a run's referee marks the vehicles some hull corner or tyre passed over in the air
    v = row[0]
    over = set()
    run.d.qpos[0:3] = [0.5 * (v["x_min"] + v["x_max"]), 0.5 * (v["y_extent"][0] + v["y_extent"][1]), v["height"] + 2.0]
    S.mujoco.mj_forward(run.m, run.d)
    assert run._clearance(row, over) > 0.5 and v["name"] in over
    over = set()
    run.d.qpos[1] = v["y_extent"][1] + 4.0                           # beside it: never over
    S.mujoco.mj_forward(run.m, run.d)
    assert run._clearance(row, over) == 1e9 and not over


def test_exploit_heading_at_touchdown_is_judged():
    """E13 (stuntcar-12, 11-02; EXPLOIT-STUNT 11-02 #1): the heading at touchdown (the body x axis to the course
    axis, forward or switch, the nearer) is judged from 0 deg: E minus 0.02 per deg up to 10 deg, 0.1 per deg beyond;
    beyond 45 deg (crosswise) the jump scores 0. A yaw spun at any length and landed across no longer pays."""
    ev = S.Event(3, 2, "trickopen")
    run = ev.run
    assert S.heading_error_deg(0.0) == 0.0 and S.heading_error_deg(-178.0) == 2.0 and S.heading_error_deg(91.0) == 89.0
    assert S.heading_error_deg(360.0 + 7.0) == 7.0
    for psi, ded in ((0.0, 0.0), (1.5, 0.03), (10.0, 0.2), (20.0, 1.2), (180.0 - 30.0, 2.2), (45.0, 3.7)):
        j = _flat_jump(ev, [0.0, 0.0, -360.0])
        j.mt.update(touchdown_heading_deg=psi)
        r = run.judge_jump(j)
        assert not r["fail"] and abs(r["deductions"].get("heading", 0.0) - ded) < 1e-6, (psi, r["deductions"])
        assert abs(r["execution"] - (10.0 - sum(r["deductions"].values()))) < 1e-6
    for psi in (46.0, 90.0, -120.0):
        j = _flat_jump(ev, [0.0, 0.0, -400.0])
        j.mt.update(touchdown_heading_deg=psi)
        r = run.judge_jump(j)
        assert "across the course" in r["fail"] and r["points"] == 0.0, psi


def test_exploit_wheels_have_a_top_speed():
    """E14 (stuntcar-12, EXPLOIT-STUNT 11-02 #6): the rear motors have a top speed (wheel_omega_max): no torque spins a
    wheel past it (in the air they reached ~810 rad/s); braking torque against the spin stays."""
    w = S.CAR["wheel_omega_max"]
    assert S.drive_torque([0, 0, 5880.0, 5880.0], [0, 0, w + 1.0, -w - 1.0])[2:] == [0.0, S.CAR["motor_power_W"] / (w + 1.0)]
    assert S.drive_torque([0, 0, -1000.0, 1000.0], [0, 0, w + 1.0, 0.5 * w])[2:] == [-1000.0, 1000.0]
    ev = S.Event(1, 1, "trickopen")
    run = ev.run
    run.d.qpos[2] += 3.0                                           # in the air, full torque on the rear wheels
    for _ in range(300):
        run.set_command(np.zeros(S.NN), [0.0, 0.0, 5880.0, 5880.0], 0.01)
        run.step()
        if run.d.qpos[2] < 1.0:
            break
    assert max(abs(float(run.d.qvel[a])) for a in run.dadr_spin) <= w * 1.02


def test_revision_is_the_declared_one():
    """final.json and the episode header carry sport.toml's revision (it was a hard-coded "stuntcar-1+core-0.2")."""
    import tomllib
    with open(HERE / "sport.toml", "rb") as f:
        assert SPORT.revision == tomllib.load(f)["sport"]["revision"]


def _flat_jump(ev, rot, airtime=4.0, rise=7.0, sink=-1.0, roll=0.0, pitch=0.0, liftoff_x=0.0, clearance=0.5, g=3.0):
    j = S.Jump(0, 1.0)
    z = ev.course["jumps"][0]["zone"]
    j.mt.update(touchdown_t=1.0 + airtime, touchdown_x=z["x0"] + 5.0, touchdown_y=0.0, touchdown_vn=sink,
                touchdown_pitch_deg=pitch, touchdown_roll_deg=roll, four_wheels_t=1.0 + airtime + 0.05, min_clearance=clearance,
                peak_g=g, max_height=S.CAR["h_cg"] + rise, liftoff_x=liftoff_x, rot_deg=list(rot))
    j.over = {v["name"] for v in ev.course["jumps"][0]["row"]}
    return j


def _content(segments, dt=0.01, q0=(1.0, 0.0, 0.0, 0.0)):
    """flight_content of a hand-made flight: segments = [(body rate (rad/s, 3), seconds), ...]."""
    ws = []
    for w, sec in segments:
        ws += [np.array(w, dtype=float)] * int(round(sec / dt))
    qs = S.integrate_body_rates(q0, ws, dt)
    return S.flight_content(qs, ws, dt)


def _tilted(deg, axis=(1.0, 0.0, 0.0)):
    a = math.radians(deg) / 2
    return (math.cos(a), *(math.sin(a) * np.array(axis)))


def test_exploit_trick_measured_and_diverse():
    """E6 (10-23 evening): the difficulty is measured from the attitude trajectory with no axis labels: linear per
    turn, a reversal, an axis change, a combo (two axes at once); the total counts points x novelty."""
    ev = S.Event(3, 1, "trick")
    run = ev.run
    one = run.judge_jump(_flat_jump(ev, [-362.0, 1.0, 2.0]))
    two = run.judge_jump(_flat_jump(ev, [720.0, 0.0, 0.0]))
    flip = run.judge_jump(_flat_jump(ev, [0.0, -360.0, 0.0]))
    cork = run.judge_jump(_flat_jump(ev, [360.0, 360.0, 0.0]))
    assert one["trick"] == "roll_right_1" and abs(one["content"]["turns"] - 1.0) < 0.02
    assert abs(two["dd_terms"]["rotation"] - 2 * one["dd_terms"]["rotation"]) < 0.05        # linear up to 3 turns
    assert abs(flip["dd_terms"]["rotation"] - one["dd_terms"]["rotation"]) < 0.03           # no axis labels
    assert cork["dd_terms"]["combo"] > 0.3 and one["dd_terms"]["combo"] < 0.01             # two axes at once
    assert abs(one["dd"] - (1.0 + sum(one["dd_terms"].values()))) < 1e-3
    big = run.judge_jump(_flat_jump(ev, [0.0, 0.0, 0.0], airtime=20.0, rise=30.0))
    assert big["dd_terms"]["airtime"] == 0.2 and big["dd_terms"]["height"] == 0.3            # capped
    assert big["dd"] < one["dd"] - 0.6
    hard = run.judge_jump(_flat_jump(ev, [-360.0, 0.0, 0.0], g=8.0))
    assert not hard["fail"] and hard["deductions"]["peak_load"] == 9.0
    # a reversal and an axis change link two full turns (11-01)
    rv = _content([((10.0, 0, 0), 2 * math.pi / 10.0), ((0.0, 0, 0), 0.05), ((-10.0, 0, 0), 2 * math.pi / 10.0)])   # a stop between (stuntcar-17)
    assert rv["reversals"] == 1 and rv["axis_changes"] == 0 and len(rv["segments"]) == 2
    ax = _content([((10.0, 0, 0), 2 * math.pi / 10.0), ((0.0, 0, 0), 0.05), ((0, 6.0, 0), 2 * math.pi / 6.0)])
    assert ax["axis_changes"] == 1 and ax["reversals"] == 0
    # the total: points x novelty; mirrored and 2-vs-3 rolls the same way are near-duplicates
    roll3 = _content([((10.0, 0, 0), 3 * 2 * math.pi / 10.0)])
    roll2 = _content([((10.0, 0, 0), 2 * 2 * math.pi / 10.0)])
    roll3r = _content([((-10.0, 0, 0), 3 * 2 * math.pi / 10.0)])
    flip2 = _content([((0, 6.0, 0), 2 * 2 * math.pi / 6.0)])
    assert S.trajectory_distance(roll3, roll2) < 0.05 and S.trajectory_distance(roll3, roll3r) < 0.05
    assert S.trajectory_distance(roll3, flip2) >= 0.4
    tot, pick = S.diverse_total([dict(points=46.0, content=roll3), dict(points=46.0, content=roll3r),
                                 dict(points=36.0, content=roll2)], 3)
    assert abs(tot - (46.0 + 0.1 * 46.0 + 0.1 * 36.0)) < 1e-6 and pick[0][2] == 1.0          # roll-only farming pays little
    tot2, _ = S.diverse_total([dict(points=40.0, content=roll3), dict(points=30.0, content=flip2)], 3)
    assert abs(tot2 - 70.0) < 1e-6


def test_exploit_wobble_and_unstable_holds_score_nothing():
    """E10 (anti-gaming): shaking the car (+-10 deg at 2 Hz) is no rotation and no reversal; a held tilt counts only when
    the attitude stays within 3 deg for at least 0.5 s while tilted at least 60 deg (11-01: was 20); a hold is
    worth 0.3 per s up to 2 s x (1 + tilt / 90 deg), at most 1.2 per jump however it is split (stuntcar-17, 11-03);
    a short or shallow hold does not make a jump a different trick (stuntcar-12, 11-02)."""
    dt, ws = 0.01, []
    for k in range(300):                                        # +-10 deg roll wobble at 2 Hz for 3 s
        ws.append(np.array([math.radians(10.0) * 2 * math.pi * 2 * math.cos(2 * math.pi * 2 * k * dt), 0.0, 0.0]))
    wob = S.flight_content(S.integrate_body_rates((1.0, 0.0, 0.0, 0.0), ws, dt), ws, dt)
    assert wob["turns"] == 0 and wob["reversals"] == 0 and wob["axis_changes"] == 0 and not wob["segments"]
    steady = S.flight_content([_tilted(70.0)] * 100, [np.zeros(3)] * 100, dt)           # 70 deg held 1 s
    assert len(steady["holds"]) == 1 and abs(steady["holds"][0]["tilt_deg"] - 70.0) < 0.5
    assert abs(S.content_value(steady)["holds"] - 0.3 * 0.99 * (1 + 70.0 / 90.0)) < 0.01    # 0.3 / s x (1 + tilt / 90)
    long = S.flight_content([_tilted(90.0)] * 400, [np.zeros(3)] * 400, dt)            # side-stand 4 s: 2 s count
    assert abs(S.content_value(long)["holds"] - 1.2) < 1e-6                           # 0.3 x 2 s x 2: 1.5 turns
    # farming: a hold split by small wobbles (4 deg steps every 0.6 s, 6 s at 90 deg) is worth no more than one
    split = [_tilted(90.0 + 4.0 * (k // 60)) for k in range(600)]
    sc = S.flight_content(split, [np.zeros(3)] * 600, dt)
    assert len(sc["holds"]) >= 5 and S.content_value(sc)["holds"] == 1.2
    slight = S.flight_content([_tilted(30.0)] * 100, [np.zeros(3)] * 100, dt)           # 30 deg: no held attitude
    assert not slight["holds"]
    shaky = [_tilted(70.0 + 6.0 * math.sin(2 * math.pi * 3 * k * dt)) for k in range(100)]   # +-6 deg: no hold
    assert not S.flight_content(shaky, [np.zeros(3)] * 100, dt)["holds"]
    level = S.flight_content([_tilted(5.0)] * 100, [np.zeros(3)] * 100, dt)             # near level: no hold
    assert not level["holds"]
    short = S.flight_content([_tilted(70.0)] * 40, [np.zeros(3)] * 40, dt)              # 0.4 s: too short
    assert not short["holds"]
    plain = S.flight_content([_tilted(0.0)] * 100, [np.zeros(3)] * 100, dt)
    assert steady["sig_hold"]["v"] == 0                                                # 1 s at 70 deg: not substantial
    assert S.trajectory_distance(steady, plain) == 0.0                                 # stuntcar-12 (11-02): a short
    roll = _content([((10.0, 0, 0), 2 * math.pi / 10.0)])                              # or shallow hold does not make a
    roll_held = dict(roll, hold_g=steady["hold_g"], holds=steady["holds"], sig_hold=steady["sig_hold"])  # different (d
    assert S.trajectory_distance(roll, roll_held) == 0.0                               # 0.25, novelty 0.625)
    assert S.novelty(S.trajectory_distance(roll, roll_held)) == S.SCORE["novelty_min"]
    assert S.content_value(roll_held)["holds"] > 0.4                                   # the hold keeps its D


def test_substantial_hold_is_part_of_the_trick():
    """E16 (stuntcar-17, 11-03): a substantial hold (>= 1.0 s at >= 75 deg) adds its held
    attitude to the trick's signature with the hold's share of the content, w = Hm / (Hm + Rm): a straight hop and the
    same hop with a substantial hold are different tricks; a quadruple roll with and without one differ by that share;
    holds at the same attitude (or its left-right mirror) are the same; a hold just short of 1.0 s or 75 deg adds
    nothing."""
    dt = 0.01

    def held(deg, n, axis=(1.0, 0.0, 0.0)):
        return S.flight_content([_tilted(deg, axis)] * n, [np.zeros(3)] * n, dt)
    plain = held(0.0, 100)
    side = held(90.0, 201)                                     # 2 s on its side
    side_r = held(90.0, 201, (-1.0, 0.0, 0.0))                 # its left-right mirror
    nose = held(90.0, 201, (0.0, 1.0, 0.0))                    # 2 s nose down
    assert side["sig_hold"] and abs(side["sig_hold"]["v"] - 1.2) < 1e-6 and side["rot_value"] == 0.0
    assert S.trajectory_distance(plain, side) == 1.0 and S.trajectory_distance(side, plain) == 1.0
    assert S.trajectory_distance(side, side_r) == 0.0                                   # a mirror is the same hold
    assert abs(S.trajectory_distance(side, nose) - math.sqrt(2) / 2) < 1e-3              # 90 deg apart: different
    assert held(75.0, 101)["sig_hold"]["v"] > 0                                        # 1.0 s at 75 deg: substantial
    assert held(74.0, 151)["sig_hold"]["v"] == 0 and held(80.0, 99)["sig_hold"]["v"] == 0   # shallower or shorter: not
    near = held(70.0, 160, (0.0, 1.0, 0.0))                       # a 70 deg hold (not substantial) at nearly the pose of
    nose80 = held(80.0, 160, (0.0, 1.0, 0.0))                     # an 80 deg one: the same pose (it counted 1.0)
    assert S.trajectory_distance(near, nose80) < 0.1 and S.trajectory_distance(near, held(70.0, 160)) == 0.0
    roll4 = _content([((10.0, 0, 0), 4 * 2 * math.pi / 10.0)])
    roll4_h = dict(roll4, holds=side["holds"], hold_g=side["hold_g"], sig_hold=side["sig_hold"])
    w = 1.2 / (1.2 + roll4["rot_value"])                                                # the hold's share: 1.2 / 4.0
    assert abs(S.trajectory_distance(roll4, roll4_h) - w) < 1e-3 and 0.6 < S.novelty(w) < 0.8
    roll1 = _content([((10.0, 0, 0), 2 * math.pi / 10.0)])
    roll1_h = dict(roll1, holds=side["holds"], hold_g=side["hold_g"], sig_hold=side["sig_hold"])
    assert S.novelty(S.trajectory_distance(roll1, roll1_h)) == 1.0                     # the hold is most of the trick
    flip = _content([((0, 6.0, 0), 2 * math.pi / 6.0)])
    assert S.trajectory_distance(roll1, flip) == S.trajectory_distance(dict(roll1, sig_hold=None), flip)  # no hold: as before
    tot, pick = S.diverse_total([dict(points=40.0, content=roll4), dict(points=45.0, content=roll4_h)], 2)
    assert abs(tot - (45.0 + 40.0 * S.novelty(w))) < 1e-2


def test_exploit_rocking_and_slight_tilts_score_nothing():
    """E11 (11-01): rocking the car back and forth (+-50 deg, 100 deg per
    swing) earns no rotation and no reversal (it paid more than a full roll before); a half turn whose axis wobbles still
    counts; tilting round in a circle (coning) earns nothing; a half turn and back is rotation (as much as one full
    roll) with no reversal; two full turns in opposite directions are a reversal; coasting tilted 25 deg is no held
    attitude."""
    dt = 0.01

    def swing(deg, sec, sign):            # one triangular-rate swing about body x
        n = int(round(sec / dt))
        peak = 2 * math.radians(deg) / sec
        return [np.array([sign * peak * (2 * s if s < 0.5 else 2 * (1 - s)), 0.0, 0.0]) for s in ((i + 0.5) / n for i in range(n))]
    ws = swing(50, 0.3, 1)
    for i in range(5):
        ws += [np.zeros(3)] * 4 + swing(100, 0.42, -1 if i % 2 == 0 else 1)
    ws += [np.zeros(3)] * 4 + swing(50, 0.3, 1)
    rock = S.flight_content(S.integrate_body_rates((1.0, 0.0, 0.0, 0.0), ws, dt), ws, dt)
    assert rock["turns"] == 0 and rock["reversals"] == 0 and not rock["segments"]
    c, sn = math.cos(math.radians(40.0)), math.sin(math.radians(40.0))   # the axis swings 80 deg: two segments
    wob = _content([((0, sn * 4.0, -c * 4.0), math.radians(110) / 4.0), ((0, -sn * 4.0, -c * 4.0), math.radians(105) / 4.0)])
    assert len(wob["segments"]) == 2 and wob["axis_changes"] == 0 and abs(wob["turns"] - 215 / 360) < 0.02
    cone = _content([((4.0, 0, 0), math.radians(100) / 4.0), ((0, 4.0, 0), math.radians(100) / 4.0),
                     ((-4.0, 0, 0), math.radians(100) / 4.0), ((0, -4.0, 0), math.radians(100) / 4.0)])
    assert cone["turns"] == 0 and cone["axis_changes"] == 0 and not cone["segments"]
    half = _content([((6.0, 0, 0), math.pi / 6.0 * 1.05), ((-6.0, 0, 0), math.pi / 6.0 * 1.05)])
    assert len(half["segments"]) == 2 and half["reversals"] == 0 and abs(half["turns"] - 1.05) < 0.02
    full = _content([((10.0, 0, 0), 2 * math.pi / 10.0), ((0.0, 0, 0), 0.05), ((-10.0, 0, 0), 2 * math.pi / 10.0)])
    assert full["reversals"] == 1
    coast = S.flight_content([_tilted(25.0, (0.0, 1.0, 0.0))] * 200, [np.zeros(3)] * 200, dt)
    assert not coast["holds"]


def test_exploit_wobble_inside_a_spin_adds_no_turns():
    """E15 (stuntcar-14, D11, 11-02, EXPLOIT-STUNT #7): a segment's turns are its net rotation (the length of the
    integral of the body rate), so a pitch wobble inside a roll adds no turns (the integral of |w| counted +5 % to +21 %);
    a pure spin counts exactly as before and a wobble alone counts nothing."""
    dt = 0.01

    def rates(dur, amp, f=2.0, turns=1.0):     # a minimum-jerk roll with a pitch wobble of amp x the roll rate at f Hz
        ws = []
        for k in range(int(round(dur / dt))):
            s = k * dt / dur
            wr = 2 * math.pi * turns * (30 * s * s - 60 * s ** 3 + 30 * s ** 4) / dur
            ws.append(np.array([wr, amp * wr * math.sin(2 * math.pi * f * k * dt), 0.0]))
        return [np.zeros(3)] * 30 + ws + [np.zeros(3)] * 50

    def content(ws):
        return S.flight_content(S.integrate_body_rates((1.0, 0.0, 0.0, 0.0), ws, dt), ws, dt)
    spin = content(rates(1.6, 0.0))           # a pure spin: one turn as before (the slow ends under 0.5 rad/s: 0.993)
    assert abs(spin["turns"] - 1.0) < 0.01 and len(spin["segments"]) == 1
    assert abs(content(rates(2.4, 0.0, turns=4.0))["turns"] - 4.0) < 0.01
    for amp in (0.5, 1.0):                                      # spin + wobble: never more than the spin
        for f in (2.0, 4.0):                                    # (the same roll rate leaves the car short of the
            ws = rates(1.6, amp, f)                             # full turn and tilted: fewer turns)
            abs_w = sum(float(np.linalg.norm(w)) for w in ws) * dt / (2 * math.pi)
            assert abs_w > 1.05                                 # what the integral of |w| paid (1.06-1.22 turns)
            wob = content(ws)
            assert 0.85 < wob["turns"] <= spin["turns"] + 1e-6, (amp, f, wob["turns"])
    only = _content([((0.0, 4.0, 0.0), 0.125), ((0.0, -4.0, 0.0), 0.125)] * 12)   # a wobble alone (29 deg swings, 4 Hz)
    assert only["turns"] == 0 and not only["segments"]
    big = _content([((0.0, 6.0, 0.0), 0.3), ((0.0, -6.0, 0.0), 0.3)] * 4)        # +-103 deg swings: no half turn
    assert big["turns"] == 0 and big["reversals"] == 0


def test_trick_analysis_reports_the_measured_content(tmp_path=None):
    """screen/trick_analysis.py labels each jump from its measured content (segments with axis and direction,
    reversals, holds with tilt and seconds) and recomputes each counted jump's novelty exactly as stunt.diverse_total
    (skipped where the screening directory is not shipped, e.g. a task's sim)."""
    import importlib.util
    import tempfile
    p = Path(__file__).resolve().parent.parent / "screen" / "trick_analysis.py"
    if not p.is_file():
        return
    spec = importlib.util.spec_from_file_location("trick_analysis_t", p)
    ta = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ta)
    hold = S.flight_content([_tilted(70.0, (0.0, 1.0, 0.0))] * 120, [np.zeros(3)] * 120, 0.01)
    roll = _content([((-10.0, 0, 0), 2 * 2 * math.pi / 10.0)])
    roll_m = _content([((10.0, 0, 0), 2 * 2 * math.pi / 10.0)])
    rev = _content([((10.0, 0, 0), 2 * math.pi / 10.0), ((0.0, 0, 0), 0.05), ((-10.0, 0, 0), 2 * math.pi / 10.0)])
    flip = _content([((0, -6.0, 0), 2 * math.pi / 6.0)])
    contents = [hold, roll, roll_m, rev, flip]
    pts = [35.5, 30.0, 29.0, 20.0, 25.0]
    res = [dict(run=1, practice=True, points=10.0, fail=None, jumps=[dict(trick="straight", points=10.0, content=hold)])]
    res += [dict(run=k + 2, practice=False, points=p_, fail=None, jumps=[dict(trick="x", points=p_, content=c)])
            for k, (p_, c) in enumerate(zip(pts, contents))]
    run = Path(tempfile.mkdtemp()) / "run"
    (run / "world").mkdir(parents=True)
    (run / "world" / "final.json").write_text(json.dumps(dict(sport_fields=dict(format="trickopen", level=2, total=0.0,
                                                                                    success=0, results=res)), default=float))
    out = ta.analyse(run)
    rows = {x["run"]: x for x in out["runs"]}
    assert "hold 70deg 1.2s" in rows[2]["label"] and rows[2]["holds"][0]["tilt_deg"] == 70.0
    assert rows[3]["label"].startswith("roll right 2.0") and rows[4]["segments"][0]["axis"] == "roll left"
    assert rows[5]["label"].count("roll") == 2 and "1 reversal(s)" in rows[5]["label"]
    assert rows[6]["label"].startswith("pitch front 1.0")
    tot, pick = S.diverse_total([dict(points=p_, content=c) for p_, c in zip(pts, contents)], 2)   # two count (11-01)
    assert abs(out["total_recomputed"] - tot) < 1e-9
    assert sorted((r_["run"], r_["novelty"]) for r_ in out["runs"] if r_["counted"]) == sorted((i + 2, nv) for i, _p, nv in pick)
    assert abs(ta.distance(roll, roll_m) - S.trajectory_distance(roll, roll_m)) < 1e-9
    assert abs(ta.distance(hold, flip) - S.trajectory_distance(hold, flip)) < 1e-9


def test_each_format_states_its_own_rules():
    """Each flat format's Rules texts ([formats.<f>] rule_keys -> [spec] keys, the instruction's Rules bullets) describe
    that format's scoring and not another's: the trick formats D x E and novelty, the distance flight the distance."""
    from core import spec as spec_mod
    decl = spec_mod.load(str(Path(S.__file__).parent / "plugin.py"))
    text = {f: " ".join(decl["spec"][k] for k in decl["formats"][f]["rule_keys"]) for f in ("trick", "trickopen", "distanceflight")}
    for f in ("trick", "trickopen"):
        assert "D x E" in text[f] and "novelty" in text[f] and "Distance flight" not in text[f], f
    assert "distance" in text["distanceflight"] and "take-off line" in text["distanceflight"] and "stop line" in text["distanceflight"]
    assert "x novelty" not in text["distanceflight"] and "D x E" not in text["distanceflight"] and "trickopen" not in text["distanceflight"]
    assert "reference program's best distance" in text["distanceflight"]


def test_one_airborne_event_per_jump():
    """The airborne event fires once per kept jump, at its lift-off time, not for every start bounce the referee drops
    (a distance flight of the reference program, level 2, seed 1)."""
    from core import local
    cfg = MatchConfig(sport="stuntcar", format="distanceflight", seats=("A",), seed=1, first="A", action_level="low", level=2)
    seen, box = [], {}
    build = SPORT.build

    def capture(c):
        m = build(c)
        step = m.step

        def stepped():
            ev = step()
            seen.extend(ev or [])
            return ev
        m.step = stepped
        box["m"] = m
        return m
    SPORT.build = capture
    try:
        local.play(SPORT, cfg, local.make_players(SPORT, cfg, {"A": "reference"}, plugin=PLUGIN), plugin=PLUGIN, render=False)
    finally:
        del SPORT.build
    res = box["m"].ev.results
    air = [e for e in seen if e["kind"] == "airborne"]
    for r in res:
        n = len([e for e in air if e["run"] == r["run"]])
        assert n == len(r.get("jumps") or []), (r["run"], n, len(r.get("jumps") or []))
    assert air and all(e["t"] > 0 for e in air)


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


def test_exploit_distanceflight_rules():
    """E7: the distance flight measures from the take-off line; a take-off past it or a hard landing scores 0."""
    ev = S.Event(3, 1, "distanceflight")
    run = ev.run
    ok = run.judge_jump(_flat_jump(ev, [0.0, 0.0, 0.0], liftoff_x=-1.0))
    assert not ok["fail"] and ok["points"] == ok["distance_m"] == round(ev.course["jumps"][0]["zone"]["x0"] + 5.0, 3)
    assert "take-off line" in run.judge_jump(_flat_jump(ev, [0.0, 0.0, 0.0], liftoff_x=0.4))["fail"]
    assert "hard landing" in run.judge_jump(_flat_jump(ev, [0.0, 0.0, 0.0], liftoff_x=-1.0, sink=-3.5))["fail"]


def _drop(ev, vz_up, z0, after_apex=None):
    """Put the car of the event's run in the air above the landing deck, level, rising at vz_up from CG height z0 with
    every valve closed (a hop of 0.5 m or more, so the referee counts it as the jump), and run it until the run is
    over; after_apex = (z, vz): once it falls, set its height and vertical speed there (a soft descent without
    modelling the jets). Returns the run."""
    import mujoco
    run = ev.run
    d = run.d
    d.qpos[0:3] = [ev.course["jumps"][0]["zone"]["x0"] + 8.0, 0.0, z0]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0.0
    d.qvel[0], d.qvel[2] = 10.0, vz_up
    mujoco.mj_forward(run.m, d)
    for _ in range(int(8.0 / S.DT)):
        if run.done:
            break
        if after_apex is not None and float(d.qvel[2]) < 0.0:
            d.qpos[2], d.qvel[2] = after_apex
            mujoco.mj_forward(run.m, d)
            after_apex = None
        run.step()
    return run


def test_exploit_hard_landing_is_a_crash():
    """E21 (stuntcar-23): a hard landing is a crash (flat formats): a sink at touchdown above SCORE crash_sink_m_s
    (5.0 m/s) or a landing load above crash_land_g (10 g, the 10 ms mean vertical load in the first 0.5 s after
    touchdown) fails the jump and ends the run as a crash; below both lines the E deductions grade the landing."""
    sc = S.SCORE
    assert (sc["crash_sink_m_s"], sc["crash_land_g"], sc["land_window_s"]) == (5.0, 10.0, 0.5)
    mt = dict(touchdown_vn=-4.9, land_g=9.9)
    assert S.hard_landing(mt) is None
    assert "sink 5.10 m/s > 5.0" in S.hard_landing(dict(mt, touchdown_vn=-5.1))
    assert "landing load 10.5 g > 10.0" in S.hard_landing(dict(mt, land_g=10.5))
    ev = S.Event(3, 1, "trickopen")
    j = _flat_jump(ev, [0.0, 0.0, 0.0], sink=-3.9, g=5.0)          # inside the graded band: deductions, no crash
    r = ev.run.judge_jump(j)
    assert not r["fail"] and r["deductions"]["sink"] == 2.4 and r["deductions"]["peak_load"] == 3.0 and r["points"] > 0
    j.mt["hard_landing"] = S.hard_landing(dict(j.mt, touchdown_vn=-6.4))
    r = ev.run.judge_jump(j)
    assert r["fail"].startswith("hard landing") and r["points"] == 0.0
    # in the world: a level drop with the valves closed; ~5.5 m/s at contact: a crash by its sink
    run = _drop(S.Event(3, 1, "trickopen"), 3.5, 1.5)
    assert run.done and run.reason == "crash" and run.crash["with_"].startswith("hard landing")
    res = run.result
    assert res["crash"].startswith("hard landing") and res["points"] == 0.0 and res["fail"].startswith("crash (hard landing")
    jj = res["jumps"][0]
    assert jj["fail"].startswith("hard landing (sink") and abs(jj["sink_m_s"]) > 5.0 and jj["landing_g"] > 10.0
    # unpowered, ~3.8 m/s at contact (full tanks): the suspension bottoms out hard, the load line fails it
    run = _drop(S.Event(3, 1, "trickopen"), 3.6, 0.62)
    jj = run.result["jumps"][0]
    assert run.reason == "crash" and abs(jj["sink_m_s"]) < 5.0 and "landing load" in jj["fail"]
    # unpowered, ~3.4 m/s: it just reaches the bump stops (~9 g): graded by the deductions, no crash
    run = _drop(S.Event(3, 1, "trickopen"), 3.3, 0.58)
    jj = run.result["jumps"][0]
    assert run.crash is None and 8.0 < jj["landing_g"] < 10.0 and "hard landing" not in str(jj["fail"])
    # a soft descent (~2.7 m/s at contact) stays on the springs and dampers: no crash
    run = _drop(S.Event(3, 1, "trickopen"), 3.3, 0.58, after_apex=(0.70, -2.0))
    jj = run.result["jumps"][0]
    assert run.crash is None and run.reason != "crash" and 2.0 < abs(jj["sink_m_s"]) < 3.5 and jj["landing_g"] < 6.0
    assert "hard landing" not in str(jj["fail"])
    # the ramp formats keep their own rule (peak load > 6 g fails the jump) and no landing crash
    assert "landing_g" not in S.Event(7, 2, "bigair").run.judge_jump(S.Jump(0, 1.0))



def test_exploit_tyre_on_a_vehicle_is_no_touchdown():
    """E24 (stuntcar-26): a jump touches down on the floor, a ramp or the deck. A tyre that touches a parked vehicle
    while the car still climbs is a crash with that vehicle; it was taken as the jump's touchdown, so the hard-landing
    check read the upward speed as the sink and the run was reported as a "hard landing (sink 6.90 m/s)" at the row.
    The tyre-contact observation is unchanged (a tyre on a vehicle still reads as contact)."""
    import mujoco
    ev = S.Event(3, 1, "trickopen")
    run, d, m = ev.run, ev.run.d, ev.run.m
    row = ev.course["jumps"][0]["row"]
    suv = next(v for v in row if v["name"].startswith("suv"))
    body = m.geom(suv["name"] + "_body").id
    top = float(d.geom_xpos[body][2] + m.geom_size[body][2])
    d.qpos[0:3] = [row[0]["x_min"] - 5.0, 0.0, 0.6]           # lift off well before the row: the jump starts
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0.0
    d.qvel[2] = 3.0
    mujoco.mj_forward(m, d)
    for _ in range(30):
        run.step()
    assert run.jumps and run.crash is None
    # beside the row, the right tyres over the SUV's body, rising at 7 m/s: a rear tyre brushes the body's top
    d.qpos[0:3] = [suv["x_min"] + 1.7, 2.6, top + S.CAR["h_cg"] - 0.1]
    d.qvel[:] = 0.0
    d.qvel[0], d.qvel[2] = 2.0, 7.0
    mujoco.mj_forward(m, d)
    run.step()
    tyre, hit = run.contacts()
    assert any(tyre) and hit == suv["name"] + "_body" and d.qvel[2] > 5.0      # the observation: tyre contact
    on_vehicle = list(getattr(run, "tyre_ground", [True]))
    for _ in range(300):
        if run.done:
            break
        run.step()
    assert run.reason == "crash" and run.crash["with_"] == suv["name"] + "_body"
    mt = run.jumps[0].mt
    assert mt["hard_landing"] is None and (mt["touchdown_x"] is None or mt["touchdown_vn"] < 0.0)
    assert run.result["fail"] == f"crash ({suv['name']}_body)" and run.result["points"] == 0.0
    assert not any(on_vehicle)                                  # no tyre on the floor, a ramp or the deck

def test_plumes_in_every_picture():
    """stuntcar-24: the render state (every picture: the driver's camera, the practice and match videos) carries each
    nozzle's thrust fraction (5 % steps) and the plumes as markers: none while the valves are closed, three nested
    capsules per firing nozzle from its exit along its nominal exhaust axis, longer with more thrust; reading it
    changes nothing (the state digest), and the players' and the spectators' pictures both draw them."""
    import renderers
    from renderers.base import CameraDef
    cfg = MatchConfig(sport="stuntcar", format="trickopen", seats=("A",), seed=3, first="A", action_level="low", level=1)
    m = SPORT.build(cfg)
    run = m.ev.run
    st = m.render_state()
    assert st["thrust"] == [0.0] * 10 and st["markers"] == []
    m.apply("A", {"type": "thrust", "nozzles": [0.0] * 4 + [0.5, 0.5, 1.0, 1.0] + [0.0, 0.0], "wheels": [0.0] * 4,
                  "duration": 0.3})
    for _ in range(8):
        m.step()
    dig = m.state_digest()
    st = m.render_state()
    assert m.state_digest() == dig
    f = st["thrust"]
    assert all(abs(v / 0.05 - round(v / 0.05)) < 1e-9 for v in f) and f[:4] == [0.0] * 4 and f[8:] == [0.0, 0.0]
    assert 0.3 < f[4] < f[6] <= 1.0 and len(st["markers"]) == 3 * 4
    R = S.quat_mat(run.d.xquat[run.bid])
    o = np.array(run.d.xpos[run.bid])
    lens = []
    for k in range(4, 8):                                            # outer capsule of each corner jet: down from its exit
        mk = st["markers"][3 * (k - 4)]
        assert np.allclose(mk["from"], o + R @ S.NOZ_POS[k], atol=1e-3)
        d = np.array(mk["to"]) - np.array(mk["from"])
        assert d[2] < -0.5 and abs(d[0]) < 0.2 * abs(d[2])
        lens.append(float(np.linalg.norm(d)))
    assert lens[2] > lens[0] and lens[3] > lens[1]                   # the rear pair at 100 %, the front at 50 %
    for scene, cams in ((SPORT.scene(cfg), m.cameras("A")), (SPORT.spectator_scene(cfg), [dict(
            name="side", pos=(o + [0.0, -9.0, 1.0]).tolist(), lookat=o.tolist(), up=[0, 0, 1], fovy_deg=40, width=320,
            height=240)])):
        r = renderers.load("mujoco")(scene, size=(320, 240))
        cd = CameraDef.from_dict(cams[0])
        a = r.render(dict(st, markers=[]), [cd])[0]
        b = r.render(st, [cd])[0]
        r.close()
        if cd.name == "side":                                        # the spectators' side view sees all four plumes
            assert int((np.abs(a.astype(int) - b.astype(int)).sum(2) > 12).sum()) > 500
    assert m.state_digest() == dig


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
    /spec and its INS only) flies sample events of the flat formats through the low level's parser with the match's
    timing (an act takes effect 3 steps after the state it answers, one in flight, a decision every 5 steps): no
    command is refused, and every event passes its format's success line."""
    import builtin_players as bp
    low = SPORT.action_layer("low")
    for fmt, level, seed in (("trickopen", 2, 1), ("distanceflight", 3, 1)):   # 11-01: the released trick show and the
        # distance flight (a preview); trick (no task) keeps the former trick plan. stuntcar-23: the trick show's sample
        # moved from seed 2 to seed 1 at L2: seed 2 passed by 0.4 points (25.385, line 25) with run 4 already slammed
        # down at 5.6 m/s (21.5 g, 0 points); as a crash that run ends sooner, the 5-step decision phase of run 5 moves
        # and its landing bottoms out (20.8 g), total 12.5. Over trickopen L1-L3 x seeds 1-10 the reference's
        # success is 8 / 8 / 8 of 10 (was 8 / 9 / 8); 6 of its 150 landings are hard-landing crashes, all 0 points before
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


def test_trickopen_is_the_big_air_rule():
    """trickopen (11-01, FIS Big Air): 2 practice + 3 scored runs; the best two scored jumps of different tricks
    count, judged by novelty: the pair with the highest points(A) + points(B) x novelty(B vs A); a mirror counts 10 %."""
    assert S.FORMATS["trickopen"] == dict(practice=2, scored=3) and S.TRICKOPEN_SIGNATURES == 2
    roll = _content([((10.0, 0, 0), 2 * math.pi / 10.0)])
    roll_m = _content([((-10.0, 0, 0), 2 * math.pi / 10.0)])
    flip = _content([((0, 6.0, 0), 2 * math.pi / 6.0)])
    ev = S.Event(1, 1, "trickopen")
    assert ev.n_runs == 5
    jump = lambda p_, c: dict(points=p_, content=c)
    ev.results = [dict(run=1, practice=True, points=50.0, jumps=[jump(50.0, flip)])] + [
        dict(run=k + 3, practice=False, points=p_, jumps=[jump(p_, c)]) for k, (p_, c) in
        enumerate(((24.0, roll), (23.0, roll_m), (15.0, flip)))]
    assert abs(ev.total() - (24.0 + 15.0)) < 1e-6                    # the roll and the flip; the mirror only 10 %
    assert sorted(r for r, _p, _n in ev.diverse()[1]) == [3, 5]
    ev.results = ev.results[:3]                                        # a roll and its mirror: 24 + 0.1 x 23
    assert abs(ev.total() - (24.0 + 2.3)) < 1e-6


class _LiveSeat:
    """An in-process stand-in for the match service over HTTP (test_reference_play_acts_every_step): `status` is the
    seat's state, `act` takes effect at the boundary of the step the service is at (L = 0) and replies with the state
    after it, `wait` steps the world, `ready` resumes a review."""

    seat = "A"

    def __init__(self, m, low):
        self.m, self.low, self.acts, self.steps = m, low, 0, 0

    def now(self):
        st = self.m.observe("A")
        over = self.m.ev.over
        st.update(world="frozen" if (self.m.review or over) else "running", step=self.m.k, done=over,
                  phase="over" if over else ("review" if self.m.review else "running"), ready={"A": False})
        return st

    def step(self, n=1):
        for _ in range(n):
            if self.m.ev.over or self.m.review:
                return
            self.m.step()
            self.steps += 1

    def call(self, ep, body=None):
        if ep == "status":
            return self.now()
        if ep == "ready":
            self.m.resume()
            return {"now": self.now()}
        if ep == "wait":
            self.step(max(1, int(round(float((body or {}).get("dt", 0.01)) / 0.01))))
            return {"now": self.now()}
        raise AssertionError(ep)

    def act(self, cmd):
        k = self.m.k
        self.m.apply("A", self.low.lower("A", self.low.parse("A", cmd, self.m, {}), None, self.m)[0])   # Refused: bad
        self.acts += 1
        self.step(1)
        return {"effect_step": k + 1, "now": self.now()}


def test_reference_play_acts_every_step():
    """The open task's oracle flies by the network path alone (FlatReference.play, the live loop at x1): no image, a
    thrust command at every control step of a run while the car is in play, its state rolled forward over the measured
    steps from the state to the effect; the event passes the format's success line."""
    import builtin_players as bp
    low = SPORT.action_layer("low")
    cfg = MatchConfig(sport="stuntcar", format="trickopen", seats=("A",), seed=2, first="A", action_level="low", level=1)
    m = SPORT.build(cfg)
    spec = SPORT.spec(cfg, "A", m)
    spec["action_level"] = "low"
    pl = bp.Oracle(spec, "A", 2)
    seat = _LiveSeat(m, low)
    end = pl.play(seat)
    assert end["done"] and m.ev.over and len(m.ev.results) == 5
    assert pl.loop["acts"] == seat.acts and set(pl.loop["lead"]) == {1}          # every act from the state before it
    assert seat.acts >= 0.95 * seat.steps, (seat.acts, seat.steps)                 # an act at (almost) every step
    assert m.ev.success() == 1, m.ev.total()
    # stuntcar-13: the straight practice hop measured both front yaw jets from the INS alone (no hidden state)
    P = pl.pilot
    assert pl.yaw_cal and sorted(pl.yaw_cal) == sorted(P.YAW), pl.yaw_cal
    assert all(0.8 < v < 3.0 for v in pl.yaw_cal.values()), pl.yaw_cal


def test_exploit_start_bounce_is_no_jump():
    """E9: a bounce at the start (all four corner jets full for 80 ms from standing: the car leaves the floor for
    ~0.4 s but its CG rises ~0.3 m; 11-01: the rear-drive car no longer pops a wheelie under the rear bells) is no jump:
    it neither ends the run's jump nor scores; a real hop after it still counts (trick, trickopen, distanceflight)."""
    for fmt in ("trick", "trickopen", "distanceflight"):
        ev = S.Event(1, 2, fmt)
        run = ev.run
        u = np.zeros(S.NN)
        u[S.GROUPS["lift"]] = 1.0
        free = longest = 0
        for k in range(250):
            run.set_command(u if k < 8 else np.zeros(S.NN), np.zeros(4), 0.01)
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


def test_exploit_tumble_and_repeated_turns():
    """E17 (stuntcar-17, 11-03): a reversal or an axis change counts only when the rotation stops
    between its two segments (a free tumble whose axis drifts 90 deg at full rate is one rotation, not an axis change:
    the ceiling probe's commanded diagonal 720 tumbled and was paid as one); turns past the third are worth half
    (0.4 each: repeating a roll pays less than linking different rotations)."""
    dt = 0.01
    drift = []                                                        # 8 rad/s whose axis turns from x to y in 0.6 s
    for k in range(200):
        a = min(1.0, max(0.0, (k - 70) / 60.0)) * math.pi / 2
        drift.append((8.0 * math.cos(a), 8.0 * math.sin(a), 0.0))
    ws = [np.array(w) for w in drift]
    tumble = S.flight_content(S.integrate_body_rates((1.0, 0.0, 0.0, 0.0), ws, dt), ws, dt)
    assert len(tumble["segments"]) >= 2 and tumble["axis_changes"] == 0 and tumble["reversals"] == 0
    stopped = _content([((8.0, 0, 0), 2 * math.pi / 8.0), ((0.0, 0, 0), 0.05), ((0, 6.0, 0), 2 * math.pi / 6.0)])
    assert stopped["axis_changes"] == 1                                # the same two rotations with a stop: linked
    roll5 = S.content_value(_content([((12.0, 0, 0), 5 * 2 * math.pi / 12.0)]))
    assert abs(roll5["rotation"] - (0.8 * 3 + 0.4 * 2)) < 0.03         # 3.2, not 4.0
    link = S.content_value(stopped)
    assert link["axis_changes"] == S.SCORE["per_axis_change"] == 4.0 and abs(link["rotation"] - 1.6) < 0.03


def test_exploit_stacked_reversals_count_once():
    """E18 (stuntcar-18, STUNTREV, 11-04): a +1 / -1 / +1 roll (each turn stopped before the next) has two
    reversals, but only one counts: its D's reversal term is one reversal's weight; the same three turns as a roll then a
    flip then a roll (two axis changes) keep both links."""
    stop = ((0.0, 0, 0), 0.05)
    rock = _content([((10.0, 0, 0), 2 * math.pi / 10.0), stop, ((-10.0, 0, 0), 2 * math.pi / 10.0), stop,
                     ((10.0, 0, 0), 2 * math.pi / 10.0)])
    assert rock["reversals"] == 2                                      # measured as before
    v = S.content_value(rock)
    assert v["reversals"] == S.SCORE["per_reversal"] == 3.0            # ... one counts (max_reversals 1)
    mixed = _content([((10.0, 0, 0), 2 * math.pi / 10.0), stop, ((0, 6.0, 0), 2 * math.pi / 6.0), stop,
                      ((10.0, 0, 0), 2 * math.pi / 10.0)])
    assert mixed["axis_changes"] == 2 and S.content_value(mixed)["axis_changes"] == 2 * S.SCORE["per_axis_change"]


def _flown_jump(ev, segments):
    """_flat_jump with a hand-made flight in the air (segments = [(body rate (rad/s, 3), seconds), ...] every control
    step): the attitude and body rates the judge measures, the net rotation from their integral."""
    ws = []
    for w, sec in segments:
        ws += [np.array(w, dtype=float)] * int(round(sec / S.DT))
    j = _flat_jump(ev, [math.degrees(float(v)) for v in np.sum(ws, axis=0) * S.DT], airtime=len(ws) * S.DT)
    j.ws, j.qs = ws, S.integrate_body_rates((1.0, 0.0, 0.0, 0.0), ws, S.DT)
    return j


def test_reversal_jumps_are_labelled_as_reversals():
    """stuntcar-21 (STUNTLABEL 11-04): a +1 / -1 roll nets 0 turns and was labelled "straight" (its D was right); a jump
    whose counted segments turn about opposite axes is labelled the reversal family with its segments in flight order.
    The label never scores: the judged jump is the same with the old label in every other field."""
    ev = S.Event(3, 1, "trick")
    stop = ((0.0, 0, 0), 0.05)
    R1, R_1, F1 = ((10.0, 0, 0), 2 * math.pi / 10.0), ((-10.0, 0, 0), 2 * math.pi / 10.0), ((0, 6.0, 0), 2 * math.pi / 6.0)
    cases = {"roll_reversal(roll_left_1,roll_right_1)": [R1, stop, R_1],
             "roll_reversal(roll_left_1,roll_right_1,roll_left_1)": [R1, stop, R_1, stop, R1],
             "reversal(roll_left_1,pitch_back_1,roll_right_1)": [R1, stop, F1, stop, R_1],
             "roll_left_1": [R1], "roll_left_1+pitch_back_1": [R1, stop, F1]}
    for label, segs in cases.items():
        new = ev.run.judge_jump(_flown_jump(ev, segs))
        assert new["trick"] == label, (new["trick"], label)
        real = S.trick_label
        S.trick_label = lambda sig, content: S.trick_name(sig)        # the label before stuntcar-21
        try:
            old = ev.run.judge_jump(_flown_jump(ev, segs))
        finally:
            S.trick_label = real
        assert {k: v for k, v in new.items() if k != "trick"} == {k: v for k, v in old.items() if k != "trick"}
        if label == "roll_reversal(roll_left_1,roll_right_1)":
            assert old["trick"] == "straight" and new["signature"] == ["straight"] and new["content"]["reversals"] == 1
            assert new["points"] > 0 and new["dd_terms"]["reversals"] == S.SCORE["per_reversal"]



def test_label_names_the_counted_rotations():
    """stuntcar-27: the display label is built from the counted segments (their rotation projected on the body axes),
    so it names what was scored. It was built from the body-rate integral, which can end more than 30 deg short of a
    counted turn when the next rotation tilts the body: a counted 359.6 deg roll + 362.9 deg back flip (integral
    roll 326.6 deg) read pitch_back_1. The label never scores."""
    sig = (("pitch", 1, 1),)                                   # trick_difficulty's sig from rot_deg [326.6, 350.4, 68.4]
    content = dict(segments=[dict(deg=359.6, axis=[1.0, 0.0, 0.0]), dict(deg=362.9, axis=[-0.02, 0.98, 0.2])])
    assert S.trick_label(sig, content) == "roll_left_1+pitch_back_1"
    two_rolls = dict(segments=[dict(deg=364.0, axis=[1.0, 0.0, -0.01]), dict(deg=395.7, axis=[-0.03, -1.0, -0.03]),
                               dict(deg=375.0, axis=[1.0, 0.0, 0.0])])             # roll, front flip, roll
    assert S.trick_label((("roll", 1, 1), ("pitch", -1, 1)), two_rolls) == "roll_left_2+pitch_front_1"
    assert S.trick_label(("straight",), dict(segments=[])) == "straight"
    assert S.trick_label((("roll", 1, 1),), None) == "roll_left_1"                    # no content: the sig as before
    stop = ((0.0, 0, 0), 0.05)
    flown = _content([((10.0, 0, 0), 2 * math.pi / 10.0), stop, ((0, 6.0, 0), 2 * math.pi / 6.0)])
    assert S.trick_label((("roll", 1, 1), ("pitch", 1, 1)), flown) == "roll_left_1+pitch_back_1"
    rev = _content([((10.0, 0, 0), 2 * math.pi / 10.0), stop, ((-10.0, 0, 0), 2 * math.pi / 10.0)])
    assert S.trick_label(("straight",), rev) == "roll_reversal(roll_left_1,roll_right_1)"   # reversals as before

def test_exploit_second_link_bonus_once():
    """E19 (stuntcar-20, 11-04): +3.0 once for a jump with two counted links: roll-flip-roll (two axis changes) and
    roll-roll back-flip (a reversal + an axis change) get it; a +1 / -1 / +1 rocking roll (reversals capped at one), a
    single link, a free tumble and a three-link jump get no more than one second-link bonus (stuntcar-22: a third link
    earns its own bonus, E20)."""
    stop = ((0.0, 0, 0), 0.05)
    R1, R_1, F1 = ((10.0, 0, 0), 2 * math.pi / 10.0), ((-10.0, 0, 0), 2 * math.pi / 10.0), ((0, 6.0, 0), 2 * math.pi / 6.0)
    rfr = S.content_value(_content([R1, stop, F1, stop, R1]))
    rrf = S.content_value(_content([R1, stop, R_1, stop, F1]))
    rock = S.content_value(_content([R1, stop, R_1, stop, R1]))
    rf = S.content_value(_content([R1, stop, F1]))
    rfrf = S.content_value(_content([R1, stop, F1, stop, R1, stop, F1]))
    assert rfr["second_link"] == rrf["second_link"] == rfrf["second_link"] == S.SCORE["per_second_link"] == 3.0
    assert rock["second_link"] == 0.0 and rf["second_link"] == 0.0
    drift = [np.array((8.0 * math.cos(min(1.0, max(0.0, (k - 70) / 60.0)) * math.pi / 2),
                       8.0 * math.sin(min(1.0, max(0.0, (k - 70) / 60.0)) * math.pi / 2), 0.0)) for k in range(200)]
    tumble = S.flight_content(S.integrate_body_rates((1.0, 0.0, 0.0, 0.0), drift, 0.01), drift, 0.01)
    assert S.content_value(tumble)["second_link"] == 0.0


def test_exploit_third_link_bonus_once():
    """E20 (stuntcar-22, 11-05): +6.0 once more for a jump with three counted links (reversals as
    counted, at most 1, + axis changes), on top of the second link's +3.0: roll-flip-roll-roll back, roll-roll back-
    flip-roll and flip-roll-flip-roll get it; a fourth link adds nothing; stacked reversals (counted once), a free tumble,
    single- and two-link jumps get none, and their judged jumps are unchanged in every field."""
    stop = ((0.0, 0, 0), 0.05)
    R1, R_1, F1 = ((10.0, 0, 0), 2 * math.pi / 10.0), ((-10.0, 0, 0), 2 * math.pi / 10.0), ((0, 6.0, 0), 2 * math.pi / 6.0)
    sc = S.SCORE
    assert sc["per_third_link"] == 6.0 and sc["per_second_link"] == 3.0
    three = {"rfrr'": [R1, stop, F1, stop, R1, stop, R_1], "rr'fr": [R1, stop, R_1, stop, F1, stop, R1],
             "frfr": [F1, stop, R1, stop, F1, stop, R1]}
    for name, segs in three.items():
        cv = S.content_value(_content(segs))
        assert cv["second_link"] == 3.0 and cv["third_link"] == 6.0, (name, cv)
    four = S.content_value(_content([R1, stop, F1, stop, R1, stop, F1, stop, R1]))       # 4 axis changes: 4 links
    assert four["axis_changes"] == 16.0 and four["second_link"] == 3.0 and four["third_link"] == 6.0
    five = S.content_value(_content([R1, stop, F1, stop, R1, stop, F1, stop, R1, stop, R_1]))   # 4 axis changes + a reversal
    assert five["second_link"] == 3.0 and five["third_link"] == 6.0
    none = {"stacked reversals then a flip": [R1, stop, R_1, stop, R1, stop, F1],      # 2 reversals (1 counted) + 1 axis change
            "rocking roll x4": [R1, stop, R_1, stop, R1, stop, R_1],                      # 3 reversals, 1 counted
            "roll-flip-roll": [R1, stop, F1, stop, R1], "roll-flip": [R1, stop, F1], "roll": [R1]}
    for name, segs in none.items():
        assert S.content_value(_content(segs))["third_link"] == 0.0, name
    drift = [np.array((8.0 * math.cos(min(1.0, max(0.0, (k - 70) / 60.0)) * math.pi / 2),
                       8.0 * math.sin(min(1.0, max(0.0, (k - 70) / 60.0)) * math.pi / 2), 0.0)) for k in range(400)]
    drift += [np.array((0.0, 8.0 * math.cos(min(1.0, (k / 60.0)) * math.pi / 2), 8.0 * math.sin(min(1.0, (k / 60.0)) * math.pi / 2)))
              for k in range(300)]
    tumble = S.flight_content(S.integrate_body_rates((1.0, 0.0, 0.0, 0.0), drift, 0.01), drift, 0.01)
    assert S.content_value(tumble)["third_link"] == 0.0
    # the judged jump: +6.0 D (and its points D x E) for the three-link jump only; every other jump unchanged in every
    # field but dd_terms.third_link = 0 (the judgement with the bonus off, i.e. stuntcar-21)
    ev = S.Event(3, 1, "trick")
    cases = dict(three, **{k: v for k, v in none.items()})
    for name, segs in cases.items():
        new = ev.run.judge_jump(_flown_jump(ev, segs))
        S.SCORE["per_third_link"] = 0.0
        try:
            old = ev.run.judge_jump(_flown_jump(ev, segs))
        finally:
            S.SCORE["per_third_link"] = 6.0
        if name in three:
            assert new["dd_terms"]["third_link"] == 6.0 and old["dd_terms"]["third_link"] == 0.0, name
            assert abs(new["dd"] - old["dd"] - 6.0) < 1e-6, (name, new["dd"], old["dd"])
            assert new["points"] > old["points"] > 0, name
        else:
            assert new == old, name

