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
    j.mt.update(touchdown_x=ev.course["jumps"][0]["zone"]["x0"] + 5.0, touchdown_roll_deg=20.0)
    assert "tilted" in run.judge_jump(j)["fail"]
    j.mt.update(touchdown_roll_deg=0.0, min_clearance=-0.2)
    assert run.judge_jump(j)["fail"]                               # touched the row
    j.mt.update(min_clearance=0.4)
    ok = run.judge_jump(j)
    assert not ok["fail"] and ok["points"] > 0


def test_b9_reference_skill_flies_every_case():
    """Robot and mode rule 2 (B9) for the car: a sample of the API-test cases (hidden and public: runs of our reference
    player's matches) is flown by our low-level reference controller (lowlevel/reference, from the toolkit only) within
    the contract, with commands inside the thrust schema (no refusal)."""
    import importlib.util
    import tomllib
    from skilleval import cases as C
    from skilleval.sandbox import InProcessSkill
    here = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("stuntcar_evaluator", here / "lowlevel" / "evaluator.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    lo = tomllib.loads((here / "sport.toml").read_text())["modes"]["low"]["cases"]
    rows = C.load(here / lo["hidden"])
    assert rows, "no API-test cases (python3 lowlevel/evaluator.py make-cases)"
    ref = ev.reference_module()
    for case in rows[:: max(1, len(rows) // 6)]:
        ref._ctl = None
        m = ev.api_case(case, InProcessSkill(ref))
        assert m["refused"] == 0, case["id"]
        assert ev.CONTRACTS[case["skill"]].judge(m)["success"], (case["id"], m)
