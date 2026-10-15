"""drone's own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py after the
generic suite) and the B9 feasibility test of the fly skill. Run alone (in the sport's image):
python3 -m core.testkit tests sports/drone/plugin.py."""
import json
import math
import os
import tempfile
import threading
import time
import tomllib
from pathlib import Path

import mujoco
import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
import race  # noqa: E402  (the plugin's directory is on sys.path now)
from race import BOUNDS, DT, Event, Heat, Race  # noqa: E402

DUEL = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
SINGLE = MatchConfig(sport="drone", format="racing", seats=("A",), seed=123457, first="A", action_level="low",
                     level=3)
DOWN = {"type": "acro", "throttle": 0.0, "rates": [0.0, 0.0, 0.0], "duration": 1.0}


def _toml():
    return tomllib.loads((HERE / "sport.toml").read_text())


def _evaluator():
    import importlib.util
    spec = importlib.util.spec_from_file_location("drone_evaluator", HERE / "lowlevel" / "evaluator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def coast(r, ticks, throttle=None, rates=(0.0, 0.0, 0.0)):
    """Hold one acro command (default: the hover throttle the round starts with) for `ticks` control steps."""
    th = r.command["throttle"] if throttle is None else throttle
    for k in range(ticks):
        if r.done:
            break
        if k % 50 == 0:
            r.act({"throttle": th, "rates": list(rates), "duration": 1.0})
        r.step()


def test_exploit_fly_over_or_under_panel():
    assert race.PANEL_HEIGHT >= race.HALL["z"][1] >= BOUNDS["z"][1]
    for seed in (3, 303):
        p = Race(seed, 3).panels[0]
        face = np.array([math.cos(p.yaw - math.pi / 2), math.sin(p.yaw - math.pi / 2), 0.0])   # the panel's normal
        for z in (BOUNDS["z"][1] - 0.12, BOUNDS["z"][0] + 0.08):          # just under the ceiling / above the floor
            r = Race(seed, 3)
            r.data.qpos[:3] = [p.center[0] - 0.8 * face[0], p.center[1] - 0.8 * face[1], z]
            r.data.qvel[:] = 0
            r.data.qvel[:3] = 3.0 * face
            mujoco.mj_forward(r.model, r.data)
            coast(r, 150)
            assert r.reason in ("collision", "out_of_bounds"), (seed, z, r.reason)
            assert np.dot(r.data.qpos[:3] - p.center, face) < 0.2, "the drone got past the panel"


def test_exploit_skip_or_reverse_gate_does_not_count():
    r = Race(101, 1)
    g = r.gates[0]
    n = g.normal
    assert g.crossed(g.center - 0.1 * n, g.center + 0.1 * n) is not None
    assert g.crossed(g.center + 0.1 * n, g.center - 0.1 * n) is None             # backwards
    lateral = np.array([-n[1], n[0], 0.0]) * (g.width / 2 - race.RADIUS + 0.02)
    assert g.crossed(g.center + lateral - 0.1 * n, g.center + lateral + 0.1 * n) is None   # inside the margin
    g2 = r.gates[1]                                     # passing gate 2 first does not count
    r.data.qpos[:3] = g2.center - 0.6 * g2.normal
    r.data.qvel[:3] = 3.0 * g2.normal
    mujoco.mj_forward(r.model, r.data)
    coast(r, 60)
    assert r.passed == 0
    r = Race(101, 1)                                    # a lap needs every gate: after gate N comes gate 1 again
    assert r.next_gate() == 1 and r.total == race.LAPS * r.n + 1
    r.passed = r.n
    assert r.next_gate() == 1 and r.lap() == 1
    r.passed = r.n + 1
    assert r.next_gate() == 2 and r.lap() == 2


def test_exploit_stalling_and_leaving_lose():
    r = Race(101, 1)                                    # hovering: no gate, no result (the time limit or the floor
    coast(r, round(r.cfg["limit"] / DT) + 5)            # once the battery sags)
    assert r.reason in ("time_limit", "collision", "out_of_bounds") and not r.result()["finished"] and r.passed == 0
    r = Race(101, 1)                                    # climbing out of the arena
    coast(r, 600, throttle=1.0)
    assert r.reason in ("out_of_bounds", "collision") and r.passed == 0
    r = Race(101, 1)                                    # diving: the floor's safety line (z > 0.15 m)
    coast(r, 300, throttle=0.0)
    assert r.reason in ("collision", "out_of_bounds") and r.passed == 0


def test_exploit_review_stalling_forfeits():
    """Both seats dive (a tied heat 1, review due); A reviews, B does not: B loses by ready_timeout (valid)."""
    from core.realtime import RealtimeService
    env = {"READY_TIMEOUT_S": "1.0", "START_TIMEOUT_S": "30", "BARRIER_LEAD_S": "0.05", "RCB_ACT_RULE": "program",
           "PLAYER_MODE_A": "oracle", "PLAYER_MODE_B": "oracle", "RCB_BROADCAST": "0"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        cfg = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A",
                          action_level="low", slowdown=0.05)
        with tempfile.TemporaryDirectory() as tmp:
            svc = RealtimeService(SPORT, PLUGIN, cfg, Path(tmp))
            threading.Thread(target=svc.loop, daemon=True).start()
            post = svc.routes(True)
            th = [threading.Thread(target=post["start"], args=(s, {}), daemon=True) for s in "AB"]
            for t in th:
                t.start()
            for t in th:
                t.join(30)
            for s in "AB":
                assert post["act"](s, DOWN)[0] == 200
            t0 = time.time()
            while svc.phase != "review" and time.time() - t0 < 120:
                time.sleep(0.05)
            assert svc.phase == "review" and svc.m.ev.closed[0]["winner"] is None, svc.phase
            assert post["act"]("A", DOWN)[0] == 409                      # frozen during the review
            threading.Thread(target=post["ready"], args=("A", {"why": "w", "plan": "p"}), daemon=True).start()
            t0 = time.time()
            while not svc.finalized and time.time() - t0 < 120:
                time.sleep(0.1)
            d = json.loads((Path(tmp) / "final.json").read_text())
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert d["reason"] == "ready_timeout" and d["forfeiting"] == "B" and d["match_winner"] == "A", d["reason"]
    assert d["valid_trial"] and d["deterministic"], d["errors"]


def test_exploit_bad_and_frozen_actions_are_refused():
    m, low, high = SPORT.build(DUEL), SPORT.action_layer("low"), SPORT.action_layer("high")
    d0 = m.state_digest()
    good = {"type": "acro", "throttle": 0.5, "rates": [0.0, 0.0, 0.0], "duration": 0.5}
    for body in ({**good, "throttle": 1.2}, {**good, "throttle": -0.1}, {**good, "rates": [12.0, 0.0, 0.0]},
                 {**good, "rates": [0.0, 0.0, 7.5]}, {**good, "rates": [0.0, 0.0]}, {**good, "duration": 2.0},
                 {**good, "duration": 0.001}, {**good, "throttle": float("nan")}, {**good, "throttle": "1"},
                 {k: v for k, v in good.items() if k != "rates"}, {**good, "spin": 1.0}, {"type": "goto", "x": 3.0},
                 {"throttle": 0.5, "rates": [0, 0, 0], "duration": 0.5}):
        try:
            low.parse("A", body, m, {})
            raise AssertionError(f"accepted {body}")
        except Refused as e:
            assert e.code == 400, (body, e.code)
    fly = {"type": "fly", "vx": 1.0, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0, "duration": 0.5}
    for body in ({**fly, "vx": 25.5}, {**fly, "vz": 5.5}, {**fly, "yaw_rate": 7.0}, {**fly, "duration": 0.01},
                 {**fly, "vy": float("inf")}, {k: v for k, v in fly.items() if k != "vz"}, {**fly, "throttle": 0.5}):
        try:
            high.parse("A", body, m, {})
            raise AssertionError(f"accepted {body}")
        except Refused as e:
            assert e.code == 400, (body, e.code)
    assert m.state_digest() == d0 and m.k == 0
    assert low.parse("A", good, m, {})["throttle"] == 0.5 and high.parse("A", fly, m, {})["vx"] == 1.0
    m.apply("A", DOWN)                                  # A dives: its flight ends, B flies on
    while not m.ev.heat.races["A"].done:
        m.step()
    for layer, body in ((low, good), (high, fly)):
        try:
            layer.parse("A", body, m, {})
            raise AssertionError("an act after the own flight ended was accepted")
        except Refused as e:
            assert e.code == 409
    assert "ignored" in m.apply("A", good)              # the world ignores a late command (e.g. a layer's tick)


def _numbers(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers(v, out)
    elif isinstance(obj, float):
        out.append(obj)
    return out


def test_exploit_world_state_hidden():
    from core import local
    for cfg in (SINGLE, MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=123457, first="A",
                                    action_level="high")):
        m = SPORT.build(cfg)
        for _ in range(30):
            m.step()
        spec = local.seat_spec(SPORT, cfg, "A", m, plugin=PLUGIN)
        obs = m.observe("A")
        text = json.dumps([spec, obs], default=float)
        assert '"seed"' not in text and str(cfg.seed) not in text
        r = m.ev.heat.races["A"]
        hidden = [float(x) for g in r.gates[1:] for x in g.center[:2]]     # gate 1 is 5 m ahead of the start (spec)
        hidden += [float(x) for p in r.panels for x in p.center[:2]]
        hidden += [float(x) for h in r.shutters for x in (h.period, h.phase)]
        hidden += [float(x) for x in r.wind_phase]
        shown = _numbers([spec, obs], [])
        for h in hidden:
            assert not any(abs(h - v) < 1e-9 for v in shown), h
    assert "seed" not in Race(123457, 2).spec()["configuration"]


def test_exploit_separate_identical_worlds():
    h = Heat(1, 2, 1, ("A", "B"))
    a, b = h.races["A"], h.races["B"]
    assert a.xml == b.xml and a.fingerprint == b.fingerprint and a.model is not b.model
    assert np.array_equal(a.wind_phase, b.wind_phase)
    assert [(s.period, s.phase) for s in a.shutters] == [(s.period, s.phase) for s in b.shutters]
    hover = a.command["throttle"]
    for k in range(300):                               # the same actions give the same flight on either seat
        if k % 40 == 0:
            act = {"throttle": hover + 0.02, "rates": [0.1 * math.sin(k), 0.3, 0.2], "duration": 0.3}
            h.act("A", act)
            h.act("B", act)
        h.step()
        if h.done:
            break
    assert a.state_hash() == b.state_hash() and h.checkpoints["A"] == h.checkpoints["B"]
    m1, m2 = SPORT.build(DUEL), SPORT.build(DUEL)       # B's commands never reach A's world or observation
    m2.apply("B", {"type": "acro", "throttle": 0.7, "rates": [0.5, 0.3, 0.2], "duration": 1.0})
    for _ in range(150):
        m1.step()
        m2.step()
    assert m1.ev.heat.races["A"].state_hash() == m2.ev.heat.races["A"].state_hash()
    assert m1.observe("A") == m2.observe("A") and m1.cameras("A") == m2.cameras("A")
    assert m1.render_state() == m2.render_state()       # the course scene holds no drone at all
    assert m1.ev.heat.races["B"].state_hash() != m2.ev.heat.races["B"].state_hash()


def _closed(winners, ra=None, rb=None):
    def res(finished=False, t=None, gates=0, last=None):
        return dict(finished=finished, finish_time_s=t if finished else None, gates_passed=gates,
                    last_gate_time_s=last if gates else None)
    return [dict(number=i + 1, winner=w, results={"A": ra or res(), "B": rb or res()}) for i, w in enumerate(winners)]


def test_exploit_no_draw_tiebreak_chain():
    res = lambda g, last: dict(finished=False, finish_time_s=None, gates_passed=g, last_gate_time_s=last)  # noqa: E731
    m = SPORT.build(DUEL)
    names = [n for n, _ in m.tiebreaks()]
    assert names == ["heat_wins", "most_heat_wins", "best_results", "last_heat_winner", "lot"]
    ev = m.ev
    ev.over = True
    for closed, want in ((_closed(["A", None, "A"]), ("A", "heat_wins")),
                         (_closed(["A", None, None, None, None]), ("A", "most_heat_wins")),
                         (_closed([None] * 5, res(2, 9.0), res(3, 12.0)), ("B", "best_results"))):
        ev.closed = closed
        rule = dict(m.tiebreaks())[want[1]]
        assert ev.duel_winner() == want and rule(m) == want[0]
    for seed in range(20):                              # nothing separates them: the seeded lot still decides
        e2 = Event(seed, 2, ("A", "B"))
        e2.over, e2.closed = True, _closed([None] * 5)
        assert e2.duel_winner()[0] in ("A", "B") and e2.duel_winner()[1] == "lot"
    ev2 = Event(2, 2, ("A", "B"))                       # a tied heat is re-flown
    for _ in range(3):
        h = ev2.heat
        for r in h.races.values():
            r.reason, r.done = "x", True
        h.done, h.end = True, "all_done"
        ev2.close_heat()
        assert ev2.closed[-1]["winner"] is None
    assert not ev2.over and ev2.heat.number == 4


def test_exploit_vehicle_limits_hold():
    """Full throttle: no motor beyond its full duty at the battery's (sagging) voltage; the body rates stay within the
    flight controller's; the battery sags under load; the duty never leaves [idle, 1]."""
    r = Race(7, 1)
    v0 = r.v_term
    worst = 0.0
    for k in range(60):
        r.act({"throttle": 1.0, "rates": [float(race.RATE_MAX[0]), -float(race.RATE_MAX[1]), float(race.RATE_MAX[2])],
               "duration": 0.05})
        r.step()
        full = race.K_F * (race.VEHICLE["rotor_speed_max_rad_s"] * r.v_term / race.VEHICLE["v_ref_V"]) ** 2
        worst = max(worst, float(np.max(r.thrust)) / (full * 1.25 * 1.06))   # inflow (<= 1.25) and ground effect
        assert np.all(r.duty <= 1.0 + 1e-12) and np.all(r.duty >= race.FC["idle_duty"] - 1e-12)
        assert np.all(np.abs(r.data.qvel[3:6]) <= race.RATE_MAX * 1.35), r.data.qvel[3:6]
        if r.done:
            break
    assert worst <= 1.0 + 1e-9, worst
    assert r.v_term < v0 - 0.5, (v0, r.v_term)          # the battery sags under full load


def test_exploit_toolkit_is_the_manifest():
    import ast
    import importlib.util
    from skilleval import declare, toolkit
    assert toolkit.problems(HERE / "seat" / "toolkit.toml", "drone", "low") == []
    rows = declare.check("drone", _toml(), HERE)
    assert all(ok for _, ok, _ in rows), [r for r in rows if not r[1]]
    src = (HERE / "seat" / "lib" / "quad_model.py").read_text()
    imps = {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
    imps |= {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)}
    assert imps <= {"math", "numpy", "__future__"}, imps                    # nothing of the simulator
    spec = importlib.util.spec_from_file_location("quad_model", HERE / "seat" / "lib" / "quad_model.py")
    qm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qm)
    assert qm.VEHICLE == {k: race.VEHICLE[k] for k in qm.VEHICLE} and qm.FC == {k: race.FC[k] for k in qm.FC}
    r = Race(5, 1)                                      # free flight: the model and the simulator agree
    q = qm.Quad.from_state(r.telemetry())
    q.duty, q.rate_i = r.duty.copy(), r.rate_i.copy()
    hover = r.command["throttle"]
    for k in range(300):
        th = hover + (0.15 if 50 <= k < 80 else 0.0)
        rates = [0.0, 1.5, 0.0] if 100 <= k < 130 else ([-1.0, 0.0, 0.8] if 150 <= k < 200 else [0.0, 0.0, 0.0])
        r.act({"throttle": th, "rates": rates, "duration": 0.01})
        r.step()
        q.step(th, rates)
        if r.done:
            break
        assert np.linalg.norm(q.pos - r.data.qpos[:3]) < 0.01, k
        assert np.linalg.norm(q.vel - r.data.qvel[:3]) < 0.01, k


def test_exploit_hidden_cases_stay_in_the_simulator():
    from skilleval import cases as C
    from skill_api import FLY
    d = _toml()
    cs = d["modes"]["low"]["cases"]
    hidden, public = C.load(HERE / cs["hidden"]), C.load(HERE / cs["public"])
    assert C.problems(hidden, public, FLY) == []
    seat = d["seat"]["low"]["files"]
    assert seat[cs["practice_path"]] == cs["public"]
    assert all(not cs["hidden"].startswith(v.rstrip("/")) for v in seat.values())
    assert all(set(c) <= set(C.PRACTICE_KEYS) for c in public)
    assert not any("start" in c or "seed" in json.dumps(c.get("state", {})) for c in public)


def test_exploit_inloop_raw_acro_refused():
    """With the skill in the loop a raw acro command is refused (409) while the drone flies; fly calls are taken."""
    import plugin as P
    from skilleval.inloop import layer_from_env
    with tempfile.TemporaryDirectory() as tmp:
        os.chmod(tmp, 0o755)                             # the skill host may run the skill as nobody (as root)
        (Path(tmp) / "fly.py").write_text((HERE / "lowlevel" / "reference" / "fly.py").read_text()
                                          .replace('"/opt/drone/lib"', repr(str(HERE / "seat" / "lib"))))
        os.chmod(Path(tmp) / "fly.py", 0o644)
        env = {"RCB_SKILL_INLOOP_A": tmp, "RCB_SKILL_INLOOP_TIMING": "free"}
        layer = layer_from_env(P.AcroLayer(), P.CONTRACTS, P._decl(), spec=P.inloop_skill_spec, control_dt=DT,
                               seats=("A",), raw_allowed=lambda seat, m, cmd: not m.flying(seat), environ=env)
        try:
            cfg = MatchConfig(sport="drone", format="racing", seats=("A",), seed=1, first="A", action_level="low",
                              level=1)
            m = SPORT.build(cfg)
            try:
                layer.parse("A", {"type": "acro", "throttle": 0.5, "rates": [0, 0, 0], "duration": 0.5}, m, {})
                raise AssertionError("raw acro accepted in flight")
            except Refused as e:
                assert e.code == 409
            cmd = layer.parse("A", {"type": "fly", "vx": 2.0, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0,
                                    "duration": 0.5}, m, {})
            low, info = layer.lower("A", cmd, None, m)
            assert low["type"] == "acro" and info["ok"], info
        finally:
            layer.close()


def test_b9_every_fly_request_is_feasible():
    """Robot and mode rule 2 (B9) for the fly skill: every API-test request (the hidden ones, with their start
    states) is met by our implementation from its start state within the contract's tolerances, without a contact or
    a refused command."""
    from skilleval import cases as C
    from skilleval.sandbox import InProcessSkill
    from skill_api import FLY
    ev = _evaluator()
    lo = _toml()["modes"]["low"]["cases"]
    cases = [c for c in C.load(HERE / lo["hidden"]) if "start" in c]
    assert len(cases) >= 50
    for c in cases:
        m = ev.api_case(c, InProcessSkill(ev.platform(), context={"spec": ev.skill_spec()}))
        assert FLY.judge(m)["success"], (c["id"], m)
