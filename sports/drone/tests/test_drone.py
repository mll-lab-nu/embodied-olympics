"""drone's own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py after the
generic suite) and the B9 feasibility test of the fly skill. Run alone (in the sport's image):
python3 -m core.testkit tests sports/drone/plugin.py."""
import json
import math
import os
import re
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


def test_exploit_review_stalling_gains_nothing():
    """Both seats dive or fall silent (a tied heat 1, review due); A reviews, B does not. Since core 0.4.0 a missing review never
    loses (core/realtime.py timeout): it is recorded (final.json review_missing) and the world runs on when the
    window closes, so B gains nothing by stalling: the match goes on to match_over, valid and deterministic. The
    service is aborted in any case before the test returns, so a failure never leaves its threads running."""
    from core.realtime import RealtimeService
    env = {"READY_TIMEOUT_S": "1.0", "START_TIMEOUT_S": "30", "BARRIER_LEAD_S": "0.05", "RCB_ACT_RULE": "program",
           "PLAYER_MODE_A": "oracle", "PLAYER_MODE_B": "oracle", "RCB_BROADCAST": "0"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    d, svc = None, None
    try:
        cfg = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A",
                          action_level="low", slowdown=0.05)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                svc = RealtimeService(SPORT, PLUGIN, cfg, Path(tmp))
                threading.Thread(target=svc.loop, daemon=True).start()
                post = svc.routes(True)
                th = [threading.Thread(target=post["start"], args=(s, {}), daemon=True) for s in "AB"]
                for t in th:
                    t.start()
                for t in th:
                    t.join(30)
                t0 = time.time()                 # start returns at once (D2): the world runs after the barrier
                while svc.phase != "running" and time.time() - t0 < 30:
                    time.sleep(0.01)
                for s in "AB":                   # both dive; at slowdown 0.05 the heat may already be over (both
                    code, body = post["act"](s, DOWN)     # silent drones disarmed by the failsafe): a tied heat too
                    assert code in (200, 409), (s, code, body.get("code"), body.get("error"))   # 409: already frozen
                t0 = time.time()
                while svc.phase != "review" and time.time() - t0 < 120:
                    time.sleep(0.05)
                assert svc.phase == "review" and svc.m.ev.closed[0]["winner"] is None, svc.phase
                assert post["act"]("A", DOWN)[0] == 409                  # frozen during the review
                threading.Thread(target=post["ready"], args=("A", {"why": "w", "plan": "p"}), daemon=True).start()
                t0 = time.time()
                while not svc.finalized and time.time() - t0 < 300:
                    time.sleep(0.1)
                assert svc.finalized, f"the match did not end (phase {svc.phase})"
                d = json.loads((Path(tmp) / "final.json").read_text())
            finally:
                _stop_service(svc)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    missing = [(r["seat"], r["after_unit"]) for r in d["review_missing"]]
    first = min(u for _, u in missing) if missing else None
    assert ("B", first) in missing and ("A", first) not in missing, d["review_missing"]   # B's review recorded missing
    assert d["reason"] == "match_over" and not d.get("forfeiting"), (d["reason"], d.get("forfeiting"))
    assert d["valid_trial"] and d["deterministic"], d["errors"]


def _stop_service(svc, wait_s=60.0):
    """A test's service down for good: aborted when it still runs (a platform fault, void), then waited for until its
    final.json is written (the replay subprocess and the workers finish), so no thread outlives the test."""
    if svc is None:
        return
    if not getattr(svc, "finalizing", False):
        svc.abort("test cleanup")
    t0 = time.time()
    while not getattr(svc, "finalized", False) and time.time() - t0 < wait_s:
        time.sleep(0.1)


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
        hidden = [float(x) for g in r.gates[1:] for x in g.center[:2]]     # gate 1 relative to the start is in spec
        hidden += [float(x) for p in r.panels for x in p.center[:2]]
        hidden += [float(x) for h in r.shutters for x in (h.period, h.phase)]
        hidden += [float(x) for x in r.wind_phase]
        shown = _numbers([spec, obs], [])
        for h in hidden:
            assert not any(abs(h - v) < 1e-9 for v in shown), h
    assert "seed" not in Race(123457, 2).spec()["configuration"]


def test_exploit_same_heat_for_every_seat():
    """One shared world: the same course, wind and shutters for every drone; heat 1 FIRST_PLAYER on the left slot,
    heat 2 swapped (race: rotated); the same commands from the same slot give the same flight on either seat (the
    seats swap slots with FIRST_PLAYER); no other drone's position in the observation."""
    assert race.heat_slots("duel", ("A", "B"), 1, 5) == {"A": 0, "B": 1}
    assert race.heat_slots("duel", ("A", "B"), 2, 5) == {"B": 0, "A": 1}
    rot = [race.heat_slots("race", ("A", "B", "C", "D"), n, 5) for n in (1, 2, 3, 4)]
    assert all(sorted(r[s] for r in rot) == [0, 1, 2, 3] for s in "ABCD")    # every seat once from every slot
    m1 = SPORT.build(DUEL)
    m2 = SPORT.build(MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="B",
                                 action_level="low"))
    assert m1.ev.heat.slots == {"A": 0, "B": 1} and m2.ev.heat.slots == {"B": 0, "A": 1}
    hover = m1.ev.heat.races["A"].command["throttle"]
    for k in range(200):
        if k % 40 == 0:
            act = {"type": "acro", "throttle": hover + 0.01, "rates": [0.05 * math.sin(k), 0.2, 0.1], "duration": 0.3}
            m1.apply("A", act)
            m2.apply("B", act)
        m1.step()
        m2.step()
    t1, t2 = m1.ev.heat.races["A"].truth(), m2.ev.heat.races["B"].truth()
    assert t1 == t2, (t1["position"], t2["position"])
    assert m1.ev.heat.races["A"].telemetry() == m2.ev.heat.races["B"].telemetry()   # the IMU's noise: by slot
    obs = json.dumps(m1.observe("A"), default=float)
    b = m1.ev.heat.races["B"].truth()["position"]
    assert not any(f"{x:.6f}"[:8] in obs for x in b if abs(x) > 1e-3)


def _pair(seed=1):
    """A duel heat with both drones teleported near the hall's centre (no gate, shutter or wall within 5 m)."""
    h = Heat(seed, 2, 1, ("A", "B"), kind="duel")
    w = h.world
    return h, w, w.crafts["A"], w.crafts["B"]


def _place(w, c, pos, vel=(0.0, 0.0, 0.0)):
    w.data.qpos[c.qa:c.qa + 3] = pos
    w.data.qpos[c.qa + 3:c.qa + 7] = [1.0, 0.0, 0.0, 0.0]
    w.data.qvel[c.va:c.va + 6] = 0.0
    w.data.qvel[c.va:c.va + 3] = vel
    c.history = [(np.array(vel, float), float(np.linalg.norm(vel)))] * race.HISTORY
    mujoco.mj_forward(w.model, w.data)


def _fly(h, cmds, steps=400):
    """Each seat's fly target (vx, vy, vz) through the platform's controller until a mid-air collision."""
    import flyskill
    import plugin
    ctl = {s: flyskill.FlyController(plugin.skill_spec()) for s in cmds}
    for k in range(steps):
        for s, v in cmds.items():
            c = h.world.crafts[s]
            if c.done:
                continue
            st = c.status(truth=True)            # the platform's fly controller flies on the true state
            st["step"] = h.world.tick
            v_now = v(k) if callable(v) else v
            cmd = ctl[s].fly(*v_now, 0.0, 0.2, st) if k % 10 == 0 else ctl[s].step(st) if k % 2 == 0 else None
            if cmd:
                c.act({x: cmd[x] for x in ("throttle", "rates", "duration")})
        h.step()
        if h.world.incidents or h.done:
            break
    return h.world.incidents


def test_exploit_ramming_is_at_fault():
    h, w, a, b = _pair()
    _place(w, b, (21.0, 0.03, 3.0))
    _place(w, a, (20.0, 0.0, 3.0), (6.0, 0.0, 0.0))     # A already at speed, 1 m behind B (the drones are thin)
    inc = _fly(h, {"A": (6.0, 0.0, 0.0), "B": (0.0, 0.0, 0.0)})
    assert inc and inc[-1]["at_fault"] == "A" and inc[-1]["rule"] == "closing", inc
    assert a.disqualified and not b.disqualified and a.reason == b.reason == "collision"
    res = {s: c.result() for s, c in w.crafts.items()}
    assert race.placing_key(res["B"]) < race.placing_key(res["A"])            # the rammer is placed last
    ev = Event(1, 2, ("A", "B"))                       # three at-fault collisions lose the duel
    for n in range(3):
        ev.heat.world.incidents.append(dict(tick=1, time=0.01, drones=["A", "B"], at_fault="A", rule="closing",
                                            closing={}, before_gate_1=False))
        for c in ev.heat.races.values():
            c.reason, c.done = "collision", True
        ev.heat.done, ev.heat.end = True, "all_done"
        ev.close_heat()
        if ev.over:
            break
    assert ev.over and ev.out == "A" and ev.duel_winner() == ("B", "disqualification"), ev.warnings


def test_heat_and_race_contact_is_not_penalised():
    """Formats heat and race (revision 14, 11-01): a mid-air contact ends both flights, but nobody is at fault or
    warned (incidental contact is not penalised); each drone keeps its progress, so the rammer (the faster closer)
    gains no place on the drone it hit. The duel keeps the fault call (test_exploit_ramming_is_at_fault)."""
    h = Heat(1, 2, 1, ("A", "B", "C"), kind="race")
    w = h.world
    a, b = w.crafts["A"], w.crafts["B"]
    _place(w, b, (21.0, 0.03, 3.0))
    _place(w, a, (20.0, 0.0, 3.0), (6.0, 0.0, 0.0))
    _place(w, w.crafts["C"], (20.0, 6.0, 3.0))
    inc = _fly(h, {"A": (6.0, 0.0, 0.0), "B": (0.0, 0.0, 0.0), "C": (0.0, 0.0, 0.0)})
    assert inc and inc[-1]["at_fault"] is None and inc[-1]["rule"] == "incidental (closing)", inc
    assert a.reason == b.reason == "collision" and not a.disqualified and not b.disqualified
    ev = Event(1, 2, ("A", "B", "C"), kind="race")
    ev.heat.world.incidents.append(dict(tick=1, time=0.01, drones=["A", "B"], at_fault=None, rule="incidental (closing)",
                                        closing={}, before_gate_1=False))
    for c in ev.heat.races.values():
        c.reason, c.done = "collision", True
    ev.heat.done, ev.heat.end = True, "all_done"
    ev.close_heat()
    assert ev.warnings == {"A": 0, "B": 0, "C": 0}


def test_heat_format_three_drones_three_heats():
    """Format heat (revision 14): seats A-C, three counted heats with the start slots rotated (every seat once from
    every slot), F9U points 1-2-3, level 2; /spec says three drones and three heats."""
    rot = [race.heat_slots("race", ("A", "B", "C"), n, 5) for n in (1, 2, 3)]
    assert all(sorted(r[x] for r in rot) == [0, 1, 2] for x in "ABC")
    cfg = MatchConfig(sport="drone", format="heat", seats=("A", "B", "C"), seed=2, first="A", action_level="low")
    m = SPORT.build(cfg)
    assert m.kind == "race" and m.level == race.DUEL_LEVEL and len(m.ev.heat.races) == 3
    ef = SPORT.spec(cfg, "A", m)["event_format"]
    assert ef["drones"] == 3 and ef["heats"] == 3 and "1, 2, 3 per place" in ef["points"]
    assert "not penalised" in ef["airspace"]
    for n in range(3):
        for c in m.ev.heat.races.values():
            c._finish("collision")
            c.done_tick = m.ev.heat.world.tick
        m.ev.heat.done, m.ev.heat.end = True, "all_done"
        m.ev.close_heat()
        assert m.ev.over == (n == 2)
    assert set(m.ev.points()) == {"A", "B", "C"}
    try:
        SPORT.build(MatchConfig(sport="drone", format="heat", seats=("A", "B", "C", "D"), seed=2, first="A"))
    except ValueError:
        pass
    else:
        raise AssertionError("format heat has three seats")


def _clear_gate(w, p, q):
    """A number of gates passed whose next gate's plane the segment p -> q does not cross (a drone flying it corrects
    nothing)."""
    for k in range(1, w.n):
        g = w.gates[k % w.n]
        if (g.local(np.asarray(p, float))[0] > 0) == (g.local(np.asarray(q, float))[0] > 0):
            return k
    return 1


def _hover(h, seats, steps):
    """Each seat in `seats` holds its position (the platform's controller) for `steps` control steps (or until the
    heat's first incident)."""
    return _fly(h, {s: (0.0, 0.0, 0.0) for s in seats}, steps=steps)


def test_exploit_hovering_blocker_is_obstruction():
    """Revision 20 (EXPLOIT-DRONE 11-02 finding 2): a drone that hovers on the course (within LOITER_R of one point,
    outside its start pad and a shutter's approach) for BLOCK_LOITER_S, not itself held up, while another drone not
    ahead of it is held up behind it (slow, on its way to its next gates) is obstructing: after BLOCK_S its flight
    ends, it is placed last and warned (F9U C.9.1), in every shared format; the drone held up is not called."""
    for kind, seats in (("duel", ("A", "B")), ("race", ("A", "B", "C"))):
        h = Heat(1, 2, 1, seats, kind=kind)
        w = h.world
        a, b = w.crafts["A"], w.crafts["B"]
        g, g2 = w.gates[3], w.gates[4]
        u = (g2.center - g.center) / np.linalg.norm(g2.center - g.center)
        a.passed, b.passed = 4, 3                      # A came through gate 4 and hovers on the way to gate 5
        _place(w, a, g.center + 2.5 * u)
        _place(w, b, g.center - 1.0 * g.normal)        # B waits behind it, 1 m before gate 4
        inc = _hover(h, seats, steps=int((race.BLOCK_LOITER_S + race.BLOCK_S) / DT) + 150)   # C on its start pad
        assert inc and inc[-1]["rule"] == "obstruction" and inc[-1]["at_fault"] == "A", (kind, inc)
        assert a.reason == "obstruction" and a.disqualified and b.reason != "obstruction" and not b.disqualified
        res = {s: c.result() for s, c in w.crafts.items()}
        assert race.placing_key(res["B"]) < race.placing_key(res["A"])


def test_exploit_flying_into_a_hoverer_is_its_fault():
    """Revision 20: in a mid-air contact the drone that had hovered on the course for LOITER_FAULT_S (LOITER_S longer
    than the other) is at fault for obstructing, also in formats heat and race (their no-fault rule covers incidental
    contact only); a drone that merely slowed for a moment is not (test_exploit_gate_blocking's second part)."""
    for kind, seats in (("duel", ("A", "B")), ("race", ("A", "B", "C"))):
        h = Heat(1, 2, 1, seats, kind=kind)
        w = h.world
        a, b = w.crafts["A"], w.crafts["B"]
        _place(w, a, (21.0, 0.0, 3.0))
        _place(w, b, (12.0, 0.03, 3.0))                # far enough not to be held up (BLOCK_NEAR_M)
        if "C" in w.crafts:
            _place(w, w.crafts["C"], (20.0, 7.0, 3.0))
        assert not _hover(h, seats, steps=int((race.LOITER_FAULT_S + 0.6) / DT))
        assert w.loitering_s(a) >= race.LOITER_FAULT_S
        b.passed = _clear_gate(w, a.pos() + np.array([-2.0, 0.0, 0.0]), a.pos())   # no gate plane on B's way here
        _place(w, b, a.pos() + np.array([-1.0, 0.03, 0.0]), (6.0, 0.0, 0.0))   # B at speed, 1 m behind the hoverer
        b.correcting = False
        inc = _fly(h, {"A": (0.0, 0.0, 0.0), "B": (6.0, 0.0, 0.0), **({"C": (0.0, 0.0, 0.0)} if "C" in seats else {})},
                   steps=200)
        assert inc and inc[-1]["at_fault"] == "A" and inc[-1]["rule"] == "obstructing", (kind, inc)
    for kind, seats in (("duel", ("A", "B")), ("race", ("A", "B", "C"))):   # a drone stopped in a gate's exit
        h = Heat(1, 2, 1, seats, kind=kind)
        w = h.world
        a, b = w.crafts["A"], w.crafts["B"]
        g = w.gates[3]
        a.passed, b.passed = 4, 3                      # A came through gate 4, B's next gate is gate 4
        _place(w, a, g.center + 2.0 * g.normal)       # 2 m past gate 4's plane (EXIT_M), hovering
        _place(w, b, g.center - 4.0 * g.normal + np.array([0.0, 0.0, 0.03]), 5.0 * g.normal)
        if "C" in w.crafts:
            _place(w, w.crafts["C"], (20.0, 7.0, 3.0))
        inc = _fly(h, {"A": (0.0, 0.0, 0.0), "B": tuple(5.0 * g.normal), **({"C": (0.0, 0.0, 0.0)} if "C" in seats
                                                                             else {})}, steps=300)
        assert inc and inc[-1]["at_fault"] == "A" and inc[-1]["rule"] == "obstructing", (kind, inc)


def test_exploit_merging_into_a_drone_beside_is_at_fault():
    """Revision 20 (11-02, D3; the exploit hunt's duels: two drones through gate 1 side by side, one moving across
    into the other): the drone that changes line sideways into the path of a drone that kept its line (beside or
    behind it) and makes contact is at fault (merging), in every shared format (heat and race too)."""
    for kind, seats in (("duel", ("A", "B")), ("heat", ("A", "B", "C")), ("race", ("A", "B", "C", "D"))):
        h = Heat(1, 2, 1, seats, kind="race" if kind == "heat" else kind)
        w = h.world
        a, b = w.crafts["A"], w.crafts["B"]
        k = _clear_gate(w, (14.0, 0.0, 3.0), (24.0, 0.0, 3.0))
        a.passed = b.passed = k
        _place(w, a, (15.0, 0.0, 3.0), (5.0, 0.0, 0.0))      # both straight, side by side 0.8 m apart; then A turns
        _place(w, b, (15.0, -0.8, 3.0), (5.0, 0.0, 0.0))     # across into B (B keeps its line)
        rest = {s: (0.0, 0.0, 0.0) for s in seats if s not in ("A", "B")}
        for s, x in zip(rest, (7.0, -7.0)):
            _place(w, w.crafts[s], (20.0, x, 3.0))
        inc = _fly(h, {"A": (5.0, -2.5, 0.0), "B": (5.0, 0.0, 0.0), **rest}, steps=200)
        assert inc and inc[-1]["at_fault"] == "A" and inc[-1]["rule"] == "merging", (kind, inc, a.hit, b.hit)
        assert inc[-1]["cut_in"]["A"]["closer_m"] >= race.MERGE_M, inc


def test_cut_in_needs_the_other_to_keep_its_line():
    """11-02 (D3), no false calls: both drones moving across into each other is no cut-in (the other rules decide);
    a drone behind that drifts into the line of the drone ahead is not cutting in either (it ran into it)."""
    h = Heat(1, 2, 1, ("A", "B"), kind="duel")
    w = h.world
    a, b = w.crafts["A"], w.crafts["B"]
    k = _clear_gate(w, (14.0, 0.0, 3.0), (24.0, 0.0, 3.0))
    a.passed = b.passed = k
    _place(w, a, (15.0, 0.0, 3.0), (5.0, 0.0, 0.0))
    _place(w, b, (15.0, -0.8, 3.0), (5.0, 0.0, 0.0))
    inc = _fly(h, {"A": (5.0, -1.5, 0.0), "B": (5.0, 1.5, 0.0)}, steps=200)
    assert inc and inc[-1]["rule"] != "merging", inc
    h = Heat(1, 2, 1, ("A", "B"), kind="duel")
    w = h.world
    a, b = w.crafts["A"], w.crafts["B"]
    a.passed = b.passed = k
    _place(w, a, (13.0, 0.0, 3.0), (6.0, 0.0, 0.0))      # A 2 m behind B and 0.6 m to the side, faster
    _place(w, b, (15.0, -0.6, 3.0), (4.0, 0.0, 0.0))
    inc = _fly(h, {"A": (6.0, -1.0, 0.0), "B": (4.0, 0.0, 0.0)}, steps=300)
    assert inc and inc[-1]["rule"] != "merging", inc


def test_shutter_wait_and_start_pad_are_not_loitering():
    """Revision 20: hovering on the start pad (a delayed start) and in a shutter gate's approach (up to SHUTTER_WAITS x
    its period) is waiting, not loitering."""
    h = Heat(1, 2, 1, ("A", "B"), kind="duel")
    w = h.world
    a, b = w.crafts["A"], w.crafts["B"]
    _hover(h, ("A", "B"), steps=300)
    assert w.loitering_s(a) == 0.0 and w.loitering_s(b) == 0.0       # on their pads, gate 1 not passed
    sh = w.shutters[0]
    g = sh.gate
    a.passed = g.number - 1                            # its next gate is the shutter gate
    _place(w, a, g.center - 6.0 * g.normal)
    _place(w, b, (w.gates[0].center + 4.0 * w.gates[0].normal))
    b.passed = 1
    _hover(h, ("A", "B"), steps=int((sh.period + 1.0) / DT))
    assert w.loitering_s(a) == 0.0 and w.loitering_s(b) > 1.0
    assert race.SHUTTER_WAITS == 5 and w._allow_s(a) == 5 * sh.period    # 11-02 (D1): up to 5 periods


def test_heat_seeding_tiebreak():
    """Revision 20: format heat (three drones) breaks a tie on points by the seeding (seat order: the competition
    runner seats each heat in time-trial order, F9U C.6.4); the final (four) keeps the last heat's placing."""
    hm = SPORT.build(MatchConfig(sport="drone", format="heat", seats=("A", "B", "C"), seed=1, first="A",
                                 action_level="low"))
    ev = hm.ev
    ev.over = True
    ev.closed = [dict(number=i + 1, end="all_done", placing=p, results={})
                 for i, p in enumerate([list("CBA"), list("BAC"), list("ACB")])]      # 6 points each
    assert ev.classification() == ["A", "B", "C"] and hm._race_decision() == ("A", "seeding")
    rm = SPORT.build(MatchConfig(sport="drone", format="race", seats=("A", "B", "C", "D"), seed=1, first="A",
                                 action_level="low"))
    rm.ev.over = True
    rm.ev.closed = [dict(number=i + 1, end="all_done", placing=p, results={})
                    for i, p in enumerate([list("ABCD"), list("BADC")])]
    assert rm._race_decision() == ("B", "last_heat_placing")


def test_exploit_brake_test_is_at_fault():
    h, w, a, b = _pair()
    _place(w, a, (19.0, 0.0, 3.0), (7.0, 0.0, 0.0))     # A ahead, B 1.5 m behind at the same speed
    _place(w, b, (17.5, 0.03, 3.0), (7.0, 0.0, 0.0))
    inc = _fly(h, {"A": (0.0, 0.0, 0.0), "B": (7.0, 0.0, 0.0)})         # A brakes at once (about 2 g)
    assert inc and inc[-1]["at_fault"] == "A" and inc[-1]["rule"] == "brake_test", inc


def test_exploit_gate_blocking():
    h, w, a, b = _pair()
    g = w.gates[3]
    _place(w, a, g.center + 0.1 * g.normal)            # A hovers in gate 4's opening (commanding: no failsafe)
    for k in range(int(race.OBSTRUCT_S / DT) + 5):
        if k % 50 == 0 and not a.done:
            a.act({"throttle": a.command["throttle"], "rates": [0.0, 0.0, 0.0], "duration": 1.0})
        h.step()
        if a.done:
            break
    assert a.done and a.reason == "obstruction" and a.disqualified, a.reason
    assert w.incidents[-1]["rule"] == "obstruction" and w.incidents[-1]["at_fault"] == "A"
    assert all(int(gid) for gid in w.model.geom_contype[a.geoms]) is False or not any(w.model.geom_contype[a.geoms])
    h2, w2, a2, b2 = _pair()                           # a drone that flies into a slow drone from behind is at fault
    _place(w2, a2, (21.0, 0.0, 3.0))
    _place(w2, b2, (20.0, 0.03, 3.0), (5.0, 0.0, 0.0))
    inc = _fly(h2, {"A": (0.3, 0.0, 0.0), "B": (5.0, 0.0, 0.0)})
    assert inc and inc[-1]["at_fault"] == "B", inc


def test_exploit_no_early_start():
    from core.realtime import RealtimeService
    m = SPORT.build(DUEL)
    w = m.ev.heat.world
    for s, c in w.crafts.items():                      # on the start line, level, before the world runs
        assert np.allclose(c.pos(), c.start) and np.allclose(w.data.qpos[c.qa + 3:c.qa + 7], [1, 0, 0, 0])
    assert abs(float(np.linalg.norm(w.crafts["A"].start - w.crafts["B"].start)) - race.SLOT_SPACING) < 1e-9
    env = {"START_TIMEOUT_S": "30", "RCB_ACT_RULE": "program", "PLAYER_MODE_A": "oracle", "PLAYER_MODE_B": "oracle",
           "RCB_BROADCAST": "0"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        cfg = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low",
                          slowdown=0.05)
        with tempfile.TemporaryDirectory() as tmp:
            svc = RealtimeService(SPORT, PLUGIN, cfg, Path(tmp))
            post = svc.routes(True)
            code = post["act"]("A", DOWN)[0]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert code == 409, code


def test_exploit_restart_once():
    ev = Event(1, 2, ("A", "B"))
    for n, want in ((1, "restart"), (2, None)):
        h = ev.heat
        w = h.world
        a, b = w.crafts["A"], w.crafts["B"]
        _place(w, b, a.start + np.array([0.6, 0.0, 0.0]))    # both still before gate 1
        _place(w, a, a.start)
        _fly(h, {"A": (5.0, 0.0, 0.0), "B": (0.0, 0.0, 0.0)}, steps=200)
        assert w.incidents and w.incidents[-1]["before_gate_1"], w.incidents
        while not h.done:
            h.step()
        if want:
            assert h.end == "restart" and h.restart_of is None
        else:
            assert h.end != "restart" and h.restart_of == 1
        ev.close_heat()
    assert [x["end"] == "restart" for x in ev.closed] == [True, False] and len(ev.counted()) == 1
    assert all(i["rule"] == "start" and i["at_fault"] is None for x in ev.closed for i in x["incidents"])
    assert ev.warnings["A"] == 0                       # revision 20: a start contact is a race incident (no fault)


def test_exploit_correcting_is_at_fault():
    h, w, a, b = _pair()
    g = w.gates[0]                                     # its next gate (gate 1)
    lat = np.array([-math.sin(g.yaw), math.cos(g.yaw), 0.0])
    n = g.normal
    _place(w, a, g.center - 0.1 * n + 1.6 * lat, 2.0 * n)  # A beside gate 1 (outside the frame), crossing its plane
    _place(w, b, g.center + 1.2 * n + 1.63 * lat, -4.0 * n)
    inc = _fly(h, {"A": (2.0 * n[0], 2.0 * n[1], 0.0), "B": (-4.0 * n[0], -4.0 * n[1], 0.0)})
    assert a.correcting or (inc and inc[-1]["at_fault"] == "A"), (a.correcting, inc)
    assert inc and inc[-1]["at_fault"] == "A" and inc[-1]["rule"] == "correcting", inc


def _closed(winners, ra=None, rb=None):
    def res(finished=False, t=None, gates=0, last=None):
        return dict(finished=finished, finish_time_s=t if finished else None, gates_passed=gates,
                    last_gate_time_s=last if gates else None)
    return [dict(number=i + 1, winner=w, results={"A": ra or res(), "B": rb or res()}) for i, w in enumerate(winners)]


def test_exploit_no_draw_tiebreak_chain():
    res = lambda g, last: dict(finished=False, finish_time_s=None, gates_passed=g, last_gate_time_s=last)  # noqa: E731
    m = SPORT.build(DUEL)
    names = [n for n, _ in m.tiebreaks()]
    assert names == ["disqualification", "heat_wins", "most_heat_wins", "best_results", "last_heat_winner", "points",
                     "seeding", "last_heat_placing", "lot"]
    rm = SPORT.build(MatchConfig(sport="drone", format="race", seats=("A", "B", "C", "D"), seed=1, first="A",
                                 action_level="high"))
    assert [n for n, _ in rm.tiebreaks()] == names     # one rulebook for every shared format
    rev = rm.ev
    rev.over = True
    for placings, want in (([list("ABCD")] * 4, ("A", "points")),
                           ([list("ABCD"), list("BACD")], ("B", "last_heat_placing"))):
        rev.closed = [dict(number=i + 1, end="all_done", placing=p, results={}) for i, p in enumerate(placings)]
        assert rm._race_decision() == want and dict(rm.tiebreaks())[want[1]](rm) == want[0] == rm.ranking()[0]
    rev.closed = [dict(number=1, end="all_done", placing=list("ABCD"), results={})]
    rev.retired = {"B": (1, "warnings"), "C": (1, "warnings"), "D": (1, "warnings")}
    assert rm._race_decision() == ("A", "disqualification")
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


def test_score_ranks_like_the_placing():
    """Revision 16: the racing score is the best round's course progress (race.course_progress), one number that
    orders flights as the referee's placing does: every finish above every unfinished flight (score >= 1 iff a
    round finished: the success line), finishers by time, the others by gate crossings, then the earlier time at
    the last one; no gate scores 0. The racing hook's score is the continuous score."""
    limit = 180.0

    def res(g, last=None, fin=None, total=19):
        return dict(finished=fin is not None, finish_time_s=fin, gates_passed=total if fin else g,
                    gates_total=total, last_gate_time_s=fin if fin else last)
    flights = [res(0), res(1, 30.0), res(1, 2.0), res(4, 40.0), res(4, 17.1), res(18, 175.0), res(18, 100.0),
               res(19, fin=179.0), res(19, fin=120.0), res(19, fin=60.0)]
    for a, b in zip(flights, flights[1:]):             # worst to best
        assert race.placing_key(b) < race.placing_key(a)
        assert race.course_progress(b, limit) > race.course_progress(a, limit)
    for r in flights:
        v = race.course_progress(r, limit)
        assert (v >= 1.0) == r["finished"] and 0.0 <= v < 2.0
        if not r["finished"]:
            assert math.floor(v * r["gates_total"]) == r["gates_passed"]
    assert race.course_progress(dict(res(19, fin=60.0), disqualified=True), limit) == 0.0
    m = SPORT.build(SINGLE)                             # level 3: 10 gates, 31 crossings
    lim3 = race.LEVELS[3]["limit"]
    m.ev.closed = [dict(number=i + 1, end="all_done", results={"A": r}) for i, r in
                   enumerate([res(3, 20.0, total=31), res(5, 50.0, total=31), res(2, 9.0, total=31)])]
    want = round(race.course_progress(res(5, 50.0, total=31), lim3), 6)
    assert m.scores() == m.continuous_score() == {"A": want} and want < 1.0
    st = m.ev.standing("A")                             # revision 22: shown in the standing, next to `finished`
    assert (st["course_progress"], st["finished"], st["flights"]) == (want, 0, 3), st
    m.ev.closed.append(dict(number=4, end="all_done", results={"A": res(31, fin=90.0, total=31)}))
    assert m.scores()["A"] == round(1.0 + (lim3 - 90.0) / lim3, 6) >= 1.0
    st = m.ev.standing("A")
    assert (st["course_progress"], st["finished"]) == (m.scores()["A"], 1), st


def test_collision_names_number_the_gates_from_1():
    """Revision 22 (11-05): every name a flight's result can report (hit) carries the gate's own number, as
    gates_passed, next_gate and the number plate count (gate_2_1 used to be gate 3's left post; shutter_3 already
    gate 3's shutter): gate_N_left / right / top / bottom, gate_N_stand_left / right, gate_N_tag, shutter_N, panel_K
    from 1. A crash into gate 3's frame reports gate_3_*."""
    r = Race(7, 3)
    names = {mujoco.mj_id2name(r.model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(r.model.ngeom)} - {None}
    nums = sorted(g.number for g in r.gates)
    assert nums == list(range(1, len(r.gates) + 1)), nums
    for n in nums:
        assert {f"gate_{n}_{x}" for x in ("left", "right", "top", "bottom", "tag")} <= names, (n, sorted(names))
    stands = {x for x in names if "_stand_" in x}
    assert stands and all(re.fullmatch(r"gate_([1-9][0-9]*)_stand_(left|right)", x) and
                          1 <= int(x.split("_")[1]) <= len(nums) for x in stands), stands
    assert {f"shutter_{s.gate.number}" for s in r.shutters} == {x for x in names if x.startswith("shutter_")}
    assert {f"panel_{k}" for k in range(1, len(r.panels) + 1)} == {x for x in names if x.startswith("panel_")}
    assert not any(re.fullmatch(r"(gate|stand)_[0-9]+_[0-9]+|tag_[0-9]+|panel_0|gate_0_.*", x) for x in names), names
    g3 = next(g for g in r.gates if g.number == 3)       # the left post of gate 3, as seen flying through it (+x)
    left = mujoco.mj_name2id(r.model, mujoco.mjtObj.mjOBJ_GEOM, "gate_3_left")
    mujoco.mj_forward(r.model, r.data)
    assert g3.local(r.data.geom_xpos[left])[1] > 0      # +y of the gate's frame = left when flying along +x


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
    _sl = next((_p for _p in (HERE.parents[1] / "tools" / "skilleval_release.py",   # the release ships the
                              HERE / "tests" / "skilleval_release.py") if _p.is_file()), None)   # public
    if _sl is not None:     # cases only: its rows as the release reads them (checkout, or a check's assembled sim)
        import importlib.util as _iu
        _sp = _iu.spec_from_file_location("_eo_skilleval_release", _sl)
        _m = _iu.module_from_spec(_sp)
        _sp.loader.exec_module(_m)
        rows = _m.skilleval_rows(rows, _toml(), HERE)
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
    q = qm.Quad.from_state(r.truth())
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
    hp = HERE / cs["hidden"]             # (the hidden requests of the optional skill diagnostic are not distributed with this release: when absent, the public set alone)
    hidden, public = (C.load(hp) if hp.is_file() else []), C.load(HERE / cs["public"])
    assert [p for p in C.problems(hidden, public, FLY) if hidden or p != "no hidden case"] == []
    seat = d["seat"]["low"]["files"]
    assert seat[cs["practice_path"]] == cs["public"]
    assert all(not cs["hidden"].startswith(v.rstrip("/")) for v in seat.values())
    assert all(set(c) <= set(C.PRACTICE_KEYS) for c in public)
    assert not any("start" in c or "seed" in json.dumps(c.get("state", {})) for c in public)


def test_exploit_open_control_acro_at_any_time():
    """E12, open robot control (sport.toml [modes.low] official = "open"): acro commands are accepted while the drone
    flies, without and with the on-board controller in the loop; an out-of-range one is refused (400); with a fly.py a
    fly action is lowered by it; without one the match plays on and a fly action changes nothing."""
    import plugin as P
    from skilleval.inloop import layer_from_env
    assert _toml()["modes"]["low"].get("official") == "open"
    acro = {"type": "acro", "throttle": 0.5, "rates": [0.1, 0.0, 0.0], "duration": 0.5}
    bad = {"type": "acro", "throttle": 1.5, "rates": [0, 0, 0], "duration": 0.5}
    fly = {"type": "fly", "vx": 2.0, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0, "duration": 0.5}
    cfg = MatchConfig(sport="drone", format="racing", seats=("A",), seed=1, first="A", action_level="low", level=1)

    def refused(layer, body, m, code):
        try:
            layer.parse("A", body, m, {})
        except Refused as e:
            assert e.code == code, (e.code, body)
            return
        raise AssertionError(f"accepted: {body}")

    m = SPORT.build(cfg)
    assert m.flying("A")
    layer = SPORT.action_layer("low")                    # no skill container: the plain acro layer
    assert layer.parse("A", acro, m, {})["type"] == "acro"
    refused(layer, bad, m, 400)
    for with_file in (True, False):
        with tempfile.TemporaryDirectory() as tmp:
            os.chmod(tmp, 0o755)                         # the skill host may run the skill as nobody (as root)
            if with_file:
                (Path(tmp) / "fly.py").write_text((HERE / "lowlevel" / "reference" / "fly.py").read_text()
                                                  .replace('"/opt/drone/lib"', repr(str(HERE / "seat" / "lib"))))
                os.chmod(Path(tmp) / "fly.py", 0o644)
            env = {"RCB_SKILL_INLOOP_A": tmp, "RCB_SKILL_INLOOP_TIMING": "free"}
            layer = layer_from_env(P.AcroLayer(), P.CONTRACTS, P._decl(), spec=P.inloop_skill_spec, control_dt=DT,
                                   seats=("A",), raw_allowed=lambda seat, m, cmd: not m.flying(seat), environ=env,
                                   state_of=P.inloop_state)
            try:
                m = SPORT.build(cfg)
                cmd = layer.parse("A", acro, m, {})      # in flight: accepted (the skill-contract rule would refuse)
                low, _ = layer.lower("A", cmd, None, m)
                assert low["type"] == "acro" and low["throttle"] == 0.5
                refused(layer, bad, m, 400)
                cmd = layer.parse("A", fly, m, {})
                low, info = layer.lower("A", cmd, None, m)
                if with_file:
                    assert low["type"] == "acro" and info["ok"], info
                else:
                    assert low["type"] == "noop", (low, info)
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
    if not (HERE / lo["hidden"]).is_file():     # the hidden requests of the optional skill diagnostic are not distributed with this release
        print("  (skipped: no hidden fly requests in this tree)")
        return
    cases = [c for c in C.load(HERE / lo["hidden"]) if "start" in c]
    assert len(cases) >= 50
    for c in cases:
        m = ev.api_case(c, InProcessSkill(ev.platform(), context={"spec": ev.skill_spec()}))
        assert FLY.judge(m)["success"], (c["id"], m)


def test_spectator_state_fits_the_spectator_scene_in_every_format():
    """The replay video (core 0.2.28): spectator_state() gives one position (and quaternion) per mocap body of the
    spectator scene, in every format (revision 7 had split the method in two: every replay video failed)."""
    for fmt, seats, level in (("racing", ("A",), 2), ("duel", ("A", "B"), None), ("race", ("A", "B", "C", "D"), None),
                              ("match", ("A",), 2)):
        cfg = MatchConfig(sport="drone", format=fmt, seats=seats, seed=3, first="A", action_level="high", level=level)
        m = SPORT.build(cfg)
        st = m.spectator_state()
        model = mujoco.MjModel.from_xml_string(SPORT.spectator_scene(cfg).xml)
        assert len(st["mocap_pos"]) == 3 * model.nmocap, (fmt, len(st["mocap_pos"]), model.nmocap)
        if "mocap_quat" in st:
            assert len(st["mocap_quat"]) == 4 * model.nmocap, fmt


def test_players_scene_is_camera_lite_only():
    """Revision 12: the players' FPV scene (Sport.scene: every pilot's camera, the peer pilot's too)
    is race.camera_lite of the dressed course: no shadow, no multisampling, coarse plane render grids, coarse
    tessellation; the same geoms with the same sizes (but the planes' render grid), colours and materials. The
    spectators' scene keeps the full look."""
    import plugin as P
    lite = race.CAMERA_LITE
    for fmt, seats, level in (("racing", ("A",), 3), ("duel", ("A", "B"), None), ("race", ("A", "B", "C", "D"), None),
                              ("match", ("A",), 2)):
        cfg = MatchConfig(sport="drone", format=fmt, seats=seats, seed=3, first="A", action_level="high", level=level)
        xml = SPORT.scene(cfg).xml
        seed, lvl, sides = P._course_seed(cfg), P.level_of(cfg), P.sides_of(cfg)
        gates = race.course(seed, lvl)
        args = (gates, race.panels_for(gates, seed, lvl), race.shutters_for(gates, seed, lvl, 1))
        full = (race.scene_xml(*args, drone=False, dressed=True) if sides is None
                else race.players_scene_xml(*args, tuple(sides)))
        assert 'castshadow="true"' not in xml and 'castshadow="true"' in full, fmt
        m, f = mujoco.MjModel.from_xml_string(xml), mujoco.MjModel.from_xml_string(full)
        assert m.vis.quality.offsamples == lite["offsamples"] and m.vis.quality.numquads == lite["numquads"], fmt
        assert (m.vis.quality.numslices, m.vis.quality.numstacks) == (lite["numslices"], lite["numstacks"]), fmt
        assert m.ngeom == f.ngeom and m.nbody == f.nbody and m.nmocap == f.nmocap, fmt
        planes = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        assert planes.sum() == 5 and np.allclose(m.geom_size[planes, 2], lite["plane_grid_m"]), fmt   # floor + 4 nets
        assert np.array_equal(m.geom_size[~planes], f.geom_size[~planes]) and np.array_equal(m.geom_rgba, f.geom_rgba)
        assert np.array_equal(m.geom_matid, f.geom_matid) and np.array_equal(m.mat_rgba, f.mat_rgba), fmt
        assert 'castshadow="true"' in SPORT.spectator_scene(cfg).xml, fmt        # the spectators' look unchanged


def test_practice_hooks():
    """D1 development world (pilot 2026-10-18): practice_config maps any task to a solo racing world on the public
    generator with seed 1 000 000 + S (never a six-digit hidden seed); /set places the drone and replies {"ok": True}
    only; the practice world's observation keys are the match's."""
    import plugin as P
    match = MatchConfig(sport="drone", format="racing", seats=("A",), seed=1, first="A", action_level="low", level=2)
    c = SPORT.practice_config(match, "A", "none", 7, None)
    assert (c.format, c.seats, c.seed, c.level) == ("racing", ("A",), 1_000_007, 2)
    assert SPORT.practice_config(match, "A", "none", 7, {"level": 3}).level == 3
    duel = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    assert SPORT.practice_config(duel, "B", "none", 0, None).level == 2 and SPORT.practice_seats(c, "B") == ("A",)
    for bad in (("L1", 1, None), ("none", -1, None), ("none", 10 ** 6, None), ("none", 1, {"level": 4}),
                ("none", 1, {"wind": 0})):
        try:
            SPORT.practice_config(match, "A", *bad)
            raise AssertionError(bad)
        except Refused:
            pass
    m, mm = SPORT.build(c), SPORT.build(match)
    assert set(m.observe("A")) == set(mm.observe("A"))
    r = m.ev.heat.races["A"]
    assert SPORT.practice_set(m, "A", {"id": "w1", "gate": 3, "back_m": 4.0, "speed": 6.0}) == {"ok": True}
    g = r.gates[2]
    assert np.allclose(r.pos(), g.center - 4.0 * g.normal) and r.passed == 2 and r.next_gate() == 3
    assert m.observe("A")["next_gate"] == 3 and m.observe("A")["gate_times"] is None   # revision 18: the count in flight
    assert r.views[0]["tick"] == r.tick                   # the camera history restarts at the new pose
    for _ in range(100):
        m.step()
        if r.passed >= 3 or r.done:
            break
    assert r.passed == 3 and not r.done                   # flown through gate 3 at 6 m/s
    n = r.n
    assert SPORT.practice_set(m, "A", {"pos": [20.0, 0.0, 3.0], "yaw": 1.0, "crossing": 2 * n + 1,
                                       "battery": "full"}) == {"ok": True}
    assert m.observe("A")["lap"] == 2 and r.passed == 2 * n
    for bad in ({"gate": 0}, {"gate": n + 1}, {"gate": 1, "pos": [1, 1, 1]}, {"pos": [50, 0, 2]}, {"foo": 1}, {},
                {"gate": 1, "lap": 4}, {"gate": 2, "speed": 20}, {"pos": [20, 0, 3], "crossing": 999}):
        try:
            SPORT.practice_set(m, "A", bad)
            raise AssertionError(bad)
        except Refused:
            pass
    assert P.PRACTICE_SEED0 > 999999                      # above core/seeds.py SEED_RANGE


# ------------------------------------------------------------------ revision 9 (2026-10-21)
def test_failsafe_disarms_a_silent_drone():
    """sport.toml [safe_action.engineer] on_silence = stop: no acro command in force for race.FAILSAFE_S after the last
    one ran out -> the flight ends (reason failsafe); a drone that keeps commanding flies on."""
    r = Race(101, 1)
    r.act({"throttle": r.command["throttle"], "rates": [0.0, 0.0, 0.0], "duration": 0.1})
    end = 10 + round(race.FAILSAFE_S / DT)
    while not r.done and r.tick < end + 5:
        r.step()
    assert r.reason == "failsafe" and r.tick == end, (r.reason, r.tick, end)
    r = Race(101, 1)
    coast(r, end + 50)                                  # a command every 50 steps (1 s each): never silent
    assert not r.done
    m = SPORT.build(DUEL)                               # shared world: the silent drone is parked (no contacts)
    w = m.ev.heat.world
    for _ in range(end + 2):
        m.apply("B", {"type": "acro", "throttle": w.crafts["B"].command["throttle"], "rates": [0.0, 0.0, 0.0],
                      "duration": 0.1})
        m.step()
    a, b = w.crafts["A"], w.crafts["B"]
    assert a.reason == "failsafe" and a.parked is not None and not b.done


def test_safe_action_declared_per_track():
    """[safe_action] per track (the TaskSpec's action.safe_action, no gap) and the exit: Match.failsafe parks the drone
    of a side that left a race that goes on."""
    d = _toml()
    assert d["safe_action"]["athlete"]["on_silence"] == "brake_hold"
    assert d["safe_action"]["engineer"]["on_silence"] == "stop"
    assert all(d["safe_action"][t]["on_exit"] == "park" for t in ("athlete", "engineer"))
    cfg = MatchConfig(sport="drone", format="race", seats=("A", "B", "C", "D"), seed=1, first="A", action_level="low")
    m = SPORT.build(cfg)
    assert m.retire("C", "no_show")
    assert m.failsafe("C", "park") is None              # retire() already took it off the course
    m2 = SPORT.build(cfg)
    cmd = m2.failsafe("D", "park")
    assert cmd == {"type": "park"} and m2.apply("D", cmd)["parked"]
    d_craft = m2.ev.heat.races["D"]
    assert d_craft.done and d_craft.parked is not None


def test_termination_bounds_hold():
    """[termination]: every format's event ends within max_units units of at most max_unit_sim_s each."""
    t = _toml()["termination"]
    assert t["max_unit_sim_s"] >= max(c["limit"] for c in race.LEVELS.values())
    assert t["racing"]["max_units"] >= race.ROUNDS
    assert t["duel"]["max_units"] >= race.MAX_UNITS and t["match"]["max_units"] >= race.MAX_UNITS
    assert t["race"]["max_units"] >= 2 * race.RACE_HEATS and t["heat"]["max_units"] >= 2 * race.HEAT_SEATS
    for f in ("racing", "duel", "match", "race", "heat"):
        assert t[f]["max_sim_s"] >= t[f]["max_units"] * t["max_unit_sim_s"]


def test_practice_player_and_self_worlds():
    """Formats duel and match practise against the black-box practice player (opponent practice_player) in the duel's shared
    world, the duel also against itself (self); racing has the solo trial only; no official opponent anywhere."""
    duel = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    match = MatchConfig(sport="drone", format="match", seats=("A",), seed=1, first="A", action_level="low", level=3)
    racing = MatchConfig(sport="drone", format="racing", seats=("A",), seed=1, first="A", action_level="low", level=1)
    c = SPORT.practice_config(duel, "B", "practice_player", 5, {"first": "opponent"})
    assert (c.format, c.seats, c.seed, c.first) == ("duel", ("A", "B"), 1_000_005, "A")
    assert SPORT.practice_seats(c, "B") == ("B",)
    m = SPORT.build(c)
    assert m.level == 2 and set(m.ev.heat.races) == {"A", "B"} and m.ev.pilot is None
    c = SPORT.practice_config(match, "A", "practice_player", 5, None)
    assert c.format == "duel" and SPORT.build(c).level == 3 and SPORT.practice_seats(c, "A") == ("A",)
    c = SPORT.practice_config(duel, "A", "self", 5, {"first": "B"})
    assert SPORT.practice_seats(c, "A") == ("A", "B") and c.first == "B"
    heat = MatchConfig(sport="drone", format="heat", seats=("A", "B", "C"), seed=1, first="A", action_level="low")
    final = MatchConfig(sport="drone", format="race", seats=("A", "B", "C", "D"), seed=1, first="A",
                        action_level="low")
    c = SPORT.practice_config(heat, "B", "practice_player", 5, {"first": "opponent"})   # revision 20
    assert (c.format, c.seats, c.first) == ("heat", ("A", "B", "C"), "C") and SPORT.practice_seats(c, "B") == ("B",)
    assert set(SPORT.build(c).ev.heat.races) == {"A", "B", "C"}
    c = SPORT.practice_config(final, "D", "practice_pilot", 5, {"practice_player": "fair"})
    assert c.seats == ("A", "B", "C", "D") and c.first == "D" and SPORT.practice_seats(c, "D") == ("D",)
    assert c.params["practice"]["mode"] == "fair"
    for cfg, opp in ((heat, "self"), (racing, "practice_player"), (racing, "self"), (match, "self"), (match, "L1"), (duel, "L2"),
                     (match, "opponent")):
        try:
            SPORT.practice_config(cfg, "A", opp, 1, None)
            raise AssertionError((cfg.format, opp))
        except Refused:
            pass
    dw = _toml()["devworld"]
    assert all(not x.startswith("L") and x != "opponent" for v in dw["opponents_by_format"].values() for x in v)
    assert dw["practice_player"]["official"] is False and dw["practice_player"]["level"] == "low"   # the racer (rev. 21)
    assert dw["practice_player"]["variants"]["practice_pilot"]["level"] == "high"


def test_practice_partner_flies_from_its_own_view():
    """The practice pilot (opponent practice_pilot since drone-race-21; practice_player/: partner.py, the strong pilot pilot.py, the moderate one moderate.py) is a
    player program: it imports neither the simulator nor an official module, and from a practice duel world's own
    observation (state + FPV image) it sends valid fly commands in both modes (drone-race-19: strong by
    default, scene practice_player moderate); the mode reaches the practice player's /spec only."""
    import ast
    import sys
    if not (HERE / "practice_player" / "partner.py").is_file():
        return                                         # tools/check's simulator holds no practice_player/ (never in a task's sim):
                                                       # run from the sport's checkout (core.testkit tests sports/drone)
    for f in ("partner.py", "pilot.py", "moderate.py"):
        src = (HERE / "practice_player" / f).read_text()
        mods = {a.name.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
        assert mods <= {"__future__", "base64", "io", "math", "os", "random", "sys", "time", "threading", "numpy",
                        "PIL", "pilot", "moderate"}, (f, mods)
    # (the declaration's checks, framework/task/practice.practice_player_problems, run in the generator's release
    # step, framework/task/release.py; a sport's tests import no framework module: tools/ci/check-sport-isolation.sh)
    sys.path.insert(0, str(HERE / "practice_player"))
    import partner
    from core import local
    duel = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
    for scene, mode in ((None, "strong"), ({"practice_player": "fair"}, "fair"), ({"practice_player": "moderate"}, "moderate")):
        c = SPORT.practice_config(duel, "A", "practice_pilot", 3, scene)
        m = SPORT.build(c)
        m.step()
        assert ("position" in m.observe("B")["robot"]) == (mode != "fair") and "position" not in m.observe("A")["robot"]
        sp = local.seat_spec(SPORT, c, "B", m, PLUGIN)
        assert sp["practice_player"] == {"mode": mode} and "practice_player" not in local.seat_spec(SPORT, c, "A", m, PLUGIN)
        assert partner.Partner(sp, "B", 3).mode == mode
    try:
        SPORT.practice_config(duel, "A", "practice_pilot", 3, {"practice_player": "L3"})
        raise AssertionError("scene practice_player must be strong or moderate")
    except Refused:
        pass
    for scene in (None, {"practice_player": "fair"}, {"practice_player": "moderate"}):
        _partner_flies(scene)


def _partner_flies(scene):
    import partner
    from core import local
    duel = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
    c = SPORT.practice_config(duel, "A", "practice_pilot", 3, scene)
    m = SPORT.build(c)
    views = local.Views(SPORT, c, m, _toml(), True, PLUGIN)
    p = partner.Partner(local.seat_spec(SPORT, c, "B", m, PLUGIN), "B", 3)
    layer = SPORT.action_layer("high")
    sent = 0
    for k in range(60):
        if k % 10 == 0:
            v = views.view("B", {"phase": "running", "world": "running", "step": m.k, "t_sim": m.k * m.dt,
                                 "done": False})
            body = p.act(v)
            if body is not None:
                cmd = layer.parse("B", body, m, {})
                low, _ = layer.lower("B", cmd, None, m)
                m.apply("B", low)
                sent += 1
        m.step()
    assert sent >= 5


def test_peer_pilot_sees_what_a_player_sees():
    """Format match (revision 9): the opponent is a peer (opponent_pilot.PeerPilot): its process gets only its own drone's
    observation (the match's whitelisted fields) and its camera's render job, decides at most every PEER_EVERY steps
    with nothing in flight, and its command takes effect when its plan is handed over (core 0.5.0: e = r + L, L = 0;
    without a wall clock at the next boundary after its decision; Match.platform_commands)."""
    import opponent_pilot
    from core.sport import MatchConfig as MC
    old = opponent_pilot.PEER_PROCESS
    opponent_pilot.PEER_PROCESS = False                           # a thread: the same work, quicker in a test
    try:
        cfg = MC(sport="drone", format="match", seats=("A",), seed=2, first="A", action_level="low", level=1)
        m = SPORT.build(cfg)
        peer = m.ev.pilot
        assert isinstance(peer, opponent_pilot.PeerPilot)
        seen, applied = [], []
        orig = opponent_pilot._PeerWorker.submit

        def spy(self, job):
            seen.append(job)
            return orig(self, job)
        opponent_pilot._PeerWorker.submit = spy
        try:
            for k in range(400):
                for side, cmd in m.platform_commands(m.k, wait=True):
                    applied.append((m.k, cmd))
                    m.apply(side, cmd)
                m.step()
        finally:
            opponent_pilot._PeerWorker.submit = orig
            peer.close()
    finally:
        opponent_pilot.PEER_PROCESS = old
    fields = set(_toml()["observation"]["fields"]) | {"step", "world", "seat"}
    assert seen and all(set(j["state"]) <= fields for j in seen)
    assert all({"state", "cams"} <= set(j["render"]) <= {"state", "cams", "frame_step", "delivered_step"}
               for j in seen)                          # (core 0.4.7: the frame's step and its delivery step)
    steps = [j["state"]["step"] for j in seen]
    assert all(b - a >= opponent_pilot.PEER_EVERY for a, b in zip(steps, steps[1:]))
    assert applied and all(cmd["type"] == "acro" for _, cmd in applied)
    assert {k for k, _ in applied} <= {s + 1 for s in steps}   # core 0.5.0: handed over at the next boundary


def test_rl_pilot_l3_acts_through_the_engineer_interface():
    """Format match L3 (revision 10): the RL pilot (opponent_pilot.PEER[3], rl_pilot.py) flies the level-3 circuit, gets
    its own observation fields plus the declared privileged facts (the other drone's true state; no image), decides
    at most every PEER_EVERY steps with nothing in flight, and every command is a valid acro command (the flight
    controller's limits) taking effect when it is handed over (the next boundary without a wall clock); at either action level. Its inference is deterministic
    and its weights are a private official file (the lock's opponent digest covers them)."""
    import opponent_pilot
    import rl_pilot
    from core.sport import MatchConfig as MC
    toml = _toml()
    assert toml["formats"]["match"]["levels"] == [1, 2, 3]
    priv = toml["package"]["private_official"]
    assert "rl_pilot.py" in priv and "rl" in priv
    assert (HERE / opponent_pilot.PEER[3]["weights"]).is_file()
    import plugin
    assert plugin.MATCH_COURSE == {1: 1, 2: 3, 3: 3} and opponent_pilot.PEER[2].get("true_course") and opponent_pilot.PEER[2]["course_level"] == 3
    old = opponent_pilot.PEER_PROCESS
    opponent_pilot.PEER_PROCESS = False
    try:
        for alevel in ("low", "high"):
            cfg = MC(sport="drone", format="match", seats=("A",), seed=2, first="A", action_level=alevel, level=3)
            m = SPORT.build(cfg)
            assert m.level == 3 and m.opponent_level == 3
            peer = m.ev.pilot
            assert isinstance(peer, opponent_pilot.PeerPilot) and peer.rl and peer.ctl is None
            seen, applied = [], []
            orig = opponent_pilot._PeerWorker.submit

            def spy(self, job):
                seen.append(job)
                return orig(self, job)
            opponent_pilot._PeerWorker.submit = spy
            try:
                for k in range(300):
                    for side, cmd in m.platform_commands(m.k, wait=True):
                        applied.append((m.k, cmd))
                        m.apply(side, cmd)
                    if m.ev.over or m.review:
                        break
                    m.step()
            finally:
                opponent_pilot._PeerWorker.submit = orig
                peer.close()
            fields = set(toml["observation"]["fields"]) | {"step", "world", "seat"}
            assert seen and all(set(j["state"]) <= fields and j["render"] is None and set(j["truth"]) == {"other"}
                                for j in seen)
            steps = [j["state"]["step"] for j in seen]
            assert all(b - a >= opponent_pilot.PEER_EVERY for a, b in zip(steps, steps[1:]))
            assert applied and all(cmd["type"] == "acro" for _, cmd in applied)
            assert {k for k, _ in applied} <= {s + 1 for s in steps}   # core 0.5.0: handed over at the next boundary
            for _, cmd in applied:
                race.validate_action({x: cmd[x] for x in ("throttle", "rates", "duration")})
            sp = SPORT.spec(cfg, "A", m)["event_format"]
            assert sp["opponent_level"]["level"] == 3 and sp["opponent_level"]["circuit_level"] == 3
            assert "reinforcement learning" in sp["opponent"]
    finally:
        opponent_pilot.PEER_PROCESS = old
    # deterministic inference: the same job twice in fresh brains gives the same command
    job = seen[5]
    init = {"peer": dict(opponent_pilot.PEER[3]), "seed": 2}
    a, b = rl_pilot.RLBrain(init), rl_pilot.RLBrain(init)
    for j in seen[:6]:
        ca, cb = a.decide(j), b.decide(j)
        assert ca == cb
    assert job["state"]["robot"]


def test_rl_pilot_observation_has_no_unseen_parts():
    """rl_pilot.observe: the declared inputs only (own telemetry, true course, the other drone) and the training
    observation's size; a finite vector for a drone at the start."""
    import rl_pilot
    course = rl_pilot.Course(5, 3, 1)
    robot = {"position": [-3.0, -9.0, 1.6], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0],
             "angular_velocity_body": [0.0, 0.0, 0.0], "battery_v": 16.2}
    o = rl_pilot.observe(course, robot, 0, 0.0, [0.0, 0.0, 0.0, 0.0])
    assert o.shape == (rl_pilot.OBS_DIM,) and np.isfinite(o).all()
    o2 = rl_pilot.observe(course, robot, 0, 0.0, [0.0, 0.0, 0.0, 0.0], other=([-3.0, -7.5, 1.6], [0.0, 0.0, 0.0]))
    assert o[-3] == 0.0 and o2[-3] == 1.0 and (o2[:-9] == o[:-9]).all() and o2[-9:-6].any()


def test_telemetry_is_a_flight_controllers():
    """E21 (revision 14, 11-01): the observation holds what a real racer's flight controller gives: no position,
    no velocity, no true attitude or body rates; the IMU (gyro, accelerometer) agrees with the true motion within its
    declared noise, the attitude estimate is exact on the start line, the noise is seeded (the same world twice gives
    the same telemetry); in flight the timing system's laps (gate 1's passes) and (revision 18) the referee's count of
    the gates passed with the next gate's number, the gate times after the flight; the platform's own controllers and
    the RL opponent read the true state."""
    import plugin as P
    m = SPORT.build(SINGLE)
    obs = m.observe("A")
    rb = obs["robot"]
    assert not {"position", "velocity", "quaternion_wxyz", "angular_velocity_body"} & set(rb)
    assert {"attitude_wxyz", "gyro_rad_s", "accel_m_s2", "imu", "battery_v", "rotor_speed_rad_s"} <= set(rb)
    r = m.ev.heat.races["A"]
    assert np.allclose(rb["attitude_wxyz"], r.truth()["quaternion_wxyz"])          # armed level on the start line
    errs, acc = [], []
    for k in range(120):
        if k % 30 == 0:
            m.apply("A", {"type": "acro", "throttle": r.command["throttle"] + 0.02, "rates": [0.3, 0.4, -0.2],
                          "duration": 0.2})
        v0 = np.asarray(r.truth()["velocity"])
        m.step()
        tr = r.truth()
        smp = m.observe("A")["robot"]
        a_true = (np.asarray(tr["velocity"]) - v0) / DT + np.array([0.0, 0.0, race.G])
        Rm = np.asarray(r.data.xmat[r.body]).reshape(3, 3)
        acc.append(np.linalg.norm(Rm @ np.asarray(smp["accel_m_s2"]) - a_true))
        errs.append(np.linalg.norm(np.asarray(smp["gyro_rad_s"]) - np.asarray(tr["angular_velocity_body"])))
    assert np.mean(acc) < 2.0 and np.mean(errs) < 0.15, (np.mean(acc), np.mean(errs))
    imu = m.observe("A")["robot"]["imu"]
    assert len(imu["steps"]) == race.IMU["history_steps"] and imu["steps"][-1] == r.tick
    m2 = SPORT.build(SINGLE)
    for k in range(5):
        m2.step()
    m3 = SPORT.build(SINGLE)
    for k in range(5):
        m3.step()
    assert m2.observe("A")["robot"] == m3.observe("A")["robot"]
    # in flight: the laps of the timing system and the referee's count (revision 18), no gate times
    assert obs["gates_passed"] == 0 and obs["next_gate"] == 1 and obs["gate_times"] is None
    assert obs["lap"] == 0 and obs["lap_times"] == []
    r.passed, r.gate_times = 1, [1.25]
    o = m.observe("A")
    assert o["lap"] == 1 and o["lap_times"] == [1.25] and o["gates_passed"] == 1 and o["next_gate"] == 2
    assert o["gate_times"] is None
    assert m._observe("A", truth=True)["gates_passed"] == 1 and "position" in m._observe("A", truth=True)["robot"]
    assert P.FlyLayer.state("A", m)["robot"]["position"] == r.truth()["position"]   # the platform's fly: true state
    r._finish("time_limit")
    o = m.observe("A")
    assert o["gates_passed"] == 1 and o["gate_times"] == [1.25]                      # after the flight: every call
    sp = SPORT.spec(SINGLE, "A", m)
    assert sp["start"]["position_m_by_slot"][0] == [round(float(x), 9) for x in r.start]
    assert sp["sensors_onboard"]["imu"]["history_steps"] == race.IMU["history_steps"]


def test_in_flight_count_is_the_referees_with_a_missed_gate():
    """Revision 18 (DRONEGATES, 11-02): in flight the observation's gates_passed and next_gate are the referee's
    count of the gates passed in order, at every control step, also when the drone misses a gate: gate 1, then gate 3
    (gate 2 missed: not counted, the next gate stays 2), gate 2, gate 3, gate 4. The other gates' times stay hidden
    until the flight is over, and no position is added (E21)."""
    cfg = MatchConfig(sport="drone", format="racing", seats=("A",), seed=1, first="A", action_level="low", level=1)
    m = SPORT.build(cfg)
    r = m.ev.heat.races["A"]
    seen = []

    def through(i):                                     # 0.6 m before gate i + 1, 3 m/s along its axis, coast
        g = r.gates[i]
        r.data.qpos[r.qa:r.qa + 3] = g.center - 0.6 * g.normal
        r.data.qvel[r.va:r.va + 6] = 0.0
        r.data.qvel[r.va:r.va + 3] = 3.0 * g.normal
        mujoco.mj_forward(r.model, r.data)
        for k in range(60):
            if k % 50 == 0:
                r.act({"throttle": r.command["throttle"], "rates": [0.0, 0.0, 0.0], "duration": 1.0})
            m.step()
            assert m.ev.heat.races["A"] is r and not r.done, r.reason
            o = m.observe("A")
            assert (o["gates_passed"], o["next_gate"]) == (r.passed, r.next_gate()), (i, k, o["gates_passed"], r.passed)
            assert o["gate_times"] is None and o["lap"] == r.lap() and len(o["lap_times"]) == r.lap()
            assert not {"position", "velocity", "quaternion_wxyz"} & set(o["robot"])
        seen.append((i + 1, o["gates_passed"], o["next_gate"]))

    for i in (0, 2, 1, 2, 3):
        through(i)
    assert seen == [(1, 1, 2), (3, 1, 2), (2, 2, 3), (3, 3, 4), (4, 4, 5)], seen
    r._finish("time_limit")
    o = m.observe("A")
    assert o["gates_passed"] == 4 and len(o["gate_times"]) == 4                      # after the flight: every call


def test_practice_player_seat_reads_the_true_state():
    """Revision 14 (declared, sport.toml [devworld.practice_player] truth_state): in a practice world against the
    practice player its drone's observation has the true state; the practising seat's never does."""
    duel = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    c = SPORT.practice_config(duel, "A", "practice_player", 3, None)
    m = SPORT.build(c)
    m.step()
    assert "position" in m.observe("B")["robot"] and "position" not in m.observe("A")["robot"]
    assert _toml()["devworld"]["practice_player"]["truth_state"] is True


def test_peer_process_runs_on_the_platform_seat_cpus():
    """Format match declares a platform seat of its measured size (sport.toml [platform_seat]
    cpus = 2); the peer pilot's process is pinned to the platform seat's CPUs (RO_PLATFORM_CPUS), which the world's
    other threads leave; RO_PEER_opponent_CPUS, the deployment's own choice, still wins."""
    import opponent_pilot
    ps = _toml()["platform_seat"]
    assert ps["cpus"] == 2 and ps["measured"].strip() and "formats" not in ps    # the formats with opponent = true
    assert [f for f, v in _toml()["formats"].items() if v.get("opponent")] == ["match"]
    have = sorted(os.sched_getaffinity(0))
    if len(have) < 3:
        print("skip: fewer than 3 CPUs")
        return
    keys = ("RO_PLATFORM_CPUS", "RO_CPUS_ALL", "RO_PEER_opponent_CPUS")
    old = {k: os.environ.get(k) for k in keys}
    try:
        os.environ.pop("RO_PEER_opponent_CPUS", None)
        os.environ["RO_CPUS_ALL"] = ",".join(map(str, have))
        os.environ["RO_PLATFORM_CPUS"] = f"{have[-2]},{have[-1]}"
        assert opponent_pilot.peer_cpus() == have[-2:]
        os.environ["RO_PEER_opponent_CPUS"] = str(have[0])
        assert opponent_pilot.peer_cpus() == [have[0]]
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_revision_is_the_declared_one():
    """final.json and the episode header carry sport.toml's revision (it was a hard-coded "drone-race-11+core-0.2")."""
    with open(HERE / "sport.toml", "rb") as f:
        assert SPORT.revision == tomllib.load(f)["sport"]["revision"]


def test_practice_racer_flies_heat_and_race_worlds():
    """drone-race-21: in a heat (race) practice world against the practice player, the practice racer flies every
    other drone: each of its drones reads the true state and `truth_world` with every other drone; the practising seat
    reads neither; the racer takes the nearest flying drone as the one its policy sees."""
    heat = MatchConfig(sport="drone", format="heat", seats=("A", "B", "C"), seed=1, first="A", action_level="low")
    final = MatchConfig(sport="drone", format="race", seats=("A", "B", "C", "D"), seed=1, first="A", action_level="low")
    for cfg, me in ((heat, "B"), (final, "C")):
        c = SPORT.practice_config(cfg, me, "practice_player", 7, None)
        assert SPORT.practice_seats(c, me) == (me,) and "mode" not in c.params["practice"]
        m = SPORT.build(c)
        m.step()
        mine = m.observe(me)
        assert "truth_world" not in mine and "position" not in mine["robot"]
        for s in c.seats:
            if s != me:
                o = m.observe(s)
                assert "position" in o["robot"]
                assert sorted(x["seat"] for x in o["truth_world"]["others"]) == sorted(x for x in c.seats if x != s)
    import sys
    if not (HERE / "practice_player" / "racer.py").is_file():
        return
    sys.path.insert(0, str(HERE / "practice_player"))
    import racer
    seen = []
    racer.observe, plain = (lambda course, robot, passed, t, pending, other=None:
                            seen.append(other) or plain(course, robot, passed, t, pending, other)), racer.observe
    try:
        o = m.observe("A")
        tw = dict(o["truth_world"])
        near = min(tw["others"], key=lambda x: np.linalg.norm(np.subtract(x["position"], o["robot"]["position"])))
        racer.Racer({}, "A", 1).act({"state": {**o, "truth_world": tw, "heat": 1, "time_s": 0.0}})
        assert seen and seen[-1][0] == near["position"]
    finally:
        racer.observe = plain


def test_practice_racer_is_the_practice_player():
    """drone-race-21 (11-03 D1; PPTRAIN): the practice racer (sport.toml [devworld.practice_player],
    practice_player/racer.py: an RL racing policy, low level, every 3 steps) is the default practice player of formats
    duel, match, heat and race; its drone's observation has the true state and `truth_world` (the true course and the
    other drones), the practising seat's never; it imports neither the simulator nor an official module, and from a
    practice duel world's own observation it sends valid acro commands, deterministically."""
    import ast
    import sys
    dw = _toml()["devworld"]
    v = dw["practice_player"]
    assert v["player"] == "racer:Racer" and v["level"] == "low" and v["every"] == 3 and v["truth_state"] is True
    assert "true course" in v["describe"] and "never" in v["describe"]
    assert v["variants"]["practice_pilot"]["player"] == "partner:Partner"
    for f in ("duel", "match", "heat", "race"):
        assert dw["opponents_by_format"][f][:3] == ["none", "practice_player", "practice_pilot"], f
    assert dw["opponents_by_format"]["racing"] == ["none"]
    duel = MatchConfig(sport="drone", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
    match = MatchConfig(sport="drone", format="match", seats=("A",), seed=1, first="A", action_level="low", level=3)
    c = SPORT.practice_config(match, "A", "practice_player", 4, None)
    assert c.format == "duel" and SPORT.practice_seats(c, "A") == ("A",) and SPORT.build(c).level == 3
    c = SPORT.practice_config(duel, "A", "practice_player", 3, {"first": "opponent"})
    assert c.first == "B" and SPORT.practice_seats(c, "A") == ("A",)
    try:
        SPORT.practice_config(duel, "A", "practice_player", 3, {"practice_player": "moderate"})
        raise AssertionError("scene practice_player is the practice pilot's (practice_pilot) only")
    except Refused:
        pass
    m = SPORT.build(c)
    m.step()
    ob, oa = m.observe("B"), m.observe("A")
    tw = ob["truth_world"]
    assert "position" in ob["robot"] and "position" not in oa["robot"] and "truth_world" not in oa
    assert "truth_world" in _toml()["observation"]["fields"]    # else the practice service's whitelist drops it
    w = m.ev.heat.races["B"].w
    assert (len(tw["gates"]), len(tw["shutters"]), len(tw["panels"])) == (w.n, len(w.shutters), len(w.panels))
    assert tw["shutters"][0]["period"] == w.shutters[0].period and tw["gates"][0]["center"] == w.gates[0].center.tolist()
    assert [o["seat"] for o in tw["others"]] == ["A"] and tw["others"][0]["flying"] is True
    from core import local
    assert local.seat_spec(SPORT, c, "B", m, PLUGIN)["practice_player"] == {"mode": "racer"}
    assert "practice_player" not in local.seat_spec(SPORT, c, "A", m, PLUGIN)
    if not (HERE / "practice_player" / "racer.py").is_file():
        return                                         # tools/check's simulator holds no practice_player/
    src = (HERE / "practice_player" / "racer.py").read_text()
    mods = {a.name.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"__future__", "math", "pathlib", "numpy"}, mods
    sys.path.insert(0, str(HERE / "practice_player"))
    import racer
    assert racer.OBS_DIM == 75 and np.allclose(racer.RATE_MAX, race.RATE_MAX) and racer.CENTRE == race.CENTRE
    assert racer.HALF == race.OPENING / 2
    views = local.Views(SPORT, c, m, _toml(), True, PLUGIN)
    p = racer.Racer(local.seat_spec(SPORT, c, "B", m, PLUGIN), "B", 3)
    q = racer.Racer(local.seat_spec(SPORT, c, "B", m, PLUGIN), "B", 3)
    layer = SPORT.action_layer("low")
    sent = 0
    for k in range(1, 91):
        if k % 3 == 0:
            vw = views.view("B", {"phase": "running", "world": "running", "step": m.k, "t_sim": m.k * m.dt, "done": False})
            vw["state"]["truth_world"] = m.observe("B")["truth_world"]
            vw["state"]["robot"] = m.observe("B")["robot"]
            body = p.act(vw)
            assert body == q.act(vw)                    # deterministic
            if body is not None:
                m.apply("B", layer.lower("B", layer.parse("B", body, m, {}), None, m)[0])
                sent += 1
        m.step()
    assert sent >= 25 and m.ev.heat.races["B"].passed >= 0 and not m.ev.heat.races["B"].done


def test_practice_player_images_declared():
    """PRACFIX 11-06: the practice racer reads no image (it plays from its declared truth: racer.py), so no FPV frame is
    drawn for its drones (realtime_images = false: realtime worlds, and stepped ones since core 0.5.39); the practice
    pilot variant maps the course from its FPV image and keeps its frames."""
    from core.practice import practice_player_decl, pp_realtime_images
    decl = tomllib.loads((HERE / "sport.toml").read_text())
    assert not pp_realtime_images(practice_player_decl(decl, "practice_player"), None)
    assert pp_realtime_images(practice_player_decl(decl, "practice_pilot"), None)
    src = (HERE / "practice_player" / "racer.py").read_text()
    assert "observation" not in src.split("def act", 1)[1].split("\n    def ", 1)[0]
