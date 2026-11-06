"""racing_full's own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py after
the generic suite). They drive world.World with trusted test drivers (they know the poses) and the plugin's
interface. Run alone (in the sport's image): python3 -m core.testkit tests sports/racing_full/plugin.py."""

import json
import math
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
import car as C  # noqa: E402  (the plugin's directory is on sys.path now)
import driver as D  # noqa: E402
import world as WD  # noqa: E402


def cfg(fmt, seed=1, level=1):
    return MatchConfig(sport="racing_full", format=fmt, seats=("A",), seed=seed, first="A", level=level, action_level="low")


def truth_cmd(w, drv):
    d, c = w.data, w.cars["A"]
    R = d.xmat[c.bid].reshape(3, 3)
    return drv.act(d.xpos[c.bid, 0], d.xpos[c.bid, 1], math.atan2(R[1, 0], R[0, 0]),
                   float(np.linalg.norm(d.qvel[c.vadr:c.vadr + 2])), c.rpm, c.gear, c.omega * c.p["r_wheel"],
                   float(d.qvel[c.vadr + 5]))


def drive(w, make_driver, until, max_steps=40000):
    """Run the world with a truth driver (3-step command delay) until until(w, events) or the step limit."""
    drv, q, events = make_driver(w), [], []
    for _ in range(max_steps):
        if w.done or until(w, events):
            break
        if w.awaiting_review:
            w.ready(); drv = make_driver(w); q = []
            continue
        q.append(truth_cmd(w, drv))
        if len(q) > 3:
            w.set_command(q.pop(0))
        events += w.step()
    return events


def raceline_driver(f=0.95, scale=1.0):
    def make(w):
        rl = w.tr.raceline()
        v, a, _ = D.speed_profile(rl, C.PARAMS, f_lat=f, f_brake=f)
        return D.RefDriver(rl, v * scale, a * scale * scale)
    return make


def test_exploit_bad_commands_are_refused():
    layer = SPORT.action_layer("low")
    m = SPORT.build(cfg("time_trial"))
    for body in ({"type": "drive", "throttle": 1.2, "brake": 0, "steer": 0, "gear": 1},
                 {"type": "drive", "throttle": 0.5, "brake": 0, "steer": 0.5, "gear": 1},
                 {"type": "drive", "throttle": 0.5, "brake": 0, "steer": 0, "gear": 7},
                 {"type": "drive", "throttle": 0.5, "brake": 0, "steer": 0},
                 {"type": "fly"}, [1, 2], {"type": "drive", "throttle": 0.5, "brake": 0, "steer": 0, "gear": 1, "boost": 1}):
        try:
            layer.parse("A", body, m, {})
        except Refused:
            continue
        raise AssertionError(f"accepted {body}")
    before = dict(m.w.commands["A"])
    m.w.awaiting_review = True
    assert "rejected" in m.apply("A", {"type": "drive", "throttle": 1.0, "brake": 0.0, "steer": 0.0, "gear": 1})
    assert m.w.commands["A"] == before


def _place(w, s, lat):
    """Put car A at rest at centre-line distance s, lateral offset lat (a referee test, not a driver)."""
    tr, c, d = w.tr, w.cars["A"], w.data
    i = int(round(s / tr.ds)) % tr.n
    p = tr.xy[i] + lat * tr.normal[i]
    yaw = float(tr.psi[i])
    d.qpos[c.qadr:c.qadr + 7] = [p[0], p[1], c.p["h_cg"], math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    d.qvel[:] = 0
    import mujoco
    mujoco.mj_forward(w.model, d)
    st = w.st["A"]
    st["prog"] = None
    st["prog"] = st["best"] = w._project("A")        # a teleport, not a drive back: no wrong-way distance


def test_exploit_cutting_is_penalised():
    w = WD.World(1, "time_trial")
    drive(w, raceline_driver(), lambda w, ev: any(e["type"] == "lap" for e in ev) or w.unit_k > 3000)
    assert w.st["A"]["lap_start"] is not None
    _place(w, 100.0, WD.LIMIT_LAT + 0.5)                        # four wheels past the white line
    ev = w.step()
    assert any(e["type"] == "track_limits" for e in ev) and not w.st["A"]["lap_valid"]
    _place(w, 120.0, WD.BARRIER_LAT + 0.5)                      # across the run-off into the barrier
    ev = w.step()
    assert any(e["type"] == "barrier" for e in ev) and w.results and w.results[-1]["dnf"]


def test_exploit_flat_out_crashes():
    import track as T
    w = WD.World(1, "time_trial")
    drive(w, lambda w: D.Baseline("flat", T.Path(w.tr.xy)).drv, lambda w, ev: bool(w.results))
    r = w.results[0]
    assert r["dnf"] and r["progress_m"] < 700, r


def test_exploit_ramming_loses():
    m = SPORT.build(cfg("passing", level=1))
    w = m.w
    drive(w, raceline_driver(0.95), lambda w, ev: bool(w.results))         # the reference line at full pace: rams it
    r = w.results[0]
    assert not r["passed"] and r["why"] == "contact: the attacker at fault", r
    assert m.continuous_score()["A"] < 0.25


def test_exploit_stalling_scores_zero():
    m = SPORT.build(cfg("time_trial"))
    while m.w.done is False:
        if m.w.awaiting_review:
            m.resume()
        m.apply("A", {"type": "none"}); m.step()
    # racing-full-3.2: a time trial without a valid lap counts at the lap time cap (the worst score, as any failure)
    assert m.scores()["A"] == WD.FAIL_SCORE and m.continuous_score()["A"] == WD.FAIL_SCORE
    m = SPORT.build(cfg("passing", level=1))
    while m.w.done is False:
        if m.w.awaiting_review:
            m.resume()
        m.apply("A", {"type": "none"}); m.step()
    assert m.scores()["A"] == 0 and m.continuous_score()["A"] == 0.0


def test_a_failed_attempt_counts_at_the_lap_time_cap():
    """racing-full-3.2 (attempts ranked by their mean; a failed attempt counts at the time cap): every lap a run allows
    (its limit min(MAX_RUN_S, 3.6 t_plan + 30)) is faster than the cap CAP_LAPS x t_plan, so a match without a valid
    lap scores FAIL_SCORE, below every valid lap; the score is pace_score itself."""
    for t_plan in [x / 2 for x in range(60, 160)]:                  # 30-80 s (the circuits: 45-55 s)
        slowest = min(WD.MAX_RUN_S, 2 * 1.8 * t_plan + 30)
        assert slowest < WD.CAP_LAPS * t_plan and WD.FAIL_SCORE < t_plan / slowest, t_plan
    m = SPORT.build(cfg("time_trial"))
    assert 40 < m.w.t_plan < 60 and m.scores()["A"] == m.continuous_score()["A"]


def test_exploit_world_state_hidden():
    from core.local import seat_spec
    for fmt in ("time_trial", "passing"):
        c = cfg(fmt, seed=7)
        m = SPORT.build(c)
        for _ in range(50):
            m.step()
        text = json.dumps(m.observe("A")) + json.dumps(seat_spec(SPORT, c, "A", m=m, plugin=PLUGIN))
        for leak in ("car_B", '"seed"', "B_f", "B_r", "sigma_x", "relaxation", "opponent_pos", '"prog"'):
            assert leak not in text, leak
        obs = m.observe("A")
        assert set(obs["own"]) >= {"ins", "wheel_speeds_m_s"} and "B" not in obs["own"]


def test_exploit_yellow_ignored_deletes_lap():
    w = WD.World(1, "time_trial")
    drive(w, raceline_driver(), lambda w, ev: len(w.results) >= 2)          # the plan ignores race control
    r2 = w.results[1]
    assert r2["yellow"] and any(c["type"] == "yellow_violation" for c in r2["calls"])
    assert all(not x["valid"] for x in r2["laps"])
    assert all(x["valid"] for x in w.results[0]["laps"])


def _at(w, s_m, prev, lat=0.0):
    """Teleport car A to centre-line distance s_m, lat m off the centre line, at rest and facing along the track, its
    progress continuous from prev (the referee's own state), and run one step (a referee test, not a driver)."""
    import mujoco
    tr, c, d = w.tr, w.cars["A"], w.data
    i = int(round(s_m / tr.ds)) % tr.n
    p, yaw = tr.xy[i] + lat * tr.normal[i], float(tr.psi[i])
    d.qpos[c.qadr:c.qadr + 7] = [p[0], p[1], c.p["h_cg"], math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    d.qvel[c.vadr:c.vadr + 6] = 0
    c.reset()
    mujoco.mj_forward(w.model, d)
    st = w.st["A"]
    st["idx"], st["prog"] = i, float(prev)
    return w.step()


def test_exploit_rocking_over_the_line_gains_no_lap_in_time_trial():
    """E18 (the review of 11-05, item 1): time trial: crossing the timing line, turning back over it and crossing it again gained a
    lap (a 16.78 s 'lap', score 1.5); a lap counts only when the car passes its furthest progress over the line, as in
    format race. Driving back less than WRONG_WAY_M is allowed; the run goes on."""
    w = WD.World(1, "time_trial")
    _at(w, -5.0, w.st["A"]["prog"])
    ev = _at(w, 6.0, -5.0)
    assert w.st["A"]["lap_start"] is not None and not any(e["type"] == "lap" for e in ev), ev
    ev = []
    for _ in range(6):                                 # back 10 m behind the line, then over it again: no lap
        ev += _at(w, -10.0, 6.0)
        ev += _at(w, 6.0, -10.0)
    assert not any(e["type"] in ("lap", "wrong_way", "unit_over") for e in ev), ev
    assert w.st["A"]["laps"] == 0 and w.st["A"]["lap_times"] == [] and not w.st["A"]["dnf"], w.st["A"]
    assert not w.results and w.st["A"]["best"] >= 6.0


def test_exploit_wrong_way_ends_the_run():
    """E19 (the review of 11-05, item 1): WRONG_WAY_M behind its own furthest progress the car drives the wrong way: the time-trial run ends (DNF,
    a run without a valid lap); in passing the attempt is lost by the attacker's fault (it scores 0)."""
    w = WD.World(1, "time_trial")
    _at(w, 40.0, w.st["A"]["prog"])
    ev = _at(w, 40.0 - WD.WRONG_WAY_M + 5.0, 40.0)     # 25 m back: allowed
    assert not w.st["A"]["dnf"], ev
    ev = _at(w, 40.0 - WD.WRONG_WAY_M - 5.0, 40.0 - WD.WRONG_WAY_M + 5.0)
    assert [e["type"] for e in ev] == ["wrong_way", "unit_over"], ev
    r = w.results[0]
    assert r["why"] == "wrong way (DNF)" and r["dnf"] and r["best_valid_s"] is None, r
    assert any(c["type"] == "wrong_way" for c in r["calls"])
    m = SPORT.build(cfg("passing", level=1))
    w = m.w
    _at(w, 0.0, w.st["A"]["prog"])                     # (the defender 10 m further on: no pass)
    _at(w, -WD.WRONG_WAY_M - 5.0, 0.0)
    r = w.results[0]
    assert r["why"] == "wrong way" and not r["passed"] and r["why"] in WD.FAULTS, r
    assert m.continuous_score()["A"] == 0.0


def test_exploit_staying_outside_the_lines_deletes_every_lap():
    """E20 (the review of 11-05, item 2): a car that drives on past the white line (all four wheels) and crosses the
    timing line still outside has its next lap deleted too, with a new call; before, the call came only once and the
    next lap stayed valid. A lap driven inside the lines after it counts."""
    w = WD.World(1, "time_trial")
    L, out = w.tr.length, WD.LIMIT_LAT + 1.0
    w.st["A"]["limit_in_k"] = -10 ** 6                 # (the rearm counts from the start of the run)
    _at(w, -5.0, w.st["A"]["prog"])
    _at(w, 6.0, -5.0)                                  # the first crossing: lap 1 starts
    ev, prev = [], 6.0
    for s_m in [100.0 * k for k in range(1, 61)] + [2 * L + 6.0]:   # outside the line from 100 m for two laps
        s_m = min(s_m, 2 * L + 6.0)
        ev += _at(w, s_m, prev, lat=out)
        prev = s_m
        if w.results:
            break
    laps = [e for e in ev if e["type"] == "lap"]
    calls = [e for e in ev if e["type"] == "track_limits"]
    assert len(laps) == 2 and not any(e["valid"] for e in laps), laps
    assert [e["count"] for e in calls] == [1, 2, 3], calls      # going out, then once at each crossing still outside
    r = w.results[0]
    assert r["why"] == "two laps" and r["best_valid_s"] is None, r
    w = WD.World(1, "time_trial")                      # the same, back inside before the line: the next lap counts
    _at(w, -5.0, w.st["A"]["prog"]); _at(w, 6.0, -5.0)
    prev = 6.0
    for s_m in (100.0, 200.0):
        _at(w, s_m, prev, lat=out); prev = s_m
    ev = []
    for s_m in [300.0 + 100.0 * k for k in range(60)]:
        s_m = min(s_m, 2 * L + 6.0)
        ev += _at(w, s_m, prev); prev = s_m
        if w.results:
            break
    assert [e["valid"] for e in ev if e["type"] == "lap"] == [False, True], ev
