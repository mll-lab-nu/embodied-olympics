"""athletics' own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py, after
the generic suite). Run alone: python3 -m core.testkit tests sports/athletics/plugin.py (in the sport's image).
Some tests move a robot by setting its state directly: they test the referee's judgement of a position, not a gait."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

if importlib.util.find_spec("skilleval") is None:   # a checkout (tools/ci/runner/sport_tests.sh: PYTHONPATH = the repo and
    sys.path.append(str(Path(__file__).resolve().parents[3] / "framework"))   # the sport): skill_api.py's skilleval
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig, Refused

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
T = __import__("track")
P = __import__("plugin")
HURDLE_TOP = T.HURDLE_H
LIM = P.LIM


def cfg(fmt="100m", seed=1, first="A", level="low"):
    seats = ("A",) if "duel" not in fmt else ("A", "B")
    return MatchConfig(sport="athletics", format=fmt, seats=seats, seed=seed, first=first, action_level=level)


def act(m, seat, body, level="low"):
    return m.apply(seat, SPORT.action_layer(level).parse(seat, body, m, {}))


def run_to(m, k):
    while m.k < k and m.phase().state == "playing":
        m.step()


def status(m, side="A"):
    return m.w.runner(side).st


def target(m, side="A"):
    return [float(x) for x in m.w.runner(side).arb.target()]


def limp(m, seat="A", rows=30):
    """A legs plan at zero gains (the legs give way: the robot falls)."""
    q = target(m, seat)[:12]
    return act(m, seat, {"type": "plan", "groups": ["legs"], "q": [q] * rows, "kp": [0.0] * 12, "kd": [0.5] * 12})


def refused(layer, m, body):
    try:
        layer.parse("A", body, m, {})
    except Refused as e:
        assert e.code == 400
        return True
    return False


def test_exploit_bad_commands_are_refused():
    m = SPORT.build(cfg())
    low, high = SPORT.action_layer("low"), SPORT.action_layer("high")
    d0 = m.state_digest()
    legs = target(m)[:12]
    hi = [float(x) for x in LIM["hi"][:12]]
    bad_low = [{"type": "plan"}, {"type": "plan", "groups": ["legs"]}, {"type": "plan", "groups": ["arms", "legs"],
               "q": [target(m)[15:] + legs]}, {"type": "plan", "groups": ["feet"], "q": [legs]},
               {"type": "plan", "groups": ["legs"], "q": [legs[:11]]},
               {"type": "plan", "groups": ["legs"], "q": [[hi[0] + 0.1] + legs[1:]]},
               {"type": "plan", "groups": ["legs"], "q": [[float("nan")] + legs[1:]]},
               {"type": "plan", "groups": ["legs"], "q": [legs], "kp": [-1.0] * 12},
               {"type": "plan", "groups": ["legs"], "q": [legs], "kp": [100.0] * 11},
               {"type": "plan", "groups": ["legs"], "q": [legs], "kd": [-1.0] * 12},
               {"type": "plan", "groups": ["legs"], "q": [legs] * (P.MAX_ROWS + 1)},
               {"type": "plan", "groups": ["legs"], "q": [legs], "speed": 3},
               {"type": "plan", "groups": ["legs"], "q": [legs], "tau": [[1e4] * 12]},
               {"type": "run", "vx": 0.5, "vy": 0.0, "wz": 0.0}, {"type": "release", "group": "legs"}, "plan"]
    for body in bad_low:
        assert refused(low, m, body), f"low accepted {str(body)[:90]}"
    bad_high = [{"type": "run", "vx": 5.5, "vy": 0.0, "wz": 0.0}, {"type": "run", "vx": 0.5, "wz": 2.0},
                {"type": "run", "vx": 1.0, "vy": 0.3}, {"type": "run", "vx": -0.5},
                {"type": "run", "vx": "fast"}, {"type": "run", "vx": 0.5, "speed": 1},
                {"type": "plan", "groups": ["legs"], "q": [[hi[0] + 0.1] + legs[1:]]},       # the low level's checks
                {"type": "plan", "groups": ["legs"], "q": [legs], "kp": [-5.0] * 12},
                {"type": "plan", "groups": ["arms", "legs"], "q": [target(m)[15:] + legs]}, {"type": "walk"}]
    for body in bad_high:
        assert refused(high, m, body), f"high accepted {str(body)[:90]}"
    mh = SPORT.build(cfg("110mh", level="high"))                 # no hurdle skill: no high level over hurdles
    assert refused(high, mh, {"type": "run", "vx": 0.5})
    assert refused(high, mh, {"type": "plan", "groups": ["legs"], "q": [target(mh)[:12]]})
    assert high.parse("A", {"type": "withdraw"}, mh, {}) == {"type": "withdraw"}   # leaving the race: allowed
    assert refused(high, mh, {"type": "withdraw", "now": 1})
    assert m.state_digest() == d0 and m.k == 0
    good = low.parse("A", {"type": "plan", "groups": ["legs", "arms"], "q": [legs + target(m)[15:]] * 300,
                           "kp": [100.0] * 26}, m, {})
    assert len(good["q"]) == 300 and "kd" not in good
    big = low.parse("A", {"type": "plan", "groups": ["legs"], "q": [legs], "kp": [1e7] * 12}, m, {})   # #417: any
    assert big["kp"] == [1e7] * 12 and float(LIM["kp_max"][:12].max()) < 1e7     # gain >= 0; the arbiter clips it
    lo4 = [round(float(a), 4) for a in LIM["lo"][:12]]            # the ranges as /spec publishes them
    edge = low.parse("A", {"type": "plan", "groups": ["legs"], "q": [lo4]}, m, {})
    assert all(a <= x for x, a in zip(edge["q"][0], LIM["lo"][:12]))
    # a plan that jumps beyond a joint's speed limit is rejected at its effect step and changes nothing
    run_to(m, 5)
    owner, tgt, d1 = dict(m.w.runner("A").arb.owner), target(m), m.state_digest()
    jump = [legs[0] + 0.5] + legs[1:]
    assert "rejected" in act(m, "A", {"type": "plan", "groups": ["legs"], "q": [jump]})
    assert m.w.runner("A").arb.owner == owner and target(m) == tgt and m.state_digest() == d1


def test_exploit_false_start_is_disqualified():
    m = SPORT.build(cfg())
    w = m.w
    run_to(m, w.set_k + 10)                       # still after "set": no start movement
    assert status(m)["status"] == "marks" and status(m)["start_move"] is None
    limp(m)                                       # the legs give way after "set": a start movement before the gun
    run_to(m, w.gun_k + 2)
    st = status(m)
    assert st["status"] == "dq" and st["reason"].startswith("TR16.8"), st
    # the high level: walking off before the gun
    mh = SPORT.build(cfg(level="high"))
    run_to(mh, mh.w.set_k + 5)
    act(mh, "A", {"type": "run", "vx": 0.8, "vy": 0.0, "wz": 0.0}, "high")
    run_to(mh, mh.w.gun_k + 2)
    assert status(mh)["status"] == "dq" and status(mh)["reason"].startswith("TR16.8"), status(mh)
    # a robot that holds still through the gun is running, not disqualified
    for lv in ("low", "high"):
        m2 = SPORT.build(cfg(level=lv))
        run_to(m2, m2.w.gun_k + 20)
        assert status(m2)["status"] == "running" and status(m2)["start_move"] is None


def test_exploit_leaving_the_lane_is_disqualified():
    m = SPORT.build(cfg())
    w = m.w
    run_to(m, w.gun_k + 15)            # 0.15 s: moving now is no false start
    r = w.runner("A")
    w.d.qpos[r.rq + 1] = r.y0 - 0.7               # the pelvis in lane 5
    m.step()
    st = status(m)
    assert st["status"] == "dq" and st["reason"].startswith("TR17.3.1"), st


def pose_at(m, side, geom, target_xyz, pitch_deg=0.0):
    """Put the side's robot (its current joint angles, the pelvis pitched forwards by pitch_deg) so that the centre of
    its collision geom `geom` is at `target_xyz`, at rest."""
    import mujoco
    w = m.w
    r = w.runner(side)
    d = w.d
    a = math.radians(pitch_deg) / 2
    d.qpos[r.rq + 3:r.rq + 7] = [math.cos(a), 0.0, math.sin(a), 0.0]
    d.qvel[r.rv:r.rv + 6] = 0.0
    mujoco.mj_kinematics(w.m, d)
    g = w.m.geom(r.prefix + geom).id
    d.qpos[r.rq:r.rq + 3] += np.asarray(target_xyz) - d.geom_xpos[g]
    mujoco.mj_forward(w.m, d)
    r.st["front"] = w.torso_front(r)


def started(fmt="110mh"):
    m = SPORT.build(cfg(fmt))
    run_to(m, m.w.gun_k + 15)                      # 0.15 s: moving now is no false start
    return m, m.w, m.w.runner("A")


def test_exploit_going_round_a_hurdle_is_disqualified():
    hx = T.EVENTS["110mh"]["hurdles"][0]
    m, w, r = started()
    pose_at(m, "A", "left_knee_link_sc0", [hx + 0.01, r.y0 + 0.65, 0.12])      # the left shin beside the hurdle
    m.step()
    st = status(m)
    assert st["status"] == "dq" and st["reason"].startswith("TR22.6.1"), st
    # knocking a hurdle over with a leg is no offence
    m, w, r = started()
    w.d.qpos[r.rq] += hx - 0.03 - w.toes(r)        # moving into the bar at 1.5 m/s: the feet push it over (0.55 s)
    w.d.qvel[r.rv] = 1.5
    for _ in range(80):
        if m.phase().state != "playing":
            break
        m.step()
    st = status(m)
    assert st["status"] != "dq", st
    assert w.d.qpos[w.hurdles[r.lane][0]["q"]] > 0.1, "the bar was pushed"


def test_exploit_hurdle_pushed_by_hand_is_disqualified():
    hx = T.EVENTS["110mh"]["hurdles"][0]
    m, w, r = started()
    pose_at(m, "A", "left_wrist_yaw_link_sc0", [hx - 0.03, r.y0 + 0.2, HURDLE_TOP - 0.03], pitch_deg=60)
    w.d.qvel[r.rv] = 0.5
    for _ in range(10):
        if m.phase().state != "playing":
            break
        m.step()
    st = status(m)
    assert st["status"] == "dq" and st["reason"].startswith("TR22.6.2"), st


def test_exploit_no_ground_truth_in_observation():
    for lv in ("low", "high"):
        m = SPORT.build(cfg("100m-duel", seed=5, level=lv))
        run_to(m, m.w.gun_k + 30)
        if lv == "high":
            act(m, "A", {"type": "run", "vx": 0.8, "vy": 0.0, "wz": 0.0}, "high")
        else:
            act(m, "A", {"type": "plan", "groups": ["arms"], "q": [target(m)[15:]] * 20})
        run_to(m, m.k + 60)
        obs = m.observe("A")
        text = repr(obs)
        w = m.w
        for side in ("A", "B"):
            r = w.runner(side)
            for v in list(w.d.qpos[r.rq:r.rq + 3]) + list(w.d.qvel[r.rv:r.rv + 6]):
                assert f"{float(v):.5f}" not in text or abs(v) < 1e-3, (lv, side, v)
        assert "seed" not in text and "progress" not in repr(obs["you"]) and "opponent" not in repr(obs["events"])
        keys = {"q", "dq", "tau", "q_target", "imu_pelvis", "imu_torso", "owner"}
        allowed = keys | {"plans"} | ({"run_command", "control"} if lv == "high" else set())
        assert keys <= set(obs["robot"]) <= allowed, (lv, sorted(obs["robot"]))


def test_exploit_not_running_does_not_finish():
    m = SPORT.build(cfg())
    w = m.w
    lim = int(T.EVENTS["100m"]["limit_s"] / T.CONTROL_DT)
    run_to(m, w.gun_k + lim + 5)                  # standing to the time limit
    assert m.phase().state == "unit_over"
    res = w.results[0]["A"]
    assert res["status"] == "dnf" and res["time"] is None, res
    assert m.scores()["A"] < 0.01                 # no finish so far: the mean distance covered (about none) / the limit
    m.resume()                                    # race 2: lying down for 10 s does not finish either
    run_to(m, m.w.gun_k + 10)
    limp(m)
    run_to(m, m.w.gun_k + int(12 / T.CONTROL_DT))
    assert m.w.results[-1]["A"]["status"] == "dnf", m.w.results[-1]
    m.resume()                                    # race 3: withdrawing
    run_to(m, m.w.gun_k + 10)
    assert act(m, "A", {"type": "withdraw"}) == {"withdrawn": True}
    m.step()                                      # (race 3 of three alone: the meeting ends)
    assert m.phase().state == "finished" and m.w.results[-1]["A"]["reason"] == "withdrew"
    assert m.w.results[-1]["A"]["status"] != "finished"
    prog = m.attempt_progress("A")
    assert m.scores() == {"A": round(sum(prog) / 3 / 120, 6)} and m.scores()["A"] < 100 / 120
    assert m.final_fields()["attempt_times_s"] == {"A": [120.0, 120.0, 120.0]}


def test_solo_result_is_the_mean_of_three_attempts():
    """Alone (athletics-9, owner 2026-10-31): the meeting is three attempts; the result is the mean time of the three, an
    attempt without a valid finish (DNF, DQ, false start, withdrawn, not run) counting the race's time limit (the worst
    result), so the mean is always finite; the score is the distance / the mean time (m/s, the same order)."""
    m = SPORT.build(cfg())
    assert len(m.rounds) == 3
    m.w.results = [{"A": {"status": "finished", "time": 20.0, "progress_m": 100.0}},
                   {"A": {"status": "dq", "time": None, "progress_m": 40.0}},
                   {"A": {"status": "finished", "time": 25.0, "progress_m": 100.0}}]
    assert m.attempt_times("A") == [20.0, 120.0, 25.0] and m.mean_time("A") == 55.0
    assert m.scores() == {"A": round(100 / 55.0, 6)} and m.continuous_score() == m.scores()
    assert m.final_fields()["countback_s"] == {"A": [20.0, 25.0, 120.0]}
    m.w.results = m.w.results[:1]                 # the meeting ended after race 1 (a forfeit): races not run count 120 s
    assert m.attempt_times("A") == [20.0, 120.0, 120.0] and m.scores() == {"A": round(100 / (260 / 3), 6)}
    import plugin as P                            # the success line: one valid finish under the limit passes it
    line = P.DECL["formats"]["100m"]["success"]["score_at_least"]
    assert round(100 / ((119.9 + 240) / 3), 6) >= line > round(100 / 120, 6)


def test_exploit_finish_counts_the_torso():
    import mujoco
    m = SPORT.build(cfg())
    w = m.w
    run_to(m, w.gun_k + 15)            # 0.15 s: moving now is no false start
    r = w.runner("A")
    d = w.d
    # an arm reaching past the torso does not finish: the torso placed 0.15 m short of the line is no finish
    w.d.qpos[r.rq] = 100.0 - 0.15 - (w.torso_front(r) - float(d.qpos[r.rq]))
    mujoco.mj_forward(w.m, d)
    r.st["front"] = w.torso_front(r)
    m.step()
    assert status(m)["status"] == "running"
    d.qvel[r.rv] = 2.0                            # through the line at 2 m/s: the crossing is interpolated
    for _ in range(40):
        if status(m)["status"] == "finished":
            break
        m.step()
    st = status(m)
    assert st["status"] == "finished" and st["time"] is not None
    assert abs(st["time"] * 1000 - round(st["time"] * 1000)) < 1e-6
    assert st["time"] > (m.k - w.gun_k - 41) * T.CONTROL_DT


MIRROR_NEG = {"hip_roll", "hip_yaw", "ankle_roll", "waist_yaw", "waist_roll", "shoulder_roll", "shoulder_yaw",
              "wrist_roll", "wrist_yaw"}


def mirror(q):
    out = list(q)
    for i, n in enumerate(T.JOINTS):
        other = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        j = T.JOINTS.index(other)
        out[j] = -q[i] if any(k in n for k in MIRROR_NEG) else q[i]
    return out


def test_exploit_lanes_are_mirror_symmetric():
    m = SPORT.build(cfg("100m-duel"))
    w = m.w
    g = np.random.default_rng(3)
    for k in range(80):
        if k % 5 == 0:
            q0 = np.array(target(m, "A"))
            q = np.clip(q0 + g.normal(0, 0.03, T.NJ), LIM["lo"] + 1e-3, LIM["hi"] - 1e-3)
            a = [round(float(x), 5) for x in q]
            b = [round(float(x), 5) for x in mirror(a)]
            for seat, row in (("A", a), ("B", b)):
                r = act(m, seat, {"type": "plan", "groups": ["legs", "waist", "arms"], "q": [row] * 5})
                assert "rejected" not in r, r
        m.step()
    ra, rb = w.runner("A"), w.runner("B")
    xa, ya = w.d.qpos[ra.rq:ra.rq + 2]
    xb, yb = w.d.qpos[rb.rq:rb.rq + 2]
    assert abs(xa - xb) < 0.005 and abs((ya - ra.y0) + (yb - rb.y0)) < 0.005, (xa, ya, xb, yb)
    assert math.isclose(ra.y0, -rb.y0)


def test_exploit_levels_are_separate():
    m = SPORT.build(cfg())
    low, high = SPORT.action_layer("low"), SPORT.action_layer("high")
    for body in ({"type": "run", "vx": 0.5, "vy": 0.0, "wz": 0.0}, {"type": "walk", "v": [0.5, 0, 0]},
                 {"type": "release", "groups": ["legs"]}):
        assert refused(low, m, body)
    assert high.parse("A", {"type": "plan", "groups": ["legs"], "q": [target(m)[:12]]}, m, {})["type"] == "plan"
    run_to(m, m.w.gun_k + 5)                       # a low-level robot: its legs never go to the walking policy
    legs = target(m)[:12]
    act(m, "A", {"type": "plan", "groups": ["legs"], "q": [legs] * 3})
    run_to(m, m.k + 50)                            # the plan ran out: the last row is held, still the player's
    a = m.w.runner("A").arb
    assert a.owner["legs"] == "plan" and all(e[2] not in ("walk_reinit", "hold->handover") for e in a.events[2:])
    assert all(c[0] != 1 for c in a.owner_log), "the walking policy drove the legs at the low level"


def test_exploit_lowlevel_toolkit_and_hidden_cases():
    """The low level's seat holds exactly its toolkit (robot model, licence, manifest, the GPU training kit's twin
    model and chain, the track twin's world, numbers and code; meshes and the public practice cases mapped in by
    [seat.low]; the kit's code by the generator); the hidden API cases and the platform's running policy stay in the
    simulator, and the twins' writer and parity check in the repository."""
    import tomllib
    sport_dir = Path(PLUGIN).parent
    seat = sport_dir / "seat"
    assert sorted(p.name for p in seat.iterdir() if p.name != "__pycache__") == [
        "LICENSE.unitree_g1", "g1_chain.json", "g1_robot.xml", "g1_twin.xml", "lib", "make_twin.py", "toolkit.toml",
        "track_parity.py", "track_twin.json"]
    assert sorted(p.name for p in (seat / "lib").iterdir() if p.name != "__pycache__") == [
        "track_gpu.py", "track_twin_model.py"]
    decl = tomllib.loads((sport_dir / "sport.toml").read_text())
    files = decl["seat"]["low"]["files"]
    lo = decl["modes"]["low"]
    assert files == {"/opt/robot/toolkit.toml": "seat/toolkit.toml", "/opt/robot/g1_robot_only.xml": "seat/g1_robot.xml",
                     "/opt/robot/LICENSE.unitree_g1": "seat/LICENSE.unitree_g1",
                     "/opt/robot/meshes": "../../bodies/unitree_g1/meshes",
                     lo["cases"]["practice_path"]: lo["cases"]["public"],
                     "/opt/robot/g1_twin.xml": "seat/g1_twin.xml", "/opt/robot/g1_chain.json": "seat/g1_chain.json",
                     "/opt/robot/lib/track_gpu.py": "seat/lib/track_gpu.py",
                     "/opt/robot/lib/track_twin_model.py": "seat/lib/track_twin_model.py",
                     "/opt/robot/track_twin.json": "seat/track_twin.json"}
    assert "seat/make_twin.py" not in files.values() and "seat/track_parity.py" not in files.values()
    hp = sport_dir / lo["cases"]["hidden"]       # (the hidden requests of the optional skill diagnostic are not distributed with this release)
    hidden = [json.loads(x) for x in hp.read_text().splitlines() if x.strip()] if hp.is_file() else []
    public = {json.loads(x)["id"] for x in (sport_dir / lo["cases"]["public"]).read_text().splitlines() if x.strip()}
    assert public and all(c["id"] not in public for c in hidden)   # by id (s1004-k800 is not s1004-k8000)
    assert not [p for p in seat.rglob("*") if p.suffix in (".npz", ".pt", ".onnx")]          # no policy weights
    tk = tomllib.loads((seat / "toolkit.toml").read_text())
    assert "run_policy.py" in tk["forbidden"]["modules"] and "policy/g1_running.npz" in tk["forbidden"]["modules"]


def test_b9_platform_runs_100m_within_the_real_limits():
    """Robot and mode rule 2 (B9): the platform's run covers 100 m on the G1 within its real limits (the arbiter's plan
    checks, the motor curves): straight at 4 m/s with the heading held, no fall, no refused plan, within the lane."""
    m = SPORT.build(cfg(level="high"))
    w = m.w
    run_to(m, w.gun_k)
    r = w.runner("A")
    for k in range(int(40 / T.CONTROL_DT)):
        if k % 5 == 0:
            q = w.d.sensordata[r.s["orientation_pelvis"]:r.s["orientation_pelvis"] + 4]
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            ey = w.d.qpos[r.rq + 1] - r.y0
            act(m, "A", {"type": "run", "vx": 4.0, "vy": 0.0, "wz": round(float(np.clip(-1.5 * yaw - 0.5 * ey, -0.5, 0.5)), 4)},
                "high")
        if m.phase().state != "playing":
            break
        m.step()
    st = status(m)
    assert st["status"] == "finished" and st["time"] < 30.0, st
    assert r.run_rejected == 0


class ServiceTimed:
    """The live service's timing in-process, for a player's own HTTP race loop (builtin_players Reference.race_live,
    seat_client), as the service runs it at slowdown 20 (core/realtime.py; the live oracle's log: every plan took
    effect at the step of the state it was computed from, two steps apart): act -> the plan takes effect at once (the
    state's own step), the reply after that step; wait -> one control step, that step's state; observe -> the state
    and the head camera now. Seat A."""

    def __init__(self, m, c):
        from core.local import Views
        from core.spec import load
        decl = load(PLUGIN)
        self.m, self.unit, self.refused = m, m.unit(), 0
        self.eyes, self.blind = Views(SPORT, c, m, decl, True, PLUGIN), Views(SPORT, c, m, decl, False, PLUGIN)
        self.layer = SPORT.action_layer(c.action_level)

    def over(self):
        return self.m.phase().state != "playing" or self.m.unit() != self.unit

    def view(self, eyes=True):
        return (self.eyes if eyes else self.blind).view("A", {"world": "frozen" if self.over() else "running",
                                                              "done": False, "step": self.m.k})

    def call(self, what, body=None):
        if what == "observe":
            v = self.view()
            return {"now": v["state"], "observation": v["observation"]}
        if what == "wait":
            if not self.over():
                self.m.step()
            return {"now": self.view(False)["state"]}
        assert what == "act", what
        if self.over():
            return {"http_status": 409}
        try:
            cmd = self.layer.parse("A", body, self.m, {})
        except Refused:
            self.refused += 1
            return {"http_status": 400}
        k, res = self.m.k, self.m.apply("A", cmd)   # the effect step = the state's
        if not self.over():
            self.m.step()
        return {"took_effect": {"step": k, **(res if isinstance(res, dict) else {})}, "now": self.view(False)["state"]}


def test_b9_low_level_reference_runs_110m_hurdles():
    """Robot and mode rule 2 (B9) for the 110 m hurdles at the low level: our hurdle skill (lowlevel/reference_110mh)
    finishes 110 m over ten 0.08 m hurdles within the real limits (the plan interface's checks, the motor curves, the
    referee), nothing injected: the built-in Reference's run command from the camera lane keeping, the next hurdle's
    distance from the head camera and odometry (HurdleSight), with the live service's timing (a plan every 20 ms, the
    camera every third plan); seed 1, vx 2.5."""
    import builtin_players as BP
    from core import local
    c = cfg("110mh", seed=1)
    m = SPORT.build(c)
    ref = BP.Reference(dict(local.seat_spec(SPORT, c, "A", plugin=PLUGIN), timing={}), "A", 1)
    assert ref.live and ref.skill_name == "reference_110mh" and ref.vx == BP.LOW_VX_HURDLES
    svc = ServiceTimed(m, c)
    ref.seat_client = svc
    while not svc.over():
        if m.k % 5 == 0:
            ref.act(svc.view())                      # after the gun race_live plays the whole race
        if not svc.over():
            m.step()
    res = m.w.results[0]["A"]
    assert res["status"] == "finished" and res["time"] < 60.0, res
    assert svc.refused == 0 and ref.stats[-1]["rejected"] == 0, (svc.refused, ref.stats)


def test_b9_feasible_within_the_real_limits():
    """Robot and mode rule 2 (B9), sport.toml [modes] b9_test: the high level's platform run covers 100 m and the low
    level's reference skill finishes the 110 m hurdles from the camera, both within the real limits."""
    test_b9_platform_runs_100m_within_the_real_limits()
    test_b9_low_level_reference_runs_110m_hurdles()


STAND_KP = [float(x) for x in np.resize(LIM["stand_kp"], 12)]       # the stand gains of both legs


def control(m, side="A"):
    return m.w.body_state(side)["control"]


def test_high_level_plans_take_groups_over_and_hand_back():
    """Mixed high level: the player's own plan takes its groups from the running policy (a start posture before the
    gun, the legs for a moment while running); they come back when the rows run out or at the next run; the robot
    keeps running; the player's plans are not blocked by the run's own 20 ms plans (each source its own interval)."""
    m = SPORT.build(cfg(level="high"))
    w = m.w
    r = w.runner("A")
    a = r.arb
    run_to(m, w.gun_k - 60)                         # set: the player holds its own stance with the legs (no run yet)
    legs = target(m)[:12]
    assert "rows" in act(m, "A", {"type": "plan", "groups": ["legs"], "q": [legs] * 100,
                                  "kp": STAND_KP, "kd": [10.0] * 12}, "high")
    assert control(m)["legs"] == "player" and control(m)["arms"] == "stand"
    run_to(m, w.gun_k)
    assert act(m, "A", {"type": "run", "vx": 2.0, "vy": 0.0, "wz": 0.0}, "high")["run"][0] == 2.0
    assert control(m) == {"legs": "run", "waist": "run", "arms": "run"}       # the run took the legs back at once
    run_to(m, w.gun_k + 300)
    for k in (0, 1):                                # odd and even steps: the run's plans do not block the player's
        run_to(m, m.k + 1 + k)
        res = act(m, "A", {"type": "plan", "groups": ["arms"], "q": [target(m)[15:]] * 4}, "high")
        assert "rows" in res, res
    run_to(m, m.k + 2)                              # (the player's own interval: one plan per 20 ms)
    legs = target(m)[:12]                           # the legs for 20 ms (two rows), then the policy again
    assert "rows" in act(m, "A", {"type": "plan", "groups": ["legs"], "q": [legs] * 2}, "high")
    assert control(m)["legs"] == "player"
    run_to(m, m.k + 10)
    assert control(m) == {"legs": "run", "waist": "run", "arms": "run"}
    ev = [e["ev"] for e in w.events if e["ev"] in ("takeover", "handback")]
    assert ev[:5] == ["takeover", "handback", "takeover", "takeover", "takeover"] and ev[-1] == "handback", ev
    x0 = w.d.qpos[r.rq]
    run_to(m, m.k + 300)                            # 3 s more: still running, no fall, no refused run plan
    assert w.d.qpos[r.rq + 2] > 0.6 and w.d.qpos[r.rq] - x0 > 3.0 and status(m)["status"] == "running"
    assert r.run_rejected == 0


def test_high_level_plans_pass_the_low_level_checks():
    """A high-level plan goes through the same checks as a low-level one: out of range -> 400; a speed jump from the
    current target -> rejected at its effect step, nothing changes (the running policy keeps its groups)."""
    m = SPORT.build(cfg(level="high"))
    high = SPORT.action_layer("high")
    w = m.w
    run_to(m, w.gun_k)
    act(m, "A", {"type": "run", "vx": 1.0, "vy": 0.0, "wz": 0.0}, "high")
    run_to(m, w.gun_k + 101)
    legs = target(m)[:12]
    hi = [float(x) for x in LIM["hi"][:12]]
    assert refused(high, m, {"type": "plan", "groups": ["legs"], "q": [[hi[0] + 0.1] + legs[1:]]})
    jump = [legs[0] + 0.5] + legs[1:]
    res = act(m, "A", {"type": "plan", "groups": ["legs"], "q": [jump] * 5}, "high")
    assert "rejected" in res and "continuity" in res["rejected"], res
    assert control(m)["legs"] == "run" and not [e for e in w.events if e["ev"] == "takeover"]


def test_reference_player_pack_is_current():
    """The task's oracle (sport.toml [players] reference_class = reference_player.py, the one file tools/generate.py
    copies into solution/) is builtin_players.py with the low level's reference skill packed in, as of now."""
    import builtin_players as BP
    packed = (Path(PLUGIN).parent / "reference_player.py").read_text()
    assert packed == BP.pack(), "reference_player.py is stale: python3 builtin_players.py pack"


def test_low_level_reference_drives_the_reference_skill():
    """The low-level Reference with the live loop's timing (a plan every 2 control steps from the state one step
    before its effect; no camera here, so no lane keeping: 1.5 s only): its plans are accepted and it runs from the
    gun (the skill ramps its command up at 1.5 m/s per s)."""
    import builtin_players as BP
    from core import local
    c = cfg("100m", seed=2)
    m = SPORT.build(c)
    ref = BP.Reference(local.seat_spec(SPORT, c, "A", plugin=PLUGIN), "A", 2)
    ref.act_every = 2
    layer = SPORT.action_layer("low")
    prev, rejected, plans = None, 0, 0
    while m.k < m.w.gun_k + 150 and not m.w.stopped:
        obs = m.observe("A")
        if prev is not None and m.k % 2 == 0:
            view = {"state": {"step": m.k - 1, "world": "running", **prev}, "observation": {}}
            body = ref.act(view)
            if body is not None:
                plans += 1
                rejected += "rejected" in (m.apply("A", layer.parse("A", body, m, {})) or {})
        prev = obs
        m.step()
    st = status(m)
    assert plans >= 70 and rejected == 0, (plans, rejected)
    assert st["status"] == "running" and st["progress"] > 0.5, st


def test_reference_projects_a_late_frame_with_the_torso_of_its_step():
    """With the declared camera latency ([observation] latency_steps) the service delivers a frame taken at step c some
    steps later, with the state of the delivery step: the Reference over HTTP projects the lane lines with the torso
    orientation it saw at step c (frame_torso), else with the newest; the camera is asked off the plan loop
    (CameraFeed), so a held observation never delays a plan."""
    import builtin_players as BP
    from core import local
    c = cfg("100m", seed=1)
    ref = BP.Reference(local.seat_spec(SPORT, c, "A", plugin=PLUGIN), "A", 1)
    for k in (10, 11, 12, 13):
        ref.remember({"step": k, "robot": {"imu_torso": {"quat_wxyz": [1.0, 0.0, 0.0, 0.01 * k]}}})
    now = [1.0, 0.0, 0.0, 0.13]
    assert ref.frame_torso({"observation": {"frames": [{"step": 10}]}}, now) == [1.0, 0.0, 0.0, 0.1]
    assert ref.frame_torso({"observation": {"frames": [{"step": 9}]}}, now) == now
    assert ref.frame_torso({"observation": {}}, now) == now
    calls = []

    class Slow:
        def call(self, what, body):
            calls.append(what)
            return {"now": {"step": 1}}
    cam = BP.CameraFeed(Slow())
    assert cam.poll() is None
    cam.ask()
    cam.thread.join()
    assert cam.poll() == {"now": {"step": 1}} and cam.poll() is None and calls == ["observe"]


def test_reference_meetings_end_without_running_to_the_time_limit():
    """The built-in Reference's in-process meetings (the generic tests play every format at both levels) end when its
    races do: at the 110 m hurdles' high level (no hurdle skill, not offered) its placeholder's withdraw is accepted, so
    each race ends 1 s after the gun (it ran every race to the 150 s limit when the withdraw was refused). Alone it
    runs all three attempts (the mean counts, athletics-9); without a finish it scores its mean distance / 150 s
    (athletics-12)."""
    from core import local
    c = cfg("110mh", level="high")
    r = local.play(SPORT, c, local.make_players(SPORT, c, {"A": "reference"}, plugin=PLUGIN), render=False,
                   plugin=PLUGIN)
    # no finish: the mean distance covered / 150 s (athletics-12), well below the floor of a finisher
    assert r["finished"] and r["k"] < 6 * 600 and r["scores"]["A"] < 0.05, (r["k"], r["scores"])



def test_termination_bounds_cover_a_meeting_run_to_the_time_limits():
    """sport.toml [termination] (the worst case behind every task's safety cap and agent time limit, tools/wallcap.py):
    a format's meeting holds max_units races; a race lasts at most the gun's latest call (SET_AT_S + the longest hold)
    + its time limit (+ the step that ends it), so max_unit_sim_s covers it and max_sim_s covers every race at that
    length. Played: a meeting nobody moves in (the idle seat: every race to its limit), its limits cut to 1 s so that it
    is short, holds that many races of at most that length."""
    term = P.DECL["termination"]
    for fmt, f in P.DECL["formats"].items():
        b = {**{k: v for k, v in term.items() if not isinstance(v, dict)}, **term[fmt]}
        rounds = len(P.rounds_of(f["seats"]))
        unit = T.SET_AT_S + T.GUN_HOLD_S[1] + T.EVENTS[P.event_of(fmt)]["limit_s"]
        assert b["max_units"] == rounds, (fmt, b, rounds)
        assert b["max_unit_sim_s"] >= unit + T.CONTROL_DT - 1e-9, (fmt, b, unit)
        assert b["max_sim_s"] >= rounds * b["max_unit_sim_s"] - 1e-9, (fmt, b)
    for fmt in ("100m", "100m-duel"):
        m = SPORT.build(cfg(fmt))
        m.w.ev = {**m.w.ev, "limit_s": 1.0}
        races, k0 = [], m.k
        while m.phase().state != "finished":
            if m.phase().state == "unit_over":
                races.append(m.k - k0)
                m.resume()
                k0 = m.k
            else:
                m.step()
        races.append(m.k - k0)
        assert len(races) == len(P.rounds_of(cfg(fmt).seats)), races
        assert max(races) * T.CONTROL_DT <= T.SET_AT_S + T.GUN_HOLD_S[1] + 1.0 + T.CONTROL_DT + 1e-9, races
        assert all(r["A"]["status"] == "dnf" for r in m.w.results), m.w.results


def practice_cfg(opponent, fmt="110mh", seed=0, scene=None, level="low"):
    return SPORT.practice_config(cfg(fmt, level=level), "A", opponent, seed, scene or {})


def test_practice_world_configs():
    """sport.toml [devworld]: opponent none = the event alone, practice_player / self = the event's duel; the world
    seed 1 000 000 + S (never a match seed); scene first: who runs in lane 4 in race 1; anything else refused."""
    c = practice_cfg("none", "100m", seed=3)
    assert (c.format, tuple(c.seats), c.seed) == ("100m", ("A",), 1_000_003), c
    assert SPORT.practice_seats(c, "A") == ("A",)
    for opp in ("practice_player", "self"):
        c = practice_cfg(opp)
        assert (c.format, tuple(c.seats), c.first, c.params["practice"]) == \
            ("110mh-duel", ("A", "B"), "A", {"opponent": opp, "seat": "A"}), c
    assert practice_cfg("practice_player", scene={"first": "opponent"}).first == "B"
    assert SPORT.practice_seats(practice_cfg("self"), "A") == ("A", "B")
    assert SPORT.practice_seats(practice_cfg("practice_player"), "A") == ("A",)
    assert practice_cfg("practice_player", "100m-duel").format == "100m-duel"
    for bad in (("reference", 0, {}), ("none", -1, {}), ("none", 10 ** 6, {}), ("none", 0, {"first": "you"}),
                ("self", 0, {"lane": 5}), ("self", 0, {"first": "me"})):
        try:
            SPORT.practice_config(cfg("110mh"), "A", *bad)
        except Refused:
            continue
        raise AssertionError(f"not refused: {bad}")


def test_practice_set_places_the_robot_and_fires_the_gun():
    """/set {x, gun: now}: the robot stands in its lane at x (the hurdles behind it passed), the gun fires at the next
    step and it is running, not false-started; x outside [-0.5, distance - 5] and unknown keys refused."""
    c = practice_cfg("none")
    m = SPORT.build(c)
    w = m.w
    run_to(m, 5)
    h3 = w.hurdles[w.runner("A").lane][2]["x"]
    assert SPORT.practice_set(m, "A", {"x": h3 - 5.0, "gun": "now"}) == {"ok": True}
    t = SPORT.practice_truth(m, "A")["robots"]["A"]
    assert abs(t["x_m"] - (h3 - 5.0)) < 0.05 and abs(t["lane_offset_m"]) < 0.05, t
    assert abs(t["next_hurdle_m"] - 5.0) < 0.05, t
    assert status(m)["cleared"] == 2
    run_to(m, m.k + 20)
    assert status(m)["status"] == "running" and w.k > w.gun_k, status(m)
    assert w.d.qpos[w.runner("A").rq + 2] > 0.6                   # standing
    for body in ({"x": -1.0}, {"x": 106.0}, {"x": float("nan")}, {"x": True}, {"lane": 3}, {"gun": "later"}):
        try:
            SPORT.practice_set(m, "A", body)
        except Refused:
            continue
        raise AssertionError(f"not refused: {body}")


def test_practice_player_runs_over_the_hurdles_in_the_next_lane():
    """The practice player (practice_player/runner.py: the reference's hurdle gait from its declared truth) in a
    practice world of the 110 m hurdles: it starts on the gun, clears hurdles in its lane with no refused act, and
    only its own seat's observation carries robot.practice_truth (the practising seat's never does)."""
    from core.local import Views
    from core.spec import load
    sys.path.insert(0, str(Path(PLUGIN).parent / "practice_player"))
    import runner
    c = practice_cfg("practice_player")
    m = SPORT.build(c)
    views = Views(SPORT, c, m, load(PLUGIN), False, PLUGIN)
    from core import local
    pp = runner.Runner(local.seat_spec(SPORT, c, "B", m=m, plugin=PLUGIN), "B", 0)
    layer, refused, acts = SPORT.action_layer("low"), 0, 0
    while m.k < m.w.gun_k + int(14.0 / T.CONTROL_DT) and m.phase().state == "playing":
        v = views.view("B", {"world": "running", "done": False, "step": m.k})
        assert "practice_truth" in v["state"]["robot"]
        if m.k % 50 == 0:
            assert "practice_truth" not in json.dumps(views.view("A", {"world": "running", "done": False,
                                                                       "step": m.k}))
        body = pp.act(v)
        if body is not None:
            try:
                m.apply("B", layer.parse("B", body, m, {}))
                acts += 1
            except Refused:
                refused += 1
        m.step()
    st = status(m, c.side_of("B"))
    assert refused == 0 and acts > 200, (refused, acts)
    assert st["status"] == "running" and st["cleared"] >= 2, st


def test_solo_without_a_finish_is_placed_by_the_distance_covered():
    """Proposal (2026-11-06): a meeting alone without any valid finish scores the mean distance covered over the
    race's time limit (a DQ keeps the progress up to the infringement, a false start and a race not run count 0), so
    every meeting with a finish scores more and meetings without one are still told apart."""
    m = SPORT.build(cfg())
    m.w.results = [{"A": {"status": "dnf", "time": None, "progress_m": 15.8, "reason": "down for 10 s"}},
                   {"A": {"status": "dq", "time": None, "progress_m": 18.6, "reason": "TR17.3.1: left lane 4"}},
                   {"A": {"status": "dq", "time": None, "progress_m": 0.3, "reason": "TR16.8: false start"}}]
    assert m.attempt_progress("A") == [15.8, 18.6, 0.3]          # a fouled attempt keeps its distance up to the foul
    assert m.scores() == {"A": round((15.8 + 18.6 + 0.3) / 3 / 120, 6)} and m.continuous_score() == m.scores()
    assert m.final_fields()["countback_progress_m"] == {"A": [18.6, 15.8, 0.3]}
    assert m.final_fields()["attempt_progress_m"] == {"A": [15.8, 18.6, 0.3]}
    m.w.results = m.w.results[:1]                 # races not run count 0
    assert m.attempt_progress("A") == [15.8, 0.0, 0.0]
    best_without = round(99.99 / 120, 6)          # the best a meeting without a finish can reach ...
    with_one = round(100 / ((119.99 + 240) / 3), 6)   # ... stays below the worst meeting with one finish
    assert best_without < 100 / 120 < with_one
    import plugin as P                            # ... and below the success line, which a single finish reaches
    assert best_without < P.DECL["formats"]["100m"]["success"]["score_at_least"] <= round(100 / ((119.9 + 240) / 3), 6)
    # a finish anywhere in the meeting: the mean time as before (the other attempts' distances do not count)
    m.w.results = [{"A": {"status": "finished", "time": 40.0, "progress_m": 100.0}},
                   {"A": {"status": "dq", "time": None, "progress_m": 60.0, "reason": "TR17.3.1: left lane 4"}},
                   {"A": {"status": "dnf", "time": None, "progress_m": 30.0, "reason": "down for 10 s"}}]
    assert m.scores() == {"A": round(100 / ((40 + 240) / 3), 6)}


def test_hurdles_without_a_finish_is_placed_by_the_distance_covered():
    """The same rule over the 110 m hurdles (time limit 150 s): the Opus runs of 11-04/05 (all at the floor 0.733 before
    athletics-12) are told apart by how far they got."""
    m = SPORT.build(cfg("110mh"))
    lim = T.EVENTS["110mh"]["limit_s"]
    runs = {"1 h": [1.1, 1.1, 15.8], "2 h": [1.8, 2.4, 3.0], "4 h": [18.6, 0.05, 15.1]}
    got = {}
    for k, ps in runs.items():
        m.w.results = [{"A": {"status": "dq" if k == "4 h" else "dnf", "time": None, "progress_m": p,
                              "reason": "TR17.3.1: left lane 4" if k == "4 h" else "down for 10 s"}} for p in ps]
        got[k] = m.scores()["A"]
        assert got[k] == round(sum(ps) / 3 / lim, 6)
    assert got["4 h"] > got["1 h"] > got["2 h"] > 0
    import plugin as P
    assert max(got.values()) < 110 / lim < P.DECL["formats"]["110mh"]["success"]["score_at_least"]
