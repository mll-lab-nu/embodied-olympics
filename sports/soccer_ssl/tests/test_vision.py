"""The main observation of Division A (soccer_ssl-3, 10-22): SSL-Vision's detections, the tracker, the game
controller's message - exactly the fields real SSL software receives, no ground truth beyond them, with the RC2021
realism of sim/vision.py (deviation S2). Run: python3 sports/soccer_ssl/tests/test_vision.py [name-filter ...]."""

from __future__ import annotations

import json
import math
import os
import sys

os.environ["SSL_TEST_DIVISION"] = "A"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for d in (ROOT, os.path.join(ROOT, "framework"), HERE):
    if d not in sys.path:
        sys.path.insert(0, d)
from _util import DIV, F, ball, place, run_all, running, sideline, world  # noqa: E402

import numpy as np  # noqa: E402

from sim import vision as VIS  # noqa: E402

DETECTION_KEYS = {"frame_number", "t_capture", "t_sent", "camera_id", "balls", "robots_yellow", "robots_blue"}
BALL_KEYS = {"confidence", "area", "x", "y", "pixel_x", "pixel_y"}
ROBOT_KEYS = {"confidence", "robot_id", "x", "y", "orientation", "pixel_x", "pixel_y", "height"}
OBS_KEYS = {"team", "frame", "vision", "tracked", "gc", "robots", "referee", "events"}
GC_KEYS = {"packet_timestamp", "stage", "stage_time_left", "command", "command_counter", "command_timestamp",
           "yellow", "blue", "designated_position", "blue_team_on_positive_half", "next_command",
           "current_action_time_remaining", "game_events", "match_type"}


def _plugin():
    import plugin as P  # noqa: PLC0415

    return P


def build(fmt="duel", seed=1, level=None, slowdown=None):
    P = _plugin()
    from core.sport import MatchConfig  # noqa: PLC0415

    f = P.DECL["formats"][fmt]
    cfg = MatchConfig(sport="soccer_ssl", format=fmt, seats=tuple(f["seats"]), seed=seed, first="A", level=level,
                      action_level="high", sides=f.get("sides"), slowdown=slowdown)
    return P.SPORT.build(cfg)


def vworld(seed=1):
    DIV.use("A")
    return world(seed=seed, ssl_vision=True)


def frames(w, steps):
    """run and return every captured frame's packets (kc, [packets])."""
    for _ in range(steps):
        w.step()
    return list(w.ssl_vision.frames)


# ------------------------------------------------------------------------------------------------ the fields
def test_observation_has_exactly_the_ssl_fields():
    """The main observation: the SSL-Vision wrapper packets, the tracker frame, the GC message, the own robots'
    feedback, the referee and events; nothing else (no images, no truth)."""
    m = build("duel")
    for _ in range(60):
        m.step()
    for seat in ("A", "B"):
        o = m.observe(seat)
        assert set(o) == OBS_KEYS, set(o)
        assert set(o["vision"]) == {"packets", "window_s", "latest_t_capture"}
        assert m.cameras(seat) == []
        assert o["vision"]["packets"]
        for p in o["vision"]["packets"]:
            assert set(p) == {"detection"}
            d = p["detection"]
            assert set(d) == DETECTION_KEYS, set(d)
            assert 0 <= d["camera_id"] < 4
            for b in d["balls"]:
                assert set(b) == BALL_KEYS, set(b)
            for r in d["robots_blue"] + d["robots_yellow"]:
                assert set(r) == ROBOT_KEYS, set(r)
        tf = o["tracked"]["tracked_frame"]
        assert set(tf) == {"frame_number", "timestamp", "balls", "robots"}
        for b in tf["balls"]:
            assert set(b) == {"pos", "vel", "visibility"}
        for r in tf["robots"]:
            assert set(r) == {"robot_id", "pos", "orientation", "vel", "vel_angular", "visibility"}
        assert set(o["gc"]) == GC_KEYS, set(o["gc"])
        own = o["robots"]
        assert len(own) == 11 and all(k.isdigit() for k in own)


def test_no_ground_truth_beyond_the_detections():
    """Nothing in the observation equals the truth: every robot coordinate is a noisy detection (no exact pose of an
    opponent anywhere), and the keys of the world's truth (qpos, the ball's velocity, the opponents' state) are absent."""
    m = build("duel", seed=3)
    for _ in range(100):
        m.step()
    o = m.observe("A")
    import json  # noqa: PLC0415

    text = json.dumps(o)
    for bad in ('"qpos"', '"truth"', '"them_robots"', '"opponent_robots"', '"vel_ball"', '"render_state"'):
        assert bad not in text, bad
    truth = {(rid[0], rid[1]): m.w.robot_pose(rid)[0] for rid in m.w.ids}
    errs = []
    for p in o["vision"]["packets"]:
        d = p["detection"]
        for team, key in (("blue", "robots_blue"), ("yellow", "robots_yellow")):
            for r in d[key]:
                x, y, _ = truth[(team, r["robot_id"])]
                errs.append(math.hypot(r["x"] / 1000 - x, r["y"] / 1000 - y))
    assert errs and min(errs) > 0.0  # noisy, never the exact pose
    assert max(errs) < 0.05          # the robots stand still: noise only (and 40 ms of creeping)


def test_rate_latency_and_frame_numbers():
    """66.7 Hz on average (a frame every 15 ms on the 10 ms steps), t_sent = t_capture + 10 ms, every camera sends
    every frame with consecutive frame numbers, delivery 40 ms after capture."""
    w = vworld()
    fr = frames(w, 600)
    caps = [kc for kc, _ in fr if kc > 0]
    hz = (len(caps) - 1) / ((caps[-1] - caps[0]) * 0.01)
    assert 64.0 < hz < 69.0, hz
    gaps = {b - a for a, b in zip(caps, caps[1:])}
    assert gaps <= {1, 2}, gaps
    for kc, pk in fr:
        assert len(pk) == 4
        for i, p in enumerate(pk):
            d = p["detection"]
            assert d["camera_id"] == i and abs(d["t_sent"] - d["t_capture"] - VIS.PROCESSING_S) < 1e-6
    nums = [pk[0]["detection"]["frame_number"] for _, pk in fr]
    assert nums == list(range(nums[0], nums[0] + len(nums)))
    V = w.ssl_vision
    got = V.packets(w.k, 10)
    assert all(p["detection"]["t_capture"] <= (w.k - VIS.DELAY_STEPS) * 0.01 + 1e-9 for p in got)


def test_noise_matches_rc2021():
    """Position noise 1.3 mm (robots) and 1.0 mm (ball), orientation 0.01 rad (RC2021), unbiased."""
    w = vworld(seed=5)
    sideline(w, keep=(("blue", 1),))
    place(w, ("blue", 1), 1.0, 1.0, 0.3)
    ball(w, -2.0, -1.5)
    running(w)
    fr = frames(w, 1500)
    rx, ry, rp, bx, by = [], [], [], [], []
    for _, pk in fr[5:]:
        for p in pk:
            d = p["detection"]
            for r in d["robots_blue"]:
                rx.append(r["x"] / 1000 - 1.0)
                ry.append(r["y"] / 1000 - 1.0)
                rp.append(r["orientation"] - 0.3)
            for b in d["balls"]:
                if math.hypot(b["x"] / 1000 + 2.0, b["y"] / 1000 + 1.5) < 0.05:
                    bx.append(b["x"] / 1000 + 2.0)
                    by.append(b["y"] / 1000 + 1.5)
    assert abs(np.std(rx) - 0.0013) < 0.0002 and abs(np.mean(rx)) < 0.0002, (np.std(rx), np.mean(rx))
    assert abs(np.std(rp) - 0.01) < 0.0015
    assert abs(np.std(bx) - 0.0010) < 0.0002 and abs(np.mean(by)) < 0.0002, (np.std(bx), np.mean(by))


def test_missed_and_false_ball_detections():
    """5 % of a camera's ball detections are missed (RC2021 missing_ball_detections); robots are never missed
    (missing_robot_detections 0); a robot's dribbler shows a false ball about 0.02 times per second."""
    w = vworld(seed=7)
    ball(w, 0.4, 0.3)
    running(w)
    fr = frames(w, 3000)
    seen = tot = 0
    false_balls = 0
    for _, pk in fr[5:]:
        for p in pk:
            d = p["detection"]
            if w.ssl_vision._sees(d["camera_id"], 0.4, 0.3):
                tot += 1
                near = [b for b in d["balls"] if math.hypot(b["x"] / 1000 - 0.4, b["y"] / 1000 - 0.3) < 0.03]
                seen += bool(near)
            false_balls += sum(1 for b in d["balls"] if math.hypot(b["x"] / 1000 - 0.4, b["y"] / 1000 - 0.3) > 0.1)
            assert len(d["robots_blue"]) + len(d["robots_yellow"]) > 0
    miss = 1 - seen / tot
    assert 0.03 < miss < 0.07, miss
    secs = (len(fr) - 5) * VIS.FRAME_DT
    rate = false_balls / secs / 22 / 4  # per robot and camera that sees it (an upper bound: some robots in 2 cams)
    assert false_balls > 0 and rate < 0.05, (false_balls, rate)


def test_camera_coverage_overlap():
    """Each camera reports what lies in its quadrant plus the RC2021 overlap (Manhattan distance within 2 m of the
    nearest camera's): a robot at a quadrant centre is seen by its own camera, one on the centre lines by several,
    one deep in a corner only by its own."""
    w = vworld()
    sideline(w, keep=(("blue", 1), ("blue", 2), ("blue", 3)))
    cams = w.ssl_vision.cam_xyz
    place(w, ("blue", 1), cams[0][0], cams[0][1])
    place(w, ("blue", 2), 0.0, 0.0)
    place(w, ("blue", 3), F.HALF_L - 0.2, -(F.HALF_W - 0.2))
    running(w)
    fr = frames(w, 20)
    _, pk = fr[-1]
    seen = {n: [p["detection"]["camera_id"] for p in pk if any(r["robot_id"] == n for r in p["detection"]["robots_blue"])]
            for n in (1, 2, 3)}
    assert 0 in seen[1]
    assert len(seen[2]) == 4
    corner = min(range(4), key=lambda i: abs(cams[i][0] - (F.HALF_L - 0.2)) + abs(cams[i][1] + F.HALF_W - 0.2))
    assert seen[3] == [corner], seen[3]


def test_occlusion_and_chip_projection():
    """A ball right behind a robot as a camera sees it is not detected by that camera (enable_invisible_ball); a ball
    in the air is reported where the camera ray through it meets the carpet (displaced away from the camera)."""
    w = vworld(seed=2)
    sideline(w, keep=(("blue", 4),))
    V = w.ssl_vision
    cx, cy, _ = V.cam_xyz[3]
    # the robot between the camera and the ball, the ball touching it on the far side
    ux, uy = (2.0 - cx), (-1.0 - cy)
    n = math.hypot(ux, uy)
    ux, uy = ux / n, uy / n
    place(w, ("blue", 4), 2.0, -1.0)
    ball(w, 2.0 + ux * 0.115, -1.0 + uy * 0.115)
    running(w)
    rob = [("blue", 4, 2.0, -1.0, 0.0)]
    assert V._visibility(3, (2.0 + ux * 0.115, -1.0 + uy * 0.115, F.BALL_R), rob) < V.R["ball_visibility_threshold"]
    assert V._visibility(3, (2.0 - ux * 0.3, -1.0 - uy * 0.3, F.BALL_R), rob) == 1.0
    # a chip: 1 m up over (3, -2): the camera at (cx, cy, 4) reports it farther out
    V2 = VIS.Vision(np.random.default_rng(0), realism={"stddev_ball_p": 0.0, "missing_ball_detections": 0.0,
                                                       "dribbler_ball_detections": 0.0})
    pk = V2._frame(3, 0.0, [], (3.0, -2.0, 1.0 + F.BALL_R))
    b = pk["detection"]["balls"][0]
    k = 4.0 / (4.0 - 1.0)
    assert abs(b["x"] / 1000 - (cx + (3.0 - cx) * k)) < 1e-3 and abs(b["y"] / 1000 - (cy + (-2.0 - cy) * k)) < 1e-3


def test_tracker_follows_a_rolling_ball():
    """The tracker's ball follows a rolling ball within a few centimetres and estimates its velocity."""
    w = vworld(seed=4)
    sideline(w)
    ball(w, -3.0, 0.0, vel=(2.0, 0.5, 0.0))
    running(w)
    for _ in range(60):
        w.step()
    tf = w.ssl_vision.tracked(w.k)
    b = tf["balls"][0]
    k_seen = int(round(tf["timestamp"] / 0.01))
    assert k_seen <= w.k - VIS.DELAY_STEPS
    v = w.ball.vel
    assert abs(b["vel"]["x"] - float(v[0])) < 0.4 and abs(b["vel"]["y"] - float(v[1])) < 0.3, (b, v)


def test_deterministic_and_physics_independent():
    """The same seed gives the same packets; the vision never changes the physics (state digest with and without)."""
    a, b, c = vworld(seed=9), vworld(seed=9), world(seed=9)
    for _ in range(200):
        a.step()
        b.step()
        c.step()
    assert a.ssl_vision.packets(a.k, 50) == b.ssl_vision.packets(b.k, 50)
    assert np.array_equal(a.data.qpos, c.data.qpos) and np.array_equal(a.data.qvel, c.data.qvel)


def test_gc_message_follows_the_referee():
    """The GC's Referee message: the kick-off sequence PREPARE_KICKOFF_BLUE -> NORMAL_START, the counter increments,
    blue_team_on_positive_half flips at half time, the designated position in millimetres."""
    m = build("duel")
    o0 = m.observe("A")["gc"]
    assert o0["command"] == "PREPARE_KICKOFF_BLUE" and o0["stage"] == "NORMAL_FIRST_HALF"
    assert o0["blue_team_on_positive_half"] is False
    for _ in range(400):
        m.step()
    o1 = m.observe("A")["gc"]
    assert o1["command_counter"] > o0["command_counter"]
    assert o1["command"] in ("NORMAL_START", "STOP", "FORCE_START", "DIRECT_FREE_BLUE", "DIRECT_FREE_YELLOW") or \
        o1["command"].startswith("BALL_PLACEMENT")
    m.w.referee.stop(("FREE_KICK", "blue"), (1.25, -0.5))
    m.step()
    assert m.observe("A")["gc"]["designated_position"] == {"x": 1250.0, "y": -500.0}


def _gc(m):
    """the GC message as a seat gets it now (GCState.update runs after each world step; the tests that set the
    referee's state by hand run it themselves)."""
    m.gc.update(m.w)
    return m.observe("A")["gc"]


def test_gc_next_command_is_cleared_once_running_and_shootout_names_the_penalty():
    """soccer_ssl-19, ssl-game-controller v3.20.2 statemachine/change_command.go:57-59 (NextCommand = nil once a running
    command is issued) and :65-72 (in the shoot-out every STOP sets NextCommand = PENALTY for the next team).
    Regression: a regulation free kick's DIRECT_FREE_<team> stayed in every message through the shoot-out, and Sumatra
    (GameState.isNextStandardSituationForThem) took the ball for the other team's and never took its kicks."""
    m = build("duel")
    R = m.w.referee
    R.stop(("FREE_KICK", "blue"), (0.0, 0.0))
    m.step()
    assert _gc(m)["next_command"] == "DIRECT_FREE_BLUE"                 # pending during the stop: sent
    R.force("FREE_KICK", "blue")
    assert _gc(m)["command"] == "DIRECT_FREE_BLUE"
    assert _gc(m)["next_command"] is None                               # a running command: cleared
    R.force("RUNNING")
    m.step()
    assert _gc(m)["next_command"] is None                               # stays cleared while the game runs
    R.stage, R.half = "SECOND_HALF", 2
    R._start_shootout()
    seen = []
    for _ in range(4):
        team = R.penalty["team"]
        g = _gc(m)
        assert g["stage"] == "PENALTY_SHOOTOUT" and g["command"] == f"PREPARE_PENALTY_{team.upper()}", g["command"]
        assert g["next_command"] == f"PREPARE_PENALTY_{team.upper()}", g["next_command"]   # the next penalty
        seen.append(g["next_command"])
        R._start_penalty(*m.w.ball.pos[:2])
        g = _gc(m)
        assert g["command"] == "NORMAL_START" and g["next_command"] is None, (g["command"], g["next_command"])
        seen.append(g["next_command"])
        R._shootout_record(team, False)
        if R.stage != "SHOOTOUT":
            break
    assert {s for s in seen if s} == {"PREPARE_PENALTY_BLUE", "PREPARE_PENALTY_YELLOW"}, seen
    assert not any(str(x).startswith("DIRECT_FREE") for x in seen), seen


def test_gc_action_time_remaining_is_the_game_controllers():
    """soccer_ssl-19, current_action_time_remaining as ssl-game-controller v3.20.2 sends it (statemachine/
    change_command.go:89-100 currentActionTimeRemainingForCommand; engine/process_tick.go:25-32, 89-95 the countdown
    while the command is a running one or BALL_PLACEMENT; config/config.go defaults PrepareTimeout 10 s,
    FreeKickTimeout A 5 s, BallPlacementTime 30 s): PREPARE_ commands 10 s standing still; a free kick 5 s counting
    down, below 0 once the game runs on under it; a kick-off's and a penalty's NORMAL_START 10 s counting down; STOP 0;
    FORCE_START 0 counting down; a placement its time left. Up to soccer_ssl-18 it was 0 except in placement, so
    Sumatra's penalty taker (OneOnOneShooterRole.timeAlmostUp: < 2 s) shot at once and its free kicks were never
    delayed (DelayFreeKickCalc)."""
    m = build("duel")
    R = m.w.referee
    s = lambda g: g["current_action_time_remaining"] / 1e6  # noqa: E731
    g = _gc(m)
    assert g["command"] == "PREPARE_KICKOFF_BLUE" and s(g) == 10.0, (g["command"], s(g))   # the first kick-off
    for _ in range(50):
        m.step()
    g = _gc(m)
    if g["command"].startswith("PREPARE_"):
        assert s(g) == 10.0, s(g)                                        # PREPARE_ does not count down
    R.stop(("FREE_KICK", "blue"), (0.0, 0.0))
    m.step()
    g = _gc(m)
    assert g["command"] == "STOP" and s(g) == 0.0, (g["command"], s(g))
    R.force("FREE_KICK", "blue", ball=(1.0, 1.0))
    g = _gc(m)
    assert g["command"] == "DIRECT_FREE_BLUE" and 4.9 < s(g) <= 5.0, (g["command"], s(g))
    for _ in range(100):
        m.step()
    g = _gc(m)
    assert 3.85 < s(g) < 4.05, s(g)                                      # 1 s later, unless the ball was played
    R._begin_running(hold_until=R.restart_t0 + 5.0)                     # the kick taken: the game runs on, DIRECT stays
    for _ in range(500):
        m.step()
    g = _gc(m)
    if g["command"] == "DIRECT_FREE_BLUE":
        assert -1.2 < s(g) < -0.8, s(g)                                  # past 0: the GC keeps counting
    R.stop(("FORCE_START", None), (0.0, 0.0))
    m.step()
    R.force("RUNNING")
    g = _gc(m)
    assert g["command"] == "FORCE_START" and -0.05 < s(g) <= 0.0, (g["command"], s(g))
    for _ in range(100):
        m.step()
    g = _gc(m)
    if g["command"] == "FORCE_START":
        assert -1.1 < s(g) < -0.9, s(g)
    R.force("KICKOFF", "yellow", ball=(0.0, 0.0))
    g = _gc(m)
    assert g["command"] == "NORMAL_START" and 9.9 < s(g) <= 10.0, (g["command"], s(g))
    R.force("PREPARE_PENALTY", "blue")
    R.penalty = dict(team="blue")
    g = _gc(m)
    assert g["command"] == "PREPARE_PENALTY_BLUE" and s(g) == 10.0, (g["command"], s(g))
    R._start_penalty(*m.w.ball.pos[:2])
    g = _gc(m)
    assert g["command"] == "NORMAL_START" and 9.9 < s(g) <= 10.0, (g["command"], s(g))
    for _ in range(100):
        m.step()
    g = _gc(m)
    if R.state == "PENALTY":
        assert 8.85 < s(g) < 9.05, s(g)                                  # the taker's 10 s, counted down


def test_gc_game_events_are_the_game_controllers():
    """soccer_ssl-19: gc.game_events as ssl-game-controller v3.20.2 sends them (proto/state/ssl_gc_game_event.proto
    GameEvent: type, created_timestamp in microseconds, the event's own message with by_team / by_bot / location),
    the events since the last running command (statemachine/change_command.go:53-55: a running command resets them);
    referee events that are no GC game event (BALL_IN_PLAY, the multiple-defenders warning) are not sent. Up to
    soccer_ssl-18 it was the types of the newest five referee events, and the Sumatra bridge dropped them, so Sumatra
    (BestGoalKickRaterCalc.waitTimeToNextValidGoal) never knew of its own non-stopping fouls."""
    m = build("duel")
    R = m.w.referee
    R.force("RUNNING")
    m.step()
    R.nonstop("BOT_KICKED_BALL_TOO_FAST", "yellow", ("yellow", 3))
    t_foul = R.t
    R.event("MULTIPLE_DEFENDERS_WARNING", "blue", ("blue", 2))
    m.step()
    ev = _gc(m)["game_events"]
    assert all(isinstance(e, dict) for e in ev), ev
    kick = [e for e in ev if e["type"] == "BOT_KICKED_BALL_TOO_FAST"]
    assert len(kick) == 1 and kick[0]["bot_kicked_ball_too_fast"]["by_team"] == "YELLOW", ev
    assert kick[0]["bot_kicked_ball_too_fast"]["by_bot"] == 3
    assert kick[0]["created_timestamp"] == int(round(t_foul * 1e6))      # the clock of packet_timestamp
    assert not [e for e in ev if e["type"] in ("MULTIPLE_DEFENDERS_WARNING", "BALL_IN_PLAY")], ev
    R.stop(("FORCE_START", None), (0.0, 0.0))
    m.step()
    assert [e["type"] for e in _gc(m)["game_events"]].count("BOT_KICKED_BALL_TOO_FAST") == 1   # kept in the stop
    R.force("RUNNING")
    assert _gc(m)["game_events"] == []                                   # FORCE_START, a running command: cleared


def test_gc_messages_match_the_real_game_controller():
    """soccer_ssl-19: our GC message against the real ssl-game-controller v3.20.2 (its binary in CI mode, driven through
    the same sequence; tests/data/gc_v3_20_2_reference.json): for each moment the command, next_command,
    current_action_time_remaining (within 0.06 s), designated_position (absent in open play; the value where both
    sides set the same point), the game events' types and the team info's timeouts are the real GC's. (The reference's
    first PREPARE_KICKOFF names its configured first team next, here the kicking team: the GC's initial NextCommand.)"""
    ref = json.load(open(os.path.join(HERE, "data", "gc_v3_20_2_reference.json")))["messages"]
    want = {r["case"]: r for r in ref}
    m = build("duel")
    R = m.w.referee
    s = lambda g: g["current_action_time_remaining"] / 1e6  # noqa: E731

    def same(case, g, dp_value=True, next_prefix=False):
        r = want[case]
        assert g["command"] == r["command"], (case, g["command"], r["command"])
        if next_prefix:
            assert str(g["next_command"]).rsplit("_", 1)[0] == str(r["next_command"]).rsplit("_", 1)[0], (case, g)
        else:
            assert g["next_command"] == r["next_command"], (case, g["next_command"], r["next_command"])
        assert abs(s(g) - r["current_action_time_remaining_s"]) <= 0.06, (case, s(g), r)
        assert (g["designated_position"] is None) == (r["designated_position"] is None), (case, g["designated_position"])
        if dp_value and r["designated_position"] is not None:
            assert g["designated_position"] == r["designated_position"], (case, g["designated_position"])
        assert [e["type"] for e in g["game_events"]] == r["game_events"], (case, g["game_events"], r["game_events"])
        for t in ("yellow", "blue"):
            assert g[t]["timeouts"] == r["timeouts"] and g[t]["timeout_time"] == r["timeout_time"], (case, g[t])

    def steps(n):
        for _ in range(n):
            m.step()

    same("A_prepare_kickoff", _gc(m), next_prefix=True)
    R.force("KICKOFF", "blue", ball=(0.0, 0.0))
    same("B_kickoff_start", _gc(m))
    steps(100)
    same("B_kickoff_1s", _gc(m))
    R.event("BALL_LEFT_FIELD_TOUCH_LINE", "yellow", ("yellow", 1), location=[2.0, 4.5])
    R.stop(("FREE_KICK", "blue"), (2.0, 4.3))
    m.step()
    same("C_stop_ball_left", _gc(m))
    for _ in range(300):
        m.step()
        if R.state == "BALL_PLACEMENT":
            break
    assert R.state == "BALL_PLACEMENT" and R.placement_team == "blue", R.state
    same("D_placement", _gc(m))
    steps(100)
    same("D_placement_1s", _gc(m))
    R.force("FREE_KICK", "blue", ball=(2.5, -3.9))                   # clear of every robot (no defender too close)
    same("E_free_kick", _gc(m))
    steps(100)
    same("E_free_kick_1s", _gc(m))
    R._begin_running(hold_until=R.restart_t0 + 5.0)
    steps(500)
    same("E_free_kick_6s", _gc(m))
    R.stop(("PENALTY", "blue"), (-2.0, 0.0))
    R.event("DEFENDER_IN_DEFENSE_AREA", "yellow", ("yellow", 2), location=[5.5, 0.0])
    m.step()
    R.set_state("PREPARE_PENALTY", "blue")
    R.penalty = dict(team="blue")
    same("F_prepare_penalty", _gc(m), dp_value=False)                 # (the mark of the GC's field and ours differ)
    R._start_penalty(*m.w.ball.pos[:2])
    same("F_penalty_start", _gc(m))
    steps(100)
    if R.state == "PENALTY":
        same("F_penalty_1s", _gc(m))
    R.stop(("FORCE_START", None), (0.0, 0.0))
    m.step()
    R.force("RUNNING")
    same("G_force_start", _gc(m))
    steps(100)
    same("G_force_start_1s", _gc(m))


def test_scripted_levels_see_ssl_vision_as_peers():
    """S20: in the main formats the scripted level gets what a player of its team gets: its own robots (radio feedback; S14: no pose), the
    referee and SSL-Vision's packets from its own noise stream (one per level) - no ball, no opponent truth."""
    m = build("match", level=2)
    for _ in range(60):
        m.step()
    ov = m.opponent_view()
    assert set(ov) == {"t", "step", "team", "sign", "us", "referee", "vision", "own_state"}, set(ov)   # S14: "vision"
    assert ov["own_state"] == "vision" and not any("pose" in u for u in ov["us"].values())
    assert ov["team"] == "yellow" and ov["vision"] and "ball" not in ov and "them" not in ov
    for p in ov["vision"]:
        assert set(p["detection"]) == DETECTION_KEYS
    mine = m.observe("A")["vision"]["packets"]
    assert [p["detection"]["frame_number"] for p in mine] == [p["detection"]["frame_number"] for p in ov["vision"]]
    assert mine != ov["vision"]  # the same frames, another noise stream
    m3 = build("match", level=3)
    for _ in range(60):
        m3.step()
    assert m3.opponent_view()["vision"] != ov  # each level its own stream
    assert all("ball_in_beam" in r for r in ov["us"].values())


def test_vision_process_draws_the_same_packets():
    """SSL-Vision drawn in a process of its own (sim/vision.py VisionProc, the real-time worlds) gives
    the packets drawn here, bit for bit (both teams moving, the ball rolling); a process that dies mid-match is
    replaced by drawing here from the last state it returned, and the packets stay the same."""
    import copy  # noqa: PLC0415

    a = vworld()
    p = VIS.VisionProc()
    b = world(seed=1, ssl_vision=True, vision_proc=p)
    for w in (a, b):
        for i, rid in enumerate(w.ids[::3]):
            w.rigs[rid].set_base_target(-3.0 + 0.5 * i, 1.0 - 0.3 * i, 0.4 * i)
        w.ball.place(0.3, 0.2, vel=(1.5, -0.4, 0.0))
    for k in range(400):
        a.step()
        b.step()
        if k == 250:
            p.p.kill()                                   # the process dies: the rest is drawn here
        assert a.ssl_vision.packets(a.k, 1) == b.ssl_vision.packets(b.k, 1), k
        assert a.ssl_vision.tracked(a.k) == b.ssl_vision.tracked(b.k), k
    assert p.dead and p.drawn_here > 0
    c = copy.deepcopy(b.ssl_vision)                      # a copy (core/diagnose.py fork) draws on its own
    assert c.proc is None and list(c.frames) == list(b.ssl_vision.frames)


def test_observation_built_once_per_step_in_real_time():
    """In a real-time world (cfg.slowdown) the observation is built once per seat and world state (a 100 Hz
    program's observe and its act's reply `now`): the same as a fresh build, rebuilt after a command or a step; the
    world with the scripted team draws its two SSL-Vision streams in their own process"""
    m = build("match", level=2, slowdown=1.0)
    assert m.vproc is not None and m._obs_cache is not None
    for _ in range(40):
        m.step()
    o1, o2 = m.observe("A"), m.observe("A")
    assert o1 == o2 == m.observe_vision("A") and o1 is not o2
    m.execute("blue", {"type": "move", "entity": "3", "x": 1.0, "y": -1.0, "theta": 0.5})
    o3 = m.observe("A")
    assert o3 == m.observe_vision("A") and o3["robots"]["3"] != o1["robots"]["3"]
    m.step()
    o4 = m.observe("A")
    assert o4 == m.observe_vision("A") and (o4["vision"] != o3["vision"] or o4["robots"] != o3["robots"])
    assert len(m.vproc.streams) == 2 and not m.vproc.dead


if __name__ == "__main__":
    sys.exit(1 if run_all(globals()) else 0)
