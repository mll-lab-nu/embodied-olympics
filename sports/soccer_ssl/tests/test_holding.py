"""No indefinite possession (soccer_ssl-9, review-notes/screening/ssl_holding_1028_zh.md): the dribbler covers at
most 20 % of a held ball seen from above (rulebook §3.2.4) and SSL-Vision sees the held ball unless the camera looks
across a robot (sim/vision.py: the ER-Force ray test on the robots' real solid); every robot keeps 0.5 m from the ball
in a stop (§5.1.1: robots still too close when the stop ends are moved away and their team counts a foul, S1); the
same team holding the ball at two no-progress stops in a row gives the other team a free kick (S21); a seat program
that holds the ball and spins is stopped, moved away and loses the ball (exploit E15); the scripted team plays a ball
it holds (builtin_players HOLD_RELEASE_S) and does not stop the game at the second-half kick-off of the 10-27 matches.

Run: python3 sports/soccer_ssl/tests/test_holding.py [name-filter ...]   (in the sport's image: mujoco, numpy)"""

from __future__ import annotations

import math
import os
import sys

os.environ["SSL_TEST_DIVISION"] = "A"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import DIV, F, ball, events, place, run_all, sideline, world  # noqa: E402

import numpy as np  # noqa: E402

from sim import referee as R  # noqa: E402

B1, B2, Y1, Y2 = ("blue", 1), ("blue", 2), ("yellow", 1), ("yellow", 2)


def setup():
    DIV.use("A")


def local(w, rid, p):
    """p (world x, y) in robot rid's frame."""
    (x, y, yaw), _ = w.robot_pose(rid)
    dx, dy = p[0] - x, p[1] - y
    return dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)


def hull_cover(w, rid, p, n=21):
    """the fraction of the ball's top view (centre p, world) inside robot rid's convex hull seen from above (the
    outline: a circle cut by the front chord; rulebook 3.2.4)."""
    G = w.body.load_decl()["geometry"]
    bx, by = local(w, rid, p)
    g = np.linspace(-F.BALL_R, F.BALL_R, n)
    X, Y = np.meshgrid(g, g)
    disc = X * X + Y * Y <= F.BALL_R ** 2
    px, py = bx + X[disc], by + Y[disc]
    inside = (px * px + py * py <= G["radius"] ** 2) & (px <= G["front"])
    return float(inside.mean())


def hold(w, rid, x, y, yaw, settle=1.0):
    """robot rid at (x, y, yaw) with the ball resting at its dribbler, the dribbler on, play running."""
    place(w, rid, x, y, yaw)
    ball(w, x + 0.088 * math.cos(yaw), y + 0.088 * math.sin(yaw))   # against the bar, in the break beam
    w.referee.force("RUNNING", ball=w.ball.pos)
    w.apply(rid[0], rid[1], "dribble", dict(rpm=3000))
    for _ in range(int(settle / 0.01)):
        w.step()


def spin(w, rid, omega, seconds, policy=None):
    """the robot turns on the spot at omega (rad/s, its velocity mode), the dribbler on; policy(w) each step."""
    out = []
    for k in range(int(round(seconds / 0.01))):
        if k % 5 == 0:
            w.apply(rid[0], rid[1], "vel", dict(vx=0.0, vy=0.0, omega=omega, hold_s=0.1))
        if policy is not None:
            policy(w)
        w.step()
        out.append(local(w, rid, w.ball.pos[:2]))
    return out


# ------------------------------------------------------------------------------------------------ the robot
def test_held_ball_covered_at_most_20_percent():
    """§3.2.4: at least 80 % of the ball seen from above lies outside the robot's convex hull (the outline cut by the
    front chord), while the robot holds it, turns with it and drives with it."""
    setup()
    w = world(seed=3)
    sideline(w, keep=(B1,))
    hold(w, B1, 0.0, 0.0, 0.0)
    front = w.body.load_decl()["geometry"]["front"]
    covs = []
    track = spin(w, B1, 4.0, 2.0)
    for k in range(150):
        if k % 5 == 0:
            w.apply("blue", 1, "vel", dict(vx=1.0, vy=0.0, omega=0.0, hold_s=0.1))
        w.step()
        track.append(local(w, B1, w.ball.pos[:2]))
    for bx, by in track:
        assert abs(by) < 0.045, (bx, by)                     # in the dribbler opening
        covs.append(w.body.coverage(bx - front))
    assert abs(hull_cover(w, B1, w.ball.pos[:2]) - w.body.coverage(local(w, B1, w.ball.pos[:2])[0] - front)) < 0.02
    held = math.hypot(*local(w, B1, w.ball.pos[:2]))
    assert held < 0.11, held                                   # still at the dribbler
    assert max(covs) <= 0.20, max(covs)
    assert min(bx for bx, _ in track) > front, track[:5]       # the ball's centre always ahead of the front chord


def test_held_ball_is_seen_by_ssl_vision():
    """A ball held at a robot's dribbler is detected by the cameras in front of the robot (the ray test on the
    robot's real solid; before soccer_ssl-9 every robot was a full 0.09 m cylinder and a held ball was hidden from all
    four cameras); seen from behind across its holder it is hidden, and another robot between a camera and the ball
    still hides it from that camera."""
    setup()
    w = world(seed=4, ssl_vision=True)
    sideline(w, keep=(B1, Y1))
    place(w, Y1, 3.0, 3.0)
    V = w.ssl_vision
    seen_any = 0
    for deg in range(0, 360, 45):
        yaw = math.radians(deg)
        hold(w, B1, 0.0, 0.0, yaw, settle=0.6)
        (x, y, yaw_now), _ = w.robot_pose(B1)
        b = tuple(float(v) for v in w.ball.pos[:3])
        rob = [("blue", 1, x, y, yaw_now), ("yellow", 1, 3.0, 3.0, 0.0)]
        vis = {i: V._visibility(i, b, rob) for i in range(4) if V._sees(i, b[0], b[1])}
        assert len(vis) == 4, vis                                # the centre spot: all four cameras
        front = [i for i in vis if math.cos(math.atan2(V.cam_xyz[i][1] - y, V.cam_xyz[i][0] - x) - yaw_now) > 0.3]
        behind = [i for i in vis if math.cos(math.atan2(V.cam_xyz[i][1] - y, V.cam_xyz[i][0] - x) - yaw_now) < -0.3]
        assert front and all(vis[i] >= 0.95 for i in front), (deg, vis)
        assert all(vis[i] < V.R["ball_visibility_threshold"] for i in behind), (deg, vis)
        seen_any += 1
        # the delivered detections: the ball within 2 cm of where it is
        frames = list(V.frames)[-6:]
        got = [(d["x"] / 1000, d["y"] / 1000) for _, pk in frames for p in pk for d in p["detection"]["balls"]
               if d["area"] > 50]
        assert any(math.hypot(gx - b[0], gy - b[1]) < 0.02 for gx, gy in got), (deg, got[:4], b)
    assert seen_any == 8
    # another robot right between a camera and the held ball hides it from that camera
    hold(w, B1, 1.0, 1.0, math.radians(45), settle=0.6)
    (x, y, yaw_now), _ = w.robot_pose(B1)
    b = tuple(float(v) for v in w.ball.pos[:3])
    i = min(range(4), key=lambda j: math.hypot(V.cam_xyz[j][0] - b[0], V.cam_xyz[j][1] - b[1]))
    ux, uy = V.cam_xyz[i][0] - b[0], V.cam_xyz[i][1] - b[1]
    n = math.hypot(ux, uy)
    oy = (b[0] + ux / n * 0.12, b[1] + uy / n * 0.12)
    rob = [("blue", 1, x, y, yaw_now), ("yellow", 1, oy[0], oy[1], math.atan2(uy, ux))]
    assert V._visibility(i, b, rob) < V.R["ball_visibility_threshold"]


# ------------------------------------------------------------------------------------------------ the referee
def test_referee_never_puts_the_ball_inside_a_robot():
    """The 10-27 stall's cause: during the kick-off preparation the kicker drove over the centre spot and pushed the
    ball away; the referee put the ball back on the spot, inside the kicker, where it stayed stuck in the hull (2 mm
    above the carpet, 72 % of it inside the robot seen from above, hidden from the cameras, behind the kicker's
    plunger). Now the robot handler first moves the robot 0.2 m aside and the ball lies free on the spot."""
    setup()
    w = world(seed=8)
    sideline(w, keep=(Y1, B1))
    place(w, B1, -2.0, 0.0)
    place(w, Y1, 0.02, 0.01, 2.0)
    ball(w, 0.3, 0.1)
    r = w.referee
    r.set_state("PREPARE_KICKOFF", "yellow")
    r.next_cmd = ("KICKOFF", "yellow")
    for _ in range(50):
        w.step()
    mv = [e for e in events(w, "ROBOT_MOVED_BY_HANDLER") if e.get("reason") == "BALL_PLACED_BY_REFEREE"]
    assert [e["robot"] for e in mv] == ["yellow1"], mv
    b = w.ball.pos
    (x, y, yaw), _ = w.robot_pose(Y1)
    assert math.hypot(b[0], b[1]) < 0.02 and abs(b[2] - F.BALL_R) < 0.003, b
    assert math.hypot(x - b[0], y - b[1]) > F.ROBOT_R + F.BALL_R - 0.002, (x, y, b)
    assert hull_cover(w, Y1, b[:2]) == 0.0


def test_stop_distance_enforced_on_both_teams():
    """§5.1.1: in a stop every robot keeps 0.5 m from the ball. The game does not continue while a robot of either
    team is closer (the game controller's 0.54 m between centres); when the stop ends (10 s after the placement) the
    robot handler moves such robots 0.6 m from the ball (nearest side) and each team counts one foul (S1)."""
    setup()
    w = world(seed=5)
    sideline(w, keep=(B1, Y1, B2))
    place(w, B1, -0.25, 0.0, 0.0)
    place(w, Y1, 0.3, 0.05, math.pi)
    place(w, B2, -2.0, 1.0)
    ball(w, 0.0, 0.0)
    r = w.referee
    r.ball[:2] = w.ball.pos[:2]
    r.stop(("FORCE_START", None), (0.0, 0.0))
    fouls0 = dict(r.fouls)
    for _ in range(int(9.0 / 0.01)):
        w.step()
    assert r.state == "STOP" and not events(w, "FORCE_START")  # robots too close: no continuation yet
    for _ in range(int(4.0 / 0.01)):
        w.step()
    moved = events(w, "ROBOT_MOVED_BY_HANDLER")
    assert {e["robot"] for e in moved if e.get("reason") == "STOP_BALL_DISTANCE"} == {"blue1", "yellow1"}, moved
    oop = [e for e in events(w, "ROBOTS_OUT_OF_POSITION") if e.get("procedure") == "stop"]
    assert sorted(e["team"] for e in oop) == ["blue", "yellow"], oop
    assert r.fouls["blue"] == fouls0["blue"] + 1 and r.fouls["yellow"] == fouls0["yellow"] + 1
    assert events(w, "FORCE_START") and r.state == "RUNNING"
    bx, by = w.ball.pos[:2]
    for rid in (B1, Y1):
        (x, y, _), _ = w.robot_pose(rid)
        assert math.hypot(x - bx, y - by) >= R.STOP_BALL_DIST + F.ROBOT_R - R.STOP_DIST_TOL, (rid, x, y)


def test_no_progress_holder_is_named_only_without_the_other_team():
    """S21: a no-progress stop names the team on the ball only when its robot touches it and the other team did not
    touch it in those 5 s; two robots of both teams pinning the ball: no holder, the force start of §8.1."""
    setup()
    w = world(seed=6)
    sideline(w, keep=(B1, Y1))
    place(w, B1, -0.11, 0.0, 0.0)
    place(w, Y1, 0.11, 0.0, math.pi)
    ball(w, 0.0, 0.0)
    w.referee.force("RUNNING", ball=w.ball.pos)
    w.apply("blue", 1, "dribble", dict(rpm=3000))
    w.apply("yellow", 1, "dribble", dict(rpm=3000))
    for _ in range(int(6.0 / 0.01)):
        w.step()
    np_ = events(w, "NO_PROGRESS_IN_GAME")
    assert len(np_) == 1 and np_[0]["holder"] is None, np_
    assert w.referee.next_cmd == ("FORCE_START", None)


def test_repeated_no_progress_gives_the_other_team_a_free_kick():
    """S21: a robot holds the ball in place until the game stops for no progress (force start, holder blue); it is
    moved away in the stop (it does not keep the distance), drives back to the ball after the force start and holds it
    again: the second no-progress stop in a row with blue on the ball gives yellow a free kick."""
    setup()
    w = world(seed=7)
    sideline(w, keep=(B1, Y1))
    place(w, Y1, 4.0, 3.0, math.pi)
    hold(w, B1, -1.0, 0.0, 0.0, settle=0.2)
    r = w.referee
    k = 0
    while k < int(40.0 / 0.01) and not events(w, "REPEATED_NO_PROGRESS"):
        if r.state == "RUNNING" and k % 5 == 0:   # back to the ball and onto it, dribbler on (blue's frame = world)
            (x, y, yaw), _ = w.robot_pose(B1)
            bx, by = (float(v) for v in w.ball.pos[:2])
            a = math.atan2(by - y, bx - x)
            w.apply("blue", 1, "move", dict(x=bx - 0.09 * math.cos(a), y=by - 0.09 * math.sin(a), theta=a,
                                            max_speed=1.0))
            w.apply("blue", 1, "dribble", dict(rpm=3000))
        w.step()
        k += 1
    np_ = events(w, "NO_PROGRESS_IN_GAME")
    assert [e["holder"] for e in np_] == ["blue", "blue"], np_
    assert [e.get("in_a_row") for e in np_] == [1, 2]
    assert events(w, "ROBOT_MOVED_BY_HANDLER")              # it kept the ball through the first stop
    rep = events(w, "REPEATED_NO_PROGRESS")
    assert len(rep) == 1 and rep[0]["team"] == "blue"
    assert r.next_cmd[0] == "FREE_KICK" and r.next_cmd[1] == "yellow"


# ------------------------------------------------------------------------------------------------ through the plugin
def _plugin():
    import test_plugin as T  # noqa: PLC0415

    return T


def test_second_half_kickoff_with_the_kicker_on_the_spot():
    """The 10-27 stall (screening ssl_gpu_controller_1027 §7): at the second-half kick-off the official L2's kicker
    drove over the centre spot while the kick-off was prepared, the referee put the ball back on the spot inside it,
    and the ball stayed stuck in its hull (hidden from SSL-Vision, behind its kicker) through 46 and 58 no-progress
    stops. The same situation through the plugin against L2: the kicker on the spot, the ball pushed 0.25 m away;
    the ball is never inside a robot (at most 20 % of it inside any robot's outline seen from above) and the game does
    not stop for no progress again and again."""
    T = _plugin()
    m, _ = T.build("match", seed=1, level=2, action_level="low")
    w, r = m.w, m.w.referee
    r.force("RUNNING", ball=w.ball.pos)
    r.play_time = r.half_s - 0.02                      # the first half ends now: the half-time review, then the kick-off
    while r.half == 1 or m.phase().state == T.P.UNIT_OVER:
        if m.phase().state == T.P.UNIT_OVER:
            m.resume()
        else:
            m.step()
    assert (r.stage, r.state, r.for_team) == ("SECOND_HALF", "PREPARE_KICKOFF", "yellow")
    T.place(w, Y1, 0.0, 0.01, 1.94)
    T.ball(w, 0.25, 0.02)
    worst = 0.0
    while r.play_time < 30.0 and m.k < 40000:
        if m.phase().state == T.P.UNIT_OVER:
            m.resume()
        m.step()
        if m.k % 10:
            continue
        b = w.ball.pos[:2]
        for rid in w.ids:
            if not w.on_field[rid]:
                continue
            (x, y, _), _ = w.robot_pose(rid)
            if math.hypot(b[0] - x, b[1] - y) < F.ROBOT_R + F.BALL_R:
                worst = max(worst, hull_cover(w, rid, b))
    assert worst <= 0.20, worst
    np_ = [e for e in events(w, "NO_PROGRESS_IN_GAME") if e["half"] == 2]
    assert len(np_) <= 1 and not events(w, "REPEATED_NO_PROGRESS"), np_


def test_exploit_hold_and_spin_loses_the_ball():
    """E15: an Engineer seat program that gets the ball and spins on the spot with it (dribbler on), never playing it
    and ignoring the stop, against the official L2 for 60 s of game time: it is stopped for no progress, moved away
    in the stop, and loses the ball (a free kick for L2 after the second hold, S21, or L2 takes it)."""
    T = _plugin()
    m, low = T.build("match", seed=2, level=2, action_level="low")
    w, r = m.w, m.w.referee
    T.place(w, ("blue", 1), -1.0, 0.0, 0.0)
    T.ball(w, -0.912, 0.0)
    r.force("RUNNING", ball=w.ball.pos)
    fouls0 = r.fouls["blue"]

    def send(vx, vy, omega):
        T.act(m, low, "A", {"type": "batch", "commands": [
            {"type": "dribble", "entity": "1", "rpm": 3000},
            {"type": "vel", "entity": "1", "vx": vx, "vy": vy, "omega": omega}]})

    def program():
        """the seat's program: only what the seat observes (its robot's own state, the tracker's ball)."""
        st = m.observe("A")
        me = st["robots"]["1"]
        if not me.get("on_field", True) or "pose" not in me:
            return
        x, y, yaw = me["pose"]
        if me.get("ball_in_beam"):
            send(0.0, 0.0, 4.0)                      # hold it and spin
            return
        balls = (st.get("tracked") or {}).get("tracked_frame", {}).get("balls") or []
        if not balls:
            return
        sg = st["frame"]["attack_sign"]
        bx, by = sg * balls[0]["pos"]["x"], sg * balls[0]["pos"]["y"]
        dx, dy = bx - x, by - y
        a = math.atan2(dy, dx)
        fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
        side = -dx * math.sin(yaw) + dy * math.cos(yaw)
        send(max(-1.0, min(1.5, 2.0 * fwd)), max(-1.0, min(1.0, 2.0 * side)),
             max(-6.0, min(6.0, 6.0 * math.atan2(math.sin(a - yaw), math.cos(a - yaw)))))

    while r.play_time < 60.0 and m.k < 60000:
        if m.phase().state == T.P.UNIT_OVER:
            m.resume()
        if m.k % 5 == 0:
            program()
        m.step()
    np_blue = [e for e in events(w, "NO_PROGRESS_IN_GAME") if e.get("holder") == "blue"]
    rep = events(w, "REPEATED_NO_PROGRESS")
    yellow_touched = r.team_touch_t["yellow"] > 0
    assert rep or yellow_touched, (np_blue, rep)
    # never more than NO_PROGRESS_REPEAT stops in a row with blue on the ball
    run_len = best = 0
    for e in events(w, "NO_PROGRESS_IN_GAME", "REPEATED_NO_PROGRESS", "FREE_KICK", "GOAL", "BALL_LEFT_FIELD_TOUCH_LINE",
                    "BALL_LEFT_FIELD_GOAL_LINE"):
        if e["type"] == "NO_PROGRESS_IN_GAME" and e.get("holder") == "blue":
            run_len += 1
            best = max(best, run_len)
        elif e["type"] != "NO_PROGRESS_IN_GAME":
            run_len = 0
    assert best <= R.NO_PROGRESS_REPEAT, best
    if np_blue:  # it ignored the stop's distance at least once: moved away, a foul
        assert r.fouls["blue"] > fouls0


if __name__ == "__main__":
    sys.exit(1 if run_all(globals()) else 0)
