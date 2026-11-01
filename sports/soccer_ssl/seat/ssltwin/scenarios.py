"""Open-loop command sequences played in both worlds (parity.py): pure Python, no numpy / torch.

A scenario: robots (team sizes, start poses), the ball's start (x, y, z, vx, vy, vz), `steps` control steps and
cmd(k) -> one RobotCommand per robot (forward, left, angular, kick_speed, kick_angle, dribbler_speed) or None (no
command this step). The ball at rest or rolling without slip at the start.
"""
from __future__ import annotations

import math

REST = 0.08903568829277059     # informative only: the ball's rest point at the bar (body.py layout; parity reads it)


def _const(c, until=None, after=None):
    def f(k):
        if until is not None and k >= until:
            return after
        return c
    return f


def scenarios(x_rest: float):
    S = []

    def add(name, what, n_blue, n_yellow, robots, ball, steps, cmd):
        S.append(dict(name=name, what=what, n_blue=n_blue, n_yellow=n_yellow, robots=robots, ball=ball,
                      steps=steps, cmd=cmd))

    far = (5.0, 4.0, 0.0, 0.0, 0.0, 0.0)
    # --- the base: straight runs, braking, sideways, turning, timeout
    add("run_3ms_brake", "forward 3 m/s for 1.5 s, then forward 0 (brake)", 1, 0, [(-4.0, 0.0, 0.0)], far, 250,
        lambda k: [(3.0, 0.0, 0.0, 0, 0, 0) if k < 150 else (0.0, 0.0, 0.0, 0, 0, 0)])
    add("run_1ms", "forward 1 m/s for 2 s", 1, 0, [(-4.0, 0.0, 0.0)], far, 200,
        lambda k: [(1.0, 0.0, 0.0, 0, 0, 0)])
    add("side_diag", "left 2 m/s 1 s, then forward 2 + left -2 (clipped to 3) 1 s, stop", 1, 0, [(-2.0, -1.0, 0.5)],
        far, 300, lambda k: [(0.0, 2.0, 0.0, 0, 0, 0) if k < 100 else ((2.0, -2.5, 0.0, 0, 0, 0) if k < 200 else
                                                                        (0.0, 0.0, 0.0, 0, 0, 0))])
    add("turn_spot", "angular 20 rad/s for 1 s, then -5 rad/s 1 s", 1, 0, [(0.0, 0.0, 0.0)], far, 200,
        lambda k: [(0.0, 0.0, 20.0 if k < 100 else -5.0, 0, 0, 0)])
    add("curve", "forward 2 m/s with angular 2 rad/s (a circle) for 3 s", 1, 0, [(-1.0, -1.0, 0.0)], far, 300,
        lambda k: [(2.0, 0.0, 2.0, 0, 0, 0)])
    add("timeout", "forward 2.5 m/s for 1 s, then silence (the 0.1 s command timeout brakes)", 1, 0,
        [(-3.0, 0.0, 0.0)], far, 200, lambda k: [(2.5, 0.0, 0.0, 0, 0, 0) if k < 100 else None])
    add("zigzag", "forward 2 m/s, left switching +-1.5 every 0.3 s, angular 3 rad/s alternating", 1, 0,
        [(-4.0, 0.0, 0.0)], far, 300,
        lambda k: [(2.0, 1.5 if (k // 30) % 2 == 0 else -1.5, 3.0 if (k // 50) % 2 == 0 else -3.0, 0, 0, 0)])
    # --- the ball alone
    for v in (1.0, 3.0, 6.0):
        add(f"ball_roll_{v:g}", f"ball rolling (no slip) at {v:g} m/s", 1, 0, [(5.5, 4.2, 0.0)],
            (-4.0, 3.0, None, v, 0.0, 0.0), 500 if v < 6 else 700, lambda k: [None])
    add("ball_wall", "ball rolling at 4 m/s into the side wall at 45 deg", 1, 0, [(5.5, 4.2, 0.0)],
        (0.0, 2.0, None, 2.83, 2.83, 0.0), 250, lambda k: [None])
    add("ball_drop", "ball dropped from 0.5 m with 2 m/s forward (bounces)", 1, 0, [(5.5, 4.2, 0.0)],
        (-3.0, 0.0, 0.5, 2.0, 0.0, 0.0), 250, lambda k: [None])
    # --- kicks: the ball resting at the bar of a robot at rest
    for v in (2.0, 4.0, 6.0, 8.0):
        add(f"kick_flat_{v:g}", f"flat kick {v:g} m/s from rest", 1, 0, [(-3.0, 0.0, 0.0)],
            (-3.0 + x_rest, 0.0, None, 0.0, 0.0, 0.0), 300,
            (lambda v: lambda k: [(0.0, 0.0, 0.0, v, 0.0, 0.0)])(v))
    for v in (3.0, 5.5):
        add(f"chip_{v:g}", f"chip kick {v:g} m/s (45 deg) from rest", 1, 0, [(-3.0, 0.0, 0.0)],
            (-3.0 + x_rest, 0.0, None, 0.0, 0.0, 0.0), 300,
            (lambda v: lambda k: [(0.0, 0.0, 0.0, v, 45.0, 0.0)])(v))
    add("kick_moving", "drive at 1.5 m/s into a resting ball 0.6 m ahead, armed flat 4 m/s", 1, 0,
        [(-3.0, 0.0, 0.0)], (-2.4, 0.0, None, 0.0, 0.0, 0.0), 250,
        lambda k: [(1.5, 0.0, 0.0, 4.0, 0.0, 0.0) if k < 60 else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)])
    # --- the opening and the plunger: an armed robot at speed, the ball off its line (the drives of the kick grid)
    for name, doc, ball, cmd in (
            ("kick_off_25", "2 m/s, the ball 2.5 cm off the line (the opening's corner), armed flat 5 m/s", (-1.7355, 0.025), (2.0, 0.0, 0.0, 5.0)),
            ("kick_edge_35", "2 m/s, the ball 3.5 cm off the line (the plunger's edge), armed flat 5 m/s", (-1.7355, 0.035), (2.0, 0.0, 0.0, 5.0)),
            ("kick_side", "2 m/s forward and 1 m/s to the left, armed flat 5 m/s (the ball slides across the plunger)", (-1.7857, 0.5581), (2.0, 1.0, 0.0, 5.0)),
            ("kick_turn", "2 m/s forward while turning at 4 rad/s, armed flat 5 m/s", (-3.2568, 0.8523), (2.0, 0.0, 4.0, 5.0)),
            ("bat_corner_25", "2 m/s, the ball 2.5 cm off the line, no kick (the opening's corner bats it)", (-1.7355, 0.025), (2.0, 0.0, 0.0, 0.0))):
        add(name, doc, 1, 0, [(-3.0, 0.0, 0.0)], (ball[0], ball[1], None, 0.0, 0.0, 0.0), 130,
            lambda k, c=cmd: [(c[0], c[1], c[2], c[3], 0.0, 0.0)])
    # --- dribbling
    add("dribble_catch_turn", "dribbler on, drive 1 m/s to the ball, hold, turn at 4 rad/s, then drive on", 1, 0,
        [(-3.0, 0.0, 0.0)], (-2.5, 0.0, None, 0.0, 0.0, 0.0), 400,
        lambda k: [(1.0 if k < 80 else (0.0 if k < 180 else 1.0), 0.0, 0.0 if k < 100 else (4.0 if k < 180 else 0.0),
                    0.0, 0.0, 5000.0)])
    add("dribble_back", "catch, then back off at 1.2 m/s (held) and at 2.5 m/s (lost: grip 1.9 m/s)", 1, 0,
        [(-3.0, 0.0, 0.0)], (-2.5, 0.0, None, 0.0, 0.0, 0.0), 400,
        lambda k: [(1.0 if k < 80 else (0.0 if k < 120 else (-1.2 if k < 220 else (0.0 if k < 260 else -2.5))),
                    0.0, 0.0, 0.0, 0.0, 5000.0)])
    add("receive", "a 3 m/s ball rolls into a robot with its dribbler on", 1, 0, [(0.0, 0.0, math.pi)],
        (-2.0, 0.0, None, 3.0, 0.0, 0.0), 250, lambda k: [(0.0, 0.0, 0.0, 0.0, 0.0, 5000.0)])
    add("hull_bounce", "a 3 m/s ball hits the back of a robot (hull)", 1, 0, [(0.0, 0.0, 0.0)],
        (-2.0, 0.0, None, 3.0, 0.0, 0.0), 250, lambda k: [(0.0, 0.0, 0.0, 0, 0, 0)])
    for y0 in (0.04, 0.07):
        add(f"hull_oblique_{int(y0 * 100)}", f"a 3 m/s ball hits the back of a robot {y0} m off its centre line (the "
            "friction at an oblique hull contact)", 1, 0, [(0.0, 0.0, 0.0)], (-2.0, y0, None, 3.0, 0.0, 0.0), 120,
            lambda k: [(0.0, 0.0, 0.0, 0, 0, 0)])
    for vy in (0.4, 0.8):     # the ball rolls across the path of a robot backing at 2.8 m/s
        add(f"hull_drive_{int(vy * 10)}", f"a robot backs at 2.8 m/s into a ball rolling across its path at {vy} m/s "
            "(the friction when a moving robot bats the ball)", 1, 0, [(1.6, 0.0, 0.0)],
            (0.0, -0.75 * vy, None, 0.0, vy, 0.0), 120, lambda k: [(-2.8, 0.0, 0.0, 0, 0, 0)])
    for w in (3.0, 8.0):      # a 3 m/s ball into the back of a robot turning on the spot
        add(f"hull_spin_{int(w)}", f"a 3 m/s ball hits the back of a robot turning at {w} rad/s", 1, 0, [(0.0, 0.0, 0.0)],
            (-2.0, 0.0, None, 3.0, 0.0, 0.0), 120, lambda k, w=w: [(0.0, 0.0, w, 0, 0, 0)])
    # --- two robots
    add("collision", "head-on at 1.5 m/s each (1v1)", 1, 1, [(-1.0, 0.0, 0.0), (1.0, 0.0, math.pi)], far, 200,
        lambda k: [(1.5, 0.0, 0.0, 0, 0, 0), (1.5, 0.0, 0.0, 0, 0, 0)])
    add("pass", "blue kicks 4 m/s to yellow 3 m away, yellow receives with its dribbler", 1, 1,
        [(-1.5, 0.0, 0.0), (1.5, 0.0, math.pi)], (-1.5 + x_rest, 0.0, None, 0.0, 0.0, 0.0), 300,
        lambda k: [(0.0, 0.0, 0.0, 4.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 5000.0)])
    add("push", "blue drives 2 m/s into a standing yellow robot from the side", 1, 1,
        [(-1.0, 0.0, 0.0), (0.0, 0.05, math.pi / 2)], far, 150,
        lambda k: [(2.0, 0.0, 0.0, 0, 0, 0), (0.0, 0.0, 0.0, 0, 0, 0)])
    add("wall_run", "drive 2 m/s into the wall behind the goal line", 1, 0, [(5.5, 3.0, 0.0)], far, 150,
        lambda k: [(2.0, 0.0, 0.0, 0, 0, 0)])
    return S
