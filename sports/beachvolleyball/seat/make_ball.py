"""Write seat/ball_twin.json: every number of the match's ball that the GPU twin's ball (seat/ball_gpu.py) and its
samplers (seat/ball_shots.py) use, read from the match's own files, each with where it comes from:

  ball     sport.toml [spec] ball (diameter, mass, drag coefficient, restitution on the palms, bodies and net) and
           aero.RHO (the air density of aero.Ball)
  steps    world.py: DT (the control step), H (the physics step), BALL_DT and BALL_SUB (the ball's own 1 ms steps)
  court    court.py: the court, the net (a 1 m deep sheet: world.NET_T its half thickness), the antennae, gravity
  contact  world.py NEAR and EPS (the screens of ball_substep), impact.STOP_TOL (a joint on its stop)
  carry    world.py GRIP, COS_GRIP, LIFT, SERVE_PALM (the ball resting on the server's left palm until the toss)
  wind     sport.toml [spec] wind_max_m_s (one wind a match: speed uniform from 0 to it, any direction)

Run with the match's Python (MuJoCo 3.3.7) from anywhere: python3 sports/beachvolleyball/seat/make_ball.py
(tests/test_gpu_kit.py checks the shipped file is what this writes now).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(HERE, "ball_twin.json")


def numbers() -> dict:
    import aero
    import court
    import impact
    import plugin
    import world as W
    S = plugin.S
    b = S["ball"]
    return {
        "schema": "beachvolleyball-ball-twin/1",
        "ball": {"r": b["diameter_m"] / 2, "m": b["mass_kg"], "diameter": b["diameter_m"], "cd": b["cd"],
                 "rho": aero.RHO, "e_hand": b["restitution_hand"], "e_body": b["restitution_body"],
                 "e_net": b["restitution_net"]},
        "steps": {"control_dt": W.DT, "physics_dt": W.H, "ball_dt": W.BALL_DT, "ball_sub": W.BALL_SUB,
                  "physics_sub": W.SUB},
        "court": {"half_l": court.HALF_L, "half_w": court.HALF_W, "net_top": court.NET_TOP,
                  "net_depth": court.NET_DEPTH, "net_half": court.NET_HALF, "net_t": W.NET_T,
                  "antenna_y": court.ANTENNA_Y, "antenna_top": court.ANTENNA_TOP, "antenna_r": court.ANTENNA_R,
                  "g": float(court.G[2])},
        "contact": {"near": W.NEAR, "eps": W.EPS, "stop_tol": impact.STOP_TOL},
        "carry": {"grip": W.GRIP, "cos_grip": W.COS_GRIP, "lift": W.LIFT, "serve_palm": W.SERVE_PALM},
        "wind": {"max_m_s": S["wind_max_m_s"]},
        "sources": {"ball": "sport.toml [spec] ball; aero.RHO", "steps": "world.py DT, H, BALL_DT, BALL_SUB, SUB",
                    "court": "court.py HALF_L, HALF_W, NET_TOP, NET_DEPTH, NET_HALF, ANTENNA_*, G; world.NET_T",
                    "contact": "world.py NEAR, EPS; impact.STOP_TOL",
                    "carry": "world.py GRIP, COS_GRIP, LIFT, SERVE_PALM",
                    "wind": "sport.toml [spec] wind_max_m_s"},
    }


def text() -> str:
    return json.dumps(numbers(), indent=1) + "\n"


if __name__ == "__main__":
    with open(OUT, "w") as f:
        f.write(text())
    print("wrote", OUT)
