"""The numbers of the match's ball, bat and holds, read from the simulator's own files, for the GPU twin's ball
(seat/ball_gpu.py): ball.py (the flight, the bat's impact law), world.py (the physics step, the bat's touch), hands.py
(the glove's catch, the holds, the release), robot_model.py (the bat, the glove, the hands), field.py (the plate, the
zone, the mound), referee.py (a legal release) and devworld.py (the practice world's pitching machine's ranges).

    python3 seat/ball_numbers.py          # the match's Python (MuJoCo 3.3.7): writes seat/ball_numbers.json

The seat gets the JSON (the simulator's files stay out of it); tests/test_gpu_kit.py checks that it is what these files
say now (rerun this when one of them changes).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
PATH = os.path.join(HERE, "ball_numbers.json")


def numbers() -> dict:
    for p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import ball as BL
    import devworld as DW
    import field as F
    import hands as HD
    import referee as RF
    import robot_model as RM
    import scene as S
    import world as W
    f = lambda x: [float(v) for v in x]  # noqa: E731
    return {
        "ball": {k: float(getattr(BL, k)) for k in ("MASS", "RADIUS", "RHO", "CD", "SPIN_TAU", "AREA", "K_DRAG",
                                                     "K_LIFT", "INERTIA", "E0", "E_K", "E_MIN", "MU", "GRASS_K")},
        "world": {"H": float(S.H), "SUB": int(W.SUB), "DT": float(W.DT), "GROUND_TOL": float(W.GROUND_TOL),
                  "BAT_JUMP": float(W.BAT_JUMP), "BAT_REACH": float(W.BAT_REACH),
                  "BAT_R": [f(x) for x in W.BAT_R], "GRAVITY": -9.81,
                  "GROUND": W.GROUND, "FENCE": W.FENCE, "NET": W.NET, "BAT_DOWN": f(W.BAT_DOWN)},
        "bat": {"length": float(RM.BAT["length"]), "grip_left": float(RM.BAT["grip_left"]),
                "grip_right": float(RM.BAT["grip_right"]), "mass": float(RM.BAT["mass"]), "SWEET": float(RM.SWEET),
                "r_barrel": float(RM.BAT["r"]["barrel"]),
                "GRIP": f(RM.GRIP), "PALM": f(RM.PALM), "BAT_P": RM.BAT_P},
        "hands": {**{k: float(getattr(HD, k)) for k in ("EXCLUDE_S", "SETTLE_S", "CAPTURE_R", "CATCH_MPS",
                                                         "STILL_MPS", "TRANSFER_R", "SLIP_N", "HOLD_GAP", "SOFT",
                                                         "HARD", "SIGMA_T", "CLEAR_S")},
                  "GLOVE_WINDOW": int(HD.GLOVE_WINDOW), "PALM_N_RIGHT": float(RM.PALM_N["right"]),
                  "hold_glove": f(HD.hold_point("glove")), "hold_hand": f(HD.hold_point("hand"))},
        "slots": {"N": int(RM.N), "BATTER": int(RM.BATTER), "PITCHER": int(RM.PITCHER), "CATCHER": int(RM.CATCHER),
                  "OFFENCE": list(RM.OFFENCE), "DEFENCE": list(RM.DEFENCE), "GLOVE_GEOMS": list(RM.GLOVE_GEOMS),
                  "prefixes": [RM.prefix(i) for i in range(RM.N)]},
        "field": {k: float(getattr(F, k)) for k in ("ZONE_X", "ZONE_LO", "ZONE_HI", "ZONE_HALF", "PITCH",
                                                     "PLATE_FRONT", "FENCE", "BACKSTOP")} | {"MOUND": f(F.MOUND), "RUBBER": f(F.RUBBER)},
        "release": {"RUBBER_M": float(RF.RUBBER_M), "SLIP_MPS": float(RF.SLIP_MPS), "PAST": float(RF.PAST)},
        "machine": {"default": {k: f(v) for k, v in DW.MACHINE.items()}, "bounds": {k: f(v) for k, v in
                                                                                    DW.BOUNDS.items()},
                    "RELEASE": f(DW.RELEASE), "SCATTER_DEG": float(DW.SCATTER_DEG)},
    }


def text() -> str:
    return json.dumps(numbers(), indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    with open(PATH, "w") as fh:
        fh.write(text())
    print(PATH)
