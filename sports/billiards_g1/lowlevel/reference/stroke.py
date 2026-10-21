"""billiards_g1's low-level reference skill (robot and mode rule 4: from the toolkit only; sport.toml [modes.low]
reference): the platform's stroke skill run on the toolkit, on the table it perceives. skill.py beside this file is a
copy of the platform's, with its data (reach_<bridge>.npz: the postures our search fitted over the table;
stroke_calibration.json: the speed and aim calibration measured on other shots), copied by `lowlevel/evaluator.py
make-reference`; it imports only the toolkit (the stroke stage /opt/robot/stage.py: the stroke scene, the cue and the
bridges; the robot library; kit.grip) and numpy, scipy, mujoco. perceive.py is a copy of the built-in players'
perception. shoot() finds the balls in the top camera's tile of its state (the cue ball at cue_x, cue_y when given),
plans the stroke there and returns its stance and rows as the low level's stroke command; step() runs the plan's
closed loop (skill.StrokeController) on the robot's own sensors."""
import math
import os
import sys

import numpy as np

import perceive as P

_run = {}


def _skill(spec):
    """skill.py beside this file, the toolkit (spec["toolkit"]: its manifest; /opt/robot in the seat) on the path."""
    root = os.path.dirname(spec["toolkit"])
    if root not in sys.path:
        sys.path.append(root)
    import skill
    return skill


def _rows(v):
    return np.round(np.asarray(v, float), 6).tolist()


def _table(state, spec, cue):
    """The balls at the shot: perceived in the top camera's tile; the cue ball at `cue` when the request places it."""
    P.set_table(spec["table"])
    obs = state["observation"]
    cam = next(c for c in obs["cameras"] if c["name"] == "top")
    seen = P.perceive(P.top_image(obs), cam, state.get("balls_on_table"))
    cue = cue if cue[0] is not None else seen["cue"]
    return None if cue is None else {**seen["balls"], "cue": (float(cue[0]), float(cue[1]))}


def shoot(aim_deg, speed, spin_x, spin_y, bridge, cue_x, cue_y, call, *, state, spec):
    SK = _skill(spec)
    _run.clear()
    pos = _table(state, spec, (cue_x, cue_y))
    if pos is None:
        return None
    try:
        p = SK.plan(pos, aim_deg % 360.0, speed, spin_x, spin_y, bridge)
    except SK.Infeasible:
        return None
    _run["controller"] = p["controller"]
    x, y, yaw = p["stance"]
    return {"type": "stroke", "stance": [x, y, math.degrees(yaw)], "bridge": bridge, "grip_m": p["grip_m"],
            "ext_m": p["ext_m"], **{k: _rows(p[k]) for k in ("rows", "qd", "tau", "kp", "kd")}}


def step(*, state, spec):
    c = _run.get("controller")
    new = c.step(state) if c is not None else None
    return None if new is None else {k: _rows(v) for k, v in new.items()}
