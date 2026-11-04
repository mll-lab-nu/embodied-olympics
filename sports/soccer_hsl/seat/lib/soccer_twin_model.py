"""soccer_twin_model: the soccer twin's model and the match world's numbers, numpy and the standard library only (the
GPU twin, seat/lib/soccer_twin_gpu.py, builds on it; a CPU program may use it with MuJoCo directly).

    import soccer_twin_model as STM
    xml = STM.compose("booster_t1_23dof", team_a=2, team_b=1)   # MJCF text: turf, goals, ball, robots A1 A2 B1
    STM.RULES["field"]["half_l"]                                 # the match world's numbers (soccer_twin_rules.json)
    STM.kickoff_spots(team="A", kicking=True)                    # the kick-off formation, world frame

The model is the match world's own (soccer_scene.build_spec(), team size 3, generated into
/opt/robot/<body>_soccer_twin.xml by seat/make_soccer_twin.py) without what only draws; compose() drops the robots a
twin does not field (every element named after them: their bodies, motors, sensors, contact pairs and excludes) and
puts the others' and the ball's initial pose (qpos0) at the kick-off formation. Nothing else changes: the same masses,
inertias, collision geoms, contact parameters, contact bits, foot-ball pairs and options as the match.
"""
from __future__ import annotations

import json
import math
import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))):   # the seat; a repository checkout
    if os.path.isdir(os.path.join(_p, "bodies", "gpu")) and _p not in sys.path:
        sys.path.insert(0, _p)
BODIES = ("booster_t1_23dof", "booster_t2")
TEAMS = ("A", "B")


def seat_file(name: str) -> str:
    """/opt/robot/<name> (or the sport's seat/ directory in a repository checkout)."""
    for p in (os.path.join(os.path.dirname(HERE), name), f"/opt/robot/{name}"):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(name)


with open(seat_file("soccer_twin_rules.json")) as _fh:
    RULES = json.load(_fh)

F = RULES["field"]
HALF_L, HALF_W, GOAL_W, GOAL_H, GOAL_D = F["half_l"], F["half_w"], F["goal_w"], F["goal_h"], F["goal_d"]
PLAY_X, PLAY_Y = F["play_x"], F["play_y"]
BALL_R = RULES["ball"]["radius"]
MAX_PER_TEAM = RULES["robots"]["team_size"]


def robot_names(team_a: int, team_b: int) -> list[str]:
    """The robots of a twin: A1..A<team_a>, B1..B<team_b> (the match's names)."""
    if not (1 <= team_a <= MAX_PER_TEAM and 0 <= team_b <= MAX_PER_TEAM):
        raise ValueError(f"team_a must be 1..{MAX_PER_TEAM}, team_b 0..{MAX_PER_TEAM}")
    return [f"A{i}" for i in range(1, team_a + 1)] + [f"B{i}" for i in range(1, team_b + 1)]


def to_team(team: str, xy):
    """World -> a team's frame (the team attacks +x): team B's is the world turned 180 degrees about z (positions
    and velocities alike; its own inverse)."""
    return xy if team == "A" else [-v for v in xy] if isinstance(xy, (list, tuple)) else -xy


def kickoff_spots(team: str, kicking: bool) -> list[tuple[float, float, float]]:
    """The match's kick-off formation of a team (soccer.World.KICKOFF_SPOTS, robot j at spot j): (x, y, yaw) in the
    world frame, without the referee's jitter."""
    k = RULES["kickoff"]
    spots = k["kicking"] if kicking else k["other"]
    s = 1.0 if team == "A" else -1.0
    yaw = 0.0 if team == "A" else math.pi
    return [(s * x, s * y, yaw) for x, y in spots]


def compose(body: str = "booster_t1_23dof", team_a: int = MAX_PER_TEAM, team_b: int = MAX_PER_TEAM,
            kickoff: str = "A") -> str:
    """The twin's MJCF text: the match model with robots A1..A<team_a>, B1..B<team_b> (the others dropped; the
    default is the match's, 3 v 3), the robots' and the ball's qpos0 at the kick-off formation (team `kickoff`
    kicking)."""
    if body not in BODIES:
        raise ValueError(f"body must be one of {BODIES}")
    keep = set(robot_names(team_a, team_b))
    drop = [r for r in RULES["robots"]["names"] if r not in keep]
    root = ET.parse(seat_file(f"{body}_soccer_twin.xml")).getroot()
    prefixes = tuple(r + ":" for r in drop)

    def named_after_dropped(el):
        return any(v.startswith(prefixes) for v in el.attrib.values())

    def prune(parent):
        for ch in list(parent):
            if named_after_dropped(ch):
                parent.remove(ch)
            else:
                prune(ch)
    prune(root)
    wb = root.find("worldbody")
    bz = RULES["bodies"][body]["base_z"]
    for b in wb.findall("body"):
        n = b.get("name", "")
        if n == "ball":
            b.set("pos", f"0 0 {BALL_R!r}")
        elif n.endswith(":trunk"):
            r = n.split(":")[0]
            x, y, yaw = kickoff_spots(r[0], r[0] == kickoff)[int(r[1:]) - 1]
            b.set("pos", f"{x!r} {y!r} {bz!r}")
            b.set("quat", f"{math.cos(yaw / 2)!r} 0 0 {math.sin(yaw / 2)!r}")
            for k in ("euler", "axisangle", "xyaxes", "zaxis"):
                b.attrib.pop(k, None)
    return ET.tostring(root, encoding="unicode")


def chain_of(body: str, robots: list[str]):
    """The twin's execution chain: the robot's chain (/opt/robot/<body>_chain.json, the match's) once per robot, the
    joints and motors named "<robot>:<joint>" (bodies/gpu/chain.py Chain)."""
    import numpy as np
    from bodies.gpu.chain import ARRAYS, Chain
    c = Chain.from_json(seat_file(f"{body}_chain.json"))
    d = c.to_dict()
    d.pop("schema")
    R = len(robots)
    d["joints"] = [f"{r}:{j}" for r in robots for j in c.joints]
    d["actuators"] = [f"{r}:{a}" for r in robots for a in c.actuators]
    for k in ARRAYS:
        v = getattr(c, k)
        d[k] = None if v is None else np.tile(np.asarray(v, float), R)
    if c.envelope is not None:
        d["envelope"] = {f: np.tile(c.envelope[f], R) for f in c.envelope}
    if c.sensing is not None:
        d["sensing"] = {f: np.tile(c.sensing[f], R) for f in c.sensing}
    d["agent"] = list(c.agent) * R
    d["gravity_comp"] = list(c.gravity_comp) * R
    d["prefix"] = ""
    d["source"] = f"{c.source}; once per robot ({', '.join(robots)})"
    return Chain(**d), c
