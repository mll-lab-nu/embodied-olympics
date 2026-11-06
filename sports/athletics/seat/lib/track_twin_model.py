"""track_twin_model: the athletics track twin's world model and numbers, without torch (the kit's Python and the
system python3 with the match's MuJoCo both import it). The numbers are the match's: track_twin.json (/opt/robot in
a seat), written from the simulator's own track, starter and referee code and the sport's declaration.

    import track_twin_model as TM
    R = TM.rules()                               # the json: track, events, hurdle, referee, robot, formats
    xml = TM.compose("110mh")                    # your G1 (g1_twin.xml) + the 110 m hurdles track and hurdles of the
                                                 # format's lanes, as the match builds them (MJCF string)
    chain = TM.chain_of("110mh-duel")            # the execution chain (g1_chain.json) once per robot

compose(fmt, lanes=None): the robot-only twin model (/opt/robot/g1_twin.xml: the match's G1 on the match's floor,
the floor plane sized and placed as the event's) with the event's track surface, lane lines, start and finish lines
(drawn only: nothing collides with them, as in the match), the hurdles of the format's lanes as the match's hinged
bodies (track._hurdle: the bar, the uprights, the feet with their counterweights, the hinge at the feet's front
ends, the knock-over force at the bar's centre, the contact bits that let only the robots touch them), each at its
mark (lane 4 alone for 100m / 110mh, lanes 4 and 5 for the duels), and the format's robots: one for 100m / 110mh
(the robot-only model's names, no prefix), two for the duels (robot A and robot B, names prefixed "A_" and "B_",
each with its own self-collision pairs, sensors and motors; between the two robots the feet's contact spheres
collide, as in the match). The hurdles' names are the match's (hurdle k of lane n: body, joint H<n>_<k-1>, geoms
H<n>_<k-1>_bar, ...). Lanes not in the format have no hurdle bodies (in the match they stand as scenery without
contact).

match_snapshot(world, sides=None): the state of the robots' race in a match world (the simulator's World), in the
form the twin's TrackTwin.load() takes (track_gpu.py): cross-world state transfer from the match to the twin.
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH = (os.path.dirname(HERE), "/opt/robot")           # a checkout: sports/athletics/seat; a seat: /opt/robot
RULES_FILE, MODEL_FILE, CHAIN_FILE = "track_twin.json", "g1_twin.xml", "g1_chain.json"
SCHEMA = "eo-athletics-twin/1"
SIDES = ("A", "B")                                       # the robots of a world: the match's sides, in this order


def find(name: str) -> str:
    for d in SEARCH:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{name} not found in {SEARCH}")


_RULES: dict = {}


def rules(path: str | None = None) -> dict:
    """seat/track_twin.json (cached)."""
    p = path or find(RULES_FILE)
    if p not in _RULES:
        with open(p) as fh:
            r = json.load(fh)
        if r.get("schema") != SCHEMA:
            raise ValueError(f"{p}: schema {r.get('schema')!r}, expected {SCHEMA}")
        _RULES[p] = r
    return _RULES[p]


def fmt_of(fmt: str, R: dict | None = None) -> dict:
    R = R or rules()
    if fmt not in R["formats"]:
        raise KeyError(f"unknown format {fmt!r}: one of {sorted(R['formats'])}")
    return R["formats"][fmt]


def lane_y(n: int, R: dict | None = None) -> float:
    return float((R or rules())["track"]["lane_y"][str(int(n))])


def hurdle_name(lane: int, i: int) -> str:
    """The match's name of hurdle i (0-based) of lane `lane` (track._track_spec)."""
    return f"H{int(lane)}_{int(i)}"


def robot_names(fmt: str, R: dict | None = None) -> tuple:
    """The robots of a format's world: ("A",) alone, ("A", "B") in a duel."""
    return SIDES[:len(fmt_of(fmt, R)["lanes"])]


def robot_prefix(fmt: str, robot: str, R: dict | None = None) -> str:
    """A robot's name prefix in the composed model: none alone (the robot-only model's names), "A_" / "B_" in a duel."""
    return "" if len(robot_names(fmt, R)) == 1 else f"{robot}_"


_REFS = {"name", "joint", "site", "objname", "geom1", "geom2", "body1", "body2"}   # robot names a robot's elements use


def _prefixed(el, p: str):
    el = ET.fromstring(ET.tostring(el))
    for e in el.iter():
        for a in _REFS & set(e.attrib):
            e.set(a, p + e.get(a))
    return el


def compose(fmt: str = "100m", model: str | None = None, lanes=None, R: dict | None = None) -> str:
    """The twin's world model for a format (module docstring) as an MJCF string; lanes: the lanes with hurdle bodies
    (default the format's)."""
    R = R or rules()
    f = fmt_of(fmt, R)
    ev = R["events"][f["event"]]
    lanes = tuple(int(n) for n in (f["lanes"] if lanes is None else lanes))
    with open(model or find(MODEL_FILE)) as fh:
        root = ET.fromstring(fh.read())
    root.set("model", f"g1_athletics_track_twin_{fmt}")
    wb = root.find("worldbody")
    robots = robot_names(fmt, R)
    if len(robots) > 1:                                    # one robot per side, each standing at its lane's start
        body = wb.find("body")
        secs = {sec: list(root.find(sec)) for sec in ("sensor", "contact", "actuator") if root.find(sec) is not None}
        wb.remove(body)
        for sec, els in secs.items():
            for el in els:
                root.find(sec).remove(el)
        z = body.get("pos").split()[2]
        for side, n in zip(robots, f["lanes"]):
            p = robot_prefix(fmt, side, R)
            b = _prefixed(body, p)
            b.set("pos", f"{R['robot']['start_x']!r} {lane_y(n, R)!r} {z}")
            wb.append(b)
            for sec, els in secs.items():
                for el in els:
                    root.find(sec).append(_prefixed(el, p))
    at = 1 + next((i for i, el in enumerate(list(wb)) if el.tag == "geom" and el.get("name") == "floor"), -1)
    if at:                                                 # the event's floor plane: the match's size and place
        for k, v in ev["floor"].items():
            if v is not None:
                wb[at - 1].set(k, v)
    for i, g in enumerate(ev["track_geoms"]):                  # drawn only (contype = conaffinity = 0)
        wb.insert(at + i, ET.fromstring(g))
    tmpl = ET.tostring(ET.fromstring(R["hurdle"]["body_mjcf"]), encoding="unicode")
    for n in lanes:
        for i, pos in enumerate(ev["hurdle_pos"][str(n)]):     # the match's own text of each hurdle's place
            name = hurdle_name(n, i)
            b = ET.fromstring(tmpl)
            b.set("name", name)
            b.set("pos", pos)
            for el in b:
                nm = el.get("name")
                if el.tag == "joint":
                    el.set("name", name)
                elif nm and nm.startswith("H_"):
                    el.set("name", name + nm[1:])
            wb.append(b)
    return ET.tostring(root, encoding="unicode")


def chain_of(fmt: str = "100m", chain: str | None = None, R: dict | None = None):
    """The execution chain of a format's world (bodies/gpu/chain.py Chain): the robot's (g1_chain.json, the match's)
    alone; in a duel once per robot, the joints and motors named with the robot's prefix (A_ first, then B_)."""
    import numpy as np
    from bodies.gpu.chain import ARRAYS, Chain
    c = Chain.from_json(chain or find(CHAIN_FILE))
    robots = robot_names(fmt, R)
    if len(robots) == 1:
        return c
    d = c.to_dict()
    d.pop("schema")
    ps = [robot_prefix(fmt, r, R) for r in robots]
    n = len(ps)
    d["joints"] = [p + j for p in ps for j in c.joints]
    d["actuators"] = [p + a for p in ps for a in c.actuators]
    for k in ARRAYS:
        v = getattr(c, k)
        d[k] = None if v is None else np.tile(np.asarray(v, float), n)
    if c.envelope is not None:
        d["envelope"] = {f: np.tile(np.asarray(c.envelope[f], float), n) for f in c.envelope}
    if c.sensing is not None:
        d["sensing"] = {f: np.tile(np.asarray(c.sensing[f], float), n) for f in c.sensing}
    d["agent"] = list(c.agent) * n
    d["gravity_comp"] = list(c.gravity_comp) * n
    d["prefix"] = ""
    d["source"] = f"{c.source}; once per robot ({', '.join(robots)})"
    return Chain(**d)


def gun_hold_steps(hold_s: float, R: dict | None = None) -> int:
    """Control steps from 'set' to the gun for a hold drawn in referee.gun_hold_s (plugin.py: the hold rounded to
    control steps)."""
    R = R or rules()
    dt = R["control_dt"]
    return int(round(round(hold_s / dt) * dt / dt))


# ---------------------------------------------------------------------------------------------- match -> twin
STATUS = ("marks", "running", "finished", "dq", "dnf")


def match_snapshot(world, sides=None) -> dict:
    """The race in a match world (track.World, the simulator's) in TrackTwin.load()'s form: per robot (the sides
    given, default the world's sides in the twin's order A, B) its lane, root (7 + 6), joints (29 + 29, the Unitree
    order), its lane's hurdles' angles and speeds, the arbiter's row and gains in force and which groups it still holds
    on the stand (owner "hold"), its race state; the world's starter (race start, "set", the gun); every step counted
    from now (k = 0 is the world's current control step)."""
    import numpy as np
    w, d = world, world.d
    if sides is None:
        sides = [s for s in SIDES if any(r.side == s for r in w.runners.values())]
    elif isinstance(sides, str):
        sides = [sides]
    rel = lambda v: None if v is None else int(v) - int(w.k)  # noqa: E731
    groups = rules()["robot"]["groups"]
    robots = []
    for side in sides:
        r = w.runner(side)
        a, st = r.arb, r.st
        hs = w.hurdles[r.lane]
        reason = st.get("reason") or ""
        robots.append({
            "lane": int(r.lane),
            "root_qpos": np.asarray(d.qpos[r.rq:r.rq + 7], float).tolist(),
            "root_qvel": np.asarray(d.qvel[r.rv:r.rv + 6], float).tolist(),
            "joint_q": np.asarray(d.qpos[r.jq], float).tolist(),
            "joint_qd": np.asarray(d.qvel[r.jv], float).tolist(),
            "hurdle_q": [float(d.qpos[h["q"]]) for h in hs],
            "hurdle_qd": [float(d.qvel[h["v"]]) for h in hs],
            "row": np.asarray(a.target(), float).tolist(),
            "kp": np.asarray(a.kp, float).tolist(), "kd": np.asarray(a.kd, float).tolist(),
            "standing": [a.owner[g] == "hold" for g in groups],
            "hold": np.asarray(a.target(), float).tolist(),
            "race": {"status": STATUS.index(st["status"]), "reason": reason.split(":")[0],
                     "set_xy": None if st["set_xy"] is None else [float(v) for v in st["set_xy"]],
                     "start_move": rel(st["start_move"]), "down_since": rel(st["down_since"]),
                     "cleared": int(st["cleared"]), "knocked": sorted(int(i) for i in st["knocked"]),
                     "progress": float(st["progress"]), "front": float(st["front"]),
                     "time": st["time"], "finish_k": rel(st["finish_k"])}})
    return {"robots": robots, "race": {"race_k0": rel(w.race_k0), "set_k": rel(w.set_k), "gun_k": rel(w.gun_k)}}


__all__ = ["rules", "compose", "chain_of", "fmt_of", "lane_y", "hurdle_name", "robot_names", "robot_prefix",
           "gun_hold_steps", "match_snapshot", "find", "STATUS", "SCHEMA", "SIDES"]
