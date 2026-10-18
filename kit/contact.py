"""kit.contact: contact events read from MjData, for the referees (who touched what, where, how fast).

A referee only reads events; it never changes the physics (sport rule 2). An event is a dict
{"geom": name of the touching geom, "other": name of the touched geom, "pos": [x, y, z], "speed": closing speed}.
"""
from __future__ import annotations

import mujoco
import numpy as np


def events(model, data, mine: set[int], others: set[int]) -> list[dict]:
    """The contacts of this step between a geom of `mine` and a geom of `others`, in MuJoCo's contact order."""
    out = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in mine and g2 in others:
            g, o = g1, g2
        elif g2 in mine and g1 in others:
            g, o = g2, g1
        else:
            continue
        out.append({"geom": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g),
                    "other": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, o),
                    "pos": [float(x) for x in c.pos], "speed": closing_speed(model, data, g, o)})
    return out


def closing_speed(model, data, g: int, o: int) -> float:
    """The speed of geom g's body relative to geom o's body at g's centre (m/s)."""
    v = np.zeros(6)
    w = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, g, v, 0)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, o, w, 0)
    return float(np.linalg.norm(v[3:] - w[3:]))


def geoms_of(model, body_names) -> set[int]:
    """Every geom of the named bodies."""
    ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in body_names}
    return {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in ids}
