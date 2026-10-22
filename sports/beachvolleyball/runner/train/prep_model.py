"""The training model: the beach volleyball G1 exactly as the match mounts it (robot.py robot_only_xml(meshes=False):
the library's bodies, joints, inertias, armature 0.01, frictionloss 0.3, foot spheres with friction 0.6, the palms),
without mesh geoms, actuators, the kick's strike boxes and the <option> (mjlab adds its own motors and options).
The foot spheres get names (<side>_foot<k>_collision) so the training config can address them; each leg's thigh,
shin and ankle get a capsule around the match's collision hull (<side>_<link>_leg_collision, collisions off here: the
training config switches the legs' self-collision on in phase 3).

    python sports/beachvolleyball/runner/train/prep_model.py      # (repository root; mujoco 3.3.7 + numpy)
    -> sports/beachvolleyball/runner/train/g1_runner_train.xml
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parents[1]
sys.path[:0] = [str(SPORT), str(SPORT.parents[1])]

import robot as RB  # noqa: E402


LEG_LINKS = ("hip_yaw_link", "knee_link", "ankle_pitch_link")   # thigh, shin, ankle: what the legs hit each other with


def leg_capsules() -> dict:
    """{body: (fromto, radius)}: a capsule around each leg link's collision hull (the match's model: robot.py with
    meshes), in the body's frame: axis by PCA of the hull's vertices, radius their largest distance from it."""
    import mujoco
    import numpy as np
    m = mujoco.MjModel.from_xml_string(RB.robot_only_xml(meshes=True))
    out = {}
    for side in ("left", "right"):
        for link in LEG_LINKS:
            b = m.body(f"{side}_{link}").id
            g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                     and (m.geom_contype[g] or m.geom_conaffinity[g]))
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            v = v @ R.reshape(3, 3).T + m.geom_pos[g]
            c = v.mean(0)
            a = np.linalg.svd(v - c)[2][0]
            t = (v - c) @ a
            r = float(np.linalg.norm((v - c) - np.outer(t, a), axis=1).max())
            lo, hi = t.min() + r, t.max() - r
            if hi < lo:
                lo = hi = 0.5 * (t.min() + t.max())
            out[f"{side}_{link}"] = (np.r_[c + lo * a, c + hi * a], r)
    return out


def training_xml(leg_collision: bool = True) -> str:
    root = ET.fromstring(RB.robot_only_xml(meshes=False))
    for tag in ("actuator", "option", "keyframe", "sensor", "contact"):
        for el in root.findall(tag):
            root.remove(el)
    for parent in root.iter():
        for g in [c for c in parent if c.tag == "geom" and (c.get("name") or "").endswith("_foot_strike")]:
            parent.remove(g)
    for body in root.iter("body"):
        name = body.get("name") or ""
        if name.endswith("_ankle_roll_link"):
            side = name.split("_")[0]
            k = 0
            for g in body.findall("geom"):
                if g.get("class", "").endswith("foot"):
                    k += 1
                    g.set("name", f"{side}_foot{k}_collision")
            assert k == 4, name
    if leg_collision:                        # the legs' self-collision (runner_task phase 3 switches it on)
        caps = leg_capsules()
        for body in root.iter("body"):
            if body.get("name") in caps:
                ft, r = caps[body.get("name")]
                ET.SubElement(body, "geom", name=body.get("name").replace("_link", "") + "_leg_collision",
                              type="capsule", fromto=" ".join(f"{x:.5f}" for x in ft), size=f"{r:.5f}",
                              contype="0", conaffinity="0", density="0", group="3")
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


if __name__ == "__main__":
    out = HERE / "g1_runner_train.xml"
    out.write_text(training_xml())
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(out))
    print(out, "nq", m.nq, "nu", m.nu, "ngeom", m.ngeom, "mass", round(float(m.body_subtreemass[1]), 4))
    import numpy as np
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
    L = [g for g, n in enumerate(names) if n.startswith("left_") and n.endswith("_leg_collision")]
    R = [g for g, n in enumerate(names) if n.startswith("right_") and n.endswith("_leg_collision")]
    fr = np.zeros(6)
    gap = min(mujoco.mj_geomDistance(m, d, a, b, 1.0, fr) for a in L for b in R)
    print("left-right leg capsule clearance at the stand pose (m):", round(float(gap), 4))
