"""The training model: the beach volleyball G1 exactly as the match mounts it (robot.py robot_only_xml(meshes=False):
the library's bodies, joints, inertias, armature 0.01, frictionloss 0.3, foot spheres with friction 0.6, the palms),
without mesh geoms, actuators, the kick's strike boxes and the <option> (mjlab adds its own motors and options).
The foot spheres get names (<side>_foot<k>_collision) so the training config can address them.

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


def training_xml() -> str:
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
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


if __name__ == "__main__":
    out = HERE / "g1_runner_train.xml"
    out.write_text(training_xml())
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(out))
    print(out, "nq", m.nq, "nu", m.nu, "ngeom", m.ngeom, "mass", round(float(m.body_subtreemass[1]), 4))
