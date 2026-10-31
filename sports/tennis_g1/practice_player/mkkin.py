"""Writes practice_player/g1_kin.xml, the practice partner's own model of its robot: the seat toolkit's robot-only G1 with the
match's racket (seat/lib/g1_robot_sim.py robot_xml, self-collision off), its mesh geoms and assets left out (the
kinematic tree, joints, inertias and the racket's sites stay), so that the partner's container needs no meshes; then
checks that its forward kinematics and gravity terms equal the toolkit model's at random poses.

    python3 sports/tennis_g1/practice_player/mkkin.py      (repository root; MuJoCo; a development tool, not used at play)
"""
from __future__ import annotations

import math
import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [REPO, os.path.join(os.path.dirname(HERE), "seat", "lib")]

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402

import g1_robot_sim as RS  # noqa: E402


def strip(xml: str) -> str:
    root = ET.fromstring(xml)
    asset = root.find("asset")
    for el in list(asset):
        if el.tag in ("mesh", "texture", "material"):
            asset.remove(el)
    for parent in root.iter():
        for g in list(parent):
            if g.tag == "geom" and (g.get("mesh") or g.get("type") == "mesh"):
                parent.remove(g)
            elif g.tag == "geom":
                g.attrib.pop("material", None)
    for tag in ("actuator", "sensor", "contact", "keyframe", "equality", "tendon"):
        for el in root.findall(tag):
            root.remove(el)
    for d in root.iter("default"):
        for g in d.findall("geom"):
            g.attrib.pop("material", None)
    return ET.tostring(root, encoding="unicode")


def main():
    xml = RS.robot_xml(0.0, 0.0, math.pi / 2, self_collision=False)
    out = strip(xml)
    m0, m1 = mj.MjModel.from_xml_string(xml), mj.MjModel.from_xml_string(out)
    d0, d1 = mj.MjData(m0), mj.MjData(m1)
    s0 = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_SITE, "hand_center")
    s1 = mj.mj_name2id(m1, mj.mjtObj.mjOBJ_SITE, "hand_center")
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(-0.5, 0.5, m0.nq)
        q[3:7] = [1, 0, 0, 0]
        q[2] = 0.8
        d0.qpos[:] = q
        d1.qpos[:] = q
        mj.mj_forward(m0, d0)
        mj.mj_forward(m1, d1)
        assert np.abs(d0.site_xpos[s0] - d1.site_xpos[s1]).max() < 1e-9
        assert np.abs(d0.qfrc_bias - d1.qfrc_bias).max() < 1e-6
    with open(os.path.join(HERE, "g1_kin.xml"), "w") as f:
        f.write(out)
    print(f"wrote g1_kin.xml ({len(out)} bytes; mass {m1.body_mass.sum():.3f} kg = {m0.body_mass.sum():.3f})")


if __name__ == "__main__":
    main()
