"""tennis_g1's rackets on the Unitree G1, mounted by the sport itself (no bodies/hands entry: a new file there would
change every other sport's toolkit hash and task lock, framework trap T22). The match's world (sim/g1world.py) and your
robot-only simulator (g1_robot_sim.py) both mount through this file, so they are the same robot.

    import g1_racket
    info = g1_racket.mount(scene_root, "A_", (x, y, 0.0), yaw, racket="tennis_racket_athlete")

What mount does, with the robot library's own pieces only (bodies/unitree_g1 body.py, bodies/selfcollision.py):
  1. the G1 into the scene as the library mounts it, without a hand and without its self-collision pairs
     (B.mount(..., hand=None, self_collision=False));
  2. the racket (rackets/<racket>.xml: a body "hand" in the library's hand-mount frame) appended under the robot's
     <prefix><arm>_mount, its names prefixed <prefix>hand_, every geom part of the robot (contype 4 / conaffinity 0:
     it touches the world, the net, the floor, never another robot; the ball is the sport's), as the library does
     with a hand's non-contact geoms;
  3. the robot's self-collision pairs planned on the whole scene with the library's planner and declaration
     (bodies/selfcollision.py plan(scene, body.toml [self_collision], prefix)): the racket body hangs below the arm and
     matches no part, so the planner takes it as the arm's TOOL, exactly as for a library hand: tool x its own arm
     (tool_own_arm), tool x trunk and legs (tool_body), tool x the other arm (arm_arm); then added as <pair>s
     (SC.add_pairs). The robot's rig then finds its pairs by the same tag (<prefix>selfcol).
The rackets (rackets/*.xml; each file's header gives its sources):
  tennis_racket_athlete  the ATHLETE G1 tennis robot's racket on its 3D-printed connector (arXiv 2610.13572): the
                         match's (the owner, 2026-10-21 16:20)
  tennis_racket_junior   a 23 in junior racket (ITF Appendix VIII's racket for the red court)
  tennis_racket          an adult 27 in racket
"""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
RACKETS = HERE / "rackets"
SITE = "center"                      # the strings' centre / sweet spot: local +x the face normal
TIP = "tip"


def racket_body(racket: str, prefix: str) -> ET.Element:
    """The racket's body "hand" from rackets/<racket>.xml, renamed <prefix>hand / <prefix>hand_<name>, every geom
    part of the robot (contype 4, conaffinity 0)."""
    root = ET.parse(RACKETS / f"{racket}.xml").getroot()
    body = copy.deepcopy(root.find("worldbody").find("body"))
    for el in body.iter():
        if el.tag == "body" and el.get("name") == "hand":
            el.set("name", prefix + "hand")
        elif el.get("name") is not None:
            el.set("name", f"{prefix}hand_{el.get('name')}")
        if el.tag == "geom":
            el.set("contype", "4")
            el.set("conaffinity", "0")
    return body


def mount(scene: ET.Element, prefix: str, pos, yaw: float, racket: str, arm: str = "right", lod: str = "standard",
          self_collision: bool = True, **kw) -> dict:
    """One G1 holding `racket` on its `arm` wrist into a scene's XML tree (module docstring); returns the library's
    mount info with the racket's names and the self-collision plan."""
    from bodies import load_body
    from bodies import selfcollision as SC
    B = load_body("unitree_g1")
    info = B.mount(scene, prefix, pos, yaw, hand=None, arm=arm, lod=lod, self_collision=False, **kw)
    m = next(b for b in scene.iter("body") if b.get("name") == f"{prefix}{arm}_mount")
    m.append(racket_body(racket, prefix))
    plan = None
    if self_collision:
        plan = SC.plan(scene, B.decl["self_collision"], prefix=prefix)
        SC.add_pairs(scene, plan)
    info.update(SC.info(plan))
    info.update(hand=prefix + "hand", tool_site=f"{prefix}hand_{SITE}", tip_site=f"{prefix}hand_{TIP}",
                racket=racket)
    return info


def racket_pairs(plan) -> list:
    """The plan's pairs that involve the racket (rule, geom1, geom2)."""
    return [(r, g1, g2) for g1, g2, _b1, _b2, r in plan.pairs if "hand_" in g1 or "hand_" in g2]


def describe(racket: str) -> str:
    return ET.parse(RACKETS / f"{racket}.xml").getroot().get("model", racket)


if __name__ == "__main__":                        # a check: python g1_racket.py [racket]
    import sys
    r = sys.argv[1] if len(sys.argv) > 1 else "tennis_racket_athlete"
    root = ET.fromstring('<mujoco><compiler angle="radian" autolimits="true"/><default/><asset/><worldbody/>'
                         '</mujoco>')
    inf = mount(root, "A_", (0.0, 0.0, 0.0), math.pi / 2, r)
    rp = racket_pairs(inf["selfcol_plan"])
    print(r, "pairs", inf["selfcol_pairs"], "racket pairs", len(rp), sorted({x[0] for x in rp}))
