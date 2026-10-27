#!/usr/bin/env python3
"""Provenance of the Booster T2 entry (bodies/booster_t2/): Booster Robotics' booster_assets
robots/T2/T2_31dof/T2_31dof.xml (BSD-3-Clause, commit 12a97516f57469078707afb587a5f84c1cb110d1) -> model.xml, meshes_fine/
(the vendor's meshes, unchanged, not in git) and meshes/ (decimated copies to 6 % of the faces, in git). bodies/vendor_body.py make_model
lists the changes (lights, floor, sensors, the vendor's actuators and <option> dropped; collision geoms become robot
geoms, contype 4 / conaffinity 0). Kinematics, inertias, joint ranges and armature are the vendor's, unchanged.

    git clone https://github.com/BoosterRobotics/booster_assets && git -C booster_assets checkout 12a97516f574
    python -I tools/make_model.py booster_assets          (needs numpy, trimesh, fast-simplification)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1]))
from bodies.vendor_body import make_model  # noqa: E402

if __name__ == "__main__":
    print(make_model(HERE, Path(sys.argv[1]) / "robots" / "T2" / "T2_31dof" / "T2_31dof.xml", decimate=0.06))
