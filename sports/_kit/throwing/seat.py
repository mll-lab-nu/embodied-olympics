"""The low-level toolkit's model files of an event (sport.toml [seat.low] ships them; the sport's seat/toolkit.toml
lists them; a sport test checks they have not drifted from the models the simulator builds):

  seat/robot_only.xml   the robot alone (world.player_model): the library's floating G1, no hand, a site `grip` where
                        the implement is held (the model of the IK library, bodies/control/kinematics.py)
  seat/thrower.xml      the robot holding the implement on flat ground (world.seat_world): the match's physics without
                        the scenery and the air, for rehearsals

Both load their mesh files from bodies/unitree_g1/meshes beside them (the seat's copy of the robot library,
/opt/robot/bodies: the same as the simulator's).

  python3 -m kit.throwing.seat sports/discus/plugin.py      writes sports/discus/seat/robot_only.xml, thrower.xml
"""
from __future__ import annotations

import os
import sys

from kit.throwing.world import player_model, seat_world


def models(ev) -> dict[str, str]:
    """{file name in seat/: its MJCF}."""
    return {"robot_only.xml": player_model(ev.robot, ev.robot_cameras), "thrower.xml": seat_world(ev)}


def main(plugin: str) -> None:
    from core.episode import load_plugin
    here = os.path.join(os.path.dirname(os.path.abspath(plugin)), "seat")
    os.makedirs(here, exist_ok=True)
    for name, xml in models(load_plugin(plugin).ev).items():
        with open(os.path.join(here, name), "w") as f:
            f.write(xml)
        print(os.path.join(here, name))


if __name__ == "__main__":
    main(sys.argv[1])
