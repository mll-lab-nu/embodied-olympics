"""javelin: the javelin throw final by robots, a configuration of the shared throwing kit (sports/_kit/throwing).

The four groups of contract ② are kit.throwing.sport (world, actions, referee, observation); this file only builds
the event from sport.toml [spec]: a 500 g javelin with the crossflow model of kit.aero.Slender (the centre of
pressure behind the centre of mass turns the nose down), the runway with its 8 m arc and 28.96 deg sector, the
Unitree G1 (bodies/unitree_g1) holding the javelin at its grip across its right palm, the rule that it is thrown over the
shoulder (kit.throwing.style), and the scripted athletes' techniques (techniques.json).
"""
from __future__ import annotations

import os

from core.spec import load
from bodies import load_body
from kit import aero, throwing
from kit.throwing import library, robot, style, technique
from skill_api import THROW

HERE = os.path.dirname(os.path.abspath(__file__))
S = load(HERE)["spec"]
IMP = S["implement"]

G1 = load_body("unitree_g1")          # sport.toml [body]: the robot library's G1


def rig(model):
    """The library's rig of the G1 in a compiled match model (no hand mounted; the walking policy of the walk
    command): its servo and limits drive every torque, its self-collision record is kept (sports/_kit/throwing/world.py)."""
    return G1.rig(model, "", hand=None, walker=throwing.world.WALKER)


EVENT = throwing.ThrowEvent(
    name="javelin",
    implement=throwing.javelin(IMP["mass_kg"], IMP["length_m"], IMP["tip_to_cg_m"], IMP["diameter_m"],
                               IMP["head_length_m"], IMP["pitch_inertia_kg_m2"],
                               aero.Slender(IMP["length_m"], IMP["diameter_m"], **S["aero"])),
    venue=throwing.Venue("arc", S["arc_radius_m"], S["sector_deg"], S["runway_width_m"]),
    robot=robot.thrower("javelin"),
    wind_max=S["wind_max_m_s"],
    jitter_s=S["release_jitter_s"],
    rounds=S["rounds"],
    reference_m=S["reference_m"],
    levels=S["field_levels"],
    techniques=technique.load(os.path.join(HERE, "techniques.json")),
    style=style.OverShoulder(robot.HAND, robot.SHOULDERS[1]),
    throws=library.load(os.path.join(HERE, "throws.json")),
    contract=THROW,
    rig=rig)


class Final(throwing.sport.Throws):
    def continuous_score(self):
        """sport.toml [score]: each side's best valid mark / the reference's mark in still air, 0 without one."""
        return self.mark_vs_reference()


SPORT = throwing.make_sport(HERE, EVENT, Final)
HighLayer = throwing.sport.HighLayer   # the high level's implementation of the skill throw (sport.toml [modes.high])


def reference_match(format="single", level=None, seed=1, perception="truth"):
    """sport.toml [reference] match: one final of the reference (sports/_kit/throwing/validate.py reference_match)."""
    from kit.throwing import validate
    return validate.reference_match(os.path.join(HERE, "plugin.py"), format, level, seed, perception)
