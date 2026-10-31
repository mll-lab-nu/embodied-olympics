"""javelin: the javelin throw final by robots, a configuration of the shared throwing kit (sports/_kit/throwing).

The four groups of contract ② are kit.throwing.sport (world, actions, referee, observation); this file only builds
the event from sport.toml [spec]: a 500 g javelin with the crossflow model of kit.aero.Slender (the centre of
pressure behind the centre of mass turns the nose down), the runway with its 8 m arc and 28.96 deg sector, the
Unitree G1 (bodies/unitree_g1) holding the javelin at its grip in its right fist, the rules that it is thrown over the
shoulder and along its axis (kit.throwing.style), and the scripted athletes' techniques (techniques.json). The Engineer track is open
robot control (sport.toml [modes.low]): the low level's /spec has no library of throws, the walking policy is FALCON on
the legs only, and each seat's use of it is recorded (final.json walker_usage, not scored). A fall is the fall rule of
our sports (D1, [spec] fall_rule); a trial over the robot's whole-body power cap is a foul (D13, [spec] power: final.json power).
"""
from __future__ import annotations

import os

from core.spec import load
from bodies import load_body
from bodies.control.opencontrol import walker_usage
from kit import aero, throwing
from kit.throwing import library, robot, style, technique
from skill_api import THROW

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = load(HERE)
S = DECL["spec"]
IMP = S["implement"]

G1 = load_body("unitree_g1")          # sport.toml [body]: the robot library's G1
WALKER = DECL["modes"]["low"]["walker"]   # the walk command's policy: FALCON on the legs only
WALK_POLICY = ("FALCON on the legs only (MIT; trained on the 29-joint G1 with arm motions and forces on the hands; "
               "bodies/unitree_g1 falcon.py, body.toml [walk.falcon]): the waist and the arms stay yours while it walks; "
               "optional: whether you use it is recorded (final.json walker_usage), not scored; a walk command hands "
               "planned legs back to it first (0.3 s blend, then it holds still until the robot is stable)")


def rig(model):
    """The library's rig of the G1 in a compiled match model (no hand mounted; the optional walking policy of the walk
    command): its servo and limits drive every torque, its self-collision record is kept (sports/_kit/throwing/world.py)."""
    return G1.rig(model, "", hand=None, walker=WALKER)


def techniques() -> dict:
    """techniques.json (the field's and the high level's techniques: private_official, sport.toml [package]); a
    practice tree has none (its worlds have no field, its low level no library): the field then refuses to start."""
    path = os.path.join(HERE, "techniques.json")
    return technique.load(path) if os.path.exists(path) else {}


def make_boss(ev):
    """Level 4, the BOSS (boss.py and its data, private_official: sport.toml [package], lazy_private): imported only
    when the official sim's field builds it; a practice tree has neither (its worlds have no field)."""
    from boss import Boss
    return Boss(ev)


EVENT = throwing.ThrowEvent(
    name="javelin",
    implement=throwing.javelin(IMP["mass_kg"], IMP["length_m"], IMP["tip_to_cg_m"], IMP["diameter_m"],
                               IMP["head_length_m"], IMP["pitch_inertia_kg_m2"],
                               aero.Slender(IMP["length_m"], IMP["diameter_m"], **S["aero"])),
    venue=throwing.Venue("arc", S["arc_radius_m"], S["sector_deg"], S["runway_width_m"]),
    robot=robot.thrower("javelin_fist"),
    wind_max=S["wind_max_m_s"],
    jitter_s=S["release_jitter_s"],
    rounds=S["rounds"],
    reference_m=S["reference_m"],
    levels=S["field_levels"],
    techniques=techniques(),
    style=style.Rules((style.OverShoulder(robot.HAND, robot.SHOULDERS[1], S["release_arm_min_deg"]),   # D6
                       style.Aligned(S["release_axis_max_deg"]))),                # D10
    throws=library.load(os.path.join(HERE, "throws.json")),
    contract=THROW,
    rig=rig,
    fall_rule=S["fall_rule"],                                                     # D1
    power_cap=S["power_cap_kw"],
    power_foul=True,                  # a trial over the power cap is a foul, every athlete's (D13; 2026-10-31, the
                                      # coordinator's call for the user, revocable: False records it only)
    free_after_release=True,          # let go, the robot cannot touch it again: a push after the release gave marks
                                      # its release speed cannot (2026-10-30, the user's decision)
    boss=make_boss if os.path.exists(os.path.join(HERE, "boss.json")) else None)


class Final(throwing.sport.Throws):
    def __init__(self, ev, cfg):
        self.walked = {}                  # seat -> its trials' walker_usage (the match record, not the state digest)
        super().__init__(ev, cfg)

    def record(self, nx, r, how: dict | None = None) -> dict:
        seat = self.who[nx[1]]
        if seat in self.bib:              # a player's trial (the scripted athletes throw in their own world)
            self.walked.setdefault(seat, []).append(walker_usage(self.W.arb))
        return super().record(nx, r, how)

    def final_fields(self):
        """The kit's fields and, per seat, whether its robot used the walking policy (bodies/control/opencontrol.py
        walker_usage per trial; docs/construction_zh.md P2: recorded, not scored)."""
        return {**super().final_fields(), "walker_usage": {s: {"used": any(u["used"] for u in t), "trials": t}
                                                           for s, t in self.walked.items()}}

    def continuous_score(self):
        """sport.toml [score]: each side's best valid mark / the reference's mark in still air, 0 without one."""
        return self.mark_vs_reference()


class Javelin(throwing.sport.ThrowSport):
    def spec(self, cfg, seat, match):
        """The kit's /spec with the walking policy this event uses; at the low level (open robot control) without the
        high level's library of throws (the platform's skill: toolkit.toml [forbidden])."""
        out = super().spec(cfg, seat, match)
        out["robot"]["walk"].update(walker=WALKER, policy=WALK_POLICY)
        if cfg.action_level == "low":
            out.pop("throws")
        return out


SPORT = Javelin(HERE, EVENT, DECL)
SPORT.match = Final
HighLayer = throwing.sport.HighLayer   # the high level's implementation of the skill throw (sport.toml [modes.high])


def reference_match(format="single", level=None, seed=1, perception="truth"):
    """sport.toml [reference] match: one final of the reference (sports/_kit/throwing/validate.py reference_match)."""
    from kit.throwing import validate
    return validate.reference_match(os.path.join(HERE, "plugin.py"), format, level, seed, perception)
