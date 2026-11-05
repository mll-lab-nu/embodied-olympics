"""javelin: the javelin throw final by robots, a configuration of the shared throwing kit (sports/_kit/throwing).

The four groups of contract ② are kit.throwing.sport (world, actions, referee, observation); this file only builds
the event from sport.toml [spec]: a 500 g javelin with the crossflow model of kit.aero.Slender (the centre of
pressure behind the centre of mass turns the nose down), the runway with its 8 m arc and 28.96 deg sector, the
Unitree G1 (bodies/unitree_g1) holding the javelin at its grip in its right fist, the rules that it is thrown over the
shoulder and along its axis (kit.throwing.style), and the scripted athletes' techniques (techniques.json). The Engineer
track is open robot control with nothing given (sport.toml [modes.low], [seat.low] policies = []): the low level's /spec
has no library of throws and no walking policy (ThrowEvent.walking False: the legs are always under a plan; the rig's
walker is the kit's stand-in, kit/throwing/stand.py). A fall is the fall rule of our sports (D1, [spec] fall_rule); a
trial over the robot's whole-body power cap is a foul (D13, [spec] power: final.json power). The practice player's mode
(/new scene {"practice_player": "strong" | "l1"}, default strong) and, in mode strong, its own side's truth (C3.3):
Javelin.practice_config, Final.observe.
"""
from __future__ import annotations

import dataclasses
import os

from core.sport import Refused
from core.spec import load
from bodies import load_body
from kit import aero, throwing
from kit.throwing import library, robot, stand, style, technique
from skill_api import THROW

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = load(HERE)
S = DECL["spec"]
IMP = S["implement"]

G1 = load_body("unitree_g1")          # sport.toml [body]: the robot library's G1
WALKER = stand.register(G1)           # no walking policy: the rig's walker is the kit's stand-in (never walks)


def rig(model):
    """The library's rig of the G1 in a compiled match model (no hand mounted, no walking policy): its servo and limits
    drive every torque, its self-collision record is kept (sports/_kit/throwing/world.py)."""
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
                       style.Aligned(S["release_axis_max_deg"]),                  # D10
                       style.FacesThrow("torso_link", S["release_chest_max_deg"]))),   # D14
    throws=library.load(os.path.join(HERE, "throws.json")),
    contract=THROW,
    rig=rig,
    fall_rule=S["fall_rule"],                                                     # D1
    power_cap=S["power_cap_kw"],
    power_foul=True,                  # a trial over the power cap is a foul, every athlete's (D13; 2026-10-31, the
                                      # coordinator's call for the user, revocable: False records it only)
    walking=False,                    # no walk command, no handback of the legs (v0.1: [seat.low] policies = [])
    free_after_release=True,          # let go, the robot cannot touch it again: a push after the release gave marks
                                      # its release speed cannot (2026-10-30, the user's decision)
    boss=make_boss if os.path.exists(os.path.join(HERE, "boss.json")) else None)


PP = "practice_player"            # sport.toml [devworld.practice_player]: its opponent name
PP_MODES = ("strong", "l1")       # its modes (practice_player/partner.py MODES): strong (default), l1


def pp_side(cfg, seat) -> dict | None:
    """The practice world's {"opponent", "seat" (the player's), "mode"} when `seat` is the practice player's robot."""
    pr = (cfg.params or {}).get("practice") or {}
    return pr if pr.get("opponent") == PP and seat != pr.get("seat") else None


class Final(throwing.sport.Throws):
    def continuous_score(self):
        """sport.toml [score]: each side's best valid mark / the reference's mark in still air, 0 without one."""
        return self.mark_vs_reference()

    def observe(self, seat, query=None):
        """The kit's observation; on its own trial in a practice world against the practice player in mode strong, the
        practice player's robot (never the player's) also reads its own side's truth (declared: sport.toml
        [devworld.practice_player] truth_state): body.practice_truth, the round's wind (m/s, x down the runway, y
        across) and its own gripper timing error of this trial (s)."""
        out = super().observe(seat, query)
        pr = pp_side(self.cfg, seat)
        if pr and pr.get("mode") == "strong" and self.current is not None and self.on_turn(seat):
            wind, jitter = self.conditions(*self.current)
            out["body"]["practice_truth"] = {"wind": [round(float(w), 4) for w in wind[:2]],
                                             "jitter_s": round(float(jitter), 6)}
        return out


class Javelin(throwing.sport.ThrowSport):
    def spec(self, cfg, seat, match):
        """The kit's /spec; at the low level (open robot control) without the high level's library of throws (the
        platform's skill: toolkit.toml [forbidden]); the practice player's robot learns its mode."""
        out = super().spec(cfg, seat, match)
        if cfg.action_level == "low":
            out.pop("throws")
        pr = pp_side(cfg, seat)
        if pr:
            out["practice_player"] = {"mode": pr["mode"]}
        return out

    def practice_config(self, cfg, seat, opponent, seed, scene, first=None):
        """The kit's practice world; with opponent practice_player, scene {"practice_player": "strong" | "l1"} picks
        its mode (default strong; sport.toml [devworld.practice_player])."""
        scene = dict(scene or {})
        mode = scene.pop("practice_player", "strong")
        if scene or (mode != "strong" and opponent != PP):
            raise Refused(f"scene: only practice_player, with opponent {PP}")
        if mode not in PP_MODES:
            raise Refused('scene practice_player must be "strong" (default) or "l1"')
        out = super().practice_config(cfg, seat, opponent, seed, None, first)
        if opponent != PP:
            return out
        return dataclasses.replace(out, params={**(out.params or {}),
                                                "practice": {"opponent": PP, "seat": seat, "mode": mode}})

    def practice_scene(self, match, seat, scene):
        """/new scene: already applied by practice_config (the practice player's mode is part of the world's config)."""
        return None


SPORT = Javelin(HERE, EVENT, DECL)
SPORT.match = Final
HighLayer = throwing.sport.HighLayer   # the high level's implementation of the skill throw (sport.toml [modes.high])


def reference_match(format="single", level=None, seed=1, perception="truth"):
    """sport.toml [reference] match: one final of the reference (sports/_kit/throwing/validate.py reference_match)."""
    from kit.throwing import validate
    return validate.reference_match(os.path.join(HERE, "plugin.py"), format, level, seed, perception)
