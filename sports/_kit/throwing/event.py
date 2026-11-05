"""A throwing event as data: the implement, the venue, the robot, the wind and the scatter, the scripted athletes'
techniques, and a rule on how the implement is thrown (sports/_kit/throwing/style.py). A sport's plugin builds
one from its sport.toml [spec] and hands it to make_sport (an event is configuration, not a subclass)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from kit.throwing.venue import Venue

PART = 'contype="1" conaffinity="1" condim="3" friction="0.8 0.02 0.002"'
GRIP_INERTIA = 5e-4               # kg m^2, the hammer's grip (see hammer())


@dataclass(frozen=True)
class Implement:
    name: str
    xml: str                          # geoms in the implement's frame (its origin = the centre of mass)
    aero: object                      # a kit.aero model
    spin: float | None                # rad/s about the body z axis, set at the release (discus); None: the hand's
    first_parts: tuple = ()           # geoms that must touch the ground first (javelin: the tip); () = any
    axis: str = "disc"                # disc: the attitude is the plane's; slender: the axis's; ball: none
    flies: str = "implement"          # the body that is measured (air load, release state, landing): hammer "head"
    parts: str = ""                   # more free bodies (worldbody XML) tied to the held one: the hammer's head
    tendon: str = ""                  # what ties them (tendon XML): the hammer's wire
    hits_robot: tuple = ()            # geoms that collide with the robot's body (the hammer's head)
    rest: tuple = ()                  # (x, y): where `flies` lies on the ground as the robot stands ready, in its frame

    def attitude(self, rot, v) -> float | None:
        """Degrees: a disc's plane against horizontal in the plane of flight (= release angle + angle of attack);
        a slender implement's axis above horizontal; None for a ball."""
        if self.axis == "ball":
            return None
        if self.axis == "slender":
            return math.degrees(math.asin(max(-1.0, min(1.0, float(rot[2, 0])))))
        speed = float(np.linalg.norm(v))
        if speed < 1e-9:
            return 0.0
        aoa = math.asin(max(-1.0, min(1.0, -float(v @ rot[:, 2]) / speed)))
        return math.degrees(math.asin(max(-1.0, min(1.0, v[2] / speed))) + aoa)


def disc(name, mass, diameter, thickness, spin_rev_s, aero_model) -> Implement:
    xml = (f'<geom name="{name}" type="cylinder" size="{diameter / 2} {thickness / 2}" mass="{mass}" {PART} '
           f'rgba="0.85 0.86 0.9 1"/><geom type="cylinder" size="{diameter / 4} {thickness / 2 + 0.002}" mass="0" '
           f'contype="0" conaffinity="0" rgba="0.2 0.25 0.6 1"/>')
    return Implement(name, xml, aero_model, 2 * math.pi * spin_rev_s, (), "disc")


def javelin(mass, length, tip_to_cg, diameter, head_length, inertia, aero_model) -> Implement:
    """Along body +x from tail to tip, the frame at the centre of mass; geoms tip (the metal head), shaft, tail."""
    tip, tail = tip_to_cg, tip_to_cg - length
    r = diameter / 2
    xml = (f'<inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia / 100} {inertia} {inertia}"/>'
           f'<geom name="tip" type="capsule" fromto="{tip - head_length + r} 0 0 {tip - r} 0 0" size="{r * 0.8}" '
           f'mass="0" {PART} rgba="0.75 0.75 0.78 1"/>'
           f'<geom name="shaft" type="capsule" fromto="{tail + 0.6} 0 0 {tip - head_length + r} 0 0" size="{r}" '
           f'mass="0" {PART} rgba="0.95 0.9 0.3 1"/>'
           f'<geom name="tail" type="capsule" fromto="{tail + r} 0 0 {tail + 0.6} 0 0" size="{r * 0.6}" mass="0" '
           f'{PART} rgba="0.95 0.9 0.3 1"/>')
    return Implement("javelin", xml, aero_model, None, ("tip",), "slender")


def shot(mass, diameter, aero_model) -> Implement:
    """A solid ball, held against the right palm."""
    xml = f'<geom name="shot" type="sphere" size="{diameter / 2}" mass="{mass}" {PART} rgba="0.35 0.36 0.4 1"/>'
    return Implement("shot", xml, aero_model, None, (), "ball")


def hammer(mass, diameter, length, grip_mass, rest, aero_model) -> Implement:
    """The grip (held across the right palm; with the wire's mass) and the head, a ball, on a wire: a rope (a tendon
    that only pulls) as long as the hammer from the inside of the grip to the far side of the head. Only the head
    touches the robot's body; the wire passes through it. Before the throw the head lies on the ground at `rest`.
    The grip's rotational inertia is GRIP_INERTIA about every axis (a body this light and thin, landing hard, blows
    MuJoCo up; its turning does not matter: the wire pulls at its centre)."""
    r = diameter / 2
    grip = (f'<inertial pos="0 0 0" mass="{grip_mass}" diaginertia="{GRIP_INERTIA} {GRIP_INERTIA} {GRIP_INERTIA}"/>'
            f'<geom name="grip" type="capsule" fromto="0 -0.05 0 0 0.05 0" size="0.012" mass="0" {PART} '
            f'rgba="0.2 0.2 0.22 1"/><site name="wire_grip"/>')
    head = (f'<body name="head" pos="0 0 -5"><freejoint name="head"/><geom name="head" type="sphere" size="{r}" '
            f'mass="{mass - grip_mass}" {PART} rgba="0.55 0.56 0.6 1"/><site name="wire_head"/></body>')
    wire = (f'<spatial name="wire" limited="true" range="0 {length - r:.4f}" solreflimit="0.004 1" width="0.003" '
            f'rgba="0.8 0.8 0.82 1"><site site="wire_grip"/><site site="wire_head"/></spatial>')
    return Implement("hammer", grip, aero_model, None, (), "ball", "head", head, wire, ("head",), tuple(rest))


@dataclass(frozen=True)
class ThrowEvent:
    name: str
    implement: Implement
    venue: Venue
    robot: object                     # kit.throwing.robot.Thrower
    wind_max: float                   # m/s, the round's wind speed is uniform in [0, wind_max]
    jitter_s: float                   # 1 sigma of the gripper's release timing
    rounds: int = 6
    levels: dict = field(default_factory=dict)       # scripted athletes of the single format: level -> technique, tempo;
                                                     # none: no scripted athlete, the seat throws its trials alone
    techniques: dict = field(default_factory=dict)   # name -> kit.throwing.technique.Technique
    style: object = None              # a rule on how it is thrown, judged during the trial (kit.throwing.style)
    throws: tuple = ()                # the high level's library (kit.throwing.library: throws.json)
    contract: object = None           # the skill throw (skilleval.contract.SkillContract: the sport's skill_api.py)
    reference_m: float = 0.0          # the reference's technique in still air (sport.toml [spec]): the score's unit
    rig: object = None                # model -> the robot library's rig of the robot (the sport's plugin): its servo,
                                      # limits and self-collision drive every torque (world.World)
    scene: str = ""                   # the venue's look by default (kit.throwing.scene VARIANTS; "": the kit's DEFAULT),
                                      # set from sport.toml [observation] scene (sport.ThrowSport); visual only
    boss: object = None               # ev -> the BOSS of a boss level (field.Field; None: the sport has none): the
                                      # sport's own, e.g. its plugin's lazy import of a private module
    fall_rule: dict | None = None     # when the robot has fallen (world.FALL_RULE: load_n, load_window_s, tilt_deg,
                                      # pelvis_z_m; world.FallWatch), opt-in (the plugin, from sport.toml); None: any
                                      # part but its feet touching the ground
    power_cap: dict | None = None     # {peak_10ms, sustained_1s} kW (world.POWER_CAP_KW), opt-in (the plugin, from
                                      # sport.toml): the robot's whole-body power metered in each player's trials
                                      # (world.PowerMeter) and recorded with the cap (final.json power), not enforced
    power_foul: bool = False          # opt-in, with power_cap: every trial's power metered (every athlete's world),
                                      # a trial over the cap (either window) a foul (sport.judge)
    robot_cameras: tuple = ()         # the robot's own cameras its athlete sees beside the venue's (opt-in: sport.toml
                                      # [observation] robot_cameras, each {camera = a camera of the robot library's
                                      # model, name, width, height, optional mount = {pos_m, pitch_rad, fovy_deg}: the
                                      # camera moved on its link, world.mount_cameras}; set by sport.ThrowSport); none
                                      # by default
    venue_cameras: bool = True        # the venue's two views (scene.cameras) beside them (opt-out: sport.toml
                                      # [observation] venue_cameras = false)
    free_after_release: bool = False  # from the release on, the robot and the implement do not touch: it flies by its
                                      # state at the release alone (opt-in: the plugin; world.World.let_go); False: the
                                      # robot may still push it
    walking: bool = True              # the low level's walk command and the legs' handback to the walking policy
                                      # (the rig's walker); False: neither (the legs always under a plan, the sport's
                                      # stand until the athlete's own; the rig's walker is a stand-in, stand.py)
