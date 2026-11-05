"""One trial in MuJoCo, one control step (10 ms) at a time: the robot stands ready where the athlete placed it, follows
the athlete's plans (rows of joint targets, one per control step), lets go of the implement at a plan's release time,
and the implement flies (gravity + kit.aero in the round's wind) until it first touches the ground. The robot must stay
on its feet and behind the foul line until SETTLE_S after the landing. A trial ends then; at once on a fall or a touch
beyond the line; at TRIAL_CAP_S without a release; or FLIGHT_CAP_S after the release if the implement never lands
("lost").

The robot is the robot library's Unitree G1 (bodies/unitree_g1, mounted without a hand; robot.py) and every motor
torque goes through the library's arbiter (bodies/control/arbiter.py) and servo: a plan is the arbiter's plan of all
three joint groups (rows held over their 10 ms step, the agent's gains, clipped only at the simulator's stability
bound, optional joint speeds and torques), its limits and the motors' torque-speed curves are the library's; physics steps of the body's own
(body.toml [controller.step]: 1 ms, 10 per control step). Standing ready, the robot holds its stand (a one-row plan of
the sport's, at READY_GAINS) for the arbiter's plan interval before the whistle, so the athlete may plan at once.

The model: venue (its only solid part: the shot put's stop board) + robot + implement (the hammer: grip, wire and
head) (+ the visual-only dressing of scene.py), the implement welded to the hand. Collisions by the library's bits:
the robot's body (contype 4) meets the ground, the stop board and the hammer's head; its feet (contype 1) meet them and
the implement. The world only reports physical facts (the release state, the first contact, how far beyond the foul
line the robot touched the ground and which part touched it there first, its fall: by the event's fall rule if it
has one, FallWatch, else which part other than its feet touched the ground first; the body's sensors, what the event's
rule on the throw watches: style.py; whether MuJoCo had to reset a blown-up model; the robot's whole-body power,
PowerMeter, if on); the referee (venue.py, style.py) judges them. Every time limit, and the release's and the fall's
time, runs on the trial's own clock (from the whistle, begin(); a stance does not reset it). A scripted athlete's
trial and the offline search (optimize.py) run the same steps through throw().
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from bodies import selfcollision as SC
from bodies.control.arbiter import Arbiter
from kit import aero, contact, grip, timeline
from kit.throwing import robot as R, venue as rules

BODY = R.BODY
DT = BODY.dt / BODY.substeps                                  # the body's physics step
SUBSTEPS = BODY.substeps                                      # physics steps per control step
RATE_HZ = round(1.0 / BODY.dt)
LL = BODY.decl["lowlevel"]
MAX_ROWS = int(LL["max_rows"])
GROUPS = ["legs", "waist", "arms"]
WALKER = "falcon"                 # the walking policy of the walk command: the robot library's rig(walker=...) (2026-10-09)
WALKERS = {                      # what /spec robot.walk says of each (bodies/unitree_g1 body.toml)
    "unitree": "Unitree's walking policy (unitree_rl_gym; bodies/unitree_g1 body.toml [walk])",
    "falcon": "FALCON (MIT; trained on the 29-joint G1 with arm motions and forces on the hands; bodies/unitree_g1 "
              "falcon.py, body.toml [walk.falcon])",
}
SETTLE_S = 1.0                    # after the landing, the robot must stand this long (only its feet on the ground)
TRIAL_CAP_S = 60.0                # a trial without a release ends here (a failure; TR 25.17: one minute)
FLIGHT_CAP_S = 15.0
READY_S = 6.0                     # the robot stands this long in its stand before the first trial (once): at rest by
                                  # then (every joint < 1e-4 rad/s), so a trial starts from rest whenever the plan comes
HIDDEN = [0.0, 0.0, -50.0]
BLOWUP = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)
BLOWUP_I = np.array([int(w) for w in BLOWUP])   # their rows of MjData.warning (one array read per step)
HELD = "heldcol"                  # the held implement's contact pairs with the robot: <HELD>_<i> (held_pairs)
GROUND = 'friction="0.8 0.02 0.002" conaffinity="7"'        # the robot's body (4), its feet and the implement (1)
FREE = 2                          # the let-go implement's contype (ThrowEvent.free_after_release): the ground's alone
OFF = 1e3                         # m: the gap of its pairs with the robot then: found, never pushing (MuJoCo includes
                                  # a contact within margin - gap)
# the visual scale: MuJoCo's near and far planes and the sun's shadow box are relative to <statistic extent> (20 m):
# near 0.25 m, far 400 m, the sun's shadows within 60 m of the circle (a smaller box speckles them)
# elliptic friction cones: the same trial in every direction (pyramidal ones favour the axes)
OPTION = f'<option timestep="{DT}" integrator="implicitfast" cone="elliptic"/>'
SEAT_MESHES = "bodies/unitree_g1/meshes"  # the seat's models load their meshes from its copy of the robot library
POWER_CAP_KW = {"peak_10ms": 2.7, "sustained_1s": 1.0}   # the G1's whole-body power cap (2026-10-23, shared by our G1
# sports: baseball, beach volleyball, javelin): PowerMeter's peak and sustained power. Estimates from the G1's battery
# (13S, 46.8 V nominal, 421 Wh; an assumed high-rate pack gives about 4 kW electric, about 75 % of it mechanical), not
# Unitree's specifications. The scripted athletes' and the BOSS's techniques keep under it (sports/_kit_offline/
# throwing/optimize.py Guard, boss.py table); a player's power is audited and recorded only, never enforced
POWER_WINDOWS_S = {"peak_10ms": 0.01, "sustained_1s": 1.0}
FALL_RULE = {"load_n": 82.0, "load_window_s": 0.1, "tilt_deg": 60.0, "pelvis_z_m": R.FALL_Z}   # the fall rule our G1
# sports (baseball, beach volleyball, javelin) share (2026-10-23; FallWatch), opt-in (a sport's ThrowEvent.fall_rule);
# without it any part of the robot but its feet touching the ground is a fall


class PowerMeter:
    """The robot's whole-body mechanical power over a trial (recorded only, never enforced): every physics step the
    positive power P+ = sum over its motor joints of max(tau * qdot, 0), tau = the joint's actuator force
    (qfrc_actuator: the servo's torque) and qdot its speed after the step (implicitfast: the step's work is
    tau . qvel_new * dt); regenerative (negative) power is not counted. summary(): the largest mean of P+ over
    POWER_WINDOWS_S (any window of physics steps in the trial; a trial shorter than a window: its mean), in kW."""

    def __init__(self, vadr):
        self.vadr = np.asarray(vadr)
        self.n = {k: max(1, round(s / DT)) for k, s in POWER_WINDOWS_S.items()}
        self.reset()

    def reset(self) -> None:
        self.p: list[float] = []

    def update(self, d) -> None:
        p = d.qfrc_actuator[self.vadr] * d.qvel[self.vadr]
        self.p.append(float(p[p > 0.0].sum()))

    def summary(self) -> dict:
        """{peak_10ms, sustained_1s: the largest window mean of P+ in kW (3 decimals)}; 0 for a trial of no step."""
        x = np.asarray(self.p)
        c = np.concatenate([[0.0], np.cumsum(x)])
        out = {}
        for k, n in self.n.items():
            n = min(n, len(x))
            out[k + "_kw"] = round(float(((c[n:] - c[:-n]) / n).max()) / 1e3, 3) if n else 0.0
        return out


class FallWatch:
    """The fall rule (FALL_RULE; a sport's ThrowEvent.fall_rule), watched every physics step of a trial: the robot has
    fallen when its parts other than its feet carry more than load_n of the ground's load (the normal force of their
    contacts with the ground and the venue's solid parts) on average over load_window_s, when its torso (the z axis of
    torso_link) tilts more than tilt_deg from vertical, or when its pelvis is lower than pelvis_z_m. A lighter touch is
    no fall (a touch of the foul line or beyond it is judged apart, at any force: World.stepped)."""

    def __init__(self, model, pelvis: int, rule: dict):
        self.rule = rule
        self.load = np.zeros(max(1, round(rule["load_window_s"] / DT)))
        self.cos = math.cos(math.radians(rule["tilt_deg"]))
        self.torso, self.pelvis = model.body("torso_link").id, pelvis
        self.reset()

    def reset(self) -> None:
        self.load[:] = 0.0
        self.i, self.part = 0, None

    def __call__(self, d, load: float, part: str | None, t: float) -> dict | None:
        """One step: the load on the parts other than the feet (N) and the part carrying most of it (None: none
        touches). The fall (the part, the time, why), or None."""
        r = self.rule
        self.load[self.i % len(self.load)] = load
        self.i += 1
        self.part = part or self.part
        if (mean := float(self.load.sum()) / self.load.size) > r["load_n"]:   # = mean() to the bit, less overhead
            return {"part": self.part, "t": t, "why": f"its {self.part} and its other parts but the feet carried "
                    f"{mean:.0f} N of the ground's load over {r['load_window_s']:g} s (more than {r['load_n']:g} N)"}
        if (c := float(d.xmat[self.torso][8])) < self.cos:
            return {"part": "torso_link", "t": t, "why": f"its torso tilted "
                    f"{math.degrees(math.acos(max(-1.0, c))):.2f} deg from vertical (more than {r['tilt_deg']:g})"}
        if (z := float(d.xpos[self.pelvis][2])) < r["pelvis_z_m"]:
            return {"part": "pelvis", "t": t, "why": f"its pelvis was {z:.3f} m high (below {r['pelvis_z_m']:g} m)"}
        return None


# The ready stand's gains are the kit's own (a platform stance, unchanged since g1-5): bounded per group by these
# numbers, the values the arbiter's estimated gain caps had then. They are not caps on the athlete's gains (those are
# any non-negative values, #417 option 4', kp clipped only at the simulator's stability bound: the arbiter's kp_max,
# bodies/gainbound.py; kd has none, the damping is implicit); the open-loop stand needs them (at Unitree's deployment gains, ankle pitch 40, the G1
# does not stand still).
READY_KP_BOUND = {"legs": 1000.0, "waist": 500.0, "arms": 400.0}
READY_KD_BOUND = {"legs": 20.0, "waist": 15.0, "arms": 10.0}


def default_gains() -> tuple[np.ndarray, np.ndarray]:
    """The gains a plan without its own runs at (the ready stand's): each motor's stiffness reaching its peak torque at
    0.1 rad, damping 3 % of it, within READY_KP_BOUND / READY_KD_BOUND per group."""
    kp_cap = np.concatenate([[READY_KP_BOUND[g]] * len(R.GROUPS[g]) for g in GROUPS])
    kd_cap = np.concatenate([[READY_KD_BOUND[g]] * len(R.GROUPS[g]) for g in GROUPS])
    kp = np.minimum([j.torque / 0.1 for j in R.joints()], kp_cap)
    return kp, np.minimum(0.03 * kp, kd_cap)


def gain_bounds() -> tuple[np.ndarray, np.ndarray]:
    """The arbiter's kp_max / kd_max in the columns' order: the simulator's numerical-stability bound at the physics
    step (bodies/gainbound.py, body.toml [lowlevel.stability]): kp 4 I / h^2; kd none (inf) with the damping
    integrated implicitly ([controller] pd_damping), else 2 I / h."""
    S = LL["stability"]
    keys = [R.short(R.JOINTS[i]) for g in GROUPS for i in R.GROUPS[g]]
    I = np.array([float(S["inertia_kg_m2"][k]) for k in keys])
    implicit = R.BODY.decl["controller"].get("pd_damping") == "implicit"
    return 4.0 * I / (DT * DT), (np.full(len(I), np.inf) if implicit else 2.0 * I / DT)


READY_GAINS = default_gains()


PLAIN = """<texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.72 0.92" rgb2="0.93 0.96 1" width="256" height="256"/>
    <texture name="grass" type="2d" builtin="flat" rgb1="0.33 0.56 0.29" mark="random" random="0.25"
             markrgb="0.29 0.5 0.25" width="512" height="512"/>
    <material name="grass" texture="grass" texrepeat="150 150" specular="0"/>"""   # the sky and grass without dressing


SUN = ('<light directional="true" pos="0 0 30" dir="0.35 0.45 -1" diffuse="0.86 0.84 0.78" specular="0.25 0.25 0.25"'
       '\n           castshadow="true"/>')        # the key light without dressing (a dressing brings its own)


def world_xml(ev, dressing: tuple = ("", "", {})) -> str:
    """The model; `dressing` = (asset XML, worldbody XML, texture files[, touch-up]) of what the venue looks like
    (scene.dressing: visual only; its asset XML has the sky and the grass, else PLAIN's; its worldbody its key light,
    else SUN; the touch-up, called on the finished model, changes only how it looks)."""
    imp, board = ev.implement, rules.board_xml(ev.venue)
    root = ET.fromstring(f"""<mujoco model="{ev.name}">
  <compiler angle="radian" autolimits="true"/>
  {OPTION}
  <visual><global offwidth="1280" offheight="800"/><headlight ambient="0.28 0.28 0.3" diffuse="0.2 0.2 0.2"/>
    <map znear="0.0125" zfar="20" shadowclip="2" haze="0.3"/><quality shadowsize="8192" offsamples="8"/>
    <rgba haze="0.8 0.86 0.94 1"/></visual>
  <statistic extent="20" center="0 0 0"/>
  <asset>
    {dressing[0] or PLAIN}
  </asset>
  <worldbody>
    {'' if dressing[0] else SUN}
    <geom name="ground" type="plane" size="300 300 0.1" material="grass" {GROUND}/>
    {dressing[1]}
    {board}
    <body name="implement" pos="0 0 -5"><freejoint name="implement"/>{imp.xml}</body>
    {imp.parts}
  </worldbody>
  <tendon>{imp.tendon}</tendon>
</mujoco>""")
    for g in root.iter("geom"):
        if g.get("name") in imp.hits_robot:
            g.set("conaffinity", "5")                       # the hammer's head meets the robot's body
    BODY.mount(root, "", (0.0, 0.0, 0.0), 0.0, hand=None)
    mount_cameras(root, ev.robot_cameras)
    r = ev.robot
    held_pairs(root, imp, r.hand)
    ET.SubElement(root, "equality").append(ET.fromstring(grip.weld_xml("grip", r.hand, "implement", r.grip_pos,
                                                                        r.grip_quat)))
    if len(dressing) > 3 and dressing[3]:
        dressing[3](root)
    return ET.tostring(root, encoding="unicode")


def held_pairs(root: ET.Element, imp, hand: str) -> SC.Plan:
    """The held implement against the robot (the robot library's rule 1: a tool in the hand touches the body; the
    implement is welded to the hand, not a part of the robot's tree, so the robot's own plan does not pair it): pairs
    as the library's (bodies/selfcollision.py add_pairs, its stiffness) between each collision geom of the implement and
    each geom of the robot's own pairs (body, legs, both arms), but those of the hand that holds it and of the link one
    joint above (selfcollision.py's exclusion of a tool and the two nearest rigid groups of its own arm: they overlap
    at the grip by design). The hammer's head meets the robot by its collision bits already (imp.hits_robot); its
    wire is a tendon (no contact). Without the robot's pairs (self_collision=False) there are none."""
    parent = {c: b for b in root.iter("body") for c in b.findall("body")}
    hb = next(b for b in root.iter("body") if b.get("name") == hand)
    own = (hand, parent[hb].get("name"))
    owner = {g.get("name"): b.get("name") for b in root.iter("body") for g in b.findall("geom") if g.get("name")}
    contact = root.find("contact")
    robot = sorted({p.get(k) for p in ([] if contact is None else contact.findall("pair"))
                    if SC.is_tag(p.get("name"), "selfcol") for k in ("geom1", "geom2")})
    held = [g.get("name") for g in next(b for b in root.iter("body") if b.get("name") == "implement").iter("geom")
            if g.get("contype", "1") != "0" and g.get("name") not in imp.hits_robot]
    plan = SC.Plan(HELD, excluded=[("implement", b, "the hand that holds it and the link one joint above: they overlap "
                                                    "at the grip by design") for b in own] if robot else [])
    plan.pairs = [(a, g, "implement", owner[g], "implement_body") for a in held for g in robot if owner[g] not in own]
    SC.add_pairs(root, plan)
    return plan


def mount_cameras(root: ET.Element, cams) -> None:
    """The robot cameras' optional mounts (ThrowEvent.robot_cameras: mount = {pos_m: where on the link its body is
    fixed on, pitch_rad: down from the link's x axis, fovy_deg}): the camera's body moved there, the camera at its
    origin with that field of view (e.g. the real G1's D435i colour camera for the library's head_left)."""
    for c in cams:
        mt = c.get("mount")
        if not mt:
            continue
        cam = next(e for e in root.iter("camera") if e.get("name") == c["camera"])
        body = next(b for b in root.iter("body") if any(e is cam for e in b))
        p = float(mt.get("pitch_rad", 0.0))
        body.set("pos", " ".join(repr(float(x)) for x in mt["pos_m"]))
        body.set("quat", " ".join(repr(x) for x in (math.cos(p / 2), 0.0, math.sin(p / 2), 0.0)))
        cam.set("pos", "0 0 0")
        if "fovy_deg" in mt:
            cam.set("fovy", repr(float(mt["fovy_deg"])))


def player_model(robot, cams=()) -> str:
    """The robot alone, the model a low-level player gets (/spec robot.mjcf, the seat's robot_only.xml): the library's
    floating G1 without a hand (BODY.robot_only_xml; its mesh files from the seat's copy of the robot library,
    SEAT_MESHES beside it), its cameras' mounts (cams: ThrowEvent.robot_cameras) and a site `grip` where the implement
    is held."""
    root = ET.fromstring(BODY.robot_only_xml(hand=None, fixed_base=False, meshdir=SEAT_MESHES))
    mount_cameras(root, cams)
    hand = next(b for b in root.iter("body") if b.get("name") == robot.hand)
    ET.SubElement(hand, "site", name="grip", pos=" ".join(f"{x:g}" for x in robot.grip_pos),
                  quat=" ".join(f"{x:g}" for x in robot.grip_quat))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def seat_world(ev) -> str:
    """The match's model without the scenery and the air (the low-level toolkit's thrower.xml, for rehearsals): the
    robot holding the implement on flat ground with the venue's solid parts (the shot put's stop board), the hold a
    weld `grip` (MjData.eq_active of it = 0 lets go); its mesh files from SEAT_MESHES beside it."""
    root = ET.fromstring(world_xml(ev))
    root.find("compiler").set("meshdir", SEAT_MESHES)
    for m in root.iter("mesh"):
        m.set("file", m.get("file").rsplit("/", 1)[-1])
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def names(xml: str) -> list[str]:
    """The named geoms of an XML fragment."""
    return [g.get("name") for g in ET.fromstring(f"<x>{xml}</x>").iter("geom") if g.get("name")]


class World:
    def __init__(self, ev, dressing: tuple = ("", "", {})):
        self.ev = ev
        self.model = m = mujoco.MjModel.from_xml_string(world_xml(ev, dressing), dict(dressing[2]))
        self.data = mujoco.MjData(m)
        self.rig = ev.rig(m)                                       # the sport's rig of the library's G1
        self.arb = Arbiter(self.rig)
        self.home = np.asarray(ev.robot.home, float)                # the stand (R.stand(), or the hold's own arm)
        self.qadr, self.vadr = self.arb.qadr, self.arb.vadr
        self.plans = {g: timeline.Plan(self.home[R.GROUPS[g]]) for g in GROUPS}   # each group's rows under way
        self.feed = {g: {"qd": None, "tau": None} for g in GROUPS}   # their speeds and torques, row for row
        self.eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "grip")
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ev.implement.flies)
        self.adr = m.jnt_qposadr[m.body_jntadr[self.body]]
        self.dof = m.jnt_dofadr[m.body_jntadr[self.body]]
        self.mine = contact.geoms_of(m, [ev.implement.flies])
        self.lie = max(float(m.geom_rbound[g]) for g in self.mine)     # its height lying on the ground
        self.ground_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        self.ground = {self.ground_id}
        self.board = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names(rules.board_xml(ev.venue))}
        self.style = ev.style.watch(m, self.body) if ev.style else None
        self.root, self.rootv = self.rig.fqadr, self.rig.fvadr
        self.pelvis = self.rig.base_body                           # the robot: the free body and its subtree
        self.robot_geoms = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == self.pelvis
                            and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.feet = {g for g in self.robot_geoms if m.geom_contype[g] & 1}    # the feet's contact spheres
        imp = {m.body_rootid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)] for b in ("implement", ev.implement.flies)}
        self.held = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] in imp
                     and (m.geom_contype[g] or m.geom_conaffinity[g])]          # the implement's collision geoms
        self.held_pairs = [i for i in range(m.npair) if SC.is_tag(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, i), HELD)]
        self.held_as = (m.geom_contype[self.held].copy(), m.geom_conaffinity[self.held].copy(),
                        m.pair_gap[self.held_pairs].copy())             # how it touches the robot while held
        self.free = False
        if ev.free_after_release:                                  # let go, it meets what it met but the robot
            met = {g for g in range(m.ngeom) for h in self.held if m.body_rootid[m.geom_bodyid[g]] not in imp | {self.pelvis}
                   and (m.geom_contype[g] & m.geom_conaffinity[h] or m.geom_contype[h] & m.geom_conaffinity[g])}
            assert all(m.geom_conaffinity[g] & FREE for g in met), "a part of the venue misses FREE"
            assert not any(m.geom_conaffinity[g] & FREE for g in self.robot_geoms), "the robot takes FREE"
        self.falls = FallWatch(m, self.pelvis, ev.fall_rule) if ev.fall_rule else None   # the fall rule, if opt-in
        self._f6 = np.zeros(6)
        self.on_step = None                                        # called after every physics step of a trial
        self.power = None                                          # the robot's PowerMeter, if on (opt-in: a sport's
                                                                   # ThrowEvent.power_cap; the offline search's guard)
        if ev.power_cap and ev.power_foul:                         # the referee judges every trial's power
            self.power = PowerMeter(self.vadr)
        warn = BODY.decl["self_collision"].get("warn_force_n")
        self.monitors = {"robot": self.rig.selfcol, "implement": SC.Monitor(m, HELD, warn)}   # recorded only
        self.ready = self.stand()
        self.out: dict = {}
        self.sent: list = []                                       # the trial's commands taken (begin(): a new list)
        self.react = 0                                             # throw(): steps from a part sent to its start

    # ---------------------------------------------------------------- the robot ready, holding the implement
    def stand(self) -> np.ndarray:
        """The qpos of the robot standing still in its stand at the origin, facing +x (READY_S of holding it)."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.home
        self.hold((0.0, 0.0, 0.0))
        self.ready_up()
        while d.time < READY_S:
            self.idle()
        return d.qpos.copy()

    def rest(self, start) -> None:
        """The robot standing ready at `start` = (x, y, facing in rad, + = left of +x), still, the implement in its
        hand (time 0)."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.ready
        x, y, yaw = start
        c, s = math.cos(yaw), math.sin(yaw)
        r = self.root
        px, py = d.qpos[r], d.qpos[r + 1]
        d.qpos[r:r + 2] = x + c * px - s * py, y + s * px + c * py
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]), d.qpos[r + 3:r + 7].copy())
        d.qpos[r + 3:r + 7] = q
        self.hold(start)

    def hold(self, start) -> None:
        """The implement in the robot's hand (after its qpos is set), and the part that rests on the ground before the
        throw (the hammer's head) where it lies for a robot standing at `start`."""
        m, d = self.model, self.data
        grip.place(m, d, self.eq)
        if self.ev.implement.rest:
            x, y, yaw = start
            rx, ry = self.ev.implement.rest
            c, s = math.cos(yaw), math.sin(yaw)
            d.qpos[self.adr:self.adr + 7] = x + c * rx - s * ry, y + s * rx + c * ry, self.lie, 1.0, 0.0, 0.0, 0.0
            d.qvel[self.dof:self.dof + 6] = 0.0

    def ready_up(self) -> None:
        """The arbiter afresh and the robot holding its stand (a one-row plan of the stand's targets at READY_GAINS: the
        pose it came to rest in under them is an equilibrium), run for the arbiter's plan interval, so the athlete's
        first plan is taken at once."""
        mujoco.mj_forward(self.model, self.data)
        self.arb.reset(self.data)
        why = self.arb.plan(self.data, GROUPS, [self.home.copy()], kp=READY_GAINS[0], kd=READY_GAINS[1])
        assert why is None, why
        for _ in range(int(LL["min_plan_interval_steps"])):
            self.idle()

    def idle(self) -> None:
        """One control step with no referee (before the whistle)."""
        self.arb.begin_step(self.data)
        for j in range(1, SUBSTEPS + 1):
            self.arb.apply(self.data, j)
            mujoco.mj_step(self.model, self.data)

    # ---------------------------------------------------------------- a trial, step by step
    def begin(self, start, wind, jitter_s: float = 0.0) -> None:
        """A new trial: the robot ready at `start`, the round's wind and gripper timing error; the trial's clock (control
        steps since the whistle, TRIAL_CAP_S) starts."""
        self.wind, self.jitter, self.steps, self.k = np.asarray(wind, float), jitter_s, 0, 0
        self.sent = []
        self.place(start)

    def place(self, start) -> None:
        """Stand the robot ready at `start` (before it has moved in this trial; the trial's clock runs on)."""
        self.sent.append((self.steps, "place", (start,)))
        self.let_go(False)
        self.rest(start)
        self.ready_up()
        for g in self.plans:                                       # the target in force: the stand's (ready_up)
            self.plans[g].reset(self.home[R.GROUPS[g]].copy())
            self.feed[g] = {"qd": None, "tau": None}
        self.gains = (READY_GAINS[0].copy(), READY_GAINS[1].copy())
        for mon in self.monitors.values():                         # the trial's own self-collision record
            mon.reset()
        if self.power is not None:                                 # and power record
            self.power.reset()
        if self.falls is not None:
            self.falls.reset()
        self.moved = False
        self.release_k = self.landed_k = None                      # physics steps (self.k) from the whistle
        self.out = {"release": None, "landing": None, "overstep": -math.inf, "out": None, "fell": None,
                    "unstable": False, "end": None, "implement": None, "refused": [],
                    "style": self.ev.style.facts() if self.style else None, "power": None}

    def let_go(self, free: bool) -> None:
        """How the implement touches the robot: free (let go, ThrowEvent.free_after_release) touches the venue alone,
        through FREE, its pairs with the robot found but never pushing (the gap OFF; a negative margin does not stop a
        mesh's) and not recorded (step: the implement's monitor rests); otherwise as held (the model's own)."""
        m = self.model
        ct, ca, gap = self.held_as
        self.free = free
        m.geom_contype[self.held] = FREE if free else ct
        m.geom_conaffinity[self.held] = 0 if free else ca
        m.pair_gap[self.held_pairs] = OFF if free else gap

    @property
    def moving(self) -> bool:
        return self.moved or self.release_k is not None

    def set_plan(self, rows, release_s: float | None = None, gains=None, delay: int = 0, qd=None, tau=None,
                 groups=GROUPS) -> str | None:
        """A plan of joint groups `groups` (in the arbiter's order; rows: their joints side by side): row i is the
        target held over control step `delay` + i, counted from the next one; after the last row the group holds it.
        Until the first row the groups' current plan goes on (its rows and the new ones go to the arbiter as one plan,
        at most MAX_ROWS; a delay needs the groups under a plan); rows of steps already past (delay < 0) are skipped.
        With release_s (and no release yet), the hand lets go release_s after the start of row 0's step (plus the
        athlete's timing error; at once if that is past). gains = (kp, kd) of these joints from the next step on
        (default: those in force); qd, tau: the rows' joint speeds and torques (the arbiter's velocity and torque
        feed-forward). Returns None (taken) or why not (the arbiter's reason, or every row past)."""
        rows = np.atleast_2d(np.asarray(rows, float))
        cols = np.concatenate([R.GROUPS[g] for g in groups])
        if delay > 0 and any(self.arb.owner[g] != "plan" for g in groups):
            return "a plan ahead (k0 later than the next step) needs its groups under a plan already"
        before = {g: (p.start.copy(), p.k0, p.rows.copy(), dict(self.feed[g])) for g, p in self.plans.items()}
        given = {"qd": None if qd is None else np.atleast_2d(np.asarray(qd, float)),
                 "tau": None if tau is None else np.atleast_2d(np.asarray(tau, float))}
        at = 0
        for g in groups:
            n, k0 = len(R.GROUPS[g]), self.plans[g].k0
            if not self.plans[g].set(self.steps, rows[:, at:at + n], delay):
                self._restore(before)
                return timeline.stale(self.steps + delay, len(rows), self.steps)
            for key, a in given.items():
                self.feed[g][key] = self._joined(self.feed[g][key], k0, None if a is None else a[:, at:at + n], delay,
                                                 len(self.plans[g].rows), n)
            at += n
        Q = np.hstack([self.plans[g].rows for g in groups])
        extra = [None if all(self.feed[g][key] is None for g in groups) else
                 np.hstack([self.feed[g][key] if self.feed[g][key] is not None else np.zeros_like(self.plans[g].rows)
                            for g in groups]) for key in ("qd", "tau")]
        kp, kd = (self.gains[0][cols], self.gains[1][cols]) if gains is None else \
            (np.broadcast_to(np.asarray(gains[0], float), cols.shape), np.broadcast_to(np.asarray(gains[1], float),
                                                                                      cols.shape))
        if len(Q) > MAX_ROWS:
            why = f"a plan reaches at most {MAX_ROWS} steps ahead (rows and delay together; bodies [lowlevel] max_rows)"
        else:
            why = self.arb.plan(self.data, list(groups), Q, *extra, kp=kp, kd=kd)
        if why is not None:
            self._restore(before)
            return why
        self.gains[0][cols], self.gains[1][cols] = kp, kd
        self.moved = True
        self.sent.append((self.steps, "set_plan", (rows, release_s, gains, delay, qd, tau, tuple(groups))))
        if release_s is not None and self.out["release"] is None:
            start = self.k + delay * SUBSTEPS
            self.release_k = max(self.k + 1, start + max(1, round((release_s + self.jitter) / DT)))
        return None

    def _restore(self, before) -> None:
        for g, (start, k0, rows, feed) in before.items():
            self.plans[g].start, self.plans[g].k0, self.plans[g].rows, self.feed[g] = start, k0, rows, feed

    def _reset(self, g: str) -> None:
        """No plan for group g: the target in force is where its joints are."""
        self.plans[g].reset(self.data.qpos[self.qadr[R.GROUPS[g]]].copy())
        self.feed[g] = {"qd": None, "tau": None}

    def walk(self, cmd) -> str | None:
        """The walking policy (the arbiter's walk: a body-frame velocity command; legs under a plan are handed back
        to it first). None or why not."""
        why = self.arb.walk(self.data, cmd)
        if why is None:
            self._reset("legs")
            self.moved = True
            self.sent.append((self.steps, "walk", (cmd,)))
        return why

    def handback(self, group: str) -> str | None:
        """Give a group back (the arbiter's release): the legs to the walking policy, the waist or the arms to the
        body's hold."""
        why = self.arb.release(self.data, group)
        if why is None:
            self._reset(group)
            self.sent.append((self.steps, "handback", (group,)))
        return why

    def digest(self) -> dict:
        """The control state under the actions (rule 8): the groups' owners and plans, the targets and gains, the
        walking policy's memory."""
        a, r6 = self.arb, R.rounded
        return {"owner": dict(a.owner), "plans": {g: [p["i"], len(p["Q"])] for g, p in a.plans.items()},
                "q_b": r6(a.q_b, 6), "kp": r6(a.kp, 6), "kd": r6(a.kd, 6), "ff": r6(a.ff, 6), "cmd": r6(a.cmd, 6),
                "policy": r6(self.rig.memory(), 6), "settle": a.settle is not None, "handover": a.ho is not None,
                "k": [p.k0 for p in self.plans.values()]}

    def _joined(self, old, old_k0: int, new, delay: int, n: int, cols: int):
        """One group's per-row speeds or torques of a joined plan (n rows from this step): the current plan's own for
        its rows still to come before the new ones (0 where it has none, or holds its last row), then the new rows'
        (past ones skipped; 0 if the command gives none). None if neither has any."""
        if old is None and new is None:
            return None
        head = old[self.steps - old_k0:][:max(0, delay)] if old is not None else np.zeros((0, cols))
        head = np.vstack([head, np.zeros((max(0, delay) - len(head), cols))])
        tail = new[max(0, -delay):] if new is not None else np.zeros((n - len(head), cols))
        return np.vstack([head, tail])[:n]

    def step(self) -> str | None:
        """One control step: the arbiter's targets, the release, the flight, the referee's facts. Returns why the
        trial has ended (or None)."""
        m, d, ev, out = self.model, self.data, self.ev, self.out
        if out["end"]:
            return out["end"]
        self.arb.begin_step(d)
        for j in range(1, SUBSTEPS + 1):
            self.arb.apply(d, j)
            if self.k == self.release_k:
                out["release"] = self.release_state()
                if self.style:
                    self.style.release(d, out["style"])
                grip.release(m, d, self.eq, ev.implement.spin)
                self.let_go(ev.free_after_release)
            flying = out["release"] is not None and out["landing"] is None
            if flying:
                aero.apply(m, d, self.body, ev.implement.aero, self.wind)
            mujoco.mj_step(m, d)
            for k, mon in self.monitors.items():     # the Arbiter does not feed the rig's monitor (main 81922dd; once
                if not (self.free and k == "implement"):   # PR #78 is in, it does: then only the implement's one here;
                    mon.update(d)                          # let go free, the implement's records nothing)
            if self.power is not None:
                self.power.update(d)
            self.k += 1
            if d.warning.number[BLOWUP_I].any():                  # MuJoCo reset the blown-up model
                out["unstable"] = True
                break
            self.watch(out)
            if self.on_step:
                self.on_step()
            if flying and (ev_ := contact.events(m, d, self.mine, self.ground)):
                out["landing"] = dict(ev_[0], t=round(self.k * DT - out["release"]["t"], 4))
                out["implement"] = [float(x) for x in d.qpos[self.adr:self.adr + 7]]
                d.xfrc_applied[self.body] = 0.0                     # on the ground: no more air load
                self.landed_k = self.k
        if self.style and out["release"] is None:
            self.style.step(d, out["style"])
        self.steps += 1
        out["end"] = self.ended()
        if out["end"] and self.power is not None:
            out["power"] = self.power.summary()
        if out["end"]:
            out["self_collision"] = self.contacts()
        return out["end"]

    def contacts(self) -> dict:
        """The trial's self-collision record (bodies/selfcollision.py Monitor.summary, recorded only): the robot on
        itself and the implement on the robot."""
        return {k: mon.summary(top=3) for k, mon in self.monitors.items()}

    @property
    def clock_s(self) -> float:
        return self.steps / RATE_HZ

    def ended(self) -> str | None:
        """Why the trial is over (or None), on the trial's own clock (physics steps since the whistle)."""
        out, t = self.out, self.k * DT
        if out["unstable"] or out["fell"] is not None or out["overstep"] >= 0:
            return "foul"
        if out["release"] is None:
            return "no release" if self.clock_s >= TRIAL_CAP_S else None
        if out["landing"] is None:
            return "lost" if t - out["release"]["t"] >= FLIGHT_CAP_S else None
        return "landed" if (self.k - self.landed_k) * DT >= SETTLE_S else None

    def throw(self, targets, release_s: float, start, wind, jitter_s: float = 0.0, gains=None, qd=None,
              lead: int = 10) -> dict:
        """A whole trial from its first control step (a scripted athlete, the offline search): the targets in parts of
        at most MAX_ROWS rows, each sent `lead` steps before the one before runs out (as a player sends them); the
        first part starts `react` steps after it is sent (the seat's D + L, core/parity.py: a platform side's commands
        never take effect sooner than a player's). out["parts"]: each part's (step sent, step it takes effect)."""
        self.begin(start, wind, jitter_s)
        q = np.asarray(targets, float)
        qd = None if qd is None else np.asarray(qd, float)
        n = min(len(q), MAX_ROWS)
        self.out["parts"] = [(self.steps, self.steps + self.react)]
        why = self.set_plan(q[:n], release_s, gains, delay=self.react, qd=None if qd is None else qd[:n])
        if why:
            self.out["refused"].append((self.steps, why))
        n += self.react
        while not self.step():
            k0 = n - lead
            if n - self.react < len(q) and self.steps == k0:   # the next part, from row n (lead steps ahead)
                part = slice(n - self.react, min(len(q), n - self.react + MAX_ROWS - lead))
                self.out["parts"].append((self.steps, self.steps + lead))
                why = self.set_plan(q[part], None, None, delay=lead, qd=None if qd is None else qd[part])
                if why:
                    self.out["refused"].append((self.steps, why))
                n = part.stop + self.react
        return self.out

    def replay(self, sent: list, wind, jitter_s: float = 0.0) -> dict:
        """A trial again from the commands a world took in one (its `sent`: each placing, plan, walk and handback at
        its control step), under this wind and gripper timing error: a BOSS's rehearsal of a player's trial."""
        self.begin(sent[0][2][0], wind, jitter_s)
        i = 1
        while True:
            while i < len(sent) and sent[i][0] <= self.steps:
                _, how, args = sent[i]
                getattr(self, how)(*args)
                i += 1
            if self.step():
                return self.out

    def watch(self, out: dict) -> None:
        """The robot's contacts with the ground this step: how far beyond the foul line (rules.overstep); a touch of
        the stop board's top (rules.on_board_top: as if on the line); the first part to touch at or beyond the line;
        a fall: by the event's fall rule (FallWatch), else the first part other than its feet to touch the ground."""
        d, load, top = self.data, 0.0, (0.0, None)
        n = d.ncon
        if n:                                         # the contacts' arrays read once (a d.contact[i] struct per
            geom, pos = d.contact.geom[:n].tolist(), d.contact.pos[:n]   # contact cost more than the rest)
        for i in range(n):
            a, b = geom[i]
            g, o = (a, b) if a in self.robot_geoms else (b, a)
            if g not in self.robot_geoms:
                continue
            if o in self.board and rules.on_board_top(self.ev.venue, pos[i]):
                self.stepped(out, g, 0.0, "board")
            if self.falls is not None and g not in self.feet and (o == self.ground_id or o in self.board):
                mujoco.mj_contactForce(self.model, d, i, self._f6)
                load += self._f6[0]
                if self._f6[0] > top[0]:
                    top = (float(self._f6[0]), g)
            if o != self.ground_id:
                continue
            self.stepped(out, g, rules.overstep(self.ev.venue, pos[i]), "line")
            if self.falls is None and g not in self.feet and out["fell"] is None:
                out["fell"] = {"part": self.part(g), "t": round(self.k * DT, 4)}
        if self.falls is not None and out["fell"] is None:
            out["fell"] = self.falls(d, load, None if top[1] is None else self.part(top[1]), round(self.k * DT, 4))

    def stepped(self, out: dict, g: int, over: float, on: str) -> None:
        """A touch of robot geom g `over` m beyond the foul line (0: on it; `on`: "line" or "board", the stop board's
        top); the first one at or beyond the line is the one the referee names (a part other than a foot: a fall)."""
        out["overstep"] = max(out["overstep"], over)
        if over >= 0 and out["out"] is None:
            out["out"] = {"part": self.part(g), "on": on, "fell": g not in self.feet, "t": round(self.k * DT, 4)}

    def part(self, g: int) -> str:
        """The robot's part a geom belongs to: its link (the library's collision geoms are unnamed)."""
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[g]))

    # ---------------------------------------------------------------- what the robot and the referee measure
    def release_state(self) -> dict:
        """The implement's state as the hand lets go (the robot's own proprioception: its hand's motion)."""
        d = self.data
        v = d.qvel[self.dof:self.dof + 3].copy()
        rot = d.xmat[self.body].reshape(3, 3)
        speed = float(np.linalg.norm(v))
        elev = math.degrees(math.asin(max(-1.0, min(1.0, v[2] / speed)))) if speed > 1e-9 else 0.0
        att = self.ev.implement.attitude(rot, v)
        return {"t": round(self.k * DT, 4), "pos": [round(float(x), 4) for x in d.xpos[self.body]],
                "speed": round(speed, 4), "angle": round(elev, 4),
                "heading": round(math.degrees(math.atan2(v[1], v[0])), 4),
                "attitude": None if att is None else round(att, 4)}

    def sensors(self) -> dict:
        """The robot's own sensors as a G1 reports them: its joint encoders (joints, joint_speeds; the arbiter's
        order), its pelvis IMU (pelvis_quat w x y z, pelvis_gyro in the pelvis's frame), whether it is down (the
        pelvis below FALL_Z), whether it still holds the implement, and who controls each joint group (the
        arbiter's owners: plan, walk, handover, hold)."""
        d, r, v = self.data, self.root, self.rootv
        return {"joints": [round(float(x), 4) for x in d.qpos[self.qadr]],
                "joint_speeds": [round(float(x), 3) for x in d.qvel[self.vadr]],
                "pelvis_quat": [round(float(x), 5) for x in d.qpos[r + 3:r + 7]],
                "pelvis_gyro": [round(float(x), 4) for x in d.qvel[v + 3:v + 6]],
                "fallen": bool(d.xpos[self.pelvis][2] < R.FALL_Z), "holding": self.out.get("release") is None,
                "control": dict(self.arb.owner)}

    def render_qpos(self) -> list[float]:
        return [float(x) for x in self.data.qpos]

    def camera(self, name: str, frame: str | None = None) -> tuple:
        """A camera of the model (the robot's own, e.g. the library's head_left) where the state drawn (render_qpos)
        puts it: (position, rotation = MuJoCo's camera frame: x right, y up, looking along -z, vertical field of view
        in deg), in the world's frame or in body `frame`'s; by the model's kinematics on a scratch MjData (the world's
        own data is untouched)."""
        m = self.model
        if getattr(self, "_kin", None) is None:
            self._kin = mujoco.MjData(m)
        k = self._kin
        k.qpos[:] = self.data.qpos
        mujoco.mj_kinematics(m, k)
        mujoco.mj_comPos(m, k)
        mujoco.mj_camlight(m, k)
        c = m.camera(name).id
        pos, rot = k.cam_xpos[c].copy(), k.cam_xmat[c].reshape(3, 3).copy()
        if frame is not None:
            b = m.body(frame).id
            Rb = k.xmat[b].reshape(3, 3)
            pos, rot = Rb.T @ (pos - k.xpos[b]), Rb.T @ rot
        return pos, rot, float(m.cam_fovy[c])
