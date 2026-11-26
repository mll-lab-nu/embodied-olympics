"""The beach volleyball world: four Unitree G1s of the robot library (robot.py) in MuJoCo, the ball outside it
(court.Ball).

One control step = 10 ms = SUB physics steps of 2 ms (robot.py PHYSICS_DT: sport.toml [timing] physics_dt_s; MuJoCo's
elliptic friction cones); the ball flies and meets things in its own 1 ms steps (BALL_DT). Every robot is driven only
through its joint-group arbiter (bodies/control/arbiter.py, the spec's walker walking the legs: rig(..., walker=...);
every motor torque through the library's output stage, bodies/servo.py), by the low level's commands (command):
    walk       the walking command, held
    plan       rows of joint targets for some of legs / waist / arms
    joints     open robot control (the low level of [modes.low] official = "open"; bodies/control/opencontrol.py):
               q (all 29 joint targets, or the 17 of the waist and arms; one row or rows, one per control step),
               walk (the walking service's command: the legs to the walker), qd, kp / kd (within the [lowlevel] caps)
               and tau (feed-forward), passed unchanged to the robot's OpenArbiter.command (targets saturated at the
               ranges and speed limits)
    walk_plan  a walk and a plan together (what the high level lowers to): the walk one of v (a walking command,
               held), v as rows (one per control step, then standing), goal [x, y, speed] with face and hold_face (the
               high level's and the scripted pair's only, never a player's at the low level: the world walks the robot
               there, navigate.Navigator, imported then, a command every control step, until it is within
               navigate.ARRIVED, facing `face`; then it stands); the plan as plan's, handed over at the first step
               the arbiter takes it (one plan per 20 ms) from that step's row
A plan or walk_plan may carry k0, the control step it takes over at (waiting.py: the commands before it go on until
then; a command replaces the parts it has of those waiting for its step or a later one; k0 past: at once, its rows
of steps past skipped).
The ball flies (drag, wind) and meets palms, robot bodies and the net by the impulse law (impact.py: a robot's part
of its effective mass at the contact point, the robot getting the opposite impulse; the net fixed); contacts (with the
highest point the ball reached since its last contact), net touches, crossings and the landing are reported as events.
Before the service the ball rests on the server's left palm (carry) until the palm cannot hold it: then it leaves
with the palm's velocity there, the toss event (the left arm tosses, the right arm strikes, as a player serves).
"""
from __future__ import annotations

import copy
import math
import re
import sys
import threading
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from bodies.control.arbiter import Arbiter
from bodies.control.opencontrol import OpenArbiter, walker_usage
try:                                  # the native PD step (bodies/control/native_pd.py; opt-in)
    from bodies.control import native_pd  # noqa: F401
except ImportError:
    pass

import court
import impact
import waiting
import robot as RB

DT = 0.01
SUB = RB.B.substeps                              # 5 physics steps of 2 ms (robot.py PHYSICS_DT)
H = DT / SUB
BALL_DT = 0.001                                  # s: the ball's own step (its flight, its contacts), as in the 1 ms world
BALL_SUB = int(round(H / BALL_DT))               # ball steps per physics step (2 ms physics: 2)
assert BALL_SUB >= 1 and abs(BALL_SUB * BALL_DT - H) < 1e-12, "the physics step is whole ball steps"
WALK, ARMS = 3, 14
LEGS, WAIST, ARM = slice(0, 12), slice(12, 15), slice(15, 29)   # the arbiter's joint order (Unitree's motor order)
ARM_KP, ARM_KD = 400.0, 10.0                     # an arm plan's gains (within the stability bound; kd 10 is above
                                                 # the 1 ms edge on the shoulder yaw / wrists, bodies/gainbound.py): the palm within a few mm
SERVO = RB.B.decl["controller"]                 # the body's servo (waist and arms: kp, kd)
OPEN_ARM_GAINS = {"kp": SERVO["kp"]["arm"] * 2, "kd": SERVO["kd"]["arm"] * 2}   # the platform's own arm plans under
                                                 # open control (the levels', servefit's strokes and
                                                 # services): the body's servo gains, at which they were fitted (the
                                                 # open default was the servo's until #417 made it Unitree's softer
                                                 # deployment gains: their tosses then fell off the palm)
ACCENT = ((0.85, 0.25, 0.2, 1.0), (0.85, 0.25, 0.2, 1.0), (0.2, 0.4, 0.85, 1.0), (0.2, 0.4, 0.85, 1.0))
GRIP = 0.7                                       # the ball resting on a palm: rubber on rubber, static friction about
COS_GRIP = 1.0 / math.sqrt(1.0 + GRIP ** 2)      # 0.7: it stays while the palm faces up within atan(GRIP) (35 deg)
LIFT = 0.05                                      # m: a ball this far off the palm carrying it has left it (the toss);
                                                 # nearer, it lands back on it (a palm that shakes makes it hop: the
                                                 # robots settling on their feet at a placement lift it about 3 cm)
SERVE_PALM = 0                                   # the server holds and tosses the ball with its left palm
NEAR = 1.8                                       # m: the ball is checked against a robot's parts only this close to
                                                 # its pelvis
EPS = 1e-6                                       # m: a margin for the vectorized distance screens (ball_step): a
                                                 # geom or robot screened out is out by more than rounding, so its
                                                 # exact test (as before) would skip it too: the same play, bit for bit
NET_T = 0.002                                    # m: the net sheet's half thickness (court.net_contact's box)
VIS = 'contype="0" conaffinity="0"'               # looks only
ARBITER_STATE = ("owner", "plans", "q_a", "q_b", "qd_des", "ff", "wrist_ff", "kp", "kd", "bias_mask", "cmd", "cmd_req",
                 "kicker", "k_walk", "step_i", "ho", "settle", "last_plan_step",    # what an arbiter carries on
                 "sense")   # (its joint sensors: their last reading, which FALCON reads, and their noise stream)
WALKERLESS = ("no walking policy is given ([seat.low] policies = []): your program drives the legs (joints with all "
              "29 targets, or a plan with the legs)")
OPEN_STATE = ("walker_q", "sat_counts", "saturated", "sat_on")   # and an OpenArbiter besides
POLICY_STATE = {"falcon": ("action", "history", "heading", "targets"),   # the walking policy's memory (solo copies it)
                "falcon_legs": ("action", "history", "heading", "targets"),
                "agile": ("action", "hist", "fresh", "targets"),
                "runner": ("action", "hist", "targets"),
                "stand": ()}                                       # (STAND: no memory)
OPEN_ARB = {"gains": "capped", "feedforward": True,    # open robot control (the user's option B, 10-22): the agent's
            "sensing": "auto"}                         # PD gains per joint, any >= 0 (clipped at the simulator's
                                                       # stability bound: bodies/gainbound.py, #417),
                                                       # feed-forward torques (saturated by the motors' curves, efforts);
                                                       # the joint sensors' reading (#416, #417; sensing "auto": seed 0,
                                                       # a match world passes (its seed, the robot's role i % 2): the
                                                       # two sides' corresponding robots alike, bodies/sensing.py)
WEIGHTS = ("layers", "lower", "upper", "mean", "std")   # a walking policy's weights (FALCON's, the runner's): never
                                                         # written, so a copy of the world shares them
RUNNER = "runner"                                # the platform's running policy (runner/runner.py, private): a walker
                                                 # the world gives only to the platform's own robots (give)
STAND = "stand"                                  # a walkerless robot's rig walker (seat/lib/robot_sim.py Stand: holds
                                                 # body.toml [legs] stance, never walks, no policy to run)
GIVE = (RUNNER, "falcon_legs", "falcon")         # the walkers give() puts on a platform robot's legs: the runner,
                                                 # FALCON on the legs only (the players' walker), FALCON with its wrist
                                                 # residual (the [body] walker, every platform robot's by default)
KINEMATICS = {"body": ("xpos", "xquat", "xmat", "xipos", "ximat", "subtree_com", "cinert", "cvel"),
              "geom": ("geom_xpos", "geom_xmat"), "site": ("site_xpos", "site_xmat"),
              "dof": ("cdof", "cdof_dot")}       # the last step's poses, read by the navigator, the arbiter and the
                                                 # policy before the next step
_SOLO = threading.local()                        # World.solo's single-robot world, one a thread (the seats of the team
                                                 # format prepare their swings at once)
POWER_PEAK_W, POWER_SUSTAINED_W = 2700.0, 1000.0   # W: a whole robot's positive mechanical power, audited, not enforced
POWER_WINDOW_S = 1.0                               # (the user's decision of 2026-10-22 for every G1 sport, as baseball's
                                                   # robots.py): its 10 ms mean and its POWER_WINDOW_S moving mean
FALL_TILT = math.radians(60)                       # D11, the G1 fall rule (the user's decision of 2026-10-23 for every
FALL_LOAD_N, FALL_LOAD_S = 82.0, 0.1               # G1 sport; World.fallen): the pelvis below RB.FALL_Z (0.45 m), the
                                                   # trunk tilted more than FALL_TILT from vertical, or the parts other
                                                   # than the feet carrying more than FALL_LOAD_N of the sand's and the
                                                   # net's load on average over FALL_LOAD_S


class PowerMeter:
    """Each robot's positive mechanical power, recorded only (final.json power): the sum over its 29 joints of
    max(0, tau qd) after every physics step (tau the torque applied, after the motors' curves: MuJoCo's actuator_force,
    not ctrl: under the implicit PD (#489) ctrl = tau + kd qd and the actuator's bias takes kd qd off again; qd
    the joint's speed), its mean over each control step (the peak, and the steps above POWER_PEAK_W) and its moving
    mean over the last POWER_WINDOW_S (the peak, and the windows above POWER_SUSTAINED_W: one ends at each control
    step), each peak with its game time. Vector operations on the world thread (a few microseconds a physics step)."""

    def __init__(self, arbs):
        n = len(arbs)
        self.aid, self.vadr = np.array([a.aid for a in arbs]), np.array([a.vadr for a in arbs])
        self.acc, self.ring, self.j = np.zeros(n), np.zeros((n, round(POWER_WINDOW_S / DT))), 0
        self.limit = np.array([[POWER_PEAK_W], [POWER_SUSTAINED_W]])
        self.peak, self.peak_t = np.zeros((2, n)), np.zeros((2, n))   # rows: the 10 ms mean, the 1 s mean
        self.over = np.zeros((2, n), int)

    def add(self, d):
        """After a physics step."""
        self.acc += np.add.reduce(np.maximum(d.actuator_force[self.aid] * d.qvel[self.vadr], 0.0), axis=1)

    def close(self, t: float):
        """After a control step of SUB physics steps that ended at game time t."""
        p, self.acc = self.acc / SUB, np.zeros_like(self.acc)
        self.ring[:, self.j] = p
        self.j = (self.j + 1) % self.ring.shape[1]
        now = np.vstack([p, self.ring.mean(axis=1)])
        up = now > self.peak
        self.peak[up], self.peak_t[up] = now[up], t
        self.over += now > self.limit

    def record(self, i: int) -> dict:
        """Robot i's: peak_w / sustained_w (W) at peak_t / sustained_t (s of game time), and over_peak (control steps
        above POWER_PEAK_W) / over_sustained (1 s windows above POWER_SUSTAINED_W)."""
        (pk, sus), (pt, st), (op, os_) = self.peak[:, i], self.peak_t[:, i], self.over[:, i]
        return {"peak_w": round(float(pk), 1), "peak_t": round(float(pt), 2), "sustained_w": round(float(sus), 1),
                "sustained_t": round(float(st), 2), "over_peak": int(op), "over_sustained": int(os_)}


def arm_plan(arms_now, rows, speed) -> dict:
    """Arm rows (14 targets each, one per control step from the next) as the arbiter's plan command: each row held
    for its step, the rows' speeds fed forward (within the joints' speed limits `speed`), at ARM_KP / ARM_KD."""
    q = np.asarray(rows, float)
    qd = np.clip(np.diff(np.vstack([arms_now, q]), axis=0) / DT, -np.asarray(speed), np.asarray(speed))
    return {"type": "plan", "groups": ["arms"], "q": q, "qd": qd, "kp": ARM_KP, "kd": ARM_KD}


def scene_xml(spec, wind_poles, looks: bool = True, n: int = RB.N) -> str:
    """The match's MJCF: the sand (a collision plane), the net, the ball, the four robots; with looks the venue
    (scenery.py), the windsocks, the shadows and the lights (nothing of them touches the physics: a robot moves the
    same, bit for bit, without them: the low level's practice simulator)."""
    net_z = court.NET_TOP - court.NET_DEPTH / 2
    bits = f'contype="{RB.ROBOT_MASK}" conaffinity="{RB.ROBOT_MASK}"'
    r = spec["ball"]["diameter_m"] / 2
    venue = shadows = sky = ""                       # (mocap bodies in the order of render_state: socks, ball, shadows)
    if looks:
        import scenery
        import wind as windmod
        socks = "".join(f'<geom type="cylinder" fromto="{p[0]} {p[1]} 0 {p[0]} {p[1]} {p[2]}" size="0.05" '
                        f'rgba="0.9 0.9 0.9 1" {VIS}/>' + windmod.sock_xml(f"sock{i}")
                        for i, p in enumerate(wind_poles))
        venue = f'{scenery.lights()}{scenery.xml()}{socks}'
        shadows = scenery.shadow_bodies()
        sky = f'{scenery.sky()}{scenery.assets()}'
    root = ET.fromstring(f"""<mujoco model="beachvolleyball">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{H}" integrator="implicitfast" cone="elliptic"/>
  <statistic extent="20" center="0 0 1"/>
  <visual><global offwidth="1280" offheight="800"/><headlight ambient="{scenery.headlight() if looks else '0.4 0.4 0.4'}"
    diffuse="{'0.12 0.12 0.12' if looks else '0.3 0.3 0.3'}" specular="0.05 0.05 0.05"/>
    <map znear="0.001" zfar="20"/></visual>
  <default/>
  <asset>{sky}</asset>
  <worldbody>
    {venue}
    <geom name="floor" type="plane" size="40 40 0.1" rgba="0 0 0 0" group="3" {bits}/>
    <geom name="net" type="box" pos="0 0 {net_z}" size="0.01 {court.NET_HALF} {court.NET_DEPTH / 2}" rgba="0 0 0 0"
          group="3" {bits}/>
    <body name="ball" mocap="true" pos="0 0 -5"><geom name="ball" type="sphere" size="{r}" rgba="1 0.85 0.1 1" {VIS}/>
      <geom type="cylinder" size="{r + 0.001} 0.018" rgba="0.15 0.35 0.85 1" {VIS}/></body>
    {shadows}
  </worldbody>
</mujoco>""")
    for i in range(n):
        RB.mount(root, i, ACCENT[i])
    if looks:
        scenery.satin(root)
    return ET.tostring(root, encoding="unicode")


def _obj(mesh: dict) -> bytes:
    """An inline mesh (its attributes) as an OBJ file of the same vertices, faces and texture coordinates (MuJoCo reads
    an OBJ's texture v upside down)."""
    v, f = mesh["vertex"].split(), mesh["face"].split()
    rows = [f"v {v[i]} {v[i + 1]} {v[i + 2]}" for i in range(0, len(v), 3)]
    if "texcoord" in mesh:
        t = mesh["texcoord"].split()
        rows += [f"vt {t[i]} {1 - float(t[i + 1])!r}" for i in range(0, len(t), 2)]
        rows += ["f " + " ".join(f"{int(k) + 1}/{int(k) + 1}" for k in f[i:i + 3]) for i in range(0, len(f), 3)]
    else:
        rows += ["f " + " ".join(str(int(k) + 1) for k in f[i:i + 3]) for i in range(0, len(f), 3)]
    return ("\n".join(rows) + "\n").encode()


def scene_assets(xml: str) -> tuple[str, dict]:
    """The renderers' copy of a scene: every mesh and texture file (the robots' meshes, the venue's pictures) named by
    its file name and given as an asset (its bytes), and every inline mesh of the venue's dressing (scenery.DRESSING) given as an OBJ file <mesh name>.obj; the
    same model. core/observe.camera_scene then swaps in [observation.camera_lod] files of those names for the players'
    images only (the physics compiles scene_xml itself)."""
    import scenery
    dressing = re.compile("(?:" + "|".join(scenery.DRESSING) + r")\d*")
    assets = {}

    def dressed(mo):
        a = dict(re.findall(r'(\w+)="([^"]*)"', mo.group(0)))
        if not dressing.fullmatch(a.get("name", "")):
            return mo.group(0)
        assets[a["name"] + ".obj"] = _obj(a)
        rest = "".join(f' {k}="{x}"' for k, x in a.items() if k not in ("name", "vertex", "texcoord", "face"))
        return f'<mesh name="{a["name"]}"{rest} file="{a["name"]}.obj" />'

    def named(mo):
        path = mo.group(1)
        name = path.rsplit("/", 1)[-1]
        with open(path, "rb") as f:
            data = f.read()
        if assets.setdefault(name, data) != data:
            raise ValueError(f"two asset files named {name}")
        return f'file="{name}"'
    xml = re.sub(r'file="([^"]+\.(?:stl|obj|png))"', named, xml)
    return re.sub(r'<mesh [^>]*\bvertex="[^>]*/>', dressed, xml), assets


class World:
    def __init__(self, spec, wind, wind_poles, looks: bool = True, n: int = RB.N, open_robots=(), players=None,
                 walkerless=(), sensing_seed=None):
        """open_robots: the robots under open robot control (every robot of a low-level match when sport.toml
        [modes.low] official = "open": the players' and the scripted pair's, one interface): an OpenArbiter (OPEN_ARB:
        the agent's gains within the [lowlevel] caps, feed-forward torques), the walker spec["open_walker"] (FALCON on
        the legs only: no wrist residual, the arms wholly the agent's); the others (the high level's) the arbiter with
        spec["walker"]. players: the robots no platform walker may be given (give; default open_robots). walkerless:
        the open robots whose program gets no walking policy (sport.toml [seat.low] policies = [], v0.1 1.6): their
        legs are theirs from every placement (held where they are at the platform gains until they command them) and
        walk, walk_plan v and joints walk are refused (WALKERLESS); the walker never drives them.
        sensing_seed: the match's seed for the open robots' joint sensors (OPEN_ARB; None: "auto", seed 0)."""
        self.spec, self.wind, self.n = spec, np.asarray(wind, float), n
        self.open = frozenset(int(i) for i in open_robots)
        self.players = self.open if players is None else frozenset(int(i) for i in players)
        self.walkerless = frozenset(int(i) for i in walkerless) & self.open
        self.sensing_seed = sensing_seed
        self.xml = scene_xml(spec, wind_poles, looks, n)   # (planproc: the scripted pair's planner compiles it too)
        self.model = m = mujoco.MjModel.from_xml_string(self.xml)
        RB.contact_bits(m, n)
        self.data = mujoco.MjData(m)
        if self.walkerless:                              # the rig always takes a walker (body.py G1Rig): Stand, no
            from seat.lib.robot_sim import _register_stand   # FALCON computed in the shadow (its legs are never the
            _register_stand()                            # walker's: the same play, the stance at placement [legs])
        self.walkers = [STAND if i in self.walkerless else spec.get("open_walker", "falcon_legs") if i in self.open
                        else spec["walker"] for i in range(n)]
        self.rigs = [RB.B.rig(m, RB.prefix(i), hand=None, walker=w) for i, w in enumerate(self.walkers)]
        self.arbs = [OpenArbiter(r, **self.open_arb(i)) if i in self.open else Arbiter(r) for i, r in enumerate(self.rigs)]
        self.walking = [spec["walking"]] * n              # each robot's walking table and lags for the navigator
        self.lags = [None] * n                            # (None: navigate.LAG, FALCON's)
        self.arm_rest = self.arbs[0].rest[ARM].copy()
        self.pelvis = [r.base_body for r in self.rigs]
        self.torso = [m.body(f"{RB.prefix(i)}torso_link").id for i in range(n)]
        self.palms = [[m.geom(f"{RB.prefix(i)}{s}_palm").id for s in ("left", "right")] for i in range(n)]
        hands = {m.body(f"{RB.prefix(i)}{s}_wrist_yaw_link").id for i in range(n) for s in ("left", "right")}
        self.owner = {g: i for i in range(n) for g in range(m.ngeom) if m.geom_contype[g] == 1 << i}
        self.parts = [[g for g, i2 in self.owner.items() if i2 == i and g not in self.palms[i]
                       and m.geom_bodyid[g] not in hands] for i in range(n)]       # the palms cover the hands
        self.pelvis_ids = np.array(self.pelvis)           # (ball_step's screens)
        self.part_ids = [np.array(p, int) for p in self.parts]
        self.part_rb = [m.geom_rbound[p] for p in self.part_ids]
        self.dofs = [self.own(i)["dof"] for i in range(n)]
        self.stops = [[(int(m.jnt_dofadr[j]), int(m.jnt_qposadr[j]), *map(float, m.jnt_range[j])) for j in range(m.njnt)
                       if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j] and m.jnt_dofadr[j] in dofs]
                      for dofs in self.dofs]           # (dof, qpos address, lo, hi) of each robot's limited joints
        self.netg, self.ballg = m.geom("net").id, m.geom("ball").id
        self.solid = np.zeros(m.ngeom, bool)              # D11: the sand and the net carry a fallen robot's load
        self.solid[[m.geom("floor").id, self.netg]] = True
        self.not_feet = np.full(m.ngeom, -1)              # geom -> its robot, the feet's geoms (ankle_roll_link) left out
        for g, i in self.owner.items():
            if not m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link"):
                self.not_feet[g] = i
        self._load_who = np.full(m.ngeom ** 2, -1, np.int8)   # contact key (contacts) -> the robot whose part other than
        for s_ in np.flatnonzero(self.solid):                  # a foot touches the sand or the net, else -1 (ground_load)
            for g, i in enumerate(self.not_feet):
                if i >= 0:
                    self._load_who[min(s_, g) * m.ngeom + max(s_, g)] = i
        self._con = None                                  # this physics step's contacts (step; contacts)
        self.load = np.zeros((n, max(1, round(FALL_LOAD_S / H))))   # each robot's load per physics step (N), the
        self.load_k, self.load_peak = 0, np.zeros(n)                     # last FALL_LOAD_S; the mean's peak this step
        self._f6 = np.zeros(6)
        self.ball_mocap = m.body_mocapid[m.body("ball").id]
        self.ball = court.Ball(spec)
        self.palm_v, self.lifted = None, None             # the carrying palm's face velocity at the last step; when
                                                          # the ball left it (hopping), else None
        self.rows = [None] * n                            # (k0, walk rows) per robot
        self.goals = [None] * n                           # the navigator of a robot walking to a goal
        self.pending = [None] * n                         # (k0, arm rows) not yet taken by the arbiter
        self.waiting = [waiting.Waiting() for _ in range(n)]    # the commands waiting for their step (k0)
        self.refused = [None] * n                         # why the arbiter refused a robot's last arm plan
        self.placed = [0] * n                             # times each robot has been placed (a planner's cue)
        self.owner_logs = [[] for _ in range(n)]          # open robots: the arbiter's owner log before each placement
                                                          # (its reset starts a new one): the match's, for walker_usage
        self.power = PowerMeter(self.arbs)                # the power audit (solo copies none)
        self.k = 0

    # ------------------------------------------------------------------ robots
    def open_arb(self, i) -> dict:
        """Robot i's OpenArbiter options: OPEN_ARB, its joint sensors on the match's seed and its role's stream (i % 2:
        the two sides' corresponding robots alike, bodies/sensing.py) when the world has one."""
        return OPEN_ARB if self.sensing_seed is None else {**OPEN_ARB, "sensing": (int(self.sensing_seed), i % 2)}

    def give(self, i, walker):
        """Robot i's legs to `walker` (GIVE): the platform's running policy (RUNNER: runner/runner.py install, at its
        cap and rate limit; the navigator then walks it by the runner's table and lags), or FALCON ("falcon_legs": on
        the legs only, as the players' robots; "falcon": with its wrist residual, the [body] walker) on a new rig and
        arbiter. Only a robot of the platform's (the scripted pair, the upper-bound receivers): runner/ is private,
        imported only here, never a player's walker. Place the robot afterwards (its policy starts fresh at the
        placement)."""
        if walker not in GIVE or i in self.players:
            raise ValueError(f"robot {i}: the world gives only {GIVE}, and only to the platform's robots")
        walking, lags = self.spec["walking"], None
        if walker == RUNNER:
            from runner import runner as RN
            RN.install(self.arbs[i], RN.Runner(), cap=RN.CAP, accel=RN.ACCEL)
            walking, lags = RN.WALKING, RN.LAG
        else:
            self.rigs[i] = RB.B.rig(self.model, RB.prefix(i), hand=None, walker=walker)
            self.arbs[i] = OpenArbiter(self.rigs[i], **self.open_arb(i)) if i in self.open else Arbiter(self.rigs[i])
        self.walkers[i], self.walking[i], self.lags[i] = walker, walking, lags

    def place(self, i, x, y, yaw, arms=None):
        """Put robot i standing at (x, y) facing yaw, its legs in the walking stance, arms at rest (or `arms`), FALCON
        fresh, no plan (between rallies, frozen)."""
        rig, arb, d = self.rigs[i], self.arbs[i], self.data
        if i in self.open:
            self.owner_logs[i] += arb.owner_log
        rig.place(d, rig.rest, pos=(x, y, RB.STAND_Z), yaw=yaw)
        d.qpos[arb.qadr[ARM]] = self.arm_rest if arms is None else arms
        arb.reset(d, legs="agent") if i in self.walkerless else arb.reset(d)
        self.rows[i] = self.goals[i] = self.pending[i] = self.refused[i] = None
        self.waiting[i] = waiting.Waiting()
        self.load[i], self.load_peak[i] = 0.0, 0.0           # (D11: standing, no load left from before)
        self.placed[i] += 1
        mujoco.mj_kinematics(self.model, d)                  # its pose now (for the referee and the observation)

    def robot_state(self, i) -> dict:
        """Robot i's body as it knows it: where it stands and faces (x, y, yaw: its pelvis, the base the walking
        policy and the IMU ride on), its trunk's height and lean (z, roll, pitch: torso_link; the trunk's own heading
        is yaw plus the waist's yaw joint), the pelvis's velocity in the world (vx, vy, wz); its own sensors (the 29
        joints' angles and speeds in the arbiter's order, the pelvis's IMU); where its arm servos are being sent now,
        the walking command under way; whether it is down (fallen: D11)."""
        d, arb = self.data, self.arbs[i]
        jq, jqd = arb.measured(d)                            # the joint sensors' reading (exact when sensing is off)
        P, T = d.xmat[self.pelvis[i]].reshape(3, 3), d.xmat[self.torso[i]].reshape(3, 3)
        p, z = d.xpos[self.pelvis[i]], d.xpos[self.torso[i]][2]
        r = self.rigs[i]
        v = d.qvel[r.fvadr:r.fvadr + 6]
        pos, rate = lambda x: round(float(x), 4), lambda x: round(float(x), 3)      # m, rad: 0.1 mm; speeds: 1 mm/s
        return {"x": pos(p[0]), "y": pos(p[1]), "z": pos(z), "yaw": pos(math.atan2(P[1, 0], P[0, 0])),
                "pitch": pos(-math.asin(max(-1.0, min(1.0, T[2, 0])))), "roll": pos(math.atan2(T[2, 1], T[2, 2])),
                "vx": rate(v[0]), "vy": rate(v[1]), "wz": rate(P[:, 2] @ v[3:6]),
                "joints": [pos(x) for x in jq], "joint_speeds": [rate(x) for x in jqd],
                "pelvis_quat": [round(float(x), 5) for x in d.qpos[r.fqadr + 3:r.fqadr + 7]],
                "pelvis_gyro": [pos(x) for x in v[3:6]],
                "arm_targets": [pos(x) for x in arb.target()[ARM]],
                "arm_target_rates": [rate(x) for x in arb.qd_des[ARM]],
                "walk": [rate(x) for x in arb.cmd], "fallen": self.fallen(i), **self.open_state(i)}

    def walker_usage(self, i) -> dict:
        """Robot i's use of the walker over the whole match (opencontrol.walker_usage on its owner log since the
        start: the arbiter's own restarts at each placement)."""
        log = SimpleNamespace(owner_log=self.owner_logs[i] + self.arbs[i].owner_log)
        log.switches = lambda: Arbiter.switches(log)
        return walker_usage(log)

    def open_state(self, i) -> dict:
        """Open control's own sensors and control state (OpenArbiter.observe; nothing for the other robots): the 29
        targets in force, who has each joint group, the walker (whether it has the legs, its latest 12 leg targets,
        computed in the shadow while you have them) and the joints whose targets were saturated this step."""
        if i not in self.open:
            return {}
        a = self.arbs[i]
        pos = lambda v: [round(float(x), 4) for x in v]
        walker = {} if i in self.walkerless else {
            "walker": {"name": self.walkers[i], "active": a.owner["legs"] == "walk", "targets": pos(a.walker_q)}}
        return {"targets": pos(a.q_b), "owners": dict(a.owner), **walker,
                "saturated": sorted({j for j, _ in a.saturated})}

    def fallen(self, i) -> bool:
        """D11, the G1 fall rule: the pelvis below FALL_Z, the trunk (torso_link's z axis) tilted more than FALL_TILT
        from vertical, or the parts other than the feet carrying more than FALL_LOAD_N of the sand's and the net's
        load on average over FALL_LOAD_S (at any physics step of the last control step)."""
        d = self.data
        return bool(d.xpos[self.pelvis[i]][2] < RB.FALL_Z or d.xmat[self.torso[i]][8] < math.cos(FALL_TILT)
                    or self.load_peak[i] > FALL_LOAD_N)

    def ground_load(self):
        """After a physics step (D11): each robot's load on its parts other than the feet (the normal force of their
        contacts with the sand and the net) into the FALL_LOAD_S window; load_peak keeps the window mean's peak over
        the control step."""
        d, load = self.data, np.zeros(self.n)
        g, keys = self.contacts()
        if len(g):
            who = self._load_who[keys]
            for c in np.flatnonzero(who >= 0):
                mujoco.mj_contactForce(self.model, d, int(c), self._f6)
                load[who[c]] += self._f6[0]
        self.load[:, self.load_k % self.load.shape[1]] = load
        self.load_k += 1
        np.maximum(self.load_peak, np.add.reduce(self.load, axis=1) / self.load.shape[1], out=self.load_peak)   # (the mean)

    def upright(self, i) -> bool:
        """Standing or walking again (RoboCup's 'standing or walking posture'): the pelvis high, the trunk upright."""
        R = self.data.xmat[self.torso[i]].reshape(3, 3)
        return bool(self.data.xpos[self.pelvis[i]][2] > RB.UPRIGHT[0] and R[2, 2] > math.cos(RB.UPRIGHT[1]))

    def ground_xy(self, i) -> np.ndarray:
        """Where robot i is on the ground: its pelvis's (x, y)."""
        return self.data.xpos[self.pelvis[i]][:2].copy()

    def command(self, i, cmd) -> str | None:
        """A low-level command for robot i's arbiter from the next control step (the module's docstring): None, or why
        it was refused (then it changes nothing)."""
        return None if self.waiting[i].send(cmd, self.k) else self.take(i, cmd)

    def take(self, i, cmd) -> str | None:
        """Robot i's command taking over now (command)."""
        arb, d = self.arbs[i], self.data
        if cmd["type"] == "release":                         # (no such command since revision 32, the user's
            return "type must be joints, plan, walk or walk_plan"    # decision of 2026-11-03: the practice world too)
        if i in self.walkerless and (cmd["type"] == "walk" or "walk" in cmd or "v" in cmd or "goal" in cmd):
            return WALKERLESS
        if cmd["type"] == "joints":                          # open control: the robot's OpenArbiter, unchanged
            if i not in self.open:
                return "joints is the open robot control's command (the low level's players)"
            why = arb.command(d, **{k: cmd.get(k) for k in ("q", "walk", "qd", "tau", "kp", "kd")})
            if why is None:
                if "walk" in cmd or np.shape(cmd["q"])[-1] == arb.n:     # the legs: the walker's or yours now
                    self.rows[i] = self.goals[i] = None
                if "q" in cmd:
                    self.pending[i] = None                   # (a plan waiting for its 20 ms is replaced)
            return why
        if cmd["type"] == "walk":
            self.rows[i] = self.goals[i] = None
            return arb.walk(d, cmd["v"])
        if cmd["type"] == "plan" and "k0" not in cmd:
            return arb.plan(d, cmd["groups"], cmd["q"], cmd.get("qd"), cmd.get("tau"), cmd.get("kp"), cmd.get("kd"))
        if "q" in cmd:                                       # its plan first (refused: nothing changes)
            self.pending[i] = (cmd.get("k0", self.k), cmd)
            if why := self.send_plan(i):
                return why
        if "goal" in cmd:
            import navigate as NV
            x, y, speed = cmd["goal"]
            self.rows[i] = None
            self.goals[i] = NV.Navigator(self.walking[i], x, y, speed, cmd.get("face"), cmd.get("hold_face", False),
                                         lag=self.lags[i] or NV.LAG)
        elif "v" in cmd:
            v = np.asarray(cmd["v"], float)
            self.goals[i] = None
            self.rows[i] = (cmd.get("k0", self.k), v) if v.ndim == 2 else None
            if v.ndim == 1:
                arb.walk(d, v)
        return None

    def copy(self) -> "World":
        """A copy of the world (its model shared): it moves on the same, bit for bit. (Its MjData by copy.copy: the
        data alone, 0.5 ms; deepcopy copies the model with it, 30 ms.)"""
        memo = {id(m): m for m in list(sys.modules.values()) if m is not None}
        memo[id(self.model)] = self.model
        memo[id(self.data)] = copy.copy(self.data)
        for w in self.weights():
            memo[id(w)] = w
        return copy.deepcopy(self, memo)

    def __getstate__(self) -> dict:
        """What a copy or a pickle (planproc) carries: not a method wrapped on this world (b9's contacts: the class's)."""
        return {k: v for k, v in vars(self).items() if not callable(getattr(World, k, None))}

    def weights(self) -> list:
        """The walking policies' weights (read only: shared by a copy, sent once to the planner process)."""
        return [w for a in self.arbs for w in (getattr(a.rig.policy, k, None) for k in WEIGHTS) if w is not None]

    def preview(self, i, cmd, steps: int, lead: int = 0, after: int = 0, ball=None, track=None) -> dict:
        """Robot i `steps` control steps after it is sent cmd, `lead` steps from now, if nothing else changes, on a
        world of this robot alone (its state carried over: solo; the same physics but for the other robots and the
        ball, which a swing rarely meets): {trunk: (position, rotation, horizontal velocity) of its torso_link then,
        palms: (centre, normal: the y axis, velocity) of its left and right palm then, self_force: the strongest
        self-collision from cmd to `after` steps later (bodies/selfcollision.py Monitor: its 10 ms mean normal force,
        N), over_speed: the fastest joint then, each control step, ball: the ball's tosses and touches as (control
        steps from now, the event, its position and velocity at the end of that step), track: a palm's (centre, face
        normal: the y axis turned to the way it moves, linear and angular velocity, the effective mass at the face's
        middle along the normal) at each step from k_a to k_b steps from now}. ball: the ball resting on the robot's
        left palm ("held") or in flight from now ((position, velocity)); else none. track: (palm 0 left / 1 right, k_a,
        k_b). cmd: a command, or several sent in turn (one waiting for its k0)."""
        w = self.solo(i)
        if ball == "held":
            w.hold(0)
        elif ball is not None:
            w.ball.p, w.ball.v = np.array(ball[0], float), np.array(ball[1], float)
            w.ball.top = w.ball.top_before = float(w.ball.p[2])
        seen, palm = [], []

        def step(k):
            seen.extend((k, e, w.ball.p.copy(), w.ball.v.copy()) for e in w.step() if e["kind"] in ("toss", "touch"))
            if track and track[1] <= k <= track[2]:
                palm.append((k, *w.palm_state(track[0])))
        for k in range(lead):
            step(k + 1)
        for c in cmd if isinstance(cmd, list) else [cmd]:
            w.command(0, c)
        w.arbs[0].rig.selfcol.reset()
        fast = 0.0
        for k in range(steps + after):
            step(lead + k + 1)
            fast = max(fast, w.over_speed(0))
            if k == steps - 1:
                t, d = w.torso[0], w.data
                v = np.zeros(6)
                mujoco.mj_objectVelocity(w.model, d, mujoco.mjtObj.mjOBJ_BODY, t, v, 0)
                trunk = (d.xpos[t].copy(), d.xmat[t].reshape(3, 3).copy(), v[3:5].copy())
                palms = []
                for g in w.palms[0]:
                    mujoco.mj_objectVelocity(w.model, d, mujoco.mjtObj.mjOBJ_GEOM, g, v, 0)
                    palms.append((d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3)[:, 1].copy(), v[3:].copy()))
        return {"trunk": trunk, "palms": palms, "self_force": w.arbs[0].rig.selfcol.peak_force_10ms, "over_speed": fast,
                "ball": seen, "track": palm}

    def palm_state(self, side: int, i: int = 0):
        """Robot i's palm (0 left, 1 right): its centre, face normal (the y axis turned to the way the face moves),
        linear and angular velocity, the effective mass at the face's middle along the normal (impact.py)."""
        m, d, g = self.model, self.data, self.palms[i][side]
        v = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, v, 0)
        c, n = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3)[:, 1].copy()
        n = n if v[3:] @ n >= 0 else -n
        pt = c + n * m.geom_size[g][1]
        return c, n, v[3:].copy(), v[:3].copy(), impact.effective_mass(m, d, m.geom_bodyid[g], pt, n, self.dofs[i],
                                                                       self.stops[i])[0]

    def over_speed(self, i) -> float:
        """Robot i's fastest joint now, as a share of its speed limit (the robot library's servo does not brake a
        joint past it: a plan must keep within, plan.OVER_SPEED)."""
        a = self.arbs[i]
        return float(np.max(np.abs(self.data.qvel[a.vadr]) / a.speed))

    def ahead(self, i, steps: int) -> dict:
        """Robot i's state (robot_state) `steps` control steps from now if nothing changes (on its solo world)."""
        w = self.solo(i)
        for _ in range(steps):
            w.step()
        return w.robot_state(0)

    def solo(self, i) -> "World":
        """A world of robot i alone (cached per thread: the practice simulator's kind), its state set to robot i's:
        the joints, the velocities, the solver's warm start and the bias forces, the last step's poses (KINEMATICS),
        the arbiter's state and FALCON's memory, the walk and the plan under way or waiting."""
        is_open = i in self.open                         # (an open robot's solo world is open too, a runner's runs)
        key = (is_open, self.walkers[i])
        if not hasattr(_SOLO, "w"):
            _SOLO.w = {}
        if key not in _SOLO.w:
            _SOLO.w[key] = World(self.spec, [0.0, 0.0, 0.0], [], looks=False, n=1, open_robots=(0,) if is_open else (),
                                 players=(), walkerless=(0,) if self.walkers[i] == STAND else ())
            _SOLO.w[key].power = None
            if self.walkers[i] != _SOLO.w[key].walkers[0]:
                _SOLO.w[key].give(0, self.walkers[i])
        w, d = _SOLO.w[key], self.data
        sd = w.data
        r, a, sr, sa = self.rigs[i], self.arbs[i], w.rigs[0], w.arbs[0]
        for src, dst in ((np.r_[r.fqadr:r.fqadr + 7], np.r_[sr.fqadr:sr.fqadr + 7]), (a.qadr, sa.qadr)):
            sd.qpos[dst] = d.qpos[src]
        for src, dst in ((np.r_[r.fvadr:r.fvadr + 6], np.r_[sr.fvadr:sr.fvadr + 6]), (a.vadr, sa.vadr)):
            sd.qvel[dst], sd.qacc_warmstart[dst] = d.qvel[src], d.qacc_warmstart[src]
            sd.qfrc_bias[dst] = d.qfrc_bias[src]               # (read by the servo before the step computes it)
        src, dst = self.own(i), w.own(0)
        for kind, names in KINEMATICS.items():
            for name in names:
                getattr(sd, name)[dst[kind]] = getattr(d, name)[src[kind]]
        sd.time, w.k, w.wind = d.time, self.k, self.wind
        w.load[0], w.load_k, w.load_peak[0] = self.load[i], self.load_k, self.load_peak[i]   # (D11's load window)
        for k in ARBITER_STATE + (OPEN_STATE if is_open else ()):
            setattr(sa, k, copy.deepcopy(getattr(a, k)))
        sa.act.tau = a.act.tau.copy()
        for k in POLICY_STATE[self.walkers[i]]:
            setattr(sa.rig.policy, k, copy.deepcopy(getattr(a.rig.policy, k)))
        w.rows[0], w.goals[0], w.pending[0], w.waiting[0] = (copy.deepcopy(x[i]) for x in (self.rows, self.goals,
                                                                                            self.pending, self.waiting))
        w.ball.held, w.ball.p, w.ball.v = None, np.array([0.0, 0.0, -5.0]), np.zeros(3)
        return w

    def own(self, i) -> dict:
        """Robot i's bodies, geoms, sites and degrees of freedom (model order)."""
        m, r, a = self.model, self.rigs[i], self.arbs[i]

        def of(ids):
            return [k for k, b in enumerate(ids) if b in a.robot_bodies]
        return {"body": sorted(a.robot_bodies), "geom": of(m.geom_bodyid), "site": of(m.site_bodyid),
                "dof": np.r_[r.fvadr:r.fvadr + 6, a.vadr]}

    def walk_ahead(self, i) -> list | None:
        """Robot i's walking commands from now on (a walk_plan's rows, or its navigator's prediction), or None."""
        if self.goals[i] is not None:
            import navigate as NV
            return NV.rows(self.goals[i], self.robot_state(i), 300)
        if self.rows[i] is None:
            return None
        k0, w = self.rows[i]
        return [list(r) for r in w[self.k - k0:]] or None

    def send_plan(self, i) -> str | None:
        """Robot i's pending plan (a plan with k0, the plan part of a walk_plan), from the row of this step, if the
        arbiter takes it now; it stays pending while the arbiter's one-plan-per-20 ms rule holds it back."""
        k0, c = self.pending[i]
        j = self.k - k0
        if j >= len(c["q"]):
            self.pending[i] = None
            return None
        cut = {k: c[k][j:] for k in ("q", "qd", "tau") if c.get(k) is not None}
        why = self.arbs[i].plan(self.data, c["groups"], cut["q"], cut.get("qd"), cut.get("tau"), c.get("kp"),
                                c.get("kd"))
        if why is not None and why.startswith("one plan per"):
            return None
        self.pending[i], self.refused[i] = None, why
        return why

    # ------------------------------------------------------------------ one control step
    def step(self) -> list[dict]:
        """Advance one control step; the events of the ball and the net."""
        d, events, pm = self.data, [], self.power
        for i, arb in enumerate(self.arbs):
            for c in self.waiting[i].due(self.k):             # the commands whose step has come
                self.refused[i] = self.take(i, c)
            if self.pending[i] is not None:
                self.send_plan(i)
            if self.goals[i] is not None:                    # a goal: its navigator's command this step
                others = [(d.xpos[self.pelvis[j]][0], d.xpos[self.pelvis[j]][1]) for j in range(self.n) if j != i]
                arb.walk(d, self.goals[i].step(self.robot_state(i), others))     # (around the other robots)
            if self.rows[i] is not None:                     # a plan's walking command, then standing
                k0, w = self.rows[i]
                j = self.k - k0
                arb.walk(d, w[j] if j < len(w) else np.zeros(WALK))
                if j >= len(w):
                    self.rows[i] = None
            arb.begin_step(d)
        self.load_peak[:] = 0.0
        for sub in range(1, SUB + 1):
            for arb in self.arbs:
                arb.apply(d, sub)
            mujoco.mj_step(self.model, d)
            if pm is not None:
                pm.add(d)
            self._con = None
            self._con = self.contacts()
            self.ground_load()
            self.self_contacts()
            events += self.net_touches()
            events += self.ball_step()
        self._con = None
        if pm is not None:
            pm.close(float(d.time))
        self.k += 1
        d.mocap_pos[self.ball_mocap] = self.ball.p
        return events

    def contacts(self):
        """The physics step's contacts: their geom pairs (ncon x 2) and keys (min * ngeom + max), taken once a physics
        step for ground_load, self_contacts and net_touches (step keeps them in _con meanwhile)."""
        if self._con is not None:
            return self._con
        g = self.data.contact.geom[:self.data.ncon]
        return g, np.minimum(g[:, 0], g[:, 1]).astype(np.int64) * self.model.ngeom + np.maximum(g[:, 0], g[:, 1])

    def self_contacts(self):
        """The robots' self-collision records after a physics step (bodies/selfcollision.py Monitor.update; the
        arbiter's apply does not feed it). A robot with none of its pairs in contact and no event open only has its
        clock tick, as update does then (the contact keys computed once for the four)."""
        d = self.data
        g, keys = self.contacts()
        n = len(g)
        mons = [arb.rig.selfcol for arb in self.arbs]
        table = getattr(self, "_selfcol_table", None)
        if table is None or getattr(self, "_selfcol_mons", None) != [id(m) for m in mons]:
            table = np.zeros(self.model.ngeom ** 2, np.int64)   # contact key -> the robots (bits) it is a pair of
            for i, mon in enumerate(mons):
                table[np.asarray(mon.keys, np.int64)] |= 1 << i
            self._selfcol_table, self._selfcol_mons = table, [id(m) for m in mons]
        hit = int(np.bitwise_or.reduce(table[keys])) if n else 0
        for i, mon in enumerate(mons):
            if mon.open or hit >> i & 1:
                mon.update(d)
            else:
                mon.t += 1

    def net_touches(self) -> list[dict]:
        out, d = [], self.data
        g = self.contacts()[0]
        for k in np.nonzero((g == self.netg).any(axis=1))[0]:      # (the net's contacts only)
            c = d.contact[int(k)]
            i = self.owner.get(c.geom2 if c.geom1 == self.netg else c.geom1)
            if i is not None:
                out.append({"kind": "net", "robot": i, "t": round(d.time, 4)})
        return out

    # ------------------------------------------------------------------ the ball
    def held_pose(self, i):
        """(where a ball resting on robot i's left palm is: its centre r above the middle of the face, the palm's upward
        face normal)."""
        d, g = self.data, self.palms[i][SERVE_PALM]
        n = d.geom_xmat[g].reshape(3, 3)[:, 1]
        n = n if n[2] >= 0 else -n
        return d.geom_xpos[g] + n * (self.ball.r + self.model.geom_size[g][1]), n

    def hold(self, i) -> None:
        """The ball rests on robot i's left palm (a server before the toss)."""
        self.ball.held, self.palm_v, self.lifted = i, None, None

    def carry(self, t) -> list[dict]:
        """The ball carried on its robot's left palm: resting, it follows the face while the palm can hold it (facing
        up within atan(GRIP), else it rolls off; the face's acceleration along its normal not below gravity's: the palm
        pushes the ball, never pulls it); lifted off, it flies (with the face's velocity then), and lands back on the
        face, or has left the palm once LIFT above it: the toss (the events; at the moment it lifted off)."""
        b, i = self.ball, self.ball.held
        p, n = self.held_pose(i)
        v = impact.point_velocity(self.model, self.data, self.palms[i][SERVE_PALM], p - n * b.r)
        a = np.zeros(3) if self.palm_v is None else (v - self.palm_v) / H
        self.palm_v = v
        if self.lifted is None:
            b.p, b.v, b.top = p, v, float(p[2])
            if n[2] < COS_GRIP:
                return self.toss(i, t)
            if a @ n >= court.G @ n:
                return []
            self.lifted = t
        for _ in range(BALL_SUB):
            b.fly(BALL_DT, self.wind)
        gap = float((b.p - p) @ n)
        if gap <= 0.0:
            b.p, b.v, self.lifted = p, v, None
        elif gap > LIFT:
            return self.toss(i, self.lifted)
        return []

    def toss(self, i, t) -> list[dict]:
        """The ball has left robot i's palm at t: from now on it flies and meets what it meets."""
        self.ball.held, self.palm_v, self.lifted = None, None, None
        return [{"kind": "toss", "robot": i, "t": t}]

    def ball_step(self) -> list[dict]:
        """After a physics step: the ball carried, or BALL_SUB steps of its own (BALL_DT) against the robots as they
        are after the physics step (a palm moves about 1 cm in 1 ms)."""
        if self.ball.held is not None:
            return self.carry(round(self.data.time, 4))
        out = []
        for j in range(BALL_SUB - 1, -1, -1):
            out += self.ball_substep(round(self.data.time - j * BALL_DT, 4))
        return out

    def ball_substep(self, t) -> list[dict]:
        """One BALL_DT step of the free ball ending at game time t: its flight, then what it meets."""
        d, b, out = self.data, self.ball, []
        p0 = b.p.copy()
        b.fly(BALL_DT, self.wind)
        near2 = ((d.xpos[self.pelvis_ids] - b.p) ** 2).sum(axis=1)     # (the screens: EPS)
        for i in range(self.n):
            if near2[i] > (NEAR + EPS) ** 2 or (near2[i] >= (NEAR - EPS) ** 2
                                                 and np.linalg.norm(b.p - d.xpos[self.pelvis[i]]) > NEAR):
                continue
            for g in self.palms[i]:
                hit = impact.sphere_box(b.p, b.r, d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3),
                                        self.model.geom_size[g])
                if hit and self.contact(g, hit, b.e_hand):
                    out.append(self.touch(i, t, "palm", d.geom_xpos[g]))
            ids, cand = self.part_ids[i], None
            for k, g in enumerate(self.parts[i]):
                if cand is None:                             # the parts body_hit may meet, for the ball where it is
                    reach = self.part_rb[i] + (b.r + EPS)
                    cand = ((d.geom_xpos[ids] - b.p) ** 2).sum(axis=1) <= reach * reach
                if not cand[k]:
                    continue
                hit = self.body_hit(g)
                if hit:
                    cand = None                              # the contact moves the ball: screen the rest again
                    if self.contact(g, hit, b.e_body):
                        out.append(self.touch(i, t, "body", d.geom_xpos[g]))
        hit = court.net_contact(b) if abs(b.p[0]) < b.r + NET_T + EPS else None
        if hit:
            b.hit(hit[1], np.zeros(3), b.e_net)
            b.p = hit[2] + hit[1] * b.r
        c = court.crossing(p0, b.p)
        if c is not None:
            if c[2] + b.r < court.NET_TOP - court.NET_DEPTH:
                out.append({"kind": "under", "t": t})
            else:
                out.append({"kind": "cross", "t": t, "point": [float(x) for x in c],
                            "inside": court.in_crossing_space(c, b.r)})
        if court.antenna_touch(b):
            out.append({"kind": "antenna", "t": t})
        if court.landed(b):
            out.append({"kind": "land", "t": t, "point": [float(b.p[0]), float(b.p[1])], "top": round(b.top, 4)})
        return out

    def touch(self, i, t, part, where) -> dict:
        x, y = self.ground_xy(i)                                  # where the robot stands (its pelvis)
        return {"kind": "touch", "robot": i, "t": t, "part": part, "palm_x": float(where[0]),
                "palm_z": float(where[2]), "robot_x": float(x), "robot_y": float(y), "vx": float(self.ball.v[0]),
                "top": round(self.ball.top_before, 4)}

    def body_hit(self, g):
        """The ball against robot geom g (a mesh: its convex hull; MuJoCo's mj_geomDistance from the ball's geom at
        the ball's position): (depth, normal from the geom to the ball, the geom's surface point) or None."""
        d, m, b = self.data, self.model, self.ball
        if np.linalg.norm(b.p - d.geom_xpos[g]) > m.geom_rbound[g] + b.r:
            return None
        d.geom_xpos[self.ballg] = b.p                         # the mocap ball's geom where the ball is now
        ft = np.zeros(6)
        dist = mujoco.mj_geomDistance(m, d, self.ballg, g, 0.0, ft)
        if dist >= 0.0:
            return None
        n = b.p - ft[3:]
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            return None
        return -dist, n / nn, ft[3:].copy()

    def contact(self, g, hit, e) -> bool:
        """Apply the impulse of a ball contact with robot geom g (impact.py: the robot's effective mass at the point,
        the opposite impulse on its velocities); True if they were approaching."""
        depth, n, point = hit
        b, m, d = self.ball, self.model, self.data
        i = self.owner[g]
        m_eff, per = impact.effective_mass(m, d, m.geom_bodyid[g], point, n, self.dofs[i], self.stops[i])
        P = b.hit(n, impact.point_velocity(m, d, g, point), e, m_eff)
        d.qvel -= P * per
        b.p = b.p + n * depth                                # no overlap left
        if P > 0.0:                                          # a contact: the ball's top counts from here
            b.top_before, b.top = b.top, float(b.p[2])
        return P > 0.0
