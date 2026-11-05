"""The world: the field, the ball, the bat and the nine G1s in MuJoCo (scene.py), stepped in control steps of 20 ms
(10 physics steps of 2 ms). Each physics step: every robot's arbiter drives its motors (g1team.Players), the ball's
air forces (ball.aero), MuJoCo's step, the ball off the bat (ball.impact), the fielders' holds (hands.Hands), the
ball's contacts and the robots touching each other as events for the referee. No rules here (referee.py).
A low-level player's robots are under open robot control (set_control: the library's OpenArbiter, g1team.py). An offence
slot not in the game (park) stands frozen under the ground off the field with its contacts off (no torque, no
walking policy: g1team.Players.park); the bat is in the hands of the slot that bats (arm_bat). A fallen robot's
motors are in Unitree's damping state until it is stood up (D15, sport.toml [falls]: _damp).
"""
from __future__ import annotations

import copy
import math
import os
import sys

import mujoco
import numpy as np

import ball as BL
import field as F
import robots as R
import scene as S
import simplify  # RCB_BB_PHYS_MS (S.H), RCB_BB_CTRL_MS (DT)
from bodies.unitree_g1.body import quat_z
from core.spec import load
from g1team import Players
from hands import Hands

DT = simplify.CTRL_S                             # s: the control step (20 ms; RCB_BB_CTRL_MS: simplify.py)
SUB = 10 if S.H == 0.001 else int(round(DT / S.H))   # physics steps per control step (RCB_BB_PHYS_MS: simplify.py)
PEAK_SUB = 10 if S.H == 0.001 else int(round(0.01 / S.H))   # physics steps of the power cap's peak window (10 ms, D16)
WALKING = {"vx_max_m_s": 0.8, "vy_max_m_s": 0.5, "wz_max_rad_s": 1.0, "accel_m_s2": 2.0, "vy_gain": 0.76,
           "min_speed_m_s": 0.2, "min_turn_rad_s": 0.8, "heading_gain_1_s": 3.0}   # navigate.py (field hockey's)
GROUND_TOL = 0.003                               # m: a ball whose centre is this near its radius is on the ground
HOLD = int(round(3.0 / DT))                      # control steps (3 s) placed robots stood in frozen time, the batter's,
                                                 # the pitcher's and the catcher's legs held: their trunks still by
                                                 # then (held from a shallow stance they sway for 2 s; a pitch at
                                                 # once and one 1 s later left 5 deg apart). Their state then is
                                                 # robots.SETTLED (calibrate.py settled), which stand_ready puts them
                                                 # in: no frozen-time steps at a pitch
FALLS = load(os.path.dirname(os.path.abspath(__file__)))["falls"]   # D15: a fallen robot's motors
FALL_DAMPING = FALLS["damping"]                  # "all": every fallen robot's; "opponents": the official opponent's only
DAMP_KD = float(FALLS["kd_n_m_s_rad"])           # N m s / rad: each motor's torque -DAMP_KD qd while it is down
assert FALL_DAMPING in ("all", "opponents"), FALL_DAMPING
GETUP_S = 3.0                                    # s: a fallen robot is stood up where it stands this long after
SUPPORT_STEPS = int(round(R.SUPPORT_S / DT))     # control steps: down()'s window of the ground force on the body
POWER_STEPS = int(round(R.POWER_WINDOW_S / DT))    # control steps: the power meter's sustained window
BAT_R = [(R.BAT["s"][k][1], R.BAT["r"][k]) for k in ("handle", "taper", "barrel")]   # (end s, radius) along the bat
BAT_REACH = abs(R.BAT["grip_left"]) + R.BAT["length"] + max(r for _, r in BAT_R) + BL.RADIUS + 0.05   # m: a ball
# centre farther than this from the bat's origin is off every point of it by more than any radius (_off_the_bat)
BAT_JUMP = 0.2                                   # m: the ball or the bat moved farther in a physics step jumped (placed),
# not flown: a 40 m/s ball moves 0.08 m a 2 ms step (_off_the_bat then meets the bat at the step's end only)
BAT_DOWN = (0.7071068, 0.7071068, 0.0, 0.0)      # the bat lying on the ground, its axis along y (a dropped bat's pose)
PARK = (-40.0, -20.0, 5.0, 3.0)                  # m: parked slot k at (x, y0 + k dy), depth under the ground


def bat_radius(s: float) -> float:
    return next(r for end, r in BAT_R if s <= end + 1e-9)


def swept_touch(c0, k0, a0, c1, k1, a1):
    """The ball's first touch of the bat within a physics step, the ball's centre moved linearly from c0 to c1 and the
    bat's knob and axis from (k0, a0) to (k1, a1): (tau, s, g) at the touch, tau its share of the step, s its point
    on the bat (the ball's centre's projection on the axis then), g the ball's centre less the axis's point at s
    (|g| = bat_radius(s) + BL.RADIUS: the normal). None if they do not touch on the way, or touch at the step's start
    already (met then, or parting)."""
    L = R.BAT["length"]
    s = float(np.clip((c1 - k1) @ a1, 0.0, L))
    for i in range(4):                               # s at the touch (it moves little within a step)
        g0 = c0 - (k0 + s * a0)
        dg = c1 - (k1 + s * a1) - g0
        rho = bat_radius(s) + BL.RADIUS
        A, B, C = dg @ dg, g0 @ dg, g0 @ g0 - rho * rho
        if C <= 0.0 or A < 1e-12:
            return None
        disc = B * B - A * C
        tau = (-B - math.sqrt(disc)) / A if disc >= 0.0 else -B / A    # the touch, or else the closest pass
        t = min(max(tau, 0.0), 1.0)
        at = a0 + t * (a1 - a0)
        st = float(np.clip((c0 + t * (c1 - c0) - (k0 + t * (k1 - k0))) @ at / np.linalg.norm(at), 0.0, L))
        if abs(st - s) < 1e-5 or i == 3:
            break
        s = st
    if disc < 0.0 or not 0.0 <= tau <= 1.0:
        return None
    return tau, s, g0 + tau * dg


class NoReach:
    """No platform reach: the world where the platform's skills are not shipped (the practice sandbox and service,
    sport.toml [package]: fielding.py is private_official). A low-level world never reaches (World.command refuses
    reach under open robot control); idle, it is what an idle fielding.Reacher is (memory [], the same state hash)."""

    def __init__(self):
        self.jobs: dict = {}

    def start(self, i, target, seconds, k, face=None):
        raise ValueError("reach is the platform's IK (fielding.Reacher), not shipped in the practice world")

    def stop(self, i):
        self.jobs.pop(i, None)

    def hold(self, team, i, k):
        pass

    def step(self, team, data, k):
        pass

    def memory(self) -> list:
        return []


def reacher():
    """The platform's reach (fielding.Reacher, a platform skill: the high level's and the scripted team's), or NoReach
    where it is not shipped (sport.toml [package] lazy_private world.py:fielding)."""
    try:
        from fielding import Reacher
    except ImportError:
        return NoReach()
    return Reacher()


class World:
    def __init__(self, n: int = R.N, looks: bool = True):
        """n robots (the first n: robots.N in a match), each on the plain arbiter with FALCON on the legs until
        set_control; looks: the field's looks (visual only)."""
        self.n = n
        self.xml = S.scene_xml(n, looks)                          # the looks: visual only (the same physics)
        m = self.model = mujoco.MjModel.from_xml_string(self.xml)
        S.contact_bits(m, n)
        d = self.data = mujoco.MjData(m)
        self.team = Players(m, d, n, WALKING)
        self.hands = Hands(m, d, n, S.H)
        self.reacher = reacher()                 # the platform's reaches of the gloves' pockets (fielding.py)
        self.ball = m.body("ball").id
        self.ball_geom = m.geom("ball").id
        j = m.body_jntadr[self.ball]
        self.bq, self.bv = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.has_bat = n > R.BATTER
        self.bat_last = None                       # the ball's centre and the bat's (knob, axis) at the last physics step
        self.batter_slot = None                  # the offence slot holding the bat (arm_bat), or None
        if self.has_bat:
            self.bat = m.body(R.BAT_P + "bat").id
            jb = m.body_jntadr[self.bat]
            self.batq, self.batv = m.jnt_qposadr[jb], m.jnt_dofadr[jb]
            self.bat_eqs = {i: [m.equality(R.prefix(i) + "bat_left").id, m.equality(R.prefix(i) + "bat_right").id]
                            for i in R.OFFENCE if i < n}
            self.bat_hands = {i: m.body(R.prefix(i) + "left_wrist_yaw_link").id for i in self.bat_eqs}
        self.geom_kind = self._geom_kinds()
        self.body_geoms = [[g for g in range(m.ngeom) if self.geom_kind[g] == i and m.geom_contype[g]]
                           for i in range(n)]                  # each robot's collision geoms
        feet = [set(range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])) for f in self.team.feet
                for b in f]
        gloves = {m.geom(R.prefix(i) + g).id for i in R.DEFENCE if i < n for g in R.GLOVE_GEOMS}
        self.not_feet = [np.array([g for g in self.body_geoms[i] if not any(g in s for s in feet) and g not in gloves])
                         for i in range(n)]             # what down() watches: a glove on the ground is no fall
        self.kind_nf = np.full(m.ngeom, -1)             # per geom: the robot whose not_feet it is, else -1
        for i, nf in enumerate(self.not_feet):
            self.kind_nf[nf] = i
        self.support = np.zeros((n, SUPPORT_STEPS))     # per robot: its not_feet's ground force (N) over each of the
        self._f6 = np.zeros(6)                          # last SUPPORT_STEPS control steps (the mean; down())
        self.p_aid = np.array([self.team.arbs[i].aid for i in range(n)])     # the power meter (meter_power): each
        self.p_vadr = np.array([self.team.arbs[i].vadr for i in range(n)])   # robot's 29 motors and their joints
        self.power = np.zeros(n)                        # W: this control step's mean positive mechanical power
        self.power_ring = np.zeros((n, POWER_STEPS))    # the last POWER_STEPS control steps' (power_1s: their mean)
        self.metering = True                            # off in frozen time (stand_still)
        self.ground = m.geom("ground").id
        self.flag = np.zeros(m.ngeom, np.uint8)         # per geom, what a contact of it may need (step: the checks
        self.flag[self.ground] |= F_GROUND              # a physics step's contacts need, none for most: feet on the
        self.flag[self.ball_geom] |= F_BALL             # ground)
        self.flag[self.kind_nf >= 0] |= F_NOT_FEET
        self.flag[(self.geom_kind >= 0) & (self.geom_kind < n)] |= F_ROBOT
        self.bits = (m.geom_contype.copy(), m.geom_conaffinity.copy())   # every geom's contact bits (park: off)
        self.robot_geoms = [np.array([g for g in range(m.ngeom) if self.geom_kind[g] == i]) for i in range(n)]
        self.pair_geoms = (m.pair_geom1.copy(), m.pair_geom2.copy())   # the explicit pairs as compiled; a parked
        self.robot_pairs = [np.flatnonzero((self.geom_kind[m.pair_geom1] == i) | (self.geom_kind[m.pair_geom2] == i))
                            for i in range(n)]                  # robot's (its own and the bat's with it): _contacts
        self.robot_dofs = [np.r_[self.team.rigs[i].fvadr:self.team.rigs[i].fvadr + 6, self.team.arbs[i].vadr]
                           for i in range(n)]
        self.frictionloss = m.dof_frictionloss.copy()   # the joints' friction as compiled (a parked robot's: none)
        self.robot_body_ids = [np.array(sorted(self.team.arbs[i].robot_bodies)) for i in range(n)]
        self.step_n = 0                          # physics steps
        self.placed = {}                         # robot -> (x, y, yaw) it was last placed at (place)
        self.fell: dict[int, int] = {}           # robot -> physics step it fell
        self.damp_only: set | None = None if FALL_DAMPING == "all" else set()   # the robots a fall puts in the
                                                 # damping state (_damp): None every robot; else these (the Match
                                                 # sets the official opponent's at each placing: [falls] "opponents")
        self.events: list[dict] = []             # this control step's events
        self.pending_release: dict = {}   # robot -> (physics steps after its walk_plan's rows start, timing draw)

    # ------------------------------------------------------------------ setting up (frozen time)
    def _geom_kinds(self) -> np.ndarray:
        """Per geom what the ball meets: -1 nothing, robot i (0..), or a field part (GROUND, FENCE, NET)."""
        m = self.model
        kind = np.full(m.ngeom, -1)
        for i in range(self.n):
            for b in self.team.arbs[i].robot_bodies:
                kind[m.body_geomadr[b]:m.body_geomadr[b] + m.body_geomnum[b]] = i
        for g in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name == "ground":
                kind[g] = GROUND
            elif name.startswith("fence"):
                kind[g] = FENCE
            elif name == "net":
                kind[g] = NET
        return kind

    @property
    def k(self) -> int:
        return self.team.k

    def set_open(self, i: int, on: bool):
        """Robot i under open robot control (a low-level player's robot) or not, from its next placement on
        (g1team.Players.set_open)."""
        self.team.set_open(i, on)

    def set_control(self, i: int, on: bool, legs=None, plain_hold: bool = False):
        """g1team.Players.set_control: open robot control, or the plain arbiter with FALCON or (legs) the runner;
        plain_hold: an open robot placed held as the plain arbiter's (a peer level's)."""
        self.team.set_control(i, on, legs, plain_hold)

    def is_open(self, i: int) -> bool:
        return i in self.team.open

    def place(self, i: int, x: float, y: float, yaw: float, upper=None, stand: bool = True, bat: bool | None = None):
        """Robot i standing at (x, y) facing yaw in its role's stance (robots.stance_of: the batter's (the robot with
        the bat), the pitcher's, the catcher's; every other robot, or stand False: its walking policy's own;
        g1team.place), its upper body at its ready pose (or `upper`), its contacts on (a parked slot back in the game);
        bat (default: robot 0, the small worlds' batter): the bat in its hands."""
        if i in self.team.parked:
            self._contacts(i, True)
        bats = (i == R.BATTER if bat is None else bat) and self.has_bat
        self.team.place(i, x, y, yaw, upper, R.stance_of(i, bats) if stand else None)
        self.placed[i] = (float(x), float(y), float(yaw))
        self.fell.pop(i, None)
        self.support[i] = 0.0
        if bats:
            self.arm_bat(i)

    def park(self, i: int):
        """Offence slot i off the field: frozen under the ground far away, no contacts (g1team.Players.park); the bat
        dropped if it held it."""
        if self.batter_slot == i:
            self.drop_bat()
        k = R.OFFENCE.index(i) if i in R.OFFENCE else i
        self.team.park(i, PARK[0], PARK[1] + PARK[2] * k, PARK[3])
        self._contacts(i, False)
        self.fell.pop(i, None)
        self.pending_release.pop(i, None)
        self.reacher.stop(i)

    def parked(self, i: int) -> bool:
        return i in self.team.parked

    def _contacts(self, i: int, on: bool):
        """Robot i's geoms' contact bits as compiled (on) or none, and its bodies' (the broad phase's) with them; its
        explicit pairs as compiled (on) or (off: parked, frozen) each made the pair of two of its geoms whose bounding
        spheres are apart, which the collision's bounding-sphere test drops at once (a parked robot's pairs make no
        contact; the contacts of the others and their order are the same); its joints' friction as compiled (on) or
        none (off: no constraint rows; each robot is its own constraint island, solved alone, so the others' rows
        and solutions are the same; the parked robot's accelerations differ, freeze undoes its motion, and the match
        clears every warm start when it places a parked slot back: World.settle)."""
        m, g = self.model, self.robot_geoms[i]
        dofs = self.robot_dofs[i]
        m.dof_frictionloss[dofs] = self.frictionloss[dofs] if on else 0.0
        if len(g):
            m.geom_contype[g] = self.bits[0][g] if on else 0
            m.geom_conaffinity[g] = self.bits[1][g] if on else 0
        p = self.robot_pairs[i]
        if len(p) and on:
            m.pair_geom1[p], m.pair_geom2[p] = self.pair_geoms[0][p], self.pair_geoms[1][p]
        elif len(p):
            d = self.data
            mujoco.mj_kinematics(m, d)
            z = d.geom_xpos[g, 2]
            lo, hi = int(g[np.argmin(z)]), int(g[np.argmax(z)])
            gap = np.linalg.norm(d.geom_xpos[lo] - d.geom_xpos[hi]) - m.geom_rbound[lo] - m.geom_rbound[hi]
            assert gap > m.pair_margin[p].max() + 0.1, (i, gap)
            m.pair_geom1[p], m.pair_geom2[p] = lo, hi
        for b in self.robot_body_ids[i]:
            gs = slice(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
            m.body_contype[b] = np.bitwise_or.reduce(m.geom_contype[gs], initial=0)
            m.body_conaffinity[b] = np.bitwise_or.reduce(m.geom_conaffinity[gs], initial=0)

    def arm_bat(self, i: int = R.BATTER):
        """The bat in offence slot i's hands (its left palm's GRIP pose; its hands' constraints on, the others' off)."""
        m, d = self.model, self.data
        mujoco.mj_kinematics(m, d)
        b = self.bat_hands[i]
        Rw = d.xmat[b].reshape(3, 3)
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, d.xquat[b], np.array(R.GRIP))
        d.qpos[self.batq:self.batq + 3] = d.xpos[b] + Rw @ np.array(R.PALM)
        d.qpos[self.batq + 3:self.batq + 7] = q
        d.qvel[self.batv:self.batv + 6] = 0.0
        for j, eqs in self.bat_eqs.items():
            for e in eqs:
                d.eq_active[e] = int(j == i)
        self.batter_slot = i
        mujoco.mj_kinematics(m, d)

    def drop_bat(self):
        """The batter lets the bat go: it is taken off the field at once (a bat boy), laid still behind the backstop
        (a light thin free body tumbling on the ground can go numerically unstable: MuJoCo then resets the world)."""
        d = self.data
        for eqs in self.bat_eqs.values():
            for e in eqs:
                d.eq_active[e] = 0
        self.batter_slot = None
        d.qpos[self.batq:self.batq + 3] = (F.BACKSTOP - 1.0, 1.5, R.BAT["r"]["barrel"] + 0.005)
        d.qpos[self.batq + 3:self.batq + 7] = BAT_DOWN
        d.qvel[self.batv:self.batv + 6] = 0.0

    def bat_held(self, i: int | None = None) -> bool:
        """Does a slot (or slot i) hold the bat?"""
        return self.has_bat and self.batter_slot is not None and (i is None or i == self.batter_slot)

    def put_ball(self, pos, vel=(0.0, 0.0, 0.0), spin=(0.0, 0.0, 0.0)):
        """The ball free at pos with velocity vel and spin (world frame); any hold let go."""
        self.hands.reset()
        d = self.data
        d.qpos[self.bq:self.bq + 3], d.qpos[self.bq + 3:self.bq + 7] = pos, (1.0, 0.0, 0.0, 0.0)
        d.qvel[self.bv:self.bv + 3], d.qvel[self.bv + 3:self.bv + 6] = vel, spin

    def stand_still(self, n: int):
        """The placed robots stand n control steps in frozen time (the match's control step count kept; no events)."""
        k, self.metering = self.team.k, False
        for _ in range(n):
            self.step()
        self.team.k, self.events, self.metering = k, [], True
        self.team.skip_log()                     # none of the match's control steps (walker_usage)

    def stand_ready(self, settled: bool = True):
        """After placing (robots.STANDS): the batter's, the pitcher's and the catcher's legs held in their stance
        until their next command (g1team.Players.stance_hold: a player's robot's legs the player's at the stance's
        targets, the caps' gains and its static torques fed forward; the scripted team's held at the caps: the stance
        their swings and pitches were calibrated in), each put in the state HOLD steps of standing so held leave it in
        (robots.SETTLED: its stance's and control's, relative to its placement), the bat and the ball back in hand: no
        steps (the world's real time: a pitch's placing never stalls it). settled False, or a stance without its
        SETTLED entry: the robots stand HOLD steps in frozen time instead (calibrate.py settled measures them so)."""
        held = [(i, name) for i, name in ((self.batter_slot, "batter"), (R.PITCHER if self.n > R.PITCHER else None,
                                                                         "pitcher"),
                                          (R.CATCHER if self.n > R.CATCHER else None, "catcher"))
                if i is not None and i not in self.team.parked]
        for i, name in held:
            self.team.stance_hold(i, name)
        keys = [(i, self.settled_key(i, name)) for i, name in held]
        if not settled or any(k not in R.SETTLED for _, k in keys):
            return self.stand_still(HOLD)
        for i, k in keys:
            self.put_state(i, R.SETTLED[k])
            self.team.arbs[i].begin_step(self.data)        # its hold in force now (its gains and torques observed)
        self.team.skip_log()                               # (a placing's, none of the match's control steps)
        if self.batter_slot is not None:
            self.arm_bat(self.batter_slot)
        if self.hands.holder is not None:
            self.hands.give(*self.hands.holder)
        mujoco.mj_forward(self.model, self.data)

    def settled_key(self, i: int, name: str) -> str:
        """robots.SETTLED's key of robot i held in stance `name`: name/open or name/plain (its hold:
        Players.stance_hold)."""
        return f"{name}/{'open' if self.is_open(i) and i not in self.team.held_plain else 'plain'}"

    def state_of(self, i: int) -> dict:
        """Robot i's state relative to where it was placed (place's x, y, yaw): its pelvis's position (ahead, left,
        up) and orientation, its velocity (linear in that frame, angular in its own), its 29 joints' angles and
        speeds, its motors' last torques (robots.SETTLED's entries)."""
        r, arb, d = self.team.rigs[i], self.team.arbs[i], self.data
        x, y, yaw = self.placed[i]
        c, s = math.cos(yaw), math.sin(yaw)
        p, v = d.qpos[r.fqadr:r.fqadr + 3], d.qvel[r.fvadr:r.fvadr + 3]
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array(quat_z(-yaw)), d.qpos[r.fqadr + 3:r.fqadr + 7])
        rot = lambda u: [c * u[0] + s * u[1], -s * u[0] + c * u[1], u[2]]     # noqa: E731 (into the frame)
        return {"pos": rot(p - [x, y, 0.0]), "quat": q.tolist(), "vel": rot(v),
                "angvel": d.qvel[r.fvadr + 3:r.fvadr + 6].tolist(), "q": d.qpos[arb.qadr].tolist(),
                "qd": d.qvel[arb.vadr].tolist(), "tau": arb.act.tau.tolist()}

    def put_state(self, i: int, st: dict):
        """Robot i in state st (state_of's) relative to where it was placed."""
        r, arb, d = self.team.rigs[i], self.team.arbs[i], self.data
        x, y, yaw = self.placed[i]
        c, s = math.cos(yaw), math.sin(yaw)
        rot = lambda u: np.array([c * u[0] - s * u[1], s * u[0] + c * u[1], u[2]])   # noqa: E731 (out of it)
        d.qpos[r.fqadr:r.fqadr + 3] = rot(st["pos"]) + [x, y, 0.0]
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array(quat_z(yaw)), np.asarray(st["quat"], float))
        d.qpos[r.fqadr + 3:r.fqadr + 7] = q / np.linalg.norm(q)
        d.qvel[r.fvadr:r.fvadr + 3], d.qvel[r.fvadr + 3:r.fvadr + 6] = rot(st["vel"]), st["angvel"]
        d.qpos[arb.qadr], d.qvel[arb.vadr] = st["q"], st["qd"]
        arb.act.reset(st["tau"])
        mujoco.mj_kinematics(self.model, d)

    def settle(self):
        """After placing: the kinematics, the solver's warm start cleared."""
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ the ball
    def ball_pos(self) -> np.ndarray:
        return self.data.qpos[self.bq:self.bq + 3].copy()

    def ball_vel(self) -> np.ndarray:
        return self.data.qvel[self.bv:self.bv + 3].copy()

    def ball_spin(self) -> np.ndarray:
        """The ball's spin (rad/s, the world's frame)."""
        Rb = np.zeros(9)
        mujoco.mju_quat2Mat(Rb, self.data.qpos[self.bq + 3:self.bq + 7])
        return Rb.reshape(3, 3) @ self.data.qvel[self.bv + 3:self.bv + 6]

    def _air(self):
        d = self.data
        d.xfrc_applied[self.ball] = 0.0
        if self.hands.holder is None:
            v = d.qvel[self.bv:self.bv + 3]
            f, tau = BL.aero(v, self.ball_spin())
            if d.qpos[self.bq + 2] <= BL.RADIUS + GROUND_TOL:      # on the ground: the grass's drag too
                f = f - BL.MASS * BL.GRASS_K * np.array([v[0], v[1], 0.0])
            d.xfrc_applied[self.ball, :3], d.xfrc_applied[self.ball, 3:] = f, tau

    def bat_axis(self):
        """The bat's knob point and unit axis (knob -> tip) now, from its free joint."""
        d = self.data
        Rb = np.zeros(9)
        mujoco.mju_quat2Mat(Rb, d.qpos[self.batq + 3:self.batq + 7])
        Rb = Rb.reshape(3, 3)
        knob = d.qpos[self.batq:self.batq + 3] + Rb @ np.array([0.0, 0.0, R.BAT["grip_left"]])
        return knob, -Rb[:, 2]

    def _off_the_bat(self) -> dict | None:
        """The ball meeting the bat this physics step (the bat's capsules against the ball's sphere): the impulse. Met
        on the step's motion (swept_touch: the ball and the bat moved linearly from the last physics step) at its first
        touch, its point s and normal the touch's; a pass through the bat between two steps is met too (at 2 ms a pitch
        and a swung bat close by about 4 cm a step: met at the step's end only, the ball sat deep in the barrel, its
        normal turned aside and the ball sent off foul or backward, slower, and a grazing pass went through). Without
        the last step (the ball just let go, or placed: BAT_JUMP) at the step's end only. The ball is put at the touch
        (out of the barrel along its normal, at the bat's point now: the impulse's lever on the ball its radius), the
        impulse the bodies' velocities now."""
        last, self.bat_last = self.bat_last, None
        if not self.has_bat or self.hands.holder is not None:
            return None
        d = self.data
        c = d.qpos[self.bq:self.bq + 3].copy()
        far = c - d.qpos[self.batq:self.batq + 3]
        if far @ far > BAT_REACH * BAT_REACH:
            return None
        knob, a = self.bat_axis()
        self.bat_last = (c, knob, a)
        touch = None
        if last is not None and max(np.linalg.norm(c - last[0]), np.linalg.norm(knob - last[1])) < BAT_JUMP:
            touch = swept_touch(*last, c, knob, a)
        if touch is not None:
            _, s, gap = touch
            if 0.0 < s < R.BAT["length"]:
                gap = gap - (gap @ a) * a                  # off the axis as it is now (it turned since the touch)
        else:
            s = float(np.clip((c - knob) @ a, 0.0, R.BAT["length"]))
            gap = c - (knob + s * a)
        p = knob + s * a
        dist = float(np.linalg.norm(gap))
        r = bat_radius(s)
        if dist < 1e-9 or (touch is None and dist > r + BL.RADIUS):
            return None
        n = gap / dist
        d.qpos[self.bq:self.bq + 3] = p + (r + BL.RADIUS) * n           # at the touch: out of the barrel
        mujoco.mj_fwdPosition(self.model, d)
        e = BL.cor(s, R.SWEET)
        P = BL.impact(self.model, d, self.ball, self.bat, p + r * n, n, e)
        if P is None:                                                  # parting: the ball where it was
            d.qpos[self.bq:self.bq + 3] = c
            mujoco.mj_fwdPosition(self.model, d)
            return None
        self.bat_last = (d.qpos[self.bq:self.bq + 3].copy(), knob, a)   # where it left the bat
        v = d.qvel[self.bv:self.bv + 3]
        return {"ev": "bat", "s": round(s, 4), "cor": round(e, 3), "exit": [round(float(x), 3) for x in v]}

    def _ball_contacts(self, g) -> list[dict]:
        """What the ball touches this physics step (g: its contacts' geoms): the ground, the fence, the net, a robot."""
        if not len(g):
            return []
        hit = np.flatnonzero((g[:, 0] == self.ball_geom) | (g[:, 1] == self.ball_geom))
        out = []
        for j in hit:
            other = g[j, 1] if g[j, 0] == self.ball_geom else g[j, 0]
            out.append(int(self.geom_kind[other]))
        return [{"ev": "touch", "what": k} for k in sorted(set(out)) if k != -1]

    def _bumps(self, g) -> set[tuple[int, int]]:
        """The pairs of robots touching each other this physics step (g: its contacts' geoms)."""
        if not len(g):
            return set()
        k = self.geom_kind[g]
        robot = (k >= 0) & (k < self.n)
        k = k[robot.all(axis=1) & (k[:, 0] != k[:, 1])]
        return {(int(min(a, b)), int(max(a, b))) for a, b in k}

    # ------------------------------------------------------------------ stepping
    def robot_state(self, i: int) -> dict:
        """Robot i as its side observes it (the observation's robots entry): its pose and joints, what it holds, the
        batter's bat, fallen."""
        st = self.team.state(i)
        h = self.hands.holder
        st["holding"] = h[1] if h is not None and h[0] == i else None
        st["bat"] = self.bat_held(i) if i in R.OFFENCE else None
        st["fallen"] = self.fallen(i)
        return st

    def command(self, i: int, cmd: dict, k: int, error=lambda: 0.0) -> str | None:
        """Robot i's low-level command at control step k (the platform's reach: the high level's and the scripted
        team's, never a robot under open robot control; the arbiter's walk, plan, release, walk_plan; open control's
        joints; a plan's, walk_plan's or joints' `open`: its release that long after row 0, its timing scatter's draw
        error() drawn then, D9): None, or why it was refused."""
        if cmd["type"] == "reach":
            if self.is_open(i):
                return "reach is the platform's IK (fielding.Reacher): no skill under open robot control"
            self.reacher.start(i, (cmd["x"], cmd["y"], cmd["z"]), cmd["s"], max(k, cmd.get("k0") or k),
                               cmd.get("face"))
            return None
        low = {key: v for key, v in cmd.items() if key != "open"}
        why = self.team.command(i, low)
        if why is None and low.get("q") is not None:
            self.reacher.stop(i)                                     # an upper-body plan ends the platform's reach
        if why is None and "open" in cmd:
            n = int(round(cmd["open"] / (DT / SUB)))
            self.release_after(i, n, None if cmd.get("wait") else cmd.get("k0", k), error())
        return why

    def release_after(self, i: int, n: int, k_row0: int | None = None, error: float = 0.0):
        """Robot i lets the ball go n physics steps after control step k_row0 begins (a plan's row 0), or (None)
        after its next walk_plan's rows start (a throw that waits for the robot to face), off by its timing scatter's
        draw `error` (hands.Hands.schedule_release)."""
        if k_row0 is None:
            self.pending_release[i] = (n, error)
        else:
            self.hands.schedule_release(i, self.step_n + (k_row0 - self.team.k) * SUB + n, error)

    def _schedule_releases(self):
        for i, (n, error) in list(self.pending_release.items()):
            wp = self.team.plans[i]
            if wp is not None and wp.sent and wp.start is not None:
                self.hands.schedule_release(i, self.step_n + (wp.start - self.team.k) * SUB + n, error)
                del self.pending_release[i]

    def fallen(self, i: int) -> bool:
        return i in self.fell

    def down(self, i: int) -> bool:
        """Is robot i down (D6): its pelvis below robots.FALL_Z or tilted beyond FALL_TILT, or a part other than its feet
        and its glove bearing weight on the ground (their ground contacts' normal force averaging more than SUPPORT_N
        over the last SUPPORT_S: a graze or a knock is no fall)? The pelvis's tilt, not the trunk's: the platform's
        crouch bends the waist 0.52 rad on a 0.4 rad lean, the trunk at 53 degrees (58 while it settles)."""
        d, team = self.data, self.team
        if d.xpos[team.pelvis[i]][2] < R.FALL_Z or d.xmat[team.pelvis[i]][8] < math.cos(R.FALL_TILT):
            return True
        return bool(self.support[i].mean() > R.SUPPORT_N)

    def _ground_support(self, acc: np.ndarray, g):
        """This physics step's ground forces on each robot's parts other than its feet and its glove, added to acc (g:
        its contacts' geoms)."""
        d = self.data
        if not len(g):
            return
        other = np.where(g[:, 0] == self.ground, g[:, 1], np.where(g[:, 1] == self.ground, g[:, 0], -1))
        who = np.where(other >= 0, self.kind_nf[np.maximum(other, 0)], -1)
        for j in np.flatnonzero(who >= 0):
            mujoco.mj_contactForce(self.model, d, int(j), self._f6)
            acc[who[j]] += abs(float(self._f6[0]))

    def step(self, probe=None) -> list[dict]:
        """One control step; returns its events (each with the physics step `n` it happened at). probe(n): called
        after each physics step (calibration)."""
        m, d, team = self.model, self.data, self.team
        self.events, bumps = [], {}
        acc, pw, pk, win = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n), np.zeros(self.n)
        self.reacher.step(team, d, team.k)
        team.begin_step()
        self._damp()
        self._schedule_releases()
        for sub in range(1, SUB + 1):
            team.drive(sub)
            self._air()
            mujoco.mj_step(m, d)
            team.freeze()
            self.step_n += 1
            n = self.step_n
            ev = []
            hit = self._off_the_bat()
            if hit:
                ev.append(hit)
            g = d.contact.geom[:d.ncon]
            f = self.flag[g]
            either, both = f[:, 0] | f[:, 1], f[:, 0] & f[:, 1]
            if (either & F_BALL).any():
                ev += self._ball_contacts(g)
            ev += self.hands.after_step(n, self.fallen)
            for e in ev:
                e["n"] = n
                if e["ev"] == "catch":
                    self.reacher.hold(team, e["robot"], team.k)   # the pocket has the ball: the reach is done
            self.events += ev
            if (both & F_ROBOT).any():                  # two robots' geoms touching
                for pair in self._bumps(g):
                    bumps.setdefault(pair, n)
            if ((either & F_SUPPORT) == F_SUPPORT).any():  # the ground and a part other than the feet or glove
                self._ground_support(acc, g)
            win += np.maximum(d.actuator_force[self.p_aid] * d.qvel[self.p_vadr], 0.0).sum(axis=1)   # the applied
            # torque: under the implicit PD (#489) ctrl = tau + kd qd and the actuator's bias takes kd qd off again
            if sub % PEAK_SUB == 0:                     # the peak's 10 ms window (D16) over
                pw, pk, win = pw + win, np.maximum(pk, win / PEAK_SUB), np.zeros(self.n)
            if probe is not None:
                probe(n)
                team.changed()
        self.events += [{"ev": "bump", "robots": list(pair), "n": n} for pair, n in sorted(bumps.items())]
        self.support = np.roll(self.support, 1, axis=1)
        self.support[:, 0] = acc / SUB
        if self.metering:
            self.meter_power(pw / SUB, pk)
        self._falls()
        team.end_step()
        return self.events

    def meter_power(self, p: np.ndarray, peak: np.ndarray | None = None):
        """This control step's mean positive mechanical power per robot (the sum over its 29 joints of max(tau qd, 0),
        the motors' applied torques (MuJoCo's actuator_force) and the joints' speeds every physics step) into the 1 s
        ring (power_1s), and its largest 10 ms mean (`peak`, PEAK_SUB physics steps; None: p) into power; an event
        when a robot's goes over a cap (robots.POWER_PEAK_W over 10 ms, POWER_SUSTAINED_W; the umpire judges it a
        foul, D20)."""
        peak = p if peak is None else peak
        for i in self.team.parked:
            p[i] = peak[i] = 0.0
        before = self.power_1s()
        self.power = peak
        self.power_ring = np.roll(self.power_ring, 1, axis=1)
        self.power_ring[:, 0] = p
        now = self.power_1s()
        for i in np.flatnonzero(peak > R.POWER_PEAK_W):
            self.events.append({"ev": "power", "robot": int(i), "cap": "peak", "w": round(float(peak[i]), 1),
                                "n": self.step_n})
        for i in np.flatnonzero((now > R.POWER_SUSTAINED_W) & (before <= R.POWER_SUSTAINED_W)):
            self.events.append({"ev": "power", "robot": int(i), "cap": "sustained", "w": round(float(now[i]), 1),
                                "n": self.step_n})

    def power_1s(self) -> np.ndarray:
        """Each robot's positive mechanical power averaged over the last POWER_WINDOW_S (W)."""
        return self.power_ring.mean(axis=1)

    def damps(self, i: int) -> bool:
        """Is robot i, down, in the damping state (D15: sport.toml [falls] damping, damp_only)?"""
        return i in self.fell and (self.damp_only is None or i in self.damp_only)

    def _damp(self):
        """D15: each fallen robot in the damping state (damps) this control step, after its arbiter's step: Unitree's
        damping command (kp 0, kd DAMP_KD, no target speed, no feed-forward torque, sport.toml [falls]) on all its 29
        motors, so each motor's torque is -DAMP_KD qd every physics step (through the servo's limits as always): no
        position target, no gravity torque, no wrist residual, the walker's leg targets unused (its arbiter keeps
        stepping and taking what was sent before the fall, without effect on the motors; standing it up resets the
        arbiter and the walker: place). Commands to a fallen robot are refused (Match.do); its hands drop what they
        hold (hands.Hands.after_step)."""
        for i in self.fell:
            if self.damps(i):
                a = self.team.arbs[i]
                a.kp[:], a.kd[:], a.qd_des[:], a.ff[:], a.wrist_ff[:] = 0.0, DAMP_KD, 0.0, 0.0, 0.0
                a.bias_mask[:] = False

    def _falls(self):
        """Falls: a robot down (down) has fallen (it drops the ball, the batter its bat; its motors damped from the next
        control step: _damp); GETUP_S later it is stood up where its feet are, facing as it faces, in the walking
        policy's stance (place: its arbiter and walker afresh; the walking policy has its legs; from a role's deep
        stance, robots.STANDS, its first steps throw it up and it falls again)."""
        for i in range(self.n):
            if i in self.team.parked:
                continue
            if i not in self.fell and self.down(i):
                self.fell[i] = self.step_n
                if self.bat_held(i):
                    self.drop_bat()
                self.events.append({"ev": "fall", "robot": i, "n": self.step_n})
            elif i in self.fell and (self.step_n - self.fell[i]) * S.H >= GETUP_S:
                x, y = self.team.feet_xy(i)
                yaw = self.team.heading(i)
                self.team.place(i, float(x), float(y), yaw)
                self.fell.pop(i)
                self.support[i] = 0.0
                self.events.append({"ev": "up", "robot": i, "n": self.step_n})

    # ------------------------------------------------------------------ copies
    def copy(self) -> "World":
        """A copy of this world (the model copied too: the holds change its weld data): it moves on the same, bit
        for bit."""
        return copy.deepcopy(self, copy_memo(self))


def copy_memo(world: World) -> dict:
    """The deepcopy memo for a copy of `world` or of what holds it (World.copy, a match's copy): the modules shared,
    and the world's model copied first, so that each robot's implicit-damping view (bodies/servo.py Actuators._bias:
    a view of model.actuator_biasprm) becomes the same view of the copy's model. deepcopy alone makes the view an
    array of its own: the damping it writes never reaches the copied model, and the robots' power runs over the cap
    at the first step. #514 fixes it in the library (Actuators.__setstate__); once that is on main this is a plain
    module memo."""
    memo = {id(mod): mod for mod in list(sys.modules.values()) if mod is not None}
    flat = copy.deepcopy(world.model, memo).actuator_biasprm.reshape(-1)
    team = world.team
    acts = [a for rig in team.rigs for a in (rig.servo.act, rig.legs_act)] + [arb.act for arb in team.arbs]
    for act in acts:                                   # each robot's: its rig's upper body and legs, its arbiter's
        bias = getattr(act, "_bias", None)
        if bias is not None:
            memo[id(bias[0])] = flat
    return memo


GROUND, FENCE, NET = 100, 101, 102              # geom_kind's field parts (robots are 0..n-1)
F_GROUND, F_BALL, F_NOT_FEET, F_ROBOT = 1, 2, 4, 8   # World.flag's bits
F_SUPPORT = F_GROUND | F_NOT_FEET
