"""Find a technique offline (not used in a match): CMA-ES over trials in the event's own world, no wind.

The scripted athletes' techniques (sports/<event>/techniques.json) come from here. The search runs in a few synergies
of the robot's joints (kit.throwing.robot: the library's G1) that keep both feet flat where they stand (a standing
throw: crouch, sway, shift and the hips' turn; waist; both arms), from a hand-made start per implement (START), over the key poses, their times, the release
time, where the robot stands (front to back) and the facing. A trial scores its distance towards the middle of the
sector; a javelin landing tail first as if TAIL_FIRST shorter (the search passes through such throws to faster ones;
only valid techniques are kept); a fall or a step over the foul line below every valid trial, less so the later it
happens. A technique must also stay valid (by the referee, kit.throwing.sport.judge, and within what a real G1 can do,
Guard: joint speeds, hard hits on itself, the whole-body power cap) under ROBUST: a little slower (the reference's tempo
varies that much) and with the gripper's timing error of a round (2 ms, one sigma) either way.
Not in wind: a javelin's short standing throw has little time to turn its nose down, and in a strong head wind it
lands tail first. A search in a given wind (--wind WX WY: every trial and variant in it; --exact: no ROBUST variants,
for an athlete that knows its wind and timing error) writes only its way (--way): the specialists of a throwing event's
BOSS (kit_offline.throwing.boss).

  python3 -m kit_offline.throwing.optimize sports/discus/plugin.py [--gens 1500] [--workers 30] [--levels 0.6 0.75 0.9]
writes the sport's techniques.json: "standing", the best found, and "level1", "level2", ... the first technique on the
way whose distance reached each fraction of the best (the scripted athletes' levels); then (select; --select alone)
"standing" becomes the farthest of them sure of a valid mark in a final (FINAL_SURE; the reference's technique),
copied into the TECHNIQUE of the sport's builtin_players.py (a sport test checks the two agree); and
writes the high level's throws.json from them (kit.throwing.library; --library rebuilds only that). Offline tooling:
never in a simulator, a seat or a practice sandbox (sports/_kit_offline/__init__.py has the run line).
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import re
import time

import mujoco
import numpy as np

from kit.throwing import library, robot as R, style, technique
from kit.throwing.sport import judge
from kit.throwing.world import MAX_ROWS, POWER_CAP_KW, RATE_HZ, PowerMeter, World

LEGS = ("crouch", "shift", "sway", "turn")
JOINTS = ("waist_yaw", "waist_roll", "waist_pitch",
          "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
          "right_wrist_pitch", "right_wrist_yaw", "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
          "left_elbow")
SYNERGY = LEGS + JOINTS
STEP = np.array([0.4, 0.08, 0.06, 0.3, 0.6, 0.2, 0.2] + [0.5] * 7 + [0.5] * 4)    # one search unit per synergy
HOME = dict(zip(R.JOINTS, R.home()))
LEAN = HOME["left_hip_pitch_joint"] + HOME["left_knee_joint"] / 2            # home's hips ahead of the ankles
# a hand-made standing throw per implement: (key poses, their times, release time, facing). G1's feet are short, so
# every key pose stands on its own: the implement stays at the side, the trunk leans against it, the left arm balances.
# The javelin is thrown over the shoulder (TR 38.1; style.OverShoulder min_arm_deg, 2026-10-31: the sidearm turn of
# the discus, the arm straight out at the side, is slinging): the arm drawn back high, cocked over the shoulder, let go
# up and ahead of it, then down in front; each pose solved for the javelin's axis pointing ahead (25-35 deg up; the
# fist hold's grip) and the joints kept close to the release's (WITHDRAW, COCKED, RELEASE, FOLLOW: the right arm;
# the wrist from the shoulder (ahead, out to the right, up) about (-0.28, 0.20, 0.17), (-0.06, 0.16, 0.26),
# (0.15, 0.08, 0.30), (0.35, 0.04, 0.07) m).
_ARM = ("right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
        "right_wrist_pitch", "right_wrist_yaw")
WITHDRAW = dict(zip(_ARM, (-2.936, -2.14, 1.323, 0.722, -0.599, -0.171, 0.368)))
COCKED = dict(zip(_ARM, (-2.935, -1.834, 1.443, 0.035, -1.431, 0.676, 0.368)))
RELEASE = dict(zip(_ARM, (-2.624, -1.062, 1.932, 0.814, -1.77, 1.334, 0.368)))
FOLLOW = dict(zip(_ARM, (-1.868, -1.303, 2.02, 1.151, -1.875, 1.538, 0.368)))
NECK = dict(right_shoulder_pitch=-0.905, right_shoulder_roll=-0.261, right_shoulder_yaw=0.48, right_elbow=-0.81)  # the
# shot 5 cm from the chin point (robot.CHIN), 1 cm clear of the torso's collision shell (2026-10-11, contacts on)
START = {
    "discus": ([dict(crouch=0.6, turn=-0.3, waist_yaw=-0.9, waist_pitch=0.2, right_shoulder_roll=-1.0,
                   right_shoulder_pitch=0.2, right_elbow=1.3, left_shoulder_pitch=-0.8, left_shoulder_roll=0.3,
                   left_elbow=1.0),
              dict(crouch=0.5, turn=-0.2, waist_yaw=-0.6, waist_pitch=0.2, right_shoulder_roll=-1.0,
                   right_shoulder_pitch=0.2, right_elbow=1.3, left_shoulder_pitch=-0.8, left_shoulder_roll=0.3,
                   left_elbow=1.0),
              dict(crouch=0.4, turn=0.2, waist_yaw=0.4, waist_pitch=-0.1, right_shoulder_roll=-1.0,
                   right_shoulder_pitch=-0.2, right_elbow=1.3, left_shoulder_pitch=0.4, left_shoulder_roll=0.6),
              dict(crouch=0.45, turn=0.3, waist_yaw=0.9, waist_pitch=-0.1, right_shoulder_roll=-0.6,
                   right_shoulder_pitch=-0.3, right_elbow=1.2, left_shoulder_pitch=0.5, left_shoulder_roll=0.4),
              dict(crouch=0.4, turn=0.2, waist_yaw=0.3)],
             (0.8, 1.1, 1.3, 1.55, 2.5), 1.35, -90.0),
    "javelin": ([dict(crouch=0.6, turn=-0.3, waist_yaw=-0.9, waist_pitch=0.0, left_shoulder_pitch=-0.8,
                     left_shoulder_roll=0.3, left_elbow=1.0, **WITHDRAW),
                 dict(crouch=0.5, turn=-0.1, waist_yaw=-0.3, waist_pitch=0.0, left_shoulder_pitch=-0.6,
                     left_shoulder_roll=0.3, left_elbow=1.0, **COCKED),
                 dict(crouch=0.4, turn=0.0, waist_yaw=0.0, waist_pitch=0.0, left_shoulder_pitch=0.4,
                     left_shoulder_roll=0.6, **RELEASE),
                 dict(crouch=0.45, turn=0.1, waist_yaw=0.6, waist_pitch=0.3, left_shoulder_pitch=0.5,
                     left_shoulder_roll=0.4, **FOLLOW),
                 dict(crouch=0.4, turn=0.1, waist_yaw=0.3, right_shoulder_pitch=-0.6, right_elbow=1.2)],
                (0.8, 1.1, 1.3, 1.55, 2.5), 1.32, -3.0),
    "shot": ([dict(crouch=0.254, sway=-0.079, waist_pitch=0.022, left_shoulder_pitch=0.108, right_elbow=-0.97),
              dict(crouch=0.254, sway=-0.079, waist_pitch=0.022, left_shoulder_pitch=0.108, **NECK),
              dict(crouch=0.45, sway=-0.06, turn=-0.3, waist_yaw=-0.5, waist_pitch=0.05, left_shoulder_pitch=-0.3,
                   **NECK),
              dict(crouch=0.2, sway=-0.08, turn=0.3, waist_yaw=0.4, right_shoulder_pitch=-1.5,
                   right_shoulder_roll=-0.2, right_shoulder_yaw=0.4, right_elbow=-0.2, left_shoulder_pitch=0.4),
              dict(crouch=0.3, sway=-0.05, turn=0.2, waist_yaw=0.2)],
             (1.0, 2.0, 2.4, 2.65, 3.5), 2.6, -90.0),
    "hammer": ([dict(crouch=0.6, turn=-0.3, waist_yaw=-1.0, right_shoulder_pitch=0.2, right_shoulder_roll=-0.5,
                     right_elbow=0.3, left_shoulder_pitch=-0.5, left_shoulder_roll=0.5),
                dict(crouch=0.5, turn=-0.1, waist_yaw=-0.3, waist_roll=0.1, right_shoulder_pitch=-0.6,
                     right_shoulder_roll=-1.0, right_elbow=0.1, left_shoulder_roll=0.6),
                dict(crouch=0.45, turn=0.2, waist_yaw=0.8, waist_roll=0.15, right_shoulder_pitch=-1.2,
                     right_shoulder_roll=-0.8, right_elbow=0.1, left_shoulder_roll=0.6),
                dict(crouch=0.45, turn=0.3, waist_yaw=1.6, waist_roll=0.1, right_shoulder_pitch=-1.4,
                     right_shoulder_roll=-0.4, right_elbow=0.2, left_shoulder_roll=0.4),
                dict(crouch=0.4, turn=0.2, waist_yaw=0.6)],
               (0.8, 1.3, 1.65, 1.9, 2.8), 1.65, -15.0)}
# where the robot stands: x from x0 within its range (a circle: the stance limit; the javelin: on the runway), y = 0
STAND = {"circle": (0.3, (-0.55, 0.55)), "arc": (-3.0, (-6.0, -1.5))}
ROBUST = ((1.02, 0.002), (1.0, -0.002))                   # (tempo, release timing error) that must stay valid
# --match: a technique valid in at least 90 % of a match's rounds (the scripted levels, 2026-10-31): the gripper's timing
# error at 2 sigma either way (the tempo as ROBUST), a head and a tail wind of 4 m/s (a standing throw lands tail first
# beyond about that: 2 % of a match's rounds each way; 2026-11-01: the first rounds' 15-16 m techniques, searched without
# the tail wind, landed tail first in every tail wind, valid in 0.4 of the rounds), every trial judged MARGIN inside the rules (2026-11-01, implicit PD: the 10-31 search had pushed its techniques
# onto the fall rule's and the arm's edges, torso 60.0 deg, pelvis 0.449 m, arm 45-47 deg, and 1 ms of timing moves
# the arm 1 deg: 0.4-0.7 of a match's rounds valid)
ROBUST_MATCH = ((1.02, 0.004, 0.0), (1.0, -0.004, 0.0), (1.0, 0.0, -4.0), (1.0, 0.0, 4.0))   # (tempo, timing, wind x)
MARGIN = {"tilt_deg": -5.0, "pelvis_z_m": 0.01, "load_n": -10.0, "min_arm_deg": 1.0, "max_deg": -1.0}   # the torso
# within 55 deg of vertical (the coordinator, 2026-11-01: the 10-31 reference fell at 60.00-60.14 deg)
PASSED = 5.0                                              # score credit for each variant a failing technique passed
NOSE_DOWN = 10.0                                          # credit for a javelin landing nose down beyond the line
TAIL_FIRST = 10.0                                         # what a javelin landing tail first costs (m), else valid
AIM_DEG = 10.0                                            # a valid score falls by 1/e per this many deg off
LOW_HAND = 50.0                                           # score per m a hand let go below the shoulder (javelin)
ARM_COST = 5.0                                            # an arm let go below the event's angle over the shoulder
ARM_PER_DEG = 0.3                                         # (style.OverShoulder min_arm_deg): this, plus this per deg
ALIGN_COST = 5.0                                          # a release off the javelin's axis beyond the event's rule
ALIGN_PER_DEG = 0.5                                       # (kit.throwing.style.Aligned): this, plus this per deg beyond
IK_STEPS = 6                                              # Gauss-Newton steps of a turn (Pose)
POWER_MARGIN_KW = 0.1                                     # the guard: a trial's power within this of the cap (world.
POWER_COST = 20.0                                         # POWER_CAP_KW) scores this less per kW (2.6-2.7 kW peak)
LONGEST_S = MAX_ROWS / RATE_HZ / ROBUST[0][0] - 0.02      # a technique (at the slowest tempo searched) fits in one plan


def planted(robot, s) -> np.ndarray:
    """Joint positions from synergy values s (SYNERGY order) with the pelvis square over the feet (Pose adds the
    turn): the legs keep both feet flat and where they stand (crouch; shift the pelvis sideways, the legs a
    parallelogram; sway it forward (+) or back), the waist turns the trunk, the others as named (+ "_joint")."""
    q = dict(zip((j.name for j in robot.joints), robot.home))
    crouch, shift, sway = s[:3]
    for side in ("left", "right"):
        q[f"{side}_knee_joint"] = crouch
        q[f"{side}_hip_pitch_joint"] = -crouch / 2 + LEAN + sway
        q[f"{side}_ankle_pitch_joint"] = -crouch / 2 - LEAN - sway
        q[f"{side}_hip_roll_joint"], q[f"{side}_ankle_roll_joint"] = shift, -shift
    q.update((n + "_joint", v) for n, v in zip(JOINTS, s[len(LEGS):]))
    return np.array([q[j.name] for j in robot.joints])


class Pose:
    """Joint positions from synergy values s: planted(), then the turn: the pelvis turned (+ to the left) about the
    vertical through the middle of the feet, each foot keeping its place and orientation (every leg joint, from
    IK_STEPS Gauss-Newton steps on the robot's kinematics, the hips' yaw first). Not searched: spreading the legs,
    which would drag the planted feet."""

    def __init__(self, model, robot):
        self.model, self.data, self.robot = model, mujoco.MjData(model), robot
        names = [j.name for j in robot.joints]
        self.adr = np.array([model.joint(n).qposadr[0] for n in names])
        self.root = model.jnt_qposadr[model.body_jntadr[model.body("pelvis").id]]   # the floating base
        self.legs = []                              # per side: the foot, its leg's joints (robot order) and dofs
        for side in ("left", "right"):
            idx = [i for i, n in enumerate(names) if n.startswith(side) and n.split("_")[1] in ("hip", "knee", "ankle")]
            self.legs.append((model.body(f"{side}_ankle_roll_link").id, idx,
                              [model.joint(names[i]).dofadr[0] for i in idx]))
        self.yaw = [names.index(f"{side}_hip_yaw_joint") for side in ("left", "right")]

    def __call__(self, s) -> np.ndarray:
        q, turn = planted(self.robot, s), float(s[LEGS.index("turn")])
        return self.turned(q, turn) if turn else q

    def feet(self, q) -> list:
        """Each foot's position and orientation with joint positions q, the pelvis at the origin, square."""
        d = self.data
        d.qpos[:] = self.model.qpos0
        d.qpos[self.root:self.root + 7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        return [(d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for b, _, _ in self.legs]

    def turned(self, q, turn: float) -> np.ndarray:
        c, s = math.cos(turn), math.sin(turn)
        R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])          # the feet turn by -turn under the pelvis
        start = self.feet(q)
        mid = (start[0][0] + start[1][0]) / 2
        want = [(mid + R @ (p - mid), R @ M) for p, M in start]
        q = q.copy()
        q[self.yaw] = -turn
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(IK_STEPS):
            for (b, idx, dofs), (p, M), (wp, wM) in zip(self.legs, self.feet(q), want):
                E = wM @ M.T                                                # the rotation still to go (small)
                err = np.concatenate([wp - p, 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0],
                                                              E[1, 0] - E[0, 1]])])
                mujoco.mj_jacBody(self.model, self.data, jp, jr, b)
                J = np.vstack([jp[:, dofs], jr[:, dofs]])
                q[idx] += J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), err)
        return q


def synergies(d: dict) -> np.ndarray:
    """Synergy values: the named ones, the others at home."""
    home = {n: HOME.get(n + "_joint", 0.0) for n in JOINTS}
    return np.array([{"crouch": HOME["left_knee_joint"], **home, **d}.get(n, 0.0) for n in SYNERGY])


class Guard:
    """What the robot library's G1 lets through but a real one would not, watched during a trial: a joint driven
    past its speed limit by the rest of the body (its motor gives no torque beyond its no-load speed and nothing brakes
    it), a hard hit of the robot on itself or of the implement on the robot (the trial's self-collision record,
    bodies/selfcollision.py: a warning is a 10 ms mean contact force above warn_force_n; the contacts block, the record
    says how hard), and whole-body power over the cap (world.POWER_CAP_KW, measured by world.PowerMeter: the largest
    10 ms mean of the positive mechanical power at most 2.7 kW, the largest 1 s mean 1.0 kW). A technique that does
    any of them is no technique (2026-10-09: the unguarded discus whipped its wrist to 1.74 x its limit; 2026-10-10:
    with the library's self-collision, techniques found without it drove the shoulders into the torso at up to 3 kN;
    2026-10-23: the javelin's farthest techniques peaked at 2.8-2.9 kW, the BOSS's specialists at 3.5-5.6 kW). A trial
    under the cap but within POWER_MARGIN_KW of it scores POWER_COST less per kW above the cap less the margin (the
    tempo and the timing error of a match move the power a little)."""

    def __init__(self, world):
        self.w, self.limit = world, np.array([j.speed for j in world.ev.robot.joints])
        self.warn = float(R.BODY.decl["self_collision"]["warn_force_n"])
        world.on_step = self
        self.meter = world.power = PowerMeter(world.vadr)
        self.torso = world.model.body("torso_link").id
        self.reset()

    def reset(self) -> None:
        self.speed, self.cos, self.low = 0.0, 1.0, math.inf

    def __call__(self) -> None:
        w = self.w
        self.speed = max(self.speed, float((np.abs(w.data.qvel[w.vadr]) / self.limit).max()))
        self.cos = min(self.cos, float(w.data.xmat[self.torso][8]))
        self.low = min(self.low, float(w.data.xpos[w.pelvis][2]))

    def posture(self) -> dict:
        """The trial's largest tilt of the torso from vertical (deg) and lowest pelvis (m): how close to the fall rule."""
        return {"tilt_deg": math.degrees(math.acos(max(-1.0, min(1.0, self.cos)))), "pelvis_min_m": self.low}

    def hits(self) -> tuple[int, float]:
        """The trial's self-collision warnings and its largest 10 ms mean force (N), robot and implement."""
        rec = self.w.contacts().values()
        return sum(r["warnings"] for r in rec), max(r["peak_force_10ms_n"] for r in rec)

    def power(self) -> dict:
        """The trial's power (world.PowerMeter: peak_10ms_kw, sustained_1s_kw)."""
        return self.meter.summary()

    def why(self) -> str | None:
        if self.speed > 1.0 + 1e-6:
            return f"a joint at {self.speed:.2f} x its speed limit"
        n, f = self.hits()
        if n:
            return f"{n} hard hit(s) on the robot itself ({f:.0f} N over 10 ms)"
        p = self.power()
        over = [f"{k} {p[k + '_kw']:.2f} kW" for k, cap in POWER_CAP_KW.items() if p[k + "_kw"] > cap]
        return f"power over the cap ({', '.join(over)})" if over else None

    def penalty(self) -> float:
        n, f = self.hits()
        p = self.power()
        return (30.0 * max(0.0, self.speed - 1.0) + (0.01 * max(0.0, f - self.warn) if n else 0.0)
                + POWER_COST * sum(max(0.0, p[k + "_kw"] - cap + POWER_MARGIN_KW) for k, cap in POWER_CAP_KW.items()))


def strict(ev):
    """The event judged MARGIN inside its fall rule and its style rules (--match)."""
    from dataclasses import fields, replace

    def tight(rule):
        if isinstance(rule, style.Rules):
            return replace(rule, rules=tuple(tight(r) for r in rule.rules))
        names = {f.name for f in fields(rule)} if rule is not None else set()
        return replace(rule, **{k: getattr(rule, k) + d for k, d in MARGIN.items()
                                if k in names and getattr(rule, k) is not None})
    fall = ev.fall_rule and {k: v + MARGIN.get(k, 0.0) for k, v in ev.fall_rule.items()}
    return replace(ev, style=tight(ev.style) if ev.style is not None else None, fall_rule=fall)


class Search:
    """The search space of one event: x -> a technique; a technique -> its score in the event's world."""

    def __init__(self, ev, wind=(0.0, 0.0), exact: bool = False, match: bool = False):
        ev = strict(ev) if match else ev
        self.ev, self.world, self.wind = ev, World(ev), np.array([wind[0], wind[1], 0.0])
        self.robust = () if exact else ROBUST_MATCH if match else ROBUST
        self.guard = Guard(self.world)
        self.pose = Pose(self.world.model, ev.robot)
        keys, times, release, self.facing0 = START[ev.implement.name]
        self.keys, self.times, self.release = np.array([synergies(k) for k in keys]), np.array(times), release
        self.x0, self.xrange = STAND[ev.venue.kind]
        self.size = self.keys.size + len(self.times) + 3                        # + release, stance x, facing
        rules = getattr(ev.style, "rules", (ev.style,))
        self.align = next((r.max_deg for r in rules if isinstance(r, style.Aligned)), None)
        self.arm_min = next((r.min_arm_deg for r in rules if isinstance(r, style.OverShoulder)), None)

    def technique(self, x) -> technique.Technique:
        nk = len(self.times)
        s = self.keys + x[:self.keys.size].reshape(self.keys.shape) * STEP
        dt = np.diff(np.concatenate([[0.0], self.times])) * np.exp(0.3 * np.clip(x[self.keys.size:-3], -2, 2))
        times = np.cumsum(dt) * min(1.0, LONGEST_S / dt.sum())             # one plan: at most MAX_ROWS rows
        release = float(np.clip(self.release + 0.1 * x[-3], 0.05, times[-1]))
        stand = round(float(np.clip(self.x0 + 0.2 * x[-2], *self.xrange)), 3)
        keys = tuple(tuple(round(float(q), 4) for q in self.pose(k)) for k in s.reshape(nk, -1))
        facing = round(self.facing0 + math.degrees(0.6 * x[-1]), 3)            # rounded as techniques.json keeps it
        return technique.Technique(keys, tuple(round(float(t), 4) for t in times), round(release, 4), stand, 0.0,
                                   facing)

    def trial(self, tech: technique.Technique, jitter_s: float = 0.0, wind=None) -> dict:
        stance, plan = tech.commands(self.ev.robot)
        start = (stance["x"], stance["y"], math.radians(stance["facing"]))
        self.guard.reset()
        r = self.world.throw(plan["rows"], plan["release_s"], start, self.wind if wind is None else np.asarray(wind),
                             jitter_s, qd=plan["qd"])
        return {**r, "guard": (self.guard.why(), self.guard.penalty())}

    def verdict(self, x) -> tuple[float, str | None]:
        """The technique's rate in still air, if it stays valid in every variant; else the rate of the first variant
        that fails, plus PASSED for each one before it (a way towards robustness). With why it is not valid (the
        failing variant and the referee's reason), or None."""
        tech = self.technique(x)
        for k, (tempo, jitter, *wx) in enumerate(self.robust):
            r = self.trial(tech.at_tempo(tempo), jitter, (wx[0], self.wind[1], 0.0) if wx else None)
            if (why := judge(self.ev, r)[1] or r["guard"][0]) is not None:
                return (self.rate(tech.at_tempo(tempo), r) + PASSED * k,
                        f"{why}: tempo {tempo}, timing {jitter * 1000:+.0f} ms" + (f", wind {wx[0]:+g}" if wx else ""))
        r = self.trial(tech)
        return self.rate(tech, r), judge(self.ev, r)[1] or r["guard"][0]

    def rate(self, tech: technique.Technique, r: dict) -> float:
        """A valid trial (by the referee): its distance towards the middle of the sector, less the farther its release
        heads outside the sector's half angle (so always above 0). A javelin that would stand but for landing tail
        first: the same less TAIL_FIRST, plus NOSE_DOWN the more nose down it landed (below 15 m/s a javelin
        released without a nose-down turn lands tail first: the search must be free to get faster through such
        throws). Any other invalid one scores below every valid trial, a fall lowest, less so the later it happens,
        and the farther forward the implement landed from the centre of the circle or the arc (never less than not
        throwing at all) the better."""
        if r["guard"][0] is not None:                             # beyond what a real G1 can do: below every
            return min(0.0, self.rate(tech, {**r, "guard": (None, 0.0)})) - 10.0 - r["guard"][1]   # valid one
        if r["guard"][1] > 0.0:                                   # under the power cap, within its margin
            return self.rate(tech, {**r, "guard": (None, 0.0)}) - r["guard"][1]
        if (low := self.low_arm(r)) > 0.0:                        # slung, not over the shoulder: as if over it, less
            return (self.rate(tech, {**r, "style": {**r["style"], "arm_deg": self.arm_min}}) - ARM_COST
                    - ARM_PER_DEG * low)
        if (off := self.off_axis(r)) > 0.0:                       # thrown off the javelin's axis: as if along it, less
            return self.rate(tech, {**r, "style": {**r["style"], "axis_deg": 0.0}}) - ALIGN_COST - ALIGN_PER_DEG * off
        v = self.ev.venue
        L = r["landing"]
        reach = 0.0 if L is None else math.hypot(L["pos"][0] - v.centre[0], L["pos"][1] - v.centre[1])
        d = reach - v.radius
        head = r["release"]["heading"] if r["release"] else 180.0                # no release: no credit for aim
        aim = math.cos(math.radians(head))
        end = tech.times[-1] + 3.0                                    # the flight and the settling
        if r["unstable"]:
            return -100.0
        if r["fell"] is not None:
            return -100 + 60 * min(r["fell"]["t"] / end, 1.0) + 0.2 * reach * max(aim, 0.0)
        mark = d * aim * math.exp(-max(0.0, abs(head) - v.sector_deg / 2) / AIM_DEG)
        if judge(self.ev, r)[1] is None:
            return mark
        if self.tail_first(r):
            return mark - TAIL_FIRST + NOSE_DOWN * self.nose_down(r)
        return (-40 - 200 * max(r["overstep"], 0.0) + 0.2 * reach * max(aim, 0.0)
                + NOSE_DOWN * self.nose_down(r) * (d > 0) - LOW_HAND * self.below_shoulder(r))

    def tail_first(self, r) -> bool:
        """An implement that must land tip first did not, and the trial would stand had it."""
        L, first = r["landing"], self.ev.implement.first_parts
        return (bool(first) and L is not None and L["geom"] not in first
                and judge(self.ev, {**r, "landing": {**L, "geom": first[0]}})[1] is None)

    def nose_down(self, r) -> float:
        """For an implement that must land tip first: how far its axis points down as it lands (-1..1); else 0."""
        if not self.ev.implement.first_parts or r["implement"] is None:
            return 0.0
        w, x, y, z = r["implement"][3:7]
        return -2.0 * (x * z - w * y)                                  # minus the z of the body's +x (tail to tip)


    def off_axis(self, r) -> float:
        """For an event with the alignment rule (kit.throwing.style.Aligned): how far (deg) beyond it the javelin's axis
        was off its velocity as the hand let go; else 0."""
        axis = (r["style"] or {}).get("axis_deg")
        return 0.0 if self.align is None or axis is None else max(0.0, axis - self.align)

    def low_arm(self, r) -> float:
        """For an event with the angle over the shoulder (kit.throwing.style.OverShoulder min_arm_deg): how far (deg)
        below it the arm let go; else 0."""
        arm = (r["style"] or {}).get("arm_deg")
        return 0.0 if self.arm_min is None or arm is None else max(0.0, self.arm_min - arm)

    @staticmethod
    def below_shoulder(r) -> float:
        """For a throw over the shoulder (kit.throwing.style.OverShoulder): how far below the shoulder the hand let
        go (m); else 0."""
        above = (r["style"] or {}).get("above")
        return 0.0 if above is None else max(0.0, -above)


class CMA:
    """Hansen's CMA-ES (maximising), seeded: the same generations give the same result."""

    def __init__(self, x0, sigma, lam, seed=0):
        n = len(x0)
        self.n, self.lam, self.mu = n, lam, lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / (self.w ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.m, self.sigma = np.array(x0, float), sigma
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.B, self.D, self.C = np.eye(n), np.ones(n), np.eye(n)
        self.rng, self.gen = np.random.default_rng(seed), 0

    def ask(self):
        self.z = self.rng.standard_normal((self.lam, self.n))
        self.y = self.z * self.D @ self.B.T
        return self.m + self.sigma * self.y

    def tell(self, f):
        idx = np.argsort(-np.asarray(f))[:self.mu]
        yw, zw = self.w @ self.y[idx], self.w @ self.z[idx]
        self.m = self.m + self.sigma * yw
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (self.B @ zw)
        self.gen += 1
        hs = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin
              < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hs * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        Y = self.y[idx]
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hs) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (Y.T * self.w) @ Y)
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        d2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d2, 1e-20))


def embed(path: str, t: technique.Technique) -> None:
    """Replace the TECHNIQUE literal of a builtin_players.py (up to the first blank line) with technique t."""
    def row(r):
        nums = [f"{x:g}" for x in r]
        return "        [" + ",\n         ".join(", ".join(nums[i:i + 13]) for i in range(0, len(nums), 13)) + "]"
    rows = ",\n".join(row(r) for r in t.keys)
    lit = (f"TECHNIQUE = {{\"times\": {list(t.times)}, \"release_s\": {t.release_s}, \"x\": {t.x}, \"y\": {t.y},\n"
           f"             \"facing\": {t.facing}, \"keys\": [\n{rows}]}}\n\n")
    with open(path) as f:
        src = f.read()
    with open(path, "w") as f:
        f.write(re.sub(r"TECHNIQUE = \{.*?\n\n", lambda _: lit, src, count=1, flags=re.S))


_SEARCH = None


def _init(plugin, wind=(0.0, 0.0), exact=False, match=False):
    global _SEARCH
    from core.episode import load_plugin
    _SEARCH = Search(load_plugin(plugin).ev, wind, exact, match)


def _score(x) -> tuple[float, bool]:
    score, why = _SEARCH.verdict(x)
    return score, why is None


FINAL_SURE = 0.95                                         # the reference: a valid mark in a final this sure
BOLD_VALID = 0.5                                          # a level's bold technique: valid in this share of rounds
BOLD_TOP = 0.99                                           # the last level's bold technique: below this of the reference


def select(plugin: str, here: str, axis_margin: float = 0.0) -> str:
    """The reference's technique ("standing" in techniques.json, its builtin TECHNIQUE): the farthest of the search's
    techniques that gives a valid mark in a final at least FINAL_SURE of the time (one of its rounds valid, each as
    often as library.match_validity says); the scripted athletes' levels stay. With axis_margin (--axis-margin), only
    one whose release in still air is at least that many deg inside the event's alignment rule (kit.throwing.style
    .Aligned): the built-in Reference varies its tempo (up to 2 % slower) and its gripper errs, and both turn the
    release's axis (javelin, 2026-10-22: a standing technique at 29.1 deg broke the 30 deg rule in 28 of 252 trials of
    42 finals of the Reference). Returns the name of the one chosen."""
    from core.episode import load_plugin
    ev = load_plugin(plugin).ev
    path = os.path.join(here, "techniques.json")
    techs = technique.load(path)
    w = World(ev)
    marks, axes = {}, {}
    for n, t in techs.items():
        s, p = t.commands(ev.robot)
        r = w.throw(p["rows"], p["release_s"], (s["x"], s["y"], math.radians(s["facing"])), np.zeros(3), qd=p["qd"])
        marks[n], axes[n] = judge(ev, r)[0] or 0.0, (r["style"] or {}).get("axis_deg")
    limit = next((r.max_deg for r in getattr(ev.style, "rules", (ev.style,)) if isinstance(r, style.Aligned)), None)
    inside = {n: limit is None or axes[n] is None or axes[n] <= limit - axis_margin for n in techs}
    rates = {n: library.match_validity(ev, t, world=w) for n, t in techs.items()}
    sure = {n: 1.0 - (1.0 - r) ** ev.rounds for n, r in rates.items()}
    pick = next((n for n in sorted(techs, key=marks.get, reverse=True) if sure[n] >= FINAL_SURE and inside[n]),
                max(techs, key=rates.get))
    print("select:", {n: (round(marks[n], 2), round(rates[n], 2)) for n in techs}, "->", pick)
    if pick != "standing":
        technique.dump(path, {**techs, "standing": techs[pick]})
    embed(os.path.join(here, "builtin_players.py"), technique.load(path)["standing"])
    toml = os.path.join(here, "sport.toml")                   # [spec] reference_m: the score's unit
    with open(toml) as f:
        text = f.read()
    text, n = re.subn(r"^reference_m = [0-9.]+", f"reference_m = {marks[pick]:.2f}", text, count=1, flags=re.M)
    assert n == 1, "sport.toml [spec] has no reference_m"
    with open(toml, "w") as f:
        f.write(text)
    return pick


def bold(plugin: str, here: str, way_path: str) -> dict:
    """Each level's bold technique (techniques.json level<k>_bold, which kit.throwing.field's athletes throw from round
    4 on while they do not lead): of the search's way (way_path, --way), the farthest technique in still air beyond
    the level's own and short of the next level's (the last level: of BOLD_TOP of the reference's) that is valid in at least
    BOLD_VALID of a match's rounds (library.match_validity); a level without one keeps throwing its own. The levels'
    order holds for the bold ones too. If no technique is valid in library.B9_VALID of the rounds, also "safe": the farthest on
    the way that is (B9: the platform has one reliable throw). Returns {name: (mark, valid share)}."""
    from core.episode import load_plugin
    ev = load_plugin(plugin).ev
    path = os.path.join(here, "techniques.json")
    techs = {n: t for n, t in technique.load(path).items() if not n.endswith("_bold")}
    way = technique.load(way_path)
    w = World(ev)

    def mark(t):
        s, p = t.commands(ev.robot)
        return judge(ev, w.throw(p["rows"], p["release_s"], (s["x"], s["y"], math.radians(s["facing"])), np.zeros(3),
                                 qd=p["qd"]))[0] or 0.0
    levels = sorted(n for n in techs if n.startswith("level"))
    lv = {n: mark(techs[n]) for n in levels}
    far = {n: mark(t) for n, t in way.items()}
    out = {}
    for i, n in enumerate(levels):
        hi = lv[levels[i + 1]] if i + 1 < len(levels) else BOLD_TOP * mark(techs["standing"])   # the reference beats it
        for x in sorted((x for x in way if lv[n] < far[x] < hi), key=far.get, reverse=True):
            share = library.match_validity(ev, way[x], world=w)
            if share >= BOLD_VALID:
                out[n + "_bold"] = (far[x], share, way[x])
                break
    shares = [library.match_validity(ev, t, world=w) for t in techs.values()] + [v for _, v, _ in out.values()]
    if max(shares) < library.B9_VALID:                    # B9 needs one technique this safe: the farthest on the way
        for x in sorted(way, key=far.get, reverse=True):
            share = library.match_validity(ev, way[x], world=w)
            if share >= library.B9_VALID:
                out["safe"] = (far[x], share, way[x])
                break
    technique.dump(path, {**techs, **{k: t for k, (_, _, t) in out.items()}})
    print("bold:", {n: round(m, 2) for n, m in lv.items()}, {k: (round(m, 2), round(v, 2)) for k, (m, v, _) in out.items()})
    return {k: (m, v) for k, (m, v, _) in out.items()}


PICK_ROUNDS = 100                                         # pick: a match's rounds drawn per technique
LEVEL_VALID = 0.9                                         # pick: a level's technique valid in this share of them
PICK_NEAR = 0.02                                          # pick: a level's technique within this of its fraction of R
PICK_TILT_DEG = 56.0                                      # pick: the torso's largest tilt in every round at most this
PICK_SCREEN = 0.2                                         # pick: valid in fewer than (needed - this) of the first 10
                                                          # rounds: not tried in all of them (a 0.9 technique: 1 %)
PICK_BOLD_R = 0.05                                        # pick: a bold technique at most this x R beyond its level's
# (the coordinator's option A, 2026-11-01: with bold ones at 0.996 and 1.187 R the reference won 23 % against L2, 0 % L3)


def _rounds(job) -> list:
    """A technique's trials in rounds k0..k1-1 of a match's conditions (library.match_validity's draws: seed 100 + k,
    round 1's wind, bib 1's gripper timing error; k = -1: still air), each (mark or None, peak kW, sustained kW, the
    torso's largest tilt deg, the pelvis's lowest m, the arm's angle over the shoulder at release deg): a mark only if
    the referee gives one and the Guard has no reason (_init: the event's own referee, not strict)."""
    tech, k0, k1 = job
    from core.rng import stream
    from core.sport import MatchConfig
    from kit import wind as windmod
    S = _SEARCH
    ev, out = S.ev, []
    for k in range(k0, k1):
        wind, jitter = np.zeros(3), 0.0
        if k >= 0:
            c = MatchConfig(sport=ev.name, format="single", seats=("A",), seed=100 + k, first="A", action_level="low")
            jitter = float(np.clip(stream(c, "jitter/1/round1").normal(0.0, ev.jitter_s), -3 * ev.jitter_s,
                                   3 * ev.jitter_s))
            wind = windmod.draw(c, "round1", ev.wind_max)
        r = S.trial(tech, jitter, wind)
        p, pose = S.guard.power(), S.guard.posture()
        out.append((judge(ev, r)[0] if r["guard"][0] is None else None, p["peak_10ms_kw"], p["sustained_1s_kw"],
                    pose["tilt_deg"], pose["pelvis_min_m"], (r["style"] or {}).get("arm_deg")))
    return out


def pick(plugin: str, here: str, ways: list, levels: list, workers: int, rounds: int = PICK_ROUNDS) -> dict:
    """techniques.json from the ways of --match searches (2026-10-31: R, the reference's mark, is the farthest standing
    throw valid in LEVEL_VALID of a match's rounds; level k throws levels[k] of R, valid as often; its bold technique
    the farthest beyond it, at most PICK_BOLD_R x R beyond and short of the next level, valid in BOLD_VALID of the rounds):
    "standing" the R technique, "level<k>" the one nearest levels[k] x R (within PICK_NEAR), "level<k>_bold"; then the
    builtin TECHNIQUE, [spec] reference_m and throws.json. Every candidate's rounds are tried in a pool of `workers`.
    A technique whose torso tilts beyond PICK_TILT_DEG in any round counts as never valid. Returns {name: (way entry,
    still-air mark, valid share, peak kW, sustained kW, largest tilt deg, lowest pelvis m, lowest arm deg, still-air arm
    deg)}."""
    techs = {}
    for w in ways:
        stem = os.path.splitext(os.path.basename(w))[0]
        techs.update({f"{stem}:{n}": t for n, t in technique.load(w).items()})
    names = list(techs)
    res: dict = {}
    with mp.Pool(workers, initializer=_init, initargs=(plugin,)) as pool:
        still = dict(zip(names, (r[0] for r in pool.map(_rounds, [(techs[n], -1, 0) for n in names]))))
        mark = {n: r[0] for n, r in still.items() if r[0]}
        print(f"pick: {len(mark)} of {len(names)} techniques valid in still air; the farthest "
              f"{max(mark.values(), default=0):.2f} m", flush=True)

        def rate(cands):
            todo = [n for n in cands if n not in res]
            jobs = [(techs[n], k, min(k + 10, rounds)) for n in todo for k in range(0, rounds, 10)]
            out = pool.map(_rounds, jobs)
            per = (rounds + 9) // 10
            for i, n in enumerate(todo):
                rs = [x for o in out[i * per:(i + 1) * per] for x in o] + [still[n]]
                arms = [x[5] for x in rs if x[5] is not None]
                res[n] = (sum(x[0] is not None for x in rs[:-1]) / rounds, max(x[1] for x in rs),
                          max(x[2] for x in rs), max(x[3] for x in rs), min(x[4] for x in rs), min(arms, default=None),
                          still[n][5])
            return {n: res[n][0] if res[n][3] <= PICK_TILT_DEG else 0.0 for n in cands}

        screen: dict = {}

        def best(cands, need, key):
            cands = sorted(cands, key=key)
            for i in range(0, len(cands), 4 * workers):
                part = [n for n in cands[i:i + 4 * workers]]
                todo = [n for n in part if n not in screen]
                for n, o in zip(todo, pool.map(_rounds, [(techs[n], 0, min(10, rounds)) for n in todo])):
                    screen[n] = sum(x[0] is not None for x in o) / len(o)
                share = rate([n for n in part if screen[n] >= need - PICK_SCREEN])
                ok = [n for n in share if share[n] >= need]
                if ok:
                    return ok[0]
            return None
        far = best(list(mark), LEVEL_VALID, lambda n: -mark[n])
        if far is None:
            raise SystemExit(f"pick: no technique valid in {LEVEL_VALID} of a match's rounds")
        R = mark[far]
        found = {}
        for k, frac in enumerate(sorted(levels), 1):
            near = [n for n in mark if abs(mark[n] / R - frac) <= PICK_NEAR]
            found[f"level{k}"] = far if frac >= 1.0 else best(near, LEVEL_VALID, lambda n: abs(mark[n] - frac * R))
            if found[f"level{k}"] is None:
                raise SystemExit(f"pick: no level{k} technique within {PICK_NEAR} of {frac} R valid in {LEVEL_VALID}")
        lv = [mark[found[f"level{k}"]] for k in range(1, len(levels) + 1)] + [math.inf]
        for k in range(1, len(levels) + 1):
            top = min(lv[k], lv[k - 1] + PICK_BOLD_R * R)
            bold_ = best([n for n in mark if lv[k - 1] < mark[n] <= top], BOLD_VALID, lambda n: -mark[n])
            if bold_:
                found[f"level{k}_bold"] = bold_
        found["standing"] = far
    technique.dump(os.path.join(here, "techniques.json"), {k: techs[n] for k, n in found.items()})
    embed(os.path.join(here, "builtin_players.py"), techs[far])
    toml = os.path.join(here, "sport.toml")
    with open(toml) as f:
        text = f.read()
    text, n = re.subn(r"^reference_m = [0-9.]+", f"reference_m = {R:.2f}", text, count=1, flags=re.M)
    assert n == 1, "sport.toml [spec] has no reference_m"
    with open(toml, "w") as f:
        f.write(text)
    out = {k: (n, round(mark[n], 2), *res[n]) for k, n in found.items()}
    for k, v in out.items():
        print(f"pick: {k:12s} {v[0]:28s} {v[1]:6.2f} m ({v[1] / R:.3f} R), valid {v[2]:.2f} of {rounds} rounds, "
              f"power {v[3]:.2f} kW peak, {v[4]:.2f} kW 1 s, torso tilt at most {v[5]:.1f} deg, pelvis at least "
              f"{v[6]:.3f} m, arm at release {v[8]:.1f} deg in still air, at least {v[7]:.1f}", flush=True)
    write_library(plugin, here)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plugin")
    ap.add_argument("--levels", type=float, nargs="*", default=[0.6, 0.75, 0.9])
    ap.add_argument("--gens", type=int, default=1500), ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--sigma", type=float, default=0.3), ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--library", action="store_true", help="only rebuild throws.json from techniques.json")
    ap.add_argument("--way", help="also write every new best valid technique of the search to this file (techniques.json "
                                   "form, keyed w<i>_<metres>; rewritten every 50 generations)")
    ap.add_argument("--start", metavar="FILE:NAME", help="start the search from this technique (x_of) instead of START")
    ap.add_argument("--hours", type=float, help="stop the search after this many hours (wall clock)")
    ap.add_argument("--way-only", action="store_true", help="only write the way (--way): no techniques.json, no select")
    ap.add_argument("--from-way", metavar="WAY", help="only write techniques.json from a search's way (a search "
                                                     "stopped early): its last as standing, the levels as a search's")
    ap.add_argument("--bold", metavar="WAY", help="only pick the levels' bold techniques from a search's way (bold), "
                                                   "then select and rebuild throws.json")
    ap.add_argument("--axis-margin", type=float, default=0.0, help="select: the reference's still-air release at least "
                                                                       "this many deg inside the alignment rule")
    ap.add_argument("--select", action="store_true", help="only choose the reference's technique (select) and rebuild "
                                                          "throws.json")
    ap.add_argument("--wind", type=float, nargs=2, metavar=("WX", "WY"), help="search in this wind (m/s, +x down the "
                    "runway): writes only the way (--way), never techniques.json")
    ap.add_argument("--exact", action="store_true", help="with --wind: no ROBUST variants (the trial itself only)")
    ap.add_argument("--pick", metavar="WAY", nargs="+", help="only write techniques.json from --match searches' ways "
                                                             "(pick: R, the levels as fractions of it, their bold ones)")
    ap.add_argument("--match", action="store_true", help="valid in a match's rounds: the ROBUST_MATCH variants, every "
                                                         "trial judged MARGIN inside the rules (strict)")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(a.plugin))
    if a.library:
        return write_library(a.plugin, here)
    if a.from_way:
        return from_way(here, a.from_way, a.levels)
    if a.pick:
        return pick(a.plugin, here, a.pick, a.levels, a.workers)
    if a.bold:
        bold(a.plugin, here, a.bold)
    if a.select or a.bold:
        select(a.plugin, here, a.axis_margin)
        return write_library(a.plugin, here)
    if a.wind and not a.way:
        raise SystemExit("--wind writes only the way: give --way FILE")
    wind = tuple(a.wind or (0.0, 0.0))
    _init(a.plugin, wind, a.exact, a.match)
    x0 = np.zeros(_SEARCH.size)
    if a.start:
        path, name = a.start.rsplit(":", 1)
        x0 = x_of(_SEARCH, technique.load(path)[name])
        print("start:", name, "from", path, "| max key error",
              round(float(np.abs(np.asarray(_SEARCH.technique(x0).keys) - np.asarray(technique.load(path)[name].keys)).max()), 4),
              flush=True)
    way = run(a.plugin, x0, a.gens, a.workers, a.sigma, a.seed, wind, a.way, a.exact, a.hours, a.match)
    if a.wind or a.way_only:
        return print(f"way: {len(way)} techniques, best {way[-1][0] if way else float('nan'):.2f}")
    if not way:
        raise SystemExit("no valid throw found: nothing written")
    best = way[-1][0]
    found = {"standing": way[-1]}
    for k, frac in enumerate(sorted(a.levels), 1):
        found[f"level{k}"] = next(w for w in way if w[0] >= frac * best)
    found = {name: (score, _SEARCH.technique(x)) for name, (score, x) in found.items()}
    technique.dump(os.path.join(here, "techniques.json"), {name: t for name, (_, t) in sorted(found.items())})
    for name, (score, t) in sorted(found.items()):
        print(f"{name}: {score:.2f} m, release {_SEARCH.trial(t)['release']}")
    select(a.plugin, here, a.axis_margin)
    write_library(a.plugin, here)


def run(plugin: str, x0, gens: int, workers: int, sigma: float = 0.3, seed: int = 0, wind=(0.0, 0.0),
        way_path: str | None = None, exact: bool = False, hours: float | None = None, match: bool = False) -> list:
    """The CMA-ES search from x0 in `wind` (exact: without ROBUST; _init has made this process's Search), for `gens`
    generations or `hours` of wall clock: its way, every new best valid technique in order, [(score, x)] (also written
    to way_path every 50 generations and at the end)."""
    es = CMA(x0, sigma, 60, seed)
    stop = time.time() + 3600 * hours if hours else math.inf
    with mp.Pool(workers, initializer=_init, initargs=(plugin, wind, exact, match)) as pool:
        s0, valid0 = pool.apply(_score, (x0,))
        way = [(s0, x0)] if valid0 else []                     # every new best valid technique: (score, x)
        for g in range(gens):
            if time.time() > stop:
                print(f"generation {g}: out of time", flush=True)
                break
            X = es.ask()
            f = pool.map(_score, X)
            es.tell([s for s, _ in f])
            for (s, valid), x in zip(f, X):
                if valid and (not way or s > way[-1][0]):
                    way.append((s, x.copy()))
            if g % 50 == 0:
                top = X[int(np.argmax([s for s, _ in f]))]
                print(f"generation {g}: best valid {way[-1][0] if way else float('nan'):.2f} m; this generation's "
                      f"top {max(s for s, _ in f):.2f} ({_SEARCH.verdict(top)[1] or 'valid'}), sigma {es.sigma:.3f}",
                      flush=True)
                if way_path:
                    dump_way(way_path, way)
    if way_path:
        dump_way(way_path, way)
    return way


def x_of(search, tech: technique.Technique) -> np.ndarray:
    """The search vector of a technique (a warm start, --start): per key its synergies (waist and arms as they are;
    crouch, shift and sway from the knees, hip rolls and hip pitches; the turn by a 1-D fit of the legs), its times,
    release, stance and facing, against the search's START. Exact but for the turn's fit and clipping."""
    names = [j.name for j in search.ev.robot.joints]
    ix = {n: names.index(n) for n in names}
    legs = [i for i, n in enumerate(names) if any(k in n for k in ("hip", "knee", "ankle"))]
    xs = []
    for q, k0 in zip(np.asarray(tech.keys, float), search.keys):
        sv = np.zeros(len(SYNERGY))
        sv[0] = (q[ix["left_knee_joint"]] + q[ix["right_knee_joint"]]) / 2
        sv[1] = (q[ix["left_hip_roll_joint"]] + q[ix["right_hip_roll_joint"]]) / 2
        sv[2] = (q[ix["left_hip_pitch_joint"]] + q[ix["right_hip_pitch_joint"]]) / 2 + sv[0] / 2 - LEAN
        sv[len(LEGS):] = [q[ix[n + "_joint"]] for n in JOINTS]

        def err(leg):
            sv[:len(LEGS)] = leg
            return float(np.abs(search.pose(sv)[legs] - q[legs]).max())
        leg = sv[:len(LEGS)].copy()
        leg[3] = min(np.linspace(-1.2, 1.2, 121), key=lambda t: err(np.r_[leg[:3], t]))
        f, g = err(leg), np.random.default_rng(0)
        for sig in (0.05, 0.02, 0.005, 0.001):            # the four leg synergies together
            for _ in range(150):
                y = leg + g.normal(0, sig, len(LEGS))
                fy = err(y)
                if fy < f:
                    leg, f = y, fy
        sv[:len(LEGS)] = leg
        xs.append((sv - k0) / STEP)
    dt0 = np.diff(np.concatenate([[0.0], search.times]))
    dt = np.diff(np.concatenate([[0.0], tech.times]))
    return np.concatenate([np.ravel(xs), np.clip(np.log(dt / dt0) / 0.3, -2, 2),
                           [(tech.release_s - search.release) / 0.1, (tech.x - search.x0) / 0.2,
                            math.radians(tech.facing - search.facing0) / 0.6]])


def from_way(here: str, way_path: str, levels: list) -> None:
    """techniques.json from a search's way (dump_way: keyed w<i>_<metres>, in order) as the search would write it at
    its end: the last as standing, level k the first to reach levels[k] of it."""
    way = technique.load(way_path)
    score = {n: float(n.split("_", 1)[1]) for n in way}
    names = list(way)
    best = score[names[-1]]
    found = {"standing": names[-1], **{f"level{k}": next(n for n in names if score[n] >= frac * best)
                                       for k, frac in enumerate(sorted(levels), 1)}}
    technique.dump(os.path.join(here, "techniques.json"), {k: way[n] for k, n in sorted(found.items())})
    print("from way:", {k: score[n] for k, n in sorted(found.items())})


def dump_way(path: str, way: list) -> None:
    """The search's way (every new best valid technique, in order) as techniques, keyed by order and metres."""
    technique.dump(path, {f"w{i:03d}_{score:.2f}": _SEARCH.technique(x) for i, (score, x) in enumerate(way)})


def write_library(plugin: str, here: str) -> None:
    """The sport's throws.json (kit.throwing.library) from its techniques.json as it is on disk."""
    from core.episode import load_plugin
    entries = library.build(load_plugin(plugin).ev)
    library.dump(os.path.join(here, "throws.json"), entries)
    print(f"throws.json: {len(entries)} throws")


if __name__ == "__main__":
    main()
