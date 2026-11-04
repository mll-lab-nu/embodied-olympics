"""The platform's fielding moves for the high level: the glove to a point (glove), down to the ground (crouch: the
glove's pocket a hand's width above the ground in front of the toes, where a ground ball can be scooped up) and back
up (stand). Low-level plans of the arbiter (bodies/control/arbiter.py) at its gain caps; the walking policy keeps the
legs but in a crouch (planned, then released back to it).

The crouch is the feasibility study's deepest one a G1 stands up from (knee 2.4 rad, ankle -0.87, a 0.4 rad lean,
the waist pitched 0.52 forward; CROUCH_UPPER): its pocket about 0.11 m above the ground, down in CROUCH_S, up in
STAND_S; crouched, the glove reaches the ground (glove: the waist and arms only, the legs kept in the crouch).
"""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np

import ball as BL
import field as F
import robots as R
import simplify
from bodies.control.kinematics import Kinematics

DT = simplify.CTRL_S                                       # s: the control step (RCB_BB_CTRL_MS)
CROUCH_S, STAND_S = 1.0, 1.0                               # s: down and up (0.8 s falls; at 1.5 s each the
                                                           # throw to first came too late)
STAND_HOLD_S = 0.3                                         # s: stood up, the legs held still this long before the
                                                           # walking policy takes them (handed over rising, it fell)
KNEE, ANKLE, LEAN = 2.4, -0.87, 0.4
LEG = [-(KNEE + ANKLE) - LEAN, 0.0, 0.0, KNEE, ANKLE, 0.0]
CROUCH_LEGS = LEG + LEG
CROUCH_UPPER = (0.0, 0.0, 0.52) + (-0.7633, 0.3769, 1.1902, 1.0116, -0.7867, 0.7352, -0.0633) + \
    (0.2, -0.4, 0.0, 1.2, 0.0, 0.0, 0.0)
# the waist pitched forward, the glove down on the ground as on a ground ball (its pocket SCOOP_Z up, robots.SCOOP_REACH
# forward and left of the pelvis less SCOOP_BEHIND, the fingers down: Reacher.facing; the IK on the crouch), the
# throwing arm tucked out (its hand clear of the knee): every self-collision pair apart (measured)
KP = [1000.0] * 12 + [500.0] * 3 + [400.0] * 14             # the arbiter's caps: legs, waist, arms
KD = [20.0] * 12 + [15.0] * 3 + [10.0] * 14
REACH_S, SCOOP_S = 0.3, 0.65                               # s: the pocket to a point in the air; down to the ground
SCOOP_Z = 0.075                                            # m: the pocket's height scooping a ball on the ground
SCOOP_BEHIND = 0.03                                        # m: and its point this far behind the ball (towards the
                                                           # robot: the glove comes down clear of it)
LOW_Z, SCOOP_TILT = 0.3, math.radians(20.0)                # m: a reach this low scoops: the glove's fingers down on
                                                           # the ground, tilted forwards this much, its opening
                                                           # forwards (an infielder's glove on a ground ball)
RESOLVE = int(round(0.1 / DT))                             # control steps between a reach's IK solves (0.1 s)
ARM, WRIST_ROLL = [12, 14, *range(15, 22)], 19                 # the reach's joints: waist yaw, pitch, the left arm
ARM_CROUCHED = list(range(15, 22))                         # crouched: the left arm only (the waist kept: balance)
SEED_MISS = 0.05                                           # m: a reach's IK this far off tries the ready pose's seed
HOLD_S = 0.2                                               # s: a reach's arms to rest once its pocket caught the ball
OPEN_UP = math.radians(45.0)                               # rad: a reach's glove open forwards, tilted up this much
RETARGET = 0.15                                            # m: a reach's new point this near its old keeps its time
KEEP_S = 2.0                                               # s: a reach there keeps its point this long (closed loop)
ROLL_STEP = 0.3                                            # rad: a reach's wrist roll from one solve to the next at
                                                           # most (the glove's facing turns on, it does not flip)
POCKET_STAND = (0.45, 1.4)                                 # m: the pocket's heights a standing reach covers in the air
REACH = 0.65                                               # m: the pocket in the air from the pelvis, standing (both
                                                           # measured: Reach on the ready pose, within 2 cm)
RELEASE_AT = (0.07, -0.25, 0.72)                           # m: a fielder's throw's release point (forward, left of
                                                           # the pelvis, up: the median of throws_fielder.json's safe
                                                           # releases at 8-10.5 m/s, 5-35 deg up)
THROW_AZ = ((5.0, 51.9), (6.0, 50.6), (7.0, 45.7), (8.0, 19.1), (9.0, 15.5))
if simplify.PHYS_MS == 2:                                  # the 2 ms fielder table's (throws_fielder_2ms.json, the
    RELEASE_AT = (0.05, -0.28, 0.73)                       # same medians; its fastest safe release 9.9 m/s)
    THROW_AZ = ((5.0, 40.3), (6.0, 40.5), (7.0, 15.1), (8.0, 2.6), (9.0, 19.1))
if simplify.CTRL_MS == 20:                                 # the 20 ms fielder table's (throws_fielder_20ms.json, the
    RELEASE_AT = (0.07, -0.20, 0.73)                       # same medians; its fastest safe release 9.2 m/s)
    THROW_AZ = ((5.0, 41.1), (6.0, 49.8), (7.0, 36.6), (8.0, 25.3), (9.0, 14.8))
# (m/s, deg): a fielder's throw's heading from its facing by its speed (the median of throws_fielder.json's safe
# releases 5-35 deg up: the slower, the earlier in the swing, the more to the left); faster than 9 m/s, 9's (the
# table's fastest safe release is 9.5 m/s: tactics.throw_heading's interpolation holds the last)
THROW_PREP_S = 2.06                                        # s: a fielder's throw's command to its release (the set
                                                           # position, standing still, the lead, the swing: the same)
WALK, TURN_S = 0.7, 0.5                                    # m/s, s: planning's walking speed and turn
ROLL_DECEL, BOUNCE = 1.25, (0.35, 0.87)                    # m/s^2; normal restitution, tangential speed kept: the
                                                           # ball's bounces and roll as the world gives them (fitted:
                                                           # 0.71 m mean miss over 3 s, 6-16 m/s, -25 to 25 deg; the
                                                           # roll the world's, screen/rollfit.py)


def geometry() -> dict:
    """What tactics.py plans with (/spec geometry): the field, the ball's flight and roll, the fielders' reach."""
    return {"base": F.BASE, "bag": F.BAG, "plate_mid": F.PLATE_FRONT / 2, "pitch": F.PITCH, "zone_x": F.ZONE_X,
            "zone": [F.ZONE_LO, F.ZONE_HI], "fence": F.FENCE, "radius": BL.RADIUS, "drag": BL.K_DRAG / BL.MASS,
            "roll_decel": ROLL_DECEL, "grass": BL.GRASS_K, "bounce": list(BOUNCE), "pocket_stand": list(POCKET_STAND),
            "reach": REACH, "scoop_reach": list(R.SCOOP_REACH), "scoop_s": CROUCH_S + SCOOP_S, "walk": WALK,
            "turn_s": TURN_S, "throw_prep_s": THROW_PREP_S, "release_at": list(RELEASE_AT),
            "throw_az": [list(x) for x in THROW_AZ]}


def minjerk(s):
    """The minimum-jerk profile 0 -> 1 at s in [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def quintic(p0, v0, p1, v1, T, t):
    """Per joint the quintic from (p0, v0, no acceleration) to (p1, v1, no acceleration) over T, at times t (rows)."""
    s = np.clip(t[:, None] / T, 0.0, 1.0)
    h00, h10 = 1 - 10 * s ** 3 + 15 * s ** 4 - 6 * s ** 5, s - 6 * s ** 3 + 8 * s ** 4 - 3 * s ** 5
    h01, h11 = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, -4 * s ** 3 + 7 * s ** 4 - 3 * s ** 5
    return h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1


def ease(q0, q1, seconds: float, hold: int = 0) -> np.ndarray:
    """A minimum-jerk move from q0 (row 0) to q1 over `seconds`, then `hold` rows at q1."""
    n = max(1, int(round(seconds / DT)))
    Q = q0 + (np.asarray(q1, float) - q0) * minjerk(np.arange(1, n + 1) / n)[:, None]
    return np.vstack([q0[None], Q, np.repeat(Q[-1:], hold, axis=0)])


def _from(legs_now, upper_now, lo, hi):
    """Row 0 of a plan of every group: where the legs are (measured; within their ranges) and the upper targets."""
    return np.clip(np.r_[legs_now, upper_now], lo, hi)


def crouch(legs_now, upper_now, lo, hi) -> dict:
    """Down to the crouch from where the legs are (measured) and the upper body's targets: one plan of every group
    (lo, hi: the arbiter's joint ranges). From a square stance (the scripted team's runner stops staggered: its scoop
    squares it first, skills square)."""
    q0 = _from(legs_now, upper_now, lo, hi)
    Q = ease(q0, np.r_[CROUCH_LEGS, CROUCH_UPPER], CROUCH_S)
    return {"type": "plan", "groups": ["legs", "waist", "arms"], "q": np.clip(Q, lo, hi).tolist(), "kp": KP, "kd": KD}


def stand(legs_now, upper_now, lo, hi, stance, ready, k: int) -> list[dict]:
    """Back up from a crouch: the legs to the walking policy's stance and the upper body to the ready pose over
    STAND_S, held there STAND_HOLD_S, then the legs released to the walking policy (at control step k + the rows)."""
    q0 = _from(legs_now, upper_now, lo, hi)
    Q = ease(q0, np.r_[stance, ready], STAND_S)
    Q = np.vstack([Q, np.repeat(Q[-1:], int(round(STAND_HOLD_S / DT)), axis=0)])
    return [{"type": "plan", "groups": ["legs", "waist", "arms"], "q": np.clip(Q, lo, hi).tolist(), "kp": KP, "kd": KD},
            {"type": "release", "group": "legs", "k0": k + len(Q)}]


def crouched(pelvis_z: float) -> bool:
    return pelvis_z < R.CROUCHED_Z


class _Kinematics(Kinematics):
    """The robot library's IK with its moving self-collision pairs found once per set of joints (speed-up item 10:
    3-4 ms of Python in every solve with the avoidance, a glove's reach every 10 steps; the model's pairs are fixed,
    so the same pairs: bit for bit)"""

    def _moving_pairs(self, joints):
        key = tuple(np.asarray(joints).tolist())
        found = self.__dict__.setdefault("moving", {})
        if key not in found:
            found[key] = super()._moving_pairs(joints)
        return found[key]


class Reach:
    """The glove to a point standing: the robot library's IK (bodies/control/kinematics.py, every self-collision pair
    2 cm apart) of the pocket over the waist (yaw, pitch) and the glove arm, the pelvis where it is."""

    def __init__(self):
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
            f.write(R.ik_xml(R.PITCHER))
        try:
            self.K = _Kinematics(f.name)
        finally:
            os.unlink(f.name)

    def pose(self, pocket, base_pos, base_quat, q29, face=(0.0, 0.0, 1.0), roll_step=None, joints=ARM,
             axes=None) -> tuple[np.ndarray, float]:
        """The 17 upper joints putting the pocket at `pocket` (world) for a robot whose pelvis is at base_pos,
        base_quat with joints q29, its opening facing `face` (default up) as far as the wrist's roll turns it (then
        the pocket put back on its point); solved from q29, or from the ready pose if that misses by more than
        SEED_MISS (the arm low, the IK stuck); the roll within roll_step of q29's if given (no jump); over `joints`;
        and the miss (m). With `axes` (the pocket site's x, y, z as the columns of a 3 x 3) the glove's whole
        orientation instead of its facing."""
        if axes is not None:
            q, err = self.K.solve([{"site": "pocket", "pos": pocket, "R": np.asarray(axes, float), "rot_w": 0.5}],
                                  base_pos, base_quat, np.asarray(q29, float), joints=np.asarray(joints), iters=80,
                                  max_step=0.15)
            return q[12:29], float(err[0])
        best = None
        for seed in (np.asarray(q29, float), np.r_[np.asarray(q29, float)[:12], R.READY[R.PITCHER]]):
            q, err = self._solve(pocket, base_pos, base_quat, seed, joints)
            if best is None or err < best[1]:
                best = (q, err)
            if err <= SEED_MISS:
                break
        q, face = best[0], np.asarray(face, float) / np.linalg.norm(face)
        lo, hi = self.K.lo[WRIST_ROLL], self.K.hi[WRIST_ROLL]
        if roll_step is not None:
            lo, hi = max(lo, q29[WRIST_ROLL] - roll_step), min(hi, q29[WRIST_ROLL] + roll_step)
        rolls = np.linspace(lo, hi, 25)
        facing = []
        for roll in rolls:
            q[WRIST_ROLL] = roll
            self.K.set_state(base_pos, base_quat, q)
            facing.append(float(self.K.site_pose("pocket")[1][:, 2] @ face))
        q[WRIST_ROLL] = rolls[int(np.argmax(facing))]
        q, err = self._solve(pocket, base_pos, base_quat, q, [j for j in joints if j != WRIST_ROLL])
        return q[12:29], err

    def _solve(self, pocket, base_pos, base_quat, q, joints) -> tuple[np.ndarray, float]:
        q, err = self.K.solve([{"site": "pocket", "pos": pocket}], base_pos, base_quat, q, joints=np.asarray(joints),
                              iters=60, max_step=0.15)
        return q, float(err[0])


class Reacher:
    """The platform's reach (the low level's `reach`; the glove and scoop acts): the glove's pocket to a point over
    some seconds, the IK (Reach) solved again every RESOLVE control steps for the pelvis as it is (the walking policy
    shifts it as the arm reaches out), each solution a plan of the waist and the arms from their targets (gravity fed
    forward; the legs left to the walking policy or the crouch): a quintic on to it from the targets' velocity (a new
    point while a reach is under way, as tracking a ball, carries its motion on, and keeps its time if within
    RETARGET). There it keeps the point for KEEP_S (solved again every RESOLVE steps: the walking policy sways the
    pelvis), then its last plan holds the arms. A catch or any other command of the robot's upper body ends it."""

    def __init__(self):
        self.ik = None
        self.jobs: dict = {}         # robot -> {target, end: the step it is there, due: the next solve's step,
                                     # rows, k0: the last plan's rows and its first step}

    def start(self, i: int, target, seconds: float, k: int, face=None):
        """Robot i's pocket to `target` in `seconds` from control step k (the first solve then), its opening facing
        `face` (default: facing)."""
        old, end = self.jobs.get(i), k + max(1, round(seconds / DT))
        if old is not None and old["end"] > k and math.dist(old["target"], target) <= RETARGET:
            end = min(end, max(old["end"], k + RESOLVE))
        self.jobs[i] = {**(old or {"rows": None, "k0": k}), "target": tuple(float(x) for x in target), "end": end,
                        "due": k, "face": None if face is None else tuple(float(x) for x in face)}

    def stop(self, i: int):
        self.jobs.pop(i, None)

    def hold(self, team, i: int, k: int):
        """Robot i's reach ends (its pocket has caught the ball): its arms brought to rest from where they are going,
        over HOLD_S (a sudden stop would shake the ball out of the pocket)."""
        job = self.jobs.pop(i, None)
        if job is None:
            return
        arb, rows, row = team.arbs[i], job["rows"], k - job["k0"]
        q0 = arb.target()[12:29]
        v0 = np.zeros(17) if rows is None or not 2 <= row <= len(rows) else (rows[row - 1] - rows[row - 2]) / DT
        n = round(HOLD_S / DT)
        Q = np.clip(quintic(q0, v0, q0 + v0 * HOLD_S / 2, 0.0, n * DT, np.arange(1, n + 1) * DT), arb.lo[12:29],
                    arb.hi[12:29])
        team.command(i, {"type": "plan", "groups": ["waist", "arms"], "q": Q.tolist(),
                         "tau": team.gravity[i](Q).tolist(), "kp": KP[12:], "kd": KD[12:]})

    def step(self, team, data, k: int):
        """Before control step k: each reach due a solve, its plan to the arbiter."""
        for i, job in list(self.jobs.items()):
            if k < job["due"]:
                continue
            if k > job["end"] + round(KEEP_S / DT):  # kept long enough: its last plan holds the pose
                del self.jobs[i]
                continue
            if self.ik is None:
                self.ik = Reach()
            r, arb = team.rigs[i], team.arbs[i]
            base = data.qpos[r.fqadr:r.fqadr + 7]
            now = np.r_[data.qpos[arb.qadr[:12]], arb.target()[12:29]]   # the legs as they are, the rest as aimed
            facing = self.facing(team.heading(i), job["target"][2])
            if job.get("face") is not None and "face" in facing:   # asked: the opening towards it (in the air)
                facing = {"face": job["face"]}
            q, _ = self.ik.pose(job["target"], base[:3], base[3:], now, roll_step=ROLL_STEP,
                                joints=ARM_CROUCHED if crouched(base[2]) else ARM, **facing)
            n, rows, row = max(RESOLVE, job["end"] - k), job["rows"], k - job["k0"]
            v0 = 0.0 if rows is None or not 2 <= row <= len(rows) else (rows[row - 1] - rows[row - 2]) / DT
            Q = np.clip(quintic(arb.target()[12:29], v0, q, 0.0, n * DT, np.arange(1, n + 1) * DT), arb.lo[12:29],
                        arb.hi[12:29])
            team.command(i, {"type": "plan", "groups": ["waist", "arms"], "q": Q.tolist(),
                             "tau": team.gravity[i](Q).tolist(), "kp": KP[12:], "kd": KD[12:]})
            job.update(rows=Q, k0=k, due=k + RESOLVE)

    @staticmethod
    def facing(yaw: float, z: float) -> dict:
        """The glove's facing for a reach to height z by a robot facing yaw: low, scooping (the fingers down,
        SCOOP_TILT forwards, the opening forwards); else open forwards, OPEN_UP up."""
        c, s = math.cos(yaw), math.sin(yaw)
        if z >= LOW_Z:
            return {"face": (c * math.cos(OPEN_UP), s * math.cos(OPEN_UP), math.sin(OPEN_UP))}
        a = SCOOP_TILT
        x = np.array([c * math.sin(a), s * math.sin(a), -math.cos(a)])
        z_ = np.array([c * math.cos(a), s * math.cos(a), math.sin(a)])
        return {"axes": np.c_[x, np.cross(z_, x), z_]}

    def memory(self) -> list:
        return sorted((i, [job["target"], job.get("face"), job["end"], job["due"], job["k0"],
                           None if job["rows"] is None else np.round(job["rows"][-1], 6).tolist()])
                      for i, job in self.jobs.items())
