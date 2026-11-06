"""The platform's throws (the high level's `pitch` and `throw(speed, elevation, azimuth)`): the ball's velocity at the
release, from the throwing hand. One motion from the set position (robots.SET), optimised under the real limits
(calibrate.py throw-base): the throwing hand's side-arm throw (the fastest release that does not slip), made slower
(its swing stretched in time: `scale` < 1), its plane tilted (the waist pitched: `tilt`) and turned (the waist's yaw:
`yaw`, the aim), calibrated in the world on a grid: for each cell the ball's velocity every other physics step of the
swing (counted from the motion's first row; speed, elevation, azimuth from the robot's facing), its place, the hold's
load (the fingers': hands.py) and its spin. Two tables of it: the pitcher's (throws.json: from the set position,
standing as placed) and a fielder's (throws_fielder.json: from its ready pose with the ball in its glove: set_up first,
the hand taking the ball). The pitcher's holds its legs where they stand (placed for the pitch: the walking policy
would step against the throw) and hands them back just after the release (LEGS_BACK); a fielder's throws on the
walking policy, which keeps its balance in whatever stance its fielding left it (a table's "legs"). A request takes
the safe release nearest in speed, elevation and azimuth (the robot does not turn: a target outside the waist's reach
needs a turn first); the robot stands still, then throws, letting go at that step (2 ms resolution: the physics step; the release's
scatter, D9: hands.py).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import ball as BL
import field as F
import robots as R
import simplify
from fielding import ease
from g1team import lead_in
import hands
from hands import SLIP_N

HERE = os.path.dirname(os.path.abspath(__file__))
PATHS = {side: simplify.table(os.path.join(HERE, name))       # RCB_BB_PHYS_MS: simplify.py
         for side, name in (("hand", "throws.json"), ("fielder", "throws_fielder.json"))}
PEER_PATH = simplify.table(os.path.join(HERE, "throws_peer.json"))   # the pitcher's table for robots with the joint
# sensing on (hand(): 2 ms only, throws_peer_2ms.json; at 1 ms throws.json serves both)
SPEED_W, ELEV_W, AZ_W = 0.1, 1.0, 1.0            # m/s, deg, deg: the matching's units
TOLERANCE = (0.3, 3.0, 3.0)                      # m/s, deg, deg: the nearest calibrated release at most this far
SOON_W = {"hand": 0.0, "fielder": 10.0}          # per s: a release this much later weighs as far as a unit of the
                                                 # matching (a fielder's throw: 0.1 s as 1 deg; a pitch: the nearest)
SAFE_LOAD = {"hand": 0.8 * SLIP_N, "fielder": 0.8 * SLIP_N}   # N: releases whose hold's load leaves a margin to the
                                                 # slip (hands.py): a match's throw differs a little
HOLD_MARGIN = 10                                 # physics steps: and at least this long before the calibration's
                                                 # hold ended (the ball slipped)
COLUMNS = {"hand": 11, "fielder": 11}            # a sample's: n, speed, elevation, azimuth, x, y, z, load, its spin
                                                 # in the robot's frame
DT = simplify.CTRL_S                             # s: the control step (a row; RCB_BB_CTRL_MS)
SUB = int(round(DT / 0.001))                     # a table's physics steps (1 ms: its samples' n) per row
STILL = int(round(0.3 / DT))                     # control steps the thrower stands still before (0.3 s: its legs settle)
LEGS_BACK = int(round(0.2 / DT))                 # control steps after the release (0.2 s) the held legs go back to the
                                                 # walking policy (it takes the throw's recoil in its stride; held to
                                                 # the motion's end, it tipped the pitcher over in 3 pitches of 45)
SET_S, SET_TOL = 0.4, 0.05                       # s: the arms to the set position for a throw; rad: arms this near
                                                 # it are there


def load(side: str) -> dict | None:
    if not os.path.exists(PATHS[side]):
        return None
    with open(PATHS[side]) as f:
        return json.load(f)


TABLES = {side: load(side) for side in PATHS}    # "hand": the pitcher's, "fielder": a fielder's (set_up first)
if os.path.exists(PEER_PATH):
    with open(PEER_PATH) as f:
        TABLES["hand_peer"] = json.load(f)           # "hand_peer": the pitcher's with the joint sensing on (hand)
else:
    TABLES["hand_peer"] = None


def hand(sensing: bool) -> dict:
    """The pitcher's table for a robot with its joint sensing on (sensing: on the open-control arbiter: a player's
    robots and every official level's, the top level's too, in the high level's matches as in the low level's) or off (the
    plain arbiter: the high level's own robots, the truth reference's in the ladder, b9's platform and exact). At 2 ms
    two tables: the peers' (throws_peer_2ms.json, its releases the mean of peer_world's sensing seeds 1-4) and the
    platform's (throws_2ms.json, its releases the platform world's where the peers' agree: calibrate.py
    throws-update platform:1+2+3+4). b9's lateral miss of the 9 points: on its own table a peer -0.094 / +0.023 /
    +0.121 / -0.086 m (seeds 1-4), the platform -0.019 m; on the other's a peer +0.003 / +0.165 / +0.173 / -0.013 m
    (towards the batter), the platform -0.136 m. At 1 ms throws.json for both (the platform +0.009 m, a peer -0.062 /
    +0.059 / -0.011 / -0.054 m)."""
    return TABLES["hand_peer"] if sensing and TABLES["hand_peer"] else TABLES["hand"]


def set_up(team, i) -> tuple[list[dict], np.ndarray, int]:
    """Robot i to the set position for a throw, its arms over SET_S (the hands together: a ball in the glove goes to
    the hand there, hands.py), standing on the walking policy: (its commands, the arms' targets then, its rows); none
    if its arms are there (the pitcher, placed so)."""
    arb = team.arbs[i]
    now, start = arb.target()[12:29], np.asarray(R.SET, float)
    if np.abs(now - start).max() <= SET_TOL:
        return [], now, 0
    up = ease(now, start, SET_S)
    return [team.lower(i, {"goal": None, "face": None, "wait": False, "rows": up})], start, len(up) - 1


def safe(c: dict, side: str) -> np.ndarray:
    """Which of cell c's releases a match's throw makes safely (its rows: COLUMNS): the hold's load within
    SAFE_LOAD, HOLD_MARGIN before the hold ended."""
    S = np.asarray(c["samples"], float).reshape(-1, COLUMNS[side])
    return (S[:, 7] <= SAFE_LOAD[side]) & (S[:, 0] <= (c.get("lost") or 10 ** 9) - HOLD_MARGIN)


def motion(base: list, swing_row: int, scale: float, tilt: float, yaw: float) -> np.ndarray:
    """The base motion's rows (17 waist and arm targets per control step) with its swing (from swing_row on) stretched by
    1 / scale, the waist pitched by `tilt` and turned by `yaw` (rad) from the wind-up on (ramped over the rows before
    the swing)."""
    B = np.asarray(base, float)
    wind, sw = B[:swing_row], B[swing_row:]
    n = int(round(len(sw) / scale))
    t = np.linspace(0.0, len(sw) - 1, n)
    sw = np.array([np.interp(t, np.arange(len(sw)), sw[:, j]) for j in range(B.shape[1])]).T
    Q = np.vstack([wind, sw])
    ramp = np.r_[np.linspace(0.0, 1.0, len(wind)), np.ones(len(sw))]
    Q[:, 2] += tilt * ramp
    Q[:, 0] += yaw * ramp
    return Q


_STACKED: dict = {}
_COLUMNS: dict = {}


def stacked(T: dict) -> tuple[np.ndarray, np.ndarray]:
    """Table T's safe releases (safe) as one array of rows, cell by cell, and each row's cell (cached per table)."""
    got = _STACKED.get(id(T))
    if got is None or got[0] is not T:
        rows = [np.asarray(c["samples"], float).reshape(-1, COLUMNS[T["side"]])[safe(c, T["side"])] for c in T["cells"]]
        got = _STACKED[id(T)] = (T, np.vstack(rows), np.repeat(np.arange(len(rows)), [len(r) for r in rows]))
    return got[1], got[2]


def _columns(T: dict) -> tuple:
    """stacked(T)'s speed, elevation and azimuth columns (contiguous) and choose's soonness term (cached per table:
    choose's err from strided columns was 5 ms)."""
    got = _COLUMNS.get(id(T))
    if got is None or got[0] is not T:
        S = stacked(T)[0]
        got = _COLUMNS[id(T)] = (T, *(np.ascontiguousarray(S[:, i]) for i in (1, 2, 3)),
                                 SOON_W[T["side"]] * S[:, 0] * 0.001)
    return got[1:]


def choose(speed: float, elevation: float, azimuth: float, T: dict) -> dict:
    """Table T's cell and physics step whose release is nearest to (speed, elevation, azimuth: deg from the robot's
    facing), and soonest (SOON_W), of the safe ones (safe): {scale, tilt, yaw, n (physics steps from the motion's
    first row), speed, elevation, azimuth, at (the release point: forward, left of the pelvis, height), spin (rad/s:
    forward, left, up)}."""
    S, cell = stacked(T)
    sp, el, az, soon = _columns(T)
    err = ((sp - speed) / SPEED_W) ** 2 + ((el - elevation) / ELEV_W) ** 2 + ((az - azimuth) / AZ_W) ** 2 + soon
    j = int(np.argmin(err))                       # (the first cell's first of the nearest: as cell by cell)
    c, s = T["cells"][cell[j]], S[j]
    return {"scale": c["scale"], "tilt": c["tilt"], "yaw": c["yaw"], "n": int(s[0]), "speed": float(s[1]),
            "elevation": float(s[2]), "azimuth": float(s[3]), "at": [float(x) for x in s[4:7]],
            "spin": [float(x) for x in s[8:11]]}


def plan(speed: float, elevation: float, azimuth: float, facing: float, k: int, arb, now, T: dict):
    """Table T's throw by a robot facing `facing` (rad) with its targets `now`, asked at control step k: (a plan for
    Players.lower: standing (no walking command) STILL steps, then the rows led in from `now` over the table's
    lead_s, as calibrated, its held legs back LEGS_BACK after the release ("back"); the release in physics steps after
    the rows' start; the chosen cell), or (None, why) if no calibrated release is near enough (TOLERANCE: turn first,
    or another speed)."""
    rel = (azimuth - math.degrees(facing) + 180.0) % 360.0 - 180.0
    c = choose(speed, elevation, rel, T)
    miss = (abs(c["speed"] - speed), abs(c["elevation"] - elevation), abs(c["azimuth"] - rel))
    if any(m > tol for m, tol in zip(miss, TOLERANCE)):
        return None, (f"no calibrated release within {TOLERANCE}: the nearest is {c['speed']:.2f} m/s, "
                      f"{c['elevation']:.1f} deg, {c['azimuth']:.1f} deg from the facing ({rel:.1f} asked): "
                      "turn towards the target first, or ask another speed")
    Q, lead = lead_in(arb, now, motion(T["base"], T["swing_row"], c["scale"], c["tilt"], c["yaw"]), T["lead_s"])
    n = lead * SUB + c["n"]
    out = {"goal": None, "face": None, "wait": False, "rows": Q, "k0": k + STILL, "legs": T.get("legs"),
           "back": k + STILL + -(-n // SUB) + LEGS_BACK}
    return (out, n, c), None


def commands(team, i, plan: dict) -> list[dict]:
    """A throw's plan (plan) as robot i's low-level commands: its walk_plan; or (its table's legs "hold") a plan of
    every group, the legs held where they stand, and their release at plan["back"] (or after its rows)."""
    low = team.lower(i, plan)
    return [low] if low["type"] == "walk_plan" else [low, team.release_legs(low, plan.get("back"))]


def release_point(c: dict, xy, facing: float) -> tuple[float, float, float]:
    """The world release point of cell c's release for a robot at xy facing `facing`."""
    fx, fy, fz = c["at"]
    return (xy[0] + fx * math.cos(facing) - fy * math.sin(facing), xy[1] + fx * math.sin(facing) + fy *
            math.cos(facing), fz)


def _crossings(xy, facing: float, table: dict) -> dict:
    """Every safe calibrated release of the table thrown by a robot at xy facing `facing`: its crossing of the
    zone's plane (y, z; a ball landing first: z -1), with drag and the release's spin's lift (ball.aero, vectorised
    steps of 2 ms)."""
    rows, ref = [], []
    for ci, c in enumerate(table["cells"]):
        S = np.asarray(c["samples"], float)
        for si in np.flatnonzero(safe(c, table["side"])):
            rows.append(S[si])
            ref.append((ci, int(si)))
    S = np.asarray(rows)
    cf, sf = math.cos(facing), math.sin(facing)
    p = np.c_[xy[0] + S[:, 4] * cf - S[:, 5] * sf, xy[1] + S[:, 4] * sf + S[:, 5] * cf, S[:, 6]]
    e, a = np.radians(S[:, 2]), np.radians(S[:, 3]) + facing
    v = S[:, 1:2] * np.c_[np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]
    w = np.c_[S[:, 8] * cf - S[:, 9] * sf, S[:, 8] * sf + S[:, 9] * cf, S[:, 10]]
    out = np.full((len(S), 2), np.nan)
    live = np.ones(len(S), bool)
    h, k = 0.002, BL.K_DRAG / BL.MASS
    for _ in range(1500):
        sp = np.linalg.norm(v, axis=1, keepdims=True)
        wm = np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
        s = BL.RADIUS * wm / np.maximum(sp, 1e-9)
        lift = BL.K_LIFT / BL.MASS * BL.c_lift(s) * sp / wm * np.cross(w, v)
        p1 = p + h * v
        cross = live & (p1[:, 0] <= F.ZONE_X) & (p[:, 0] > F.ZONE_X)
        f = ((p[:, 0] - F.ZONE_X) / np.maximum(p[:, 0] - p1[:, 0], 1e-12))[:, None]
        out[cross] = (p + f * (p1 - p))[cross][:, 1:3]
        landed = live & ~cross & (p1[:, 2] < BL.RADIUS)
        out[landed] = [0.0, -1.0]
        live &= ~(cross | landed)
        if not live.any():
            break
        p, v, w = p1, v + h * (np.array([0.0, 0.0, -9.81]) - k * sp * v + lift), w * (1.0 - h / BL.SPIN_TAU)
    return {"ref": ref, "speed": S[:, 1], "cross": out}


_CROSS: dict = {}
CROSS_NEAR = (0.01, 0.002)                        # m, rad: a pitcher this near a pose already flown reuses its crossings


def crossings_at(pitcher_xy, facing: float, T: dict | None = None) -> dict:
    """The pitcher's table's releases' crossings (_crossings) for a pitcher at pitcher_xy facing `facing` (T: its
    table, hand(); the platform's by default): those of a pose within CROSS_NEAR already flown (2 s of flights: World
    placing puts the pitcher at its settled pose each pitch; scripted.Team flies it before the match), else flown
    now."""
    T = T or TABLES["hand"]
    for (x, y, f, t), X in _CROSS.items():
        if t == id(T) and max(abs(x - pitcher_xy[0]), abs(y - pitcher_xy[1])) <= CROSS_NEAR[0] and \
                abs(f - facing) <= CROSS_NEAR[1]:
            return X
    key = (float(pitcher_xy[0]), float(pitcher_xy[1]), float(facing), id(T))
    X = _CROSS[key] = _crossings(pitcher_xy, facing, T)
    return X


def aim_pitch(speed: float, target, pitcher_xy, facing: float, band: float = 0.5, T: dict | None = None):
    """The calibrated hand throw nearest `target` (y, z at the zone's plane) among those within `band` of `speed`
    that reach the plane in the air, thrown by a pitcher at pitcher_xy facing `facing` (each release's flight:
    _crossings, cached by pose): (elevation, azimuth (rad), cell, miss (m)): a request plan() makes exactly. A speed
    no such release has within `band` (faster than the table's: levels 3-4 ask 10.5 m/s) takes the band about the
    nearest speed one has (before: the first release of all, or one landing before the plate, each pitch alike).
    T: the pitcher's table (hand(); the platform's by default)."""
    T = T or TABLES["hand"]
    X = crossings_at(pitcher_xy, facing, T)
    d = np.hypot(X["cross"][:, 0] - target[0], X["cross"][:, 1] - target[1])
    air = np.isfinite(d) & (X["cross"][:, 1] > -1.0)            # (a ball landing first: z -1)
    gap = np.abs(X["speed"] - speed)
    if air.any() and not (air & (gap <= band)).any():
        speed = float(X["speed"][air][np.argmin(gap[air])])
    d[~air | (np.abs(X["speed"] - speed) > band)] = np.inf
    j = int(np.argmin(d))
    ci, si = X["ref"][j]
    c, s = T["cells"][ci], T["cells"][ci]["samples"][si]
    cell = {"scale": c["scale"], "tilt": c["tilt"], "yaw": c["yaw"], "n": int(s[0]), "speed": float(s[1]),
            "elevation": float(s[2]), "azimuth": float(s[3]), "at": [float(x) for x in s[4:7]]}
    return cell["elevation"], math.radians(cell["azimuth"]) + facing, cell, float(d[j])


def _flight(speed, el, az, p):
    """The flight to the zone's plane from p: (t, position, velocity); a ball that lands first: its landing."""
    e = math.radians(el)
    v = speed * np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])
    hit = BL.fly_to_x(p, v, x_stop=F.ZONE_X)
    return hit if hit is not None else (0.0, np.array([F.ZONE_X, 0.0, -1.0]), v)


# ------------------------------------------------------------------ the quick throw (after fielding, open control)
QUICK_PATH = simplify.table(os.path.join(HERE, "throws_quick.json"))
AIR_Z, HOP_Z, REACH_Y = (0.45, 1.4), (0.15, 1.2), 0.6   # m: a standing receiver's pocket heights for a throw in the air
                                                 # and on the hop (a low reach), its reach across (fielding.py)
QUICK_LEAD_S = 0.3                               # s: the arms led from where they are to the motion's start (none
                                                 # if within SET_TOL of it)
QUICK_SHARE = 0.75                               # a release the calibration's stances held safely at least this often
MAX_ROWS = R.B.decl["lowlevel"]["max_rows"]      # a command's rows at most
AIM_MAX = 0.35                                   # rad: the waist turned at most this to aim (farther: turn first)
TRACK, TRACK_EVERY = True, max(1, int(round(0.05 / DT)))   # the aim kept on after the drive's start to the release
                                                 # (QuickThrow.step), every this many control steps: on the runner,
                                                 # the catcher's throws to second through the receiver's reach 8 / 40
                                                 # without, 37 / 40 with (screen/quickthrow.py; the walker turns the
                                                 # body on after the aim, a thrower still turning at the command)
FLY_H, FLY_T = 0.01, 3.0                         # s: the selection's flights' step (second order, the hop at its
                                                 # instant) and their longest
DRAWS = np.random.default_rng(0).standard_normal((64, 4))   # the selection's own draws: the release's timing, the
                                                 # stances' spread in elevation, heading and speed


def load_quick() -> dict | None:
    if not os.path.exists(QUICK_PATH):
        return None
    with open(QUICK_PATH) as f:
        return json.load(f)


QUICK = load_quick()                             # throws_quick.json: "base" (the motion), "releases" per legs, "hop"
HOP_FIT = np.asarray((QUICK or {}).get("hop", {}).get("coef", [[0.633755, 0.056588, 15.338161], [0.224527, -0.335414,
                     1.517125], [0.008609, 0.00061, 0.411581], [0.968231, -0.16139, 7.007283]]), float)
#   the turf's hop, (vh, vz, spin about the throw's left axis, 1) -> (vh', vz', spin'): the world's bounces fitted at the
#   quick throw's speeds, elevations and spins (calibrate.py hop: 45 flights at 8-11 m/s, 10-48 deg; the medians vz' =
#   -0.38 vz, vh' = 0.56 vh: scene.BOUNCE, natural turf)


class InvDyn:
    """The waist's and the arms' inverse dynamics along rows on the planner's model (robots.arm_model_xml: the pelvis
    fixed upright, the glove on), the held ball a point mass at its hold point: a throw's feed-forward under open
    control (the throw study's ff.py)."""

    def __init__(self, hold: str = "glove"):
        import xml.etree.ElementTree as ET
        import mujoco
        from hands import hold_point
        root = ET.fromstring(R.arm_model_xml(R.PITCHER))
        link = "left_wrist_yaw_link" if hold == "glove" else "right_wrist_yaw_link"
        body = next(b for b in root.iter("body") if b.get("name") == link)
        inertia = 0.4 * BL.MASS * BL.RADIUS ** 2
        ET.SubElement(body, "body", name="ff_ball", pos=" ".join(f"{x:.5f}" for x in hold_point(hold))).append(
            ET.fromstring(f'<inertial pos="0 0 0" mass="{BL.MASS}" diaginertia="{inertia} {inertia} {inertia}"/>'))
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mujoco.MjData(self.m)
        names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(self.m.njnt)]
        self.qa = np.array([self.m.jnt_qposadr[names.index(n)] for n in R.JOINTS[12:29]])
        self.da = np.array([self.m.jnt_dofadr[names.index(n)] for n in R.JOINTS[12:29]])

    def __call__(self, Q, q_now, speed, gain: float, grav_gain: float):
        """Rows Q (n x 17, from the next control step; q_now the targets now): their velocities (central differences,
        within the speed limits) and torques (gravity's x grav_gain, the rest of the inverse dynamics x gain)."""
        P = np.vstack([np.asarray(q_now, float)[None], Q])
        V = np.gradient(P, DT, axis=0)
        A = np.gradient(V, DT, axis=0)
        V = np.clip(V, -speed, speed)
        tau = np.empty_like(np.asarray(Q, float))
        d = self.d
        for k in range(len(Q)):
            d.qpos[self.qa], d.qvel[self.da] = P[k + 1], V[k + 1]
            d.qacc[:] = 0.0
            d.qacc[self.da] = A[k + 1]
            self.mj.mj_inverse(self.m, d)
            full = d.qfrc_inverse[self.da].copy()
            d.qvel[self.da] = 0.0
            d.qacc[:] = 0.0
            self.mj.mj_inverse(self.m, d)
            grav = d.qfrc_inverse[self.da]
            tau[k] = grav_gain * grav + gain * (full - grav)
        return V[1:], tau


_INV: dict = {}


def quick_command(arb, now, yaw: float = 0.0) -> tuple[dict, int]:
    """The quick throw's joints command (17 waist and arm rows from the next control step, their velocities and
    feed-forward torques (InvDyn), the gains (the arbiter's open-control gains x the motion's multipliers, within the
    caps)) for a robot on the open-control arbiter `arb` with its upper targets `now`: led in from `now` (QUICK_LEAD_S)
    to the base motion, the waist turned by `yaw` (rad, ramped in up to the drive); and the rows before the motion's
    first (the release's and the aim's offsets)."""
    Q0 = QUICK["base"]
    B = np.asarray(Q0, float)
    now = np.asarray(now, float)
    lead_s = None if np.abs(now - B[0]).max() > SET_TOL else DT
    Q, lead = lead_in(arb, now, B, QUICK_LEAD_S if lead_s is None else lead_s)
    C = Q[1:].copy()                                     # from the next control step
    k_drive = lead - 1 + QUICK["drive_k"]
    C[:, 0] += yaw * np.clip(np.arange(1, len(C) + 1) / max(k_drive, 1), 0.0, 1.0)
    C = np.clip(C, arb.lo[12:], arb.hi[12:])[:MAX_ROWS]
    inv = _INV.get("glove") or _INV.setdefault("glove", InvDyn("glove"))
    qd, tau = inv(C, now, arb.speed[12:], QUICK["ff_dyn"], QUICK["ff_grav"])
    g = QUICK["gains"]
    mult = np.r_[[g[1]] * 3, [g[2]] * 14]
    kp = np.minimum(arb.servo_kp[12:] * mult, R.HOLD_KP[12:])      # calibrated on the servo gains (the open-control
    kd = np.minimum(arb.servo_kd[12:] * mult, R.HOLD_KD[12:])      # default up to main 5bbcf1178)
    cmd = {"type": "joints", "q": C.tolist(), "qd": qd.tolist(),
           "tau": np.clip(tau, -arb.tau_max[12:], arb.tau_max[12:]).tolist(), "kp": kp.tolist(), "kd": kd.tolist()}
    return cmd, lead - 1


def _step(p, v, w, hops, h: float):
    """One step h of flights (3 x n arrays: positions, velocities, spins; hops per flight) under gravity, drag and
    lift, a ball meeting the turf hopping (HOP_FIT, at the instant within the step it lands): the new state."""
    sp = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    wm = np.maximum(np.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2), 1e-9)
    s = BL.RADIUS * wm / np.maximum(sp, 1e-9)
    k = BL.K_LIFT / BL.MASS * np.where(s < 0.1, 1.5 * s, 0.09 + 0.6 * s) * sp / wm
    kd = BL.K_DRAG / BL.MASS * sp
    a = np.array([k * (w[1] * v[2] - w[2] * v[1]) - kd * v[0], k * (w[2] * v[0] - w[0] * v[2]) - kd * v[1],
                  k * (w[0] * v[1] - w[1] * v[0]) - kd * v[2] - 9.81])
    p1, v1 = p + h * v + 0.5 * h * h * a, v + h * a
    hit = (p1[2] < BL.RADIUS) & (v1[2] < 0.0) & (hops < 2)
    if hit.any():                                        # the landing's instant f h into the step: hop, fly on
        f = np.clip((p[2, hit] - BL.RADIUS) / np.maximum(p[2, hit] - p1[2, hit], 1e-12), 0.0, 1.0)
        q = p[:, hit] + f * h * v[:, hit] + 0.5 * (f * h) ** 2 * a[:, hit]
        u = v[:, hit] + f * h * a[:, hit]
        vh = np.maximum(np.hypot(u[0], u[1]), 1e-9)
        lx, ly = -u[1] / vh, u[0] / vh                   # the throw's left axis
        X = np.c_[vh, u[2], w[0, hit] * lx + w[1, hit] * ly, np.ones(len(vh))] @ HOP_FIT
        out_h = np.maximum(X[:, 0], 0.0)
        u = np.array([u[0] / vh * out_h, u[1] / vh * out_h, np.maximum(X[:, 1], 0.0)])
        w[:, hit] = np.array([X[:, 2] * lx, X[:, 2] * ly, np.zeros(len(vh))])
        r = (1.0 - f) * h
        p1[:, hit] = q + r * u + 0.5 * r * r * np.array([[0.0], [0.0], [-9.81]])
        p1[2, hit] = np.maximum(p1[2, hit], BL.RADIUS)
        v1[:, hit] = u + r * np.array([[0.0], [0.0], [-9.81]])
        hops[hit] += 1
    return p1, v1, w, hops


def _flights(p, v, w, h: float = FLY_H, t_max: float = FLY_T) -> np.ndarray:
    """Flights (_step) from p with velocity v and spin w (n x 3): their states every h, n x steps x (t, x, y, z, hops),
    nan from the second hop or t_max on."""
    p, v, w = (np.array(a, float).T.copy() for a in (p, v, w))
    n, steps = p.shape[1], int(round(t_max / h)) + 1
    out = np.full((steps, 5, n), np.nan)
    hops = np.zeros(n)
    for k in range(steps):
        out[k, 0], out[k, 1:4], out[k, 4] = k * h, p, hops
        p, v, w, hops = _step(p, v, w, hops, h)
        if (hops > 1).all():
            break
    out[:, 1:][np.broadcast_to(out[:, 4:5] > 1, out[:, 1:].shape)] = np.nan
    return out.transpose(2, 0, 1)


def _fly_to(p, v, w, D: float, h: float = FLY_H, t_max: float = FLY_T) -> np.ndarray:
    """Where flights (_step) from p with velocity v and spin w (n x 3) first reach the plane x = D: rows (t, y, z,
    hops), nan if never (or after a second hop)."""
    p, v, w = (np.array(a, float).T.copy() for a in (p, v, w))
    n = p.shape[1]
    out = np.full((n, 4), np.nan)
    hops, live = np.zeros(n), np.ones(n, bool)
    for k in range(int(round(t_max / h))):
        p1, v1, w, hops1 = _step(p, v, w, hops.copy(), h)
        c = live & (p[0] < D) & (p1[0] >= D) & (hops1 < 2)
        if c.any():
            f = (D - p[0, c]) / (p1[0, c] - p[0, c])
            out[c] = np.c_[(k + f) * h, p[1, c] + f * (p1[1, c] - p[1, c]), p[2, c] + f * (p1[2, c] - p[2, c]),
                           hops1[c]]
            live &= ~c
        live &= hops1 < 2
        if not live.any():
            break
        p, v, hops = p1, v1, hops1
    return out


def _cross(F: np.ndarray, D) -> np.ndarray:
    """Where flights F (_flights) first reach x = D (one per flight, or one for all): rows (t, y, z, hops), nan if
    never."""
    D = np.broadcast_to(np.asarray(D, float), (len(F),))
    X = F[:, :, 1]
    k = np.argmax(X >= D[:, None], axis=1)
    r = np.arange(len(F))
    ok = (X[r, k] >= D) & (k > 0)
    a, b = F[r, np.maximum(k - 1, 0)], F[r, k]
    f = ((D - a[:, 1]) / np.where(ok, b[:, 1] - a[:, 1], 1.0))[:, None]
    c = a + f * (b - a)
    out = np.c_[c[:, 0], c[:, 2], c[:, 3], b[:, 4]]
    out[~ok] = np.nan
    return out


def _caught(c: np.ndarray, low: float = HOP_Z[0], band: tuple = AIR_Z) -> np.ndarray:
    """Which crossings (_cross rows) a standing receiver takes: within REACH_Y across, `band` high in the air (AIR_Z by
    default), from `low` (default HOP_Z's: a low reach) to HOP_Z's top on the hop."""
    air, hop = c[:, 3] == 0, c[:, 3] == 1
    z, y = c[:, 2], np.abs(c[:, 1])
    return (y <= REACH_Y) & (air & (z >= band[0]) & (z <= band[1]) | hop & (z >= low) & (z <= HOP_Z[1]))


_TABLES: dict = {}


def _releases(legs: str) -> dict:
    """The quick throw's calibrated releases on `legs` (QUICK "releases": per physics step from the motion's row 0, the
    stances' median), those the stances held safely at least QUICK_SHARE of the time, as arrays, with each one's
    flight from its release point along its own heading ("flight": _flights; cached per table)."""
    got = _TABLES.get(legs)
    if got is not None and got[0] is QUICK:
        return got[1]
    T = QUICK["releases"][legs]
    ok = np.asarray(T["share"], float) >= QUICK_SHARE
    T = {k: np.asarray(v, float)[ok] for k, v in T.items() if k not in ("stances", "turn")}
    n = len(T["n"])
    el, az = np.radians(T["el"]), np.radians(T["az"])
    c, s = np.cos(az), np.sin(az)
    w = np.c_[c * T["spin"][:, 0] + s * T["spin"][:, 1], -s * T["spin"][:, 0] + c * T["spin"][:, 1], T["spin"][:, 2]]
    T["flight"] = _flights(np.c_[np.zeros((n, 2)), T["z"]], T["speed"][:, None] * np.c_[np.cos(el), np.zeros(n),
                                                                                          np.sin(el)], w)
    _TABLES[legs] = (QUICK, T)
    return T


def _states(T: dict, idx, rot):
    """Release states of T's rows idx (fractional: interpolated), the robot's frame turned by `rot` (rad) into the
    throw's: positions, velocities, spins (n x 3), and the speeds, elevations, headings (rad)."""
    j = np.clip(np.floor(idx).astype(int), 0, len(T["n"]) - 2)
    f = np.clip(idx - j, 0.0, 1.0)

    def mix(key):
        A = T[key]
        return (1 - f) * A[j] + f * A[j + 1] if A.ndim == 1 else (1 - f)[:, None] * A[j] + f[:, None] * A[j + 1]
    c, s = np.cos(rot), np.sin(rot)
    x, y, spin = mix("x"), mix("y"), mix("spin")
    p = np.c_[c * x - s * y, s * x + c * y, mix("z")]
    w = np.c_[c * spin[:, 0] - s * spin[:, 1], s * spin[:, 0] + c * spin[:, 1], spin[:, 2]]
    return p, w, mix("speed"), np.radians(mix("el")), np.radians(mix("az")) + rot


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class QuickThrow:
    """A quick throw on its way (quick_throw). step(k, heading) each control step from its command on (the robot's
    heading from its IMU) gives what to send then: the throw itself at control step k (`first`: the rows, the gains,
    the feed-forward, the release), at `aim_k` the closed-loop aim (the rows from there re-sent with the waist's yaw
    corrected by the turn the walker made since the command: correct), and with `track` every TRACK_EVERY steps on to
    the release the yaw corrected again by the body's turn since the aim beyond the calibration's own (its "turn"
    profile); else None. The release at `release_k`; `meet`, the predicted crossing of the receiver's plane (x, y, z
    world, t s after the command's next step starts, hops 0/1); `p`, the share of the selection's draws caught."""

    def __init__(self, entity, cmd, k: int, lead: int, n: int, heading: float, meet, p, cell, turn=None,
                 track: bool = False, release=None):
        self.entity, self.k, self.heading0, self.meet, self.p, self.cell = entity, k, heading, meet, p, cell
        self.release = release                          # the release planned: (position, velocity, spin) world
        self.cmd = {"entity": entity, **cmd, "open": round((lead * SUB + n) * 0.001, 3)}
        self.aim_k = k + lead + QUICK["drive_k"]
        self.release_k = k + 1 + (lead * SUB + n) // SUB
        self.turn, self.track = turn, track and turn is not None
        self.aimed = None                               # (heading at the aim, its correction)

    @property
    def first(self) -> dict:
        return self.cmd

    def step(self, k: int, heading: float) -> dict | None:
        """What to send at control step k (class docstring), or None."""
        if k == self.k:
            return self.cmd
        if k == self.aim_k:
            return self.correct(k, heading)
        if self.track and self.aimed is not None and self.aim_k < k < self.release_k and \
                (k - self.aim_k) % TRACK_EVERY == 0:
            j = min(k - self.aim_k, len(self.turn) - 1)
            extra = _wrap(heading - self.aimed[0]) - math.radians(self.turn[j])
            return self._rows(k, self.aimed[1] + extra)
        return None

    def correct(self, k: int, heading: float) -> dict:
        """The rows from control step k on re-sent with the waist's yaw corrected by the robot's turn since the command
        (its heading now, from its IMU), without a release (the first's stands)."""
        dpsi = _wrap(heading - self.heading0)
        self.aimed = (heading, dpsi)
        return self._rows(k, dpsi)

    def _rows(self, k: int, dpsi: float) -> dict:
        j = max(0, k - self.k)
        Q = np.asarray(self.cmd["q"], float)[j:].copy()
        Q[:, 0] -= dpsi
        return {"type": "joints", "entity": self.entity, "q": Q.tolist(), "qd": self.cmd["qd"][j:],
                "tau": self.cmd["tau"][j:], "kp": self.cmd["kp"], "kd": self.cmd["kd"]}


def quick_throw(team, i: int, entity: str, to, k: int, legs: str | None = None, track: bool | None = None,
                low: float = HOP_Z[0], air: tuple = AIR_Z):
    """The quick throw (a glove quick sling, the throw study's best after fielding: throws_quick.json) by robot i of
    `team` (its ball in its glove, standing on its walker under open control) at control step k to a receiver standing
    at `to` (x, y: its pocket over there, AIR_Z / HOP_Z high): of the calibrated releases (_releases, on its legs:
    "runner" or "falcon", default from its control), each aimed by the waist (its median flight's miss across taken
    out, at most AIM_MAX), the ones whose median flight a receiver takes (in the air or on one hop: _caught) nearest the
    middle of its window, flown for the selection's draws (DRAWS: D9's timing scatter, the calibration stances'
    spread); the one caught most often, then the soonest there (QuickThrow.release: its release as planned). Returns
    (QuickThrow, None), or (None, why): no calibration, not under open control, the receiver too far off its facing
    (turn first), or out of reach. track:
    the aim kept on to the release (QuickThrow; default TRACK). low: the receiver's lowest pocket on a hop (HOP_Z's
    by default, a low reach; a receiver that stays standing: fielding.POCKET_STAND's 0.45). air: the pocket's heights
    a throw in the air is chosen for (AIR_Z by default; a narrower band: where the receiver catches best), AIR_Z's
    if no release reaches that band."""
    if QUICK is None or "releases" not in QUICK:
        return None, "no quick-throw calibration (throws_quick.json)"
    arb = team.arbs[i]
    if not hasattr(arb, "open_kp"):
        return None, "the quick throw is an open-control joints command"
    legs = legs or ("runner" if team.control[i][1] is not None else "falcon")
    T = _releases(legs)
    if not len(T["n"]):
        return None, f"no safe release calibrated on {legs}"
    xy, facing = np.asarray(team.pos(i), float), float(team.heading(i))
    to = np.asarray(to, float)[:2]
    bearing, D = math.atan2(to[1] - xy[1], to[0] - xy[0]), float(np.linalg.norm(to - xy))
    az0 = np.radians(T["az"])
    yaw = (bearing - facing - az0 + math.pi) % (2 * math.pi) - math.pi
    rows = np.arange(len(T["n"]))
    for _ in range(3):                                   # the aim: the median flight's miss across taken out
        rot = facing + yaw - bearing
        px, py = np.cos(rot) * T["x"] - np.sin(rot) * T["y"], np.sin(rot) * T["x"] + np.cos(rot) * T["y"]
        phi = rot + az0                                  # the flight's heading in the throw's frame
        own = np.maximum(D - px, 0.1) / np.maximum(np.cos(phi), 0.2)
        c = _cross(T["flight"], own)                     # in its own frame at that range
        yaw = yaw - (np.arctan2(py + np.nan_to_num(c[:, 1]) * np.cos(phi), D - px) + phi)
    c = _cross(T["flight"], own)
    good = (np.abs(yaw) <= AIM_MAX) & ~np.isnan(c[:, 0])
    if not good.any():
        return None, (f"no release reaches {D:.1f} m within the waist's aim ({AIM_MAX} rad): turn towards the "
                      f"receiver ({math.degrees((bearing - facing + math.pi) % (2 * math.pi) - math.pi):.0f} deg "
                      "off the facing)")
    top = []
    for band in dict.fromkeys((tuple(air), AIR_Z)):    # the band asked for, else the whole air window
        mid = np.where(c[:, 3] == 0, sum(band) / 2, (low + HOP_Z[1]) / 2)
        rank = np.where(good & _caught(np.c_[c[:, :1], np.zeros(len(c)), c[:, 2:]], low, band),
                        np.abs(c[:, 2] - mid), np.inf)
        top = [int(j) for j in np.argsort(rank)[:6] if np.isfinite(rank[j])]
        if top:
            break
    if not top:
        return None, f"no release a receiver {D:.1f} m away takes (in the air or on one hop)"
    m = len(DRAWS)
    J = np.repeat(top, m)
    spacing = np.gradient(T["n"]) if len(T["n"]) > 1 else np.ones(1)
    idx = np.clip(J + np.tile(DRAWS[:, 0], len(top)) * hands.SIGMA_T / 0.001 / np.maximum(spacing[J], 1.0), 0,
                  len(rows) - 1)
    rot = facing + yaw[J] - bearing
    p, w, sp, el, az = _states(T, idx, rot)
    E = np.tile(DRAWS, (len(top), 1))
    el, az = el + np.radians(T["sig_el"][J]) * E[:, 1], az + np.radians(T["sig_az"][J]) * E[:, 2]
    sp = sp * (1.0 + T["sig_v"][J] * E[:, 3])
    v = sp[:, None] * np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    share = _caught(_fly_to(p, v, w, D), low, band).reshape(len(top), m).mean(axis=1)
    arrive = T["n"][top] * 0.001 + c[top, 0]
    b = max(range(len(top)), key=lambda q: (round(float(share[q]) / 0.02), -arrive[q]))
    j = top[b]
    cmd, lead = quick_command(arb, arb.target()[12:29], float(yaw[j]))
    cb, sb = math.cos(bearing), math.sin(bearing)
    meet = (float(xy[0] + D * cb), float(xy[1] + D * sb), float(c[j, 2]),
            round(float((lead * SUB + T["n"][j]) * 0.001 + c[j, 0]), 3), int(c[j, 3]))
    p1, w1, sp1, el1, az1 = _states(T, np.array([float(j)]), facing + float(yaw[j]) - bearing)   # the bearing's
    v1 = sp1[0] * np.array([math.cos(el1[0]) * math.cos(az1[0]), math.cos(el1[0]) * math.sin(az1[0]),   # frame
                            math.sin(el1[0])])
    turn = lambda a: np.array([cb * a[0] - sb * a[1], sb * a[0] + cb * a[1], a[2]])   # noqa: E731
    release = (turn(p1[0]) + np.r_[xy, 0.0], turn(v1), turn(w1[0]))
    return QuickThrow(entity, cmd, k, lead, int(T["n"][j]), facing, meet, float(share[b]),
                      {"legs": legs, "n": int(T["n"][j]), "yaw": round(float(yaw[j]), 4),
                       "speed": float(T["speed"][j]), "elevation": float(T["el"][j]), "D": round(D, 3)},
                      QUICK["releases"][legs].get("turn"), TRACK if track is None else track, release), None
