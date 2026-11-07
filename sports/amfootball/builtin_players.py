"""The built-in players of tackle football (amfootball, 8 v 8): the reference players (the task's oracle) and the check's simple players.

They play from what a seat gets (the observation: own robots' state, the referee's information, the head-camera
images; /spec) and import no simulator. The decisions are the playbook's level 3 (af_playbook.py); what differs is how a
player sees the field and how its decisions reach the robots:

  Reference          camera-only perception (the opponents by jersey colour, the ball by its brown, projected with
                     the camera geometry of /spec and the robot's own pose), the skill layer's commands (Athlete)
  TruthReference     the same decisions on the true state (view["state"]["truth"], added by the screening hooks'
                     augment_view: the opponent calibration's truth variant), the skill layer's commands
  JointReference     the Engineer track's reference (the low tasks' oracle): Reference's perception and decisions
                     executed at the joint level in this process: the platform's learned walking and get-up skills
                     (skill_walk.py over skills.py and rl/skills, next to this module: [modes.low] oracle_files) turn
                     each robot's walk into joint rows every control step; a pull is the walking rows with the arms at
                     the reach pose; a throw turns the robot toward its aim, then swings the right arm (THROW_SWING)
                     and releases the ball where the robot simulator of the seat's toolkit (robot_sim, run from the
                     robot's own state) says it lands nearest the aim (rc-12: JointMixin.AIM_RELEASE); a fallen robot
                     gets up with the learned get-up
  JointTruthReference  JointReference on the true state (the calibration's truth variant at the joint level)
  Stand, Random      the generic tests' simple players
"""
from __future__ import annotations

import base64
import io
import math
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import importlib  # noqa: E402

FC = importlib.import_module("afconst")      # the rule constants and the playbook: the platform's own decision code, next
PB = importlib.import_module("af_playbook")  # to this module (the task's solution/: [modes.low] oracle_files)

HEAD_HOLD = (0.0, 0.30)
CONTROL_DT_S = 0.02                 # the control step (afconst.CONTROL_DT)
# the joint-level throw (B9: tests/test_amfootball.py test_b9 measures it): a wind-up of wind_s with the right arm
# back, then the forward swing; the robot turns so that its heading is its aim + THROW_AZ. rc-12 (FFCATCH 11-04): the
# swing's shoulder target, its waist twist, its start and the release step from the robot simulator (JointMixin
# AIM_RELEASE; controlled trials, standing receiver 1.5-2.5 m, n = 108: landing 0.08 m from the aim median, caught 68 %,
# the shoulder-angle release before it 0.75 m, 5 %); without a simulator the release at the shoulder angle Q_REL_*
# (3-4.5 m/s at 20-50 deg, about 21 deg to the right of the trunk's heading; 11-03 probe: landing 0.67 m from the aim)
# rc-13: the held ball lies on the forearm's inner side (football.HOLD_POS) and collides with its thrower, so the swing
# keeps the upper arm untwisted (elbow pitch 0, was 1.17 back / -0.97 forward: the twist swung the ball sideways off the
# forearm, a fumble at the swing's start, 221 N) and the elbow slightly open (yaw -0.4): grip at most ~50 N through the
# swing, and a release 0.08-0.16 s into it lets the ball leave without the forearm running into it (5.1-5.75 m/s at -4
# to 60 deg; other twists and bends: the forearm hits the released ball in most of the window). The arm goes from the
# carry to the wind-up over WIND_RAMP_S (a step of the targets whips the ball out)
THROW_SWING = dict(back={"right_shoulder_pitch_joint": 1.02, "right_shoulder_roll_joint": 1.45,
                         "right_elbow_pitch_joint": float(os.environ.get("FF_TWIST", "0.0")),
                         "right_elbow_yaw_joint": float(os.environ.get("FF_BEND", "-0.4")), "waist_yaw_joint": 0.0},
                   fwd={"right_shoulder_pitch_joint": -2.45, "right_shoulder_roll_joint": 0.81,
                        "right_elbow_pitch_joint": float(os.environ.get("FF_TWIST", "0.0")),
                        "right_elbow_yaw_joint": float(os.environ.get("FF_BEND", "-0.4")), "waist_yaw_joint": 0.24},
                   elbow_delay_s=0.06, wind_s=0.6, max_s=0.3)
WIND_RAMP_S = 0.3
THROW_AZ = math.radians(21.0)       # the trunk heading wanted = the aim + THROW_AZ (11-03 probe, 5v5: the old swing
                                    # sent the ball 17-28 deg right of the trunk); rc-13's swing turns the trunk left in
                                    # the wind-up and 21 deg still serves best (standing receiver 1.5-2.5 m, rc-13 holds:
                                    # caught 39/48, landing 0.10 m from the aim median; -18 deg: 10/24)
REST_LEFT_ARM = {"left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": -1.3, "left_elbow_pitch_joint": 0.0,
                 "left_elbow_yaw_joint": -0.5}  # the vendor's rest (bodies/booster_t1_23dof rest): the free arm in a throw
THROW_RANGE_M = (1.2, 3.2)          # the joint throw's useful range (a fixed swing: about 2.6 m on the flat)
CATCH_POSE = {"left_shoulder_pitch_joint": -1.3, "left_shoulder_roll_joint": -1.6, "left_elbow_pitch_joint": -0.4,
              "left_elbow_yaw_joint": 0.5, "right_shoulder_pitch_joint": -1.3, "right_shoulder_roll_joint": 1.6,
              "right_elbow_pitch_joint": -0.4, "right_elbow_yaw_joint": -0.5}   # football.CATCH_POSE
BLOCK_POSE = CATCH_POSE                # the blocking arms: both forward at the chest (af_world block / scripted wrap)
TACKLE_NEAR_V = 0.8                 # m/s: the joint-level tackle slows to this inside 1.2 m (INTERFACES §3 fallback)
# rc-13 (FFGRIP, FF-D5): the grip. Only a closed arm catches (the act's "grip": every robot keeps both hands closed;
# a placed robot's hands are open); "release" opens the holding hand, which lets the ball go HAND_OPEN_S later (a
# seeded jitter of RELEASE_JITTER_S per opening) with the velocity of the ball's point on the forearm (HOLD_POS in the
# hand link: football.HOLD_POS). A held ball is carried at the waist on the forearm (football.CARRY_ARM), its arm's
# targets moved there at most ARM_RATE (a step of the targets whips the ball out of the hold: 100 N).
# (from afconst, the rule constants next to this module, when it has them; af_world.py's values otherwise)
HAND_OPEN_S = float(getattr(FC, "HAND_OPEN_S", 0.05))                  # football.HAND_OPEN_S
RELEASE_JITTER_S = float(getattr(FC, "RELEASE_JITTER_S", 0.005))       # football.RELEASE_JITTER_S
HOLD_POS = getattr(FC, "HOLD_POS", {"left": (0.112, 0.15, 0.0), "right": (0.112, -0.15, 0.0)})   # football.HOLD_POS
CARRY_ARM = tuple(getattr(FC, "TUCK_ARM", getattr(FC, "CARRY_ARM", (-0.15, 1.35, 0.18, 0.76))))   # the carry (right
                                    # arm; the left mirrored): football.CARRY_ARM / TUCK_ARM
TWOHAND_ARMS = getattr(FC, "TWOHAND_ARMS", None)   # the quarterback's two-handed hold before its throw (both arms'
                                    # joints; football.TWOHAND_ARMS), None: the carry
ARM_RATE = float(getattr(FC, "HOLD_ARM_RATE", 8.0))                    # rad/s (football.HOLD_ARM_RATE)
REACH_HOLD_S = 0.6                  # a joint-level reach holds the pose this long (football.REACH_S)
REACH_POSE = {"left_shoulder_pitch_joint": -0.6, "left_shoulder_roll_joint": -1.6, "left_elbow_pitch_joint": 0.0,
              "left_elbow_yaw_joint": -0.5, "right_shoulder_pitch_joint": -0.6, "right_shoulder_roll_joint": 1.6,
              "right_elbow_pitch_joint": 0.0, "right_elbow_yaw_joint": 0.5}


def arm_pose(side, right):
    """One arm's joint targets from the right arm's (pitch, roll, elbow pitch, elbow yaw); the left mirrored
    (football.arm_pose)."""
    sg = (1.0, 1.0, 1.0, 1.0) if side == "right" else (1.0, -1.0, 1.0, -1.0)
    return {f"{side}_{k}_joint": sg[i] * float(right[i])
            for i, k in enumerate(("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw"))}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def image_of(obs):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))


def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_rot(axis, a):
    x, y, z = (float(v) for v in axis)
    c, s = math.cos(a), math.sin(a)
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def chain_cam_to_trunk(ch, yaw, pitch):
    Ry, Rp = np.eye(4), np.eye(4)
    Ry[:3, :3] = axis_rot(ch["yaw_axis"], yaw)
    Rp[:3, :3] = axis_rot(ch["pitch_axis"], pitch)
    return np.asarray(ch["T_trunk_yaw"]) @ Ry @ np.asarray(ch["T_yaw_pitch"]) @ Rp @ np.asarray(ch["T_pitch_cam"])


def jersey_mask(tile, colour):
    t = tile.astype(np.int32)
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    if colour == "red":
        return (r > 80) & (g * 100 < 25 * r) & (b * 100 < 30 * r)
    return (b > 80) & (r * 100 < 40 * b) & (g * 100 < 55 * b)


def ball_mask(tile):
    """The brown football: red over green over blue in the ball's proportions (not the orange pylons, the jerseys,
    the yellow or green flags, the turf)."""
    t = tile.astype(np.int32)
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    return ((r > 45) & (g * 100 > 38 * r) & (g * 100 < 72 * r) & (b * 100 > 12 * r) & (b * 100 < 42 * r)
            & (g * 10 > 14 * b))                      # brown: green well above blue (a red jersey's shade has g = b)


def blobs(mask, min_px):
    """(u, v, n) of the column-grouped blobs of a mask."""
    cols = mask.sum(axis=0)
    out, x, n = [], 0, len(cols)
    while x < n:
        if cols[x] == 0:
            x += 1
            continue
        x0 = x
        while x < n and cols[x:x + 4].any():
            x += 1
        blob = mask[:, x0:x]
        c = int(blob.sum())
        if c >= min_px:
            ys, xs = np.nonzero(blob)
            out.append((float(xs.mean() + x0) + 0.5, float(ys.mean()) + 0.5, c))
    return out


def flag_mask(tile, colour):
    """The hip flags: yellow (team A's) or green (team B's: brighter and bluer than the turf's greens)."""
    t = tile.astype(np.int32)
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    if colour == "yellow":
        return (r > 150) & (g > 120) & (b * 100 < 45 * g) & (r * 100 > 80 * g)
    return (g > 150) & (r * 100 < 45 * g) & (b * 100 > 28 * g) & (b * 100 < 70 * g)


def white_mask(tile):
    t = tile.astype(np.int32)
    return (t[..., 0] > 165) & (t[..., 1] > 165) & (t[..., 2] > 165)


def stroke_mask(tile):
    """The jersey number's strokes at a few pixels: white blended with the jersey's colour (light and much less
    saturated than the jersey: every channel at least 45 % of the brightest, which is above 140)."""
    t = tile.astype(np.int32)
    mx = t.max(axis=2)
    mn = t.min(axis=2)
    return (mx > 140) & (mn * 100 > 45 * mx)


def components(mask, min_px=1):
    """The 8-connected components of a mask (runs per row joined across rows): a list of dicts with n (pixels), the
    bounding box x0 y0 x1 y1 (inclusive), the centroid u v (pixel centres at +0.5) and the runs (y, x0, x1)."""
    h, w = mask.shape
    m8 = np.zeros((h, w + 2), np.int8)
    m8[:, 1:-1] = mask
    d = np.diff(m8, axis=1)
    ys, xs = np.nonzero(d)
    if len(ys) == 0:
        return []
    starts = d[ys, xs] > 0
    runs = []                                       # (y, x0, x1) half-open
    sy, sx = ys[starts], xs[starts]
    ex = xs[~starts]
    for y, a, b in zip(sy.tolist(), sx.tolist(), ex.tolist()):
        runs.append((y, a, b))
    parent = list(range(len(runs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    prev, prev_y, cur, cur_y = [], -2, [], -1
    for i, (y, a, b) in enumerate(runs):
        if y != cur_y:
            prev, prev_y = (cur, cur_y) if cur_y == y - 1 else ([], -2)
            cur, cur_y = [], y
        for j in prev:
            _, pa, pb = runs[j]
            if pa <= b and a <= pb:                 # overlap with one pixel of diagonal slack (half-open runs)
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
        cur.append(i)
    groups = {}
    for i in range(len(runs)):
        groups.setdefault(find(i), []).append(runs[i])
    out = []
    for rr in groups.values():
        n = sum(b - a for _, a, b in rr)
        if n < min_px:
            continue
        sx_ = sum((a + b - 1) * (b - a) / 2.0 for _, a, b in rr)
        sy_ = sum(y * (b - a) for y, a, b in rr)
        out.append(dict(n=n, x0=min(a for _, a, _b in rr), x1=max(b for _, _a, b in rr) - 1, y0=min(y for y, _, _ in rr),
                        y1=max(y for y, _, _ in rr), u=sx_ / n + 0.5, v=sy_ / n + 0.5, runs=rr))
    return out


# the jersey numbers (rc-14, DECALS 11-04: the scene draws each number as bold white seven-segment strokes alone on the
# trunk, af_scene.number_strokes): read by matching each digit's drawn shape (DIGIT_GLYPH = the scene's
# NUMBER_SIZE) against the white strokes enclosed by the jersey (normalised cross-correlation over the strokes' box,
# +-1 px). DIGIT_MATCH 0.60: in match frames (scripted L2 v L2, every robot's tile every 50 steps, three seeds) 465
# reads, 1 wrong (the plate reader of rc-5 to rc-13 on its plates: 174 reads, 32 wrong in one of them); on 5 000
# random views of one robot at 1.3-5.5 m (heading and head pitch at random) 38 % read, 0.2 % wrong (the plate reader:
# 19 %, 2.4 %); 0.74 read none wrong but half as often in match frames, and the camera reference won less (v L1:
# 13 of 22 at 0.74, 17 of 21 with the plate reader, 11 of 14 at 0.60)
STROKE_LIFT = 40                    # a number stroke: its weakest channel this far above the jersey's
DIGIT_MIN_PX = 7                    # a digit fewer pixels tall is not read; a "1" (one bar: a partly seen digit looks
DIGIT_MIN_PX_ONE = 9                # like it) fewer than this
DIGIT_MIN_FRAC = 0.45               # the strokes' box at least this share of the jersey's height (else partly seen)
DIGIT_MATCH, DIGIT_MARGIN = 0.60, 0.06   # the best digit's correlation, and its lead over the second
DIGIT_GLYPH = dict(half_w=0.045, half_h=0.075, stroke=0.0115)    # m: af_scene.NUMBER_SIZE (one digit)
DIGIT_STROKES = {'a': ((-1, 1), (1, 1)), 'b': ((1, 1), (1, 0)), 'c': ((1, 0), (1, -1)), 'd': ((-1, -1), (1, -1)),
                 'e': ((-1, 0), (-1, -1)), 'f': ((-1, 1), (-1, 0)), 'g': ((-1, 0), (1, 0))}
DIGIT_SEGMENTS = ('abcdef', 'bc', 'abged', 'abgcd', 'fgbc', 'afgcd', 'afgecd', 'abc', 'abcdefg', 'abfgcd')
_GLYPHS = {}


def digit_glyph(n, h, w, ss=4):
    """Digit n's drawn coverage (0..1) in an h x w pixel box fitted to its strokes' extent (ss x ss samples a pixel)."""
    key = (n, h, w)
    if key not in _GLYPHS:
        hw, hh, sw = DIGIT_GLYPH["half_w"], DIGIT_GLYPH["half_h"], DIGIT_GLYPH["stroke"]
        segs = ([((0, 1), (0, -1)), ((-.55, .65), (0, 1)), ((-.55, -1), (.55, -1))] if n == 1 else
                [DIGIT_STROKES[c] for c in DIGIT_SEGMENTS[n]])
        st = [((hw * a, hh * b), (hw * c, hh * e)) for (a, b), (c, e) in segs]
        ys = [p for s_ in st for p in (s_[0][0], s_[1][0])]
        zs = [p for s_ in st for p in (s_[0][1], s_[1][1])]
        y0, y1, z0, z1 = min(ys) - sw, max(ys) + sw, min(zs) - sw, max(zs) + sw
        Y, Z = np.meshgrid(y0 + (np.arange(w * ss) + 0.5) / (w * ss) * (y1 - y0),
                           z1 - (np.arange(h * ss) + 0.5) / (h * ss) * (z1 - z0))
        cov = np.zeros(Y.shape, bool)
        for (a, b), (c, e) in st:                    # square-ended bars: half width sw, carried on by sw
            L = math.hypot(c - a, e - b)
            uy, uz = (c - a) / L, (e - b) / L
            t = (Y - a) * uy + (Z - b) * uz
            cov |= (t >= -sw) & (t <= L + sw) & (np.abs((Z - b) * uy - (Y - a) * uz) <= sw)
        _GLYPHS[key] = cov.reshape(h, ss, w, ss).mean(axis=(1, 3))
    return _GLYPHS[key]


def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-9 else -1.0


def read_number(tile, comp, team_mask, max_n=5):
    """The jersey number inside a jersey component, or None: the white pixels of the component's box enclosed by the
    jersey (left, right, above and below in their row and column) give the strokes' box; each digit's drawn shape
    (digit_glyph) is correlated with the strokes' whiteness there; the best is read when it matches well enough and
    clearly beats the second, the box is tall enough and not a fragment of the jersey's height."""
    x0, x1, y0, y1 = comp["x0"], comp["x1"], comp["y0"], comp["y1"]
    if y1 - y0 < 8 or x1 - x0 < 5:
        return None
    jm = team_mask[y0:y1 + 1, x0:x1 + 1]
    sub_t = tile[y0:y1 + 1, x0:x1 + 1].astype(np.int32)
    lo = sub_t.min(axis=2)                         # the jersey's weak channels (white strokes lift them)
    base = float(np.median(lo[jm])) if jm.any() else 0.0
    wm = (lo > base + STROKE_LIFT) & (sub_t.max(axis=2) > 120)
    left = np.maximum.accumulate(jm, axis=1)
    right = np.maximum.accumulate(jm[:, ::-1], axis=1)[:, ::-1]
    up = np.maximum.accumulate(jm, axis=0)
    down = np.maximum.accumulate(jm[::-1], axis=0)[::-1]
    inside = left & right & up & down
    hole = wm & ~jm & inside
    if hole.sum() < 6:
        return None
    cs = components(hole, 2)
    if not cs:
        return None
    big = max(cs, key=lambda c: c["n"])            # the digit: the largest stroke component and the strokes beside it
    near = [c for c in cs if c["n"] >= 2 and c["x0"] <= big["x1"] + 3 and c["x1"] >= big["x0"] - 3
            and c["y0"] <= big["y1"] + 3 and c["y1"] >= big["y0"] - 3]
    dx0, dx1 = min(c["x0"] for c in near), max(c["x1"] for c in near)
    dy0, dy1 = min(c["y0"] for c in near), max(c["y1"] for c in near)
    hh = dy1 - dy0 + 1
    if hh < DIGIT_MIN_PX or hh < DIGIT_MIN_FRAC * (y1 - y0 + 1):
        return None
    peak = float(np.percentile(lo[hole], 90))
    wv = np.clip((lo - base) / max(peak - base, 1.0), 0.0, 1.0) * inside
    scores = {}
    for n in range(1, max_n + 1):
        best = -1.0
        for e0 in (-1, 0, 1):
            for e1 in (-1, 0, 1):
                a0, a1 = dx0 + e0, dx1 + e1
                for ey in (-1, 0, 1):
                    b0, b1 = dy0 + ey, dy1 + ey
                    if a0 < 0 or b0 < 0 or a1 >= wv.shape[1] or b1 >= wv.shape[0] or a1 - a0 < 1:
                        continue
                    best = max(best, _ncc(wv[b0:b1 + 1, a0:a1 + 1], digit_glyph(n, b1 - b0 + 1, a1 - a0 + 1)))
        scores[n] = best
    order = sorted(scores, key=lambda n: -scores[n])
    if scores[order[0]] < DIGIT_MATCH or scores[order[0]] - scores[order[1]] < DIGIT_MARGIN:
        return None
    if order[0] == 1 and hh < DIGIT_MIN_PX_ONE:
        return None
    return order[0]


class Cam:
    """One head camera's geometry at a robot's state: pixel -> ray in the team frame."""

    def __init__(self, spec):
        cam = spec.get("camera") or {}
        self.K = np.asarray(cam.get("intrinsics"), float)
        self.chain = cam.get("head_chain")
        self.C0 = np.asarray(cam.get("cam_to_trunk"), float)
        self.joints = (spec.get("joint_level") or {}).get("joints") or []
        rob = spec.get("robot") or {}
        txt = str(rob.get("body", ""))
        if not self.joints and "joints:" in txt:
            self.joints = [j.strip() for j in txt.split("joints:", 1)[1].rstrip(")").split(",")]
        self.ih = [i for i, j in enumerate(self.joints) if "head" in j]

    def pose(self, st):
        C = self.C0
        jp = st.get("joint_pos")
        if self.chain and jp and len(self.ih) == 2:
            C = chain_cam_to_trunk(self.chain, float(jp[self.ih[0]]), float(jp[self.ih[1]]))
        p = st["pose"]
        R = rot(st["imu"]["roll"], st["imu"]["pitch"], p["yaw"])
        o = np.array([p["x"], p["y"], st["trunk_height"]]) + R @ C[:3, 3]
        return o, R @ C[:3, :3]

    def ray(self, st, u, v):
        o, Rc = self.pose(st)
        K = self.K
        d = Rc @ np.array([(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1.0])
        return o, d / np.linalg.norm(d)


class View:
    """The playbook's view of one player: w.k, w.seed, w.truth(team), w.referee(team)."""

    def __init__(self, k, seed, tr, ref):
        self.k, self.seed, self._tr, self._ref = k, seed, tr, ref

    def truth(self, team):
        return self._tr

    def referee(self, team):
        return self._ref


def _hand_open(state, n, cmd):
    """rc-13: the command closes the hands but robot n's are open (a placement opens them): send it again."""
    g = ((state.get("robots") or {}).get(n) or {}).get("grip") or {}
    return cmd.get("grip") == "close" and any(v == "open" for v in g.values())


class Base:
    """The decisions (the playbook's level 3) and the high-level act; subclasses give the perception."""

    LEVEL = 3
    every_s = 0.1

    def __init__(self, spec, seat, seed=0):
        self.spec, self.seat, self.seed = spec, seat, int(seed)
        self.team = seat[0]
        self.other = "B" if self.team == "A" else "A"
        self.robots = [str(r) for r in spec["your_robots"]]
        self.pb = PB.Playbook(self.team, self.LEVEL)
        rob = spec.get("robot") or {}
        w = rob.get("walk") or {}
        if w.get("range_max"):
            PB.FC.WALK_HI = tuple(w["range_max"])
            PB.FC.WALK_LO = tuple(w["range_min"])
        self.cam = Cam(spec)
        self.tracks = {}                          # opponent tracks: name -> (xy, v, t)
        self.ball = None                          # (xyz, vxyz, t)
        self.opp_holder = None
        self.rr = 0
        self.last = {}

    # the state as the playbook reads it (team frame; own robots named by the world's convention A1.. / B1..)
    def own(self, state):
        out = {}
        for n, st in (state.get("robots") or {}).items():
            p = st["pose"]
            v = st.get("velocity") or {}
            out[f"{self.team}{n}"] = dict(xy=np.array([p["x"], p["y"]]), yaw=float(p["yaw"]),
                                          v=np.array([v.get("vx", 0.0), v.get("vy", 0.0)]),
                                          fallen=bool(st.get("fallen")), injured=bool(st.get("injured")))
        return out

    def world(self, view):
        raise NotImplementedError

    def decide(self, view):
        state = view["state"]
        ref = state["referee"]
        k = int(state.get("step") or state.get("referee", {}).get("k") or 0)
        tr = self.world(view)
        self.last_tr, self.last_ref = tr, ref
        self.last_tr_t = float(state.get("t_sim") or 0.0)
        w = View(k - k % self.pb.lv["every"], self.seed, tr, ref)
        return self.pb.decide(w), state

    def act(self, view):
        got, state = self.decide(view)
        if not got:
            return None
        order = self.robots[self.rr:] + self.robots[:self.rr]
        for n in order:
            r = f"{self.team}{n}"
            cmd = got.get(r)
            if cmd is None:
                continue
            if cmd == self.last.get(n) and cmd["type"] in ("walk", "stand") and not _hand_open(state, n, cmd):
                continue
            self.rr = (self.robots.index(n) + 1) % len(self.robots)
            self.last[n] = cmd
            return {**cmd, "entity": n}
        return None

    def review(self, reply):
        return "unit over", "keep the playbook"

    def play(self, c):
        """The x1 HTTP loop (Athlete): every 0.1 s of game time the newest state (with the camera images for the
        camera reference), the playbook's decisions, one batch with every robot whose command changed."""
        import time as _time
        last_t = -1.0
        cam = isinstance(self, Reference)
        while True:
            now = c.call("status")
            if now.get("done"):
                return now
            if now.get("http_status") or now.get("world") is None:
                _time.sleep(0.05)
                continue
            if now.get("world") == "frozen":
                if now.get("phase") == "review" and not (now.get("ready") or {}).get(c.seat):
                    why, plan = self.review(now)
                    c.call("ready", {"why": why, "plan": plan})
                _time.sleep(0.1)
                continue
            t = float(now.get("t_sim") or 0.0)
            if t - last_t < self.every_s - 1e-9:
                _time.sleep(0.01)
                continue
            last_t = t
            if cam:
                v = c.call("observe", {})
                view = {"state": v.get("now") or now, "observation": v.get("observation") or {}}
            else:
                view = {"state": now}
            got, _ = self.decide(view)
            acts = []
            for n in self.robots:
                cmd = got.get(f"{self.team}{n}")
                if cmd is None or (cmd == self.last.get(n) and cmd["type"] in ("walk", "stand")
                                   and not _hand_open(now, n, cmd)):
                    continue
                self.last[n] = cmd
                acts.append({**cmd, "entity": n})
            if acts:
                c.act(acts)


class TruthReference(Base):
    """The playbook on the true state (screening: view["state"]["truth"], world.truth_full in the team's frame)."""

    def world(self, view):
        state = view["state"]
        t = state.get("truth")
        if t is None:
            raise RuntimeError("TruthReference needs view['state']['truth'] (the screening hooks' augment_view)")
        robots = self.own(state)
        for name, o in t["robots"].items():
            if name.startswith("them"):
                robots[f"{self.other}{name[4:]}"] = dict(xy=np.array([o["x"], o["y"]]), yaw=float(o["yaw"]),
                                                         v=np.array(o.get("v") or [0.0, 0.0]),
                                                         fallen=o["fallen"], injured=o["injured"])
        h = t.get("holder")
        holder = None if h is None else (f"{self.team}{h[2:]}" if h.startswith("us") else f"{self.other}{h[4:]}")
        return dict(robots=robots, ball=np.array(t["ball"][:2]), ball_z=float(t["ball"][2]),
                    ball_v=np.array(t["ball_v"][:2]), ball_vz=float(t.get("ball_vz", 0.0)), holder=holder)


class Reference(Base):
    """The camera-only reference (module text). Perception of each decision step:

      detections   per own head camera (tile robotN, 320 x 240): the opponents' jerseys (team colour mask, 8-connected
                   components), each projected to the jersey's height (JERSEY_Z) along its centre's ray; the jersey
                   number read inside it (white strokes enclosed by the jersey, by segment occupancy: 1-5); the
                   ball (brown mask) by its apparent size, or on the turf by its ray when the size puts it low
      merge        detections of one opponent in several cameras: within MERGE_M (and no two different numbers)
      tracks       one per opponent name (B1 .. B5 for team A): a read number names the track directly; otherwise the
                   nearest track predicted at its velocity within GATE_M, else the track unseen longest (its name
                   unconfirmed until a number is read); velocity from the last positions; forgotten after MEMORY_S
    """

    MEMORY_S = 1.5
    JERSEY_Z = 0.74                         # the jersey's centre above the turf (a standing T1)
    MIN_JERSEY_PX = 12                      # at 320 x 240 (480 x 360: about 25)
    MIN_BALL_PX = 4
    MERGE_M = 0.7
    GATE_M = 1.0
    VOTE_S = 3.0

    def perceive(self, view, state):
        obs = view.get("observation") or {}
        if not obs.get("image_png_b64"):
            return
        img = image_of(obs)
        tiles = {t["camera"]: t for t in obs.get("tiles") or []}
        t_now = float(state.get("t_sim") or 0.0)
        opp_col = "red" if self.team == "A" else "blue"
        dets, balls = [], []
        for n, st in (state.get("robots") or {}).items():
            tl = tiles.get(f"robot{n}")
            if tl is None or st.get("fallen") or st.get("injured"):
                continue
            tile = img[tl["y"]:tl["y"] + tl["height"], tl["x"]:tl["x"] + tl["width"]]
            jm = jersey_mask(tile, opp_col)
            for c in components(jm, self.MIN_JERSEY_PX):
                o, d = self.cam.ray(st, c["u"], c["v"])
                if d[2] < -1e-3:
                    sc = (self.JERSEY_Z - o[2]) / d[2]
                    if 0 < sc < 25:
                        p = o + sc * d
                        dets.append(dict(xy=np.asarray(p[:2], float), num=read_number(tile, c, jm, FC.TEAM_SIZE),
                                         px=c["n"], dist=float(sc)))
            bc = components(ball_mask(tile), self.MIN_BALL_PX)
            for c in sorted(bc, key=lambda c: -c["n"])[:1]:          # one ball: the largest brown component
                o, d = self.cam.ray(st, c["u"], c["v"])
                deq = 2.0 * math.sqrt(c["n"] / math.pi)
                dist = float(self.cam.K[0][0]) * 0.2 / max(deq, 1.0)
                if dist > 20:
                    continue
                p = o + dist * d
                if p[2] < 0.3 and d[2] < -1e-3:            # on (or near) the turf: the ray at the ball's height
                    sg = (0.075 - o[2]) / d[2]
                    if 0 < sg < 20:
                        p = o + sg * d
                balls.append((c["n"], p))
        # one detection per opponent: merge across cameras
        merged = []
        for dt in sorted(dets, key=lambda x: -x["px"]):
            for mg in merged:
                if float(np.hypot(*(mg["xy"] - dt["xy"]))) < self.MERGE_M and not (
                        mg["num"] and dt["num"] and mg["num"] != dt["num"]):
                    w = dt["px"] / (mg["px"] + dt["px"])
                    mg["xy"] = (1 - w) * mg["xy"] + w * dt["xy"]
                    mg["px"] += dt["px"]
                    mg["num"] = mg["num"] or dt["num"]
                    break
            else:
                merged.append(dict(dt))
        self._associate(merged, t_now)
        if balls:                                         # the cameras' sightings weighted by their size, the
            top = max(n_ for n_, _ in balls)                   # small far ones only when nothing larger
            use = [(n_, p_) for n_, p_ in balls if n_ >= 0.25 * top]
            b = sum(n_ * np.asarray(p_) for n_, p_ in use) / sum(n_ for n_, _ in use)
            old = self.ball
            v = np.zeros(3) if old is None or not 0 < t_now - old[2] <= 0.5 else (b - old[0]) / (t_now - old[2])
            if old is not None and 0 < t_now - old[2] <= 0.5:
                v = 0.5 * v + 0.5 * old[1]
            self.ball = (b, v, t_now)

    def _associate(self, dets, t_now):
        """Detections -> the opponent tracks: nearest predicted track within the gate (a read number that agrees
        with the track's name shortens the distance), else the track unseen longest; then the numbers read vote for
        the tracks' names (the last VOTE_S): a track whose reads name another number at least twice as often as its
        own name (two reads at least) swaps names with that track."""
        names = [f"{self.other}{i}" for i in range(1, FC.TEAM_SIZE + 1)]
        if not hasattr(self, "votes"):
            self.votes = {}                                   # name -> [(t, number)]

        def pred(nm):
            p, v, t = self.tracks[nm]
            return p + v * min(0.5, max(0.0, t_now - t))
        pairs = []
        for i, dt in enumerate(dets):
            gate = self.GATE_M + 0.12 * dt.get("dist", 0.0)
            for nm in names:
                if nm not in self.tracks or t_now - self.tracks[nm][2] > self.MEMORY_S:
                    continue
                dd = float(np.hypot(*(pred(nm) - dt["xy"])))
                if dt["num"] and nm == f"{self.other}{dt['num']}":
                    dd -= 0.3
                if dd < gate + 0.5 * min(1.0, t_now - self.tracks[nm][2]):
                    pairs.append((dd, i, nm))
        used, done = set(), {}
        for dd, i, nm in sorted(pairs):
            if i in done or nm in used:
                continue
            self._update(nm, dets[i]["xy"], t_now)
            used.add(nm)
            done[i] = nm
        for i, dt in enumerate(dets):
            if i in done:
                continue
            free = [nm for nm in names if nm not in used]
            if not free:
                break
            want = f"{self.other}{dt['num']}" if dt["num"] else None
            nm = want if want in free else min(free, key=lambda x: self.tracks[x][2] if x in self.tracks else -1e9)
            self.tracks.pop(nm, None)
            self.votes.pop(nm, None)
            self._update(nm, dt["xy"], t_now)
            used.add(nm)
            done[i] = nm
        for i, nm in done.items():
            if dets[i]["num"]:
                self.votes.setdefault(nm, []).append((t_now, int(dets[i]["num"])))
        for nm in list(self.votes):
            vs = [x for x in self.votes[nm] if t_now - x[0] <= self.VOTE_S]
            self.votes[nm] = vs
            if not vs:
                continue
            cnt = {}
            for _, n_ in vs:
                cnt[n_] = cnt.get(n_, 0) + 1
            top = max(cnt, key=cnt.get)
            other = f"{self.other}{top}"
            stale = other not in self.tracks or t_now - self.tracks[other][2] > 0.5
            if other != nm and cnt[top] >= (1 if stale else 2) and cnt[top] >= 2 * cnt.get(int(nm[1:]), 0):
                a_, b_ = self.tracks.get(nm), self.tracks.get(other)
                self.tracks.pop(nm, None)
                self.tracks.pop(other, None)
                if a_ is not None:
                    self.tracks[other] = a_
                if b_ is not None:
                    self.tracks[nm] = b_
                va, vb = self.votes.pop(nm, []), self.votes.pop(other, [])
                self.votes[other] = [x for x in va if x[1] == top]
                if vb:
                    self.votes[nm] = vb

    def _update(self, nm, p, t_now):
        old = self.tracks.get(nm)
        p = np.asarray(p, float)
        if old is None or not 0 < t_now - old[2] <= 0.5:
            v = np.zeros(2)
        else:
            v = 0.5 * old[1] + 0.5 * (p - old[0]) / (t_now - old[2])
            sp = float(np.hypot(*v))
            if sp > 2.5:
                v = v * 2.5 / sp
        self.tracks[nm] = (p, v, t_now)

    def world(self, view):
        state = view["state"]
        self.perceive(view, state)
        t_now = float(state.get("t_sim") or 0.0)
        robots = self.own(state)
        for name, (p, v, t) in self.tracks.items():
            if t_now - t <= self.MEMORY_S:
                robots[name] = dict(xy=p, yaw=math.atan2(v[1], v[0]) if np.hypot(*v) > 0.1 else math.pi,
                                    v=v, fallen=False, injured=False)
        ref = state["referee"]
        holder = None
        for n, st in (state.get("robots") or {}).items():
            if st.get("has_ball"):
                holder = f"{self.team}{n}"
        ball, bz, bv = None, 0.0, np.zeros(3)
        if self.ball is not None and t_now - self.ball[2] <= 1.0:
            ball, bz, bv = self.ball[0][:2], float(self.ball[0][2]), self.ball[1]
        if holder is None and ref.get("state") == "play" and ref.get("possession") == "them":
            near = None
            for name, o in robots.items():
                if name[0] != self.other:
                    continue
                if ball is not None and bz < 1.0 and float(np.hypot(*(o["xy"] - ball))) < 0.6:
                    near = name
            if near is None and self.opp_holder is not None and (ball is None or bz < 1.0):
                near = self.opp_holder if self.opp_holder in robots else None
            holder = near
            self.opp_holder = near
        elif ref.get("state") != "play":
            self.opp_holder = None
        if ball is None and ref.get("ball_spot") is not None:
            ball = np.asarray(ref["ball_spot"], float)
        return dict(robots=robots, ball=ball, ball_z=bz, ball_v=np.asarray(bv[:2]), ball_vz=float(bv[2]),
                    holder=holder)


class Stand:
    def __init__(self, spec, seat, seed=0):
        self.robots = [str(r) for r in spec["your_robots"]]

    def act(self, view):
        return None


class Random:
    def __init__(self, spec, seat, seed=0):
        self.robots = [str(r) for r in spec["your_robots"]]
        self.g = np.random.default_rng(int(seed) * 7919 + 17)

    def act(self, view):
        r = self.robots[int(self.g.integers(len(self.robots)))]
        x = self.g.random()
        if x < 0.1:
            return {"type": "snap", "to": int(self.g.integers(1, 4)), "entity": r}
        if x < 0.2:
            return {"type": "stand", "entity": r}
        return {"type": "walk", "v": [round(float(v), 3) for v in self.g.uniform(-1, 1, 3)], "entity": r}


# ------------------------------------------------------------------------------------------------ the joint level
class ModelPredict:
    """The robot's state one or more control steps ahead from the robot simulator of the Engineer toolkit (robot_sim:
    the match's robot alone on the turf under the match's execution chain): the observed state set into it, the PD's
    latency queue holding the row that acts during the observed step, then one control step per row sent for the steps
    up to the predicted one. No other robot, no ball (their contacts are not predicted); the attitude, the joints and
    their speeds come out of the same physics as the match's (the latency compensation of an x1 program, whose rows
    act one control step after the state they answer)."""

    def __init__(self, body):
        rs = None
        for p in (os.path.join(HERE, "seat", "lib"), "/opt/robot/lib"):
            if os.path.isfile(os.path.join(p, "robot_sim.py")):
                if p not in sys.path:
                    sys.path.insert(0, p)
                rs = importlib.import_module("robot_sim")
                break
        if rs is None:
            raise FileNotFoundError("robot_sim.py")
        mujoco = self.mj = rs.mujoco                    # the toolkit's simulator module (robot_sim imports it)
        self.s = rs.RobotSim(body)
        m = self.s.m
        self.root_body = int(m.jnt_bodyid[next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)])
        self.s.held_k = 0

    HAND_BODY = "right_elbow_yaw_link"            # the throwing hand's link (af_scene HAND_LINK)
    HOLD_POS = HOLD_POS["right"]                  # the held ball's centre in it (rc-13: on the forearm's inner side)

    def set_state(self, st, prev_row, jv_prev=None, gyro_prev=None, back=False):
        """The robot simulator at the observed state (the root at x = y = 0), the PD's queue holding prev_row.
        MuJoCo computes the sensors (the gyro) and the bodies' positions and speeds at the start of a physics step:
        the observed gyro and a release's hand speed are those of 5 ms before the observed state. jv_prev, gyro_prev:
        the joint speeds and the gyro of the control step before: the joints' share of the gyro at the speeds
        interpolated to its reading and the gyro carried to the state's time; back: the state of 5 ms before instead
        (the joints moved back at their speeds, the gyro as read: a release's hand speed)."""
        s, m, d, mj = self.s, self.s.m, self.s.d, self.mj
        jv = np.asarray(st["joint_vel"], float)
        jv5 = jv if jv_prev is None else jv - (jv - np.asarray(jv_prev, float)) * (s.dt / CONTROL_DT_S)
        jp = np.asarray(st["joint_pos"], float)
        d.qpos[s.rq:s.rq + 3] = [0.0, 0.0, float(st.get("trunk_pos_z") or st.get("trunk_height") or 0.6)]
        d.qpos[s.rq + 3:s.rq + 7] = st["trunk_quat"]
        d.qpos[s.jq] = jp - 0.5 * (jv + jv5) * s.dt if back else jp
        d.qvel[:] = 0.0
        d.qvel[s.rv:s.rv + 3] = st.get("trunk_vel") or [0.0, 0.0, 0.0]
        d.qvel[s.jv] = jv5
        mj.mj_forward(m, d)
        g0 = d.sensordata[s.s_gyro:s.s_gyro + 3].copy()
        R_sr = d.xmat[self.root_body].reshape(3, 3).T @ d.site_xmat[s.imu].reshape(3, 3)
        g = np.asarray(st["gyro"], float)
        if gyro_prev is not None and not back:
            g = g + (g - np.asarray(gyro_prev, float)) * (s.dt / CONTROL_DT_S)
        d.qvel[s.rv + 3:s.rv + 6] = R_sr @ (g - g0)
        if not back:
            d.qvel[s.jv] = jv
        mj.mj_forward(m, d)
        s.pd.reset(np.asarray(prev_row, float))
        s.row = np.asarray(prev_row, float)
        s.held_k, s.k = 0, 0

    def release(self):
        """(position, velocity) of the held ball if it left the hand at the simulator's present state, in its frame
        (root at x = y = 0): the ball's centre HOLD_POS on the hand link and that point's velocity (rc-13: the ball
        leaves with the velocity the hand gave it, the weld's point). The kinematics are refreshed first (after a step
        MuJoCo's bodies are those of the start of its last physics step; the match's ball velocity is the present)."""
        m, d, mj = self.s.m, self.s.d, self.mj
        b = getattr(self, "_hb", None)
        if b is None:
            b = self._hb = m.body(self.HAND_BODY).id
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        R = d.xmat[b].reshape(3, 3)
        r = R @ np.asarray(self.HOLD_POS)
        v6 = np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, b, v6, 0)        # at the link's origin
        return (d.xpos[b] + r).copy(), v6[3:] + np.cross(v6[:3], r)

    def substeps(self, row):
        """One control step as RobotSim.step, yielding after each physics step (the release acts at a physics step)."""
        s, m, d, mj = self.s, self.s.m, self.s.d, self.mj
        s.row = s.limit_row(row)
        for _ in range(s.sub):
            s.pd.write(d, s.row)
            mj.mj_step(m, d)
            if s.k < s.held_k:
                d.qpos[s.rq:s.rq + 7] = s.held_pose
                d.qvel[s.rv:s.rv + 6] = 0.0
            yield
        s.k += 1

    def __call__(self, st, prev_row, rows):
        """st: the observed joint-level state (step s); prev_row: the row in effect at step s - 1 (it acts during step
        s behind the PD's latency); rows: the rows of steps s, s + 1, ... -> the state predicted after them."""
        s, d = self.s, self.s.d
        self.set_state(st, prev_row)
        for r in rows:
            s.step(r)
        out = dict(st)
        out.update(joint_pos=[float(v) for v in d.qpos[s.jq]], joint_vel=[float(v) for v in d.qvel[s.jv]],
                   trunk_quat=[float(v) for v in d.qpos[s.rq + 3:s.rq + 7]],
                   gyro=[float(v) for v in d.sensordata[s.s_gyro:s.s_gyro + 3]],
                   trunk_pos_z=float(d.qpos[s.rq + 2]), trunk_vel=[float(v) for v in d.qvel[s.rv:s.rv + 3]])
        return out


class _ArmIK:
    """Arm inverse kinematics on the robot simulator's model (ModelPredict's): the root at the origin in the trunk's
    frame, the joints at the robot's; the hand (af_scene HAND_POS: 0.216 m along the elbow-yaw link) moved to a
    point by damped least squares over the arm's four joints, within their ranges."""

    ARM = {"left": ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_pitch_joint", "left_elbow_yaw_joint"),
           "right": ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_pitch_joint", "right_elbow_yaw_joint")}
    HAND = {"left": ("left_elbow_yaw_link", (0.0, 0.216, 0.0)), "right": ("right_elbow_yaw_link", (0.0, -0.216, 0.0))}
    SHOULDER = {"left": "left_shoulder_pitch_link", "right": "right_shoulder_pitch_link"}

    def __init__(self, pred):
        self.mj, s = pred.mj, pred.s
        self.s, self.m = s, s.m
        self.d = self.mj.MjData(self.m)
        self.jidx = {j: i for i, j in enumerate(s.joints)}
        self.dof = {side: [int(self.m.jnt_dofadr[self.m.joint(j).id]) for j in js] for side, js in self.ARM.items()}
        self.ji = {side: [self.jidx[j] for j in js] for side, js in self.ARM.items()}     # in the joint vector
        self.rng = {side: np.array([self.m.jnt_range[self.m.joint(j).id] for j in js]) for side, js in self.ARM.items()}
        self.body = {side: self.m.body(b).id for side, (b, _) in self.HAND.items()}
        self.sh_body = {side: self.m.body(b).id for side, b in self.SHOULDER.items()}

    def _set(self, q):
        s, d = self.s, self.d
        d.qpos[:] = 0.0
        d.qpos[s.rq + 3] = 1.0
        d.qpos[s.jq] = q
        self.mj.mj_kinematics(self.m, d)
        self.mj.mj_comPos(self.m, d)

    def _hand(self, side):
        b, off = self.HAND[side]
        i = self.body[side]
        return self.d.xpos[i] + self.d.xmat[i].reshape(3, 3) @ np.asarray(off)

    def shoulders(self, q):
        self._set(np.asarray(q, float))
        return {side: self.d.xpos[i].copy() for side, i in self.sh_body.items()}

    def solve(self, q, side, target, iters=12, lam=0.05):
        q = np.asarray(q, float).copy()
        jac = np.zeros((3, self.m.nv))
        qa = self.ji[side]
        for _ in range(iters):
            self._set(q)
            h = self._hand(side)
            e = np.asarray(target, float) - h
            if float(np.linalg.norm(e)) < 0.01:
                break
            self.mj.mj_jac(self.m, self.d, jac, None, h, self.body[side])
            J = jac[:, self.dof[side]]
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), e)
            q[qa] = np.clip(q[qa] + dq, self.rng[side][:, 0], self.rng[side][:, 1])
        return {j: float(q[a]) for j, a in zip(self.ARM[side], qa)}


class JointMixin:
    """The decisions executed at the joint level in this process (module text). Each robot's rows come from
    skill_walk.SkillPlan (the walking policy's state follows the rows that act: a plan of n rows from the state of
    step s); in process one robot per call gets a plan of PLAN_N rows (round robin, the loop calling every control
    step), over HTTP every robot gets one row per control step in one batch."""

    every_s = 0.02
    PLAN_N = 3
    JOINT_VMAX = 1.6                          # m/s commanded, as the levels' (1.2 up to 11-03 evening: the rows fell more
                                              # often above it; with the 5 v 5 playbook's steering, falls 0.10-0.15 per
                                              # robot-minute at 1.6; stage 5 v L3: 17/20 +8.3 at 1.6 against 7/20 -3.8 at 1.2)
    RELEASE_AFTER_S = 0.08                    # the release command at the forward swing's fastest useful moment (rc-13: the
                                              # ball leaves 0.05 s later, about 0.13 s into the swing: 5.7 m/s at 34 deg;
                                              # B9 sweep 11-03 without the latency: 0.14, 4.5 m/s at 39 deg)
    RELEASE_SHORT_S = 0.06                    # an earlier release: a flatter, shorter pass (11-03: 0.12)
    SHORT_PASS_M = 1.7                        # passes up to this long use the earlier release
    Q_REL_LONG = -0.4                         # the shoulder pitch (rad) at the release: about 35 deg of elevation
    Q_REL_D = (0.7, 1.5, 1.9)                 # pass length (m) -> the release shoulder angle (rad), interpolated
    Q_REL_Q = (0.0, -0.2, -0.4)
    Q_REL_SHORT = -0.1                        # a flatter, shorter pass
    RELEASE_LATEST_S = 0.35                   # the release at the latest this long into the forward swing
    DEF_COVER = None
    PASS_RATE = 0.0                           # runs only (the level's pass plays otherwise, None): stage-5 screening 11-03
                                              # (seeds 21-30): runs only won 8/10 v L2 (+6.0) and 6/10 v L3 (+4.7), level
                                              # 3's 0.7 won 6/10 (+2.3) and 3/10 (-0.3); rc-12 (aimed release, receivers'
                                              # arms up from the throw; truth v L3, seeds 1-20): runs only 14/19 (+8.3),
                                              # passing on (the level's box read) 10/20 (+1.1), forward completions 8/88
    JOINT_REACH_M = 2.4                       # the joint swing's pass carries about 2-2.4 m: the playbook reads within it
    # the walk command as the rows see it (one control step late at x1): bounded and slewed (normalised units, per s)
    CMD_MAX = (1.0, 0.5, 0.8)                 # |vx|, |vy|, |wz| (the walk scale: 2 m/s, 1 m/s, 2 rad/s at 1)
    CMD_TURN_VY = 1.0                         # vy scaled by 1 - (1 - CMD_TURN_VY) |wz| / max wz: turning walks less sideways (1: off)
    CMD_SLEW = (99.0, 99.0, 99.0)             # the largest change per second of each component (99: off)
    # the throw: the arm back (THROW_SWING back) while turning in place toward the aim + THROW_AZ (walk wz =
    # TURN_K x the heading error - TURN_D x the trunk's turn rate, at least TURN_MIN, at most TURN_MAX of the walk scale: the learned skill hardly turns below);
    # the forward swing once the heading is within TURN_TOL and the trunk turns slower than SETTLE_W (at the latest
    # SETTLE_MAX_S after the wind-up); the heading left then x TWIST_GAIN goes into the waist; the release when the
    # shoulder pitch passes Q_REL_* (RELEASE_BY_TIME: RELEASE_AFTER_S into the swing)
    TURN_TOL = 0.2
    TURN_MIN = 0.2
    TURN_K = 2.0
    TURN_D = 0.6
    TURN_MAX = 0.8
    TWIST_GAIN = -1.0
    RELEASE_BY_TIME = 0
    SETTLE_W = 0.8
    SETTLE_MAX_S = 1.2
    UP_STEP_S = 1.0                           # after a get-up the walking skill steps in place this long (0: off)

    def _joint_init(self, spec):
        skill_walk = self._sw = importlib.import_module("skill_walk")
        rob = spec.get("robot") or {}
        body = self.body_id = rob.get("body_id", "booster_t1_23dof")
        jl = spec.get("joint_level") or {}
        ranges = jl.get("range_rad")
        self.jnames = jl.get("joints") or []
        self.walkers = {n: skill_walk.SkillPlan(body, ranges, obs_head=(0.0, 0.64)) for n in self.robots}
        try:
            self.getups = {n: skill_walk.SkillGetup(body, ranges) for n in self.robots}
        except (FileNotFoundError, OSError):
            self.getups = {}
        w0 = next(iter(self.walkers.values()))
        PB.FC.WALK_HI = tuple(float(x) for x in w0.hi_cmd)
        PB.FC.WALK_LO = tuple(float(x) for x in w0.lo_cmd)
        self.idx = {j: i for i, j in enumerate(self.jnames)}
        self.pb.lv["vmax"] = self.JOINT_VMAX
        if self.DEF_COVER is not None:            # the defence's coverage (the level's otherwise): man / zone / mix
            self.pb.lv["cover"] = str(self.DEF_COVER)
        if self.PASS_RATE is not None:            # the share of pass plays (the level's otherwise: af_playbook reads
            self.pb.lv["pass_share"] = float(self.PASS_RATE)  # lv["pass_share"]; up to amfootball-1 this wrote the
            if float(self.PASS_RATE) <= 0.0:                  # 5 v 5 playbook's "pass_rate", which this playbook never
                self.pb.lv["pass_base"] = 0.0                 # read: the reference passed at level 3's share)
                self.pb.lv["box_read"] = False
        self.cmd = {n: {"type": "stand"} for n in self.robots}
        self.throw = {}                           # n -> dict(phase, t0, aim)
        self.fell = {n: False for n in self.robots}
        self.gu = {}
        self.reach_until = {}
        self.pb.REACH_M = self.JOINT_REACH_M         # (af_playbook._read reads the instance's REACH_M since amfootball-2)
        self.step_k = -1
        self.sent = {n: {} for n in self.robots}      # n -> {step: the row sent for it}
        self.pst = {}                                 # n -> the state predicted for the step the rows act
        self.model = None
        if self.MODEL_PREDICT:
            try:
                self.model = ModelPredict(body)
            except (ImportError, FileNotFoundError, OSError, ValueError) as exc:
                self.model = None
                sys.stderr.write(f"builtin_players: no robot simulator for the latency compensation ({exc}); "
                                 "the skill plan's extrapolation instead\n")

    def _arm(self, row, pose):
        row = list(row)
        for j, v in pose.items():
            if j in self.idx:
                row[self.idx[j]] = v
        return row

    START = 0                                  # rows from this many steps after the state's (x1 loop: 1, the row acts at s + 1)
    MODEL_PREDICT = True                       # the state of the step the rows act from the robot simulator (else the
                                               # skill plan's extrapolation of the joints at their speeds)

    def _predict(self, n, st, k):
        """The state of step k + START: the robot simulator run from the observed state of step k with the rows sent
        for the steps k .. k + START - 1 (None: no simulator, or START 0)."""
        if not self.START or self.model is None or st.get("trunk_quat") is None or st.get("joint_vel") is None:
            return None
        sent = self.sent[n]
        prev = sent.get(k - 1, st.get("row") or st["joint_pos"])
        rows, last = [], prev
        for j in range(self.START):
            last = sent.get(k + j, last)
            rows.append(last)
        try:
            return self.model(st, prev, rows)
        except Exception:  # noqa: BLE001  (a state the simulator cannot take: fall back to the extrapolation)
            return None

    def _plan(self, n, st, v, k, m, pose_at=None, t=0.0):
        pst = self.pst.get(n)
        if pst is not None:
            rows = self.walkers[n].plan(pst, v, k + self.START, m, head=HEAD_HOLD, start=0)
        else:
            rows = self.walkers[n].plan(st, v, k, m, head=HEAD_HOLD, start=self.START)
        if pose_at is not None:
            rows = [self._arm(r, pose_at(t + i * FC.CONTROL_DT)) for i, r in enumerate(rows)]
        return rows

    def _rows_for(self, n, st, k, t, m):
        """One robot's rows for the control steps k + START .. k + START + m - 1 (and the ball fields of its act),
        each recorded as sent (the next prediction runs them)."""
        self.pst[n] = self._predict(n, st, k)
        if st.get("pose"):
            if not hasattr(self, "own_pose"):
                self.own_pose = {}
            self.own_pose[n] = (float(st["pose"].get("x", 0.0)), float(st["pose"].get("y", 0.0)))
        jl = getattr(self, "_jv_last", None)
        if jl is None:
            jl = self._jv_last = {}
        last = jl.get(n)
        self._jv_prev, self._gyro_prev = (last[1], last[2]) if last is not None and last[0] == k - 1 else (None, None)
        if st.get("joint_vel") is not None:
            jl[n] = (k, st["joint_vel"], st.get("gyro"))
        rows, extra = self._rows_core(n, st, k, t, m)
        if (self.throw.get(n) or {}).get("rel_t") is None and not extra.get("release"):
            extra["grip"] = "close"                   # rc-13: both hands closed (a closing hand would cancel an opening)
        sent = self.sent[n]
        for j, r in enumerate(rows):
            sent[k + self.START + j] = list(r)
        for kk in [kk for kk in sent if kk < k - 2]:
            del sent[kk]
        return rows, extra

    def _rows_core(self, n, st, k, t, m):
        extra = {}
        if st.get("fallen"):
            # the skill layer's schedule (football.World._skill_targets): limp FALL_SETTLE_S, the learned get-up at most
            # GETUP_RUN_S, limp LIMP_S, again (the get-up was trained from a robot at rest on the ground)
            if not self.fell[n]:
                self.fell[n] = True
                self.gu[n] = ("settle", t)
            self.throw.pop(n, None)
            mode, t0 = self.gu.get(n, ("settle", t))
            el = t - t0
            if (mode == "settle" and el >= 0.6 - 1e-9) or (mode == "limp" and el >= 1.0 - 1e-9):
                if n in self.getups:
                    self.getups[n].reset()
                    mode, t0 = "getup", t
                else:
                    mode, t0 = "limp", t
            elif mode == "getup" and el >= 10.0 - 1e-9:
                mode, t0 = "limp", t
            self.gu[n] = (mode, t0)
            if mode == "getup":                       # the get-up from the state predicted for the step it acts
                gst = self.pst.get(n) or (self._sw.predict_state(st, self.START * FC.CONTROL_DT) if self.START else st)
                return [self.getups[n].step(gst)] * m, extra
            return [list(st["joint_pos"])] * m, extra
        if self.fell[n]:
            self.fell[n] = False
            self.walkers[n].reset()
            getattr(self, "vprev", {}).pop(n, None)
            self.walkers[n].step_in_place(self.UP_STEP_S)     # as the skill layer: step in place, then walk
        c = self.cmd.get(n) or {"type": "stand"}
        if c.get("try"):
            extra["try"] = int(c["try"])
        if c.get("kick"):
            extra["kick"] = str(c["kick"])
        th = self.throw.get(n)
        if th is None and c["type"] == "throw" and st.get("has_ball"):
            prev = self.sent[n].get(k + self.START - 1) or st.get("row") or st.get("joint_pos")
            two = bool(TWOHAND_ARMS) and self._two_handed(st)
            th = self.throw[n] = dict(t0=t, aim=np.asarray(c["to"], float), two=two,
                                      arm0={j: float(prev[self.idx[j]]) for j in self._ARM_ALL if j in self.idx
                                            and (two or j.startswith("right_"))})
        if th is not None and (not st.get("has_ball") or (th.get("rel_t") is not None and t - th["rel_t"] > 0.3)):
            self.throw.pop(n, None)                   # the ball has left (or a release that never came: start over)
            th = None
        if th is not None:
            return self._throw_rows(n, st, k, t, m, th, extra)
        v = [0.0, 0.0, 0.0]
        arms = None
        if c["type"] in ("walk", "block"):
            v = list(c["v"])
            if c["type"] == "block":
                arms = BLOCK_POSE
        elif c["type"] == "tackle":                  # the joint level's tackle: walk at the target, both arms forward
            v = self._tackle_v(st, c)                # (INTERFACES §3's fallback: the spike's arms-forward wrap)
            arms = CATCH_POSE
        elif c["type"] == "pull":
            v = list(c.get("v") or [0.0, 0.0, 0.0])
            self.reach_until[n] = t + REACH_HOLD_S           # a reach runs its course (as the skill layer's pull)
        reach = t < self.reach_until.get(n, -1.0)
        v = self._shape(n, v)
        if st.get("has_ball") and not reach:       # rc-13: the ball carried at the waist on the forearm
            rows = self._plan(n, st, v, k, m, self._carry_at(n, st, k, t), t + self.START * FC.CONTROL_DT)
        else:
            pose = REACH_POSE if reach else (CATCH_POSE if self._receiving(n, st) else arms)
            if pose is CATCH_POSE and self.ARM_CATCH and arms is None:
                pose = self._arm_catch(n, st, t) or CATCH_POSE
            rows = self._plan(n, st, v, k, m, (lambda _t: pose) if pose else None)
        if c["type"] == "snap":
            extra["snap"] = int(c["to"])
        elif c["type"] == "handoff":
            extra["handoff"] = int(c["to"])
        return rows, extra

    def _tackle_v(self, st, c):
        """the walk command (API units) toward a tackle's target: at it, slowing to TACKLE_NEAR_V inside 1.2 m"""
        p = np.array([st["pose"]["x"], st["pose"]["y"]], float)
        yaw = float(st["pose"]["yaw"])
        to = np.asarray(c.get("to") or p, float) + 0.3 * np.asarray(c.get("tv") or (0.0, 0.0), float)
        e = to - p
        d = float(np.hypot(*e))
        sp = TACKLE_NEAR_V if d < 1.2 else 1.4
        vw = e / max(d, 1e-6) * sp
        a = (math.atan2(e[1], e[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        cs, sn = math.cos(yaw), math.sin(yaw)
        vx, vy = cs * vw[0] + sn * vw[1], -sn * vw[0] + cs * vw[1]
        return PB.api_v(float(np.clip(vx, -0.6, 1.6)), float(np.clip(vy, -0.5, 0.5)), float(np.clip(2.0 * a, -1.6, 1.6)))

    TWO_HANDED_QB = False                     # rc-13: the quarterback holds the ball two-handed (afconst.TWOHAND_ARMS)
                                              # before its pass or hand-off; off: it tucks it (11-04 probe at the joint
                                              # level: standing with the belly two-handed hold under skill_walk fell within
                                              # 2.5 s, the tuck stood 7 s, and in 12 matches with the chest hold the
                                              # quarterback's one-arm moments gave 15 of the reference's 36 fumbles)

    def _two_handed(self, st):
        """The quarterback's hold: the ball in the right hand while the referee's pass clock runs."""
        if not self.TWO_HANDED_QB:
            return False
        ref = getattr(self, "last_ref", None) or {}
        return ref.get("pass_clock_s") is not None and (st.get("ball_hand") or "right") == "right"

    def _carry_at(self, n, st, k, t):
        """pose_at for a ball carrier: the holding arm at the carry pose (football.CARRY_ARM; the hand of the
        observation's ball_hand, else the right; the quarterback before its pass or hand-off both arms at
        TWOHAND_ARMS when given), its targets moved there from the last row sent at most ARM_RATE."""
        side = st.get("ball_hand") or "right"
        want = arm_pose(side, CARRY_ARM)
        if TWOHAND_ARMS and self._two_handed(st):      # the quarterback before its pass or hand-off
            want = dict(TWOHAND_ARMS)
        prev = self.sent[n].get(k + self.START - 1) or st.get("row") or st.get("joint_pos")
        t0 = t + self.START * FC.CONTROL_DT
        step = ARM_RATE * FC.CONTROL_DT

        def at(tt):
            i = int(round((tt - t0) / FC.CONTROL_DT)) + 1
            out = {}
            for j, x in want.items():
                a = self.idx.get(j)
                p0 = float(prev[a]) if (prev is not None and a is not None) else x
                out[j] = p0 + float(np.clip(x - p0, -step * i, step * i))
            return out
        return at

    def _receiving(self, n, st):
        """The receiving arms (football.CATCH_POSE: a cradle between the forearms at the chest) while a pass is in
        the air within 3 m (the perceived ball), as the skill layer does it for the Athlete track; rc-12: also from a
        teammate's throw on (its wind-up), the robot within 3 m of the thrower and facing it within 70 deg (the
        cradle counts only with both hands near it, and a 0.2 s flight is too short to raise the arms)."""
        p = st.get("pose") or {}
        poses = getattr(self, "own_pose", {})
        for n2 in self.throw:
            q = poses.get(n2)
            if n2 == n or q is None:
                continue
            dx, dy = q[0] - p.get("x", 0.0), q[1] - p.get("y", 0.0)
            if math.hypot(dx, dy) <= 3.0 and abs(_wrap(math.atan2(dy, dx) - p.get("yaw", 0.0))) <= math.radians(70.0):
                return True
        tr, ref = getattr(self, "last_tr", None), getattr(self, "last_ref", None)
        if not tr or not ref or ref.get("state") != "play" or tr.get("holder") is not None or tr.get("ball") is None:
            return False
        p = st.get("pose") or {}
        return float(np.hypot(tr["ball"][0] - p.get("x", 0.0), tr["ball"][1] - p.get("y", 0.0))) <= 3.0

    ARM_CATCH = False                         # put a hand into the ball's path (joint-level IK on the robot model;
                                              # off: in the 11-03 catch probe 1/9 caught either way)
    ARM_CATCH_R = 0.75                        # m: the path must pass this near a shoulder (the arm's reach + the capture)
    ARM_LEAD_S = 0.08                         # aim at the ball's point this long after the closest approach's start

    def _arm_catch(self, n, st, t):
        """The arm joints (dict) that put the nearer hand where the ball in flight passes closest to that shoulder
        (the ball's ballistic path from the last perceived position and velocity, carried to now; the hand by damped
        least squares on the robot simulator's model, root at the trunk frame); None: no model, or the path passes
        out of reach. The other arm keeps the cradle (CATCH_POSE)."""
        tr = getattr(self, "last_tr", None)
        if self.model is None or not tr or tr.get("ball") is None or st.get("joint_pos") is None:
            return None
        ik = getattr(self, "_ik", None)
        if ik is None:
            ik = self._ik = _ArmIK(self.model)
        dt0 = max(0.0, min(0.3, t - getattr(self, "last_tr_t", t)))
        b = np.array([float(tr["ball"][0]), float(tr["ball"][1]), float(tr.get("ball_z") or 0.0)])
        v = np.array([float(tr["ball_v"][0]), float(tr["ball_v"][1]), float(tr.get("ball_vz") or 0.0)])
        if float(np.linalg.norm(v)) < 0.5:
            return None
        g = np.array([0.0, 0.0, -9.81])
        p = st.get("pose") or {}
        yaw = float(p.get("yaw", 0.0))
        c, s_ = math.cos(yaw), math.sin(yaw)
        Rt = np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]])      # team frame -> trunk frame (yaw only)
        o = np.array([float(p.get("x", 0.0)), float(p.get("y", 0.0)), float(st.get("trunk_pos_z") or 0.68)])
        ts = dt0 + np.arange(0.0, 1.2, 0.02)
        path = b + np.outer(ts, v) + 0.5 * np.outer(ts ** 2, g)          # from the view's time (ts includes dt0)
        rel = (path - o) @ Rt.T
        ok = rel[:, 2] > -0.45                                              # above about knee height
        if not ok.any():
            return None
        sh = ik.shoulders(st["joint_pos"])
        best = None
        for side, c0 in sh.items():
            d = np.linalg.norm(rel - c0, axis=1)
            d[~ok] = 1e9
            i = int(np.argmin(d))
            if best is None or d[i] < best[0]:
                best = (float(d[i]), i, side)
        if best is None or best[0] > self.ARM_CATCH_R:
            return None
        _, i, side = best
        j = min(len(ts) - 1, i + int(round(self.ARM_LEAD_S / 0.02)))
        q = ik.solve(st["joint_pos"], side, rel[j] if best[0] > 0.2 else rel[i])
        if q is None:
            return None
        out = dict(CATCH_POSE)
        out.update(q)
        return out

    def _shape(self, n, v):
        """The walk command bounded (CMD_MAX; sideways speed traded against turning, CMD_TURN_VY) and slewed from the
        previous step's (CMD_SLEW): the walking skill's rows fall far more often on abrupt, combined commands."""
        v = np.clip(np.asarray(v, float), -np.asarray(self.CMD_MAX), np.asarray(self.CMD_MAX))
        if self.CMD_TURN_VY < 1.0:
            share = abs(v[2]) / max(self.CMD_MAX[2], 1e-6)
            v[1] *= 1.0 - (1.0 - self.CMD_TURN_VY) * share
        if not hasattr(self, "vprev"):
            self.vprev = {}
        if self.walkers[n].loco.step_k > 0:                    # stepping in place after a get-up: ramp from rest
            self.vprev[n] = np.zeros(3)
            return [float(x) for x in v]
        prev = self.vprev.get(n)
        if prev is not None:
            d = np.asarray(self.CMD_SLEW, float) * FC.CONTROL_DT
            v = prev + np.clip(v - prev, -d, d)
        self.vprev[n] = v
        return [float(x) for x in v]

    def _throw_rows(self, n, st, k, t, m, th, extra):
        p = st["pose"]
        me = np.array([p["x"], p["y"]])
        sw, t0 = THROW_SWING, th["t0"]
        want = math.atan2(*(th["aim"] - me)[::-1]) + THROW_AZ
        a = _wrap(want - float(p["yaw"]))
        v_turn = [0.0, 0.0, 0.0]
        if th.get("t1") is None:                        # the wind-up (the arm back) while turning toward the aim;
            gz = abs(float((st.get("gyro") or [0.0, 0.0, 0.0])[2]))    # the forward swing once the heading is
            el = t - t0                                                # within TURN_TOL and the turn has settled
            aim_rel = self.AIM_RELEASE and self.model is not None    # rc-12: the gate starts the swing (or the timeout)
            if el >= sw["wind_s"] - 1e-9 and ((abs(a) < self.TURN_TOL and gz < self.SETTLE_W and not aim_rel)
                                               or el >= sw["wind_s"] + self.SETTLE_MAX_S - 1e-9):
                th.update(t1=t + self.START * FC.CONTROL_DT, twist=float(np.clip(self.TWIST_GAIN * a, -0.6, 0.6)))
            elif el >= sw["wind_s"] - 1e-9 and self._gate(n, st, k, th, t, a):
                pass                                    # rc-12: a swing from here lands near enough the aim
            else:                                       # proportional on the heading, damped by the trunk's turn
                gzs = float((st.get("gyro") or [0.0, 0.0, 0.0])[2])
                wz = self.TURN_K * a - self.TURN_D * gzs
                if abs(a) >= self.TURN_TOL and abs(wz) < self.TURN_MIN and wz * a > 0:
                    wz = math.copysign(self.TURN_MIN, a)
                v_turn = [0.0, 0.0, float(np.clip(wz, -self.TURN_MAX, self.TURN_MAX))]
        t1 = th.get("t1")
        rel = False
        if th.get("rel_t") is not None:                 # rc-13: released, the hand opening: the swing runs on
            t1 = th.get("t1")
        elif t1 is not None and "plan" not in th:       # rc-12: the swing and the release step from the robot simulator
            th["plan"] = self._swing_search(n, st, k, th, t1)
            if th["plan"] is not None and th["plan"]["step"] == 0:
                rel = self._release_now(n, st, k, th, t + self.START * FC.CONTROL_DT - t1)
        elif t1 is not None and th.get("plan"):
            rel = self._release_now(n, st, k, th, t + self.START * FC.CONTROL_DT - t1)
        tw = th.get("twist", 0.0)                       # the heading left over, taken up by the waist
        pose_at = (lambda tt: self._swing_pose(tt, t1, tw, th.get("sh"), t0=th.get("t0"), arm0=th.get("arm0"),
                                               two=th.get("two", False)))
        rows = self._plan(n, st, v_turn if t1 is None else [0.0, 0.0, 0.0], k, m, pose_at, t + self.START * FC.CONTROL_DT)
        if th.get("rel_t") is not None:
            return rows, extra
        if t1 is not None and th.get("plan"):
            if rel:
                extra["release"] = True
                th["rel_t"] = t                           # the throw ends when the ball has left (has_ball false)
            return rows, extra
        # the release from the arm's own state: the shoulder's pitch predicted for the step the release acts (the
        # rows act a control step after the state, the release at once), so the ball leaves at the swing's speed and
        # elevation whatever the delay; by time (RELEASE_BY_TIME) RELEASE_AFTER_S into the forward swing
        jp, jv = st.get("joint_pos"), st.get("joint_vel")
        i = self.idx.get("right_shoulder_pitch_joint")
        short = float(np.hypot(*(th["aim"] - me))) <= self.SHORT_PASS_M
        q_rel = float(np.interp(float(np.hypot(*(th["aim"] - me))), self.Q_REL_D, self.Q_REL_Q))   # the release angle
        #   for the pass's length (11-03 sweep at the x1 timing: -> 0.7 m at 0.0 rad, 1.5 m at -0.2, 1.9 m at -0.4)
        pst = self.pst.get(n)
        if pst is not None and i is not None:        # the simulator's shoulder at the step the rows (and the release) act
            q_now = float(pst["joint_pos"][i])
        else:
            q_now = float(jp[i]) + float(jv[i]) * FC.CONTROL_DT * self.START if (jp and jv and i is not None) else None
        if q_now is not None and jv and i is not None:  # rc-13: the hand lets go HAND_OPEN_S after the command
            q_now += float(jv[i]) * HAND_OPEN_S
        t_act = t + self.START * FC.CONTROL_DT          # the step the release acts at
        hit = False
        if t1 is not None:
            into = t_act - t1
            if self.RELEASE_BY_TIME:
                hit = into >= (self.RELEASE_SHORT_S if short else self.RELEASE_AFTER_S) - 1e-9
            else:
                hit = into >= 0.0 and ((q_now is not None and q_now <= q_rel) or into >= self.RELEASE_LATEST_S - 1e-9)
        if hit:
            extra["release"] = True
            th["rel_t"] = t
            if os.environ.get("FF_THROW_DEBUG"):
                sys.stderr.write(f"throw {n}: twist {th.get('twist', 0.0):+.2f} release {t_act - t1:.2f} s, wind {t1 - t0:.2f} s "
                                 f"into the swing, q {q_now}\n")
        return rows, extra

    # rc-12 (FFCATCH 11-04): the release aimed with the robot simulator (own robot only: no ball state is read). The
    # forward swing is run in the simulator from the robot's own state (joints, attitude, speeds; the walking skill's
    # rows for the legs; the held ball's mass in the hand) for a grid of shoulder targets (the swing's speed) and
    # waist twists (its direction); after each step the hand gives the ball's release (the hand link's velocity, the
    # held ball's centre) and its flight under the drag of the spec's ball the landing at CATCH_Z. The swing and step
    # kept: the landing nearest the aim, plus LATE_COST x the landing's move to the next step (a release a step late
    # costs that). After the wind-up the robot turns toward the aim until it is aligned (the old rule) or until such a
    # swing from where it stands lands within GATE_ERR of the aim (a search every GATE_EVERY steps). During the swing
    # the release fires when the landing of a release now (from the robot's state) is at least as near the aim as the
    # best of the next MPC_H steps in the simulator. MuJoCo computes the sensors and the bodies' speeds at the start of
    # its last 5 ms physics step: the observed gyro and the match's release speed are those of 5 ms before the state.
    AIM_RELEASE = True
    TWIST_OFFS = (-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8)
    SHOULDER_FWD = (-2.45, -2.2, -1.95, -1.7, -1.45, -1.2)
    LATE_COST = 0.3
    GATE_EVERY = 5
    GATE_ERR = 0.1
    MPC_H = 8
    EARLY_OK = 0.15
    AIR_RHO = 1.2

    _ARM_ALL = tuple(f"{sd}_{k}_joint" for sd in ("left", "right")
                     for k in ("shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw"))

    def _swing_pose(self, tt, t1, tw, sh=None, t0=None, arm0=None, two=False):
        sw = THROW_SWING
        if t1 is None or tt < t1 - 1e-9:
            f = dict(sw["back"])
            if two:                                              # the other arm leaves a two-handed hold for the
                f.update(REST_LEFT_ARM)                          # rest (the walking skill's arm otherwise)
            if t0 is not None and tt - t0 < WIND_RAMP_S:       # rc-13: from the hold to the wind-up, not a step
                u = max(0.0, (tt - t0) / WIND_RAMP_S)
                c = arm0 or arm_pose("right", CARRY_ARM)
                for j in list(f):
                    if j in c:
                        f[j] = c[j] + u * (f[j] - c[j])
        else:
            f = dict(sw["fwd"])
            if two:
                f.update(REST_LEFT_ARM)
            if sh is not None:
                f["right_shoulder_pitch_joint"] = float(sh)
            if tt - t1 < sw["elbow_delay_s"] - 1e-9:
                f["right_elbow_pitch_joint"] = sw["back"]["right_elbow_pitch_joint"]
        f["waist_yaw_joint"] = float(np.clip(f.get("waist_yaw_joint", 0.0) + tw, -0.95, 0.95))
        return f

    def _ball_spec(self):
        b = self.spec.get("ball") or {}
        return float(b.get("diameter_m", 0.15)), float(b.get("mass_kg", 0.33)), float(b.get("drag_cd", 0.12))

    def _thrower_model(self):
        """A second robot simulator with the held ball's mass at its place in the throwing hand."""
        tm = getattr(self, "_tmodel", None)
        if tm is None and self.model is not None:
            tm = self._tmodel = ModelPredict(self.body_id)
            m, mj = tm.s.m, tm.mj
            b = m.body(tm.HAND_BODY).id
            m0, mb = float(m.body_mass[b]), self._ball_spec()[1]
            tm.ipos0 = m.body_ipos[b].copy()
            m.body_ipos[b] = (m0 * m.body_ipos[b] + mb * np.asarray(tm.HOLD_POS)) / (m0 + mb)
            m.body_mass[b] = m0 + mb
            mj.mj_setConst(m, tm.s.d)
        return tm

    def _landings(self, P, V):
        """(M, 2): where balls released at P with V (team frame, z up from the turf) come down through CATCH_Z (the
        drag of the spec's ball, 5 ms steps); inf where a ball does not come down through it from above."""
        P, V = np.array(P, float).reshape(-1, 3), np.array(V, float).reshape(-1, 3)
        dia, mass, cd = self._ball_spec()
        kd, dt = 0.5 * self.AIR_RHO * cd * math.pi * (dia / 2.0) ** 2 / mass, 0.005
        out = np.full((len(P), 2), np.inf)
        live = np.ones(len(P), bool)
        g = np.array([0.0, 0.0, -9.81])
        for _ in range(600):
            sp = np.linalg.norm(V, axis=1)[:, None]
            V = V + (g - kd * sp * V) * dt
            Pn = P + V * dt
            down = live & (V[:, 2] < 0) & (Pn[:, 2] <= FC.CATCH_Z)
            cross = down & (P[:, 2] > FC.CATCH_Z)
            if cross.any():
                f = ((P[cross, 2] - FC.CATCH_Z) / np.maximum(P[cross, 2] - Pn[cross, 2], 1e-9))[:, None]
                out[cross] = (P[cross] + f * (Pn[cross] - P[cross]))[:, :2]
            live &= ~down
            P = Pn
            if not live.any():
                break
        return out

    def _miss(self, P, V, aim):
        """(M,): the landings' distances from the aim (inf: no landing)."""
        d = self._landings(P, V) - np.asarray(aim, float)[None, :]
        ok = np.isfinite(d).all(axis=1)
        return np.where(ok, np.linalg.norm(np.where(np.isfinite(d), d, 0.0), axis=1), np.inf)

    def _team_frame(self, st, p, v):
        """A point and a velocity of the simulator's frame (root at x = y = 0, the observed attitude) in the team frame."""
        q = st["trunk_quat"]
        yq = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        pose = st.get("pose") or {}
        a = float(pose.get("yaw", yq)) - yq
        c, s_ = math.cos(a), math.sin(a)
        R = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        return np.array([float(pose.get("x", 0.0)), float(pose.get("y", 0.0)), 0.0]) + R @ p, R @ v

    def _rel_state(self, n, st, k):
        """The state the release acts at (START steps ahead: the simulator's prediction), the row in effect before it
        and the joint speeds and gyro of the step before (the gyro's reading time; only for the observed state)."""
        pst = self.pst.get(n) if self.START else None
        s0 = pst if pst is not None else st
        prev = self.sent[n].get(k + self.START - 1, st.get("row") or st["joint_pos"])
        rates = (getattr(self, "_jv_prev", None), getattr(self, "_gyro_prev", None)) if s0 is st else (None, None)
        return s0, prev, rates

    def _rollout(self, n, k, s0, H, pose_i):
        """H control steps of the thrower's simulator from its set state, each row the walking skill's (standing, from
        the simulator's state; its own state rolled back afterwards) under the arm pose pose_i(i) (i = 0: the row that
        acts first) -> [(position, velocity) of the ball leaving the hand after each physics step] in the team frame
        (rc-13: an opened hand lets go at a physics step, HAND_OPEN_S after its command)."""
        tm = self._thrower_model()
        wk = self.walkers[n]
        keep = (wk._save(), dict(wk.snaps))
        sn = wk.snaps.get(k + self.START - 1)
        if sn is not None:
            wk._load(sn)
        raw = []
        try:
            stt = s0
            for i in range(H):
                for _ in tm.substeps(self._arm(wk.step(stt, [0.0, 0.0, 0.0], head=HEAD_HOLD), pose_i(i))):
                    p, v = tm.release()
                    raw.append((p, v, tm.s.d.xpos[tm._hb].copy(), tm.s.d.xmat[tm._hb].reshape(3, 3).copy()))
                stt = tm.s.state()
        finally:
            wk._load(keep[0])
            wk.snaps = keep[1]
        dt = float(tm.s.dt)
        out = []
        for i, (p, v, _, _) in enumerate(raw):      # rc-13: does the forearm, swinging on, run into the released ball?
            hit = False
            for q in range(1, self.SEP_LOOK + 1):
                if i + q >= len(raw):
                    break
                _, _, o, R = raw[i + q]
                b = R.T @ (p + v * (q * dt) - o)
                hit = hit or self._on_forearm(b)
            pt, vt = self._team_frame(s0, p, v)
            out.append((pt, vt, hit))
        return out

    SEP_LOOK = 8                                  # physics steps after a release checked for the forearm's touch
    SEP_MARGIN = 0.003

    def _on_forearm(self, b):
        """b (the ball's centre in the right hand link): within the ball's half width (its long axis lies along the
        forearm) of the forearm's capsule or the hand sphere (af_scene: the capsule r 0.029 from y -0.055 to
        -0.185, the hand sphere r 0.031 at y -0.216)?"""
        r = math.hypot(b[0], b[2])
        y = float(np.clip(b[1], -0.185, -0.055))
        dc = math.hypot(r, b[1] - y) - 0.029
        dh = float(np.linalg.norm(b - np.array([0.0, -0.216, 0.0]))) - 0.031
        return min(dc, dh) < 0.075 + self.SEP_MARGIN - 0.0

    def _open_lag(self):
        """(physics steps per control step, the opening's lag in physics steps, [(offset, weight)] of its jitter)."""
        tm = self._thrower_model()
        sub = int(tm.s.sub)
        lag = int(round(HAND_OPEN_S / float(tm.s.dt)))
        sd = RELEASE_JITTER_S / float(tm.s.dt)
        offs = [o for o in range(-3, 4)]
        w = np.array([math.exp(-0.5 * (o / sd) ** 2) if sd > 0 else float(o == 0) for o in offs])
        return sub, lag, list(zip(offs, w / w.sum()))

    HIT_COST = 2.0

    def _cmd_miss(self, P, V, aim, n_cmd, hits=None):
        """(n_cmd,): the expected landing miss of a release command sent for each control step 0 .. n_cmd - 1 of a
        rollout (P, V after each physics step: the ball leaves `lag` physics steps after the command's step begins,
        give or take the jitter), and (n_cmd, 2) the nominal landings."""
        sub, lag, jit = self._open_lag()
        miss = self._miss(P, V, aim)
        if hits is not None:                     # a release the forearm runs into: its landing is not this one
            miss = np.where(np.asarray(hits, bool), miss + self.HIT_COST, miss)
        L = self._landings(P, V)
        e = np.zeros(n_cmd)
        nom = np.full((n_cmd, 2), np.inf)
        for c in range(n_cmd):
            i0 = sub * c + lag - 1
            e[c] = sum(wt * miss[min(len(miss) - 1, max(0, i0 + o))] for o, wt in jit)
            nom[c] = L[min(len(L) - 1, i0)]
        return e, nom

    def _gate(self, n, st, k, th, t, a):
        """Still turning after the wind-up: start the swing now if the simulator finds one that lands within GATE_ERR
        of the aim (its twist and step kept as the plan)."""
        if not self.AIM_RELEASE or self.model is None:
            return False
        g = th.get("gate", 0)
        th["gate"] = g + 1
        if g % self.GATE_EVERY:
            return False
        t1 = t + self.START * FC.CONTROL_DT
        trial = dict(th, t1=t1, twist=float(np.clip(self.TWIST_GAIN * a, -0.6, 0.6)))
        plan = self._swing_search(n, st, k, trial, t1)
        if plan is None or plan["err"] > self.GATE_ERR:
            return False
        th.update(trial, plan=plan)
        return True

    def _swing_search(self, n, st, k, th, t1):
        """{twist, sh, step, err}: the swing (shoulder target, waist twist around th's) and its step (from the swing's
        start) whose landing is nearest the aim in the robot simulator (th's twist and sh set); None without a
        simulator or the robot's full state (the shoulder-angle release then)."""
        if not self.AIM_RELEASE or self.model is None or st.get("trunk_quat") is None or st.get("joint_vel") is None:
            return None
        tm = self._thrower_model()
        s0, prev, rates = self._rel_state(n, st, k)
        n_steps = int(round(self.RELEASE_LATEST_S / FC.CONTROL_DT))     # release commands at swing steps 0 .. n_steps
        sub, lag, _ = self._open_lag()
        H = n_steps + 1 + int(math.ceil((lag + 3) / sub))
        E, MV, idx = [], [], []
        tw0 = th.get("twist", 0.0)
        try:
            for sh in self.SHOULDER_FWD:
                for off in self.TWIST_OFFS:
                    tw = float(np.clip(tw0 + off, -1.2, 0.7))
                    tm.set_state(s0, prev, *rates)
                    R = self._rollout(n, k, s0, H, lambda i_: self._swing_pose(t1 + i_ * FC.CONTROL_DT, t1, tw, sh,
                                                                                     two=th.get("two", False)))
                    e, L = self._cmd_miss([r[0] for r in R], [r[1] for r in R], th["aim"], n_steps + 2, [r[2] for r in R])
                    E.append(e)
                    MV.append(np.minimum(np.linalg.norm(np.diff(np.where(np.isfinite(L), L, 1e3), axis=0), axis=1), 9.0))
                    idx.append((sh, tw))
        except Exception as exc:  # noqa: BLE001  (a state the simulator cannot take)
            if os.environ.get("FF_THROW_DEBUG"):
                sys.stderr.write(f"search {n}: no plan ({exc!r})\n")
            return None
        err = np.array(E)[:, :-1]
        cost = err + self.LATE_COST * np.array(MV)                         # move: the landing's to the next step
        c, i = np.unravel_index(int(np.argmin(cost)), cost.shape)
        if not np.isfinite(cost[c, i]):
            return None
        (sh, tw), step = idx[c], int(i)
        th["twist"], th["sh"] = tw, sh
        if os.environ.get("FF_THROW_DEBUG"):
            me = np.array([float(s0["pose"]["x"]), float(s0["pose"]["y"])])
            sys.stderr.write(f"search {n}: aim {np.round(np.asarray(th['aim']) - me, 2)} tw0 {tw0:+.2f} -> sh {sh} tw "
                             f"{tw:+.2f} step {step} err {err[c, i]:.3f}\n")
        return dict(twist=tw, sh=sh, step=step, err=float(err[c, i]))

    def _release_now(self, n, st, k, th, into):
        """Send the release (the hand opens) at this step (the swing `into` seconds old at the step it acts)? rc-13:
        the ball leaves HAND_OPEN_S after the command's step begins: the expected landing of a command now against
        that of a command at each of the next MPC_H steps, all from one rollout of the robot simulator; at the latest
        RELEASE_LATEST_S into the swing; more than two steps before the planned step only within EARLY_OK of the
        aim."""
        j = int(round(into / FC.CONTROL_DT))
        if j < 0:
            return False
        if into >= self.RELEASE_LATEST_S - 1e-9:
            return True
        tm = self._thrower_model()
        step = th["plan"]["step"]
        H = max(1, min(max(self.MPC_H, step - j + 2), int(round(self.RELEASE_LATEST_S / FC.CONTROL_DT)) - j + 1))
        t1, sh, tw = th["t1"], th.get("sh"), th.get("twist", 0.0)
        try:
            s0, prev, rates = self._rel_state(n, st, k)
            tm.set_state(s0, prev, *rates)
            sub, lag, _ = self._open_lag()
            Hr = H + int(math.ceil((lag + 3) / sub))
            R = self._rollout(n, k, s0, Hr, lambda i_: self._swing_pose(t1 + (j + i_) * FC.CONTROL_DT, t1, tw, sh,
                                                                                  two=th.get("two", False)))
            e, _ = self._cmd_miss([r[0] for r in R], [r[1] for r in R], th["aim"], H + 1, [r[2] for r in R])
        except Exception as exc:  # noqa: BLE001
            if os.environ.get("FF_THROW_DEBUG"):
                sys.stderr.write(f"throw {n}: no prediction ({exc!r})\n")
            return j >= step
        if os.environ.get("FF_THROW_DEBUG"):
            sys.stderr.write(f"throw {n}: step {j} (plan {th['plan']['step']} {th['plan']['err']:.3f}) now {e[0]:.3f} "
                             f"best ahead {float(np.min(e[1:])):.3f}\n")
        if not np.isfinite(e[0]) or (j < step - 2 and e[0] > self.EARLY_OK):
            return False                        # not well before the planned step unless already near the aim
        return bool(e[0] <= float(np.min(e[1:])) + 0.02)


    def update_cmds(self, view):
        got, state = self.decide(view)
        for n in self.robots:
            c = got.get(f"{self.team}{n}")
            if c is not None:
                self.cmd[n] = c
        return state

    def act(self, view):
        """In process: one robot per call gets a plan of PLAN_N rows from this step (round robin)."""
        state = view["state"]
        k = int(state.get("step") or 0)
        t = float(state.get("t_sim") or 0.0)
        if k % 5 == 0 or self.step_k < 0:
            state = self.update_cmds(view)
        self.step_k = k
        live = [n for n in self.robots if not (state.get("robots") or {}).get(n, {}).get("injured")]
        if not live:
            return None
        swing = [x for x in live if (self.throw.get(x) or {}).get("t1") is not None]
        if swing:                                  # the forward swing: its release step is every step's
            n = swing[0]
        else:
            n = live[self.rr % len(live)]
            self.rr += 1
        rows, extra = self._rows_for(n, state["robots"][n], k, t, self.PLAN_N)
        return {"type": "traj", "k0": k, "q": [[round(float(x), 5) for x in r] for r in rows], "entity": n, **extra}

    def batch(self, now):
        """One joints act per robot on the field for the step after `now`'s (START = 1: rows for that step)."""
        k = int(now.get("step") or 0)
        t = float(now.get("t_sim") or 0.0)
        acts = []
        for n, st in (now.get("robots") or {}).items():
            if st.get("injured"):
                continue
            rows, extra = self._rows_for(n, st, k, t, 1)
            acts.append({"type": "joints", "q": [round(float(x), 5) for x in rows[0]], "entity": n, **extra})
        return acts

    def _effects(self, rep, k, lags):
        """The batch's effect step from the reply: the rows recorded as sent for the step they acted at (the next
        prediction runs them), and START from the recent lags (the majority)."""
        for r in rep.get("results") or []:
            e = r.get("effect_step")
            n = str(r.get("entity"))
            if e is None or n not in self.sent:
                continue
            e = int(e)
            lags.append(max(0, min(2, e - k)))
            want = k + self.START
            if e != want and want in self.sent[n]:
                self.sent[n][e] = self.sent[n].pop(want)
        if len(lags) >= 10:
            cnt = {}
            for x in lags:
                cnt[x] = cnt.get(x, 0) + 1
            self.START = max(cnt, key=cnt.get)

    def play(self, c):
        """The x1 HTTP loop: a control thread sends one batch of joints acts (every robot) per control step from the
        newest state (the act's reply carries it); a perception thread observes the cameras and runs the playbook
        about every 0.1 s (its own client), updating the robots' commands under a lock."""
        import threading
        import time as _time
        # START: the steps between the state a batch answers and the boundary it takes effect at, measured from the
        # replies (effect_step - the state's step; FREF1 x1 duel 11-03: 0 for 99.6 % of the batches, 1 for the rest):
        # the rows are planned for that step (from the robot simulator's prediction when it is 1 or more)
        self.START = 0
        lags = deque(maxlen=50)
        lock, stop = threading.Lock(), threading.Event()
        cam = isinstance(self, Reference)
        eye = type(c)(c.base, c.seat)

        def think():
            last_t = -1.0
            while not stop.is_set():
                try:
                    v = eye.call("observe", {}) if cam else {"now": eye.call("status")}
                except Exception:  # noqa: BLE001  (a dropped connection: try again)
                    _time.sleep(0.2)
                    continue
                now = v.get("now") or {}
                if now.get("done"):
                    return
                t = float(now.get("t_sim") or 0.0)
                if now.get("world") != "running" or t - last_t < 0.1 - 1e-9:
                    _time.sleep(0.01)
                    continue
                last_t = t
                got, _ = self.decide({"state": now, "observation": v.get("observation") or {}})
                with lock:
                    for n in self.robots:
                        cmd = got.get(f"{self.team}{n}")
                        if cmd is not None:
                            self.cmd[n] = cmd
        th = threading.Thread(target=think, daemon=True)
        th.start()
        last_k, nxt = None, None
        try:
            while True:
                now = nxt if nxt is not None else c.call("status")
                nxt = None
                if now.get("done"):
                    return now
                if now.get("http_status") or now.get("world") is None:
                    _time.sleep(0.05)
                    continue
                if now.get("world") == "frozen":
                    if now.get("phase") == "review" and not (now.get("ready") or {}).get(c.seat):
                        why, plan = self.review(now)
                        c.call("ready", {"why": why, "plan": plan})
                    _time.sleep(0.1)
                    continue
                if now.get("step") == last_k:
                    _time.sleep(0.002)
                    continue
                last_k = int(now.get("step") or 0)
                with lock:
                    acts = self.batch(now)
                if acts:
                    rep = c.act(acts)
                    if not rep.get("http_status") and isinstance(rep.get("now"), dict):
                        nxt = rep["now"]
                    with lock:
                        self._effects(rep, last_k, lags)
        finally:
            stop.set()


class JointReference(JointMixin, Reference):
    def __init__(self, spec, seat, seed=0):
        Reference.__init__(self, spec, seat, seed)
        self._joint_init(spec)


class JointTruthReference(JointMixin, TruthReference):
    def __init__(self, spec, seat, seed=0):
        TruthReference.__init__(self, spec, seat, seed)
        self._joint_init(spec)
