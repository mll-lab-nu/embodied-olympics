"""soccer's built-in players (same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  the Season-1 camera-only reference player (tools/olympiad/soccer/*/solution/cam_player.py) as an
             act(view) player, for any format and seat. It uses only what every player gets: the head-camera tiles
             of the observation, the own robots' state (pose from self-localization, IMU roll/pitch, trunk height),
             the referee's information and the camera model of /spec. Each call:
               1. finds the white ball (soccer-rc-1: white with black pentagons) in each own robot's head camera:
                  white and dark pixels, the parts thicker in both image directions than a field line, goal post or
                  jersey digit would be at that image row (a fraction of the ball's expected size there, from the
                  camera geometry), each such blob checked for the ball's size, fill and a field-coloured ring round
                  it (find_ball; within 0.8 m of the last estimate of the last 2 s the ring may be partly a
                  robot's: a ball at a robot's feet); casts the pixel's ray from the camera pose (trunk pose x IMU roll/pitch x
                  cam_to_trunk) onto the plane z = ball radius and averages the robots' estimates (team frame); the
                  opponents' jerseys (red for team A, blue for team B) the same way on the plane of the trunk;
               2. the GameController states (HSL Law 7.1): ready -> every robot walks to its formation spot (the
                  scripted team's spots), set -> stands still; robot 1 is the goalkeeper (team size 3+: on its line
                  between the ball and the goal centre, clears a ball in its penalty area when it is the nearest);
                  of the field robots the one nearer the ball is the striker, the other guards the line between the
                  ball and its own goal; kick-off, penalty-kick and shoot-out roles from the referee's information
                  (the shoot-out goal: referee.shootout.goal_x); in the team formats (one robot per seat: team,
                  team_match) the seat talks with its teammate only through the team channel (core 0.2.21:
                  message(view)): every 0.2 s its pose and its own latest ball sighting (team frame, with the game
                  time it was seen); it plays with the fresher of its own and its teammate's ball sighting, takes the
                  teammate's reported pose for the roles (the same rule: the robot nearer the ball strikes, the other
                  guards) and falls back to playing as the striker while it has no recent message;
               3. striker: gets behind the ball on the line ball -> aim, lines up 0.3 m behind the spot that puts the
                  ball in the swing kick's strike zone and walks straight in slowly, turns to the aim and kicks (the
                  swing with the foot on its side of the ball; power 1 near the goal, 0.6 farther, 0 for the kick-off's
                  first touch); farther than 7 m from the goal, with an opponent within 1.5 m of the ball and room
                  behind it, the quick push instead; a corner in the shoot-out; keeps clear of the opponents (pushing is a foul); the ball estimate is kept
                  up to 6 s while a robot is too close to see it (the head camera sees the floor from ~0.55 m ahead);
                  without a ball estimate it turns on the spot to look for the ball;
               4. returns ONE act per call (the core's client and in-process loop take one body per call): the robot
                  whose command changed, round robin between the two robots of a team seat.
  Chase      the simple baseline: the reference player with every robot a striker (no division of labour).
  StepReference  the reference with the in-walk kick (style step) instead of the swing in every format (in team_match
             the Reference itself plays the in-walk kick: the format's camera reference, user decision 2026-10-13).
  StepChase  StepReference with every robot a striker (the truth reference's plan; screening variant).
  (RLOpponent, the RL-trained built-in seat that reads the true state, is in rl_seat.py: it imports the simulator.)
  Stand      starts and stands still (a robot that never acts; check policy).
  Random     seeded random walk / stand / kick commands (check policy).
No simulator import: this file runs in the player's container as the task's oracle (numpy + pillow only)."""
from __future__ import annotations

import base64
import io
import json
import math

import numpy as np

# the field (soccer-rc-1: the HSL 2026 M-Field; configure() takes the numbers of the game spec's "pitch" when given)
HALF_L, HALF_W, BALL_R, GOAL_W, CENTER_R = 7.0, 4.5, 0.11, 2.6, 1.5
PEN_MARK, PEN_AREA_L, PEN_AREA_W = 2.0, 3.0, 6.0
N_TEAM, KEEPER = 3, "1"                       # players per team; the goalkeeper's number (None: no goalkeeper)
# where the robots walk in the ready state (team frame, by robot number; soccer.World.KICKOFF_SPOTS):
# (the kicking team's spots, the other team's / a dropped ball's)
KICKOFF_SPOTS = {
    2: ([(-0.32, 0.06), (-3.5, -1.5)], [(-2.1, 0.5), (-4.5, -0.8)]),
    3: ([(-6.55, 0.0), (-0.32, 0.06), (-3.2, -1.6)], [(-6.55, 0.0), (-2.1, 0.5), (-3.6, -1.6)]),
    5: ([(-6.55, 0.0), (-0.32, 0.06), (-2.4, 2.5), (-2.4, -2.3), (-4.3, -0.9)],
        [(-6.55, 0.0), (-2.1, 0.5), (-3.0, 2.6), (-3.0, -2.4), (-4.6, 0.9)]),
}


# the walk command's scale (world soccer-rc-9, game spec robot.walk): [-1, 1] per axis times the walking skill's range;
# the players plan in m/s and rad/s and send walk_api(v)
WALK_LO, WALK_HI = [-1.0, -1.0, -2.0], [3.0, 1.0, 2.0]


def walk_api(v):
    """m/s, m/s, rad/s -> the walk command's [-1, 1] (game spec robot.walk range_min / range_max)"""
    return [round(float(np.clip(x / hi if x >= 0 else -x / lo, -1.0, 1.0)), 3) for x, lo, hi in zip(v, WALK_LO, WALK_HI)]


def configure(spec):
    """The field and team numbers from the game spec (pitch, match), when it has them."""
    global HALF_L, HALF_W, GOAL_W, CENTER_R, PEN_MARK, PEN_AREA_L, PEN_AREA_W, N_TEAM, KEEPER, WALK_LO, WALK_HI
    wk = (spec.get("robot") or {}).get("walk") or {}
    if wk.get("range_min") and wk.get("range_max"):
        WALK_LO, WALK_HI = [float(x) for x in wk["range_min"]], [float(x) for x in wk["range_max"]]
    pt = spec.get("pitch") or {}
    if pt.get("field_length"):
        HALF_L, HALF_W = float(pt["field_length"]) / 2, float(pt["field_width"]) / 2
    GOAL_W = float(pt.get("goal_width", GOAL_W))
    CENTER_R = float(pt.get("centre_circle_radius", CENTER_R))
    PEN_MARK = float(pt.get("penalty_mark_from_goal_line", PEN_MARK))
    pa = pt.get("penalty_area") or {}
    PEN_AREA_L, PEN_AREA_W = float(pa.get("length", PEN_AREA_L)), float(pa.get("width", PEN_AREA_W))
    mt = spec.get("match") or {}
    if mt.get("players_per_team"):
        N_TEAM = int(mt["players_per_team"])
    if "goalkeeper" in mt:
        KEEPER = None if mt["goalkeeper"] is None else str(mt["goalkeeper"])
ZONE_AHEAD, ZONE_RIGHT = 0.32, 0.06           # the swing kick's strike zone centre (/spec robot.strike_zone.swing)
PSO_AIM_Y = 0.9                               # shoot-out: a corner
STAGE_M = 0.30                                # line up this far behind the kick spot, then walk straight in
PUSH_AHEAD, PUSH_RIGHT, CONTEST_M = 0.975, 0.15, 1.5   # the push kick's spot; used with an opponent near the ball
BALL_V_MAX, BALL_PREDICT_S = 8.0, 0.3              # soccer-rc-10: the ball's velocity estimate (cap) and how far ahead
BALL_MEMORY_S, BALL_MEMORY_NEAR_S = 2.0, 6.0  # how long a ball estimate is used; longer when the ball is too close
                                              # to the feet for the head camera (it sees the floor from ~0.55 m on)
LV = dict(vmax=0.8, vlat=0.4, wmax=1.0, pos_tol=0.05, yaw_tol=0.08, shoot_m=7.0)
# the in-walk kick (style step; StepReference), as the scripted levels and the truth reference use it (soccer.STEP):
# line up on the kicking foot's line STEP_STAGE behind the ball (the ball still in the head camera's view, which
# starts ~0.55 m ahead), then send the kick walking in; the kick waits for the step that reaches the ball
STEP_LINE, STEP_STAGE, STEP_LAT_TOL, STEP_YAW_TOL, STEP_V = 0.16, 0.7, 0.06, 0.15, 0.5
TRUNK_TOP_Z = 0.85                            # overhead formats: the height at which a robot's shoulders are seen
# soccer-rc-11 (Chi 2026-10-31): the camera references move the head. A robot tracks the team's ball estimate (the
# predicted ball while the last sighting is at most HEAD_TRACK_S old; its last place up to HEAD_RECALL_S), which puts
# the camera down at a ball near its feet; without one it scans: the waypoints HEAD_SCAN (yaw, pitch; far, then near)
# at HEAD_SCAN_V rad/s, each robot starting at its own waypoint. A head request is sent when it moves by more than
# HEAD_SEND_RAD. REF_HEAD=hold (screening: the head held as up to soccer-rc-10, no look commands)
HEAD_TRACK_S, HEAD_RECALL_S, HEAD_SEND_RAD, HEAD_SCAN_V = 0.5, 1.5, 0.04, 2.5
# the robust fusion of the robots' ball detections (Reference.fuse, HEADLOOK 10-31; REF_FUSE=mean: the plain mean of
# every detection, as up to then): track gate radius (m) + growth per second of track age (the strong kick's 6 m/s),
# the track age beyond which any detection is taken, the group radius, the range weight's d0 (m^2); a first version
# (0.7 m + 2 m/s, 1.0 s) rejected the re-sighted ball after kicks (Athlete vs L1 7 / 18 wins against 16 / 20)
FUSE_ON = __import__("os").environ.get("REF_FUSE", "robust") != "mean"
FUSE_GATE_M, FUSE_GATE_V, FUSE_REACQUIRE_S, FUSE_GROUP_M, FUSE_D0 = 1.0, 6.0, 0.5, 0.6, 0.5
HEAD_SCAN = ((1.0, 0.15), (-1.0, 0.15), (-1.0, 0.7), (1.0, 0.7))
HEAD_OBS_POSE = {"booster_t1_23dof": (0.0, 0.64), "booster_t2": (0.0, 0.325)}   # soccer_scene BODY_WORLD skill_head_obs
# soccer-rc-16 (TEAMFIX 11-02): the team formats (one robot per seat). A teammate's reported pose counts for MATE_RECENT_S
# after its message; its ball sighting replaces the seat's own only when the own one is MATE_BALL_STALE_S old (the own
# sighting is in the robot's own frame: right relative to the robot even while its pose estimate drifts); a detection
# within SELF_BODY_M of the robot's own trunk is its own body (arms, hands, feet with the head pitched down: every one of
# 61 such detections in a 3v3 trace, none of 727 real sightings); the odometry heading's bias (its "gyro drift", ~0.005
# rad/s) is estimated against the state's gyro and taken off the dead-reckoned heading (_calibrate)
MATE_RECENT_S, MATE_BALL_STALE_S, SELF_BODY_M = 1.0, 0.5, 0.22
TEAM_KICK_TOL = (0.15, 0.35)                    # the in-walk kick's line / aim tolerance (m, rad) in the team formats:
                                                # with one robot's own estimates the striker hovered at the staging
                                                # spot (0.06 m / 0.15 rad) until the stuck guard sent it away
BIAS_MIN_S, BIAS_GAP_S = 5.0, 0.1               # the bias estimate: from this much evidence on; steps at most this far
STILL_SETTLE_S, STILL_DQ, STILL_DXY = 1.0, 0.004, 0.002   # without a gyro: rest = for this long, per control step the
                                                # leg joints move less than STILL_DQ (rad), the odometry's position
                                                # less than STILL_DXY (m)


def in_own_area(p, margin=0.0):
    """Inside the own penalty area (the goal included) in the team frame."""
    return p[0] < -(HALF_L - PEN_AREA_L - margin) and abs(p[1]) < PEN_AREA_W / 2 + margin


def ready_spot(r, ref, mine):
    """(xy, face) of robot number r in the ready state (team frame), the spots of soccer.ready_spots."""
    gc = ref.get("game_controller") or {}
    pk = ref.get("penalty_kick")
    if gc.get("set_play") == "penalty_kick" and pk:
        mark = HALF_L - PEN_MARK
        if pk.get("ours"):
            field = sorted([x for x in mine if x != KEEPER],
                           key=lambda x: (float(np.hypot(*(mine[x] - np.array([mark, 0.0])))), x))
            if r == KEEPER:
                return np.array([-HALF_L + 0.45, 0.0]), 0.0
            if field and r == field[0]:
                return np.array([mark - 0.75, 0.16]), 0.0
            rest = [(mark - 2.2, 1.8), (mark - 2.2, -1.8), (mark - 3.2, 0.0), (mark - 3.2, 2.5)]
            return np.array(rest[field.index(r) - 1], float), 0.0
        kp = (pk.get("keeper") or "")[2:] if (pk.get("keeper") or "").startswith("us") else None
        if r == kp:
            return np.array([-HALF_L + 0.15, 0.0]), 0.0
        others = sorted(x for x in mine if x != kp)
        rest = [(-mark + 1.6, 1.8), (-mark + 1.6, -1.8), (-mark + 2.6, 0.0), (-mark + 2.6, 2.5)]
        return np.array(rest[others.index(r)], float), 0.0
    ours = gc.get("kicking_team") == "us"
    spots = KICKOFF_SPOTS.get(N_TEAM, KICKOFF_SPOTS[3])[0 if ours else 1]
    j = min(int(r) - 1, len(spots) - 1)
    return np.array(spots[j], float), 0.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------------------------------------ perception
def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


# ---- the head camera (soccer-rc-11: the head moves; game spec camera.head_chain, robot.head; the state's head) ----
def axis_rot(axis, a):
    """3x3 rotation by angle a (rad) about the unit axis (soccer.axis_rot)"""
    x, y, z = (float(v) for v in axis)
    c, s = math.cos(a), math.sin(a)
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def chain_cam_to_trunk(ch, yaw, pitch):
    """cam_to_trunk (4x4, camera OpenCV -> trunk) at head angles (yaw, pitch) from game spec camera.head_chain"""
    Ry, Rp = np.eye(4), np.eye(4)
    Ry[:3, :3] = axis_rot(ch["yaw_axis"], yaw)
    Rp[:3, :3] = axis_rot(ch["pitch_axis"], pitch)
    return np.asarray(ch["T_trunk_yaw"]) @ Ry @ np.asarray(ch["T_yaw_pitch"]) @ Rp @ np.asarray(ch["T_pitch_cam"])


def look_angles(ch, p, lo, hi):
    """The head angles that put the trunk-frame point p at the image centre, clipped to [lo, hi] (soccer.look_angles)"""
    p = np.asarray(p, float)
    A = np.asarray(ch["T_trunk_yaw"])
    rel = p - A[:3, 3]
    T0 = chain_cam_to_trunk(ch, 0.0, 0.0)
    tilt0 = math.asin(max(-1.0, min(1.0, -T0[2, 2])))
    piv = (A @ np.asarray(ch["T_yaw_pitch"]))[:3, 3]
    hz = float(np.hypot(p[0] - piv[0], p[1] - piv[1]))
    x = np.clip(np.array([math.atan2(rel[1], rel[0]), math.atan2(piv[2] - p[2], max(hz, 1e-3)) - tilt0]), lo, hi)

    def err(a):
        T = chain_cam_to_trunk(ch, a[0], a[1])
        d = T[:3, :3].T @ (p - T[:3, 3])
        return None if d[2] <= 1e-3 else np.array([d[0] / d[2], d[1] / d[2]])
    for _ in range(2):
        e = err(x)
        if e is None or float(np.abs(e).max()) < 1e-4:
            break
        J = np.zeros((2, 2))
        for i in range(2):
            dx = np.zeros(2)
            dx[i] = 1e-4
            e2 = err(x + dx)
            if e2 is None:
                return x
            J[:, i] = (e2 - e) / 1e-4
        if abs(np.linalg.det(J)) < 1e-9:
            break
        x = np.clip(x - np.linalg.solve(J, e), lo, hi)
    return x


def _runs(mask):
    """Length of the run of True each pixel belongs to, along the rows (0 where False)."""
    h, w = mask.shape
    m = np.zeros((h, w + 2), bool)
    m[:, 1:-1] = mask
    d = np.diff(m.astype(np.int8), axis=1)
    out = np.zeros((h, w), np.int32)
    ys, xs = np.nonzero(d == 1)                          # run starts (in each row, in order)
    ye, xe = np.nonzero(d == -1)                         # run ends (exclusive)
    if len(ys) == 0:
        return out
    lens = xe - xs
    flat = np.zeros(h * (w + 1), np.int32)
    idx0 = ys * (w + 1) + xs
    idx1 = ye * (w + 1) + xe
    np.add.at(flat, idx0, lens)
    np.add.at(flat, idx1, -lens)
    out = np.cumsum(flat).reshape(h, w + 1)[:, :w]
    return out * mask


def _components(mask):
    """Connected components (8-connected) of a sparse mask: a list of (ys, xs) arrays (row-run union-find)."""
    h, w = mask.shape
    m = np.zeros((h, w + 2), bool)
    m[:, 1:-1] = mask
    d = np.diff(m.astype(np.int8), axis=1)
    ys, xs = np.nonzero(d == 1)
    ye, xe = np.nonzero(d == -1)
    n = len(ys)
    if n == 0:
        return []
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    row_runs = {}
    for i in range(n):
        row_runs.setdefault(int(ys[i]), []).append(i)
    for y, runs in row_runs.items():
        prev = row_runs.get(y - 1)
        if not prev:
            continue
        j = 0
        for i in runs:                                   # runs in x order; 8-connectivity: touch within 1 px
            a0, a1 = xs[i], xe[i]
            while j < len(prev) and xe[prev[j]] < a0:
                j += 1
            k = j
            while k < len(prev) and xs[prev[k]] <= a1:
                ri, rk = find(i), find(prev[k])
                if ri != rk:
                    par[ri] = rk
                k += 1
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for g in groups.values():
        yy = np.concatenate([np.full(xe[i] - xs[i], ys[i]) for i in g])
        xx = np.concatenate([np.arange(xs[i], xe[i]) for i in g])
        out.append((yy, xx))
    return out


# the white ball (soccer-rc-1: white hexagons, 12 black pentagons) in an image: white and dark pixels, the parts of
# them thick in both image directions (thicker than a field line, a goal post or a jersey digit at that distance:
# a fraction of the ball's expected diameter there), then each thick blob checked for the ball's size and look
GREY_SPREAD, WHITE_MIN, DARK_MAX = 35, 170, 70        # the ball is colourless: max - min channel <= GREY_SPREAD
DEBUG = None                                             # a list: find_ball appends its candidates (tests)
JERSEY_ABOVE, JERSEY_MAX = 2.5, 0.03                      # no jersey within 2.5 r above the ball
RING_GREY_MAX, RING_TURF_MIN, DARK_MIN = 0.4, 0.6, 0.06
PRIOR_S, PRIOR_GATE_M = 2.0, 0.8                         # the tracker: last estimate this recent, gate radius
SMALL_R, SMALL_TURF_BELOW = 0.0, 0.7                     # the small-ball test (off: +1.4 pt recall, +2.2 pt false positives)
MID_MAX = 0.35                                           # the largest share of mid-grey pixels in a ball's middle
CORE_FRAC = 1.1                                          # a core pixel: runs >= CORE_FRAC x the expected radius


def ball_masks(tile):
    """(grey, white, dark): colourless pixels (the ball, lines, posts, robots' metal, the hall), the bright and the
    dark among them; the turf, the sky and the jerseys are coloured."""
    t = tile.astype(np.int16)
    mn, mx = t.min(-1), t.max(-1)
    grey = (mx - mn) <= GREY_SPREAD
    return grey, grey & (mn >= WHITE_MIN), grey & (mx <= DARK_MAX)


def jersey_mask(tile):
    """Team-coloured pixels (red or blue jerseys)."""
    t = tile.astype(np.int32)
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    return ((r > 80) & (g * 100 < 30 * r) & (b * 100 < 35 * r)) | ((b > 80) & (r * 100 < 45 * b) & (g * 100 < 60 * b))


def turf_mask(tile):
    t = tile.astype(np.int16)
    return (t[..., 1] > t[..., 0] + 25) & (t[..., 1] > t[..., 2] + 25)


def _integral(m):
    out = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int32)
    out[1:, 1:] = np.cumsum(np.cumsum(m, 0, dtype=np.int32), 1)
    return out


def _box(I, v, us, a, H, W):
    """Sums of the mask of integral I over the boxes [v-a, v+a] x [u-a, u+a] (clipped) for the columns us; areas."""
    y0, y1 = max(0, v - a), min(H, v + a + 1)
    x0, x1 = np.clip(us - a, 0, W), np.clip(us + a + 1, 0, W)
    s = I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]
    return s, (y1 - y0) * (x1 - x0)


def _rect(I, y0, y1, x0, x1):
    """Sums of the mask of integral I over rows [y0, y1) and columns [x0, x1) (arrays of columns), and areas."""
    s = I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]
    return s, np.maximum((y1 - y0) * (x1 - x0), 1)


def find_ball(tile, radius_at=None, valid=None, near_prior=None):
    """(u, v, n) of the ball's centre in a tile, or None: find_ball_rows' result, computed for every candidate pixel at
    once (soccer-rc-10, x1: ~10x faster; the same tests, thresholds and order, identical results:
    tests/test_soccer_hsl.py and the frames check of review doc realtime1). A search over the fixed radii (radius_at
    None) or the small-ball test (SMALL_R > 0) goes the row by row way."""
    if radius_at is None or SMALL_R > 0:
        return find_ball_rows(tile, radius_at, valid, near_prior)
    H, W = tile.shape[:2]
    cand, white, dark = ball_masks(tile)
    if not white.any():
        return None
    # the rows with an expected radius (the camera geometry; beyond ~10 m the ball is a few pixels: not looked for)
    rr = np.array([radius_at(v + 0.5) or 0.0 for v in range(H)], float)
    # near a white pixel: the columns with white in rows v-2 .. v+2
    cw = np.zeros((H + 1, W), np.int32)
    cw[1:] = np.cumsum(white, 0, dtype=np.int32)
    vv = np.arange(H)
    band = cw[np.minimum(H, vv + 3)] - cw[np.maximum(0, vv - 2)]
    A = np.maximum(1, np.rint(0.65 * rr)).astype(np.int64)
    rowok = (rr >= 2.2) & (vv - A >= 0) & (vv + A < H)
    V, U = np.nonzero((band > 0) & rowok[:, None])
    if not len(V):
        return None
    Ic, Iw, Id, Ig = _integral(cand), _integral(white), _integral(dark), _integral(turf_mask(tile))
    Im = _integral(cand & ~white & ~dark)
    Ij = _integral(jersey_mask(tile))
    r, a = rr[V], A[V]
    b1 = np.maximum(a + 1, np.rint(1.35 * r).astype(np.int64))
    b2 = np.maximum(a + 2, np.rint(1.8 * r).astype(np.int64))

    def box(I, h):
        y0, y1 = np.maximum(0, V - h), np.minimum(H, V + h + 1)
        x0, x1 = np.clip(U - h, 0, W), np.clip(U + h + 1, 0, W)
        return I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0], (y1 - y0) * (x1 - x0)

    sc, n1 = box(Ic, a)
    sw, _ = box(Iw, a)
    sd, _ = box(Id, a)
    n1 = np.maximum(n1, 1)
    fc, fw, fd = sc / n1, sw / n1, sd / n1
    sm, _ = box(Im, a)
    fm = sm / n1
    ok = (fc >= np.where(r >= 3.5, 0.85, 0.7)) & (fw >= 0.2) & (fd <= 0.5) & \
        (fm <= np.where(r >= 7.0, MID_MAX, np.where(r >= 4.0, 0.6, 0.7)))
    ok &= (r < 4.0) | (fd >= DARK_MIN)
    inner_weak = ok if near_prior is not None else np.zeros_like(ok)
    inner = ok.copy()
    c2, n2 = box(Ic, b2)
    c1, m1 = box(Ic, b1)
    g2, _ = box(Ig, b2)
    g1, _ = box(Ig, b1)
    na = np.maximum(n2 - m1, 1)
    rw, rg = (c2 - c1) / na, (g2 - g1) / na
    strong = (r >= 4.0) & (fd >= 0.15) & (fw >= 0.3) & (fm <= 0.35)
    ring_ok = np.where(strong, (rw <= 0.65) & (rg >= 0.15), (rw <= RING_GREY_MAX) & (rg >= RING_TURF_MIN))
    weak_ok = inner_weak & (rw <= 0.7) & (rg >= 0.25)
    ring_ok &= inner
    ok = ring_ok | weak_ok
    hb = np.maximum(2, np.rint(JERSEY_ABOVE * r).astype(np.int64))
    y0 = np.maximum(0, V - hb)
    x0, x1 = np.clip(U - b1, 0, W), np.clip(U + b1 + 1, 0, W)
    sj = Ij[V, x1] - Ij[y0, x1] - Ij[V, x0] + Ij[y0, x0]
    fj = sj / np.maximum((V - y0) * (x1 - x0), 1)
    ok &= fj <= JERSEY_MAX
    if not ok.any():
        return None
    score = fc + 0.5 * fw - rw + 0.5 * rg + np.where((fd > 0.03) & (fd < 0.4), 0.15, 0.0) - \
        np.where(ring_ok, 0.0, 0.3)
    found = [(float(score[j]), int(U[j]), int(V[j]), float(r[j]), bool(ring_ok[j])) for j in np.nonzero(ok)[0]]
    return _pick_ball(found, cand, valid, near_prior, H, W)


def _pick_ball(found, cand, valid, near_prior, H, W):
    """The best candidate (score, u, v, r, strict) -> its centre: the candidates passing the ring test first, then
    the tracker's (within the gate only); the centre of the colourless pixels within 1.1 r."""
    found.sort(key=lambda x: (-x[0], x[2], x[1]))
    best = None
    for strict in (True, False):
        for c in (c for c in found if c[4] == strict):
            if not strict and not near_prior(c[1] + 0.5, c[2] + 0.5):
                continue
            if valid is None or valid(c[1] + 0.5, c[2] + 0.5):
                best = c
                break
        if best is not None:
            break
    if best is None:
        return None
    _, u0, v0, r, _ = best
    R = int(np.ceil(1.1 * r))
    y0, y1, x0, x1 = max(0, v0 - R), min(H, v0 + R + 1), max(0, u0 - R), min(W, u0 + R + 1)
    yy, xx = np.nonzero(cand[y0:y1, x0:x1])
    sel = (yy + y0 - v0) ** 2 + (xx + x0 - u0) ** 2 <= R * R
    if sel.sum() < 3:
        return float(u0) + 0.5, float(v0) + 0.5, 0
    return float(xx[sel].mean() + x0) + 0.5, float(yy[sel].mean() + y0) + 0.5, int(sel.sum())


def find_ball_rows(tile, radius_at=None, valid=None, near_prior=None):
    """(u, v, n) of the ball's centre in a tile, or None. radius_at(v) -> the ball's expected radius in pixels if
    its centre were at image row v (from the camera geometry); None: any radius from 2 to 30 px is tried.

    A disk test at every candidate pixel (integral images): the inner box (half size 0.65 r) nearly all colourless
    (the ball has no colour; the turf, sky and jerseys have), partly white, with some black (the pentagons, when the
    ball is near enough to show them), and the ring around it (1.35 r to 1.8 r) mostly NOT colourless (the ball lies
    on the turf). A field line or a jersey digit fails the inner box (too thin), a goal's floor, a robot's metal or
    the hall fail the ring or the white share."""
    H, W = tile.shape[:2]
    cand, white, dark = ball_masks(tile)
    if not white.any():
        return None
    Ic, Iw, Id, Ig = _integral(cand), _integral(white), _integral(dark), _integral(turf_mask(tile))
    Im = _integral(cand & ~white & ~dark)
    Ij = _integral(jersey_mask(tile))
    found = []
    radii = None if radius_at is not None else (2.5, 4.0, 6.0, 9.0, 13.0, 19.0, 28.0)
    for v in range(H):
        rs = radii
        if rs is None:
            r = radius_at(v + 0.5)
            if not r or r < 2.2:                         # beyond ~10 m the ball is a few pixels: not looked for
                continue
            rs = (r,)
        lo, hi = max(0, v - 2), min(H, v + 3)
        cols = np.nonzero(white[lo:hi].any(0))[0]        # near a white pixel
        if len(cols) == 0:
            continue
        for r in rs:
            a = max(1, int(round(0.65 * r)))
            b1, b2 = max(a + 1, int(round(1.35 * r))), max(a + 2, int(round(1.8 * r)))
            if v - a < 0 or v + a >= H:
                continue
            sc, n1 = _box(Ic, v, cols, a, H, W)
            sw, _ = _box(Iw, v, cols, a, H, W)
            sd, _ = _box(Id, v, cols, a, H, W)
            n1 = np.maximum(n1, 1)
            fc, fw, fd = sc / n1, sw / n1, sd / n1
            sm, _ = _box(Im, v, cols, a, H, W)
            fm = sm / n1                                 # mid-grey: a robot's metal (the ball: white + black)
            # thresholds by size: a small ball's edge pixels mix with the turf, its shading turns mid-grey
            ok = (fc >= (0.85 if r >= 3.5 else 0.7)) & (fw >= 0.2) & (fd <= 0.5) & \
                (fm <= (MID_MAX if r >= 7.0 else 0.6 if r >= 4.0 else 0.7))
            if r >= 4.0:                                 # near enough to show the black pentagons
                ok &= fd >= DARK_MIN
            # the tracker's gate (near_prior): the same inner test (relaxing it too: +0.6 pt recall, +0.7 pt false
            # positives on the truth-labelled frames), only the ring may be partly a robot's (below)
            inner_weak = ok if near_prior is not None else np.zeros_like(ok)
            if not (ok | inner_weak).any():
                continue
            inner = ok.copy()
            c2, n2 = _box(Ic, v, cols, b2, H, W)
            c1, m1 = _box(Ic, v, cols, b1, H, W)
            g2, _ = _box(Ig, v, cols, b2, H, W)
            g1, _ = _box(Ig, v, cols, b1, H, W)
            na = np.maximum(n2 - m1, 1)
            rw, rg = (c2 - c1) / na, (g2 - g1) / na
            # on the turf, not in a robot, a goal or the hall; a ball showing its pattern clearly (white and black,
            # little mid-grey) may lie against a robot's feet (the ring then partly grey)
            strong = (r >= 4.0) & (fd >= 0.15) & (fw >= 0.3) & (fm <= 0.35)
            ring_ok = np.where(strong, (rw <= 0.65) & (rg >= 0.15), (rw <= RING_GREY_MAX) & (rg >= RING_TURF_MIN))
            small_ok = np.zeros_like(ring_ok)
            if r < SMALL_R:
                # the small ball (6-10 m: 2-4 px radius) beside a robot's feet: its ring is partly the robot. Instead:
                # turf right below it (the robot stands behind or beside, not in front of the ball in the image), no
                # white column above it (a goal post), compact and white
                ly0, ly1 = min(H, v + b1), min(H, v + b2 + 1)
                tl, nl = _rect(Ig, ly0, ly1, np.clip(cols - b2, 0, W), np.clip(cols + b2 + 1, 0, W))
                ay0, ay1 = max(0, v - int(round(3 * r))), max(0, v - b1)
                wa, na_ = _rect(Iw, ay0, ay1, np.clip(cols - 1, 0, W), np.clip(cols + 2, 0, W))   # a 3 px strip
                small_ok = (tl / nl >= SMALL_TURF_BELOW) & (wa / na_ <= 0.15) & (fw >= 0.3) & (fc >= 0.75) & \
                    (ly1 > ly0) & (ay1 > ay0)
            # near where the ball was last seen (near_prior(u, v): the tracker's gate), a ring partly taken by a robot
            # standing at the ball is accepted too
            weak_ok = inner_weak & (rw <= 0.7) & (rg >= 0.25)
            ring_ok &= inner
            small_ok &= inner
            ok = ring_ok | small_ok | weak_ok
            if not ok.any():
                continue
            # a jersey just above: a robot's hip or thigh plate, not the ball (a robot behind the ball shows its
            # jersey higher up: the ball is 0.22 m, a T1's jersey starts ~0.6 m above the turf)
            hb = max(2, int(round(JERSEY_ABOVE * r)))
            y0 = max(0, v - hb)
            x0, x1 = np.clip(cols - b1, 0, W), np.clip(cols + b1 + 1, 0, W)
            sj = Ij[v, x1] - Ij[y0, x1] - Ij[v, x0] + Ij[y0, x0]
            fj = sj / np.maximum((v - y0) * (x1 - x0), 1)
            if DEBUG is not None:
                for j in np.nonzero(ok)[0]:
                    DEBUG.append(dict(u=int(cols[j]), v=v, r=r, fc=fc[j], fw=fw[j], fd=fd[j], fm=fm[j], rw=rw[j], rg=rg[j],
                                      fj=fj[j]))
            ok &= fj <= JERSEY_MAX
            if not ok.any():
                continue
            score = fc + 0.5 * fw - rw + 0.5 * rg + np.where((fd > 0.03) & (fd < 0.4), 0.15, 0.0) - \
                np.where(ring_ok, 0.0, 0.3)
            for j in np.nonzero(ok)[0]:
                found.append((float(score[j]), int(cols[j]), v, r, bool(ring_ok[j] or small_ok[j])))
    if not found:
        return None
    found.sort(key=lambda x: (-x[0], x[2], x[1]))
    best = None
    for strict in (True, False):                         # the candidates passing the ring test, then the tracker's
        for c in (c for c in found if c[4] == strict):   # (within the gate only)
            if not strict and not near_prior(c[1] + 0.5, c[2] + 0.5):
                continue
            if valid is None or valid(c[1] + 0.5, c[2] + 0.5):
                best = c
                break
        if best is not None:
            break
    if best is None:
        return None
    _, u0, v0, r, _ = best
    R = int(np.ceil(1.1 * r))
    y0, y1, x0, x1 = max(0, v0 - R), min(H, v0 + R + 1), max(0, u0 - R), min(W, u0 + R + 1)
    yy, xx = np.nonzero(cand[y0:y1, x0:x1])
    sel = (yy + y0 - v0) ** 2 + (xx + x0 - u0) ** 2 <= R * R
    if sel.sum() < 3:
        return float(u0) + 0.5, float(v0) + 0.5, 0
    if DEBUG is not None:
        DEBUG.append(dict(u=u0, v=v0, r=r, score=best[0]))
    return float(xx[sel].mean() + x0) + 0.5, float(yy[sel].mean() + y0) + 0.5, int(sel.sum())


def ball_on_pitch(b):
    """A ground point where the ball can be in play: on the field or its border strip, not behind a goal line
    between the posts (inside a goal: the goal's floor and posts look like the ball's white)."""
    return b is not None and not (abs(b[0]) > HALF_L + 0.05 and abs(b[1]) < GOAL_W / 2 + 0.3)


REF_CAM = __import__("os").environ.get("REF_CAM", "state")   # screening: "hold" = the camera assumed at the hold
                                                              # (as up to soccer-rc-10), whatever the head does


def cam_of(st, C):
    """The camera -> trunk transform of a robot's state: its head's cam_to_trunk at that step (soccer-rc-11: the head
    moves), else the game spec's C"""
    h = st.get("head") or {}
    return np.asarray(h["cam_to_trunk"], float) if h.get("cam_to_trunk") is not None and REF_CAM == "state" else C


def expected_radius_fn(st, K, C):
    """radius_at(v) for a head-camera tile: the ball's radius in pixels if its centre (at height BALL_R) were seen
    at image row v in the middle column (None above the horizon)."""
    C = cam_of(st, C)
    p = st["pose"]
    R = rot(st["imu"]["roll"], st["imu"]["pitch"], p["yaw"])
    o = np.array([p["x"], p["y"], st["trunk_height"]]) + R @ C[:3, 3]
    f = K[0][0]
    cache = {}

    def fn(v):
        key = int(v)
        if key in cache:
            return cache[key]
        d = R @ (C[:3, :3] @ np.array([0.0, (v - K[1][2]) / K[1][1], 1.0]))
        out = None
        if d[2] < -1e-3:
            t = (BALL_R - o[2]) / d[2]
            rng = t * float(np.linalg.norm(d))
            if 0 < rng < 25:
                out = f * BALL_R / rng
        cache[key] = out
        return out
    return fn


def find_robots(tile, colour):
    """Image positions (u, v, n) of the trunks of one team's jerseys (colour 'red' or 'blue'): columns of matching
    pixels grouped into blobs."""
    r = tile[..., 0].astype(np.int32)
    g = tile[..., 1].astype(np.int32)
    b = tile[..., 2].astype(np.int32)
    if colour == "red":
        m = (r > 80) & (g * 100 < 21 * r) & (b * 100 < 25 * r)
    else:
        m = (b > 80) & (r * 100 < 40 * b) & (g * 100 < 55 * b)
    cols = m.sum(axis=0)
    out, x = [], 0
    n = len(cols)
    while x < n:
        if cols[x] == 0:
            x += 1
            continue
        x0 = x
        while x < n and cols[x:x + 6].any():
            x += 1
        blob = m[:, x0:x]
        if blob.sum() >= 25:
            ys, xs = np.nonzero(blob)
            out.append((float(xs.mean() + x0) + 0.5, float(ys.mean()) + 0.5, int(blob.sum())))
    return out


def ball_from_pixel(u, v, st, K, C, z=BALL_R):
    C = cam_of(st, C)
    p = st["pose"]
    R = rot(st["imu"]["roll"], st["imu"]["pitch"], p["yaw"])
    o = np.array([p["x"], p["y"], st["trunk_height"]]) + R @ C[:3, 3]
    d = R @ (C[:3, :3] @ np.array([(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1.0]))
    if d[2] > -1e-3:
        return None
    t = (z - o[2]) / d[2]
    b = o + t * d
    if t <= 0 or t > 20 or abs(b[0]) > HALF_L + 0.5 or abs(b[1]) > HALF_W + 0.5:
        return None
    return b[:2]


# ------------------------------------------------------------------------------------------------ planning
def go(me, tgt, face=None, slow=False, others=(), opps=()):
    p, yaw = np.array([me["pose"]["x"], me["pose"]["y"]]), me["pose"]["yaw"]
    tgt = np.array([np.clip(tgt[0], -HALF_L + 0.25, HALF_L - 0.25), np.clip(tgt[1], -HALF_W + 0.25, HALF_W - 0.25)])
    e = tgt - p
    dist = float(np.hypot(*e))
    if face is None:
        face = math.atan2(e[1], e[0]) if dist > 0.25 else yaw
    elif dist > 0.8:
        face = math.atan2(e[1], e[0])
    v = 1.6 * e
    for o in others:
        rel = p - o
        dd = float(np.hypot(*rel))
        if 1e-6 < dd < 0.75:
            v += 1.2 * (0.75 - dd) / 0.75 * rel / dd
    for o in opps:                                       # keep clear of opponents (pushing is a foul)
        rel = p - o
        dd = float(np.hypot(*rel))
        if 1e-6 < dd < 0.85:
            v += 1.4 * (0.85 - dd) / 0.85 * rel / dd
    vmax = 0.15 if slow else LV["vmax"]
    sp = float(np.hypot(*v))
    if sp > vmax:
        v *= vmax / sp
    for o in opps:                                       # never walk into an opponent at the robot (pushing is a
        rel = o - p                                      # removal penalty that grows with every team offence)
        dd = float(np.hypot(*rel))
        if 1e-6 < dd < 0.75:
            n = rel / dd
            toward = float(np.dot(v, n))
            if toward > 0:
                v = v - toward * n
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = c * v[0] + s * v[1], -s * v[0] + c * v[1]
    err = wrap(face - yaw)
    if abs(err) > 0.9:
        vx *= 0.3
        vy *= 0.3
    vx = float(np.clip(vx, -0.5 * vmax, vmax))
    vy = float(np.clip(vy, -LV["vlat"], LV["vlat"]))
    wz = float(np.clip(1.8 * err, -LV["wmax"], LV["wmax"]))
    if abs(vx) < 0.04 and abs(vy) < 0.04 and abs(wz) < 0.06:
        return dict(type="stand")
    return dict(type="walk", v=walk_api([vx, vy, wz]))


def kick_spot(ball, aim):
    u = aim - ball
    u /= max(np.hypot(*u), 1e-6)
    left = np.array([-u[1], u[0]])
    return ball - ZONE_AHEAD * u + ZONE_RIGHT * left, u, left


def choose_aim(ball, aim):
    """The goal if the kick spot behind the ball is on the pitch; else a target that keeps the ball going forward
    (a post, the penalty spot area, ahead of the ball); None if no kick spot is reachable (the ball at a board)."""
    for a in (aim, (HALF_L, 0.8), (HALF_L, -0.8), (HALF_L - 1.5, 0.0), (min(ball[0] + 2.0, HALF_L - 1.0), 0.0),
              (ball[0] + 1.5, 0.3 * ball[1]), (ball[0] + 1.5, ball[1]), (ball[0] + 1.0, ball[1] - 0.6 * np.sign(ball[1])),
              (ball[0] + 0.3, 0.0), (ball[0], 0.0)):
        a = np.array(a, float)
        P, u, _ = kick_spot(ball, a)
        if abs(P[0]) <= HALF_L - 0.25 and abs(P[1]) <= HALF_W - 0.25 and np.hypot(*(a - ball)) > 0.3:
            return a
    return None


def striker(me, ball, aim, power_far=0.6, first_touch=False, others=(), opps=(), fixed=False):
    p, yaw = np.array([me["pose"]["x"], me["pose"]["y"]]), me["pose"]["yaw"]
    if not fixed:
        aim = choose_aim(ball, aim)
        if aim is None:                                    # no kick spot: push the ball towards the middle
            c = -ball / max(np.hypot(*ball), 1e-6)
            return go(me, ball + 0.5 * c, face=math.atan2(c[1], c[0]), others=others)
    P, u, left = kick_spot(ball, aim)
    rel = p - ball
    face = math.atan2(u[1], u[0])
    behind, lat = float(np.dot(rel, u)), float(np.dot(rel, left))
    zr, foot = ZONE_RIGHT, "right"
    if lat < -0.03:                                      # on the ball's right: the left foot (the zone mirrored)
        zr, foot = -ZONE_RIGHT, "left"
        P = ball - ZONE_AHEAD * u + zr * left
    if behind > -0.2:                                    # not behind the ball: go round it
        side = 1.0 if lat >= 0 else -1.0
        rr = 0.9 if ball[0] < -HALF_L + 3.0 else 0.75     # wider near the own goal (no own goals on the way round)
        tgt = ball - rr * u + side * rr * left
        return go(me, tgt, face=face if np.hypot(*(p - tgt)) < 0.8 else None, others=others, opps=opps)
    if not fixed and not first_touch and behind < -0.6 and any(np.hypot(*(o - ball)) < CONTEST_M for o in opps) \
            and float(np.hypot(*(np.array([HALF_L, 0.0]) - ball))) > LV["shoot_m"]:
        # far from the goal, an opponent near the ball and room behind it: the quick push (no 2.5 s on one leg beside
        # an opponent); near the goal the swing (a kicked ball is harder to stop than a poke)
        Pp = ball - PUSH_AHEAD * u + PUSH_RIGHT * left
        ep = Pp - p
        if np.hypot(*ep) < 0.10 and abs(wrap(face - yaw)) < 0.12:
            return dict(type="kick", power=1.0, style="push")
        if np.hypot(*ep) < 0.5:
            return go(me, Pp, face=face, others=others)
    e = P - p
    contested = any(np.hypot(*(o - ball)) < 1.1 for o in opps)
    tol, ytol = (0.08, 0.12) if contested else (LV["pos_tol"], LV["yaw_tol"])
    if np.hypot(*e) < tol and abs(wrap(face - yaw)) < ytol:
        power = 1.0 if float(np.hypot(*(np.array([HALF_L, 0.0]) - ball))) < LV["shoot_m"] else power_far
        cmd = dict(type="kick", power=0.0 if first_touch else power)
        if foot != "right":
            cmd["foot"] = foot
        return cmd
    # an opponent at the ball lining up its kick, and the robot close behind the ball: press the ball (step onto it
    # from behind; a ball that moves calls the opponent's swing off), the scripted team's press
    if not fixed and not first_touch and behind < -0.2 and np.hypot(*rel) < 1.4 \
            and any(np.hypot(*(o - ball)) < 0.7 for o in opps):
        return go(me, ball - 0.2 * u, face=face, others=others)
    # otherwise an opponent right at the robot is always avoided (walking into it is pushing: a removal penalty that
    # grows with every team offence; go() never walks towards an opponent within 0.75 m)
    close = [o for o in opps if np.hypot(*(o - p)) < 0.75]
    if abs(lat - zr) > 0.10 or behind > -(ZONE_AHEAD - 0.05):   # off the line or too close: line up
        return go(me, ball - (ZONE_AHEAD + STAGE_M) * u + zr * left, face=face, others=others,
                  opps=[o for o in opps if np.hypot(*(o - ball)) > 0.6] + close)
    # then straight in, slowly; near the ball only the opponents right at the robot are avoided (the ball is between)
    return go(me, P, face=face, slow=np.hypot(*e) < 0.4, others=others,
              opps=([o for o in opps if np.hypot(*(o - ball)) > 0.6] if np.hypot(*e) > 0.4 else []) + close)


def step_striker(me, ball, aim, power_far=0.6, first_touch=False, others=(), opps=(), fixed=False,
                 lat_tol=STEP_LAT_TOL, yaw_tol=STEP_YAW_TOL):
    """The striker with the in-walk kick: behind the ball on the kicking foot's line, then kick walking in (within
    lat_tol of the line and yaw_tol of the aim; soccer-rc-16: the team formats' reference takes TEAM_KICK_TOL)."""
    p, yaw = np.array([me["pose"]["x"], me["pose"]["y"]]), me["pose"]["yaw"]
    if not fixed:
        aim = choose_aim(ball, aim)
        if aim is None:
            c = -ball / max(np.hypot(*ball), 1e-6)
            return go(me, ball + 0.5 * c, face=math.atan2(c[1], c[0]), others=others)
    u = aim - ball
    u /= max(np.hypot(*u), 1e-6)
    left = np.array([-u[1], u[0]])
    rel = p - ball
    face = math.atan2(u[1], u[0])
    behind, lat = float(np.dot(rel, u)), float(np.dot(rel, left))
    foot, ry = ("right", STEP_LINE) if lat >= 0 else ("left", -STEP_LINE)
    err = wrap(face - yaw)
    if not fixed and not first_touch and behind < -0.2 and np.hypot(*rel) < 1.4 \
            and any(np.hypot(*(o - ball)) < 0.7 for o in opps):
        return go(me, ball - 0.2 * u, face=face, others=others)          # press an opponent at the ball
    if -STEP_STAGE - 0.25 < behind < -0.35 and abs(lat - ry) < lat_tol and abs(err) < yaw_tol:
        power = 1.0 if float(np.hypot(*(np.array([HALF_L, 0.0]) - ball))) < LV["shoot_m"] else power_far
        c, s_ = math.cos(yaw), math.sin(yaw)
        vy = float(np.clip(1.5 * (ry - lat) * float(-s_ * left[0] + c * left[1]), -LV["vlat"], LV["vlat"]))
        cmd = dict(type="kick", style="step", power=0.0 if first_touch else power,
                   v=[STEP_V, round(vy, 3), round(float(np.clip(1.8 * err, -LV["wmax"], LV["wmax"])), 3)])
        if foot != "right":
            cmd["foot"] = foot
        return cmd
    if behind > -0.2:                                    # not behind the ball: go round it
        side = 1.0 if lat >= 0 else -1.0
        rr = 0.9 if ball[0] < -HALF_L + 3.0 else 0.75
        tgt = ball - rr * u + side * rr * left
        return go(me, tgt, face=face if np.hypot(*(p - tgt)) < 0.8 else None, others=others, opps=opps)
    Ps = ball - STEP_STAGE * u + ry * left
    close = [o for o in opps if np.hypot(*(o - p)) < 0.75]
    return go(me, Ps, face=face, slow=np.hypot(*(Ps - p)) < 0.3, others=others,
              opps=[o for o in opps if np.hypot(*(o - ball)) > 0.6] + close)


def overhead_ground(cam, u, v, z):
    """The point (team frame) at height z seen at pixel (u, v) of an overhead camera (game spec camera.overhead)."""
    pos, look, up = (np.array(cam[k], float) for k in ("pos", "lookat", "up"))
    fwd = (look - pos) / np.linalg.norm(look - pos)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    f = float(cam["focal_px"])
    ray = fwd + right * (u - cam["width"] / 2) / f - upv * (v - cam["height"] / 2) / f
    t = (z - pos[2]) / ray[2]
    return (pos + t * ray)[:2]


def find_blobs(tile, colour, min_px=40, radius=30.0):
    """(u, v, n) of the blobs of a team colour seen from above (greedy clustering of the matching pixels)."""
    r = tile[..., 0].astype(np.int32)
    g = tile[..., 1].astype(np.int32)
    b = tile[..., 2].astype(np.int32)
    if colour == "red":
        m = (r > 80) & (g * 100 < 21 * r) & (b * 100 < 25 * r)
    else:
        m = (b > 80) & (r * 100 < 40 * b) & (g * 100 < 55 * b)
    ys, xs = np.nonzero(m[::2, ::2])
    cl = []                                              # [sum_x, sum_y, n]
    for x, y in zip(xs * 2.0, ys * 2.0):
        for c in cl:
            if abs(c[0] / c[2] - x) < radius and abs(c[1] / c[2] - y) < radius:
                c[0] += x
                c[1] += y
                c[2] += 1
                break
        else:
            cl.append([x, y, 1])
    return [(c[0] / c[2] + 1.0, c[1] / c[2] + 1.0, 4 * c[2]) for c in cl if 4 * c[2] >= min_px]


def search(me):
    return dict(type="walk", v=walk_api([0.0, 0.0, 0.6]))


def image_of(obs):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))


# ------------------------------------------------------------------------------------------------ the tile workers
# LATEACT 11-01: the x1 camera thread's tiles (frame decoding and detection) run in worker processes. In threads
# they shared the seat process's GIL with the control thread, which then waited for it in the middle of its planning
# (planning wall time far above its CPU time): the batch missed the boundary of the step it was planned for. The
# workers are forked once, before the camera thread starts, and inherit the player (perceive_tile reads only the
# camera geometry and colours fixed at construction). REF_TILES=threads: the threads (screening only).
_TILE_PLAYER = None


def _tile_work(job):
    """In a worker: decode the frame, cut this robot's tile, detect (the parent process does neither)."""
    png, (y, h, x, w), st, prior = job
    img = image_of({"image_png_b64": png})
    return _TILE_PLAYER.perceive_tile(st, np.ascontiguousarray(img[y:y + h, x:x + w]), prior)


def tile_processes(player, n):
    """A pool of n forked worker processes running player.perceive_tile (None where fork is unavailable)."""
    global _TILE_PLAYER
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        return None
    _TILE_PLAYER = player
    pool = ProcessPoolExecutor(n, mp_context=ctx)
    try:
        list(pool.map(_noop, range(n)))                 # fork every worker now (fork context: all at the first job)
    except Exception:  # noqa: BLE001
        pool.shutdown(wait=False, cancel_futures=True)
        return None
    pool.procs = True
    return pool


def _noop(x):
    return x


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def gyro_heading(yaw0, tilt0, gyro0, tilt1, gyro1, dt):
    """soccer-rc-16: the heading after dt from heading yaw0, the attitude turned by the body rates (the mean of the two
    gyro readings, trunk frame): the robot's attitude was q_z(yaw0) * tilt0 (tilt: the attitude without its yaw, as
    the decentralized state gives it); turned by the gyro, its heading is the yaw that best puts tilt1 under it."""
    h = 0.5 * yaw0
    q = _qmul((math.cos(h), 0.0, 0.0, math.sin(h)), tuple(float(v) for v in tilt0))
    w = [0.5 * (float(a) + float(b)) for a, b in zip(gyro0, gyro1)]
    ang = math.sqrt(sum(v * v for v in w)) * dt
    if ang > 1e-12:
        sh = math.sin(0.5 * ang) / (ang / dt)
        q = _qmul(q, (math.cos(0.5 * ang), w[0] * sh, w[1] * sh, w[2] * sh))
    t1 = tuple(float(v) for v in tilt1)
    d = _qmul(q, (t1[0], -t1[1], -t1[2], -t1[3]))          # q * tilt1^-1: about a pure turn about the vertical
    return wrap(2.0 * math.atan2(d[3], d[0]))


# ------------------------------------------------------------------------------------------------ the players
class Reference:
    def __init__(self, spec, seat, seed=0):
        configure(spec)
        cam = spec["camera"]
        self.K = cam.get("intrinsics")                  # head camera (the onboard formats)
        self.C = np.array(cam["cam_to_trunk"], float) if "cam_to_trunk" in cam else None
        self.overhead = cam.get("overhead")             # the overhead formats: fixed cameras, the team's frame
        self.robots = [str(r) for r in spec["your_robots"]]
        self.team_fmt = len(self.robots) == 1           # one robot per seat: the team formats (team, team_match)
        self.all_strike = False                         # Chase: every robot a striker
        # the kick: the swing, except in team_match, where the reference plays the in-walk kick (user decision
        # 2026-10-13; the match format keeps the swing until the next soccer revision); StepReference: always the step
        self.kick = step_striker                        # soccer-rc-1: the in-walk kick in every format (the swing's
        # 2.5 s preparation runs into HSL's 10 s local game stuck; soccer-2v2: the swing except in team_match)
        if self.team_fmt:                               # soccer-rc-16: looser line / aim tolerance (TEAM_KICK_TOL)
            import functools
            self.kick = functools.partial(step_striker, lat_tol=TEAM_KICK_TOL[0], yaw_tol=TEAM_KICK_TOL[1])
        self.ball = None                                # (xy, t_sim): the ball estimate played with
        self.own = None                                 # (xy, t_sim): this seat's own latest sighting (team formats)
        self.mate = None                                # the teammate's latest message (team channel), with t_recv
        self.mates = {}                                 # team formats: robot number -> its latest message, with t_recv
        self.heard = set()                              # (from, k) of the messages read: each used once
        self.self_reject = self.team_fmt                # team formats: drop detections of the robot's own body
        self.still = {}                                 # team formats: robot -> the game time it came to rest (None:
                                                        # moving; the odometry's calibration)
        self.still_prev = {}                            # robot -> (step, t, leg joints, odometry) of the last stored step
        names = (spec.get("joint_level") or {}).get("joints") or []
        self.leg_idx = [i for i, j in enumerate(names) if any(w in j.lower() for w in ("hip", "knee", "ankle"))]
        self.last_say = -9.0
        self.i_strike = False                           # team formats: this seat's robot claims the striker role
        self.unit_t = 0.0
        self.last_cmd = {}
        self.striker_robot = None
        self.opp_colour = "red" if spec["team"] == "A" else "blue"
        self.opps = []                                  # [(xy, t_sim)] opponent trunk estimates
        self.unit = None
        self.rr = 0
        if self.overhead:                               # overhead reference: every robot chases, the in-walk kick
            self.all_strike = True                      # (the truth reference's play, soccer.Coach("reference"))
            self.kick = step_striker
        import os
        self.chain = cam.get("head_chain")              # soccer-rc-11: the head camera's chain
        rob = spec.get("robot") or {}
        hr = (rob.get("head") or {}).get("range_rad")
        jl = spec.get("joint_level") or {}
        self.head_idx = [i for i, j in enumerate(jl.get("joints") or []) if "head" in j]
        if hr is None and self.head_idx and jl.get("range_rad"):
            hr = [jl["range_rad"][i] for i in self.head_idx]
        self.head_lo = np.array([x[0] for x in hr], float) if hr else None
        self.head_hi = np.array([x[1] for x in hr], float) if hr else None
        self.head_on = (os.environ.get("REF_HEAD", "active") != "hold" and self.chain is not None and hr is not None
                        and not self.overhead)
        self.head_sent, self.scan_i = {}, {}
        if REF_CAM == "hold" and self.chain is not None:   # screening: the old assumption (the head at the hold)
            self.C = chain_cam_to_trunk(self.chain, 0.0, 0.30)
        self.true_ball = os.environ.get("REF_TRUE_BALL", "") == "1"   # diagnosis only (SOCCER_DIAG_TRUE_BALL world)
        self.diag = open(os.environ["REF_DIAG_LOG"], "a", buffering=1 << 16) if os.environ.get("REF_DIAG_LOG") else None

    # ---------------------------------------------------------------- the head (soccer-rc-11)
    def head_ball(self, now):
        """The ball point the head looks at (team frame), or None: the prediction of a recent sighting, the last
        place of an older one."""
        if self.ball is None:
            return None
        age = float(now.get("t_sim", 0.0)) - self.ball[1]
        if age <= HEAD_TRACK_S:
            return self.ball_pred(now)
        return np.asarray(self.ball[0], float) if age <= HEAD_RECALL_S else None

    def head_target(self, r, st, now):
        """(yaw, pitch) rad and a speed cap (None: the fastest) for robot r: track the ball, else scan."""
        b = self.head_ball(now)
        if b is not None and st.get("pose"):
            self.scan_i.pop(r, None)
            p = st["pose"]
            R = rot((st.get("imu") or {}).get("roll", 0.0), (st.get("imu") or {}).get("pitch", 0.0), p["yaw"])
            o = np.array([p["x"], p["y"], st.get("trunk_height", 0.68)])
            pt = R.T @ (np.array([b[0], b[1], BALL_R]) - o)
            return look_angles(self.chain, pt, self.head_lo, self.head_hi), None
        h = st.get("head") or {}
        cur = np.array([h.get("yaw", 0.0), h.get("pitch", 0.3)], float)
        i = self.scan_i.get(r)
        if i is None:
            i = (int(r) - 1) % len(HEAD_SCAN)
        wp = np.clip(np.array(HEAD_SCAN[i], float), self.head_lo, self.head_hi)
        if float(np.abs(cur - wp).max()) < 0.12:
            i = (i + 1) % len(HEAD_SCAN)
            wp = np.clip(np.array(HEAD_SCAN[i], float), self.head_lo, self.head_hi)
        self.scan_i[r] = i
        return wp, HEAD_SCAN_V

    def head_acts(self, now):
        """{robot: (angles, speed)} of the head requests to send now (changed by more than HEAD_SEND_RAD)."""
        out = {}
        if not self.head_on:
            return out
        for r in self.robots:
            st = now["robots"][r]
            if st.get("fallen") or st.get("penalized"):
                self.head_sent.pop(r, None)
                continue
            a, sp = self.head_target(r, st, now)
            last = self.head_sent.get(r)
            if last is None or float(np.abs(a - last[0]).max()) > HEAD_SEND_RAD or sp != last[1]:
                out[r] = (a, sp)
        return out

    def head_mark(self, r, a, sp):
        self.head_sent[r] = (np.asarray(a, float), sp)

    def perceive_overhead(self, obs, now):
        tiles = {t["camera"]: t for t in obs.get("tiles") or []}
        if not obs.get("image_png_b64") or not tiles:
            return False
        img = image_of(obs)
        est, opp = [], []
        for cam in self.overhead:
            t = tiles.get(cam["name"])
            if t is None:
                continue
            tile = np.ascontiguousarray(img[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]])
            rpx = float(cam["focal_px"]) * BALL_R / max(0.5, float(cam["pos"][2]) - BALL_R)
            det = find_ball(tile, lambda v, r=rpx: r)
            if det:
                b = overhead_ground(cam, det[0], det[1], BALL_R)
                if abs(b[0]) <= HALF_L + 0.5 and abs(b[1]) <= HALF_W + 0.5:
                    est.append(b)
            for (u, v, n) in find_blobs(tile, self.opp_colour):
                opp.append(overhead_ground(cam, u, v, TRUNK_TOP_Z))
        t_frame = now["t_sim"]
        if est:
            self.ball = self.own = (np.mean(est, axis=0), t_frame)
        merged = []
        for o in opp:
            if all(np.hypot(*(o - q)) > 0.5 for q in merged):
                merged.append(o)
        self.opps = [(o, t_frame) for o in merged]
        return bool(est)

    def fuse(self, est, t_frame):
        """The ball from the robots' detections [(ground point, robot position)] of one frame (HEADLOOK 10-31, robust
        fusion; up to then the plain mean, which a false blob pulled off in 20 % of frames): (1) two or more detections
        within FUSE_GROUP_M of one of them: that group; (2) else single detections gated against the track (the last
        estimate carried to the frame by its velocity; radius FUSE_GATE_M + FUSE_GATE_V x its age, the strong kick's
        speed; a track older than FUSE_REACQUIRE_S gates nothing), the one nearest its robot; (3) weighted by 1 / (FUSE_D0 + d^2), d the robot's distance to its detection (the ground projection's error
        grows with the range). None: nothing kept (the track goes on predicted). Offline on 7 matches' frames
        (headlook_1031_data/fusion_eval.py): ball in view, fused within 0.5 m 69 -> 77 %, off 23 -> 10 %."""
        if not est:
            return None
        pts = [(np.asarray(b, float), float(np.hypot(*(np.asarray(b, float) - rp)))) for b, rp in est]
        if not FUSE_ON:
            return np.mean([x[0] for x in pts], axis=0)
        inside = None                                   # the detections within the track's gate (None: no track)
        if self.ball is not None and t_frame - self.ball[1] <= FUSE_REACQUIRE_S:
            age = max(t_frame - self.ball[1], 0.0)
            v = getattr(self, "ball_v", None)
            pred = self.ball[0] + (v * min(age, BALL_PREDICT_S) if v is not None else 0.0)
            inside = [x for x in pts if float(np.hypot(*(x[0] - pred))) <= FUSE_GATE_M + FUSE_GATE_V * age]
        groups = [[y for y in pts if float(np.hypot(*(y[0] - x[0]))) <= FUSE_GROUP_M] for x in pts]
        best = max(range(len(pts)), key=lambda i: (len(groups[i]), -pts[i][1]))
        if len(groups[best]) >= 2:                     # two or more robots agree: their group
            pts = groups[best]
        elif inside is not None:                       # single detections: those on the track
            if not inside:
                return None
            pts = [min(inside, key=lambda x: x[1])] if len(inside) > 1 else inside
        else:                                          # no track: the robot nearest its detection
            pts = [pts[best]]
        w = np.array([1.0 / (FUSE_D0 + d * d) for _, d in pts])
        return (np.array([x[0] for x in pts]) * w[:, None]).sum(0) / w.sum()

    def perceive(self, obs, now, lock=None):
        """One frame: the tiles' detections (off the lock when `lock` is given: the x1 camera thread), then the
        estimate's update under it."""
        if self.overhead:
            return self.perceive_overhead(obs, now)
        tiles = {t["camera"]: t for t in obs.get("tiles") or []}
        if not obs.get("image_png_b64") or not tiles:
            return False
        pool = getattr(self, "tile_pool", None)
        procs = pool is not None and getattr(pool, "procs", False)
        img = None if procs else image_of(obs)          # worker processes decode the frame themselves
        # soccer-rc-10 (x1, the every-step camera): the frame's own time and the robots' state at that step (the
        # control loop keeps the recent states; the camera saw the world latency_steps before the reply's `now`)
        fr = obs.get("frames") or []
        k_f = fr[0].get("step") if fr else None
        st_at = (getattr(self, "hist", None) or {}).get(k_f) if k_f is not None else None
        frame_now = st_at if st_at is not None else now
        dt = now["t_sim"] / now["step"] if now.get("step") else 0.02
        t_frame = k_f * dt if k_f is not None else now["t_sim"]
        prior = self.ball[0] if self.ball is not None and t_frame - self.ball[1] <= PRIOR_S else None
        jobs = []
        for r in self.robots:
            st, t = frame_now["robots"].get(r) or now["robots"][r], tiles.get(f"robot{r}")
            if t is None or st["fallen"] or st["penalized"]:
                continue
            jobs.append((r, st, (t["y"], t["height"], t["x"], t["width"]) if procs else
                         np.ascontiguousarray(img[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]])))
        if procs and jobs:
            png = obs["image_png_b64"]
            res = list(pool.map(_tile_work, [(png, j[2], j[1], prior) for j in jobs]))
        else:
            work = (lambda j: self.perceive_tile(j[1], j[2], prior))
            res = list(pool.map(work, jobs)) if pool is not None and len(jobs) > 1 else [work(j) for j in jobs]
        import contextlib
        with (lock if lock is not None else contextlib.nullcontext()):
            return self._perceive_apply(now, frame_now, k_f, t_frame, jobs, res)

    def _perceive_apply(self, now, frame_now, k_f, t_frame, jobs, res):
        est = [(b, np.array([j[1]["pose"]["x"], j[1]["pose"]["y"]], float)) for j, (_, b) in zip(jobs, res)
               if b is not None]
        dets = {j[0]: (None if b is None else [round(float(b[0]), 3), round(float(b[1]), 3)]) for j, (_, b) in zip(jobs, res)}
        fused = self.fuse(est, t_frame)
        if self.true_ball:                              # diagnosis: the true ball of the frame's step instead
            tb = next((st_.get("diag_ball") for st_ in frame_now["robots"].values() if st_.get("diag_ball")), None)
            fused = np.asarray(tb, float) if tb is not None else None
        est = [] if fused is None else [fused]
        opp = [o for (os_, _) in res for o in os_]
        if self.diag is not None:
            self.diag.write(json.dumps({"k": k_f, "t": round(t_frame, 3), "dets": dets,
                                        "head": {j[0]: [(j[1].get("head") or {}).get("yaw"),
                                                        (j[1].get("head") or {}).get("pitch")] for j in jobs},
                                        "est": None if not est else [round(float(x), 3) for x in np.mean(est, axis=0)],
                                        "n_opp": len(opp)}) + "\n")
        if est:
            b = np.mean(est, axis=0)
            # the ball's velocity from the own sightings only (a teammate's sighting, in its own drifting frame, would
            # make a jump; in the coach formats self.own is self.ball)
            prev = self.own if self.team_fmt else self.ball
            if prev is not None and 0.02 <= t_frame - prev[1] <= 0.5:     # the ball's velocity (smoothed, capped)
                v = (b - prev[0]) / (t_frame - prev[1])
                sp = float(np.hypot(*v))
                v = v * (BALL_V_MAX / sp) if sp > BALL_V_MAX else v
                self.ball_v = v if getattr(self, "ball_v", None) is None else 0.5 * self.ball_v + 0.5 * v
            elif prev is None or t_frame - prev[1] > 0.5:
                self.ball_v = None
            self.ball = (b, t_frame)
            self.own = self.ball
        merged = []
        for o in opp:
            if all(np.hypot(*(o - q)) > 0.5 for q in merged):
                merged.append(o)
        self.opps = [(o, t_frame) for o in merged] + [(o, t) for (o, t) in self.opps if t_frame - t < 1.0 and
                                                     all(np.hypot(*(o - q)) > 0.7 for q in merged)]
        for m in now.get("team_messages") or []:
            try:
                key = (m["from"], int(m["k"]))
                if key in self.heard:                   # a message delivered again is used once
                    continue
                self.heard.add(key)
                j = json.loads(m["text"])
                if not (isinstance(j, dict) and isinstance(j.get("p"), list)):
                    continue
                if self.mate is None or j.get("t", 0) >= self.mate.get("t", 0):
                    self.mate = dict(j, t_recv=t_frame)
                old = self.mates.get(str(j.get("r")))            # soccer-rc-16: every teammate kept (3v3: two)
                if old is None or j.get("t", 0) >= old.get("t", 0):
                    self.mates[str(j.get("r"))] = dict(j, t_recv=t_frame)
            except (ValueError, TypeError, KeyError):
                pass
        if self.team_fmt:
            # soccer-rc-16: the freshest teammate sighting, used when the own one is MATE_BALL_STALE_S old
            fresh = [x for x in self.mates.values() if x.get("b") is not None and (x.get("bt") or -1) >= self.unit_t]
            best = max(fresh, key=lambda x: x["bt"]) if fresh else None
            own_age = t_frame - self.own[1] if self.own is not None else math.inf
            if best is not None and own_age >= MATE_BALL_STALE_S and \
                    (self.ball is None or best["bt"] > self.ball[1] + 0.05):
                self.ball = (np.array(best["b"][:2], float), float(best["bt"]))   # a teammate saw it more recently
                self.ball_v = None
            return bool(est)
        mb = (self.mate or {}).get("b")
        if mb is not None and self.mate.get("bt", -1) >= self.unit_t and \
                (self.ball is None or self.mate["bt"] > self.ball[1] + 0.05):
            self.ball = (np.array(mb[:2], float), float(self.mate["bt"]))   # the teammate saw it more recently
        return bool(est)

    def perceive_tile(self, st, tile, prior):
        """One robot's tile -> (opponent ground points, the ball's ground point or None): jersey blobs and the ball
        detector (find_ball) with the camera geometry of the robot's state at the frame (thread-safe: reads only)."""
        opp = []
        for (u, v, n) in find_robots(tile, self.opp_colour):
            o = ball_from_pixel(u, v, st, self.K, self.C, z=0.78)
            if o is not None:
                opp.append(o)
        gate = None if prior is None else (lambda u, v, st=st, q=prior: (lambda b: b is not None and float(
            np.hypot(*(b - q))) < PRIOR_GATE_M)(ball_from_pixel(u, v, st, self.K, self.C)))
        me = np.array([st["pose"]["x"], st["pose"]["y"]], float) if getattr(self, "self_reject", False) else None

        def valid(u, v, st=st):
            b = ball_from_pixel(u, v, st, self.K, self.C)
            return ball_on_pitch(b) and (me is None or float(np.hypot(*(b - me))) >= SELF_BODY_M)
        det = find_ball(tile, expected_radius_fn(st, self.K, self.C), valid=valid, near_prior=gate)
        b = ball_from_pixel(det[0], det[1], st, self.K, self.C) if det else None
        return opp, b

    def ball_pred(self, now):
        """The ball estimate carried to now: the last sighting plus its velocity over the time since the frame (at
        most BALL_PREDICT_S: the camera's latency and a little more), on the pitch."""
        b, t = self.ball
        v = getattr(self, "ball_v", None)
        if v is None:
            return b
        p = b + v * min(max(0.0, now["t_sim"] - t), BALL_PREDICT_S)
        return np.array([np.clip(p[0], -HALF_L - 0.3, HALF_L + 0.3), np.clip(p[1], -HALF_W - 0.3, HALF_W + 0.3)])

    def mate_pos(self, now):
        """{robot number: xy} of the teammates from their messages of the last MATE_RECENT_S (standing, on the pitch;
        soccer-rc-16: every teammate, up to soccer-rc-15 only the latest speaker)."""
        if not self.team_fmt:
            return {}
        return {r: np.array(m["p"][:2], float) for r, m in self.mates.items()
                if r not in self.robots and now["t_sim"] - m.get("t", -9) <= MATE_RECENT_S and not m.get("f")}

    def say_async(self, c, text):
        """soccer-rc-24 (TEAMHSL 11-04): the team message from a thread of its own with its own client of the seat, so
        that the control loop never waits for `say` (a synchronous say every 0.2 s put about one batch in ten a control
        step late at x1: the joint gait falls on late rows); the newest text replaces one not sent yet."""
        import threading
        if getattr(self, "_say_q", None) is None:
            self._say_q = [None]
            self._say_ev = threading.Event()
            mouth = type(c)(c.base, c.seat)

            def run():
                while True:
                    self._say_ev.wait()
                    self._say_ev.clear()
                    t, self._say_q[0] = self._say_q[0], None
                    if t is None:
                        continue
                    try:
                        mouth.call("say", {"text": t})
                    except Exception:  # noqa: BLE001
                        pass
            threading.Thread(target=run, daemon=True, name="ref-say").start()
        self._say_q[0] = text
        self._say_ev.set()

    def message(self, view):
        """Team formats: every 0.2 game s the robot's pose (its own estimate) and its own latest ball sighting."""
        now = self.localize(view["state"])
        t = float(now.get("t_sim", 0.0))
        if not self.team_fmt or t - self.last_say < 0.2 - 1e-9 or now.get("world", "running") != "running":
            return None
        r = self.robots[0]
        st = now["robots"][r]
        self.last_say = t
        own = self.own if self.own is not None and self.own[1] >= self.unit_t else None
        # soccer-rc-16: "d", the robot's distance to its own recent sighting (its own frame: right while the pose
        # drifts); the teammates take it for the striker choice, so every seat compares the same numbers
        d = None if own is None or t - own[1] > BALL_MEMORY_S else \
            round(float(np.hypot(own[0][0] - st["pose"]["x"], own[0][1] - st["pose"]["y"])), 2)
        return json.dumps({"r": r, "p": [round(st["pose"]["x"], 3), round(st["pose"]["y"], 3), round(st["pose"]["yaw"], 3)],
                           "f": int(bool(st["fallen"] or st["penalized"])),
                           "b": None if own is None else [round(float(own[0][0]), 3), round(float(own[0][1]), 3)],
                           "bt": None if own is None else round(own[1], 2), "s": int(self.i_strike), "t": round(t, 2),
                           "d": d}, separators=(",", ":"))

    def decide(self, now):
        ref = now["referee"]
        rs = now["robots"]
        gc = ref.get("game_controller") or {}
        out = {}
        mine = {r: np.array([rs[r]["pose"]["x"], rs[r]["pose"]["y"]]) for r in self.robots}
        team = {**self.mate_pos(now), **mine}           # + the teammate's reported pose (team formats)
        if ref.get("state") in ("ready", "set"):        # HSL Law 7.1: walk to the positions, then stand still
            for r in self.robots:
                st = rs[r]
                if st["fallen"] or st["penalized"] or st["command"]["type"] == "kick":
                    continue
                if ref["state"] == "set":
                    out[r] = dict(type="stand")
                    continue
                tgt, face = ready_spot(r, ref, team)
                cmd = go(st, tgt, face=face, others=[o for rr, o in team.items() if rr != r])
                if np.hypot(*(tgt - mine[r])) < 0.12 and abs(wrap(face - st["pose"]["yaw"])) < 0.15:
                    cmd = dict(type="stand")
                out[r] = cmd
            return out
        ball = None
        if self.ball is not None:
            age = now["t_sim"] - self.ball[1]
            near = min(float(np.hypot(*(q - self.ball[0]))) for q in mine.values()) < 0.7
            if age <= BALL_MEMORY_S or (near and age <= BALL_MEMORY_NEAR_S):
                ball = self.ball_pred(now)
        opps = [o for (o, t) in self.opps if now["t_sim"] - t < 1.0]
        so = ref.get("shootout") or {}
        cur = so.get("current")
        ko = ref.get("kickoff")
        pk = ref.get("penalty_kick") if (ref.get("penalty_kick") or {}).get("striker_touched") is False else None
        gx = float(so.get("goal_x", HALF_L)) if ref["state"] == "pso_kick" else HALF_L
        for r in self.robots:
            st = rs[r]
            if st["fallen"] or st["penalized"] or st["command"]["type"] == "kick":
                continue
            oth = [o for rr, o in team.items() if rr != r]
            shoot = keep = None                         # a shoot-out kick or a penalty kick in play
            if ref["state"] == "pso_kick" and cur:
                shoot = cur["we_shoot"] and cur["striker"] == "us" + r
                keep = (not cur["we_shoot"]) and cur["keeper"] == "us" + r
            elif pk is not None:
                if pk.get("ours"):
                    field = [x for x in team if x != KEEPER]
                    mark = np.array([HALF_L - PEN_MARK, 0.0])
                    s_r = min(field, key=lambda x: (float(np.hypot(*(team[x] - mark))), x)) if field else None
                    shoot, keep = r == s_r, False
                else:
                    shoot, keep = False, pk.get("keeper") == "us" + r
            if shoot is not None:
                if shoot:
                    if ball is None:
                        out[r] = search(st)
                        continue
                    side = PSO_AIM_Y if ((cur or {}).get("n", 1) % 2) else -PSO_AIM_Y
                    out[r] = self.kick(st, ball, np.array([gx, side]), power_far=1.0, fixed=True)
                elif keep:
                    kx = gx if ref["state"] == "pso_kick" else -HALF_L      # the goal it defends (team frame)
                    y = 0.0 if ball is None else float(np.clip(ball[1], -GOAL_W / 2 + 0.3, GOAL_W / 2 - 0.3))
                    out[r] = go(st, np.array([kx - np.sign(kx) * 0.15, y]), face=0.0 if kx < 0 else math.pi)
                else:
                    out[r] = dict(type="stand")
                continue
            if r == KEEPER and N_TEAM >= 3:               # the goalkeeper (HSL Law 3.2): on its line between the
                own = np.array([-HALF_L, 0.0])            # ball and the goal; clears a ball in its penalty area
                if ball is not None and in_own_area(ball) and not (ko and not ko.get("ball_in_play")) and \
                        all(np.hypot(*(ball - mine[r])) <= np.hypot(*(ball - o)) + 0.2 for o in oth):
                    out[r] = self.kick(st, ball, np.array([HALF_L, 0.0]), others=oth, opps=opps)
                    continue
                y = 0.0 if ball is None else float(np.clip(0.45 * ball[1], -GOAL_W / 2 + 0.3, GOAL_W / 2 - 0.3))
                face = 0.0 if ball is None else math.atan2(ball[1] - mine[r][1], ball[0] - mine[r][0])
                tgt = own + np.array([0.45, y])
                if np.hypot(*(tgt - mine[r])) < 0.12:
                    out[r] = dict(type="stand") if ball is not None or abs(wrap(face - st["pose"]["yaw"])) < 0.3 \
                        else search(st)
                else:
                    out[r] = go(st, tgt, face=face, others=oth)
                continue
            field_team = {x: q for x, q in team.items() if not (x == KEEPER and N_TEAM >= 3)}
            if ball is None:
                # no ball estimate: the field robot nearer the own goal guards it (outside the penalty area) and
                # looks around from there; the other searches
                deep = min(field_team, key=lambda x: (float(np.hypot(*(field_team[x] - np.array([-HALF_L, 0.0])))), x))
                guard = np.array([-(HALF_L - PEN_AREA_L - 0.6), 0.0])
                if r == deep and len(field_team) > 1 and np.hypot(*(mine[r] - guard)) > 0.4:
                    out[r] = go(st, guard, others=oth, opps=opps)
                else:
                    out[r] = search(st)
                continue
            role = self.role(r, field_team, ball, ko)
            if role == "wait":
                out[r] = dict(type="stand")
            elif role == "striker":
                # the kick-off team scores only after a touch outside the centre circle: a soft first touch there
                first = bool(ko and ko.get("ours") and np.hypot(*ball) < CENTER_R + 0.2)
                out[r] = self.kick(st, ball, np.array([HALF_L, 0.0]), first_touch=first, others=oth, opps=opps)
            else:
                own = np.array([-HALF_L, 0.0])
                tgt = own + 0.42 * (ball - own)
                tgt[0] = min(tgt[0], -0.6)
                if N_TEAM == 2 and any(in_own_area(o, 0.3) for o in oth[:1]) and in_own_area(tgt, 0.3):
                    tgt[0] = -(HALF_L - PEN_AREA_L - 0.45)  # illegal defence (2 v 2): one robot in the own area
                out[r] = go(st, tgt, face=math.atan2(ball[1] - mine[r][1], ball[0] - mine[r][0]), others=oth, opps=opps)
        return out

    def role(self, r, mine, ball, ko):
        if ko and not ko.get("ball_in_play"):          # the kick-off taker: the robot on the kicking spot
            self.i_strike = bool(ko.get("ours")) and r == ("2" if N_TEAM >= 3 else "1")
            return "striker" if self.i_strike else "wait"
        if self.all_strike or len(mine) < 2:            # Chase; a team-format seat without a recent message
            self.i_strike = True
            return "striker"
        d_me = {rr: float(np.hypot(*(mine[rr] - ball))) for rr in mine}
        if self.team_fmt:
            # one robot per seat: the incumbent is whoever CLAIMS the striker role (its own last decision, the
            # teammate's flag "s" in its latest message); both seats apply the same rule to the same shared data, so
            # they agree (a per-seat memory alone could leave both robots supporting, each waiting for the other)
            me = self.robots[0]
            # soccer-rc-16: every teammate (3v3: two), each with its own reported distance to the ball when it has one
            for x, m in self.mates.items():
                if x in d_me and x != me and m.get("d") is not None:
                    d_me[x] = float(m["d"])
            claims = [x for x in d_me if (self.i_strike if x == me else (self.mates.get(x) or {}).get("s"))]
            best = min(d_me, key=lambda x: (d_me[x], x))
            s = claims[0] if len(claims) == 1 and d_me[best] + 0.4 >= d_me[claims[0]] else best
            self.i_strike = s == me
            return "striker" if r == s else "support"
        s = self.striker_robot if self.striker_robot in d_me else None
        best = min(d_me, key=lambda x: (d_me[x], x))
        if s is None or d_me[best] + 0.4 < d_me[s]:
            s = best
        self.striker_robot = s
        return "striker" if r == s else "support"

    # the one-seat-per-robot formats (team, team_match; Chi 2026-10-22): no pose from the simulator. The reference
    # dead-reckons from its odometry, anchored at the placements the rules make known: each period's start on the own
    # touchline (robot n at x = -5.8 + 2.5 (n - 1), y = -4.5, facing the field; the handlers' 0.1 m jitter is not known)
    # and the bench spot after a removal penalty (x = -(HALF_L - PEN_MARK) + spacing (n - 1), y = -(HALF_W + 0.35), facing
    # the field; the spacing soccer.BENCH_SPACING_M, 1.6 m in 3 v 3 since soccer-rc-13: this reference kept 0.8 m up to
    # soccer-rc-15). No visual correction (field lines, goals): a preview oracle, not a localization benchmark;
    # soccer-rc-16 takes the gyro bias off while a robot stands (_dead_reckon).
    START_SPOT = staticmethod(lambda n: (-5.8 + 2.5 * (n - 1), -4.5, math.pi / 2))
    BENCH_SPOT = staticmethod(lambda n: (-(HALF_L - PEN_MARK) + min(1.6, (HALF_L - PEN_MARK - 0.2) / max(1, N_TEAM - 1))
                                         * (n - 1), -(HALF_W + 0.35), math.pi / 2))

    def localize(self, now):
        """now with a dead-reckoned pose per own robot when the observation has none (format team at the joint
        level); unchanged otherwise."""
        rs = now.get("robots") or {}
        if not rs or all("pose" in st for st in rs.values()):
            return now
        import threading
        with self.__dict__.setdefault("_loc_lock", threading.Lock()):   # control and perception threads
            return self._localize(now, rs)

    def _localize(self, now, rs):
        """soccer-rc-16: dead reckoning step by step from the newest stored estimate at or before the state's step (a
        state of an older step, the camera thread's, is placed from the stored one before it, never integrated twice),
        with the gyro bias estimated while the robot stands taken off the heading (up to soccer-rc-15 one rigid
        transform of the whole odometry since the anchor: the bias, about 0.005 rad/s, turned a robot's heading by
        0.3 rad a minute and its walks went astray)."""
        if not hasattr(self, "anchor"):
            self.anchor, self.was_pen, self.period_seen = {}, {}, None
            self.track, self.bias, self.anchor_t, self.vprev = {}, {}, {}, {}
        ref = now.get("referee") or {}
        new_period = ref.get("period") != self.period_seen and ref.get("state") == "ready"
        if new_period:
            self.period_seen = ref.get("period")
        t = float(now.get("t_sim", 0.0))
        k = now.get("step")
        k = int(k) if k is not None else int(round(t / 0.02))
        out = dict(now, robots={})
        for r, st in rs.items():
            o = st.get("odometry") or {"x": 0.0, "y": 0.0, "yaw": 0.0}
            odo = (float(o["x"]), float(o["y"]), float(o["yaw"]))
            pen = bool(st.get("penalized")) and not (st.get("penalized") or {}).get("in_place")
            if r not in self.anchor or new_period:
                self.anchor[r] = (self.START_SPOT(int(r)), odo)
                self.track[r], self.anchor_t[r] = [(k, t, odo, self.START_SPOT(int(r)))], t
            elif self.was_pen.get(r) and not pen:
                self.anchor[r] = (self.BENCH_SPOT(int(r)), odo)
                self.track[r], self.anchor_t[r] = [(k, t, odo, self.BENCH_SPOT(int(r)))], t
            self.was_pen[r] = pen
            x, y, yaw = self._dead_reckon(r, k, t, odo, st)
            st = dict(st, pose={"x": x, "y": y, "yaw": yaw})
            st["imu"] = dict(st.get("imu") or {}, yaw=yaw)
            if st.get("trunk_quat") is not None:           # the attitude with the estimated heading (kick IK)
                w0, x0, y0, z0 = st["trunk_quat"]
                c, s_ = math.cos(yaw / 2), math.sin(yaw / 2)
                st["trunk_quat"] = [c * w0 - s_ * z0, c * x0 - s_ * y0, c * y0 + s_ * x0, c * z0 + s_ * w0]
            out["robots"][r] = st
        return out

    TRACK_KEEP = 64                                     # stored estimates per robot (older states look up theirs)

    def _dead_reckon(self, r, k, t, odo, st):
        """The pose at step k from the newest stored estimate at or before k: the odometry's motion since then turned
        into the field frame at that estimate's heading, the heading less the bias estimate over the time elapsed.
        A newer step is stored (and, while the robot stands, its odometry's turning goes into the bias estimate)."""
        tr = self.track[r]
        i = len(tr) - 1
        while i > 0 and tr[i][0] > k:
            i -= 1
        k0, t0, (ox, oy, oth), (bx, by, bth) = tr[i]
        b_hat = self.bias_rate(r)
        dth = bth - oth
        dx, dy = odo[0] - ox, odo[1] - oy
        x = bx + math.cos(dth) * dx - math.sin(dth) * dy
        y = by + math.sin(dth) * dx + math.cos(dth) * dy
        yaw = wrap(bth + (odo[2] - oth) - b_hat * max(0.0, t - t0))
        if k > tr[-1][0]:
            hr, _ = self._rates(st)
            down = bool(st.get("fallen") or st.get("getting_up"))
            att = (st.get("trunk_quat"), st.get("gyro")) if st.get("gyro") is not None else None
            pv = self.vprev.get(r)
            self.vprev[r] = (k, t, att, down)
            if (down or (pv is not None and pv[3])) and att is not None and pv is not None and pv[2] is not None \
                    and pv[0] == k0 and t - t0 <= BIAS_GAP_S:
                # down (fallen, getting up): the odometry drops a fall's turning (its steps look like a referee's
                # placement); the heading follows the attitude turned by the gyro instead (a robot got up 2.6 rad
                # off without it; the heading's rate is singular lying down, the vertical rate misses the turning a
                # fall and a get-up make between them)
                yaw = gyro_heading(bth, pv[2][0], pv[2][1], att[0], att[1], t - t0)
            if self._calibrate(r, k, t, odo, st, hr):       # the first estimate: the heading since the anchor too
                yaw = wrap(yaw - self.bias_rate(r) * max(0.0, t - self.anchor_t.get(r, t)))
            tr.append((k, t, odo, (x, y, yaw)))
            if len(tr) > self.TRACK_KEEP:
                del tr[0]
        return x, y, yaw

    def bias_rate(self, r):
        """The robot's odometry heading bias estimate (rad/s; 0 until BIAS_MIN_S of evidence, _calibrate)."""
        acc, dur = self.bias.get(r, (0.0, 0.0))
        return acc / dur if dur >= BIAS_MIN_S else 0.0

    @staticmethod
    def _rates(st):
        """(the heading's rate, the vertical angular rate) from the state's gyro and attitude (rad/s), (None, None)
        without a gyro. The heading's rate is ZYX Euler's (sin roll w_y + cos roll w_z) / cos pitch (the body rates'
        vertical component drifts 0.003 rad/s off the heading while the trunk rocks in the gait); the vertical rate
        stays defined for a robot lying down."""
        if st.get("gyro") is None or st.get("trunk_quat") is None:
            return None, None
        w0, x0, y0, z0 = (float(v) for v in st["trunk_quat"])
        g = [float(v) for v in st["gyro"]]
        roll = math.atan2(2 * (w0 * x0 + y0 * z0), 1 - 2 * (x0 * x0 + y0 * y0))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w0 * y0 - z0 * x0))))
        hr = (math.sin(roll) * g[1] + math.cos(roll) * g[2]) / max(0.2, math.cos(pitch))
        vr = 2 * (x0 * z0 - w0 * y0) * g[0] + 2 * (y0 * z0 + w0 * x0) * g[1] + (1 - 2 * (x0 * x0 + y0 * y0)) * g[2]
        return hr, vr

    def _calibrate(self, r, k, t, odo, st, wz=None):
        """The odometry heading's bias (rad/s) between two stored steps at most BIAS_GAP_S apart, the robot up and
        free: with the state's gyro, the odometry's turning less the gyro's (the heading's rate, the trapezoid over
        the two steps), at any time (the yaw-scale error averages out over a match); without one (the
        skill level), the odometry's turning while the robot rests (leg joints and position still STILL_SETTLE_S).
        True when the estimate has just reached BIAS_MIN_S (the caller then takes the bias off the heading since the
        anchor as well)."""
        q = st.get("joint_pos")
        legs = np.asarray(q, float)[self.leg_idx] if q is not None and self.leg_idx else None
        prev = self.still_prev.get(r)
        self.still_prev[r] = (k, t, legs, odo, wz)
        down = st.get("fallen") or st.get("penalized") or st.get("getting_up") or (st.get("held_s") or 0) > 0
        if prev is None or down or t <= prev[1] or t - prev[1] > BIAS_GAP_S:
            self.still[r] = None
            return False
        d_odo = wrap(odo[2] - prev[3][2])
        if wz is not None and prev[4] is not None:
            got = d_odo - 0.5 * (wz + prev[4]) * (t - prev[1])
        else:
            dk = max(1, k - prev[0])
            rest = legs is not None and prev[2] is not None and \
                float(np.abs(legs - prev[2]).max()) / dk < STILL_DQ and \
                math.hypot(odo[0] - prev[3][0], odo[1] - prev[3][1]) / dk < STILL_DXY
            if not rest:
                self.still[r] = None
                return False
            if self.still.get(r) is None:
                self.still[r] = prev[1]
            if prev[1] - self.still[r] < STILL_SETTLE_S - 1e-9:
                return False
            got = d_odo
        acc, dur = self.bias.get(r, (0.0, 0.0))
        self.bias[r] = (acc + got, dur + (t - prev[1]))
        return dur < BIAS_MIN_S <= dur + (t - prev[1])

    def act(self, view):
        now = self.localize(view["state"])
        if now.get("stoppages") != self.unit:         # a new unit (after a stoppage): forget the old ball estimate
            self.unit = now.get("stoppages")
            self.ball = self.own = None
            self.unit_t = float(now.get("t_sim", 0.0))
        self.perceive(view.get("observation") or {}, now)
        want = self.decide(now)
        heads = self.head_acts(now)
        todo = [r for r, cmd in want.items() if cmd["type"] == "kick" or cmd != self.last_cmd.get(r)
                or now["robots"][r]["command"].get("type") != cmd["type"]]
        if not todo and not heads:
            return None
        order = self.robots[self.rr:] + self.robots[:self.rr]
        r = next((x for x in order if x in todo), None) or next(x for x in order if x in heads)   # body commands first
        self.rr = (self.robots.index(r) + 1) % len(self.robots)
        if r in todo:
            self.last_cmd[r] = want[r]
            return self.with_heads([{**want[r], "entity": r}], {r: heads[r]} if r in heads else {})[0]
        return self.with_heads([], {r: heads[r]})[0]

    def with_heads(self, acts, heads):
        """The batch with the head requests: a body command of a robot carries its head angles (`head`), a robot without
        one gets a `look` (one act per robot)."""
        acts = [dict(a) for a in acts]
        for a in acts:
            h = heads.pop(a["entity"], None)
            if h is not None:
                a["head"] = [round(float(x), 4) for x in h[0]]
                self.head_mark(a["entity"], h[0], None)
        for r, (ang, sp) in heads.items():
            acts.append({"type": "look", "yaw": round(float(ang[0]), 4), "pitch": round(float(ang[1]), 4),
                         **({"speed": sp} if sp else {}), "entity": r})
            self.head_mark(r, ang, sp)
        return acts

    def review(self, reply):
        self.ball = self.own = None
        stop = (reply or {}).get("stoppage") or {}
        return f"stoppage: {stop.get('kind')}", "camera reference player: same plan"

    # ---------------------------------------------------------------- the x1 loop (soccer-rc-10, review doc realtime1)
    HIST_STEPS = 32                                     # recent states by step: a frame is seen with its own step's

    def start_threads(self, c):
        """The perception side of the x1 loop: a tile pool (the three cameras at once, within the seat's CPUs) and a
        camera thread with its own client of the seat: one observation per new frame, perceived with the robots'
        state at the frame's step, the estimate under self.lock."""
        import os
        import threading
        import time as _time
        from collections import OrderedDict
        from concurrent.futures import ThreadPoolExecutor
        self.lock = getattr(self, "lock", None) or threading.Lock()
        self.hist = OrderedDict()
        cpus = len(os.sched_getaffinity(0))
        n = max(1, min(len(self.robots), cpus - 1))
        # soccer-rc-16 (TEAMFIX): a worker process also for a seat with one robot (the team formats; up to soccer-rc-15
        # only from two robots on): its tile in the camera thread held the GIL against the control thread, which then
        # sent a batch about every third control step (team 3 v 3 at x1: 31 000 acts per robot in 95 000 steps) and
        # the robots fell within a second of every release
        self.tile_pool = (tile_processes(self, n) if os.environ.get("REF_TILES", "procs") == "procs" else None) \
            if n > 1 or (self.team_fmt and cpus > 1) else None
        if self.tile_pool is None and n > 1:            # REF_TILES=threads (screening), or no fork: threads
            self.tile_pool = ThreadPoolExecutor(n, thread_name_prefix="ref-tiles")
        try:
            period = float(((c.call("spec") or {}).get("timing") or {}).get("period_s") or 0.02)
        except Exception:  # noqa: BLE001
            period = 0.02
        self.period, stop, seen = period, threading.Event(), [None]
        if getattr(self.tile_pool, "procs", False):     # the worker processes end with the loop
            pool, _set = self.tile_pool, stop.set

            def _stop():
                _set()
                pool.shutdown(wait=False, cancel_futures=True)
            stop.set = _stop
        eye = type(c)(c.base, c.seat)
        self.perceive_s = []                            # the wall time of each frame's perception (diagnostics)

        def see():
            while not stop.is_set():
                try:
                    v = eye.call("observe", {})
                except Exception:                    # a dropped connection: try again
                    _time.sleep(0.2)
                    continue
                now = v.get("now") or {}
                if now.get("done"):
                    break
                ob = v.get("observation") or {}
                fr = ob.get("frames") or []
                k = fr[-1].get("step") if fr else None
                if now.get("world") == "running" and ob.get("image_png_b64") and k != seen[0]:
                    seen[0] = k
                    t0 = _time.monotonic()
                    with self.lock:
                        now = self.localize(now)
                        same = now.get("stoppages") == self.unit
                    if same:                            # the tiles off the lock: the control thread keeps its steps
                        self.perceive(ob, now, lock=self.lock)
                    dt = _time.monotonic() - t0
                    self.perceive_s.append(dt)
                    _time.sleep(max(0.0, 0.8 * period - dt))
                elif now.get("world") == "running" and ob.get("image_png_b64"):
                    _time.sleep(0.2 * period)       # the same frame again: its successor is due within the step
                else:
                    _time.sleep(0.1)
        th = threading.Thread(target=see, daemon=True)
        th.start()
        return stop

    def remember(self, now):
        """Keep the state of this step (the camera thread looks up a frame's step)."""
        k = now.get("step")
        if k is not None:
            self.hist[k] = now
            while len(self.hist) > self.HIST_STEPS:
                self.hist.popitem(last=False)

    def play(self, c):
        """The x1 HTTP loop (core/client.py main calls it after start): the control thread decides at every control
        step from the newest state (the act's own reply when it sent one, else `status`) and the camera thread's
        estimate (the ball carried forward over the camera latency, ball_pred), and sends one batch with every
        robot whose command changed; the camera thread perceives each new frame (start_threads)."""
        import time as _time
        stop = self.start_threads(c)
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
                    _time.sleep(0.2 * self.period)
                    continue
                last_k = now.get("step")
                with self.lock:
                    now = self.localize(now)
                    self.remember(now)
                    if now.get("stoppages") != self.unit:  # a new unit: forget the old ball estimate
                        self.unit = now.get("stoppages")
                        self.ball = self.own = None
                        self.ball_v = None
                        self.unit_t = float(now.get("t_sim", 0.0))
                    want = self.decide(now)
                    heads = self.head_acts(now)
                todo = [r for r, cmd in want.items() if cmd["type"] == "kick" or cmd != self.last_cmd.get(r)
                        or now["robots"][r]["command"].get("type") != cmd["type"]]
                acts = self.with_heads([{**want[r], "entity": r} for r in todo], heads)
                if acts:
                    for r in todo:
                        self.last_cmd[r] = want[r]
                    rep = c.act(acts)
                    if not rep.get("http_status") and isinstance(rep.get("now"), dict):
                        nxt = rep["now"]
                text = self.message({"state": now})      # the team formats: pose and ball sighting every 0.2 s
                if text:
                    self.say_async(c, text)
        finally:
            stop.set()


class Chase(Reference):
    """The simple baseline "everyone chases the ball" (screening, docs/screening/soccer.md): the camera reference
    player with every robot a striker (no division of labour), in every format."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.all_strike = True


class StepReference(Reference):
    """The camera reference with the in-walk kick (style step) instead of the swing: the kick the scripted levels and
    the truth reference play since soccer-2v2-9 (screening variant; not the sport's [players] reference)."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.kick = step_striker


class StepChase(StepReference):
    """StepReference with every robot a striker (the truth reference's plan: all go for the ball, in-walk kick)."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.all_strike = True


class OverheadReference(Reference):
    """The reference player of the overhead formats (match_overhead, duel_overhead): the same class; with the game
    spec's camera.overhead it finds the ball and the opponents in the two overhead tiles (colour thresholds, the
    pixel's ray onto the plane of the ball's centre / the opponents' shoulders), every robot goes for the ball and
    kicks with the in-walk kick (the truth reference's play, soccer.Coach("reference"))."""


class OverheadChase(Reference):
    """The simple baseline of the overhead formats: every robot goes for the ball with the swing kick."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.all_strike = True
        self.kick = striker


# ------------------------------------------------------------------------------------------------ the joint level's kick
# (JointReference's own kick at the joint level, from the toolkit only; world soccer-rc-9: the full-body robots): the
# walking skill walks the robot straight through the ball along its heading turned by aim, holding the heading, until
# its trunk is JP_THROUGH past the ball's centre or JP_MAX_S, the same walk-through as the Athlete track's interim kick
# (soccer.INTERIM). Up to soccer-rc-8 an inverse-kinematics in-walk kick of the 12-joint lower body (JointKick).
JP_RUN_MPS, JP_THROUGH, JP_MAX_S = 1.0, 0.25, 4.0


class JointPush:
    """One walk-through kick: step(st, ball) -> the walk command (API units) of this control step; .done at the end."""

    def __init__(self, st, ball, aim=0.0, run_api=0.33):
        self.yaw0 = float(st["pose"]["yaw"])
        self.dir = self.yaw0 + float(aim)
        self.u = np.array([math.cos(self.dir), math.sin(self.dir)])
        self.end = float((np.asarray(ball, float) - np.array([st["pose"]["x"], st["pose"]["y"]])) @ self.u) + JP_THROUGH
        self.p0 = np.array([st["pose"]["x"], st["pose"]["y"]])
        self.run, self.t, self.done, self.cancelled = float(run_api), 0.0, False, False

    def step(self, st):
        self.t += 0.02
        p = np.array([st["pose"]["x"], st["pose"]["y"]])
        if float((p - self.p0) @ self.u) >= self.end or self.t >= JP_MAX_S or self.end <= JP_THROUGH:
            self.done = True
            return [0.0, 0.0, 0.0]
        yaw = float(st["pose"]["yaw"])
        a = self.dir - yaw
        e = wrap(self.yaw0 - yaw)
        return [self.run * math.cos(a), self.run * math.sin(a), float(np.clip(1.0 * e, -0.5, 0.5))]


class JointReference(Reference):
    """The Engineer track's reference program (joint level, open robot control; soccer_hsl Engineer tasks): the camera
    reference's perception and decisions (walk / stand / kick per robot, from the head-camera tiles, the own robots'
    state and the referee) executed in this process at the joint level: the platform's learned walking skill
    (skill_walk.py SkillWalk over skills.py and rl/skills/<body>/loco.npz, next to this module: the sport's checkout,
    or solution/ through [modes.low] oracle_files; the Engineer seat has none of them since soccer-rc-9a) turns each
    robot's velocity command into its joint targets (every joint of the body) every 20 ms control step, sent as one
    batch of `joints` acts; a kick decision walks the robot through the ball (JointPush, the camera's ball estimate);
    a fallen robot gets up with the platform's learned get-up (SkillGetup) when it has one for the body, else it lies
    still (and is removed: HSL 2026 incapable robot). Reads no ball or opponent coordinates (none are served): the
    ball and the opponents only from the cameras, as every player.

    Over HTTP (core/client.py main) it runs its own loop (play): a control thread reads `status` every control step
    and sends the batch, a perception thread observes the cameras as fast as they come. In process (act(view)) one
    call per control step; images, when the view carries them, are perceived first."""

    every_s = 0.02
    # x1 control: one row per robot per batch, sent as soon as the reply's state is in (LATEACT 11-01, Chi: one row by
    # default). REF_PLAN=N (screening only): a traj of N rows from the reply's step s on (k0 = s), each from the state
    # predicted for its step (skill_walk.SkillPlan, HEADLOOK 10-31): a step without a new batch runs the plan's row; with
    # the camera tiles off the GIL (tile_processes) both arrive on time and play alike at x1 (L1-L3 x 20 on quest14), the
    # plan costs twice the planning CPU.
    PLAN_N = 0
    DECIDE_S = 0.04                              # the camera reference's decisions every 0.04 game s (soccer-rc-10, x1:
                                                 # every 2nd control step; 0.1 before)

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        import os
        import sys
        import threading
        here = os.path.dirname(os.path.abspath(__file__))     # the platform's skills next to this module
        if here not in sys.path:
            sys.path.insert(0, here)
        import skill_walk
        rob = spec.get("robot") or {}
        body = rob.get("body_id", "booster_t1_23dof")
        ranges = (spec.get("joint_level") or {}).get("range_rad")
        obs_head = HEAD_OBS_POSE.get(body) if self.head_on else None    # soccer-rc-11: the head moves
        self.plan_n = int(os.environ.get("REF_PLAN", str(self.PLAN_N)))   # HEADLOOK 10-31: rows planned per batch
        cls = skill_walk.SkillPlan if self.plan_n > 0 else skill_walk.SkillWalk
        self.walk = {r: cls(body, ranges, obs_head=obs_head) for r in self.robots}
        self.hgoal, self.hoff = {}, {}                  # the head controller: goal (after the slew), offset (I term)
        w0 = next(iter(self.walk.values()), None)     # the toolkit skill's own range (an Engineer spec has no walk)
        if w0 is not None and not rob.get("walk"):
            global WALK_LO, WALK_HI
            WALK_LO, WALK_HI = [float(x) for x in w0.lo_cmd], [float(x) for x in w0.hi_cmd]
        self.run_api = JP_RUN_MPS / float((rob.get("walk") or {}).get(
            "range_max", [float(w0.hi_cmd[0]) if w0 is not None else 3.0])[0])
        try:
            self.getup = {r: skill_walk.SkillGetup(body, ranges) for r in self.robots}
        except (FileNotFoundError, OSError):
            self.getup = {}                      # no get-up weights for this body yet
        self.kicks = {}                          # robot -> JointPush under way
        self.want = {}                           # robot -> the last decision (walk / stand / kick)
        self.dec_t = -1.0
        self.lock = threading.Lock()
        self.stats = {"kicks": 0, "kicks_struck": 0, "kicks_cancelled": 0}

    def velocity(self, cmd):
        """The velocity command a walk / stand decision means."""
        if cmd is None or cmd["type"] == "stand":
            return [0.0, 0.0, 0.0]
        if cmd["type"] == "walk":
            return [float(x) for x in cmd["v"]]
        return [float(x) for x in (cmd.get("v") or [0.5, 0.0, 0.0])]

    def ball_now(self, t):
        if self.ball is None or t - self.ball[1] > BALL_MEMORY_NEAR_S:
            return None
        return self.ball_pred({"t_sim": t})

    STUCK_GUARD_S, STUCK_MOVE_M, STUCK_NEAR_M, FK_CLEAR_M = 7.0, 0.3, 1.1, 2.1

    def keep_clear(self, now, t):
        """Two HSL rules the camera reference's plan does not know: an opponents' free kick (its robots must leave the
        1.5 m radius within 5 s: walk out to FK_CLEAR_M) and the local game stuck (the ball still for 10 s with a robot
        within 1 m removes the nearest one: a robot near a ball that has not moved for STUCK_GUARD_S steps back)."""
        rs, ref = now["robots"], now.get("referee") or {}
        ball = self.ball_now(t)
        if ball is None:
            self.stuck = None
            return
        if getattr(self, "stuck", None) is None or float(np.hypot(*(ball - self.stuck[0]))) > self.STUCK_MOVE_M:
            self.stuck = (np.array(ball, float), t)
        fk = ref.get("free_kick") or {}
        theirs = bool(fk) and not fk.get("ours") and not fk.get("ball_in_play")
        still = t - self.stuck[1] > self.STUCK_GUARD_S and ref.get("state") == "play"
        for r in self.robots:
            st = rs[r]
            if st.get("fallen") or st.get("penalized"):
                continue
            p = np.array([st["pose"]["x"], st["pose"]["y"]])
            d = float(np.hypot(*(p - ball)))
            away = (p - ball) / max(d, 1e-6) if d > 1e-6 else np.array([-1.0, 0.0])
            if theirs and d < self.FK_CLEAR_M:
                self.kicks.pop(r, None)
                self.want[r] = go(st, ball + self.FK_CLEAR_M * away, face=math.atan2(-away[1], -away[0]))
            elif still and d < self.STUCK_NEAR_M:
                self.kicks.pop(r, None)
                self.want[r] = go(st, ball + (self.STUCK_NEAR_M + 0.3) * away, face=math.atan2(-away[1], -away[0]))

    def rows(self, now):
        """{robot: joint targets} for this control step (the robots that may act)."""
        t = float(now.get("t_sim", 0.0))
        rs = now["robots"]
        state = (now.get("referee") or {}).get("state")
        with self.lock:
            if t - self.dec_t >= self.DECIDE_S - 1e-9:
                self.dec_t = t
                self.want.update(self.decide(now))
                self.keep_clear(now, t)
            out = {}
            heads = {}
            for r in self.robots:
                st = rs[r]
                if self.head_on and not st.get("fallen") and not st.get("penalized"):
                    heads[r] = self.head_row(r, st, now)
                w = self.walk[r]
                if st.get("penalized") and not (st.get("penalized") or {}).get("lying"):
                    w.reset()
                    self.kicks.pop(r, None)
                    continue
                if st.get("fallen"):                 # HSL 2026: the program gets its robot up (soccer-rc-13: also
                    # lying at its penalty spot after a removal while fallen: it returns only once standing)
                    w.reset()
                    self.kicks.pop(r, None)
                    g = self.getup.get(r)
                    if g is not None:
                        out[r] = g.step(st)
                    continue
                if r in self.getup:
                    self.getup[r].reset()
                if (st.get("held_s") or 0) > 0:  # placed by the referee: start from standing
                    w.reset()
                    self.kicks.pop(r, None)
                    out[r] = w.step(st, (0.0, 0.0, 0.0))
                    w.reset()
                    continue
                if state in ("ready", "set"):
                    self.kicks.pop(r, None)
                kk = self.kicks.get(r)
                if kk is not None and kk.done:
                    self.stats["kicks_struck" if not kk.cancelled else "kicks_cancelled"] += 1
                    self.kicks.pop(r)
                    kk = None
                cmd = self.want.get(r)
                ball = self.ball_now(t)
                if kk is None and cmd is not None and cmd["type"] == "kick" and state not in ("ready", "set") \
                        and ball is not None:
                    kk = JointPush(st, ball, aim=float(cmd.get("aim", 0.0)), run_api=self.run_api)
                    self.kicks[r] = kk
                    self.want[r] = None              # one kick per decision
                    self.stats["kicks"] += 1
                if kk is not None:
                    out[r] = self._rows(w, st, kk.step(st), heads.get(r), now)
                    continue
                v = self.velocity(cmd) if state != "set" else [0.0, 0.0, 0.0]
                out[r] = self._rows(w, st, v, heads.get(r), now)
            return out

    def _rows(self, w, st, v, head, now):
        """One row, or (planning) a list of PLAN_N rows from the state's step on."""
        if self.plan_n > 0 and now.get("step") is not None:
            return w.plan(st, v, int(now["step"]), self.plan_n, head=head)
        return w.step(st, v, head=head)

    HEAD_I, HEAD_OFF_MAX, HEAD_V = 0.02, 0.8, 8.0     # the Engineer's head controller: integral gain per step, offset
                                                       # bound (rad), the goal's top speed (rad/s); 0.12 oscillated
                                                       # (pitch sd 0.35 rad walking; 0.02: 0.13, HEADLOOK 10-31)

    def head_row(self, r, st, now):
        """The head joints' targets of this control step (Engineer): the goal moves toward head_target at most its
        speed, the target is the goal plus an integral term on the measured angle (the platform PD lets the head sag
        under its weight: about 0.33 rad on the T1 at the hold)."""
        q = np.asarray(st["joint_pos"], float)[self.head_idx]
        des, sp = self.head_target(r, st, now)
        g = self.hgoal.get(r, q.copy())
        v = (sp or self.HEAD_V) * 0.02
        g = g + np.clip(des - g, -v, v)
        self.hgoal[r] = g
        off = np.clip(self.hoff.get(r, np.zeros(2)) + self.HEAD_I * (g - q), -self.HEAD_OFF_MAX, self.HEAD_OFF_MAX)
        self.hoff[r] = off
        return [float(x) for x in g + off]

    def act(self, view):
        with self.lock:
            now = self.localize(view["state"])
        if now.get("stoppages") != self.unit:
            self.unit = now.get("stoppages")
            self.ball = self.own = None
            self.ball_v = None
            self.unit_t = float(now.get("t_sim", 0.0))
            self.kicks.clear()
        if (view.get("observation") or {}).get("image_png_b64"):
            with self.lock:
                self.perceive(view["observation"], now)
        rows = self.rows(now)
        if not rows:
            return None
        acts = []
        for r, q in rows.items():
            if q and isinstance(q[0], (list, tuple)):   # a plan: rows from the state's step on
                acts.append({"type": "traj", "k0": int(now["step"]), "q": [[round(x, 5) for x in row] for row in q],
                             "entity": r})
            else:
                acts.append({"type": "joints", "q": [round(x, 5) for x in q], "entity": r})
        return {"acts": acts}

    def play(self, c):
        """The HTTP loop (core/client.py main calls it after start), the pattern the platform recommends at x1 (review
        doc realtime1): the control thread sends one batch of rows per control step and takes the next state from the
        act's own reply (it comes at the step the batch took effect, with the world's state then), `status` only when
        there is nothing to send; the camera thread (Reference.start_threads) perceives each new frame with the robots'
        state at the frame's step, the three tiles at once."""
        import time as _time
        stop = self.start_threads(c)
        last_k, nxt = None, None
        try:
            while True:
                now = nxt if nxt is not None else c.call("status")    # the act's reply carries the state at its effect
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
                    _time.sleep(0.2 * self.period)
                    continue
                last_k = now.get("step")
                with self.lock:
                    self.remember(self.localize(now))
                view = {"state": now, "observation": {}}
                body = self.act(view)
                if body is not None:
                    rep = c.call("act", body)
                    if not rep.get("http_status") and isinstance(rep.get("now"), dict):
                        nxt = rep["now"]
                text = self.message(view)              # the team formats: pose and ball sighting every 0.2 s
                if text:
                    self.say_async(c, text)
        finally:
            stop.set()


# ------------------------------------------------------------------------------------------------ the truth reference's plan
# soccer-rc-10 (Chi 2026-10-30, D4: improve the camera reference, never weaken the levels): the truth reference of the
# reference check (coach.Coach level "reference": every field robot goes for the ball, the in-walk kick, the goalkeeper on
# its line) ported from coach.py (plan_robot, Coach.roles, the press time; the branches the reference level takes; its
# constants as of soccer-rc-9: coach.COACH_LEVELS["reference"], UNSTICK, STEP, SHOT_AIM_Y) and driven by the camera
# estimates (the ball with its velocity carried over the camera latency, the opponents' jersey blobs) instead of the
# world's truth. builtin_players runs in the seat (numpy only), so the plan is a copy, not an import of coach.py.
CP_LV = dict(vmax=0.8, vlat=0.4, wmax=1.0, pos_tol=0.05, yaw_tol=0.08, shoot_m=7.5)
CP_UNSTICK = dict(stage_m=0.8, window_m=0.15, round_m=0.75, press_s=4.0, rest_s=3.0, back_m=1.0, keeper_m=1.0,
                  keeper_goal_side_m=0.2)
CP_STEP = dict(line_m=0.16, lat_tol=0.05, yaw_tol=0.15, approach_v=0.5)
CP_SHOT_AIM_Y, CP_TURN_TRANS = 0.8, 0.3


def cp_go(p, yaw, tgt, others, face=None, vmax=None, avoid=None):
    """coach.plan_robot's go(): walk to tgt (team frame) with the repulsion from the other robots, -> a walk command."""
    lv = CP_LV
    vmax = vmax or lv["vmax"]
    own = np.array([-HALF_L, 0.0])
    tgt = np.array([np.clip(tgt[0], -(HALF_L + 0.4), HALF_L + 0.4), np.clip(tgt[1], -(HALF_W + 0.4), HALF_W + 0.4)])
    if avoid is not None:
        c, rad, gk = avoid
        u = tgt - c
        dd = float(np.hypot(*u))
        if dd < rad + 0.35:
            u = u / dd if dd > 1e-6 else (own - c) / max(np.hypot(*(own - c)), 1e-6)
            tgt = c + (rad + 0.5) * u
        if gk and tgt[0] > PEN_AREA_L_X() - 0.5 and abs(tgt[1]) < PEN_AREA_W / 2 + 0.5:
            tgt[0] = PEN_AREA_L_X() - 0.6
    e = tgt - p
    dist = float(np.hypot(*e))
    if face is None:
        face = math.atan2(e[1], e[0]) if dist > 0.25 else yaw
    elif dist > 0.8:
        face = math.atan2(e[1], e[0])
    v = 1.6 * e
    for o in others:
        rel = p - o
        dd = float(np.hypot(*rel))
        if 1e-6 < dd < 0.75:
            v += 0.8 * (0.75 - dd) / 0.75 * rel / dd * 1.5
    if avoid is not None:
        rel = p - avoid[0]
        dd = float(np.hypot(*rel))
        if 1e-6 < dd < avoid[1] + 0.6:
            v += 2.5 * (avoid[1] + 0.6 - dd) * rel / dd
        if avoid[2] and p[0] > PEN_AREA_L_X() - 0.5 and abs(p[1]) < PEN_AREA_W / 2 + 0.5:
            v[0] -= 1.5
    sp = float(np.hypot(*v))
    if sp > vmax:
        v *= vmax / sp
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = c * v[0] + s * v[1], -s * v[0] + c * v[1]
    err = float(wrap(face - yaw))
    if abs(err) > 0.9:
        vx *= CP_TURN_TRANS
        vy *= CP_TURN_TRANS
    vx = float(np.clip(vx, -0.5 * vmax, vmax))
    vy = float(np.clip(vy, -lv["vlat"], lv["vlat"]))
    wz = float(np.clip(1.8 * err, -lv["wmax"], lv["wmax"]))
    if abs(vx) < 0.04 and abs(vy) < 0.04 and abs(wz) < 0.06:
        return dict(type="stand")
    return dict(type="walk", v=walk_api([vx, vy, wz]))


def PEN_AREA_L_X():
    """The penalty area's front edge (x, team frame) of the opponents' area."""
    return HALF_L - PEN_AREA_L


def cp_plan(me, ball, others, opps, role, ref):
    """coach.plan_robot for the reference level's roles (striker, keeper, support, idle): me = the robot's state."""
    lv = CP_LV
    p, yaw = np.array([me["pose"]["x"], me["pose"]["y"]]), float(me["pose"]["yaw"])
    goal, own = np.array([HALF_L, 0.0]), np.array([-HALF_L, 0.0])
    avoid = ref.get("avoid")
    face_ball = math.atan2(ball[1] - p[1], ball[0] - p[0])
    allo = list(others) + list(opps)
    if role == "idle":
        return dict(type="stand")
    if role == "keeper":
        y = float(np.clip(0.45 * ball[1], -GOAL_W / 2 + 0.3, GOAL_W / 2 - 0.3))
        return cp_go(p, yaw, np.array([-HALF_L + CP_UNSTICK["keeper_m"], y]), allo, face=face_ball, avoid=avoid)
    if role == "support":
        tgt = own + 0.42 * (ball - own)
        tgt[0] = min(tgt[0], -0.6)
        return cp_go(p, yaw, tgt, allo, face=face_ball, avoid=avoid)
    aim = goal.copy()
    if float(np.hypot(*(goal - ball))) < lv["shoot_m"]:      # a shot at the corner farther from the opponents
        best, gap = goal.copy(), -1.0
        for y in (CP_SHOT_AIM_Y, -CP_SHOT_AIM_Y):
            c = np.array([HALF_L, y])
            v = c - ball
            n = float(np.hypot(*v))
            d = min([abs(float(np.cross(v / n, o - ball))) for o in opps if 0 < float(np.dot(o - ball, v)) < n * n]
                    or [9.0])
            if d > gap:
                best, gap = c, d
        aim = best
    u = aim - ball
    u /= max(np.hypot(*u), 1e-6)
    left = np.array([-u[1], u[0]])
    rel = p - ball
    behind, lat = float(np.dot(rel, u)), float(np.dot(rel, left))
    face = math.atan2(u[1], u[0])
    if avoid is not None:                                # their free kick: wait outside the region
        return cp_go(p, yaw, ball + (avoid[1] + 0.5) * (own - ball) / max(np.hypot(*(own - ball)), 1e-6), allo,
                     face=face_ball, avoid=avoid)
    opp_d = min([float(np.hypot(*(o - ball))) for o in opps] or [9.0])
    if ref.get("rest"):                                  # back off out of the stuck radius, on the line
        return cp_go(p, yaw, ball - CP_UNSTICK["back_m"] * u, allo, face=face)
    my_d = float(np.hypot(*rel))
    if opp_d < 0.7 and my_d < 1.4 and behind < -0.2:
        ref["_act"] = "press"
        return cp_go(p, yaw, ball - 0.2 * u, allo, face=face)
    foot_s, ry = ("right", CP_STEP["line_m"]) if lat >= 0 else ("left", -CP_STEP["line_m"])
    Ps = ball - CP_UNSTICK["stage_m"] * u + ry * left
    err_y = float(wrap(face - yaw))
    if -CP_UNSTICK["stage_m"] - CP_UNSTICK["window_m"] < behind < -0.35 and abs(lat - ry) < CP_STEP["lat_tol"] and \
            abs(err_y) < CP_STEP["yaw_tol"]:
        power = 1.0 if float(np.hypot(*(goal - ball))) < lv["shoot_m"] else 0.6
        if ref.get("kickoff_touch"):
            power = 0.0
        c, s_ = math.cos(yaw), math.sin(yaw)
        vy = float(np.clip(1.5 * (ry - lat) * float(-s_ * left[0] + c * left[1]), -lv["vlat"], lv["vlat"]))
        cmd = dict(type="kick", style="step", power=power,
                   v=[round(min(lv["vmax"], CP_STEP["approach_v"]), 3), round(vy, 3),
                      round(float(np.clip(1.8 * err_y, -lv["wmax"], lv["wmax"])), 3)])
        if foot_s != "right":
            cmd["foot"] = foot_s
        return cmd
    if behind > -0.2:                                    # not behind the ball: go round it
        side = 1.0 if lat >= 0 else -1.0
        tgt = ball - CP_UNSTICK["round_m"] * u + side * CP_UNSTICK["round_m"] * left
        return cp_go(p, yaw, tgt, allo, face=face if np.hypot(*(p - tgt)) < 0.8 else None)
    return cp_go(p, yaw, Ps, allo, face=face, vmax=min(lv["vmax"], 0.3) if np.hypot(*(Ps - p)) < 0.3 else None)


class CoachPlanMixin:
    """decide(): in open play the truth reference's plan (cp_plan, chase roles) on the camera estimates; every other
    state (ready, set, penalty kick, shoot-out) and an unknown ball: the camera reference's own decide()."""

    def decide(self, now):
        ref = now["referee"]
        pk = ref.get("penalty_kick")
        if ref.get("state") != "play" or ref.get("shootout") or (pk and not pk.get("striker_touched")) \
                or self.ball is None:
            return super().decide(now)
        age = now["t_sim"] - self.ball[1]
        rs = now["robots"]
        mine = {r: np.array([rs[r]["pose"]["x"], rs[r]["pose"]["y"]]) for r in self.robots}
        near = min(float(np.hypot(*(q - self.ball[0]))) for q in mine.values()) < 0.7
        if not (age <= BALL_MEMORY_S or (near and age <= BALL_MEMORY_NEAR_S)):
            return super().decide(now)
        ball = self.ball_pred(now)
        opps = [o for (o, t) in self.opps if now["t_sim"] - t < 1.0]
        k = int(now.get("step") or 0)
        press = self.__dict__.setdefault("cp_press", {})
        rest = self.__dict__.setdefault("cp_rest", {})
        ko, fk = ref.get("kickoff"), ref.get("free_kick")
        their_ko = bool(ko and not ko.get("ball_in_play") and not ko.get("ours"))
        avoid = (np.array(ball, float), CENTER_R, fk.get("kind") == "goal_kick") \
            if fk and not fk.get("ball_in_play") and not fk.get("ours") else None
        kickoff_touch = bool(ko and ko.get("ours") and float(np.hypot(*ball)) < CENTER_R + 0.2)
        avail = [r for r in self.robots if not rs[r]["fallen"] and not rs[r]["penalized"]]
        dist = {r: float(np.hypot(*(mine[r] - ball))) for r in avail}
        roles = {r: "idle" for r in self.robots}
        gk = KEEPER if KEEPER in avail and N_TEAM >= 3 else None
        field = [r for r in avail if r != gk]
        if gk is not None:
            roles[gk] = "keeper"
            if in_own_area(ball) and all(dist[gk] <= dist[r] for r in field) and not their_ko and \
                    float(mine[gk][0]) < float(ball[0]) - CP_UNSTICK["keeper_goal_side_m"]:
                roles[gk] = "striker"
        for r in field:                                  # the chase plan: every field robot goes for the ball
            roles[r] = "support" if their_ko else "striker"
        out = {}
        for r in self.robots:
            st = rs[r]
            if st["fallen"] or st["penalized"] or st["command"]["type"] == "kick":
                continue
            role = roles[r]
            if ko and not ko.get("ball_in_play") and (not ko.get("ours") or role != "striker"):
                role = "idle"
            others = [mine[o] for o in self.robots if o != r and o in avail]
            rr = dict(avoid=avoid, kickoff_touch=kickoff_touch, rest=k < rest.get(r, -1))
            cmd = cp_plan(st, ball, others, opps, role, rr)
            if rr.get("_act") == "press":                # at most press_s pressing, then rest_s backing off
                if press.get(r) is None:
                    press[r] = k
                elif (k - press[r]) * 0.02 > CP_UNSTICK["press_s"]:
                    rest[r] = k + int(round(CP_UNSTICK["rest_s"] / 0.02))
                    press[r] = None
            else:
                press[r] = None
            out[r] = cmd
        return out


class CamCoach(CoachPlanMixin, Reference):
    """The Athlete camera reference on the truth reference's plan (CoachPlanMixin), over the x1 loop."""


class JointCamCoach(CoachPlanMixin, JointReference):
    """The Engineer reference program on the truth reference's plan (CoachPlanMixin), joint level."""


class Stand:
    """Starts, then stands still: every robot keeps its stand command (check policy)."""

    def __init__(self, spec, seat, seed=0):
        self.robots = [str(r) for r in spec["your_robots"]]

    def act(self, view):
        return None


class Random:
    """Seeded random commands, one robot per call (check policy)."""

    def __init__(self, spec, seat, seed=0):
        self.robots = [str(r) for r in spec["your_robots"]]
        self.g = np.random.default_rng(int(seed) * 7919 + 17)        # by seed, not by seat: mirror runs match

    def act(self, view):
        r = self.robots[int(self.g.integers(len(self.robots)))]
        x = self.g.random()
        if x < 0.1:
            return {"type": "kick", "power": round(float(self.g.random()), 3), "entity": r}
        if x < 0.2:
            return {"type": "stand", "entity": r}
        return {"type": "walk", "v": [round(float(v), 3) for v in self.g.uniform(-1, 1, 3)], "entity": r}


# ------------------------------------------------------------------------------------------------ ability-demand variants
# The capability framework's ability-demand test (review-notes/opponent_capability_design_zh.md §10): the reference
# with ONE ability switched off, played against each opponent level; the drop against the full reference is that
# level's measured demand for the ability. Screening players only (not in Sport.players(), never a task's oracle).
#   Physical     RefKick (kick power x 0.6, a random aim error of sd 0.2 rad per kick), RefLatency (decides on the
#                view of 0.3 s ago), RefSlow (walking speed x 0.7: within the T1's limits)
#   Competitive  Chase (no positioning: every field robot goes for the ball), RefDribble (no shooting decisions: every
#                kick in open play becomes walking the ball in), RefTemplate (the models' template of the tactics
#                audit: dribble + the second field robot following 1.5 m behind the ball)
#   (no passing: the reference never passes; no Adaptive variant: the reference does not change in a match)
# Simple is the simple legal baseline: the robot nearest the ball walks to it and kicks towards the goal, the others
# stand (the GameController states, kick-offs, penalty kicks and the shoot-out as the reference plays them).
def dribbler(me, ball, aim, power_far=0.6, first_touch=False, others=(), opps=(), fixed=False):
    """The models' dribble: behind the ball on the line to the aim, then walk through it (no kick). A kick-off's first
    touch and a fixed aim (penalty kick, shoot-out) stay the in-walk kick (the rules force those)."""
    if first_touch or fixed:
        return step_striker(me, ball, aim, power_far, first_touch, others, opps, fixed)
    p = np.array([me["pose"]["x"], me["pose"]["y"]])
    a = choose_aim(ball, aim)
    if a is None:
        c = -ball / max(np.hypot(*ball), 1e-6)
        return go(me, ball + 0.5 * c, face=math.atan2(c[1], c[0]), others=others)
    u = a - ball
    u /= max(np.hypot(*u), 1e-6)
    left = np.array([-u[1], u[0]])
    rel = p - ball
    face = math.atan2(u[1], u[0])
    behind, lat = float(np.dot(rel, u)), float(np.dot(rel, left))
    if behind > -0.15:                                   # not behind the ball: go round it
        side = 1.0 if lat >= 0 else -1.0
        rr = 0.9 if ball[0] < -HALF_L + 3.0 else 0.75
        tgt = ball - rr * u + side * rr * left
        return go(me, tgt, face=face if np.hypot(*(p - tgt)) < 0.8 else None, others=others, opps=opps)
    if abs(lat) > 0.22 or behind < -1.0:                 # line up right behind it
        return go(me, ball - 0.45 * u, face=face, others=others,
                  opps=[o for o in opps if np.hypot(*(o - ball)) > 0.6])
    return go(me, ball + 0.8 * u, face=face, others=others)   # walk the ball on


class _Off:
    """Mixin: the reference's decisions with one ability switched off (class attributes; see the list above)."""
    kick_power_scale = 1.0
    kick_aim_sd = 0.0
    walk_scale = 1.0
    view_delay_s = 0.0
    dribble = False
    follow_m = None

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self._vrng = np.random.default_rng([int(seed), 9173, ord(str(seat)[0])])
        self._views = []
        if self.dribble:
            self.kick = dribbler

    def act(self, view):
        if self.view_delay_s > 0:
            t = float((view.get("state") or {}).get("t_sim", 0.0))
            self._views.append((t, view))
            while len(self._views) > 1 and self._views[1][0] <= t - self.view_delay_s + 1e-9:
                self._views.pop(0)
            view = self._views[0][1]
        return super().act(view)

    def decide(self, now):
        out = super().decide(now)
        ref = now.get("referee") or {}
        if self.follow_m is not None and ref.get("state") not in ("ready", "set") and self.ball is not None \
                and now["t_sim"] - self.ball[1] <= BALL_MEMORY_S and not ref.get("shootout") \
                and not (ref.get("penalty_kick") or {}).get("striker_touched") is False:
            rs = now["robots"]
            ball = self.ball[0]
            goal = np.array([HALF_L, 0.0])
            u = goal - ball
            u /= max(np.hypot(*u), 1e-6)
            mine = {r: np.array([rs[r]["pose"]["x"], rs[r]["pose"]["y"]]) for r in self.robots}
            opps = [o for (o, t) in self.opps if now["t_sim"] - t < 1.0]
            for r in self.robots:
                st = rs[r]
                if r == KEEPER or r == self.striker_robot or st["fallen"] or st["penalized"] or \
                        st["command"]["type"] == "kick":
                    continue
                oth = [o for rr, o in mine.items() if rr != r]
                out[r] = go(st, ball - self.follow_m * u, face=math.atan2(ball[1] - mine[r][1], ball[0] - mine[r][0]),
                            others=oth, opps=opps)
        for r, cmd in out.items():
            if cmd.get("type") == "walk" and self.walk_scale != 1.0:
                out[r] = dict(cmd, v=[round(cmd["v"][0] * self.walk_scale, 3), round(cmd["v"][1] * self.walk_scale, 3),
                                      cmd["v"][2]])
            elif cmd.get("type") == "kick" and float(cmd.get("power", 0.0)) > 0.0 and \
                    (self.kick_power_scale != 1.0 or self.kick_aim_sd > 0):
                aim = float(np.clip(self._vrng.normal(0.0, self.kick_aim_sd), -0.3, 0.3)) if self.kick_aim_sd else 0.0
                out[r] = dict(cmd, power=round(float(cmd["power"]) * self.kick_power_scale, 3), aim=round(aim, 4))
        return out


class RefKick(_Off, Reference):
    kick_power_scale, kick_aim_sd = 0.6, 0.2


class RefLatency(_Off, Reference):
    view_delay_s = 0.3


class RefSlow(_Off, Reference):
    walk_scale = 0.7


class RefDribble(_Off, Reference):
    dribble = True


class RefTemplate(_Off, Reference):
    dribble, follow_m = True, 1.5


class Simple(Reference):
    """The simple legal baseline: in open play the robot nearest the ball walks to it and kicks towards the goal (the
    in-walk kick), the others stand; without a ball estimate robot 2 turns to look for it."""

    def decide(self, now):
        out = super().decide(now)
        ref = now.get("referee") or {}
        if ref.get("state") != "play" or ref.get("shootout") or \
                (ref.get("penalty_kick") or {}).get("striker_touched") is False:
            return out
        rs = now["robots"]
        ok = [r for r in self.robots if not rs[r]["fallen"] and not rs[r]["penalized"] and
              rs[r]["command"]["type"] != "kick"]
        ball = self.ball[0] if self.ball is not None and now["t_sim"] - self.ball[1] <= BALL_MEMORY_NEAR_S else None
        ko = ref.get("kickoff")
        for r in ok:
            out[r] = dict(type="stand")
        if ball is None:
            if "2" in ok:
                out["2"] = search(rs["2"])
            return out
        if ko and not ko.get("ball_in_play") and not ko.get("ours"):
            return out
        mine = {r: np.array([rs[r]["pose"]["x"], rs[r]["pose"]["y"]]) for r in self.robots}
        near = min(ok, key=lambda r: (float(np.hypot(*(mine[r] - ball))), r)) if ok else None
        if near is not None:
            first = bool(ko and ko.get("ours") and np.hypot(*ball) < CENTER_R + 0.2)
            out[near] = self.kick(rs[near], ball, np.array([HALF_L, 0.0]), first_touch=first)
        return out


class JointChase(JointReference):
    """JointReference with every field robot going for the ball (the Engineer track's chase baseline)."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.all_strike = True


class JointTemplate(_Off, JointReference):
    """JointReference playing the models' template (dribble + the follower 1.5 m behind the ball)."""
    dribble, follow_m = True, 1.5


class JointDribble(_Off, JointReference):
    dribble = True
