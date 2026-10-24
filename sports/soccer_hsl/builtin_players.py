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


def configure(spec):
    """The field and team numbers from the game spec (pitch, match), when it has them."""
    global HALF_L, HALF_W, GOAL_W, CENTER_R, PEN_MARK, PEN_AREA_L, PEN_AREA_W, N_TEAM, KEEPER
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
BALL_MEMORY_S, BALL_MEMORY_NEAR_S = 2.0, 6.0  # how long a ball estimate is used; longer when the ball is too close
                                              # to the feet for the head camera (it sees the floor from ~0.55 m on)
LV = dict(vmax=0.8, vlat=0.4, wmax=1.0, pos_tol=0.05, yaw_tol=0.08, shoot_m=7.0)
# the in-walk kick (style step; StepReference), as the scripted levels and the truth reference use it (soccer.STEP):
# line up on the kicking foot's line STEP_STAGE behind the ball (the ball still in the head camera's view, which
# starts ~0.55 m ahead), then send the kick walking in; the kick waits for the step that reaches the ball
STEP_LINE, STEP_STAGE, STEP_LAT_TOL, STEP_YAW_TOL, STEP_V = 0.16, 0.7, 0.06, 0.15, 0.5
TRUNK_TOP_Z = 0.85                            # overhead formats: the height at which a robot's shoulders are seen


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


def expected_radius_fn(st, K, C):
    """radius_at(v) for a head-camera tile: the ball's radius in pixels if its centre (at height BALL_R) were seen
    at image row v in the middle column (None above the horizon)."""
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
    return dict(type="walk", v=[round(vx, 2), round(vy, 2), round(wz, 2)])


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


def step_striker(me, ball, aim, power_far=0.6, first_touch=False, others=(), opps=(), fixed=False):
    """The striker with the in-walk kick: behind the ball on the kicking foot's line, then kick walking in."""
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
    if -STEP_STAGE - 0.25 < behind < -0.35 and abs(lat - ry) < STEP_LAT_TOL and abs(err) < STEP_YAW_TOL:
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
    return dict(type="walk", v=[0.0, 0.0, 0.6])


def image_of(obs):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB"))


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
        self.ball = None                                # (xy, t_sim): the ball estimate played with
        self.own = None                                 # (xy, t_sim): this seat's own latest sighting (team formats)
        self.mate = None                                # the teammate's latest message (team channel), with t_recv
        self.heard = set()                              # (from, k) of the messages read: each used once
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

    def perceive(self, obs, now):
        if self.overhead:
            return self.perceive_overhead(obs, now)
        tiles = {t["camera"]: t for t in obs.get("tiles") or []}
        if not obs.get("image_png_b64") or not tiles:
            return False
        img = image_of(obs)
        t_frame = now["t_sim"]
        est, opp = [], []
        for r in self.robots:
            st, t = now["robots"][r], tiles.get(f"robot{r}")
            if t is None or st["fallen"] or st["penalized"]:
                continue
            tile = np.ascontiguousarray(img[t["y"]:t["y"] + t["height"], t["x"]:t["x"] + t["width"]])
            for (u, v, n) in find_robots(tile, self.opp_colour):
                o = ball_from_pixel(u, v, st, self.K, self.C, z=0.78)
                if o is not None:
                    opp.append(o)
            prior = self.ball[0] if self.ball is not None and t_frame - self.ball[1] <= PRIOR_S else None
            gate = None if prior is None else (lambda u, v, st=st, q=prior: (lambda b: b is not None and float(
                np.hypot(*(b - q))) < PRIOR_GATE_M)(ball_from_pixel(u, v, st, self.K, self.C)))
            det = find_ball(tile, expected_radius_fn(st, self.K, self.C),
                            valid=lambda u, v, st=st: ball_on_pitch(ball_from_pixel(u, v, st, self.K, self.C)),
                            near_prior=gate)
            if det:
                b = ball_from_pixel(det[0], det[1], st, self.K, self.C)
                if b is not None:
                    est.append(b)
        if est:
            self.ball = (np.mean(est, axis=0), t_frame)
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
                if isinstance(j, dict) and isinstance(j.get("p"), list) and (self.mate is None or
                                                                            j.get("t", 0) >= self.mate.get("t", 0)):
                    self.mate = dict(j, t_recv=t_frame)
            except (ValueError, TypeError, KeyError):
                pass
        mb = (self.mate or {}).get("b")
        if mb is not None and self.mate.get("bt", -1) >= self.unit_t and \
                (self.ball is None or self.mate["bt"] > self.ball[1] + 0.05):
            self.ball = (np.array(mb[:2], float), float(self.mate["bt"]))   # the teammate saw it more recently
        return bool(est)

    def mate_pos(self, now):
        """{robot number: xy} of the teammate from its message of the last second (standing, on the pitch)."""
        m = self.mate
        if not self.team_fmt or m is None or now["t_sim"] - m.get("t", -9) > 1.0 or m.get("f"):
            return {}
        return {str(m.get("r")): np.array(m["p"][:2], float)}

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
        return json.dumps({"r": r, "p": [round(st["pose"]["x"], 3), round(st["pose"]["y"], 3), round(st["pose"]["yaw"], 3)],
                           "f": int(bool(st["fallen"] or st["penalized"])),
                           "b": None if own is None else [round(float(own[0][0]), 3), round(float(own[0][1]), 3)],
                           "bt": None if own is None else round(own[1], 2), "s": int(self.i_strike), "t": round(t, 2)},
                          separators=(",", ":"))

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
                ball = self.ball[0]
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
            claims = [x for x, c in ((me, self.i_strike), (str((self.mate or {}).get("r")), (self.mate or {}).get("s")))
                      if c and x in d_me]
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
    # and the bench spot after a removal penalty (x = -5 + 0.8 (n - 1), y = -4.85, facing the field). No visual
    # correction (field lines, goals): a preview oracle, not a localization benchmark.
    START_SPOT = staticmethod(lambda n: (-5.8 + 2.5 * (n - 1), -4.5, math.pi / 2))
    BENCH_SPOT = staticmethod(lambda n: (-5.0 + 0.8 * (n - 1), -4.85, math.pi / 2))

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
        if not hasattr(self, "anchor"):
            self.anchor, self.was_pen, self.period_seen = {}, {}, None
        ref = now.get("referee") or {}
        new_period = ref.get("period") != self.period_seen and ref.get("state") == "ready"
        if new_period:
            self.period_seen = ref.get("period")
        out = dict(now, robots={})
        for r, st in rs.items():
            o = st.get("odometry") or {"x": 0.0, "y": 0.0, "yaw": 0.0}
            odo = (float(o["x"]), float(o["y"]), float(o["yaw"]))
            pen = bool(st.get("penalized")) and not (st.get("penalized") or {}).get("in_place")
            if r not in self.anchor or new_period:
                self.anchor[r] = (self.START_SPOT(int(r)), odo)
            elif self.was_pen.get(r) and not pen:
                self.anchor[r] = (self.BENCH_SPOT(int(r)), odo)
            self.was_pen[r] = pen
            (ax, ay, ath), (ox, oy, oth) = self.anchor[r]
            dth = ath - oth
            dx, dy = odo[0] - ox, odo[1] - oy
            x = ax + math.cos(dth) * dx - math.sin(dth) * dy
            y = ay + math.sin(dth) * dx + math.cos(dth) * dy
            yaw = wrap(ath + odo[2] - oth)
            st = dict(st, pose={"x": x, "y": y, "yaw": yaw})
            st["imu"] = dict(st.get("imu") or {}, yaw=yaw)
            if st.get("trunk_quat") is not None:           # the attitude with the estimated heading (kick IK)
                w0, x0, y0, z0 = st["trunk_quat"]
                c, s_ = math.cos(yaw / 2), math.sin(yaw / 2)
                st["trunk_quat"] = [c * w0 - s_ * z0, c * x0 - s_ * y0, c * y0 + s_ * x0, c * z0 + s_ * w0]
            out["robots"][r] = st
        return out

    def act(self, view):
        now = self.localize(view["state"])
        if now.get("stoppages") != self.unit:         # a new unit (after a stoppage): forget the old ball estimate
            self.unit = now.get("stoppages")
            self.ball = self.own = None
            self.unit_t = float(now.get("t_sim", 0.0))
        self.perceive(view.get("observation") or {}, now)
        want = self.decide(now)
        todo = [r for r, cmd in want.items() if cmd["type"] == "kick" or cmd != self.last_cmd.get(r)
                or now["robots"][r]["command"].get("type") != cmd["type"]]
        if not todo:
            return None
        order = self.robots[self.rr:] + self.robots[:self.rr]
        r = next(x for x in order if x in todo)
        self.rr = (self.robots.index(r) + 1) % len(self.robots)
        self.last_cmd[r] = want[r]
        return {**want[r], "entity": r}

    def review(self, reply):
        self.ball = self.own = None
        stop = (reply or {}).get("stoppage") or {}
        return f"stoppage: {stop.get('kind')}", "camera reference player: same plan"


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
# (JointReference's own in-walk kick, built from the toolkit only: robot-only kinematics + the released walking policy;
# drill on soccer-rc-1, 2026-10-21: the ball 0.7-1.0 m ahead and 0.14-0.20 m to the right, 10 kicks: ball off at
# 3.2-4.2 m/s, no fall)
JK_GAIT_LIFT = {"right": (0.50, 0.68), "left": (0.00, 0.18)}
JK_GAIT_HOLD = {"right": 0.72, "left": 0.22}
JK_GAIT_RELEASE = {"right": 0.86, "left": 0.36}
JK_PARAMS = dict(reach_min=0.16, reach_max=0.40, side_max=0.08, back=0.08, height=0.07, follow=0.12, xmax=0.42,
                 land=0.10, land_h=0.035, n_wind=4, n_retract=4, speed_min=2.4, speed_max=4.0, lead=2, approach_max_s=2.0)


def _minjerk(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class JointKin:
    """The robot-only model's kinematics (the toolkit's /opt/robot/t1_robot_only.xml through t1_sim) at an observed
    state, in the team frame: the feet's sites, the strike point on the kicking foot, IK of one leg."""

    def __init__(self):
        import t1_sim                                     # the toolkit (/opt/robot/lib); its MuJoCo
        self.mj = t1_sim.mujoco
        self.default = t1_sim.DEFAULT
        self.sim = t1_sim.T1Sim()
        m = self.m = self.sim.m
        self.d = self.mj.MjData(m)
        self.site = {"left": m.site("left_foot").id, "right": m.site("right_foot").id}
        self.trunk = m.body("Trunk").id
        fb = m.body("right_foot_link").id
        box = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == fb and m.geom_contype[g])
        d = self.d
        d.qpos[:] = m.qpos0
        d.qpos[self.sim.rq + 3:self.sim.rq + 7] = [1, 0, 0, 0]
        d.qpos[self.sim.jq] = self.default
        self.mj.mj_kinematics(m, d)
        sid = self.site["right"]
        Rs = d.site_xmat[sid].reshape(3, 3)
        rel = Rs.T @ (d.geom_xpos[box] - d.site_xpos[sid])
        front = rel[0] + m.geom_size[box][0]
        self.sis = np.array([front - 0.03, 0.0, rel[2]])
        self.cols = {"left": np.arange(0, 6), "right": np.arange(6, 12)}
        self.qlo, self.qhi = self.sim.lo.copy(), self.sim.hi.copy()
        self.qlo[[3, 9]] = 0.15

    def set(self, st, q=None):
        d, s = self.d, self.sim
        d.qpos[s.rq:s.rq + 3] = [st["pose"]["x"], st["pose"]["y"], st["trunk_pos_z"]]
        d.qpos[s.rq + 3:s.rq + 7] = st["trunk_quat"]
        d.qpos[s.jq] = st["joint_pos"] if q is None else q
        self.mj.mj_kinematics(self.m, d)

    def ik(self, st, foot, target, Rt, q0, iters=12):
        m, d, s = self.m, self.d, self.sim
        q = np.array(q0, float)
        c = self.cols[foot]
        sid = self.site[foot]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            self.set(st, q)
            self.mj.mj_comPos(m, d)
            p = d.site_xpos[sid]
            R = d.site_xmat[sid].reshape(3, 3)
            e = np.r_[target - p, 0.5 * (np.cross(R[:, 0], Rt[:, 0]) + np.cross(R[:, 1], Rt[:, 1]) + np.cross(R[:, 2], Rt[:, 2]))]
            self.mj.mj_jacSite(m, d, jp, jr, sid)
            cols = s.jv[c]
            J = np.vstack([jp[:, cols], jr[:, cols]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
            n = float(np.abs(dq).max())
            if n > 0.15:
                dq *= 0.15 / n
            q[c] = np.clip(q[c] + dq, self.qlo[c], self.qhi[c])
        return q


class JointKick:
    """One in-walk kick at the joint level (the reference program's own, from the toolkit only): the walking policy
    walks on with v; at the kicking foot's lift-off (the policy's gait clock) with the ball (the camera estimate) in
    reach of that foot's swing, the kicking leg follows an inverse-kinematics path (wind back, a minimum-jerk swing
    through the ball along the heading turned by aim, retract) while the policy keeps the support leg with its gait
    clock held; then the policy puts the foot down. Called off after approach_max_s without a reachable step. The same
    geometry as the Athlete track's step kick (step_kick.py), executed through the joint interface at 20 ms rows and the
    deployment gains. step(st, walker, ball_xy_team, v) -> 12 targets for this control step (walker = T1Walk)."""

    def __init__(self, kin, power=1.0, aim=0.0, foot="right", params=None):
        self.k, self.P = kin, dict(JK_PARAMS, **(params or {}))
        self.speed = self.P["speed_min"] + (self.P["speed_max"] - self.P["speed_min"]) * float(power)
        self.aim, self.foot = float(aim), foot
        self.sup = "left" if foot == "right" else "right"
        self.phase, self.t, self.i, self.q, self.plan, self.done, self.cancelled = "approach", 0.0, 0, None, None, False, False

    def frames(self, st):
        a = st["pose"]["yaw"] + self.aim
        u = np.array([math.cos(a), math.sin(a), 0.0])
        return a, u, np.array([-u[1], u[0], 0.0])

    def reachable(self, st, ball):
        k = self.k
        k.set(st)
        a, u, lat = self.frames(st)
        sup = k.d.site_xpos[k.site[self.sup]].copy()
        kf = k.d.site_xpos[k.site[self.foot]].copy()
        sp = _rot_z(a) @ k.sis
        rel = np.array([ball[0], ball[1], 0.11]) - sup
        ahead = float(rel @ u)
        line = float((kf - sup) @ lat) + float(sp @ lat)
        side = float(rel @ lat) - line
        ok = self.P["reach_min"] <= ahead <= self.P["reach_max"] and abs(side) <= self.P["side_max"]
        return ahead, side, ok, sup, kf, u, lat, a

    def _plan(self, st, ball):
        P, k = self.P, self.k
        ahead, side, ok, sup, f0, u, lat, a = self.reachable(st, ball)
        sp = _rot_z(a) @ k.sis
        side = float(np.clip(side, -P["side_max"], P["side_max"]))
        line_off = float((f0 - sup) @ lat)
        lat_t = line_off + side
        strike = np.array([ball[0], ball[1], 0.11]) - u * (0.11 + 0.03)
        x_strike = float((strike - sp - sup) @ u)
        x_end = min(x_strike + P["follow"], P["xmax"])
        z = float(sup[2]) + P["height"]
        def pt(x, l, zz):
            return sup + u * x + lat * l + np.array([0.0, 0.0, zz - sup[2]])
        self.plan = dict(f0=f0, back=pt(-P["back"], lat_t, z), end=pt(x_end, lat_t, z),
                         land=pt(P["land"], line_off, float(sup[2]) + P["land_h"]), R=_rot_z(a))
        dist = x_end + P["back"]
        self.n_sw = max(3, int(round(1.875 * dist / max(self.speed, 0.5) / 0.02)))

    def step(self, st, walker, ball, v):
        P = self.P
        self.t += 0.02
        if self.phase == "approach":
            lo, hi = JK_GAIT_LIFT[self.foot]
            g = walker.gait
            if ball is not None and (lo <= g <= hi or (self.foot == "left" and g >= 0.98)):
                if self.reachable(st, ball)[2]:
                    self._plan(st, ball)
                    self.phase, self.i, self.q = "wind", 0, np.array(st["joint_pos"], float)
            if self.phase == "approach":
                if self.t >= P["approach_max_s"]:
                    self.done = self.cancelled = True
                return walker.step(st, v)
        pol = np.array(walker.step(st, v, stepping=True))
        walker.gait = JK_GAIT_HOLD[self.foot]
        pl, name = self.plan, self.phase
        n = {"wind": P["n_wind"], "swing": self.n_sw, "retract": P["n_retract"]}[name]
        s = min(1.0, (self.i + 1 + (P["lead"] if name == "swing" else 0)) / n)
        kk = _minjerk(s)
        tgt = (pl["f0"] + (pl["back"] - pl["f0"]) * kk if name == "wind" else
               pl["back"] + (pl["end"] - pl["back"]) * kk if name == "swing" else pl["end"] + (pl["land"] - pl["end"]) * kk)
        self.q = self.k.ik(st, self.foot, tgt, pl["R"], self.q)
        out = pol.copy()
        c = self.k.cols[self.foot]
        out[c] = self.q[c]
        self.i += 1
        if self.i >= n:
            self.i = 0
            nxt = {"wind": "swing", "swing": "retract", "retract": None}[name]
            if nxt is None:
                self.done, self.phase = True, "over"
                walker.gait = JK_GAIT_RELEASE[self.foot] - (0.0 if self.foot == "right" else 0.0)
            else:
                self.phase = nxt
        return [float(x) for x in out]


class JointReference(Reference):
    """The Engineer track's reference program (joint level, open robot control; soccer_hsl Engineer tasks): the camera
    reference's perception and decisions (walk / stand / in-walk kick per robot, from the head-camera tiles, the own
    robots' state and the referee) executed in this process at the joint level with the Engineer toolkit only: the
    released walking policy (/opt/robot/lib/t1_walk.py, T1Walk) turns each robot's velocity command into its 12 leg
    joint targets every 20 ms control step, sent as one batch of `joints` acts; a kick decision runs this program's own
    in-walk kick (JointKick: the robot-only kinematics of /opt/robot/lib/t1_sim.py, the policy keeping the support leg)
    with the camera's ball estimate. Reads no ball or opponent coordinates (none are served): the ball and the
    opponents only from the cameras, as every player.

    Over HTTP (core/client.py main) it runs its own loop (play): a control thread reads `status` every control step
    and sends the batch, a perception thread observes the cameras as fast as they come. In process (act(view)) one
    call per control step; images, when the view carries them, are perceived first."""

    every_s = 0.02
    DECIDE_S = 0.1                               # the camera reference's decisions every 0.1 game s

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        import os
        import sys
        import threading
        for p in ("/opt/robot/lib", os.path.join(os.path.dirname(os.path.abspath(__file__)), "seat", "lib")):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)
        import t1_walk
        self.walk = {r: t1_walk.T1Walk() for r in self.robots}
        self.kin = JointKin()
        self.kicks = {}                          # robot -> JointKick under way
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
        return self.ball[0]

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
        """{robot: 12 joint targets} for this control step (the robots that may act)."""
        t = float(now.get("t_sim", 0.0))
        rs = now["robots"]
        state = (now.get("referee") or {}).get("state")
        with self.lock:
            if t - self.dec_t >= self.DECIDE_S - 1e-9:
                self.dec_t = t
                self.want.update(self.decide(now))
                self.keep_clear(now, t)
            out = {}
            for r in self.robots:
                st = rs[r]
                w = self.walk[r]
                if st.get("fallen") or st.get("penalized"):
                    w.reset()
                    self.kicks.pop(r, None)
                    continue
                if (st.get("held_s") or 0) > 0:  # placed by the referee: start from standing
                    w.reset()
                    self.kicks.pop(r, None)
                    out[r] = [float(x) for x in w.step(st, (0.0, 0.0, 0.0))]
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
                if kk is None and cmd is not None and cmd["type"] == "kick" and state not in ("ready", "set"):
                    kk = JointKick(self.kin, power=float(cmd.get("power", 1.0)), aim=float(cmd.get("aim", 0.0)),
                                   foot=cmd.get("foot", "right"))
                    kk.v = self.velocity(cmd)
                    self.kicks[r] = kk
                    self.want[r] = None              # one kick per decision
                    self.stats["kicks"] += 1
                if kk is not None:
                    out[r] = kk.step(st, w, self.ball_now(t), kk.v)
                    continue
                v = self.velocity(cmd) if state != "set" else [0.0, 0.0, 0.0]
                out[r] = w.step(st, v)
            return out

    def act(self, view):
        with self.lock:
            now = self.localize(view["state"])
        if now.get("stoppages") != self.unit:
            self.unit = now.get("stoppages")
            self.ball = self.own = None
            self.unit_t = float(now.get("t_sim", 0.0))
            self.kicks.clear()
        if (view.get("observation") or {}).get("image_png_b64"):
            with self.lock:
                self.perceive(view["observation"], now)
        rows = self.rows(now)
        if not rows:
            return None
        return {"acts": [{"type": "joints", "q": [round(x, 5) for x in q], "entity": r} for r, q in rows.items()]}

    def play(self, c):
        """The HTTP loop (core/client.py main calls it after start): `status` (GET, no images) every control step and
        the batch of rows for the step after it; the cameras through a second client of the seat in a second thread
        (one observation in flight; each client keeps its own request pacing)."""
        import threading
        import time as _time
        seat_cls = type(c)
        eye = seat_cls(c.base, c.seat)
        stop = threading.Event()

        def see():
            while not stop.is_set():
                try:
                    v = eye.call("observe", {})
                except Exception:                    # a dropped connection: try again
                    _time.sleep(0.5)
                    continue
                now = v.get("now") or {}
                if now.get("done"):
                    break
                ob = v.get("observation") or {}
                if now.get("world") == "running" and ob.get("image_png_b64"):
                    with self.lock:
                        if now.get("stoppages") == self.unit:
                            self.perceive(ob, self.localize(now))
                else:
                    _time.sleep(0.2)

        th = threading.Thread(target=see, daemon=True)
        th.start()
        last_k = None
        try:
            while True:
                now = c.call("status")               # GET: the state without images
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
                    _time.sleep(0.01)
                    continue
                last_k = now.get("step")
                view = {"state": now, "observation": {}}
                body = self.act(view)
                if body is not None:
                    c.call("act", body)
                text = self.message(view)              # the team formats: pose and ball sighting every 0.2 s
                if text:
                    c.call("say", {"text": text})
        finally:
            stop.set()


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
