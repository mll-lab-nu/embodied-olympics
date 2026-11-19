# A copy of the sport's af_playbook.py for the practice player (it imports none of the sport's files; practice_player/sync.py).
"""The tackle football playbook (amfootball, 8 v 8): the decisions of the scripted levels (af_coach.py), of the
platform's reference players (builtin_players.py) and of the practice player (practice_player/af_plays.py, a copy).
One team of TEAM_SIZE (8) robots on the high-level commands of INTERFACES §3 (walk / stand / throw / snap / handoff /
tackle / block, the declarations kick / try), in the team's own frame (attacking +x). It reads a view `w` with w.k,
w.seed, w.truth(team) and w.referee(team): the scripted levels give it what their cameras would show (af_coach.CamView),
the reference players what they perceive themselves. No simulator import (afconst.py holds the rule constants).

Roles (assigned once per down by proximity to the formation spots, the squared-distance optimum so that no two paths
cross; again when the snapper or the quarterback is down; a robot fallen or off the field drops to the end, a short
team leaves the last roles out and stands its backs in the line's band):
  offence  C the centre (snaps, then blocks), Q the quarterback, GS / GW the guards (strong / weak side), TE the tight
           end (on the line, strong side), SE the split end (on the line, weak side, wide), RB the running back, WR the
           slot receiver (off the line, strong side). Five on the line (C, GS, GW, TE, SE), three backs.
  defence  N the nose and DS / DW the ends (the line), LS / LW the linebackers, CS / CW the corners (over the widest
           receivers), S the safety. "S" / "W" = the offence's strong / weak side as the defence reads it.

The physical game decides the tactics: a pass carries about 2.5 m (THROW_VMAX), a robot walks about 1.4 m/s, and a
robot that walks into another usually falls itself (the AMFOOTBALL spike: the hitter fell in 78-100 % of hits, the
carrier 0 %). So blockers do not charge: they walk to the point between their defender and the ball's path and hold
it (the `block` command, slowly, facing the defender), and the defender has to walk around them; a runner is stopped
by a tackle (the `tackle` command: approach + wrap; dead by down or forward progress) or by being walled in.

Plays: runs (dive, power, sweep, QB sneak; draw in the book) with blocking assignments; passes (concepts of short
routes, all catch spots within REACH_M of the quarterback (REACH_FRAC of the 42-degree range at THROW_VMAX); a
progression of reads, the quarterback stepping away from
pressure, a throw away rather than a sack; screen and play-action in the book). Kicks are declared (D3): punt / field
goal on 4th down, the try's points after a touchdown.

Before the snap (most of the work on this body: the false-start rule wants every trunk under 0.3 m/s for 1 s, and a
standing T1 drifts and turns): align -> set -> snap. The robots walk to their spots (gentle station keeping, sideways
only in the last 1.2 m, turning before side-stepping: the walking skill hardly turns while it steps sideways), keeping
clear of opponents and of downed robots; the set starts when the snap would be legal (`_legal`: the centre within the
snap's reach of the ball, every trunk onside, LINE_MIN in the line's band, the quarterback in reach, the play's rough
shape), everybody stands, and the centre snaps once every trunk has been still for a second by the playbook's own
position history (`_still`); with the play clock nearly out a legal formation stops where it is and snaps. A robot
beyond the line steps back before it walks across; the defence comes back straight or diagonally past the offence.

The levels differ only in decisions (STANDARDS A2: strictly L1 < L2 < L3; the practice player plays level 4 on the
true state):
  L1  offence: dives behind a static wall (the line steps forward and stands), a single hitch pass on 3rd and long,
      no steering on offence; 4th down: field goal in range, else punt; tries: 1. defence: three rush straight at
      the ball, the rest in a soft zone; the carrier is chased where it is and tackled late; decisions every 10 steps.
  L2  offence: dives and sweeps with man blocking (each blocker between its defender and the carrier), two pass
      concepts with one read, roles by proximity, steering around robots; 4th and inches beyond midfield: go.
      defence: man coverage, pursuit angles, the tackle from 1.4 m.
  L3  offence: four runs (path-aware blocking, the run away from the heavier side, the runner cutting off its
      blockers), four concepts with progressions (quicker under pressure; the draw, the screen and play-action are in
      the book but left out: on the T1 they fumbled or were sacked), the play call by down and distance
      and by the box, a 4th-down table, the two-point chart, the clock (hurry when behind late, milk when ahead), no
      late hits (everyone stops at the whistle). defence: alignment to the strength, run/pass read, contain on the
      edges, an alley-filling safety, at most two tacklers on the carrier (the rest cut off its lanes: fewer piles),
      interception tries, blitzes on obvious passing downs.
  L4  the practice player's (practice_player/team.py; never an official level): level 3 with the quick passing game
      (concept "quick", _pass4): a spread formation whose receivers sit on the line facing the quarterback, the
      throw to the receiver with the most room at its catch point (the defenders in front of or beside it at their
      closing speed) and a clear low lane, at once when one is open; with nobody open under pressure or late the
      quarterback runs: no blind throw-away (in the 11-06 matches 7 of 8 interceptions came from those).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

import afrules as FC

TEAM_SIZE = int(FC.TEAM_SIZE)
HALF_L = float(FC.HALF_L)
HALF_W = float(FC.HALF_W)
YD = float(FC.YD)
CONTROL_DT = float(FC.CONTROL_DT)
THROW_VMAX = float(getattr(FC, "THROW_VMAX", 4.7))
THROW_WINDUP_S = float(getattr(FC, "THROW_WINDUP_S", 0.4))
CATCH_Z = float(getattr(FC, "CATCH_Z", 0.70))
FG_RANGE = float(getattr(FC, "FG_RANGE", HALF_L - 25 * YD))
TO_GAIN = float(getattr(FC, "TO_GAIN", 10 * YD))

OFF_ROLES = ("C", "Q", "GS", "GW", "TE", "SE", "RB", "WR")      # priority: a short team drops from the end
LINE = ("C", "GS", "GW", "TE", "SE")
ELIGIBLE = ("TE", "SE", "RB", "WR", "Q")                        # the ends of the line and the backs
DEF_ROLES = ("N", "DS", "DW", "LS", "CS", "CW", "S", "LW")
DLINE = ("N", "DS", "DW")

RUNS = ("dive", "power", "sweep", "sneak", "draw")
CONCEPTS = ("stick", "slants", "flood", "screen", "bubble", "pa")

_L3 = dict(
    every=5, roles=True, avoid=True, steer_off=True, vmax=1.6, set_v=1.4, set_s=1.2, snap_at=14.0,
    runs=("dive", "power", "sweep", "sneak"), concepts=("stick", "slants", "flood", "bubble"), reads=4, lead=True,
    evade=True,
    throw_away=True, cut=True, block="path", run_away=True, box_read=True, pass_base=0.5,
    fourth="table", two_point=True, clock=True, whistle_stop=True, sprint=True,
    d_align="strength", cover="man", blitz=True, contain=True, alley=True, max_tacklers=2,
    tackle_r=1.5, intercept=True, pursue="angle", chase_v=1.6, d_late=False, loose=True)
LEVELS = {
    1: dict(_L3, every=10, roles=True, avoid=True, steer_off=False, set_v=1.6, snap_at=16.0,
            runs=("dive",), concepts=("hitch",), reads=1, lead=False, evade=False, throw_away=False, cut=False,
            block="wall", run_away=False, box_read=False, pass_base=0.0, fourth="kick",
            two_point=False, clock=False, whistle_stop=True, sprint=False,
            d_align="fixed", cover="soft", blitz=False, contain=False, alley=False, max_tacklers=8,
            tackle_r=0.9, intercept=False, pursue="direct", chase_v=1.4, d_late=True, loose=False),
    2: dict(_L3, runs=("dive", "sweep"), concepts=("stick", "slants"), reads=1, lead=True, evade=False,
            throw_away=False, cut=False, block="man", run_away=False, box_read=False,
            pass_base=0.4, fourth="basic", two_point=False, clock=False, whistle_stop=True, sprint=False,
            d_align="fixed", cover="man", blitz=False, contain=False, alley=False, max_tacklers=8,
            tackle_r=1.4, intercept=False, pursue="angle", chase_v=1.5, d_late=False, loose=True),
    3: dict(_L3),
    # level 4: the practice player's (never an official level): L3 + the quick passing game (_pass4: receivers sit
    # in the holes of the coverage facing the quarterback, a throw scored by the defenders' time to the catch point,
    # the arc chosen over the line when the low lane is blocked)
    4: dict(_L3, p4=True, concepts=("quick",), pass_base=0.6, throw_away=False),
}
FORWARD_M = 0.3                      # a pass lands at least this far ahead of the passer (a lateral is a live ball)
REACH_FRAC = 0.92                    # every level throws within this share of the skill throw's 42-degree range at
                                     # THROW_VMAX (REACH_M, set below from the ball's flight; amfootball-2: 6.0 m/s ->
                                     # about 3.5 m; up to amfootball-1 a fixed 2.45 m for 4.7 m/s). One rule for all
                                     # levels: they differ in decisions (which reads, the lead, the throw-away), not in
                                     # the arm (the skill layer's throw is the same for every team)
CRADLE_AHEAD = 0.36                  # the receiving arms' cradle ahead of the trunk
AVOID_M = 0.75                       # walk_cmd: the robots this near are pushed away from
SIDE_M = 0.6                         # the receivers keep this far inside the side lines
STEER_M = 1.6                        # steer: the robots on the path this near are walked around
STEER_REP_M = 0.95
BLOCK_GAP = 0.5                      # a blocker holds this far from its defender's trunk (toward the ball's path)
BLOCK_V = 0.35                       # m/s: a blocker in place mirrors its defender this slowly (no charging)
SET_TOL_M = 0.45                     # the formation is set when every robot is this near its spot ...
SET_HOLD_V = 0.2                     # ... and then holds it with steps this slow (the false-start rule: 0.3 m/s)
STAGE_DX = -1.85                     # the staging row behind the line (between the quarterback and the back)
FORM_STOP_M = 0.35                   # a robot this near its formation spot stands (the walking skill cannot creep)
FREEZE_PC_S = 4.6                    # with this little play clock left a legal formation stops to snap as it stands
SET_LEAD_S = 2.5                     # the set starts this long before the snap time (a standing T1 drifts and turns)
SHAPE_M = 0.9                        # the set needs every robot this near its spot (the play's shape) ...
LINE_MIN = max(1, TEAM_SIZE - 3)     # ... and this many in the line's band (afconst.LINE_MIN: 8-man football's 5)
C_TOL_M = 0.13                       # the centre's spot tolerance (the snap: within 0.6 m of the ball, onside)
SNAP_REACH_M = 0.58                  # the centre snaps from within this of the ball (the rule: 0.6)
ONSIDE_M = 0.3                       # at the snap every trunk this far on its own side of the line (the rule: 0.21)
QB_PASS_M = 0.45                     # the quarterback passes only from this far behind the line (the ball leaves ahead
                                     # of the trunk; a release beyond the line is an illegal forward pass)
QB_DEPTH = 1.4                      # the quarterback's depth behind the line (short shotgun)
# the quick passing game (level 4, _pass4)
BALL_K = 0.5 * 1.204 * 0.12 * math.pi * 0.075 ** 2 / 0.33   # the ball's drag per metre (/spec ball: cd 0.12, the
                                     # junior ball's 0.15 m diameter, 0.33 kg)
RELEASE_Z = 0.88                     # the wound-up hand's ball height at the release (drills 11-06: 0.85-0.90 m)


def _arc_range(v, th_deg=42.0, h0=RELEASE_Z):
    """the horizontal distance a ball released at v m/s, th_deg up, from h0 flies before it comes down to CATCH_Z (the
    drag of /spec's ball, 5 ms steps; Playbook._arc)"""
    x, z, vx, vz = 0.0, float(h0), v * math.cos(math.radians(th_deg)), v * math.sin(math.radians(th_deg))
    for _ in range(2000):
        sp = math.hypot(vx, vz)
        vx -= BALL_K * sp * vx * 0.005
        vz -= (9.81 + BALL_K * sp * vz) * 0.005
        x += vx * 0.005
        z += vz * 0.005
        if vz < 0 and z <= CATCH_Z:
            break
    return x


REACH_M = REACH_FRAC * _arc_range(THROW_VMAX)   # the quarterback throws within this (all levels; 6.0 m/s: 3.48 m)
LANE_Z = 1.35                        # a ball below this height is blocked by a robot under it (T1 1.2 m + arms)
LANE_R = 0.42                        # ... within this of the robot's trunk axis
Q4_SPOT = (-1.8, 0.9)                # the quarterback's throwing spot (dx, dy in units of s): a drop to the strong
                                     # side, beside and behind the guard (from behind the centre the guards stand in
                                     # the low lanes; a pass must land Q4_FORWARD_M ahead of the passer)
                                     # each receiver's landmark (dx, dy in units of s): hitches, the back's flat
Q4_DEF_V = 1.3                       # m/s: a defender's closing speed (the throw's threat model)
Q4_DEF_R = 0.5                       # a defender this near the catch point (in front of or beside the receiver) can
                                     # break the pass up; one behind the receiver cannot reach the ball first
HANDOFF_M = 0.8                      # the hand-off is given with the two trunks this near (the rule's limit: 1.0)
GENTLE_REP_M = 0.55                  # the formation walk: teammates push only this near ...
GENTLE_OMNI_M = 1.2                  # ... and the last metre is walked facing downfield (further: facing the way it
                                     # walks, so that its camera sees what is in the way: the levels see by camera)
CUT_KEEP = 0.35                      # the runner's bonus for keeping its last cut
RUN_V = 1.5                          # the ball carrier's top speed (a T1 cutting at 1.6 m/s fell more)
DOWNED_M = 0.85                      # keep this far from every robot on the ground
CLEAR_M = 1.0                        # ... and before the snap from every opponent (contacts came at 0.6-0.75 m), except
                                     # a robot holding its spot (HOLD_CLEAR_M: the defence may stand 0.85 m off the
                                     # ball)
HOLD_CLEAR_M = 0.7
DEAD_STOP_S = 1.0                    # whistle_stop: everyone stands this long after the ball is dead


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _q4_face(p, q):
    """the quick game's sitting receiver at p: facing the passer at q, turned Q4_TURN toward +x"""
    a = math.atan2(q[1] - p[1], q[0] - p[0])
    return _wrap(a - Q4_TURN if a > 0 else a + Q4_TURN)


def _unit(v):
    n = float(np.hypot(*v))
    return np.asarray(v, float) / n if n > 1e-9 else np.zeros(2)


def api_v(vx, vy, wz):
    """physical (m/s, m/s, rad/s) -> the walking command's [-1, 1] units"""
    hi, lo = FC.WALK_HI, FC.WALK_LO
    return [round(vx / hi[0] if vx >= 0 else vx / -lo[0], 4), round(vy / hi[1] if vy >= 0 else vy / -lo[1], 4),
            round(wz / hi[2] if wz >= 0 else wz / -lo[2], 4)]


def hungarian(cost):
    """min-cost assignment of the rows of `cost` (n x m, n <= m): the column of each row"""
    c = np.asarray(cost, float)
    n, m = c.shape
    if n == 0:
        return []
    INF = 1e18
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [0] * n
    for j in range(1, m + 1):
        if p[j]:
            out[p[j] - 1] = j - 1
    return out


def match(a_pts, b_pts, extra=None):
    """the pairing of the points a (rows) with the points b (fewer or more) by the shortest total distance; extra:
    an added cost matrix. Returns {i: j}."""
    if not a_pts or not b_pts:
        return {}
    c = np.array([[float(np.hypot(*(np.asarray(a) - np.asarray(b)))) for b in b_pts] for a in a_pts])
    if extra is not None:
        c = c + np.asarray(extra, float)
    if len(a_pts) <= len(b_pts):
        return {i: j for i, j in enumerate(hungarian(c))}
    cols = hungarian(c.T)
    return {i: j for j, i in enumerate(cols)}


def walk_cmd(me, tgt, face=None, vmax=1.6, others=(), stop_m=0.15, face_always=False, steer=False, others_v=None,
             kind="walk", downed=(), clear=(), gentle=False):
    """The walk command (API units) that takes robot `me` ({xy, yaw}) toward tgt (team frame), turning toward the
    target (or `face` near it; `face_always`: facing `face` all the way), sidestepping robots within AVOID_M; `steer`:
    it also steers around the robots ahead on its path that it closes in on (others_v: their velocities), slowing as
    it comes close (a touch is a fall or a foul). kind "block": the same with the blocking arms. downed: robots on
    the ground, kept clear of always (DOWNED_M: walking into a downed opponent is unnecessary roughness); clear: the
    opponents before the snap (CLEAR_M: a touch then is encroachment or a false start); gentle: the last metre at a
    speed proportional to the distance (the formation: the walking skill overshoots a spot it reaches at speed)."""
    p = np.asarray(me["xy"], float)
    yaw = float(me["yaw"])
    e = np.asarray(tgt, float) - p
    dist = float(np.hypot(*e))
    rep = np.zeros(2)
    am = STEER_REP_M if steer else AVOID_M
    if gentle:
        am = GENTLE_REP_M                                # the formation: only robots almost touching push
        if face is None:
            face = 0.0
    for o in others:
        dv = p - np.asarray(o, float)
        dd = float(np.hypot(*dv))
        if 1e-6 < dd < am:
            rep += dv / dd * (am - dd) / am * (1.6 if steer else 1.0)
    if dist < stop_m and float(np.hypot(*rep)) < 0.05:
        if face is None:
            return {"type": "stand"} if kind == "walk" else {"type": kind, "v": [0.0, 0.0, 0.0]}
        a = _wrap(face - yaw)
        if abs(a) < (0.3 if gentle else 0.15):
            return {"type": "stand"} if kind == "walk" else {"type": kind, "v": [0.0, 0.0, 0.0]}
        return {"type": kind, "v": api_v(0.0, 0.0, float(np.clip(1.5 * a, -1.0, 1.0)))}
    u = e / max(dist, 1e-6)
    sp = min(vmax, 0.4 + 1.2 * dist) if not gentle or dist > 1.0 else min(vmax, 0.12 + 0.6 * dist)
    vw = u * sp + rep * 0.8
    if steer and len(others):
        if others_v is None:
            others_v = [np.zeros(2)] * len(others)
        n = np.array([-u[1], u[0]])
        side, slow = np.zeros(2), 1.0
        for o, ov in zip(others, others_v):
            rel = np.asarray(o, float) - p
            d = float(np.hypot(*rel))
            ahead = float(rel @ u)
            if d < 1e-6 or d > STEER_M or ahead <= 0.0 or ahead > dist + 0.4:
                continue
            if float((u * sp - ov) @ rel) / d < 0.15:
                continue
            lat = float(rel @ n)
            if abs(lat) > 0.8:
                continue
            sgn = -1.0 if lat > 0.05 else 1.0 if lat < -0.05 else -1.0
            side += sgn * n * (STEER_M - d) / STEER_M * (0.8 - abs(lat)) / 0.8
            if d < 1.2:
                slow = min(slow, max(0.35, (d - 0.4) / 0.8))
        vw = (u + 1.6 * side) / max(float(np.hypot(*(u + 1.6 * side))), 1e-6) * sp * slow + rep * 1.0
    for pts, rad in ((downed, DOWNED_M), (clear, CLEAR_M)):   # never into a robot on the ground / an opponent
        for o in pts:                                            # before the snap
            dv = p - np.asarray(o, float)
            dd = float(np.hypot(*dv))
            if 1e-6 < dd < rad:
                n_ = dv / dd
                into = float(vw @ -n_)
                if into > 0.0:
                    vw = vw + into * n_                  # the component toward it removed ...
                vw = vw + n_ * (rad - dd) * 1.5          # ... and pushed away
    if gentle and dist < GENTLE_OMNI_M:
        face_always = True                               # the last metres sideways / backwards, facing downfield:
                                                         # no turning on the spot in a crowd
    head = face if (face is not None and (face_always or dist <= 0.6)) else math.atan2(vw[1], vw[0])
    a = _wrap(head - yaw)
    if abs(a) > 2.7:
        a = abs(a)
    wz = float(np.clip(2.0 * a, -1.6, 1.6))
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1]
    if abs(a) > 0.9 and not face_always:                 # turn first: the walking skill hardly turns while it steps
        vx *= 0.3                                        # sideways (1.6 rad/s asked with 0.5 m/s sideways: 0.14 rad/s
        vy *= 0.15                                       # done; on the spot 0.76 rad/s)
    vx = float(np.clip(vx, -0.6, vmax))                  # the walking skill's safe envelope (flagfootball's levels:
    vy = float(np.clip(vy, -0.5, 0.5))                   # beyond it the T1 falls far more often)
    return {"type": kind, "v": api_v(vx, vy, wz)}


# ---------------------------------------------------------------- formation, routes, concepts
# a spot: (dx from the scrimmage line, dy in units of the play's strong side s). The centre stands ahead of the rest
# of the line (its own lane along the line, the snap's reach of the ball), the line in the band LINE_MIN counts.
SPOTS = {"C": (-0.45, 0.0), "GS": (-0.85, 0.8), "GW": (-0.85, -0.8), "TE": (-0.8, 1.62), "SE": (-0.8, -3.4),
         "Q": (-QB_DEPTH, -0.35), "RB": (-2.45, 0.35), "WR": (-1.55, 3.0)}
SPOTS_TIGHT = dict(SPOTS, SE=(-0.8, -2.4), WR=(-1.5, 2.3), RB=(-2.3, 0.35))   # short yardage / goal line
SPOTS4 = dict(SPOTS, TE=(-0.8, 1.8), SE=(-0.8, -2.9), WR=(-0.8, 3.0), Q=(-1.4, 0.0), RB=(-2.0, 0.6))
                                     # the quick game's formation: the receivers spread on the line (0.8 m behind
                                     # it, as SPOTS' ends: at 0.4 m a robot stopping within FORM_STOP_M of its spot
                                     # was often offside, the set never began: 8 delay-of-game fouls a match, 11-06)
Q4_SLANT = {}                        # routes for the wide receivers (role -> end point (dx, dy in units of s)): none.
                                     # Shallow crosses and slants were tried (11-06): the walking skill keeps neither a
                                     # heading nor turns while it walks (asked 1 rad/s it turns 0.1-0.2), so a receiver
                                     # on a route reached its catch window late and facing away (CATCH_FACING 70 deg)
Q4_TURN = 0.8                        # rad: a sitting receiver faces the passer turned this far toward the goal: within
                                     # CATCH_FACING (1.22) of the ball, and after the catch a short turn upfield
Q4_FORWARD_M = 0.7                   # a quick pass lands this far ahead of the passer's trunk at least (the ball leaves
                                     # ~0.35 m ahead of it: nearer, the pass goes backward, a live ball)
Q4_SIT = ("TE", "WR", "SE")          # the receivers sit on the line facing the quarterback: quick passes, the gain
                                     # after the catch
# routes: (waypoints, settle time); waypoint (dx from the line, dy in units of s); a receiver settles at its last one
ROUTES = {
    "te_stick": ([(0.3, 1.7), (0.8, 1.3)], 1.3),
    "te_flat": ([(-0.1, 2.2)], 1.0),
    "te_seam": ([(0.4, 1.4), (1.0, 0.9)], 1.5),
    "te_block": ([(-0.3, 1.6)], 99.0),
    "wr_slant": ([(0.1, 2.6), (0.8, 1.2)], 1.5),
    "wr_hitch": ([(0.3, 2.4), (0.4, 1.9)], 1.4),
    "wr_bubble": ([(-0.9, 2.4)], 0.5),
    "wr_go": ([(2.5, 3.0), (5.0, 3.0)], 99.0),
    "se_slant": ([(0.3, -2.7), (0.9, -1.3)], 1.6),
    "se_hitch": ([(0.4, -2.2), (0.5, -1.6)], 1.5),
    "se_go": ([(2.5, -3.4), (5.0, -3.4)], 99.0),
    "rb_flat": ([(-1.2, -1.2), (-0.6, -1.9)], 1.1),
    "rb_flat_s": ([(-1.2, 1.2), (-0.6, 1.9)], 1.1),
    "rb_check": ([(-0.6, -1.0)], 0.9),
    "rb_swing": ([(-1.6, 1.6), (-1.4, 2.4)], 0.7),
    "rb_block": ([(-1.6, 0.4)], 99.0),
}
PLAYS = {
    "hitch": dict(TE="te_stick", WR="wr_go", SE="se_go", RB="rb_block", reads=("TE",)),
    "stick": dict(TE="te_stick", WR="wr_hitch", SE="se_slant", RB="rb_flat", reads=("TE", "WR", "RB", "SE")),
    "slants": dict(TE="te_flat", WR="wr_slant", SE="se_slant", RB="rb_check", reads=("WR", "SE", "TE", "RB")),
    "flood": dict(TE="te_seam", WR="wr_hitch", SE="se_go", RB="rb_flat_s", reads=("WR", "TE", "RB")),
    "screen": dict(TE="te_block", WR="wr_go", SE="se_go", RB="rb_swing", reads=("RB",), quick=True, release=True),
    "bubble": dict(TE="te_block", WR="wr_bubble", SE="se_go", RB="rb_block", reads=("WR",), quick=True),
    "pa": dict(TE="te_seam", WR="wr_slant", SE="se_hitch", RB="rb_block", reads=("TE", "WR", "SE"), fake=True),
    # level 4's quick game (_pass4: slants and a check-down; these routes only name the shape)
    "quick": dict(TE="te_stick", WR="wr_hitch", SE="se_slant", RB="rb_flat_s", reads=("WR", "TE", "SE", "RB")),
}
# runs: the hole (dy in units of the run's side r) and the lead blocker
RUN_HOLE = {"dive": 0.4, "power": 1.2, "sweep": 3.0, "sneak": 0.25, "draw": 0.3}


class Playbook:
    def __init__(self, team, level):
        self.team, self.level = team, int(level)
        self.rng_team = team                  # the random streams' key (SEATVAR: the opponent's role, not its team)
        self.lv = dict(LEVELS[self.level])
        self.cam_latency = None
        self.steer = self.lv["avoid"]
        self.seed = 0
        self.reset()

    def reset(self):
        self.play = None                      # the call for the coming / current down
        self.down_key = None
        self.k0 = None                        # the step the current play's snap was seen
        self.t = 0.0
        self.roles = None
        self.roles_key = None
        self.droles = None
        self.droles_key = None
        self.assign = {}                      # blocker -> defender (offence) or defender -> receiver (defence)
        self.assign_k = -10 ** 9
        self.target = None
        self.set_k = None                     # the step the formation was set (the false-start rule: 1 s still)
        self.dead_k = None
        self.handed = False
        self.thrown = False
        self.rushers = []
        self.their_qb = None
        self.cut_a = {}
        self.tally = {}
        self.hist = deque(maxlen=40)

    def perceive(self, w):
        """What the team sees (no camera model: af_coach.Coach adds one)."""
        return w.truth(self.team)

    def _rng(self, k):
        return np.random.default_rng([int(self.seed), 9001, int(k), ord(self.rng_team), self.level])

    # ---------------------------------------------------------------- helpers
    def _mine_all(self):
        return [f"{self.team}{i}" for i in range(1, TEAM_SIZE + 1)]

    def _ok(self, tr, r):
        o = tr["robots"].get(r)
        return o is not None and not o.get("injured") and not o.get("fallen")

    def _xy(self, tr, r):
        return np.asarray(tr["robots"][r]["xy"], float)

    def _v(self, tr, r):
        return np.asarray(tr["robots"][r].get("v", (0.0, 0.0)), float)

    def _opps(self, tr, up=False):
        return [(r, o) for r, o in tr["robots"].items() if r[0] != self.team and not o.get("injured")
                and not (up and o.get("fallen"))]

    def _others(self, tr, me, skip=()):
        return [np.asarray(o["xy"], float) for r, o in tr["robots"].items()
                if r != me and r not in skip and not o.get("injured")]

    def _others_v(self, tr, me, skip=()):
        return [np.asarray(o.get("v", (0.0, 0.0)), float) for r, o in tr["robots"].items()
                if r != me and r not in skip and not o.get("injured")]

    def _go(self, tr, r, tgt, face=None, vmax=None, avoid=True, face_always=False, skip=(), kind="walk", stop_m=0.15,
            clear=(), gentle=False):
        me = tr["robots"][r]
        oth = self._others(tr, r, skip) if avoid else ()
        return walk_cmd(me, tgt, face, vmax or self.lv["vmax"], oth, stop_m=stop_m, face_always=face_always,
                        steer=self.steer and avoid, others_v=self._others_v(tr, r, skip) if avoid else None, kind=kind,
                        downed=self._downed(tr, r), clear=clear, gentle=gentle)

    def _downed(self, tr, me):
        return [np.asarray(o["xy"], float) for r, o in tr["robots"].items()
                if r != me and o.get("fallen") and not o.get("injured")]

    def _face_to(self, tr, r, p):
        d = np.asarray(p, float) - self._xy(tr, r)
        return math.atan2(d[1], d[0])

    def _face_ball(self, tr, r):
        if tr.get("ball") is None or r not in tr["robots"]:
            return None
        return self._face_to(tr, r, tr["ball"][:2])

    def _nearest_opp(self, tr, p, up=True):
        best, bd = None, 1e9
        for r, o in self._opps(tr, up):
            d = float(np.hypot(*(np.asarray(o["xy"], float) - p)))
            if d < bd:
                best, bd = r, d
        return best, bd

    def _clip_y(self, y, m=SIDE_M):
        return float(np.clip(y, -HALF_W + m, HALF_W - m))

    def _ball_state(self, tr):
        bs = tr.get("ball_state")
        if bs:
            return bs
        if tr.get("holder") is not None:
            return "held"
        return "air" if float(tr.get("ball_z") or 0.0) > 0.3 else "loose"

    # ---------------------------------------------------------------- the decision
    def decide(self, w):
        if w.k % self.lv["every"]:
            return {}
        self.seed = w.seed
        tr = self.perceive(w)
        ref = w.referee(self.team)
        self._track(w.k, tr)
        self.steer = self.lv["avoid"] and (ref["possession"] != "us" or self.lv["steer_off"])
        out = {}
        st = ref["state"]
        if st in ("dead", "ready"):
            if self.k0 is not None or self.dead_k is None:
                self.dead_k = w.k
            self.k0 = None
            if self.lv["whistle_stop"] and st == "dead" and (w.k - self.dead_k) * CONTROL_DT < DEAD_STOP_S:
                out = {r: {"type": "stand"} for r in self._mine_all() if r in tr["robots"]}
            else:
                out = self._pre_snap(w.k, tr, ref)
        elif st == "play":
            if self.k0 is None:
                self.k0 = w.k
                self.assign, self.assign_k = {}, -10 ** 9
                self.target = None
                self.handed = self.thrown = False
                self.rushers = []
                self.dead_k = None
                self.their_qb = None
                self.cut_a = {}
                if self.play is None:
                    self.play = self._call(w.k, tr, ref)
            self.t = (w.k - self.k0) * CONTROL_DT
            if self.play is None:
                self.play = self._call(w.k, tr, ref)
            out = self._in_play(w.k, tr, ref)
        for r in list(out):
            o = tr["robots"].get(r, {})
            if o.get("fallen") or o.get("injured"):
                out.pop(r)
            elif out[r] is not None and "grip" not in out[r]:
                out[r] = dict(out[r], grip="close")       # hands closed, ready to take a ball
        return out

    # ---------------------------------------------------------------- the call
    def _box(self, tr, ref, y0):
        """the defenders within 2.5 m of the ball across and 3 m beyond the line"""
        los = ref["scrimmage_x"]
        return sum(1 for _, o in self._opps(tr) if los < o["xy"][0] < los + 3.0 and abs(o["xy"][1] - y0) < 2.5)

    def _late(self, ref):
        """(seconds left in the game's last half or None, score difference)"""
        diff = ref["score"]["us"] - ref["score"]["them"]
        left = ref.get("clock_left_s")
        if ref.get("period") == 2 and left is not None:
            return float(left), diff
        return None, diff

    def _call(self, k, tr, ref):
        rng = self._rng(k)
        lv = self.lv
        if ref["possession"] != "us":
            blitz = False
            if lv["blitz"]:
                dist = float(ref.get("distance_m") or TO_GAIN)
                blitz = (ref["down"] >= 3 and dist > 1.5) or rng.random() < 0.15
            return dict(kind="defence", side=1.0, concept=None, blitz=blitz)
        los = float(ref["scrimmage_x"])
        down = int(ref.get("down") or 1)
        dist = float(ref.get("distance_m") or TO_GAIN)
        y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
        left, diff = self._late(ref)
        side = 1.0 if rng.random() < 0.5 else -1.0
        if lv["roles"] and abs(y0) > 2.5:                 # the strong side toward the wide side of the field
            side = -1.0 if y0 > 0 else 1.0
        tight = False
        # the declarations: the try, the 4th down
        if ref.get("try_points") is not None or ref.get("try_options"):
            pts = self._try_points(ref)
            if pts == 1:
                return dict(kind="try_kick", side=side, concept=None, tight=False)
            kind = "pass" if (lv["pass_base"] > 0 and rng.random() < 0.5) else "run"
            run = "sneak" if "sneak" in lv["runs"] and kind == "run" else lv["runs"][0]
            return dict(kind=kind, side=side, concept=run if kind == "run" else self._pick_concept(rng, goal=True),
                        tight=kind == "run", run_side=side)
        kick = self._fourth(ref, los, down, dist, left, diff) if down == 4 else None
        if kick:
            return dict(kind=kick, side=side, concept=None, tight=False)
        # run or pass
        p = lv["pass_base"]
        if self.level == 1:
            p = 0.6 if (down == 3 and dist > 1.5) else 0.0
        else:
            if down == 1:
                p = p * 0.9
            elif dist > 1.8:
                p = min(0.85, p + 0.25 + 0.1 * (down - 2))
            elif dist < 0.7:
                p = p * 0.3
            if lv["box_read"]:
                box = self._box(tr, ref, y0)
                p = float(np.clip(p + 0.12 * (box - 4), 0.1, 0.9))
            if lv["clock"] and left is not None:
                if diff < 0 and left < 150:
                    p = max(p, 0.75)
                elif diff > 0 and left < 240:
                    p = min(p, 0.15)
            if self.tally:
                run, pas = self.tally.get("run"), self.tally.get("pass")
                if run and pas and run[0] >= 3 and pas[0] >= 3:
                    p = float(np.clip(p + 0.15 * np.sign(pas[1] / pas[0] - run[1] / run[0]), 0.1, 0.9))
        if lv.get("pass_share") is not None:             # a fixed share of pass plays (the reference's runs only)
            p = float(lv["pass_share"])
        kind = "pass" if rng.random() < p else "run"
        if kind == "run":
            runs = list(lv["runs"])
            if "sneak" in runs and not (dist < 0.45 and down >= 3):
                runs.remove("sneak")
            if "sneak" in runs:
                run = "sneak"
                tight = True
            else:
                if "draw" in runs and dist < 1.5:
                    runs.remove("draw")
                run = runs[int(rng.integers(len(runs)))] if runs else "dive"
                tight = dist < 0.7 and lv["roles"]
            return dict(kind="run", side=side, concept=run, tight=tight, run_side=side)
        return dict(kind="pass", side=side, concept=self._pick_concept(rng, goal=HALF_L - los < 3.0), tight=False)

    def _pick_concept(self, rng, goal=False):
        cons = [c for c in self.lv["concepts"] if c in PLAYS]
        if goal and len(cons) > 1:
            cons = [c for c in cons if c not in ("screen", "bubble")] or cons
        return cons[int(rng.integers(len(cons)))]

    def _try_points(self, ref):
        if not self.lv["two_point"]:
            return 1
        diff = ref["score"]["us"] - ref["score"]["them"]    # the touchdown's 6 already in
        left, _ = self._late(ref)
        if diff in (-2, -5, -9, -10, -12, 1, 5, -16):
            return 2
        if left is not None and left < 120 and diff in (-1, -8):
            return 2
        return 1

    def _fourth(self, ref, los, down, dist, left, diff):
        """the 4th-down declaration: "punt", "field_goal" or None (go for it)"""
        opts = ref.get("kick_options") or []
        fg = "field_goal" in opts or los >= FG_RANGE - 1e-6
        ot = ref.get("overtime") is not None or ref.get("period") in ("ot", "ot_try")
        mode = self.lv["fourth"]
        if mode == "kick":
            return "field_goal" if fg else "punt"
        if mode == "basic":
            if fg and not (dist < 0.3 and los > HALF_L - 2.0):
                return "field_goal"
            if dist < 0.5 and los > 0.0:
                return None
            return None if ot else "punt"
        # the table (L3): go when short or when the clock says so
        late = left is not None and left < 180
        if ot:
            if fg and diff >= -3 and not (dist < 0.6 and diff < 0):
                return "field_goal"
            return None
        if late and diff < 0:
            if fg and -3 <= diff:
                return "field_goal"
            return None                                    # behind late: go
        if fg:
            if dist < 0.35 and los > HALF_L - 1.5:
                return None                                # 4th and goal from inside the 5: go
            return "field_goal"
        if dist < 0.6 and los > -3.0:
            return None
        if dist < 0.35 and los > -9.0:
            return None
        if late and diff > 0 and los < -3.0:
            return "punt"
        return "punt"

    # ---------------------------------------------------------------- before the snap
    def _assign_roles(self, tr, spots, names, cur):
        """robots to roles (`names`, priority order) near their `spots`: the robots that can play first (by
        proximity when the level reads roles, else by number), the fallen ones next, the ones off the field last"""
        base = self._mine_all()
        rob = tr["robots"]
        ok = [r for r in base if self._ok(tr, r)]
        down = [r for r in base if r in rob and not rob[r].get("injured") and r not in ok]
        if self.lv["roles"] and len(ok) > 1:
            n = min(len(ok), len(names))
            sp = spots[:n]
            wt = np.array([[2.0 if i < 2 else 1.0] * len(ok) for i in range(n)])
            cost = np.array([[float(np.hypot(*(self._xy(tr, r) - np.asarray(x)))) ** 2 for r in ok] for x in sp]) * wt
            # squared distances: the cheapest assignment has no crossing paths (no traffic jams on the way)
            cols = hungarian(cost)
            order = [ok[j] for j in cols]
            if cur:                                        # keep the current order unless the new one saves 1 m
                cur_ok = [r for r in cur if r in ok][:n]
                if len(cur_ok) == n:
                    cc = sum(cost[i, ok.index(r)] for i, r in enumerate(cur_ok))
                    nc = sum(cost[i, ok.index(r)] for i, r in enumerate(order))
                    if nc > cc - 1.0:
                        order = cur_ok
            ok = order + [r for r in ok if r not in order]
        return ok + down + [r for r in base if r not in ok and r not in down]

    def role(self, tr, defence=False):
        """{role: robot} of the robots on the field, in priority order"""
        names = DEF_ROLES if defence else OFF_ROLES
        order = (self.droles if defence else self.roles) or self._mine_all()
        rob = tr["robots"]
        on = [r for r in order if r in rob and not rob[r].get("injured")]
        return dict(zip(names, on))

    def _formation(self, ref, play, roles):
        los = float(ref["scrimmage_x"])
        y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
        s = play["side"]
        spots = SPOTS_TIGHT if play.get("tight") else SPOTS
        n_line = sum(1 for ro in roles if ro in LINE)
        if n_line < min(LINE_MIN, len(roles)):          # a short team: the backs stand in the line's band
            spots = dict(spots, Q=(-1.0, spots["Q"][1]), RB=(-1.0, 1.0), WR=(-1.0, 2.6))
        quick = self.lv.get("p4") and play.get("concept") == "quick" and not play.get("tight") and \
            n_line >= min(LINE_MIN, len(roles))
        if quick:
            spots = SPOTS4
        q_spot = np.array([los + Q4_SPOT[0], self._clip_y(y0 + Q4_SPOT[1] * s, 1.0)])
        f = {}
        for ro, r in roles.items():
            dx, dy = spots[ro]
            p = np.array([los + dx, self._clip_y(y0 + dy * s, 0.4)])
            face = 0.0
            if quick and ro in Q4_SLANT:                   # the wide receivers face their crosses' end points
                dx2, dy2 = Q4_SLANT[ro]
                face = math.atan2(y0 + dy2 * s - p[1], los + dx2 - p[0])
            elif quick and ro in Q4_SIT:                   # the sitting receivers face the passer turned Q4_TURN
                face = _q4_face(p, q_spot)                 # toward the goal (the run after the catch)
            f[r] = (p, face)
        return f

    def _pre_snap(self, k, tr, ref):
        key = (ref["possession"], ref.get("down"), ref["scrimmage_x"], ref.get("try_points"), ref.get("period"),
               tuple(ref.get("try_options") or ()))
        if key != self.down_key or self.play is None:
            self._score_last(ref)
            self.down_key = key
            self.play = self._call(k, tr, ref)
            self.set_k = None
        if ref["possession"] != "us":
            return self._def_align(tr, ref)
        out = {}
        los = float(ref["scrimmage_x"])
        y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
        s0 = self.play["side"]
        spots_t = SPOTS_TIGHT if self.play.get("tight") else \
            SPOTS4 if (self.lv.get("p4") and self.play.get("concept") == "quick") else SPOTS
        spots = [(los + spots_t[ro][0], self._clip_y(y0 + spots_t[ro][1] * s0, 0.4)) for ro in OFF_ROLES]
        inj = frozenset(r for r in self._mine_all() if tr["robots"].get(r, {}).get("injured") or r not in tr["robots"])
        cq = self.role(tr) if self.roles else {}
        if self.roles_key != (key, inj) or any(not self._ok(tr, cq[x]) for x in ("C", "Q") if x in cq):
            self.roles = self._assign_roles(tr, spots, OFF_ROLES, None)   # once per down (again when the snapper or
            self.roles_key = (key, inj)                                    # the quarterback is down)
        roles = self.role(tr)
        f = self._formation(ref, self.play, roles)
        pc = ref["play_clock_s"] if ref.get("play_clock_s") is not None else 25.0
        at = self.lv["snap_at"]
        left, diff = self._late(ref)
        if self.lv["clock"] and left is not None:
            if diff < 0 and left < 150:
                at = 22.0                                  # hurry
            elif diff > 0 and left < 240:
                at = 4.0                                   # milk the play clock
        aligned, off = self._legal(tr, ref, roles, f, los, y0)
        # align (walk to the spots) -> set (stand still, from SET_LEAD_S before the snap time) -> snap once every
        # trunk has been still for set_s (the false-start rule: no trunk over 0.3 m/s in the last second)
        if self.set_k is not None:
            spot_c = np.asarray(ref.get("ball_spot") or (los, y0), float)
            far = any(np.hypot(*(np.asarray(tr["robots"][r]["xy"]) - tgt)) > SHAPE_M + 0.3 or
                      float(tr["robots"][r]["xy"][0]) > los - ONSIDE_M + 0.08 or
                      (r == roles.get("C") and float(np.hypot(*(self._xy(tr, r) - spot_c))) > SNAP_REACH_M)
                      for r, (tgt, _) in f.items() if self._ok(tr, r))
            stale = (k - self.set_k) * CONTROL_DT > SET_LEAD_S + self.lv["set_s"] + 2.0   # standing drifts: re-align
            if far or ref["state"] != "ready" or stale:
                self.set_k = None
                self.realign_k = k
        elif ref["state"] == "ready" and aligned and pc <= at + SET_LEAD_S and \
                (k - getattr(self, "realign_k", -10 ** 9)) * CONTROL_DT > 1.0:
            self.set_k = k
        clear = self._opp_points(tr)
        freeze = ref["state"] == "ready" and self.set_k is None and pc < FREEZE_PC_S and \
            self._legal(tr, ref, roles, f, los, y0, shape=False)[0]     # the clock runs out: stop where legal
        for r, (tgt, face) in f.items():
            me = tr["robots"].get(r)
            if me is None or me.get("injured") or me.get("fallen"):
                continue
            if freeze:
                out[r] = {"type": "stand"}
            elif self.set_k is not None:
                out[r] = {"type": "stand"}
                if r == roles.get("C"):                    # the centre drifting out of its window: slow steps back
                    spot_b = np.asarray(ref.get("ball_spot") or (los, y0), float)    # in (far below the false
                    cxy = np.asarray(me["xy"], float)                               # start's 0.3 m/s)
                    if cxy[0] > tgt[0] + 0.08 or float(np.hypot(*(cxy - spot_b))) > SNAP_REACH_M - 0.08:
                        out[r] = walk_cmd(me, tgt, 0.0, 0.12, (), stop_m=0.04, face_always=True)
            else:
                tgt = self._around(me, tgt, los, y0, s0, tr)
                near_spot = float(np.hypot(*(np.asarray(me["xy"]) - tgt))) < 1.2
                mates = tuple(x for x in self._mine_all() if x != r) if near_spot else ()
                isc = r == roles.get("C")
                hold = isc or float(np.hypot(*(np.asarray(me["xy"]) - tgt))) < 0.6
                cl = [o for o in clear if not hold or np.hypot(*(o - np.asarray(me["xy"]))) < HOLD_CLEAR_M]
                out[r] = self._go(tr, r, tgt, face, avoid=True, vmax=self.lv["set_v"],
                                  stop_m=0.1 if isc else FORM_STOP_M, gentle=True, skip=mates, clear=cl)
                # (near its spot the teammates are skipped: the formation's own spacing, 0.6-0.8 m, holds)
        kind = self.play["kind"]
        q = roles.get("Q") or roles.get("C")
        # declarations
        if ref.get("try_options"):                       # the try's choice (1: the kick, good; 2: a play from the 2)
            pts = 1 if kind == "try_kick" else 2
            if q is not None:
                out[q] = dict(out.get(q, {"type": "stand"}), **{"try": pts})
            if kind == "try_kick":
                return out
        if kind in ("punt", "field_goal"):
            if ref["state"] != "ready":
                return out
            opts = ref.get("kick_options")
            if q is not None and (opts is None or kind in opts):
                out[q] = dict(out.get(q, {"type": "stand"}), kick=kind)
                return out
            self.play = dict(self.play, kind="run", concept="dive", run_side=self.play["side"])   # not allowed: play
        if "C" not in roles or "Q" not in roles:
            return out
        c, q = roles["C"], roles["Q"]
        spot = np.asarray(ref.get("ball_spot") or (los, y0), float)
        qxy = self._xy(tr, q)
        near = (np.hypot(*(self._xy(tr, c) - spot)) < SNAP_REACH_M and qxy[0] < los - 0.2 and
                np.hypot(*(qxy - spot)) < 1.9
                and self._ok(tr, q) and self._ok(tr, c))
        onside = all(float(o["xy"][0]) < los - 0.25 for r, o in tr["robots"].items()   # every robot not off the
                     if r[0] == self.team and not o.get("injured"))                  # field, fallen too (the rule)
        still = self.set_k is not None and (k - self.set_k) * CONTROL_DT >= self.lv["set_s"] and \
            all(self._still(r, k) for r in roles.values() if self._ok(tr, r))
        self.dbg = dict(k=k, pc=pc, set_k=self.set_k, aligned=aligned, off=off, near=near, onside=onside, still=still,
                        unstill=[r for r in roles.values() if self._ok(tr, r) and not self._still(r, k)])
        if ref["state"] == "ready" and near and onside and still and (pc <= at or pc < 3.0):
            out[c] = {"type": "snap", "to": int(q[1:])}
            self.pending = (self.play["kind"], los)
        elif ref["state"] == "ready" and near and onside and pc < 3.0 and \
                self._legal(tr, ref, roles, f, los, y0, shape=False)[0] and \
                all(self._still(r, k, span_s=1.05) for r in roles.values() if self._ok(tr, r)):
            out[c] = {"type": "snap", "to": int(q[1:])}     # the clock is out: legal and still is enough
            self.pending = (self.play["kind"], los)
        return out

    def _around(self, me, tgt, los, y0, s0, tr=None):
        """a waypoint back for a robot of ours beyond the line that has a spot behind it: between the lines straight
        back (through its own line: teammates only); among the defence back diagonally toward the side with fewer
        opponents near (walking facing its way, so that its camera sees them)"""
        p = np.asarray(me["xy"], float)
        if los - 0.55 < p[0] <= los + 0.05 and abs(p[1] - tgt[1]) > 0.8:
            return np.array([los - 1.3, float(p[1])])  # in the strip along the line and beside its spot: back first
        if p[0] <= los + 0.05 or tgt[0] > los - 0.3:     # only a robot clearly beyond the line
            return tgt
        if p[0] < los + 0.6 or tr is None:
            return np.array([los - 1.0, float(p[1])])
        side = {1.0: 0.0, -1.0: 0.0}
        for _, o in self._opps(tr):
            d = np.asarray(o["xy"], float) - p
            if -3.0 < d[0] < 1.0 and abs(d[1]) < 3.0:
                side[1.0 if d[1] > 0 else -1.0] += 1.0 / (0.5 + abs(d[1]))
        sy = 1.0 if side[1.0] < side[-1.0] else -1.0
        if abs(p[1] + sy * 1.5) > HALF_W - 0.5:
            sy = -sy
        return np.array([float(p[0]) - 1.2, self._clip_y(float(p[1]) + sy * 1.0, 0.4)])

    def _back_through(self, tr, p, los):
        """the defence's way back from the offence's side: straight back to LOS - 1.2, or diagonally toward the
        side with fewer of the offence's robots when one is near the straight way"""
        p = np.asarray(p, float)
        side, block = {1.0: 0.0, -1.0: 0.0}, False
        for _, o in self._opps(tr):
            d = np.asarray(o["xy"], float) - p
            if los - 1.6 - p[0] < d[0] < 0.4 and abs(d[1]) < 2.5:
                side[1.0 if d[1] > 0 else -1.0] += 1.0 / (0.4 + abs(d[1]))
                block = block or abs(d[1]) < 1.0
        if not block:
            return np.array([los - 1.2, float(p[1])])
        sy = 1.0 if side[1.0] < side[-1.0] else -1.0
        if abs(p[1] + sy * 1.2) > HALF_W - 0.5:
            sy = -sy
        return np.array([float(p[0]) - 1.0, self._clip_y(float(p[1]) + sy * 1.0, 0.4)])

    def _legal(self, tr, ref, roles, f, los, y0, shape=True):
        """the formation is ready for the set when the snap would be legal (the rules, not the drawing): the centre
        within the snap's reach of the ball, every trunk onside, LINE_MIN robots in the line's band, the quarterback
        in reach behind the line; and every robot within SHAPE_M of its spot (the play needs its shape)"""
        off = []
        spot = np.asarray(ref.get("ball_spot") or (los, y0), float)
        line = sum(1 for r in self._mine_all() if r in tr["robots"] and not tr["robots"][r].get("injured") and
                   los - 1.15 <= float(tr["robots"][r]["xy"][0]) <= los - 0.25)   # as the referee counts (down too)
        for r, (tgt, _) in f.items():
            me = tr["robots"].get(r)
            if me is None or me.get("injured") or me.get("fallen"):
                continue
            p = np.asarray(me["xy"], float)
            dd = float(np.hypot(*(p - tgt)))
            isc = r == roles.get("C")
            lim = ONSIDE_M - (0.05 if isc else 0.0)
            bad = (shape and dd > SHAPE_M) or float(p[0]) > los - lim
            if isc and float(np.hypot(*(p - spot))) > SNAP_REACH_M - 0.04:
                bad = True
            if r == roles.get("Q") and (float(p[0]) > los - 0.5 or float(np.hypot(*(p - spot))) > 1.9):
                bad = True
            if bad:
                off.append((r, round(dd, 2), round(float(p[0]) - los, 2)))
        n_on = sum(1 for r in self._mine_all() if r in tr["robots"] and not tr["robots"][r].get("injured"))
        if line < min(LINE_MIN, n_on):
            off.append(("line", line))
        if any(tr["robots"][r].get("fallen") and float(tr["robots"][r]["xy"][0]) > los - 0.25
               for r in self._mine_all() if r in tr["robots"] and not tr["robots"][r].get("injured")):
            off.append(("down beyond", 1))                 # a robot of ours down over the line: offside if we snap
        return not off, off

    def _lane(self, me, wp, tgt, los):
        """the formation's lanes: a robot whose spot is on the line and that is beside its lane walks back to the
        staging row (STAGE_DX), across behind the backs, then straight up (no sideways walk along a set line)"""
        if wp is not tgt or tgt[0] < los - 0.8:
            return wp
        p = np.asarray(me["xy"], float)
        if abs(p[1] - tgt[1]) <= 0.45:
            return tgt
        row = los + STAGE_DX
        if p[0] > row + 0.35:
            return np.array([row, float(p[1])])
        return np.array([row, float(tgt[1])])

    def _track(self, k, tr):
        """own trunk positions at each decision (the stillness test before the snap); one entry per step (the practice
        player decides at every call on the rounded step)"""
        if self.hist and self.hist[-1][0] == k:
            self.hist.pop()
        self.hist.append((k, {r: self._xy(tr, r).copy() for r in self._mine_all() if r in tr["robots"]}))

    def _still(self, r, k, win_s=0.3, span_s=1.1, v=0.26):
        """robot r's trunk moved slower than v over every win_s window of the last span_s (as the false-start rule
        measures it: 0.3 m/s over 0.24 s windows in the last 1 s)"""
        h = [(kk, p[r]) for kk, p in self.hist if r in p and (k - kk) * CONTROL_DT <= span_s + 1e-9]
        if not h or (k - h[0][0]) * CONTROL_DT < span_s - 0.15:
            return False
        for i in range(len(h)):
            for j in range(i + 1, len(h)):
                dt = (h[j][0] - h[i][0]) * CONTROL_DT
                if dt >= win_s - 1e-9:
                    if float(np.hypot(*(h[j][1] - h[i][1]))) > v * dt:
                        return False
                    break
        return True

    def _opp_points(self, tr):
        """the opponents' trunks (kept clear of before the snap: a touch is encroachment / a false start)"""
        return [np.asarray(o["xy"], float) for _, o in self._opps(tr)]

    def _score_last(self, ref):
        """L3: the yards the last snapped call gained (run or pass), for the call mix"""
        pend = getattr(self, "pending", None)
        if pend is None or self.level < 3:
            self.pending = None
            return
        kind, x0 = pend
        self.pending = None
        if kind not in ("run", "pass"):
            return
        if ref["possession"] == "us" and ref.get("try_points") is None and not ref.get("try_options"):
            gain = float(ref["scrimmage_x"]) - x0
        elif ref["possession"] == "us":
            gain = 4.0
        else:
            gain = -2.0
        n, y = self.tally.get(kind, (0, 0.0))
        self.tally[kind] = (n + 1, y + float(np.clip(gain, -3.0, 6.0)))

    # ---------------------------------------------------------------- the defence before the snap
    def _strength(self, tr, ref, y0):
        """+1 / -1: the side (in our frame) with more of the offence's robots off the ball"""
        ys = [float(o["xy"][1]) - y0 for _, o in self._opps(tr)]
        s = sum(np.sign(y) * min(abs(y), 4.0) for y in ys if abs(y) > 0.4)
        return 1.0 if s >= 0 else -1.0

    def _def_spots(self, tr, ref):
        los = float(ref["scrimmage_x"])
        y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
        if self.lv["d_align"] == "fixed":
            ss = 1.0
            spots = {"N": (los - 0.85, y0), "DS": (los - 0.85, y0 + 1.3), "DW": (los - 0.85, y0 - 1.3),
                     "LS": (los - 2.0, y0 + 1.0), "LW": (los - 2.0, y0 - 1.0), "CS": (los - 1.5, y0 + 3.0),
                     "CW": (los - 1.5, y0 - 3.0), "S": (los - 3.4, y0)}
        else:
            ss = self._strength(tr, ref, y0)
            spots = {"N": (los - 0.85, y0), "DS": (los - 0.85, y0 + 1.25 * ss), "DW": (los - 0.85, y0 - 1.25 * ss),
                     "LS": (los - 1.9, y0 + 1.1 * ss), "LW": (los - 1.9, y0 - 0.9 * ss),
                     "CS": (los - 1.3, y0 + 3.0 * ss), "CW": (los - 1.3, y0 - 3.0 * ss),
                     "S": (los - 3.2, y0 + 0.6 * ss)}
            # the corners over the widest receivers of each side
            opp = sorted(self._opps(tr), key=lambda ro: float(ro[1]["xy"][1]))
            if opp:
                lo, hi = float(opp[0][1]["xy"][1]), float(opp[-1][1]["xy"][1])
                ys, yw = (hi, lo) if ss > 0 else (lo, hi)
                if abs(ys - y0) > 2.0:
                    spots["CS"] = (los - 1.1, ys)
                if abs(yw - y0) > 2.0:
                    spots["CW"] = (los - 1.1, yw)
        return {k: (min(v[0], los - 0.65), self._clip_y(v[1], 0.3)) for k, v in spots.items()}, ss

    def _def_align(self, tr, ref):
        spots, _ = self._def_spots(tr, ref)
        sp = [spots[r] for r in DEF_ROLES]
        inj = frozenset(r for r in self._mine_all() if tr["robots"].get(r, {}).get("injured") or r not in tr["robots"])
        k = int(tr.get("k") or 0)
        if self.droles_key != (self.down_key, inj):      # once per down (targets that jump make robots wander) ...
            self.droles = self._assign_roles(tr, sp, DEF_ROLES, None)
            self.droles_key = (self.down_key, inj)
            self.droles_k = k
        elif k - getattr(self, "droles_k", k) > 150:     # ... and every 3 s if the offence's shape moved the spots
            new = self._assign_roles(tr, sp, DEF_ROLES, None)     # so much that a new assignment is a quarter cheaper
            self.droles_k = k

            def cost(order):
                return sum(float(np.hypot(*(self._xy(tr, r) - np.asarray(x)))) ** 2
                           for r, x in zip(order, sp) if self._ok(tr, r))
            if cost(new) < 0.75 * cost(self.droles):
                self.droles = new
        roles = self.role(tr, defence=True)
        out = {}
        los = float(ref["scrimmage_x"])
        clear = self._opp_points(tr)
        for ro, r in roles.items():
            if not self._ok(tr, r):
                continue
            tgt = np.asarray(spots[ro], float)
            me = self._xy(tr, r)
            if los - 1.1 < me[0] <= los - 0.45 and abs(float(me[1]) - float(tgt[1])) > 1.0:
                tgt = np.array([los - 1.7, float(me[1])])  # near the line and beside its spot: back first, then across
            if me[0] > los - 0.45:                         # on the offence's side: back to ours, straight or
                out[r] = self._go(tr, r, self._back_through(tr, me, los), avoid=True, vmax=1.6, clear=clear)
                continue                                   # diagonally past the offence's robots
            out[r] = self._go(tr, r, tgt, face=0.0, avoid=True, vmax=self.lv["set_v"], stop_m=0.2, clear=clear,
                              gentle=True)
        return out

    # ---------------------------------------------------------------- in play
    def _in_play(self, k, tr, ref):
        h = tr.get("holder")
        if h is not None and h not in tr["robots"]:
            h = None                                       # a holder we do not track (camera): unknown
        bs = self._ball_state(tr)
        offence = ref["possession"] == "us"
        if h is None and bs == "held":                     # held by an opponent our cameras do not see
            b = tr.get("ball")
            mine = [r for r in self._mine_all() if self._ok(tr, r)]
            if b is None:
                return {r: {"type": "stand"} for r in mine}
            return {r: self._go(tr, r, np.asarray(b[:2], float), vmax=self.lv["chase_v"]) for r in mine}
        if bs == "loose" or (h is None and bs != "air"):
            return self._loose(tr, ref)
        if h is None:                                      # a pass in the air
            return self._air_off(tr, ref) if offence else self._air_def(tr, ref)
        if h[0] == self.team:
            qx = float(tr["robots"][h]["xy"][0])
            if offence and not self.handed and not self.thrown and h == self.role(tr).get("Q") and \
                    self.play["kind"] in ("run", "pass") and \
                    qx < ref["scrimmage_x"] + (0.1 if self.play["kind"] == "run" else -QB_PASS_M):
                if self.play["kind"] == "run":
                    return self._run_play(tr, ref)
                if self.lv.get("p4") and self.play.get("concept") == "quick":
                    return self._pass4(tr, ref)
                return self._pass_play(tr, ref)
            return self._carry(tr, ref, h, offence)
        # the other team has the ball
        if not offence:
            if self.their_qb is None:
                self.their_qb = h                          # the snap's receiver
            if h == self.their_qb and not self.thrown and float(tr["robots"][h]["xy"][0]) > ref["scrimmage_x"] - 0.1:
                return self._pass_rush(tr, ref, h)
            self.thrown = True                             # a hand-off (or the passer over the line): a run
        return self._pursuit(tr, ref, h)

    # ---------------------------------------------------------------- the offence: runs
    def _run_side(self, tr, ref):
        """the run's side: the call's, or (run_away) the side with fewer defenders in the box"""
        s = self.play.get("run_side", self.play["side"])
        if self.lv["run_away"] and self.play["concept"] in ("dive", "power", "sweep"):
            los = float(ref["scrimmage_x"])
            y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
            cnt = {1.0: 0.0, -1.0: 0.0}
            for _, o in self._opps(tr, up=True):
                p = o["xy"]
                if los - 0.5 < p[0] < los + 3.0 and abs(p[1] - y0) < 4.0 and abs(p[1] - y0) > 0.3:
                    cnt[1.0 if p[1] > y0 else -1.0] += 1.0
            if cnt[-s] + 1.0 < cnt[s]:
                s = -s
        return s

    def _run_play(self, tr, ref):
        """before the hand-off: the quarterback to the mesh point, the back to it, the line blocking"""
        out = {}
        roles = self.role(tr)
        los = float(ref["scrimmage_x"])
        y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
        q = roles["Q"]
        if "run_s" not in self.play:
            self.play["run_s"] = self._run_side(tr, ref)
        rs = self.play["run_s"]
        run = self.play["concept"]
        rb = roles.get("RB")
        qp = self._xy(tr, q)
        if run == "sneak" or rb is None or not self._ok(tr, rb):
            out[q] = self._run_lane(tr, ref, q, roles, (los + 1.5, y0 + RUN_HOLE["sneak"] * rs))
            out.update(self._run_blocks(tr, ref, roles, q, (los + 0.8, y0 + 0.3 * rs)))
            return out
        rp = self._xy(tr, rb)
        mesh = np.array([los - 1.45, y0 + 0.35 * rs])
        if run == "draw":
            mesh = np.array([los - 1.8, y0])
        out[q] = self._go(tr, q, mesh + np.array([0.0, -0.3 * rs]), avoid=False, vmax=0.8)
        tgt = mesh if run != "sweep" else np.array([los - 1.6, y0 + 1.0 * rs])
        out[rb] = self._go(tr, rb, tgt, avoid=False, vmax=0.9)
        wait = 0.8 if run == "draw" else 0.0
        if np.hypot(*(qp - rp)) < HANDOFF_M and qp[0] < los - 0.25 and rp[0] < los - 0.25 and self.t >= wait:
            out[q] = {"type": "handoff", "to": int(rb[1:])}
            self.handed = True
        hole = (los + 0.6, self._clip_y(y0 + RUN_HOLE[run] * rs, 0.8))
        out.update(self._run_blocks(tr, ref, roles, rb, hole, skip=(q, rb)))
        if run == "draw":                                  # the draw: the line shows pass for its first second
            for ro in LINE:
                r = roles.get(ro)
                if r in out and self.t < 0.8:
                    out[r] = {"type": "block", "v": [0.0, 0.0, 0.0]}
        return out

    def _path(self, tr, ref, carrier, hole):
        """the run's path: the carrier, the hole, 3 m beyond it"""
        p0 = self._xy(tr, carrier)
        h = np.asarray(hole, float)
        if p0[0] > h[0] - 0.2:
            h = p0 + np.array([1.0, 0.0])
        return [p0, h, h + np.array([3.0, 0.0])]

    @staticmethod
    def _near_on_path(path, p):
        best, bd = path[0], 1e9
        for a, b in zip(path[:-1], path[1:]):
            ab = b - a
            t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0))
            c = a + t * ab
            d = float(np.hypot(*(p - c)))
            if d < bd:
                best, bd = c, d
        return best, bd

    def _run_blocks(self, tr, ref, roles, carrier, hole, skip=()):
        """the blockers' commands: wall (L1: the line steps up and stands), man (L2: each blocker between the nearest
        defender and the carrier), path (L3: the defenders that threaten the run's path, by threat, each walled off
        from the path; the receivers block the defenders downfield)"""
        out = {}
        los = float(ref["scrimmage_x"])
        blockers = [r for ro, r in roles.items() if r not in skip and ro != "Q" and self._ok(tr, r)]
        mode = self.lv["block"]
        if mode == "wall":
            for r in blockers:
                me = self._xy(tr, r)
                tgt = (los + 0.3, float(me[1]))
                out[r] = walk_cmd(tr["robots"][r], tgt, 0.0, 0.6, (), stop_m=0.2, kind="block",
                                  downed=self._downed(tr, r))
            return out
        defs = [r for r, o in self._opps(tr, up=True)]
        if not defs or not blockers:
            return out
        cp = self._xy(tr, carrier)
        path = self._path(tr, ref, carrier, hole)
        if mode == "man":
            refresh = self.t - getattr(self, "assign_t", -9.0) > 1.0
            if refresh or not self.assign:
                a = match([self._xy(tr, r) for r in blockers], [self._xy(tr, d) for d in defs])
                self.assign = {blockers[i]: defs[j] for i, j in a.items()}
                self.assign_t = self.t
            for r in blockers:
                d = self.assign.get(r)
                if d is None or d not in tr["robots"] or not self._ok(tr, d):
                    out[r] = self._go(tr, r, (float(cp[0]) + 1.5, float(self._xy(tr, r)[1])), avoid=True, vmax=1.0)
                    continue
                out[r] = self._block_on(tr, r, d, cp)
            return out
        # path: threat = how soon a defender can reach the path ahead of the carrier
        threat = []
        for d in defs:
            dp = self._xy(tr, d)
            c, dd = self._near_on_path(path, dp)
            ahead = float(c[0] - cp[0])
            if ahead < -1.0 or dd > 5.0:
                continue
            threat.append((dd + 0.3 * max(0.0, ahead), d, c))
        threat.sort()
        threat = threat[:len(blockers)]
        refresh = self.t - getattr(self, "assign_t", -9.0) > 0.8
        if refresh or not self.assign:
            if threat:
                bpts = [self._xy(tr, r) for r in blockers]
                tpts = [self._xy(tr, d) + BLOCK_GAP * _unit(c - self._xy(tr, d)) for _, d, c in threat]
                a = match(bpts, tpts)
                self.assign = {blockers[i]: threat[j][1] for i, j in a.items()}
            self.assign_t = self.t
        for r in blockers:
            d = self.assign.get(r)
            if d is None or d not in tr["robots"] or not self._ok(tr, d):
                # nobody to block: lead the carrier (WR / TE: the next defender downfield)
                tgt = (float(cp[0]) + 1.6, float(np.clip(self._xy(tr, r)[1], cp[1] - 1.5, cp[1] + 1.5)))
                out[r] = self._go(tr, r, tgt, avoid=True, vmax=1.2)
                continue
            c, _ = self._near_on_path(path, self._xy(tr, d))
            out[r] = self._block_on(tr, r, d, c)
        return out

    def _block_on(self, tr, r, d, protect):
        """blocker r walls defender d off the point `protect` (the carrier, the path, the quarterback): to the point
        BLOCK_GAP from d toward it, facing d; in place it mirrors d slowly (no charge: a charger falls)"""
        me = self._xy(tr, r)
        dp = self._xy(tr, d) + 0.25 * self._v(tr, d)
        u = _unit(np.asarray(protect, float) - dp)
        if not u.any():
            u = np.array([-1.0, 0.0]) if dp[0] > me[0] else np.array([1.0, 0.0])
        spot = dp + BLOCK_GAP * u
        face = math.atan2(*(dp - me)[::-1])
        dist = float(np.hypot(*(spot - me)))
        if dist > 0.6:
            return self._go(tr, r, spot, face=face if dist < 1.2 else None, vmax=1.2, avoid=True, skip=(d,),
                            kind="walk" if dist > 1.2 else "block")
        return walk_cmd(tr["robots"][r], spot, face, BLOCK_V + 0.4 * dist, (), stop_m=0.08, face_always=True,
                        kind="block", downed=self._downed(tr, r))

    def _run_lane(self, tr, ref, r, roles, tgt):
        return self._go(tr, r, tgt, vmax=self.lv["vmax"], avoid=False)

    # ---------------------------------------------------------------- the offence: the carrier
    def _carry(self, tr, ref, h, offence):
        """our runner (after the hand-off, the catch, a scramble, a turnover): it runs, the others block for it"""
        out = {}
        out[h] = self._evade(tr, ref, h)
        hp = self._xy(tr, h)
        if self.lv["block"] == "wall" or not offence:
            for i, r in enumerate([r for r in self._mine_all() if r != h and self._ok(tr, r)]):
                side = 1.0 if i % 2 == 0 else -1.0
                tgt = (hp[0] + 1.0 + 0.4 * (i // 2), self._clip_y(hp[1] + side * (1.4 + 0.5 * (i // 2)), 0.5))
                out[r] = self._go(tr, r, tgt, avoid=True, vmax=1.2)
            return out
        hole = (float(hp[0]) + 1.5, float(hp[1]))
        if self.play and self.play.get("kind") == "run" and "run_s" in self.play and self.t < 2.5:
            los = float(ref["scrimmage_x"])
            y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
            hole = (los + 0.6, self._clip_y(y0 + RUN_HOLE.get(self.play["concept"], 0.4) * self.play["run_s"], 0.8))
        out.update(self._run_blocks(tr, ref, {ro: r for ro, r in self.role(tr).items() if r != h}, h, hole,
                                    skip=(h,)))
        q = self.role(tr).get("Q")
        if q in out and q != h and self.t < 1.0:          # the quarterback stays out of the way after the hand-off
            out[q] = {"type": "stand"}
        return out

    def _evade(self, tr, ref, r):
        """a runner's command: toward the goal; L1 straight on; L2 around the nearest defender; L3 the direction
        with the most room, the defenders screened by its blockers counting less, the side lines avoided"""
        me = self._xy(tr, r)
        vm = self.lv["vmax"]
        if not self.lv["cut"] and not self.lv["evade"] and self.level == 1:
            return self._go(tr, r, (me[0] + 2.0, self._clip_y(me[1], 0.6)), vmax=vm, avoid=False)
        opp = [(np.asarray(o["xy"], float), np.asarray(o.get("v", (0.0, 0.0)), float))
               for _, o in self._opps(tr, up=True)]
        mates = [self._xy(tr, x) for x in self._mine_all() if x != r and self._ok(tr, x)]
        best, best_s, best_a = (me[0] + 2.0, me[1]), -1e9, 0.0
        span = 1.3 if self.lv["cut"] else 0.7
        prev = self.cut_a.get(r)
        for a in np.linspace(-span, span, 15):
            d = np.array([math.cos(a), math.sin(a)])
            p = me + 1.5 * d
            if abs(p[1]) > HALF_W - 0.5:
                continue
            room = 9.0
            for o, v in opp:
                q = o + 0.6 * v
                dd = float(np.hypot(*(p - q)))
                if self.lv["cut"]:                         # a defender behind a blocker (between it and p) counts less
                    for m in mates:
                        if np.hypot(*(m - q)) < 0.8 and np.hypot(*(m - p)) < dd:
                            dd += 0.6
                            break
                room = min(room, dd)
            sc = 1.2 * d[0] + min(room, 2.5)
            if prev is not None and abs(a - prev) < 0.3:   # keep the cut: a runner that changes its mind every
                sc += CUT_KEEP                             # 0.1 s zig-zags and falls
            if sc > best_s:
                best, best_s, best_a = (float(p[0]), float(p[1])), sc, float(a)
        self.cut_a[r] = best_a
        cmd = self._go(tr, r, best, vmax=min(vm, RUN_V), avoid=False)
        o, od = self._nearest_opp(tr, me)
        if self.lv["cut"] and o is not None and od < 1.0 and cmd.get("type") == "walk":
            rel = self._xy(tr, o) - me                     # the free arm toward the near defender
            yaw = float(tr["robots"][r]["yaw"])
            lat = -math.sin(yaw) * rel[0] + math.cos(yaw) * rel[1]
            cmd = dict(cmd, stiff_arm="left" if lat > 0 else "right")
        return cmd

    # ---------------------------------------------------------------- the offence: passes
    def _route_target(self, ref, ro, t):
        los = float(ref["scrimmage_x"])
        y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
        s = self.play["side"]
        name = PLAYS[self.play["concept"]].get(ro)
        if name is None:
            return None, False
        wps, settle = ROUTES[name]
        i = min(int(t / 0.8), len(wps) - 1)
        dx, dy = wps[i]
        return (los + dx, self._clip_y(y0 + dy * s)), t >= settle and i == len(wps) - 1

    def _pass_play(self, tr, ref):
        out = {}
        roles = self.role(tr)
        los = float(ref["scrimmage_x"])
        y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
        q = roles["Q"]
        qxy = self._xy(tr, q)
        t = self.t
        concept = self.play["concept"]
        pl = PLAYS[concept]
        s = self.play["side"]
        if pl.get("fake") and t < 0.9:                     # play-action: the fake to the back
            rb = roles.get("RB")
            mesh = np.array([los - 1.45, y0 + 0.35 * s])
            if rb is not None:
                out[rb] = self._go(tr, rb, mesh + np.array([1.2, 0.0]), avoid=False, vmax=0.9)
            out[q] = self._go(tr, q, mesh + np.array([0.0, -0.3 * s]), avoid=False, vmax=0.6)
        # protection: the line (and a back that stays in) between the rushers and the quarterback
        prot = [roles[ro] for ro in LINE if ro in roles and ro not in ("TE", "SE") and self._ok(tr, roles[ro])]
        if pl.get("TE", "").endswith("block") and "TE" in roles:
            prot.append(roles["TE"])
        if pl.get("RB", "").endswith("block") and "RB" in roles:
            prot.append(roles["RB"])
        release = pl.get("release") and t > 1.0
        if release:                                        # the screen: the line releases to block downfield
            rb = roles.get("RB")
            tgt = self._xy(tr, rb) if rb else qxy
            out.update(self._run_blocks(tr, ref, {ro: r for ro, r in roles.items() if r in prot and ro != "RB"},
                                        rb or q, (float(tgt[0]) + 2.0, float(tgt[1])), skip=(q,)))
        else:
            out.update(self._protect(tr, ref, prot, q))
        settled = {}
        for ro, r in roles.items():
            if ro == "Q" or r in prot or ro in LINE and ro not in ("TE", "SE"):
                continue
            if pl.get("fake") and ro == "RB" and t < 0.9:
                continue
            tgt, st = self._route_target(ref, ro, t)
            if tgt is None:
                continue
            me = self._xy(tr, r)
            face = math.atan2(*(qxy - me)[::-1])
            st = st and float(np.hypot(*(me - np.asarray(tgt)))) < 0.5
            out[r] = self._go(tr, r, tgt, face=face if st else None, vmax=self.lv["vmax"], face_always=st)
            settled[ro] = st and abs(_wrap(face - float(tr["robots"][r]["yaw"]))) < 0.9
        # the quarterback
        _, press = self._nearest_opp(tr, qxy)
        qtgt = np.array([los - QB_DEPTH - 0.1, y0])
        if self.lv["sprint"] and concept in ("flood", "stick") and t > 0.4:
            qtgt = np.array([los - 1.0, self._clip_y(y0 + 1.3 * s, 1.0)])     # the sprint-out toward the routes
        if self.lv["evade"] and press < 1.5:
            o, _ = self._nearest_opp(tr, qxy)
            away = qxy - self._xy(tr, o)
            ay = away[1] if abs(away[1]) > 0.2 else (1.0 if qxy[1] <= y0 else -1.0)
            qtgt = qxy + 0.8 * np.array([-0.2, float(np.sign(ay))])
            qtgt[0] = min(qtgt[0], los - 0.5)
            qtgt[1] = self._clip_y(qtgt[1], 1.0)
        if not (pl.get("fake") and t < 0.9):
            out[q] = self._go(tr, q, qtgt, face=0.0, avoid=False, face_always=True, vmax=1.0)
        target = self._read(tr, t, roles, settled, pl.get("quick"), press)
        aim = None
        if target is not None:
            aim = self._lead(tr, q, roles[target])
            self.target = roles[target]
        elif self.lv["throw_away"]:
            if (press < 1.0 and t > 0.8) or t > 4.5:     # rather an incomplete pass than a sack
                aim = self._throw_away(tr, ref, qxy)
                self.target = None
                if aim is None and self.lv["evade"]:       # nowhere to throw it: run (a scramble)
                    self.handed = True
                    return {**out, q: self._evade(tr, ref, q)}
        elif t > 5.0 or (press < 0.9 and t > 1.2):
            ro = pl["reads"][0]
            if ro in roles:
                aim = self._lead(tr, q, roles[ro])
                self.target = roles[ro]
        if aim is not None:
            out[q] = {"type": "throw", "to": [round(float(aim[0]), 3), round(float(aim[1]), 3)], "speed": THROW_VMAX}
            self.thrown = True
        return out

    # ---------------------------------------------------------------- the offence: the quick passing game (level 4)
    @staticmethod
    def _arc(v, th, h0=RELEASE_Z):
        """the flight of a ball released at speed v, elevation th, from height h0 down to CATCH_Z: [(d, z, t)] every
        20 ms (the drag of /spec's ball)"""
        x, z, vx, vz, t, out = 0.0, float(h0), v * math.cos(th), v * math.sin(th), 0.0, []
        for i in range(400):
            sp = math.hypot(vx, vz)
            vx -= BALL_K * sp * vx * 0.005
            vz -= (9.81 + BALL_K * sp * vz) * 0.005
            x += vx * 0.005
            z += vz * 0.005
            t += 0.005
            if i % 4 == 3:
                out.append((x, z, t))
            if vz < 0 and z <= CATCH_Z:
                out.append((x, z, t))
                return out
        return out

    def _q4_reach(self):
        """the longest pass the quick game throws: REACH_FRAC of the arc's range at THROW_VMAX (42 degrees), as REACH_M
        (computed here again: a test may set THROW_VMAX)"""
        if getattr(self, "_reach4", None) is None or self._reach4[0] != THROW_VMAX:
            self._reach4 = (THROW_VMAX, REACH_FRAC * self._arc(THROW_VMAX, math.radians(42.0))[-1][0])
        return self._reach4[1]

    def _throw_arc(self, R):
        """the flight [(d, z, t)] of the skill throw at THROW_VMAX that comes down to CATCH_Z at R (the low arc, the
        world's own solution), None out of reach"""
        def rng(th):
            return self._arc(THROW_VMAX, th)[-1][0]
        lo, hi = math.radians(-10.0), math.radians(45.0)
        if rng(hi) < R:
            return None
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if rng(mid) < R else (lo, mid)
        return self._arc(THROW_VMAX, 0.5 * (lo + hi))

    def _lane_clear(self, tr, q, tgt, p0, p1, fl):
        """no robot (but the passer and the target) stands under the ball's path where it flies below LANE_Z"""
        u = p1 - p0
        R = float(np.hypot(*u))
        u = u / max(R, 1e-6)
        for r, o in tr["robots"].items():
            if r in (q, tgt) or o.get("injured") or o.get("fallen"):
                continue
            rel = np.asarray(o["xy"], float) - p0
            along = float(rel @ u)
            if along < 0.15 or along > R - 0.2:
                continue
            off = abs(float(rel[0] * u[1] - rel[1] * u[0]))
            if off >= LANE_R:
                continue
            z = next((zz for d, zz, _ in fl if d >= along), fl[-1][1])
            if z < LANE_Z:
                return False
        return True

    def _threat(self, tr, p0, c, tt):
        """the throw's margin at catch point c (m): the nearest defender's distance to c when the ball arrives (its
        place then: closing at Q4_DEF_V), counting only defenders in front of or beside the receiver along the
        throw (a defender behind the receiver cannot reach the ball first)"""
        u = c - p0
        R = float(np.hypot(*u))
        u = u / max(R, 1e-6)
        m = 9.0
        for _, o in self._opps(tr, up=True):
            op = np.asarray(o["xy"], float)
            d0 = float(np.hypot(*(op - c)))
            d1 = max(0.0, d0 - Q4_DEF_V * tt)
            if float((op - p0) @ u) > R + 0.35 and d0 > 0.45:
                continue                                    # behind the receiver
            m = min(m, d1)
        return m

    def _pass4(self, tr, ref):
        """the quick passing game: the line and the back protect, the quarterback holds its spot (stepping away from
        the nearest rusher), the receivers sit facing it (Q4_SIT; Q4_SLANT's crosses: none); the throw goes to the
        receiver with the most room at its catch point (the defenders in front of or beside it, at their closing
        speed: _threat) and a clear low lane (_lane_clear), the farthest downfield preferred; with nobody open under
        pressure or late the quarterback runs (no blind throw-away: those were intercepted)"""
        out = {}
        roles = self.role(tr)
        los = float(ref["scrimmage_x"])
        y0 = float((ref.get("ball_spot") or (los, 0.0))[1])
        q = roles["Q"]
        qxy = self._xy(tr, q)
        t = self.t
        s = self.play["side"]
        q_spot = np.array([los + Q4_SPOT[0], self._clip_y(y0 + Q4_SPOT[1] * s, 1.0)])
        prot = [roles[ro] for ro in ("C", "GS", "GW", "RB") if ro in roles and self._ok(tr, roles[ro])]
        out.update(self._protect(tr, ref, prot, q))
        recv = {}
        for ro in tuple(Q4_SLANT) + Q4_SIT:
            r = roles.get(ro)
            if r is None or not self._ok(tr, r):
                continue
            me = self._xy(tr, r)
            if ro in Q4_SLANT:                             # the cross: to its end point (a fixed point: the walking
                dx, dy = Q4_SLANT[ro]                      # skill drifts off a heading it is only told to keep)
                tgt = np.array([los + dx, self._clip_y(y0 + dy * s, 0.6)])
                out[r] = self._go(tr, r, tgt, vmax=1.3, stop_m=0.2, avoid=False)
            else:
                out[r] = self._go(tr, r, me, face=_q4_face(me, qxy), avoid=False, stop_m=0.3)
            recv[r] = ro
        _, press = self._nearest_opp(tr, qxy)
        qt = q_spot
        if self.lv["evade"] and press < 1.3:               # step away from the nearest rusher, never over the line
            o, _ = self._nearest_opp(tr, qxy)
            away = _unit(qxy - self._xy(tr, o))
            qt = qxy + 0.7 * away
            qt[0] = min(float(qt[0]), los - 0.6)
            qt[1] = self._clip_y(float(qt[1]), 1.0)
        out[q] = self._go(tr, q, qt, face=0.0, avoid=False, face_always=True, vmax=1.0)
        if t < 0.4:
            return out
        best = None
        need = 0.6 if t < 2.0 else 0.45 if t < 3.2 else 0.3
        if press < 1.0:
            need = min(need, 0.4)
        reach = self._q4_reach()
        for r, ro in recv.items():
            o = tr["robots"][r]
            yaw = float(o["yaw"])
            v = np.asarray(o.get("v", (0.0, 0.0)), float)
            p = self._xy(tr, r) + CRADLE_AHEAD * np.array([math.cos(yaw), math.sin(yaw)])
            fl = None
            for _ in range(2):                             # the lead: where the cradle is when the ball arrives
                fl = self._throw_arc(float(np.hypot(*(p - qxy))))
                if fl is None:
                    break
                p = self._xy(tr, r) + CRADLE_AHEAD * np.array([math.cos(yaw), math.sin(yaw)]) + \
                    v * (THROW_WINDUP_S + fl[-1][2])
            if fl is None or abs(float(p[1])) > HALF_W - 0.4:
                continue
            R = float(np.hypot(*(p - qxy)))
            if R > reach or float(p[0] - qxy[0]) < Q4_FORWARD_M or float(p[0]) < los - 1.1:
                continue
            if abs(_wrap(math.atan2(*(qxy - p)[::-1]) - yaw)) > 1.1:
                continue                                   # it could not catch it (CATCH_FACING 70 deg)
            fl = self._throw_arc(R)
            if fl is None or not self._lane_clear(tr, q, r, qxy, p, fl):
                continue
            tt = THROW_WINDUP_S + fl[-1][2]
            room = self._threat(tr, qxy, p, tt)
            if room < need:
                continue
            val = float(p[0]) - los + 0.5 * min(room, 2.0)
            if best is None or val > best[0]:
                best = (val, r, p)
        if best is not None:
            _, r, p = best
            self.target = r
            self.thrown = True
            out[q] = {"type": "throw", "to": [round(float(p[0]), 3), round(float(p[1]), 3)],
                      "speed": round(float(THROW_VMAX), 3)}
            return out
        if (press < 0.8 and t > 1.0) or t > 4.0:          # nobody open: the quarterback runs (no blind throw)
            self.handed = True
            out[q] = self._evade(tr, ref, q)
        return out

    def _protect(self, tr, ref, prot, q):
        """pass protection: each protector on the rusher it matches (between it and the quarterback, no deeper than
        the line); unmatched protectors stand in front of the quarterback"""
        out = {}
        los = float(ref["scrimmage_x"])
        qxy = self._xy(tr, q)
        prot = [r for r in prot if self._ok(tr, r)]
        if self.lv["block"] == "wall":
            for r in prot:
                out[r] = walk_cmd(tr["robots"][r], (los - 0.4, float(self._xy(tr, r)[1])), 0.0, 0.6, (), stop_m=0.2,
                                  kind="block", downed=self._downed(tr, r))
            return out
        rush = [(r, o) for r, o in self._opps(tr, up=True) if float(o["xy"][0]) < los + 2.5 and
                float(np.hypot(*(np.asarray(o["xy"]) - qxy))) < 4.0]
        rush.sort(key=lambda ro: float(np.hypot(*(np.asarray(ro[1]["xy"]) - qxy))))
        rush = [r for r, _ in rush[:len(prot)]]
        refresh = self.t - getattr(self, "assign_t", -9.0) > 0.6
        if refresh or not self.assign:
            a = match([self._xy(tr, r) for r in prot], [self._xy(tr, d) for d in rush])
            self.assign = {prot[i]: rush[j] for i, j in a.items()}
            self.assign_t = self.t
        for r in prot:
            d = self.assign.get(r)
            if d is None or d not in tr["robots"] or not self._ok(tr, d):
                tgt = (min(float(qxy[0]) + 0.8, los - 0.2), float(np.clip(self._xy(tr, r)[1], qxy[1] - 1.2,
                                                                          qxy[1] + 1.2)))
                out[r] = walk_cmd(tr["robots"][r], tgt, 0.0, 0.8, self._others(tr, r), stop_m=0.2, kind="block",
                                  downed=self._downed(tr, r))
                continue
            out[r] = self._block_on(tr, r, d, qxy)
        return out

    def _openness(self, tr, qxy, aim):
        dist = float(np.hypot(*(aim - qxy)))
        tt = THROW_WINDUP_S + dist / (0.85 * THROW_VMAX)
        room, lane = 9.0, True
        u = (aim - qxy) / max(dist, 1e-6)
        for _, o in self._opps(tr, up=True):
            p = np.asarray(o["xy"], float)
            room = min(room, float(np.hypot(*(p - aim))) - 1.2 * tt)
            along = float((p - qxy) @ u)
            if 0.6 < along < dist - 0.3:
                off = float(np.hypot(*(p - qxy - along * u)))
                if off < 0.55 + 0.6 * tt * along / dist:
                    lane = False
        return room, lane

    def _read(self, tr, t, roles, settled, quick, press=9.0):
        if t < (0.5 if quick else 0.8 if self.lv["reads"] > 1 else 1.0):
            return None
        q = roles["Q"]
        qxy = self._xy(tr, q)
        order = [ro for ro in PLAYS[self.play["concept"]]["reads"] if ro in roles][:max(1, self.lv["reads"])]
        need = 0.6 if t < 2.5 else 0.35 if t < 4.0 else 0.1
        if self.lv["reads"] > 1 and press < 1.4:          # the rush is near: the first one open enough, settled or not
            need = min(need, 0.25)
        for ro in order:
            if not settled.get(ro) and not (self.lv["reads"] > 1 and press < 1.4 and t > 0.8):
                if self.lv["reads"] == 1:
                    return None
                continue
            aim = self._lead(tr, q, roles[ro])
            if float(np.hypot(*(aim - qxy))) > getattr(self, "REACH_M", REACH_M) or float(aim[0] - qxy[0]) < FORWARD_M:
                continue                                   # out of reach, or not clearly forward (a backward pass
            room, lane = self._openness(tr, qxy, aim)      # not caught is a live loose ball)
            if self.lv["reads"] > 1 and not lane:
                continue
            if room >= need or (self.lv["reads"] == 1 and t > 2.5):
                return ro
        return None

    def _throw_away(self, tr, ref, qxy):
        best, bs = None, -1e9
        for ang in np.linspace(-1.3, 1.3, 11):
            p = qxy + 2.4 * np.array([math.cos(ang), math.sin(ang)])
            if p[0] < float(ref["scrimmage_x"]) + 0.2 or abs(p[1]) > HALF_W:
                continue
            sc = min([float(np.hypot(*(np.asarray(o["xy"], float) - p))) for o in tr["robots"].values()
                      if not o.get("injured")] or [9.0])
            if sc > bs:
                best, bs = p, sc
        return best

    def _lead(self, tr, q, r):
        o = tr["robots"][r]
        p = np.asarray(o["xy"], float)
        yaw = float(o["yaw"])
        aim = p + CRADLE_AHEAD * np.array([math.cos(yaw), math.sin(yaw)])
        if self.lv["lead"]:
            v = np.asarray(o.get("v", (0.0, 0.0)), float)
            dist = float(np.hypot(*(aim - self._xy(tr, q))))
            aim = aim + v * (THROW_WINDUP_S + dist / (0.85 * THROW_VMAX))
        aim[1] = float(np.clip(aim[1], -HALF_W + 0.3, HALF_W - 0.3))
        return aim

    def _catch_spot(self, tr, land):
        land = np.asarray(land, float)
        b = tr.get("ball")
        if b is None:
            return land
        u = land - np.asarray(b[:2], float)
        n = float(np.hypot(*u))
        return land + CRADLE_AHEAD * u / n if n > 1e-6 else land

    def _landing(self, tr):
        if tr.get("ball") is None:
            return None
        z, vz = float(tr.get("ball_z") or 0.0), float(tr.get("ball_vz") or 0.0)
        disc = vz * vz + 2 * 9.81 * (z - CATCH_Z)
        tt = 0.2 if disc < 0 else max(0.0, (vz + math.sqrt(disc)) / 9.81)
        p = np.asarray(tr["ball"][:2], float) + np.asarray(tr["ball_v"][:2], float) * tt
        return (float(p[0]), float(p[1]))

    def _air_off(self, tr, ref):
        """a pass in the air (ours): the target (and the nearest eligible) to where it comes down; the rest hold"""
        out = {}
        self.thrown = True
        land = self._landing(tr)
        if land is None:
            return out
        roles = self.role(tr)
        recv = [r for ro, r in roles.items() if ro in ELIGIBLE and ro != "Q" and self._ok(tr, r)]
        near = sorted(recv, key=lambda r: float(np.hypot(*(self._xy(tr, r) - land))))
        go = set(near[:1]) | ({self.target} if self.target in recv else set())
        for ro, r in roles.items():
            if not self._ok(tr, r):
                continue
            if r in go:
                spot = self._catch_spot(tr, land)
                me = tr["robots"][r]
                cradle = self._xy(tr, r) + CRADLE_AHEAD * np.array([math.cos(me["yaw"]), math.sin(me["yaw"])])
                if self.level >= 2 and float(np.hypot(*(cradle - np.asarray(land)))) < 0.45:
                    out[r] = {"type": "stand"}
                else:
                    out[r] = self._go(tr, r, spot, face=self._face_ball(tr, r), avoid=False, face_always=True)
            elif ro in LINE and ro not in ("TE", "SE"):
                out[r] = {"type": "block", "v": [0.0, 0.0, 0.0]}
            else:
                out[r] = self._go(tr, r, land, vmax=1.0, avoid=True)
        return out

    # ---------------------------------------------------------------- the defence
    def _pass_rush(self, tr, ref, qb):
        """their quarterback holds the ball behind its line: the line (and the blitzers) rush it, the rest cover"""
        out = {}
        roles = self.role(tr, defence=True)
        los = float(ref["scrimmage_x"])
        qp = self._xy(tr, qb)
        rushers = [roles[ro] for ro in DLINE if ro in roles]
        if self.play and self.play.get("blitz") and "LS" in roles:
            rushers.append(roles["LS"])
        rushers = [r for r in rushers if self._ok(tr, r)]
        for r in rushers:
            out[r] = self._attack(tr, r, qb, rush=True)
        cover = [r for ro, r in roles.items() if r not in rushers and self._ok(tr, r)]
        recv = [r for r, o in self._opps(tr) if r != qb and float(o["xy"][0]) > los - 6.0]
        # a run seen: their back with the ball (a hand-off) is handled by _pursuit; here the coverage
        mode = self.lv["cover"]
        if mode == "soft":
            n = len(cover)
            for i, r in enumerate(cover):
                tgt = (los - 1.6 - 0.5 * (i % 2), self._clip_y(qp[1] + (i - (n - 1) / 2) * 1.6, 0.4))
                out[r] = self._go(tr, r, tgt, face=self._face_to(tr, r, qp))
            return out
        if self.assign_k != self.k0 or not self.assign:
            elig = [r for r in recv if r in tr["robots"]]
            elig.sort(key=lambda x: -abs(float(tr["robots"][x]["xy"][1]) - qp[1]))
            free = None
            if self.lv["alley"] and "S" in roles and roles["S"] in cover and len(cover) > len(elig):
                free = roles["S"]
            cv = [r for r in cover if r != free]
            a = match([self._xy(tr, r) for r in cv], [self._xy(tr, x) for x in elig])
            self.assign = {cv[i]: elig[j] for i, j in a.items()}
            self.assign_k = self.k0
        for r in cover:
            o_r = self.assign.get(r)
            if o_r is None or o_r not in tr["robots"] or tr["robots"][o_r].get("injured"):
                tgt = (los - 2.6, float(np.clip(qp[1], -2.0, 2.0)))       # the free one: deep in the middle
                out[r] = self._go(tr, r, tgt, face=self._face_to(tr, r, qp))
                continue
            o = tr["robots"][o_r]
            p = np.asarray(o["xy"], float) + 0.4 * np.asarray(o.get("v", (0.0, 0.0)), float)
            u = _unit(qp - p)
            tgt = p + (0.9 if self.level >= 3 else 0.7) * u if self.level >= 3 else p + np.array([-0.7, 0.0])
            out[r] = self._go(tr, r, (min(float(tgt[0]), los + 4.0), float(tgt[1])), face=self._face_to(tr, r, qp))
        return out

    def _attack(self, tr, r, h, rush=False):
        """robot r goes for the ball carrier h: pursuit (direct or on the interception angle) and the tackle near"""
        me = self._xy(tr, r)
        hp = self._xy(tr, h)
        hv = self._v(tr, h)
        dist = float(np.hypot(*(hp - me)))
        if dist <= self.lv["tackle_r"]:
            return {"type": "tackle", "to": [round(float(hp[0]), 3), round(float(hp[1]), 3)],
                    "tv": [round(float(hv[0]), 3), round(float(hv[1]), 3)]}
        if self.lv["pursue"] == "angle":
            sp = max(self.lv["chase_v"] * 0.85, 0.8)
            tt = 0.0
            for _ in range(3):
                tt = min(2.0, float(np.hypot(*(hp + hv * tt - me))) / sp)
            tgt = hp + hv * tt
        else:
            tgt = hp
        skip = (h,)
        return walk_cmd(tr["robots"][r], tgt, None, self.lv["chase_v"], self._others(tr, r, skip),
                        steer=self.lv["avoid"], others_v=self._others_v(tr, r, skip), downed=self._downed(tr, r)) \
            if self.lv["avoid"] else walk_cmd(tr["robots"][r], tgt, None, self.lv["chase_v"], (),
                                              downed=self._downed(tr, r))

    def _pursuit(self, tr, ref, h):
        """their runner (or our returner's chasers when they have the ball): the nearest (max_tacklers) attack it;
        L3: the edge defenders keep outside of it (contain), the safety fills in front of it, the others take the
        lanes toward our goal; L1: everybody chases it (once it is over the line: late)"""
        out = {}
        if h not in tr["robots"]:
            return out
        mine = [r for r in self._mine_all() if self._ok(tr, r)]
        hp = self._xy(tr, h)
        hv = self._v(tr, h)
        los = float(ref["scrimmage_x"])
        if self.lv["d_late"] and ref["possession"] != "us" and float(hp[0]) > los + 0.3 and self.t < 1.5:
            for r in mine:                               # L1 reads late: it holds until the runner shows
                out[r] = {"type": "stand"}
            return out
        order = sorted(mine, key=lambda r: float(np.hypot(*(self._xy(tr, r) - hp))))
        nt = self.lv["max_tacklers"]
        attackers = order[:nt]
        for r in attackers:
            out[r] = self._attack(tr, r, h)
        rest = order[nt:]
        if not rest:
            return out
        # cut-off lanes (our frame: their runner heads for -x)
        roles = self.role(tr, defence=True) if ref["possession"] != "us" else {}
        inv = {r: ro for ro, r in roles.items()}
        for i, r in enumerate(rest):
            me = self._xy(tr, r)
            ahead = 1.8 + 0.7 * (i // 2)
            lat = (0.9 + 0.5 * (i // 2)) * (1.0 if i % 2 == 0 else -1.0)
            if self.lv["contain"] and inv.get(r) in ("DS", "DW", "CS", "CW"):
                outside = 1.0 if me[1] > hp[1] else -1.0   # keep outside of the runner: turn it inside
                lat = outside * (0.9 + 0.3 * (i // 2))
            if self.lv["alley"] and inv.get(r) == "S":
                lat, ahead = 0.0, 2.2
            tgt = hp + 0.5 * hv + np.array([-ahead, lat])
            tgt[1] = self._clip_y(tgt[1], 0.3)
            if float(np.hypot(*(me - tgt))) < 0.5 or float(np.hypot(*(me - hp))) < 1.6:
                out[r] = self._attack(tr, r, h)
            else:
                out[r] = self._go(tr, r, tgt, face=self._face_to(tr, r, hp), vmax=self.lv["chase_v"])
        return out

    def _air_def(self, tr, ref):
        """a pass in the air (theirs): the nearest an interception try (L3), the next to the catch spot (for the
        tackle), the rest on the lanes"""
        out = {}
        self.thrown = True
        land = self._landing(tr)
        if land is None:
            return out
        mine = [r for r in self._mine_all() if self._ok(tr, r)]
        near = sorted(mine, key=lambda r: float(np.hypot(*(self._xy(tr, r) - land))))
        for i, r in enumerate(near):
            if self.lv["intercept"] and i == 0:
                out[r] = self._go(tr, r, self._catch_spot(tr, land), face=self._face_ball(tr, r), avoid=False,
                                  face_always=True)
            elif i < 3:
                tgt = np.asarray(land, float) + np.array([-0.6, 0.0])
                out[r] = self._go(tr, r, tgt, avoid=self.lv["avoid"], face=self._face_to(tr, r, land))
            else:
                out[r] = self._go(tr, r, (min(float(land[0]) - 1.5, float(ref["scrimmage_x"])), float(land[1])))
        return out

    # ---------------------------------------------------------------- a loose ball
    def _loose(self, tr, ref):
        """a fumble (or a loose backward pass): the nearest two go for the ball (slowly near it: walking into it
        kicks it away), the others: L3 wall the opponents off it, else to it"""
        out = {}
        b = tr.get("ball")
        mine = [r for r in self._mine_all() if self._ok(tr, r)]
        if b is None:
            return {r: {"type": "stand"} for r in mine}
        bp = np.asarray(b[:2], float)
        near = sorted(mine, key=lambda r: float(np.hypot(*(self._xy(tr, r) - bp))))
        for i, r in enumerate(near):
            me = self._xy(tr, r)
            d = float(np.hypot(*(bp - me)))
            if i < 2:
                v = 1.4 if d > 1.2 else 0.5
                spot = bp - CRADLE_AHEAD * 0.6 * _unit(bp - me) if d > 0.4 else bp
                out[r] = self._go(tr, r, spot, face=self._face_to(tr, r, bp), vmax=v, avoid=False, stop_m=0.05)
            elif self.lv["loose"]:
                o, od = self._nearest_opp(tr, bp)
                if o is not None and od < 3.0:
                    out[r] = self._block_on(tr, r, o, bp)
                else:
                    out[r] = self._go(tr, r, bp + 1.2 * _unit(me - bp), face=self._face_to(tr, r, bp), vmax=1.2)
            else:
                out[r] = self._go(tr, r, bp, vmax=1.0)
        return out
