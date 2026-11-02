"""soccer_hsl's black-box practice player (sport.toml [devworld.practice_player]): a camera-only practice team, a player program of
its own that plays the other team of a practice world (opponent "practice_player") in its own container (core/practice_player.py,
core/practice_player_server.py). It is declared non-official: none of the scripted levels L1-L3 (coach.py) and not the reference
player (builtin_players.py); it imports none of the sport's files and shares no code with them (its own perception,
geometry and plan, written for it). It sees only what a player of its seat sees: the head-camera tiles of its three
robots, their own state (pose, IMU, trunk height, command, fallen, penalized) and the referee's information, through
the high action level (walk / stand / kick per robot; one act per call, every 5 control steps).

    Practice(spec, seat, seed).act(view) -> {"type": ..., "entity": "N", ...} | None

Perception: a geometry-scaled matched filter. For each head-camera tile the expected radius of a ball on the floor is
known per image row (the camera model of game spec camera: intrinsics, cam_to_trunk, the trunk's pose and IMU); the
filter scores square windows of that size by how much of the window is ball-coloured (white or near-black, not turf
green) against how green the ring around it is, on a coarse grid, and takes the best window over a threshold. Its
centre's ray meets the plane z = ball radius: the ball in the team's frame (averaged over the robots that see it, kept
for a few seconds). Opponent trunks: the opponents' jersey colour, the lowest pixel row of each colour column group as
the foot point on the floor.

Plan (moderate strength by design: slower walking than any scripted level above L1, no timed or swing kicks):
  ready   each robot walks to a fixed formation spot of its own half (the kick-off taker into the centre circle when
          its team kicks off); set: stand
  play    robot 1 keeps goal (on its goal line between the ball and the goal centre, clears a ball in front of it with
          the push); of robots 2 and 3 the one nearer the ball attacks: behind the ball on the line to the opponents'
          goal, a push (style push) from far out, the in-walk kick (style step) within 9 m of the goal; the other
          waits 2.5 m behind the ball on the side of its own goal; robots steer around opponents close in front
          (pushing is a foul)
  no ball the robots turn on the spot to look for it; the keeper faces the field
Deterministic: no randomness (the seed is not used).
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np

BALL_R = 0.11
MEMORY_S = 3.0
SEE_M, GATE_S, GATE_M = 7.0, 1.0, 2.0       # sightings within 7 m; within 1 s of an estimate, only within 2 m of it
VMAX, VLAT, WMAX = 0.7, 0.35, 0.9          # slower than the reference player (0.8) and the top scripted level
SHOOT_M = 9.0                               # the in-walk kick within this distance of the goal, else the push (4.5 m and 0.55 m/s: 0 goals in 4 matches against L1)
PUSH_AHEAD, PUSH_SIDE = 0.97, 0.15          # the push: ball this far ahead and this far to the right of the trunk
STEP_AHEAD, STEP_SIDE = 0.62, 0.16          # the in-walk kick: line up this far behind, on the kicking foot's line
CORNER_M, CORNER_Y = 6.5, 0.8              # within this of the goal it aims at a corner (y = +-0.8) away from the keeper
KICK_TOL = (0.25, 0.3)                      # how close to its kick spot (m, rad) it starts the in-walk kick (the kick
                                            # itself waits for a step that reaches the ball: a loose line-up kicks more)
ATT_KEEP_M = 0.5                            # the attacker keeps its role until a teammate is this much nearer the ball
APPROACH_V = 0.5                            # the speed of the last 0.4 m to the kick spot
_TUNE = __import__("os").environ.get("RO_PP_TUNE")   # screening only (screen/practice_player_strength.py variants): JSON constants
if _TUNE:
    globals().update({k: (tuple(v) if isinstance(v, list) else v) for k, v in __import__("json").loads(_TUNE).items()})
COLOURS = {"A": "blue", "B": "red"}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rpy(roll, pitch, yaw):
    """trunk-to-world rotation from the IMU's roll, pitch and the pose's yaw (z-y-x order)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class Camera:
    """One robot's head camera now: pixel -> floor-plane point, floor point -> pixel radius."""

    def __init__(self, K, C, st):
        self.fx, self.fy, self.cx, self.cy = K[0][0], K[1][1], K[0][2], K[1][2]
        p = st["pose"]
        R = _rpy(st["imu"]["roll"], st["imu"]["pitch"], p["yaw"])
        C = np.asarray(C, float)
        self.R = R @ C[:3, :3]                                   # camera axes in the team frame
        self.o = np.array([p["x"], p["y"], st["trunk_height"]]) + R @ C[:3, 3]

    def ray(self, u, v):
        return self.R @ np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])

    def ground(self, u, v, z):
        d = self.ray(u, v)
        if d[2] > -1e-3:
            return None
        t = (z - self.o[2]) / d[2]
        return None if t <= 0 or t > 14.0 else (self.o + t * d)[:2]

    def radius_px(self, v):
        """the image radius of a ball whose centre projects onto row v (from the distance along that row's ray)"""
        d = self.ray(self.cx, v)
        if d[2] > -1e-3:
            return 0.0
        t = (BALL_R - self.o[2]) / d[2]
        return self.fy * BALL_R / max(t * np.linalg.norm(d), 0.3)


def _decode(obs):
    from PIL import Image
    img = Image.open(io.BytesIO(base64.b64decode(obs["image_png_b64"]))).convert("RGB")
    return np.asarray(img)


def _integral(m):
    return np.pad(m.astype(np.float32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def _sum(I, y0, y1, x0, x1):
    return I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]


def find_ball(tile, cam):
    """(u, v, score) of the best ball window in a tile, or None (vectorised over each row's windows)."""
    t = tile[::2, ::2].astype(np.int16)                      # half resolution
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    green = (g > r + 18) & (g > b + 12)
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    grey = (mx - mn) < 30                                     # the ball's white, shaded grey and black panels
    white = grey & (mn > 150)
    dark = grey & (mx < 90)                                   # the black pentagons
    Ib, Ig, Iw, Id = _integral(grey & ~green), _integral(green), _integral(white), _integral(dark)
    H, W = green.shape
    best = None
    for vv in range(4, H - 2, 2):
        rad = cam.radius_px(2 * vv + 1) / 2.0                 # in half-resolution pixels
        if rad < 2.0 or rad > 40:
            continue
        a = max(1, int(round(rad * 0.75)))                    # the window: the ball's inscribed square
        ring = max(2, int(round(rad * 1.6)))
        y0, y1 = vv - a, vv + a + 1
        ry0, ry1 = max(0, vv - ring), min(H, vv + ring + 1)
        if y0 < 0 or y1 > H or W - 2 * ring < 1:
            continue
        uu = np.arange(ring, W - ring)
        n_in = (y1 - y0) * (2 * a + 1)
        box = lambda I, ya, yb, h: I[yb, uu + h + 1] - I[ya, uu + h + 1] - I[yb, uu - h] + I[ya, uu - h]  # noqa: E731
        fill = box(Ib, y0, y1, a) / n_in
        wfrac = box(Iw, y0, y1, a) / n_in
        n_ring = (ry1 - ry0) * (2 * ring + 1) - n_in
        gr = (box(Ig, ry0, ry1, ring) - box(Ig, y0, y1, a)) / max(n_ring, 1)
        dfrac = box(Id, y0, y1, a) / n_in
        # a ball has white and black panels (a field line, a post or a jersey digit is white only)
        ok = (fill >= 0.7) & (wfrac >= 0.15) & (wfrac <= 0.97) & (gr > 0.45) & (dfrac >= 0.03) & (dfrac <= 0.6)
        if not ok.any():
            continue
        score = np.where(ok, fill + gr, -1.0)
        j = int(np.argmax(score))
        if best is None or score[j] > best[2]:
            best = (2.0 * uu[j] + 1.0, 2.0 * vv + 1.0, float(score[j]))
    return best


def find_opponents(tile, colour, cam):
    """floor points (team frame) under the opponents' trunks seen in a tile."""
    t = tile[::4, ::4].astype(np.int16)
    r, g, b = t[..., 0], t[..., 1], t[..., 2]
    if colour == "red":
        m = (r > 110) & (g < 0.45 * r) & (b < 0.45 * r)
    else:
        m = (b > 110) & (r < 0.45 * b) & (g < 0.6 * b)
    cols = np.nonzero(m.sum(0) >= 2)[0]
    out = []
    if not len(cols):
        return out
    groups, cur = [], [cols[0]]
    for c in cols[1:]:
        if c - cur[-1] <= 2:
            cur.append(c)
        else:
            groups.append(cur)
            cur = [c]
    groups.append(cur)
    for gcols in groups:
        sub = m[:, gcols[0]:gcols[-1] + 1]
        rows = np.nonzero(sub.any(1))[0]
        if len(rows) < 2:
            continue
        u = 4.0 * (0.5 * (gcols[0] + gcols[-1]) + 0.5)
        v = 4.0 * (rows.max() + 1.0)                          # the trunk's lowest pixel: about 0.45 m above the floor
        p = cam.ground(u, v, 0.45)
        if p is not None:
            out.append(p)
    return out


class Practice:
    def __init__(self, spec, seat, seed=0):
        cam = spec["camera"]
        self.K, self.C = cam["intrinsics"], cam["cam_to_trunk"]
        pt = spec.get("pitch") or {}
        self.L = float(pt.get("field_length", 14.0)) / 2
        self.Wd = float(pt.get("field_width", 9.0)) / 2
        self.robots = [str(r) for r in spec["your_robots"]]
        self.keeper = str((spec.get("match") or {}).get("goalkeeper") or "1")
        self.team = spec.get("team") or seat[0]
        self.opp_colour = COLOURS["B" if self.team == "A" else "A"]
        self.ball = None                                      # (xy, t)
        self.opps = []
        self.unit = None
        self.rr = 0
        self.last = {}
        self.stats = {"views": 0, "ball_seen": 0, "acts": 0, "kicks": 0, "push": 0, "step": 0}
        self.still = None                                     # (ball estimate, since t): the game-stuck guard
        self.att = None

    # ------------------------------------------------------------------ perception
    def perceive(self, obs, now):
        if not obs.get("image_png_b64") or not obs.get("tiles"):
            return
        img = _decode(obs)
        t = float(now.get("t_sim", 0.0))
        tiles = {x["camera"]: x for x in obs["tiles"]}
        seen, opps = [], []
        for r in self.robots:
            st = now["robots"][r]
            tl = tiles.get(f"robot{r}")
            if tl is None or st.get("fallen") or st.get("penalized"):
                continue
            tile = img[tl["y"]:tl["y"] + tl["height"], tl["x"]:tl["x"] + tl["width"]]
            cam = Camera(self.K, self.C, st)
            det = find_ball(tile, cam)
            if det is not None:
                p = cam.ground(det[0], det[1], BALL_R)
                near = p is not None and float(np.hypot(p[0] - st["pose"]["x"], p[1] - st["pose"]["y"])) <= SEE_M
                if near and abs(p[0]) < self.L + 0.8 and abs(p[1]) < self.Wd + 0.8:
                    seen.append(p)
            opps += find_opponents(tile, self.opp_colour, cam)
        self.stats["views"] += 1
        if seen and self.ball is not None and t - self.ball[1] < GATE_S:      # near the last estimate only (a
            seen = [p for p in seen if float(np.hypot(*(p - self.ball[0]))) < GATE_M]   # ball rolls at most ~3 m/s)
        if seen:
            self.stats["ball_seen"] += 1
            self.ball = (np.mean(seen, axis=0), t)
        self.opps = opps

    # ------------------------------------------------------------------ control
    def walk_to(self, st, tgt, face=None, vmax=VMAX):
        p = np.array([st["pose"]["x"], st["pose"]["y"]])
        yaw = st["pose"]["yaw"]
        # in front of both goal lines (a robot against the posts or the net for 5 s is removed: leaving the field)
        tgt = np.array([np.clip(tgt[0], -self.L + 0.3, self.L - 0.4), np.clip(tgt[1], -self.Wd + 0.2, self.Wd - 0.2)])
        e = tgt - p
        dist = float(np.hypot(*e))
        heading = math.atan2(e[1], e[0]) if dist > 0.4 or face is None else face
        for o in self.opps:                                   # step round an opponent close ahead (no pushing)
            d = o - p
            dd = float(np.hypot(*d))
            if 0.05 < dd < 0.8 and float(np.dot(d, e)) > 0:
                side = np.array([-d[1], d[0]]) / dd
                e = e + 0.8 * side * (1.0 if np.dot(side, e) >= 0 else -1.0)
        c, s = math.cos(yaw), math.sin(yaw)
        vx, vy = 1.2 * (c * e[0] + s * e[1]), 1.2 * (-s * e[0] + c * e[1])
        err = _wrap(heading - yaw)
        if abs(err) > 0.8:
            vx, vy = 0.2 * vx, 0.2 * vy
        vx = float(np.clip(vx, -0.3, vmax))
        vy = float(np.clip(vy, -VLAT, VLAT))
        wz = float(np.clip(1.5 * err, -WMAX, WMAX))
        if dist < 0.12 and abs(err) < 0.15:
            return {"type": "stand"}
        return {"type": "walk", "v": [round(vx, 2), round(vy, 2), round(wz, 2)]}

    def attack(self, st, ball):
        p = np.array([st["pose"]["x"], st["pose"]["y"]])
        yaw = st["pose"]["yaw"]
        goal = np.array([self.L, 0.0])
        if float(np.hypot(*(goal - ball))) < CORNER_M:          # near the goal: a corner, away from its keeper
            keepers = [o for o in self.opps if o[0] > self.L - 1.5 and abs(o[1]) < 1.6]
            side = -1.0 if ball[1] > 0 else 1.0                    # the far post by default
            if keepers:
                side = -1.0 if keepers[0][1] > 0 else 1.0
            goal = np.array([self.L, side * CORNER_Y])
        u = goal - ball
        dist_goal = float(np.hypot(*u))
        u = u / max(dist_goal, 1e-6)
        left = np.array([-u[1], u[0]])
        face = math.atan2(u[1], u[0])
        behind = float(np.dot(p - ball, u))
        if behind > -0.3:                                     # on the wrong side: go round the ball
            side = 1.0 if float(np.dot(p - ball, left)) >= 0 else -1.0
            return self.walk_to(st, ball - 0.8 * u + 0.8 * side * left)
        if dist_goal < SHOOT_M:
            spot = ball - STEP_AHEAD * u + STEP_SIDE * left    # the right foot's line
            if np.hypot(*(spot - p)) < KICK_TOL[0] and abs(_wrap(face - yaw)) < KICK_TOL[1]:
                return {"type": "kick", "style": "step", "power": 1.0, "v": [0.45, 0.0, 0.0]}
            return self.walk_to(st, spot, face, vmax=APPROACH_V if np.hypot(*(spot - p)) < 0.4 else VMAX)
        spot = ball - PUSH_AHEAD * u + PUSH_SIDE * left
        if np.hypot(*(spot - p)) < 0.12 and abs(_wrap(face - yaw)) < 0.15:
            return {"type": "kick", "style": "push", "power": 1.0}
        return self.walk_to(st, spot, face, vmax=0.35 if np.hypot(*(spot - p)) < 0.5 else VMAX)

    def ready_spot(self, r, ours):
        if r == self.keeper:
            return np.array([-self.L + 0.5, 0.0])
        field = [x for x in self.robots if x != self.keeper]
        i = field.index(r) if r in field else 0
        spots = [(-0.45, -0.08), (-2.6, 1.4)] if ours else [(-2.2, -0.9), (-3.2, 1.3)]
        return np.array(spots[min(i, len(spots) - 1)])

    def decide(self, now):
        ref = now["referee"]
        gc = ref.get("game_controller") or {}
        rs = now["robots"]
        t = float(now.get("t_sim", 0.0))
        out = {}
        if gc.get("state") in ("ready", "set") or ref.get("state") in ("ready", "set"):
            for r in self.robots:
                if gc.get("state") == "set" or ref.get("state") == "set":
                    out[r] = {"type": "stand"}
                else:
                    out[r] = self.walk_to(rs[r], self.ready_spot(r, gc.get("kicking_team") == "us"), face=0.0)
            return out
        ball = self.ball[0] if self.ball is not None and t - self.ball[1] < MEMORY_S else None
        if ball is not None:                                 # the local game stuck (a still ball for 10 s with a
            if self.still is None or float(np.hypot(*(ball - self.still[0]))) > 0.4:   # robot within 1 m): step off
                self.still = (np.array(ball, float), t)
        else:
            self.still = None
        stuck = self.still is not None and t - self.still[1] > 7.0
        field = [r for r in self.robots if r != self.keeper and not rs[r].get("penalized") and not rs[r].get("fallen")]
        att = None
        if ball is not None and field:
            dist = {r: float(np.hypot(rs[r]["pose"]["x"] - ball[0], rs[r]["pose"]["y"] - ball[1])) for r in field}
            att = min(field, key=lambda r: (dist[r], r))
            if self.att in dist and dist[self.att] <= dist[att] + ATT_KEEP_M:
                att = self.att                               # hysteresis: no swapping of roles near a tie
            self.att = att
        for r in self.robots:
            st = rs[r]
            if r == self.keeper:
                if ball is None:
                    out[r] = self.walk_to(st, np.array([-self.L + 0.4, 0.0]), face=0.0)
                    continue
                near = float(np.hypot(st["pose"]["x"] - ball[0], st["pose"]["y"] - ball[1]))
                if ball[0] < -self.L + 2.5 and abs(ball[1]) < 2.5 and near < 1.6:
                    out[r] = self.attack(st, ball)
                else:
                    y = float(np.clip(0.5 * ball[1], -1.0, 1.0))
                    out[r] = self.walk_to(st, np.array([-self.L + 0.4, y]),
                                          face=math.atan2(ball[1] - st["pose"]["y"], ball[0] - st["pose"]["x"]))
                continue
            if ball is None:
                out[r] = {"type": "walk", "v": [0.0, 0.0, 0.5]}
            elif stuck and float(np.hypot(st["pose"]["x"] - ball[0], st["pose"]["y"] - ball[1])) < 1.2:
                p = np.array([st["pose"]["x"], st["pose"]["y"]])
                away = (p - ball) / max(float(np.hypot(*(p - ball))), 1e-6)
                out[r] = self.walk_to(st, ball + 1.5 * away)
            elif r == att:
                out[r] = self.attack(st, ball)
            else:
                tgt = np.array([max(ball[0] - 2.5, -self.L + 2.0), 0.5 * ball[1]])
                out[r] = self.walk_to(st, tgt, face=math.atan2(ball[1] - tgt[1], ball[0] - tgt[0]))
        return out

    def act(self, view):
        now = view["state"]
        if now.get("stoppages") != self.unit:
            self.unit = now.get("stoppages")
            self.ball = None
        self.perceive(view.get("observation") or {}, now)
        want = self.decide(now)
        rs = now["robots"]
        todo = [r for r, c in want.items() if not rs[r].get("fallen") and not rs[r].get("penalized")
                and (rs[r].get("command") or {}).get("type") != "kick"
                and (c["type"] == "kick" or c != self.last.get(r))]
        if not todo:
            return None
        order = self.robots[self.rr:] + self.robots[:self.rr]
        r = next(x for x in order if x in todo)
        self.rr = (self.robots.index(r) + 1) % len(self.robots)
        self.last[r] = want[r]
        self.stats["acts"] += 1
        if want[r]["type"] == "kick":
            self.stats["kicks"] += 1
            self.stats[want[r].get("style", "swing")] = self.stats.get(want[r].get("style", "swing"), 0) + 1
        return {**want[r], "entity": r}

    def review(self, reply):
        return "practice player", "same plan"
