"""Wheeled robot soccer's practice player: the black-box practice coach (decided 10-21; sport.toml [devworld.practice_player]).

A player program of its own, written for practice only. It is none of the official scripted levels L1-L3 and not the
reference player (builtin_players.py, opponents/: truth views, Hungarian role assignment, man marking, double press,
ball paths); it shares no code or parameters with them. It runs in its own container next to a seat's practice
service (core/practice_player.py serves it) and coaches one whole team of a practice world (opponent "practice_player"; eleven robots in
Division A, five in B) through the player's interface only: the seat's observation (its robots' own state, the
referee, its events, SSL-Vision's detections or, in the camera previews, the four overhead tiles) and /spec; it acts at the skill level (move, kick, dribble,
substitute, one batch per decision). No ground truth, no simulator import: numpy and Pillow only.

  perception  SSL-Vision's packets (Division A's main formats): every capture of the window, oldest first; the ball
              detection nearest to the track's prediction within a gate (a jump counts once the next capture
              confirms it: a kick, a bounce); detections at a robot's dribbler (the vision's false balls) dropped; the
              velocity from a 70 ms fit (it follows bounces); a ball unseen for 0.12 s is under the nearest robot of
              the other team. The camera previews: the PNG of the four overhead tiles (/spec cameras: straight down, image right = world +x, up = world
              +y): two colour tests on every second pixel (orange ball: red, no blue, green well below red; the other
              team's centre dots: yellow or blue), each pixel mapped to the ground (the ball's centre height, the
              robots' top height) and merged across the tiles' overlap; the ball's velocity from the last detections
              (least squares over 0.15 s); a ball hidden under a robot is taken at that robot's front
  team        a zone team: the keeper on the bisector of the goal's angle from the ball, 0.45 m out of its goal (on its
              goal line in stops and placements), meeting a shot at the first point of its path it reaches in time
              (at most 0.8 m out), facing it with an armed chip (SSLKEEPER 11-03: on its line it let far-post shots in
              off its side, the 'own goals' of the 11-03 video); one ball-winner (the field robot that reaches
              the ball first along its path); a wall of up to three defenders just outside the defense area on the
              ball's line to the goal; a support robot diagonally ahead of the ball; markers goal-side of the most
              advanced opponents seen; two wide outlets; slots assigned greedily (nearest robot, a little stickiness)
  ball        behind the ball on the line to the target, then through it with an armed flat kick: a shot from within
              SHOOT_RANGE at the open side of the goal, else a pass to a teammate ahead with an open lane, else a
              clearance towards the goal; a ball rolling at it on a useful line is redirected
  rules       stop: at most 1.2 m/s (timed moves), 0.8 m from the ball, 0.4 m from the other defense area; kick-off
              and penalty positions (own half outside the centre circle; 1 m behind the ball; the keeper on its
              line); the free kick taker never touches the ball twice in a row (it leaves it to the others); Division
              A ball placement: its own (the nearest robot fetches the ball with the dribbler on, carries it
              backwards onto the position, releases it, backs off) and the other team's (every robot 0.8 m from the
              ball-to-position line); cards: the highest-numbered field robot off when asked, back on when allowed

    Coach(spec, seat, seed=0).act(view) -> an act body (a batch) or None     (core/local.py's player interface)

Strength (sport.toml [devworld.practice_player] strength; screen/practice_player_run.py, SSL-Vision packets, 2 x 120 s): about the warm-up level
L1 (3-2-3, goals 4-7 in 8 matches), below the official L2 (0-1-7, goals 3-20).
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image

DT = 0.01                      # control step (s)
ACC = 3.0                      # base acceleration (/spec skill_contract move limits)
APLAN = 2.2                    # the arrival-time plans' acceleration it assumes (the base plans timed moves at
                               # 0.8 x the limit, split over two axes): a tighter time is 'late' and runs at the limits
R = 0.09                       # robot radius
FRONT = 0.093                  # robot centre to the centre of a ball at its front (0.0715 + 0.0215)
BALL_Z = 0.0215                # ball centre height
DRIB_FALSE = 0.08              # where SSL-Vision's false balls appear: at a robot's dribbler, 8 cm ahead (the public
                               # vision model, sim/vision.py: ER-Force's dribbler_ball_detections)
TOP_Z = 0.148                  # robot top height (/spec robot_top_height_m)
ROLL_DEC = 0.45                # rolling ball deceleration (/spec ball)
STOP_V = 1.0                   # its speed in a stop (the rule: 1.5 m/s)
KEEP_BALL = 0.8                # its distance to the ball when it must keep away (the rule: 0.5 m + radius)
SHOOT_RANGE = 4.2              # shots from within this distance of the goal centre
SHOT_V, PASS_V_MAX, CLEAR_V = 5.0, 4.2, 3.8
VMAX, VMAX_BALL = 2.5, 2.8     # its robots' speed cap: the slots, the ball-winner (screened: 2.0 / 2.3 weaker)
BATCH_MAX = 11
KEEP_OUT = 0.45                # the keeper's spot in front of its goal line on the ball's bisector (it was 0.12 m)
KEEP_ACC = 2.6                 # the acceleration its save plans assume (the planner's 0.8 x the limit, braking left)
KEEP_REACT = 0.08              # its reaction in those plans: half a decision and the command (s)
KEEP_SAVE_X = 0.8              # the farthest in front of its goal line it meets a shot
KEEP_CLEAR_V = 3.0             # its armed chip while it stands in a shot's way: the ball goes back out over the attackers


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def unit(dx, dy):
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if n > 1e-9 else (1.0, 0.0)


def seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n2 = dx * dx + dy * dy
    u = 0.0 if n2 < 1e-12 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / n2))
    return math.hypot(p[0] - a[0] - u * dx, p[1] - a[1] - u * dy)


# =========================================================================================== perception
class Eyes:
    """The overhead tiles -> the ball and the other team's robots (world frame, metres)."""

    def __init__(self, spec: dict):
        self.cams = {}
        for c in spec.get("cameras") or []:
            f = float(c.get("focal_px") or (c["height"] / 2) / math.tan(math.radians(c["fovy_deg"]) / 2))
            cx, cy = c.get("principal_point_px") or (c["width"] / 2, c["height"] / 2)
            self.cams[c["name"]] = (float(c["pos"][0]), float(c["pos"][1]), float(c["pos"][2]), f, float(cx),
                                    float(cy))
        self.top = float(spec.get("robot_top_height_m") or TOP_Z)

    @staticmethod
    def decode(png_b64: str) -> np.ndarray:
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(png_b64))).convert("RGB"))

    def ground(self, tiles, ys, xs, z):
        """full-image pixel rows / columns -> world (x, y) at height z (arrays)."""
        X = np.full(len(xs), np.nan)
        Y = np.full(len(xs), np.nan)
        for t in tiles:
            cam = self.cams.get(t.get("camera"))
            if cam is None:
                continue
            x0, y0 = t["x"], t["y"]
            w, h = t.get("width", t.get("w")), t.get("height", t.get("h"))
            sel = (xs >= x0) & (xs < x0 + w) & (ys >= y0) & (ys < y0 + h)
            if not sel.any():
                continue
            px, py, pz, f, cx, cy = cam
            k = (pz - z) / f
            X[sel] = px + (xs[sel] - x0 + 0.5 - cx) * k
            Y[sel] = py - (ys[sel] - y0 + 0.5 - cy) * k
        ok = ~np.isnan(X)
        return X[ok], Y[ok]

    @staticmethod
    def clusters(X, Y, r, min_n):
        """greedy clusters of the points within r of a cluster's first point -> [(x, y, n)]."""
        out = []
        if len(X) == 0:
            return out
        order = np.lexsort((Y, X))
        X, Y = X[order], Y[order]
        cs: list = []                                  # [sum x, sum y, n, x0, y0]
        for x, y in zip(X.tolist(), Y.tolist()):
            for c in cs:
                if abs(x - c[3]) < r and abs(y - c[4]) < r:
                    c[0] += x
                    c[1] += y
                    c[2] += 1
                    break
            else:
                cs.append([x, y, 1, x, y])
        for c in cs:
            if c[2] >= min_n:
                out.append((c[0] / c[2], c[1] / c[2], c[2]))
        return out

    def see(self, obs: dict, them_colour: str):
        """-> (ball (x, y) or None, [(x, y), ...] the other team's robots), world frame."""
        png = obs.get("image_png_b64")
        tiles = obs.get("tiles") or []
        if not png or not tiles:
            return None, None
        img = self.decode(png)
        a = img[::2, ::2]
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        warm = (b < 60) & (r > 110)                    # the ball and the yellow dots
        cold = (b > 190) & (r < 70) & (g < 170)        # the blue dots
        ys, xs = np.nonzero(warm)
        rr = r[ys, xs].astype(np.int16)
        gg = g[ys, xs].astype(np.int16)
        is_ball = (gg * 100 < rr * 74) & (gg * 100 > rr * 20)
        is_yel = (gg > 190) & (rr > 190)
        ball = None
        bx, by = self.ground(tiles, ys[is_ball] * 2.0, xs[is_ball] * 2.0, BALL_Z)
        cl = self.clusters(bx, by, 0.06, 2)
        if cl:
            c = max(cl, key=lambda c: c[2])
            ball = (c[0], c[1])
        if them_colour == "yellow":
            ty, tx = ys[is_yel] * 2.0, xs[is_yel] * 2.0
        else:
            ty, tx = np.nonzero(cold)
            ty, tx = ty * 2.0, tx * 2.0
        rx, ry = self.ground(tiles, ty, tx, self.top)
        robots = [(c[0], c[1]) for c in self.clusters(rx, ry, 0.07, 2)]
        return ball, robots


def vision_frames(packets, them):
    """SSL-Vision's packets -> [(t_capture, [balls (x, y)], [their robots (x, y)])] per capture, oldest first, in the
    vision (world) frame, metres; several cameras' sightings of one robot averaged, the balls of all cameras (merged
    within 5 cm)."""
    caps: dict = {}
    for pk in packets or []:
        d = pk.get("detection") or {}
        t = d.get("t_capture")
        if t is None:
            continue
        c = caps.setdefault(round(float(t), 4), {"balls": [], "rob": {}})
        for r in d.get("robots_" + them) or []:
            c["rob"].setdefault(r["robot_id"], []).append((r["x"] / 1000.0, r["y"] / 1000.0,
                                                          float(r.get("orientation", 0.0))))
        for bl in d.get("balls") or []:
            q = (bl["x"] / 1000.0, bl["y"] / 1000.0)
            if all(dist(q, o) > 0.05 for o in c["balls"]):
                c["balls"].append(q)
    out = []
    for t in sorted(caps):
        c = caps[t]
        opp = [(sum(q[0] for q in v) / len(v), sum(q[1] for q in v) / len(v)) for v in c["rob"].values()]
        fronts = [(v[0][0] + DRIB_FALSE * math.cos(v[0][2]), v[0][1] + DRIB_FALSE * math.sin(v[0][2]))
                  for v in c["rob"].values()]
        out.append((t, c["balls"], opp, fronts))
    return out


def from_vision(packets, them, last_team, sign):
    """the newest capture of SSL-Vision's packets -> (t_capture, ball (x, y) or None, [their robots (x, y)]) in the
    vision (world) frame; of several balls the one nearest to the last known ball (team frame `last_team`)."""
    fr = vision_frames(packets, them)
    if not fr:
        return None, None, None
    t, balls, opp, _ = fr[-1]
    ball = None
    if balls:
        if last_team is not None:
            ref = (sign * last_team[0], sign * last_team[1])
            ball = min(balls, key=lambda q: dist(q, ref))
        else:
            ball = balls[0]
    return t, ball, opp


class BallTrack:
    """The ball in the team frame from the detections: position and velocity (least squares over the last 0.15 s)."""

    def __init__(self, lim=(6.5, 4.7), window=0.16, jump=0.25):
        self.lim, self.window, self.jump = lim, window, jump
        self.hist: list = []              # (t, x, y)
        self.p, self.v, self.t = None, (0.0, 0.0), None

    def reset(self):
        self.hist = []
        self.v = (0.0, 0.0)

    def predict(self, t):
        """the ball at game time t (rolling deceleration, stops)."""
        if self.p is None:
            return None, (0.0, 0.0)
        dt = max(0.0, t - self.t)
        sp = math.hypot(*self.v)
        if sp < 1e-6:
            return self.p, (0.0, 0.0)
        tau = min(dt, sp / ROLL_DEC)
        d = sp * tau - 0.5 * ROLL_DEC * tau * tau
        ux, uy = self.v[0] / sp, self.v[1] / sp
        s2 = max(0.0, sp - ROLL_DEC * tau)
        x, y = self.p[0] + ux * d, self.p[1] + uy * d
        if abs(x) > self.lim[0] or abs(y) > self.lim[1]:         # it stops at the walls (no bounce model)
            x, y = max(-self.lim[0], min(self.lim[0], x)), max(-self.lim[1], min(self.lim[1], y))
            s2 = 0.0
        return (x, y), (ux * s2, uy * s2)

    def seen(self, t, p):
        if self.p is not None and self.t is not None:
            q, _ = self.predict(t)
            if dist(q, p) > self.jump:                 # a kick or a deflection: start over from the last sighting
                self.hist = self.hist[-1:] if self.hist and t - self.hist[-1][0] < 0.03 else []
        self.hist.append((t, p[0], p[1]))
        self.hist = [h for h in self.hist if t - h[0] <= self.window]
        if len(self.hist) >= 3:
            T = np.array([h[0] for h in self.hist]) - t
            A = np.vstack([T, np.ones_like(T)]).T
            sx = np.linalg.lstsq(A, np.array([h[1] for h in self.hist]), rcond=None)[0]
            sy = np.linalg.lstsq(A, np.array([h[2] for h in self.hist]), rcond=None)[0]
            self.v = (float(sx[0]), float(sy[0]))
            p = (float(sx[1]), float(sy[1])) if math.hypot(*self.v) > 0.15 else p
        elif len(self.hist) == 2:
            dt = self.hist[1][0] - self.hist[0][0]
            if dt > 1e-6:
                self.v = ((self.hist[1][1] - self.hist[0][1]) / dt, (self.hist[1][2] - self.hist[0][2]) / dt)
        else:
            self.v = (0.0, 0.0)
        if math.hypot(*self.v) < 0.12:
            self.v = (0.0, 0.0)
        self.p, self.t = p, t

    def held(self, t, p, v):
        """the ball at a robot's front (not visible): there, moving with it."""
        self.hist = []
        self.p, self.v, self.t = p, v, t


# =========================================================================================== the coach
class Coach:
    def __init__(self, spec: dict, seat: str, seed: int = 0, eyes=None, lead=None):
        self.spec = spec or {}
        self.seat = seat
        g = self.spec.get("field_geometry") or {}
        self.L = float(g.get("half_length", 6.0))
        self.W = float(g.get("half_width", 4.5))
        self.WX = float(g.get("wall_x", self.L + 0.6))
        self.WY = float(g.get("wall_y", self.W + 0.3))
        self.GW = float(g.get("goal_width", 1.8))
        self.DD = float(g.get("defense_area_depth", 1.8))
        self.DWh = float(g.get("defense_area_width", 3.6)) / 2
        self.CR = float(g.get("center_radius", 0.5))
        self.sx, self.sy = self.L / 6.0, self.W / 4.5          # the spots below are for the 12 x 9 m field
        self.mine = [int(n) for n in (self.spec.get("your_robots") or range(11))]
        bt = ((self.spec.get("skill_contract") or {}).get("batch") or {}).get("args", {}).get("commands", {})
        self.batch_max = int(bt.get("max_items") or len(self.mine) or BATCH_MAX)
        self.colour = self.spec.get("team") or self.spec.get("team_color")
        act = self.spec.get("action") or {}
        self.D = int(act.get("layer_delay_steps") or 0) if lead is None else int(lead)   # the act's lead L (core 0.5.0:
        # e = r + L; it used to add the reaction delay D, default 2)
        self.eyes = eyes if eyes is not None else Eyes(self.spec)
        self.ball = BallTrack((self.WX - 0.03, self.WY - 0.03))
        self.opp: list = []
        self.sent: dict = {}                 # robot -> (x, y, theta, t_sent)
        self.slot_of: dict = {}              # robot -> slot name (stickiness)
        self.winner = None
        self.locked = None                   # (robot, until t): the restart's kicker may not touch again
        self.seen_ev: set = set()
        self.place = None                    # our ball placement's phase
        self.restart_kicker = None
        self.pen = None
        self.rng = np.random.default_rng(int(seed) * 7907 + sum(map(ord, str(seat))))
        self.cost: list = []
        self.last_cap = -1.0
        self.ball_fast = False
        self.pending = None
        self.dbg: dict = {}
        self.stats: dict = {}
        self.kick_plan = None
        self.kind = None

    # ------------------------------------------------------------------------------------- geometry helpers
    def own_da(self, m=0.0):
        return (-self.L - 1.0, -self.L + self.DD + m, -self.DWh - m, self.DWh + m)

    def opp_da(self, m=0.0):
        return (self.L - self.DD - m, self.L + 1.0, -self.DWh - m, self.DWh + m)

    @staticmethod
    def in_rect(p, r):
        return r[0] <= p[0] <= r[1] and r[2] <= p[1] <= r[3]

    def out_of(self, p, r):
        """p moved to the nearest field-side edge of rect r when inside it."""
        if not self.in_rect(p, r):
            return p
        own = r[0] < 0
        cands = [((r[1] if own else r[0]), p[1]), (p[0], r[2]), (p[0], r[3])]
        return min(cands, key=lambda q: dist(p, q))

    def legal(self, p, stop=False, field=True):
        """a field robot's target: outside its own defense area (+R), outside the other one (+R; in a stop +0.2 m),
        inside the field."""
        x = max(-self.L + 0.1, min(self.L - 0.1, p[0])) if field else p[0]
        y = max(-self.W + 0.1, min(self.W - 0.1, p[1])) if field else p[1]
        q = self.out_of((x, y), self.own_da(R + 0.06))
        q = self.out_of(q, self.opp_da(R + (0.4 if stop else 0.06)))
        return q

    def spot(self, x, y):
        return (x * self.sx, y * self.sy)

    # ------------------------------------------------------------------------------------- perception
    def perceive(self, st, ob, t_now):
        frame = st.get("frame") or {}
        s = int(frame.get("attack_sign") or (st.get("referee") or {}).get("attack_sign") or 1)
        vis = st.get("vision") or {}
        them = "yellow" if self.colour == "blue" else "blue"
        if "packets" in vis:  # SSL-Vision's detections (Division A's main formats): every new capture
            if not self.ball_fast:          # 66.7 Hz detections, 1 mm noise: a short fit follows bounces sooner
                self.ball.window, self.ball.jump, self.ball_fast = 0.07, 0.05, True
            self.from_packets(vis["packets"], them, s, t_now)
            return
        t_cap = float(vis.get("t_capture", t_now - 0.04))
        ball, opp = self.eyes.see(ob, them) if ob else (None, None)
        if opp is not None:
            self.opp = [(s * x, s * y) for x, y in opp]
        if self.held_now(t_now):
            return
        if ball is not None:
            self.ball.seen(t_cap, (s * ball[0], s * ball[1]))
        elif self.ball.p is not None and ob:
            self.hidden(t_cap)

    def own_from_vision(self, st, robots):
        """soccer_ssl-12 (S14: the observation gives no own pose or velocity): its own robots from the newest capture
        of SSL-Vision's packets (team frame), velocities from the captures' differences, carried forward to now with
        those velocities; a robot not seen yet stays off its books. (A simple screening baseline's tracker; the
        built-in teams have builtin_players.OwnTracker, an official file the practice player never imports.)"""
        frame = st.get("frame") or {}
        s = int(frame.get("attack_sign") or (st.get("referee") or {}).get("attack_sign") or 1)
        prev = getattr(self, "own_prev", {})
        cur = getattr(self, "own_cur", {})
        for pk_t, rob in self._own_caps((st.get("vision") or {}).get("packets")):
            for i, (x, y, th) in rob.items():
                x, y, th = s * x, s * y, wrap(th if s > 0 else th + math.pi)
                old = cur.get(i)
                if old is not None and old[0] < pk_t:
                    dt = pk_t - old[0]
                    v = ((x - old[1]) / dt, (y - old[2]) / dt) if dt < 0.3 else (0.0, 0.0)
                    pv = prev.get(i)
                    if pv is not None and dt < 0.3:          # a light smoothing of the differences
                        v = (0.5 * v[0] + 0.5 * pv[0], 0.5 * v[1] + 0.5 * pv[1])
                    prev[i] = v
                if old is None or old[0] < pk_t:
                    cur[i] = (pk_t, x, y, th)
        self.own_prev, self.own_cur = prev, cur
        t_now = float(st.get("t_sim") or 0.0)
        out = {}
        for k, r in robots.items():
            c = cur.get(int(k))
            if not r.get("on_field") or c is None:
                out[k] = r
                continue
            v = prev.get(int(k), (0.0, 0.0))
            ago = max(0.0, t_now - c[0])
            out[k] = dict(r, pose=[c[1] + v[0] * ago, c[2] + v[1] * ago, c[3]], vel=[v[0], v[1], 0.0])
        return out

    def _own_caps(self, packets):
        """[(t_capture, {robot id: (x, y, orientation)})] of its own colour, oldest first, vision frame, metres."""
        caps: dict = {}
        for pk in packets or []:
            d = pk.get("detection") or {}
            t = d.get("t_capture")
            if t is None:
                continue
            c = caps.setdefault(round(float(t), 4), {})
            for r in d.get("robots_" + str(self.colour)) or []:
                c.setdefault(int(r["robot_id"]), []).append((r["x"] / 1000.0, r["y"] / 1000.0,
                                                            float(r.get("orientation", 0.0))))
        return [(t, {i: (sum(q[0] for q in v) / len(v), sum(q[1] for q in v) / len(v), v[0][2])
                     for i, v in caps[t].items()}) for t in sorted(caps)]

    def held_now(self, t_now):
        """the ball in one of its own robots' break beam: at that robot's front, moving with it."""
        held = [n for n, r in self.rob.items() if r.get("ball_in_beam")]
        if not held:
            return False
        r = self.rob[held[0]]
        p, th = r["pose"], r["pose"][2]
        v = r.get("vel") or (0.0, 0.0)
        self.ball.held(t_now, (p[0] + FRONT * math.cos(th), p[1] + FRONT * math.sin(th)), (v[0], v[1]))
        return True

    def hidden(self, t):
        """not seen: under the front of the other team's robot nearest to where it was, if one is there."""
        q, _ = self.ball.predict(t)
        near = [o for o in self.opp if dist(o, q) < 0.25]
        if near:
            o = min(near, key=lambda o: dist(o, q))
            u = unit(q[0] - o[0], q[1] - o[1])
            self.ball.held(t, (o[0] + FRONT * u[0], o[1] + FRONT * u[1]), (0.0, 0.0))

    def from_packets(self, packets, them, s, t_now):
        """every capture newer than the last one used, oldest first: the ball detection nearest to the track's
        prediction within a gate (a detection outside it, e.g. a false ball at a robot's dribbler, counts only when
        the next capture confirms it: a kick or a deflection); no ball in a capture: a missed detection; no ball for
        0.12 s: hidden under a robot. The other team's robots from the newest capture."""
        frames = [f for f in vision_frames(packets, them) if f[0] > self.last_cap + 1e-6]
        if frames:
            self.opp = [(s * x, s * y) for x, y in frames[-1][2]]
            self.last_cap = frames[-1][0]
        if self.held_now(t_now):
            self.pending = None
            return
        own = [r for r in self.rob.values() if not r.get("ball_in_beam")]
        for t, balls, _, fronts in frames:
            cands = [(s * x, s * y) for x, y in balls]
            ago = max(0.0, t_now - t)                    # its own robots' dribblers where they were at the capture
            spots = [(r["pose"][0] - (r.get("vel") or (0, 0))[0] * ago + DRIB_FALSE * math.cos(r["pose"][2]),
                      r["pose"][1] - (r.get("vel") or (0, 0))[1] * ago + DRIB_FALSE * math.sin(r["pose"][2]))
                     for r in own] + [(s * x, s * y) for x, y in fronts]
            # a detection right at a robot's dribbler without the ball there before: the break beam's light (a
            # false ball) unless the next capture confirms it
            cands = [c for c in cands if (self.ball.p is not None and dist(c, self.ball.p) < 0.06) or
                     all(dist(c, d) > 0.025 for d in spots)]
            if not cands:
                continue
            if self.ball.p is None:
                self.ball.seen(t, cands[0])
                continue
            q, v = self.ball.predict(t)
            c = min(cands, key=lambda b: dist(b, q))
            gate = min(0.8, 0.2 + 0.03 * math.hypot(*v) + 1.0 * max(0.0, t - (self.ball.t or t)))
            if dist(c, q) <= gate:
                self.ball.seen(t, c)
                self.pending = None
            elif self.pending is not None and dist(c, self.pending[1]) < 0.12 and t - self.pending[0] < 0.1:
                self.ball.reset()
                self.ball.seen(self.pending[0], self.pending[1])
                self.ball.seen(t, c)
                self.pending = None
            else:
                self.pending = (t, c)
        if self.ball.p is not None and self.ball.t is not None and self.last_cap - self.ball.t > 0.12:
            self.hidden(self.last_cap)

    # ------------------------------------------------------------------------------------- commands
    def move(self, n, p, th, v=None, force=False, guard=True):
        """a move command (None when the robot already goes there); v: a speed cap through the arrival time."""
        r = self.rob.get(n)
        if r is None:
            return None
        x = max(-self.WX + R + 0.01, min(self.WX - R - 0.01, p[0]))
        y = max(-self.WY + R + 0.01, min(self.WY - R - 0.01, p[1]))
        th = wrap(th)
        cap = None if v is None or v >= 2.95 else float(v)
        prev = self.sent.get(n)
        if not force and prev is not None and math.hypot(prev[0] - x, prev[1] - y) < 0.04 and \
                abs(wrap(prev[2] - th)) < 0.1 and self.t - prev[3] < 0.6 and prev[4] == cap:
            return None
        rp = r["pose"]
        vel = r.get("vel") or (0.0, 0.0)
        sp = math.hypot(vel[0], vel[1])
        if cap is not None and cap < 1.6 and sp > cap + 0.15:
            # a stop (or a slow phase) while it runs fast: brake straight first (the arrival-time plan could
            # overshoot and come back faster than the cap)
            bd = sp * sp / (2 * ACC)
            x, y = rp[0] + vel[0] / sp * bd, rp[1] + vel[1] / sp * bd
            th = rp[2]
            cap = None
        elif guard:
            g = self.guard(n, rp, (x, y))
            if g is not None and (cap is None or g < cap):
                cap = g                                 # robots ahead: slow enough that a contact is no crash
        cmd = {"type": "move", "entity": str(n), "x": round(x, 4), "y": round(y, 4), "theta": round(th, 4)}
        if cap is not None:
            cmd["t"] = round(self.t_eff + self.arrive(rp, vel, (x, y), cap) + (0.05 if cap > 1.6 else 0.15), 3)
        self.sent[n] = (x, y, th, self.t, cap)
        return cmd

    @staticmethod
    def arrive(rp, vel, p, cap):
        """an arrival time (s from now) at which the planner's profile stays at or below cap: per axis (the planner
        splits the speed and acceleration limits over the two axes), from the current velocity: braking first when
        it moves away or too fast, then a trapezoid at the axis' share of cap. An earlier time would be 'late' (the
        planner then runs at the limits); a later one only slows it."""
        d = dist(rp, p)
        if d < 1e-6:
            return 0.0
        t = 0.0
        for k in (0, 1):
            dx = p[k] - rp[k]
            sh = max(0.25, abs(dx) / d)
            ck, ak = cap * sh, APLAN * sh
            sgn = 1.0 if dx >= 0 else -1.0
            x, v0 = abs(dx), vel[k] * sgn
            tk = 0.0
            if v0 < 0:                                   # moving away: brake to rest first
                tk += -v0 / ak
                x += v0 * v0 / (2 * ak)
                v0 = 0.0
            if v0 * v0 / (2 * ak) > x:                   # too fast to stop there: overshoot, come back from rest
                o = v0 * v0 / (2 * ak) - x
                tk += v0 / ak
                x, v0 = o, 0.0
            vc = min(ck, max(v0, math.sqrt(ak * x + v0 * v0 / 2)))     # the cruise (or the triangle's peak)
            d1 = abs(vc * vc - v0 * v0) / (2 * ak)
            d3 = vc * vc / (2 * ak)
            tk += abs(vc - v0) / ak + max(0.0, x - d1 - d3) / max(vc, 1e-3) + vc / ak
            t = max(t, tk)
        return t * 1.05

    def guard(self, n, rp, p):
        """the speed cap for robot n going from rp to p with other robots near its way (None: no cap)."""
        d = dist(rp, p)
        if d < 0.02:
            return None
        u = ((p[0] - rp[0]) / d, (p[1] - rp[1]) / d)
        cap = None
        for o in self.others(n):
            dx, dy = o[0] - rp[0], o[1] - rp[1]
            dd = math.hypot(dx, dy)
            if dd > 0.9 or dx * u[0] + dy * u[1] < 0.4 * dd or dd > d + 0.25:
                continue
            c = (0.6 if dd < 0.36 else 1.0 if dd < 0.6 else 1.3) if n != self.winner else (1.0 if dd < 0.5 else 1.4)
            cap = c if cap is None else min(cap, c)
        return cap

    def others(self, n):
        return self.opp + [self.rob[k]["pose"][:2] for k in self.rob if k != n]

    def kick(self, n, speed, mode="flat", armed=0.3):
        self.stats[self.kind] = self.stats.get(self.kind, 0) + 1
        return {"type": "kick", "entity": str(n), "speed": round(float(speed), 3), "mode": mode,
                "armed_for": float(armed)}

    def disarm(self, n):
        r = self.rob.get(n) or {}
        if r.get("kicker_armed"):
            return {"type": "kick", "entity": str(n), "speed": 0.0}
        return None

    # ------------------------------------------------------------------------------------- the act
    def act(self, view):
        import time
        c0 = time.perf_counter()
        try:
            return self._act(view)
        finally:
            self.cost.append(time.perf_counter() - c0)

    def _act(self, view):
        st = view.get("state") or {}
        ob = view.get("observation") or {}
        if st.get("world") not in (None, "running") or st.get("result"):
            return None
        self.t = float(st.get("t_sim") or 0.0)
        self.t_eff = self.t + self.D * DT
        robots = st.get("robots") or {}
        if any(r.get("on_field") and "pose" not in r for r in robots.values()):
            robots = self.own_from_vision(st, robots)    # soccer_ssl-12 (S14): no own pose in the observation
        self.rob = {int(n): r for n, r in robots.items() if r.get("on_field") and r.get("pose")}
        ref = st.get("referee") or {}
        self.ref = ref
        self.events(st.get("events") or [])
        self.perceive(st, ob, self.t)
        cmds: list = []
        cmds += self.cards(ref, robots)
        if not self.rob:
            return self.pack(cmds)
        lead = self.t_eff - (self.ball.t if self.ball.t is not None else self.t)
        self.b, self.bv = self.ball.predict(self.ball.t + lead) if self.ball.p is not None else ((0.0, 0.0),
                                                                                                  (0.0, 0.0))
        cmd, us = ref.get("command"), ref.get("for_team") == "us"
        if cmd != "BALL_PLACEMENT" or not us:
            self.place = None
        if cmd not in ("PREPARE_PENALTY", "PENALTY") or (self.pen is not None and self.pen.get("us") != us):
            self.pen = None
        if cmd in ("KICKOFF", "FREE_KICK") and not us:
            self.restart_kicker = None
        if cmd == "STOP":
            cmds += self.stop(ref)
        elif cmd == "BALL_PLACEMENT":
            cmds += self.placing() if us else self.avoid_placement(ref)
        elif cmd == "PREPARE_KICKOFF":
            cmds += self.kickoff_positions(us, go=False)
        elif cmd == "KICKOFF":
            cmds += self.kickoff_positions(us, go=us)
        elif cmd in ("PREPARE_PENALTY", "PENALTY"):
            cmds += self.penalty(us, cmd == "PENALTY")
        elif cmd == "FREE_KICK":
            cmds += self.play(restart="us" if us else "them")
        else:                                           # RUNNING (and anything new: play on)
            cmds += self.play()
        return self.pack(cmds)

    def pack(self, cmds):
        """one batch: every robot at most once per skill, at most the contract's batch size (the team size); a move
        left out is forgotten (sent again at the next decision)."""
        cmds = [c for c in cmds if c]
        seen, out = set(), []
        for c in cmds:
            k = (c["entity"], c["type"] if c["type"] != "substitute" else "move")
            if k in seen:
                continue
            if len(out) >= self.batch_max:
                if c["type"] == "move":
                    self.sent.pop(int(c["entity"]), None)
                continue
            seen.add(k)
            out.append(c)
        if not out:
            return None
        return out[0] if len(out) == 1 else {"type": "batch", "commands": out}

    def events(self, evs):
        for e in evs:
            key = (e.get("kind"), e.get("robot"), e.get("t"))
            if key in self.seen_ev:
                continue
            self.seen_ev.add(key)
            if e.get("kind") == "kicked" and e.get("ball_in_beam"):
                self.ball.reset()
                if self.restart_kicker is not None and e.get("robot") == self.restart_kicker:
                    self.locked = (self.restart_kicker, float(e.get("t") or self.t) + 3.0)
                    self.restart_kicker = None
        if len(self.seen_ev) > 2000:
            self.seen_ev = set(list(self.seen_ev)[-500:])

    def cards(self, ref, robots):
        out = []
        if ref.get("stage") == "SHOOTOUT":
            return out
        allowed = (ref.get("allowed_robots") or {}).get("us")
        on = (ref.get("on_field") or {}).get("us")
        if ref.get("remove_robot_within_s") is not None and allowed is not None and on is not None and on > allowed:
            field = sorted((n for n in self.rob if n != 0), reverse=True)
            if field:
                out.append({"type": "substitute", "entity": str(field[0]), "to": "off"})
                self.rob.pop(field[0], None)
        elif allowed is not None and on is not None and on < allowed:
            off = sorted(int(n) for n, r in robots.items() if not r.get("on_field"))
            if off:
                out.append({"type": "substitute", "entity": str(off[0]), "to": "on"})
        return out

    # ------------------------------------------------------------------------------------- slots
    def field_robots(self):
        return [n for n in self.rob if n != 0]

    def assign(self, slots: list, robots: list) -> dict:
        """slots [(name, (x, y))] in priority order -> {robot: (name, (x, y))}: each slot takes the nearest free robot
        (its own previous slot counts 0.5 m nearer)."""
        free = list(robots)
        out = {}
        for name, p in slots:
            if not free:
                break
            n = min(free, key=lambda k: dist(self.rob[k]["pose"], p) - (0.5 if self.slot_of.get(k) == name else 0.0))
            out[n] = (name, p)
            free.remove(n)
        self.slot_of = {n: v[0] for n, v in out.items()}
        return out

    def guard_spot(self, lateral=0.0, extra=0.0):
        """a defender's spot just outside the own defense area on the ball's line to the goal (offset sideways)."""
        g = (-self.L, 0.0)
        b = self.b
        u = unit(b[0] - g[0], b[1] - g[1])
        perp = (-u[1], u[0])
        rect = self.own_da(R + 0.12 + extra)
        d = 0.5
        p = g
        while d < 4.0:
            p = (g[0] + u[0] * d + perp[0] * lateral, g[1] + u[1] * d + perp[1] * lateral)
            if not self.in_rect(p, rect):
                break
            d += 0.05
        return p

    def slot_list(self, stop=False):
        b = self.b
        L, W = self.L, self.W
        fwd_x = min(L - self.DD - 0.6, max(0.4 * self.sx, b[0] + 2.4 * self.sx))
        side = 1.0 if b[1] < 0 else -1.0
        sup = (min(L - self.DD - 0.5, b[0] + 1.3 * self.sx), max(-W + 0.4, min(W - 0.4, b[1] + side * 1.3 * self.sy)))
        if b[0] < -L + self.DD + 1.0:                   # the ball deep in its half: support wide for an outlet
            sup = (-L + self.DD + 1.4, b[1] + side * 1.6 * self.sy)
        markers = self.marks()
        slots = [("def_c", self.guard_spot(0.0)), ("support", sup), ("def_l", self.guard_spot(0.42)),
                 ("fwd_a", (fwd_x, 0.55 * W)), ("mark_1", markers[0]), ("def_r", self.guard_spot(-0.42)),
                 ("mark_2", markers[1]), ("fwd_b", (fwd_x, -0.55 * W)), ("mark_3", markers[2]),
                 ("spare", (min(-1.0 * self.sx, b[0] - 2.0 * self.sx), -side * 1.0 * self.sy))]   # every field robot a
                 # slot when nobody goes for the ball (stops, the other team's placement)
        return [(n, self.legal(p, stop=stop)) for n, p in slots]

    def marks(self):
        """goal-side spots next to the three most advanced opponents (not the one at the ball), else zones."""
        g = (-self.L, 0.0)
        cands = [o for o in self.opp if dist(o, self.b) > 0.6 and o[0] < self.L - 1.0]
        cands.sort(key=lambda o: dist(o, g))
        out = []
        for o in cands[:3]:
            u = unit(g[0] - o[0], g[1] - o[1])
            v = unit(self.b[0] - o[0], self.b[1] - o[1])
            out.append((o[0] + 0.45 * u[0] + 0.15 * v[0], o[1] + 0.45 * u[1] + 0.15 * v[1]))
        zones = [(min(-1.0, self.b[0] - 1.5) * self.sx, 1.4 * self.sy), (min(-1.0, self.b[0] - 1.5) * self.sx,
                                                                      -1.4 * self.sy),
                 (min(-0.5, self.b[0] - 0.8) * self.sx, 0.0)]
        while len(out) < 3:
            out.append(zones[len(out)])
        return out

    # ------------------------------------------------------------------------------------- the ball winner
    def reach_time(self, n, p):
        r = self.rob[n]
        d = dist(r["pose"], p)
        v = r.get("vel") or (0.0, 0.0)
        u = unit(p[0] - r["pose"][0], p[1] - r["pose"][1])
        v_along = v[0] * u[0] + v[1] * u[1]
        return d / VMAX_BALL + max(0.0, 0.5 - v_along / VMAX_BALL) * 0.3

    def intercept(self, n):
        """(time, point) where robot n meets the ball first."""
        best = None
        for k in range(0, 31):
            tau = 0.1 * k
            p, _ = self.ball.predict(self.t_eff + tau) if self.ball.p is not None else (self.b, None)
            if p is None:
                p = self.b
            if self.reach_time(n, p) <= tau + 0.05:
                return tau, p
            best = (tau + self.reach_time(n, p), p)
        return best

    def pick_winner(self, cands):
        if not cands:
            return None
        times = {n: self.intercept(n) for n in cands}
        n = min(times, key=lambda k: times[k][0] - (0.25 if k == self.winner else 0.0))
        self.winner = n
        return n, times[n][1]

    def lane_clear(self, a, b, margin, skip=None):
        """no robot of the other team within margin of the ball's way from a to b (ahead of a: a robot right at the
        ball in that direction blocks it too)."""
        u = unit(b[0] - a[0], b[1] - a[1])
        for o in self.opp:
            if skip is not None and dist(o, skip) < 0.15:
                continue
            if (o[0] - a[0]) * u[0] + (o[1] - a[1]) * u[1] > 0.0 and seg_dist(o, a, b) < margin + R:
                return False
        return True

    def dodge(self, p, tgt):
        """a target beside the robot of the other team standing right in front of the ball on the way to tgt (the
        kick would hit it): the way 55 deg to the more open side, forward when possible; else tgt."""
        u = unit(tgt[0] - p[0], tgt[1] - p[1])
        block = [o for o in self.opp if 0.0 < (o[0] - p[0]) * u[0] + (o[1] - p[1]) * u[1] < 0.6 and
                 seg_dist(o, p, (p[0] + u[0] * 0.6, p[1] + u[1] * 0.6)) < R + 0.05]
        if not block:
            return None
        best, score = None, -1e9
        for a in (0.95, -0.95, 1.4, -1.4):
            c, s_ = math.cos(a), math.sin(a)
            v = (u[0] * c - u[1] * s_, u[0] * s_ + u[1] * c)
            q = (p[0] + v[0] * 2.5, p[1] + v[1] * 2.5)
            if abs(q[1]) > self.W - 0.2 or q[0] > self.L + 0.3 or q[0] < -self.L + self.DD + 0.5:
                continue
            sc = v[0] + (1.0 if self.lane_clear(p, q, 0.15) else 0.0)
            if sc > score:
                best, score = q, sc
        return best

    def target_for(self, n, p):
        """choose_target, held for 0.6 s while the same robot goes for a ball that stays put (a target that
        changes every decision moves the point behind the ball, and the robot never lines up)."""
        k = self.kick_plan
        if k is not None and k[0] == n and self.t - k[1] < 0.6 and dist(k[2], p) < 0.3:
            self.kind = k[4]
            return k[3]
        out = self.choose_target(n, p)
        self.kick_plan = (n, self.t, p, out, self.kind)
        return out

    def choose_target(self, n, p, restart=False):
        """(target point, speed, mode) for robot n kicking the ball at p."""
        goal = (self.L, 0.0)
        dg = dist(p, goal)
        self.kind = "pass"
        if dg < SHOOT_RANGE:
            self.kind = "shot"
            keeper = min(self.opp, key=lambda o: dist(o, goal)) if self.opp else None
            ys = [-(self.GW / 2 - 0.16), -(self.GW / 4), 0.0, self.GW / 4, self.GW / 2 - 0.16]
            best, score = None, -1e9
            for y in ys:
                tgt = (self.L + 0.05, y)
                sc = (abs(y - keeper[1]) if keeper is not None and dist(keeper, goal) < 1.2 else 0.5)
                if not self.lane_clear(p, tgt, 0.11):
                    sc -= 1.0
                if sc > score:
                    best, score = tgt, sc
            if score > -0.5 or dg < 2.0:
                return best, SHOT_V, "flat"
            self.kind = "pass"
        mates = [k for k in self.rob if k not in (0, n)]
        best, score = None, 0.4
        for k in mates:
            q = self.rob[k]["pose"]
            d = dist(p, q)
            if not 1.0 < d < 5.0 or q[0] < p[0] + 0.3 or q[0] < -self.L + self.DD + 0.6:
                continue
            if self.in_rect(q, self.opp_da(R)):
                continue
            if not self.lane_clear(p, q, 0.28):
                continue
            free = min((dist(o, q) for o in self.opp), default=3.0)
            if free < 0.45:
                continue
            sc = (q[0] - p[0]) * 0.6 + min(free, 1.5) - 0.1 * d
            if sc > score:
                best, score = q, sc
        if best is not None:
            d = dist(p, best)
            return best, min(PASS_V_MAX, 1.4 + 0.55 * d), "flat"
        self.kind = "clear"
        aim = (self.L, max(-1.5, min(1.5, p[1] * 0.5)))
        if not self.lane_clear(p, aim, 0.2) and dist(p, aim) > 2.5 and \
                any(dist(o, p) < 1.2 and (o[0] - p[0]) > 0 for o in self.opp):
            return aim, CLEAR_V, "chip"
        return aim, CLEAR_V, "flat"

    def strike(self, n, p, tgt, speed, mode, vcap=None, stop=False, quick=False):
        """behind the ball on the line to tgt, then through it with an armed kick."""
        vcap = VMAX_BALL if vcap is None else vcap
        r = self.rob[n]
        rp = r["pose"]
        u = unit(tgt[0] - p[0], tgt[1] - p[1])
        th = math.atan2(u[1], u[0])
        w = (rp[0] - p[0], rp[1] - p[1])
        along = -(w[0] * u[0] + w[1] * u[1])            # how far behind the ball (along -u)
        across = abs(w[0] * u[1] - w[1] * u[0])
        out = []
        need = (speed / (8.5 if mode == "flat" else 5.5)) ** 2
        charged = float(r.get("kicker_charge", 1.0) or 0.0) >= need + 0.02
        bv = math.hypot(*self.bv)
        # a ball rolling at the robot on a useful line: stand on its path facing the target, armed
        if bv > 0.9:
            vu = (self.bv[0] / bv, self.bv[1] / bv)
            if -(vu[0] * u[0] + vu[1] * u[1]) > 0.3:    # the ball comes towards the kick direction's back
                rel = (rp[0] - p[0], rp[1] - p[1])
                ahead = rel[0] * vu[0] + rel[1] * vu[1]
                off = abs(rel[0] * vu[1] - rel[1] * vu[0])
                if ahead > 0.15 and off < 0.6:
                    q = (p[0] + vu[0] * ahead, p[1] + vu[1] * ahead)
                    q = (q[0] - FRONT * u[0], q[1] - FRONT * u[1])
                    out.append(self.move(n, q, th, vcap, force=True))
                    if charged:
                        out.append(self.kick(n, min(speed, 4.5), mode, 0.6))
                    return out
        dd = dist(rp, p)
        self.sdbg = dict(al=round(along, 2), ac=round(across, 2), he=round(wrap(rp[2] - th), 2), dd=round(dd, 2),
                         ch=charged)
        if quick and 0.1 < dd < 1.0 and dist(p, (self.L, 0.0)) > SHOOT_RANGE + 0.5:
            # a first-time kick: straight through the ball the way it comes, when that way is useful (forward, not
            # back across its own goal) and the aimed line would need a walk around the ball
            d0 = unit(p[0] - rp[0], p[1] - rp[1])
            if d0[0] * u[0] + d0[1] * u[1] < 0.9 and d0[0] > 0.35 and abs(p[1] + d0[1] / max(d0[0], 1e-3) *
                                                                             (self.L - p[0])) < self.W:
                th0 = math.atan2(d0[1], d0[0])
                q = (p[0] + 0.12 * d0[0], p[1] + 0.12 * d0[1])
                out.append(self.move(n, q, th0, min(vcap, 1.8), force=True))
                if charged and dd < 0.45 and abs(wrap(rp[2] - th0)) < 0.35:
                    out.append(self.kick(n, CLEAR_V, "flat", 0.3))
                else:
                    out.append(self.disarm(n))
                return out
        shot = speed >= SHOT_V - 0.01
        tol_h, tol_c = (0.05, 0.02) if shot else (0.12, 0.04) if speed < CLEAR_V else (0.2, 0.05)
        if along > 0.05 and across < 0.05 + 0.25 * along and along < 0.45 and abs(wrap(rp[2] - th)) < 0.25 and \
                (abs(wrap(rp[2] - th)) > tol_h or across > tol_c + 0.1 * along) and along > 0.13:
            # nearly lined up: settle on the line behind the ball (turning, sliding across) before going through
            q = (p[0] - max(0.13, along - 0.03) * u[0], p[1] - max(0.13, along - 0.03) * u[1])
            out.append(self.disarm(n))
            out.append(self.move(n, q, th, min(vcap, 1.0), force=True))
            return out
        if along > 0.05 and across < 0.05 + 0.25 * along and along < 0.45 and abs(wrap(rp[2] - th)) < 0.25:
            q = (p[0] + 0.12 * u[0], p[1] + 0.12 * u[1])  # through the ball
            out.append(self.move(n, q, th, min(vcap, 1.5), force=True))
            if charged:
                rv = r.get("vel") or (0.0, 0.0)
                sp = max(1.0, speed - max(0.0, rv[0] * u[0] + rv[1] * u[1]) * 0.6) if mode == "flat" else speed
                out.append(self.kick(n, sp, mode, 0.3))
            return out
        out.append(self.disarm(n))
        back = (p[0] - 0.24 * u[0], p[1] - 0.24 * u[1])
        if dist(rp, p) < 0.6:                            # beside or in front of the ball: around it
            back = self.orbit(p, rp, u, back)
        if not stop:
            back = self.legal(back, field=False) if not self.in_rect(p, self.own_da(R)) else back
        out.append(self.move(n, self.detour(n, back, ball=dist(rp, p) >= 0.6), th, vcap if not stop else STOP_V))
        return out

    @staticmethod
    def orbit(p, rp, u, back, r=0.3):
        """the next waypoint around the ball at p towards the point behind it (along -u): at most 1 rad of the way
        round per decision, at r from the ball; the point behind it itself once the robot is within 0.5 rad."""
        a_r = math.atan2(rp[1] - p[1], rp[0] - p[0])
        a_b = math.atan2(-u[1], -u[0])
        diff = wrap(a_b - a_r)
        if abs(diff) < 0.5:
            return back
        a = a_r + max(-1.0, min(1.0, diff))
        return (p[0] + r * math.cos(a), p[1] + r * math.sin(a))

    # ------------------------------------------------------------------------------------- avoidance
    def detour(self, n, p, ball=True):
        """a point beside the first obstacle on the straight way to p: a robot (ours or theirs) or, unless the robot
        is meant to touch it, the ball."""
        rp = self.rob[n]["pose"]
        obs = [(o, 0.24) for o in self.opp] + [(self.rob[k]["pose"][:2], 0.24) for k in self.rob if k != n]
        if ball:
            obs.append((self.b, 0.2))
        d = dist(rp, p)
        if d < 0.3:
            return p
        u = unit(p[0] - rp[0], p[1] - rp[1])
        best = None
        for o, rad in obs:
            a = (o[0] - rp[0]) * u[0] + (o[1] - rp[1]) * u[1]
            if a < 0.05 or a > min(d + 0.1, 1.6):
                continue
            c = (o[0] - rp[0]) * u[1] - (o[1] - rp[1]) * u[0]
            if abs(c) < rad and (best is None or a < best[0]):
                best = (a, c, o, rad)
        if best is None:
            return p
        a, c, o, rad = best
        sd = -1.0 if c > 0 else 1.0                      # pass on the side away from it
        perp = (u[1], -u[0])
        return (o[0] + perp[0] * sd * (rad + 0.1), o[1] + perp[1] * sd * (rad + 0.1))

    # ------------------------------------------------------------------------------------- play
    def keeper(self, stop=False):
        if 0 not in self.rob:
            return []
        b, bv = self.b, self.bv
        in_da = self.in_rect(b, self.own_da(-0.05))
        if not stop and in_da and math.hypot(*bv) < 0.8:   # clear it out of the area
            side = 1.0 if b[1] >= 0 else -1.0
            tgt = (-self.L + self.DD + 2.0, side * self.W * 0.7)
            return self.strike(0, b, tgt, 3.6, "chip", vcap=2.0)
        if not stop:
            sv = self.save()
            if sv is not None:                          # a shot: onto its line, facing it, the kicker armed
                q, th = sv
                r = self.rob[0]
                charged = float(r.get("kicker_charge", 1.0) or 0.0) >= (KEEP_CLEAR_V / 5.5) ** 2 + 0.02
                return [self.kick(0, KEEP_CLEAR_V, "chip", 0.3) if charged else self.disarm(0),
                        self.move(0, q, th, 3.0, force=True, guard=False)]
        if stop:                                        # stops and placements: on its goal line, out of every way
            p = (-self.L + 0.12, max(-(self.GW / 2 - 0.12), min(self.GW / 2 - 0.12, b[1] * 0.45)))
        else:
            p = self.keeper_spot(b)
        th = math.atan2(b[1] - p[1], b[0] - p[0])
        return [self.disarm(0), self.move(0, p, th, 3.0 if not stop else STOP_V)]

    def keeper_spot(self, b):
        """on the bisector of the goal's angle seen from the ball, KEEP_OUT in front of the goal line (less when the
        ball is near the line): a step out shortens the way across to a shot at either post, and a ball it only
        deflects there goes wide or back out instead of in (it used to stand 12 cm in front of the line)."""
        gl = -self.L
        hw = self.GW / 2
        x = gl + max(0.12, min(KEEP_OUT, 0.35 * (b[0] - gl)))
        u1, u2 = unit(gl - b[0], hw - b[1]), unit(gl - b[0], -hw - b[1])
        d = unit(u1[0] + u2[0], u1[1] + u2[1])
        if d[0] < -0.05 and b[0] > x + 0.05:
            y = b[1] + d[1] * (x - b[0]) / d[0]
        else:
            y = b[1] * 0.45
        return (x, max(-(hw - 0.1), min(hw - 0.1, y)))

    def save(self):
        """a ball on its way into the goal: the point of its path, at most KEEP_SAVE_X in front of the goal line, that
        the keeper reaches first with time to spare (the farthest out), else the one it misses by least; None when no
        shot comes."""
        b, bv = self.b, self.bv
        sp = math.hypot(*bv)
        gl = -self.L
        if sp < 0.8 or bv[0] > -0.3:
            return None
        u = (bv[0] / sp, bv[1] / sp)
        yc = b[1] + u[1] * (gl - b[0]) / u[0]
        if abs(yc) > self.GW / 2 + 0.15:
            return None
        s_line = (gl + 0.1 - b[0]) / u[0]
        if s_line <= 0 or sp * sp / (2 * ROLL_DEC) < s_line - 0.6:   # behind the line already, or it stops short
            return None
        r = self.rob[0]
        rp, rv = r["pose"], r.get("vel") or (0.0, 0.0)
        best, miss = None, None
        for i in range(int(s_line / 0.05) + 2):
            s = min(s_line, 0.05 * i)
            q = (b[0] + u[0] * s, b[1] + u[1] * s)
            if q[0] > gl + KEEP_SAVE_X or abs(q[1]) > self.DWh - 0.12:
                continue
            disc = sp * sp - 2 * ROLL_DEC * s
            tb = (sp - math.sqrt(disc)) / ROLL_DEC if disc > 0 else 9.0
            tk = self.keeper_time(rp, rv, q)
            if tk + 0.1 <= tb:
                best = q
                break
            if miss is None or tk - tb < miss[0]:
                miss = (tk - tb, q)
        q = best if best is not None else (miss[1] if miss is not None else None)
        return None if q is None else (q, math.atan2(-u[1], -u[0]))

    @staticmethod
    def keeper_time(rp, rv, q):
        """the keeper's time to q (s): its reaction and a straight run from its velocity at KEEP_ACC up to 3 m/s."""
        d = dist(rp, q)
        if d < 0.03:
            return 0.0
        u = unit(q[0] - rp[0], q[1] - rp[1])
        v0 = max(0.0, rv[0] * u[0] + rv[1] * u[1])
        t1 = (3.0 - v0) / KEEP_ACC
        d1 = v0 * t1 + 0.5 * KEEP_ACC * t1 * t1
        t = (-v0 + math.sqrt(v0 * v0 + 2 * KEEP_ACC * d)) / KEEP_ACC if d <= d1 else t1 + (d - d1) / 3.0
        return KEEP_REACT + t

    def play(self, restart=None):
        """open play; restart "us": our free kick (the taker kicks, nobody touches twice); "them": theirs (0.8 m)."""
        out = []
        out += self.keeper()
        field = self.field_robots()
        if self.locked is not None and (self.t > self.locked[1] or self.ref.get("command") not in
                                        ("RUNNING", "FREE_KICK", "KICKOFF")):
            self.locked = None
        if self.locked is not None and self.locked[0] in self.rob:
            # the restart kicker may not touch again: released when another robot reaches the ball
            if any(dist(self.rob[k]["pose"], self.b) < 0.14 for k in self.rob if k != self.locked[0]) or \
                    any(dist(o, self.b) < 0.14 for o in self.opp):
                self.locked = None
        cands = [k for k in field if not (self.locked is not None and k == self.locked[0])]
        b = self.b
        ball_in_own = self.in_rect(b, self.own_da(0.0))
        ball_in_opp = self.in_rect(b, self.opp_da(R))
        winner = None
        if restart != "them" and not ball_in_own and cands:
            if restart == "us":
                n = self.restart_kicker if self.restart_kicker in cands else \
                    min(cands, key=lambda k: dist(self.rob[k]["pose"], b))
                self.restart_kicker = n
                winner = (n, b)
            else:
                winner = self.pick_winner(cands)
        slots = self.slot_list(stop=restart == "them")
        rest = [k for k in field if winner is None or k != winner[0]]
        if winner is None and restart == "them" and rest:       # their free kick: one robot blocks the goal line
            g = (-self.L, 0.0)
            u = unit(g[0] - b[0], g[1] - b[1])
            slots.insert(0, ("block", self.legal((b[0] + u[0] * KEEP_BALL, b[1] + u[1] * KEEP_BALL), stop=True)))
        elif winner is None and ball_in_own and rest:
            slots.insert(0, ("edge", self.legal(b)))
        jobs = self.assign(slots, rest)
        if winner is not None:
            n, p = winner
            if ball_in_opp or self.in_rect(p, self.own_da(R + 0.08)):
                q = self.legal(p)
                out += [self.disarm(n), self.move(n, q, math.atan2(p[1] - q[1], p[0] - q[0]), VMAX_BALL)]
            else:
                tgt, sp, mode = self.target_for(n, p)
                dg = self.dodge(p, tgt)
                if dg is not None:
                    tgt, sp, mode = dg, CLEAR_V, "flat"
                out += self.strike(n, p, tgt, sp, mode, quick=restart is None)
                self.dbg = dict(win=n, at=[round(c, 2) for c in self.rob[n]["pose"][:2]], p=[round(c, 2) for c in p],
                                tgt=[round(c, 2) for c in tgt], sp=round(sp, 1), mode=mode, **getattr(self, "sdbg", {}))
        for k, (name, p) in jobs.items():
            if restart == "them" and dist(p, b) < KEEP_BALL:
                u = unit(p[0] - b[0], p[1] - b[1])
                p = self.legal((b[0] + u[0] * KEEP_BALL, b[1] + u[1] * KEEP_BALL), stop=True)
            th = math.atan2(b[1] - p[1], b[0] - p[0])
            q = self.detour(k, p)
            out += [self.disarm(k), self.move(k, q, th, VMAX)]
        return out

    # ------------------------------------------------------------------------------------- stops and restarts
    def keep_away(self, p, r=KEEP_BALL, line=None):
        b = self.b
        if dist(p, b) < r:
            u = unit(p[0] - b[0], p[1] - b[1]) if dist(p, b) > 1e-3 else (-1.0, 0.0)
            p = (b[0] + u[0] * r, b[1] + u[1] * r)
        if line is not None and seg_dist(p, line[0], line[1]) < r:
            a, c = line
            u = unit(c[0] - a[0], c[1] - a[1])
            perp = (-u[1], u[0])
            sd = 1.0 if (p[0] - a[0]) * perp[0] + (p[1] - a[1]) * perp[1] >= 0 else -1.0
            if abs(p[1] + perp[1] * sd * r) > self.W - 0.2 or abs(p[0] + perp[0] * sd * r) > self.L - 0.2:
                sd = -sd
            ab = (p[0] - a[0]) * u[0] + (p[1] - a[1]) * u[1]
            ab = max(0.0, min(dist(a, c), ab))
            base = (a[0] + u[0] * ab, a[1] + u[1] * ab)
            p = (base[0] + perp[0] * sd * (r + 0.1), base[1] + perp[1] * sd * (r + 0.1))
        return p

    def stop(self, ref):
        """STOP: the slots at 0.8 m from the ball, slowly; the next restart's taker waits behind the ball."""
        out = list(self.keeper(stop=True))
        nxt = ref.get("next_command") or [None, None]
        field = self.field_robots()
        slots = self.slot_list(stop=True)
        b = self.b
        if nxt[0] == "FREE_KICK" and nxt[1] == "us":
            tgt, _, _ = self.choose_target(-1, b)
            u = unit(tgt[0] - b[0], tgt[1] - b[1])
            slots.insert(0, ("taker", (b[0] - u[0] * (KEEP_BALL + 0.05), b[1] - u[1] * (KEEP_BALL + 0.05))))
        else:
            g = (-self.L, 0.0)
            u = unit(g[0] - b[0], g[1] - b[1])
            slots.insert(0, ("block", (b[0] + u[0] * (KEEP_BALL + 0.05), b[1] + u[1] * (KEEP_BALL + 0.05))))
        jobs = self.assign(slots, field)
        for k, (name, p) in jobs.items():
            p = self.legal(self.keep_away(p), stop=True)
            p = self.keep_away(p)
            th = math.atan2(b[1] - p[1], b[0] - p[0])
            out += [self.disarm(k), self.move(k, self.detour(k, p), th, STOP_V, guard=False)]
        return out

    def clear_of(self, want, a, c, r=KEEP_BALL + 0.1):
        """the legal stop spot nearest to `want` at least r from the segment a-c (the ball and the placement
        position): the spot itself, else candidates beside the segment and beyond its ends."""
        q = self.legal(want, stop=True)
        if seg_dist(q, a, c) >= r:
            return q
        u = unit(c[0] - a[0], c[1] - a[1])
        perp = (-u[1], u[0])
        L = dist(a, c)
        cands = []
        for f in (0.0, 0.25, 0.5, 0.75, 1.0):
            base = (a[0] + u[0] * L * f, a[1] + u[1] * L * f)
            for d in (r + 0.05, r + 0.5, r + 1.0):
                for sd in (1.0, -1.0):
                    cands.append((base[0] + perp[0] * sd * d, base[1] + perp[1] * sd * d))
        for d in (r + 0.1, r + 0.6):
            cands += [(a[0] - u[0] * d, a[1] - u[1] * d), (c[0] + u[0] * d, c[1] + u[1] * d)]
        best = None
        for p in cands:
            p = self.legal(p, stop=True)
            if seg_dist(p, a, c) < r:
                continue
            if best is None or dist(p, want) < dist(best, want):
                best = p
        return best if best is not None else q

    def avoid_placement(self, ref):
        """the other team places: every robot 0.8 m from the ball, the position and the line between them."""
        tgt = tuple(ref.get("placement") or self.b)
        out = list(self.keeper(stop=True))
        field = self.field_robots()
        jobs = self.assign(self.slot_list(stop=True), field)
        for k, (name, p) in jobs.items():
            cur = self.rob[k]["pose"]
            want = p if seg_dist(cur, self.b, tgt) >= KEEP_BALL + 0.05 else cur
            p = self.clear_of(want, self.b, tgt)
            th = math.atan2(self.b[1] - p[1], self.b[0] - p[0])
            out += [self.disarm(k), self.move(k, self.detour(k, p), th, 1.4, guard=False)]
        return out

    def placing(self):
        """our ball placement: fetch (dribbler on, facing the ball from the position's side), carry it backwards
        onto the position, release, back off."""
        P = tuple(self.ref.get("placement") or (0.0, 0.0))
        b = self.b
        field = self.field_robots() or list(self.rob)
        if self.place is None or self.place["P"] != P or self.place["n"] not in self.rob:
            n = min(field, key=lambda k: dist(self.rob[k]["pose"], b))
            self.place = {"P": P, "n": n, "phase": "fetch", "t": self.t, "lost": 0}
        pl = self.place
        n = pl["n"]
        r = self.rob[n]
        rp = r["pose"]
        out = []
        self.dbg = dict(place=pl["phase"], n=n, at=[round(c, 2) for c in rp], ball=[round(c, 2) for c in b],
                        P=list(P), beam=r.get("ball_in_beam"))
        if pl["phase"] in ("fetch", "carry"):
            if pl["phase"] == "fetch" or "u" not in pl:
                u = unit(b[0] - P[0], b[1] - P[1]) if dist(b, P) > 0.12 else unit(b[0] - rp[0], b[1] - rp[1])
                pl["u"] = u
            u = pl["u"]
            th = math.atan2(u[1], u[0])
            if r.get("ball_in_beam"):
                pl["phase"], pl["lost"] = "carry", 0
                c = (P[0] - FRONT * u[0], P[1] - FRONT * u[1])
                ball_now = (rp[0] + FRONT * math.cos(rp[2]), rp[1] + FRONT * math.sin(rp[2]))
                out.append({"type": "dribble", "entity": str(n), "rpm": 12000.0})
                if dist(ball_now, P) < 0.04:
                    pl["phase"], pl["t_rel"] = "release", self.t
                    out.append(self.move(n, rp[:2], th, 0.5, force=True))
                else:
                    out.append(self.move(n, c, th, 0.9 if dist(ball_now, P) > 0.4 else 0.4, force=True))
                return out + self.others_clear(n, P)
            if pl["phase"] == "carry":
                pl["lost"] += 1
                if pl["lost"] > 4:
                    pl["phase"] = "fetch"
            out.append({"type": "dribble", "entity": str(n), "rpm": 12000.0})
            a = (b[0] - 0.22 * u[0], b[1] - 0.22 * u[1])
            w = (rp[0] - b[0], rp[1] - b[1])
            along = -(w[0] * u[0] + w[1] * u[1])
            across = abs(w[0] * u[1] - w[1] * u[0])
            if along > 0.05 and across < 0.05 and abs(wrap(rp[2] - th)) < 0.15:
                out.append(self.move(n, (b[0] - 0.06 * u[0], b[1] - 0.06 * u[1]), th, 0.5, force=True))
            else:
                if dist(rp, b) < 0.6:
                    a = self.orbit(b, rp, u, a)
                out.append(self.move(n, self.detour(n, a, ball=dist(rp, b) >= 0.6), th, 2.0 if dist(rp, a) > 0.5 else 1.0))
            return out + self.others_clear(n, P)
        u = pl["u"]
        th = math.atan2(u[1], u[0])
        if pl["phase"] == "release":
            out.append({"type": "dribble", "entity": str(n), "rpm": 0.0})
            if self.t - pl["t_rel"] > 0.6:
                pl["phase"] = "back"
            return out + self.others_clear(n, P)
        if pl["phase"] == "back" and dist(b, P) > 0.09 and math.hypot(*self.bv) < 0.1:
            pl["phase"] = "fetch"                       # it rolled off the position: fetch it again
            return out + self.others_clear(n, P)
        own_fk = (self.ref.get("next_command") or [None, None]) == ["FREE_KICK", "us"]
        back = 0.25 if own_fk else 0.75
        q = (P[0] - (FRONT + back) * u[0], P[1] - (FRONT + back) * u[1])
        out.append(self.move(n, q, th, 0.25 if dist(rp, P) < 0.3 else 0.8))
        return out + self.others_clear(n, P)

    def others_clear(self, placer, P):
        out = [] if placer == 0 else list(self.keeper(stop=True))
        field = [k for k in self.field_robots() if k != placer]
        jobs = self.assign(self.slot_list(stop=True), field)
        for k, (name, p) in jobs.items():
            p = self.keep_away(p, KEEP_BALL)
            if dist(p, P) < KEEP_BALL:
                u = unit(p[0] - P[0], p[1] - P[1])
                p = (P[0] + u[0] * KEEP_BALL, P[1] + u[1] * KEEP_BALL)
            p = self.legal(p, stop=True)
            out += [self.disarm(k), self.move(k, self.detour(k, p), math.atan2(self.b[1] - p[1], self.b[0] - p[0]),
                                              1.4)]
        return out

    KICKOFF_SPOTS = [(-1.0, 1.3), (-1.0, -1.3), (-0.6, 2.8), (-0.6, -2.8), (-2.6, 0.0), (-2.6, 1.8), (-2.6, -1.8),
                     (-3.6, 0.7), (-3.6, -0.7), (-0.9, 0.0)]

    def kickoff_positions(self, us, go):
        """own half outside the centre circle; ours: the kicker behind the ball for a pass back to the first spot."""
        out = []
        if 0 in self.rob:
            out += [self.disarm(0), self.move(0, (-self.L + 0.12, 0.0), 0.0, 2.0)]
        field = self.field_robots()
        spots = [self.spot(x, y) for x, y in self.KICKOFF_SPOTS]
        spots = [(min(x, -0.3), y) if math.hypot(x, y) >= self.CR + R + 0.15 else
                 (-(self.CR + R + 0.2), y) for x, y in spots]
        slots = [(f"ko{i}", p) for i, p in enumerate(spots)]
        kicker = None
        if us and field:
            recv = slots[0][1]
            u = unit(recv[0], recv[1])
            kp = (-0.24 * u[0], -0.24 * u[1])
            kicker = self.restart_kicker if self.restart_kicker in field else \
                min(field, key=lambda k: dist(self.rob[k]["pose"], kp))
            self.restart_kicker = kicker
            th = math.atan2(u[1], u[0])
            if go:
                out += self.strike(kicker, (0.0, 0.0), recv, 2.4, "flat", vcap=1.5)
                r = self.rob[kicker]
                self.dbg = dict(kicker=kicker, pose=[round(c, 3) for c in r["pose"]], beam=r.get("ball_in_beam"),
                                armed=r.get("kicker_armed"), charge=r.get("kicker_charge"), cmds=out[-2:])
            else:
                out += [self.disarm(kicker), self.move(kicker, self.detour(kicker, kp), th, 1.4)]
        rest = [k for k in field if k != kicker]
        jobs = self.assign(slots, rest)
        for k, (name, p) in jobs.items():
            out += [self.disarm(k), self.move(k, self.detour(k, p), 0.0, 2.0)]
        return out

    def penalty(self, us, live):
        """a penalty kick (also the shoot-out): ours: a knock towards the goal, then a shot; theirs: the keeper on
        its line, everybody else 1 m behind the ball."""
        b = self.b
        out = []
        field = self.field_robots()
        if us:
            if self.pen is None:
                cand = field or list(self.rob)
                self.pen = {"n": min(cand, key=lambda k: dist(self.rob[k]["pose"], b)), "knocked": False, "mark": b,
                            "us": True}
            n = self.pen["n"]
            others = [k for k in self.rob if k != n]
            behind_x = self.pen["mark"][0] - 1.35
            for i, k in enumerate(sorted(others)):
                if k == 0 and b[0] > -self.L + 2.0:
                    p = (-self.L + 0.12, 0.0)
                else:
                    y = ((i % 6) - 2.5) * 0.45 * self.sy
                    p = (max(-self.L + self.DD + 0.3, behind_x - 0.35 * (i // 6)), y)
                    if p[0] > behind_x:
                        p = (behind_x, y)
                out += [self.disarm(k), self.move(k, self.detour(k, p), 0.0, 2.0)]
            if n not in self.rob:
                return out
            goal = (self.L, 0.0)
            if not live:
                out += [self.disarm(n), self.move(n, (b[0] - 0.35, b[1]), 0.0, 1.5)]
                return out
            if dist(b, goal) > 3.2 and math.hypot(*self.bv) < 0.3 and not self.pen["knocked"]:
                out += self.strike(n, b, goal, 3.0, "flat", vcap=1.5)
            elif math.hypot(*self.bv) > 0.6 and dist(b, goal) > 2.0:
                self.pen["knocked"] = True
                p = (b[0] - 0.4, b[1])
                out += [self.disarm(n), self.move(n, p, 0.0, 2.0)]
            else:
                self.pen["knocked"] = True
                keeper = min(self.opp, key=lambda o: dist(o, goal)) if self.opp else (self.L, 0.0)
                y = (self.GW / 2 - 0.17) * (-1.0 if keeper[1] > 0 else 1.0)
                out += self.strike(n, b, (self.L + 0.05, y), SHOT_V, "flat", vcap=1.5)
            return out
        # theirs: our keeper on the goal line, everybody else 1 m behind the mark (towards the other goal)
        if self.pen is None:
            self.pen = {"mark": b, "us": False}
        mark = self.pen["mark"]
        if 0 in self.rob:
            y = 0.0
            if live and self.bv[0] < -0.3:
                tt = (-self.L - b[0]) / self.bv[0]
                if 0 < tt < 3.0:
                    y = b[1] + self.bv[1] * tt
            elif live:
                y = b[1] * 0.3
            y = max(-(self.GW / 2 - 0.1), min(self.GW / 2 - 0.1, y))
            out += [self.disarm(0), self.move(0, (-self.L + 0.04, y), 0.0, 3.0)]
        behind_x = mark[0] + 1.35
        for i, k in enumerate(sorted(field)):
            y = ((i % 5) - 2.0) * 0.5 * self.sy
            p = (min(self.L - self.DD - 0.45, behind_x + 0.35 * (i // 5)), y)
            if p[0] < behind_x:
                p = (min(self.L - 0.2, behind_x), y)
            out += [self.disarm(k), self.move(k, self.detour(k, p), math.pi, 2.0)]
        return out
