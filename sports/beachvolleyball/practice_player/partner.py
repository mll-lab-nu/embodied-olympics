"""Beach volleyball's practice partner: the black-box practice player (sport.toml [devworld.practice_player]; decided 10-21).

A player program of its own, written for practice only: none of the scripted pair's levels (scripted.py), not the
reference player (builtin_players.py, lowlevel/reference) and not the platform's planner or stroke library (plan.py,
navigate.py, tactics.py, strokes.py); it imports none of them and copies nothing from them. It runs in its own
container next to a seat's practice service (core/practice_player.py serves it) and plays one side of a practice world (opponent
"practice_player") through the player's interface only: its side's observation (the whitelisted state + the camera tiles) and
/spec, and the low level's commands under open robot control, as a duel's other seat (joints rows for the waist and
arms, walk for FALCON on the legs). No ground truth, no simulator import.

  eyes      partner_eyes.py: the yellow ball in its tiles, a ray per camera, its own flight fit (drag, the wind)
  body      partner_body.py: its own kinematics of the G1's arms from /spec robot, the toss, the swings
  strokes   partner_strokes.json: its own swings (a windup posture, then each joint along a minimum-jerk curve of its
            own duration and delay; found by its author's own search), each with the palm's fast moments measured once
            in the physics (screen/practice_player_tables.py, offline): where the palm's face is, its normal, its velocity and its
            effective mass, k steps after the swing starts, in the robot's frame (x forward, y left from the pelvis, z
            up from the ground)
  return    one touch over the net, as a beginner plays: of the measured palm moments, the one that meets the ball's
            predicted path at a control step (stance = the ball's point less the palm's offset, facing the net or up
            to 0.3 rad either side),
            whose ball (the finite-mass impact law) clears the net and lands in the far court, that the nearer robot
            can walk to in time; it walks there (its own law on FALCON's velocity command), winds up, swings on time;
            the other robot keeps clear; both then go back to their spots
  serve     its own underhand serve with the left arm (the ball rests on the left palm): the palm, the ball on it,
            moves to where its recipe starts, raises the ball and brakes (the ball lifts off), the arm winds up and
            swings through it (a recipe searched in the physics with the right arm, mirrored, so that the service
            rises over 4 m and comes down beyond 3 m: its recipe's, safe under any service rule)

    Partner(spec, seat, seed=0, lead=None).act(view) -> one low-level command or None   (core/local.py's interface)

lead = the control steps from an observation to its act's effect (default: /spec action layer_delay_steps; core 0.5.0:
an act received at r takes effect at r + L). numpy + Pillow only."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import partner_body as body
import partner_eyes as eyes

DT = 0.01
HALF_L, HALF_W, NET_TOP = 4.2, 2.1, 1.56         # /spec court and net
FACE = 0.026                                     # m: the palm box's half thickness (the face off its centre)
BASE = (2.65, 0.55)                              # m: the spots it waits on (off the net, either side): where a
                                                 # service coming down 2-3.5 m off the net is played
SPEED = (0.8, 0.5, 1.0)                          # its walking commands at most (vx, vy, wz; /spec walker command_max)
KP = [400.0] * 3 + [300.0, 300.0, 300.0, 300.0, 100.0, 60.0, 60.0] * 2   # its joints' gains (waist, arms: the G1
KD = [10.0] * 3 + [6.0, 6.0, 6.0, 6.0, 2.0, 1.0, 1.0] * 2              # body's servo gains, which it was tuned at; a
                                                 # command without gains gets Unitree's softer deployment gains)
LAG = 0.35                                       # s: FALCON's lag it walks ahead of (its stopping distance)
STILL = 0.15                                     # s: it stands still this long before a swing (as measured)
TURNS = (0.0, -0.15, 0.15, -0.3, 0.3)                # rad: its facings off the net when it plays a ball
AIM = ((1.75, 3.15), (-1.05, 1.05))              # m: where its returns should land (off the net, across): one spot
                                                 # a rally, drawn from these ranges
SETTLE_S = 1.5                                   # s: after the whistle before its serve (the robots settle; as found)
MOVE_S, SETTLE_ROWS = 0.5, 20                    # s, control steps: the left palm to the recipe's start, held there
TABLES = Path(__file__).resolve().with_name("partner_strokes.json")


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Stroke:
    """A measured swing of the right arm (the left arm's: mirrored) and its palm moments."""

    def __init__(self, d: dict, side: str):
        m = body.MIRROR if side == "left" else np.ones(7)
        self.name, self.side = d["name"] + ("_l" if side == "left" else ""), side
        rec = d["rec"]
        self.windup = int(round(rec["windup_s"] / DT))
        self.hold = int(round(rec["hold_s"] / DT))
        self.q_w, self.q_e = np.asarray(rec["q_w"], float) * m, np.asarray(rec["q_e"], float) * m
        self.T, self.delay = np.asarray(rec["T"], float), np.asarray(rec["d"], float)
        c = np.asarray(d["contacts"], float).reshape(-1, 11)
        flip = np.array([1.0, -1.0, 1.0]) if side == "left" else np.ones(3)
        self.k = c[:, 0].astype(int)
        self.p, self.n, self.v, self.m = c[:, 1:4] * flip, c[:, 4:7] * flip, c[:, 7:10] * flip, c[:, 10]

    def rows(self, q_from, n_wait: int, n_wind: int, n_hold: int, rest, after: int = 60):
        """The arm's rows: hold q_from n_wait steps, wind up over n_wind, hold, swing, brake, back to rest."""
        Qw, Vw = body.hermite(q_from, np.zeros(7), self.q_w, np.zeros(7), max(n_wind, 1) * DT, max(n_wind, 1))
        Qs, Vs = body.swing_rows(self.q_w, self.q_e, self.T, self.delay, 35)
        Qb, Vb = body.hermite(Qs[-1], Vs[-1], Qs[-1] + Vs[-1] * 0.06, np.zeros(7), 0.12, 12)
        Qr, Vr = body.hermite(Qb[-1], np.zeros(7), np.asarray(rest, float), np.zeros(7), after * DT, after)
        Q = np.vstack([np.tile(q_from, (n_wait, 1)), Qw, np.tile(self.q_w, (n_hold, 1)), Qs, Qb, Qr])
        V = np.vstack([np.zeros((n_wait, 7)), Vw, np.zeros((n_hold, 7)), Vs, Vb, Vr])
        return Q, V


class Partner:
    def __init__(self, spec: dict, seat: str, seed: int = 0, lead: int | None = None):
        act = spec.get("action") or {}
        self.lead = int(lead if lead is not None else int(act.get("layer_delay_steps") or 0))
        self.spec = spec
        self.eyes = eyes.Eyes(spec)
        self.flight = eyes.Flight(spec)
        self.track = eyes.Track(self.flight)
        self.r = self.flight.r
        oc = spec.get("open_control") or {}
        rng = np.asarray(oc.get("range_rad") or [j["range"] for j in spec["robot"]["joints"]], float)
        self.lo, self.hi = rng[12:29, 0], rng[12:29, 1]
        self.vmax = np.asarray(oc.get("speed_rad_s") or [j["speed_rad_s"] for j in spec["robot"]["joints"]],
                               float)[12:29]
        self.rng = np.random.default_rng(int(seed) * 7919 + (1 if seat == "B" else 0))
        tables = json.loads(TABLES.read_text())
        self.strokes = [Stroke(d, side) for d in tables["returns"] for side in ("right", "left")]
        self.serve_rec = tables["serve"]
        self.arm = {s: body.Arm(spec["robot"]["arm_chain"][s], s) for s in ("left", "right")}
        stand = spec["robot"]["stand"]
        self.rest = {"left": stand[15:22], "right": stand[22:29]}
        self.rally = None
        self.last_walker = None
        self.log: list = []
        self.serve_seen = None                    # the opponents' last service's path (x, y times our half's sign)
        self.serve_now = None                     # this one's (its estimate from the most frames)
        self._new_rally(None)

    # ------------------------------------------------------------------ bookkeeping
    def _new_rally(self, key):
        if getattr(self, "serve_now", None) is not None:
            self.serve_seen, self.serve_now = self.serve_now[1:], None
        self.rally = key
        self.track.reset()
        self.plan = None                          # the return under way: {robot, stroke, i, k_c, stance, yaw, sent}
        self.served = False
        self.hits = 0
        self.aim = (float(self.rng.uniform(*AIM[0])), float(self.rng.uniform(*AIM[1])))
        self.last_hitter = None                   # our robot that touched the ball last (9.3.4)
        self.chasing = None                       # our robot walking towards the ball with no swing planned yet
        self.late = None                          # the stance it heads for then (diagnostics)
        self.walks: dict = {}                     # robot -> (step, last walk command)

    def _yaw0(self, h):
        return math.pi if h > 0 else 0.0

    # ------------------------------------------------------------------ one decision
    def act(self, view):
        try:
            return self._act(view)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:   # a bad estimate: no act this time
            self.log = self.log[-200:] + [{"error": repr(exc)}]
            self.track.reset()
            return None

    def _act(self, view):
        st = view.get("state") or {}
        robots = st.get("robots") or {}
        if st.get("world") not in (None, "running") or not robots:
            return None
        k = int(st.get("step") or round(float(st.get("time_s", 0.0)) / DT))
        k_eff = k + self.lead
        h = int(st.get("half") or 1)
        if st.get("situation") == "between_rallies":
            if self.rally is not None:
                self._new_rally(None)
            return None
        key = ((st.get("score") or {}).get("you"), (st.get("score") or {}).get("opponent"))
        if key != self.rally:
            self._new_rally(key)
        if int(st.get("your_hits") or 0) != self.hits:   # our touch: the ball's flight changed
            self.hits = int(st.get("your_hits") or 0)
            self.last_hitter = self.plan["robot"] if self.plan is not None and self.hits else None
            self.track.reset()
            self.plan = None
        holding = any(r.get("holding_ball") for r in robots.values())
        if not holding:
            self._see(view, k)
        cmds = []
        self.chasing = None
        if st.get("situation") == "service" and st.get("serving") and st.get("server") in robots:
            cmds += self._serve(st, robots, st["server"], k_eff, h)
        elif st.get("situation") == "rally":
            cmds += self._play(st, robots, k, k_eff, h)
        cmds += self._spots(st, robots, k, h)
        cmds = [c for c in cmds if c is not None]
        if len(cmds) > 1 and cmds[0].get("type") == "walk":      # walks take turns (the robot that walked last waits),
            hitter = self.plan["robot"] if self.plan is not None else self.chasing      # but the hitter's go first
            cmds.sort(key=lambda c: (c.get("entity") != hitter, c.get("entity") != hitter and
                                     c.get("type") == "walk" and c.get("entity") == self.last_walker))
        if not cmds:
            return None
        c = cmds[0]
        if c.get("type") == "walk":                # (the walks it has sent: a robot's next one when it changes)
            self.last_walker = c.get("entity")
            self.walks[c["entity"]] = (k, c["v"])
        self.log = self.log[-200:] + [{"k": k, "cmd": c.get("type"), "e": c.get("entity")}]
        return c

    # ------------------------------------------------------------------ perception
    def _see(self, view, k):
        near = None
        if self.track.est is not None:
            t0, p, v, w = self.track.est[:4]
            P, _ = self.flight.run(p, v, k * DT - t0, wind=w)
            near = P[-1]
        rays = self.eyes.look(view, near)
        self.track.add(k * DT, rays)
        if rays:
            self.track.solve(least=3)

    def _path(self, k):
        """The ball's predicted path from now: (times from now, positions, velocities), or None."""
        if self.track.est is None:
            return None
        t0, p, v, w = self.track.est[:4]
        if k * DT - t0 > 0.35:                    # an old estimate (the ball lost) predicts nothing
            return None
        P, V = self.flight.run(p, v, k * DT - t0, wind=w)
        t, P2, V2 = self.flight.path(P[-1], V[-1], 3.0, wind=w)
        return t, P2, V2

    # ------------------------------------------------------------------ the service
    def _serve(self, st, robots, e, k_eff, h):
        """Its serve, from exactly SETTLE_S after the whistle (the toss is then the one searched): the toss, the windup,
        the swing and the arm back to rest in one command, held until that step."""
        clock = st.get("service_clock_s")
        rob = robots[e]
        if self.served or clock is None or not rob.get("holding_ball"):
            return []
        whistle = int(round((float(st["time_s"]) - (5.0 - float(clock))) / DT))
        n_wait = whistle + int(round(SETTLE_S / DT)) - k_eff
        if n_wait > 12:                           # it stands still (no stepping) until its toss
            return [self._walk(e, rob, (rob["x"], rob["y"]), rob["yaw"], k_eff, stop=True)]
        self.served = True
        Q, V = self.serve_rows(rob, max(n_wait, 0))
        return [self._joints(e, Q, V)]

    def serve_rows(self, rob, n_wait: int = 0):
        """The serve's rows (17 targets each: the right arm held), n_wait steps from now: the left arm to the recipe's
        start and the waist turned to its aim (MOVE_S, the ball resting on the palm), held SETTLE_ROWS, then the toss,
        the windup, the swing and back to rest (the recipe found for the right arm, mirrored; waist: the turn that
        sends it down the court). (Q, QD)."""
        rec, M = self.serve_rec, body.MIRROR
        tp, tR = body.trunk(rob)
        q17 = np.asarray(rob.get("targets", rob["joints"])[12:29], float)
        start, q_w, q_e = (np.asarray(rec[k], float) * M for k in ("start", "q_w", "q_e"))
        nm = int(round(MOVE_S / DT))
        Qm, Vm = body.hermite(q17[3:10], np.zeros(7), start, np.zeros(7), nm * DT, nm)
        Qt, Vt, _ = body.toss_rows(self.arm["left"], start, tp, tR, rec["toss_h"], settle=0)
        nw = max(1, int(round(rec["windup_s"] / DT)))
        Qw, Vw = body.hermite(Qt[-1], np.zeros(7), q_w, np.zeros(7), nw * DT, nw)
        nh = int(round(rec["hold_s"] / DT)) + int(rec.get("extra", 0))
        Qs, Vs = body.swing_rows(q_w, q_e, rec["T"], rec["d"], 35)
        Qb, Vb = body.hermite(Qs[-1], Vs[-1], Qs[-1] + Vs[-1] * 0.06, np.zeros(7), 0.12, 12)
        Qr, Vr = body.hermite(Qb[-1], np.zeros(7), np.asarray(self.rest["left"], float), np.zeros(7), 0.6, 60)
        Q7 = np.vstack([np.tile(q17[3:10], (n_wait, 1)), Qm, np.tile(start, (SETTLE_ROWS, 1)), Qt, Qw,
                        np.tile(q_w, (nh, 1)), Qs, Qb, Qr])
        V7 = np.vstack([np.zeros((n_wait, 7)), Vm, np.zeros((SETTLE_ROWS, 7)), Vt, Vw, np.zeros((nh, 7)), Vs, Vb, Vr])
        Q = np.tile(q17, (len(Q7), 1))
        V = np.zeros_like(Q)
        Q[:, 3:10], V[:, 3:10] = Q7, V7
        Qy, Vy = body.hermite(q17[:1], np.zeros(1), np.array([rec.get("waist", 0.0)]), np.zeros(1), nm * DT, nm)
        Q[n_wait:, 0], V[n_wait:n_wait + nm, 0] = rec.get("waist", 0.0), Vy[:, 0]
        Q[n_wait:n_wait + nm, 0] = Qy[:, 0]
        return Q, V

    # ------------------------------------------------------------------ the rally
    def _play(self, st, robots, k, k_eff, h):
        path = self._path(k)
        if path is None:
            return []
        t, P, V = path
        land = P[-1]
        ours = land[0] * h > -0.3                 # it comes down on our half (or at the net)
        if ours and not st.get("serving") and self.hits == 0 and self.last_hitter is None and \
                self.serve_now is None and self.track.est[5] >= 6:
            flip = np.array([h, h, 1.0])          # the service's path once well seen (still high), in our half's frame
            self.serve_now = (self.track.est[5], P * flip, V * flip)
        if not ours or int(st.get("your_hits") or 0) >= 3:
            self.plan = None
            return []
        if abs(land[0]) > HALF_L + 0.5 or abs(land[1]) > HALF_W + 0.5:
            if int(st.get("your_hits") or 0) == 0:   # the opponents' ball going out: let it
                self.plan = None
                return []
        if self.plan is not None and self.plan.get("sent"):          # the swing is on its way: as planned
            return self._follow(robots, k, k_eff, h)
        plan = self._choose(robots, path, k, k_eff, h)
        if plan is None:
            if self.plan is not None:
                return self._follow(robots, k, k_eff, h)
            late = self.late = self._choose(robots, path, k, k_eff, h, late=True)
            if late is None:
                return self._chase(robots, path, k, h)
            e, s = late["robot"], late["stroke"]
            rob = robots[e]
            if late["k_start"] - k_eff <= s.windup + s.hold + 3:    # time to swing: from where it will stand
                here = np.array([rob["x"], rob["y"]]) + np.array([rob.get("vx", 0.0), rob.get("vy", 0.0)]) * LAG
                now = self._choose({e: rob}, path, k, k_eff, h,
                                   at=(e, here, wrap(rob["yaw"] + float(rob.get("wz", 0.0)) * LAG)))
                if now is not None:
                    self.plan = now
                    return self._follow(robots, k, k_eff, h)
            self.chasing = e                      # heading for a stance it may still reach
            return [self._walk(e, rob, late["stance"], late["yaw"], k)]
        self.plan = plan
        return self._follow(robots, k, k_eff, h)

    def _choose(self, robots, path, k, k_eff, h, at=None, late=False):
        """The best measured palm moment (robot, stroke, contact) that meets the ball's path and returns it;
        at = (robot, where it will stand, its facing): only stances within 10 cm of there (the swing about to be sent);
        late: also the ones it cannot walk to in time (where to head for)."""
        t, P, V = path
        top = int(np.argmax(P[:, 2]))
        td, Pd, Vd = t[top:], P[top:], V[top:]
        if len(td) < 3:
            return None
        zs = Pd[::-1, 2]
        best = None
        for e, rob in robots.items():
            if rob.get("fallen") or (e == self.last_hitter and len(robots) > 1) or (at is not None and e != at[0]):
                continue
            here = np.array([rob["x"], rob["y"]]) if at is None else np.asarray(at[1], float)
            for s in self.strokes:
                hc = s.p[:, 2] + s.n[:, 2] * (self.r + FACE)        # the ball's centre height at each moment
                tc = np.interp(hc, zs, td[::-1], left=np.nan, right=np.nan)
                ok = np.isfinite(tc)
                if not ok.any():
                    continue
                idx = np.flatnonzero(ok)
                k_start = np.round((tc[idx] / DT + k) - s.k[idx]).astype(int)
                tc = (k_start + s.k[idx] - k) * DT             # the ball where it is at the moment's control step
                Bc = np.stack([np.interp(tc, t, P[:, j]) for j in range(3)], 1)
                Vc = np.stack([np.interp(tc, t, V[:, j]) for j in range(3)], 1)
                level = np.abs(Bc[:, 2] - hc[idx]) < 0.05
                for turn in (TURNS if at is None else (wrap(at[2] - self._yaw0(h)),)):
                    yaw = self._yaw0(h) + turn
                    R = rotz(yaw)
                    off = (s.p[idx] + s.n[idx] * (self.r + FACE)) @ R.T
                    stance = Bc[:, :2] - off[:, :2]
                    n_w, v_w = s.n[idx] @ R.T, s.v[idx] @ R.T
                    c = 1.6 * s.m[idx] / (s.m[idx] + 0.27)
                    un = np.einsum("ij,ij->i", v_w - Vc, n_w)
                    vout = Vc + (c * un)[:, None] * n_w
                    walk = np.linalg.norm(stance - here, axis=1)
                    d_r = (stance - here) @ rotz(rob["yaw"])[:2, :2]      # in the robot's frame: sideways is slow
                    t_walk = 0.3 + 3.5 * np.max(np.abs(d_r), axis=1) + abs(wrap(yaw - rob["yaw"])) / 0.8   # measured
                    t_walk = np.where(walk < 0.06, abs(wrap(yaw - rob["yaw"])) / 0.8, t_walk + STILL)
                    time_ok = (k_start - k_eff) * DT >= np.maximum(t_walk, (s.windup + s.hold) * DT * 0.6)
                    if at is not None:
                        time_ok = (walk < 0.10) & (k_start - k_eff >= 8)
                    elif late:
                        time_ok = k_start - k_eff >= 8
                    in_half = (stance[:, 0] * h > 0.5) & (np.abs(stance[:, 0]) < HALF_L + 2.0) & \
                              (np.abs(stance[:, 1]) < HALF_W + 1.5)
                    good = time_ok & in_half & (un > 0) & level
                    if not good.any():
                        continue
                    land, net = self._flights(Bc[good], vout[good])
                    tx, ty = -h * self.aim[0], self.aim[1]
                    inside = (land[:, 0] * h < -1.0) & (np.abs(land[:, 0]) < HALF_L - 0.5) & \
                             (np.abs(land[:, 1]) < HALF_W - 0.4) & (net > NET_TOP + self.r + 0.25)
                    if not inside.any():
                        continue
                    gi = np.flatnonzero(good)[inside]
                    score = walk[gi] + 0.3 * np.hypot(land[inside, 0] - tx, land[inside, 1] - ty) + 0.3 * abs(turn)
                    j = int(np.argmin(score))
                    if best is None or score[j] < best[0]:
                        i = int(gi[j])
                        best = (float(score[j]), {"robot": e, "stroke": s, "i": int(idx[i]), "k_start": int(k_start[i]),
                                                  "stance": stance[i], "yaw": yaw, "land": land[inside][j],
                                                  "t_c": float(tc[i]) + k * DT})
        return None if best is None else best[1]

    def _flights(self, p, v):
        """(landing points, heights over the net) of balls from p at v (stacks), with the wind estimate."""
        p, v = p.copy(), v.copy()
        net = np.full(len(p), -1.0)
        for _ in range(150):
            p0 = p.copy()
            u = v - self.flight.wind
            v = v + (eyes.G - self.flight.k * np.linalg.norm(u, axis=1, keepdims=True) * u) * 0.02
            p = p + v * 0.02
            cross = (p0[:, 0] * p[:, 0] <= 0) & (net < 0)
            net[cross] = 0.5 * (p0[cross, 2] + p[cross, 2])
            if (p[:, 2] < self.r).all():
                break
        return p, net

    def _follow(self, robots, k, k_eff, h):
        """The return under way: the hitter walks to its stance, stands, winds up and swings on time."""
        pl = self.plan
        e, s = pl["robot"], pl["stroke"]
        rob = robots[e]
        out = []
        n_pre = pl["k_start"] - k_eff               # rows before the swing (row 0 at the step after the effect)
        need = s.windup + s.hold
        if not pl.get("sent") and n_pre <= need + 3:
            here = np.array([rob["x"], rob["y"]]) + np.array([rob.get("vx", 0.0), rob.get("vy", 0.0)]) * LAG
            yaw = wrap(rob["yaw"] + float(rob.get("wz", 0.0)) * LAG)
            off = (np.linalg.norm(here - pl["stance"]), abs(wrap(yaw - pl["yaw"])))
            if off[0] < 0.25:                     # matched again to where it will stand and how it faces
                again = self._choose({e: rob}, self._path(k), k, k_eff, h, at=(e, here, yaw)) \
                    if self._path(k) is not None else None
                if again is not None and again["stroke"].windup + again["stroke"].hold <= again["k_start"] - k_eff + 3:
                    self.plan = pl = again
                    s, n_pre = pl["stroke"], pl["k_start"] - k_eff
                    off = (0.0, 0.0)
            if off[0] > 0.12 or off[1] > 0.15:    # not where the swing meets the ball: no swing (yet)
                return [self._walk(e, rob, pl["stance"], pl["yaw"], k)]
            q17 = np.asarray(rob.get("targets", rob["joints"])[12:29], float)
            sl = slice(3, 10) if s.side == "left" else slice(10, 17)
            n_wind = min(s.windup, max(n_pre - 4, 8))
            n_hold = max(n_pre - n_wind, 0)
            Q7, V7 = s.rows(q17[sl], 0, n_wind, n_hold, self.rest[s.side])
            Q = np.tile(q17, (len(Q7), 1))
            V = np.zeros_like(Q)
            Q[:, sl], V[:, sl] = Q7, V7
            pl["sent"] = k_eff
            out.append(self._joints(e, Q, V))
        here = np.array([rob["x"], rob["y"]]) + np.array([rob.get("vx", 0.0), rob.get("vy", 0.0)]) * LAG
        stand = (pl["k_start"] - k_eff) * DT < STILL or (np.linalg.norm(here - pl["stance"]) < 0.06 and
                                                          abs(wrap(rob["yaw"] - pl["yaw"])) < 0.08)   # early
        out.append(self._walk(e, rob, pl["stance"], pl["yaw"], k, stop=stand))
        return out

    def _chase(self, robots, path, k, h):
        """No return reachable yet: the nearer robot walks towards where the ball comes down at 1 m."""
        t, P, V = path
        below = np.flatnonzero((P[:, 2] < 1.0) & (np.arange(len(P)) > np.argmax(P[:, 2])))
        if not len(below):
            return []
        x, y = P[below[0], 0], P[below[0], 1]
        if x * h < 0.5:
            return []
        e = min((e for e in robots if not robots[e].get("fallen")),
                key=lambda e: math.hypot(robots[e]["x"] - x, robots[e]["y"] - y), default=None)
        if e is None:
            return []
        self.chasing = e
        goal = np.array([x + h * 0.45, y + 0.3])  # behind the ball, the right arm's side
        return [self._walk(e, robots[e], goal, self._yaw0(h), k)]

    def _spots(self, st, robots, k, h):
        """Robots with nothing to do go to their spots (the server's partner and the server after the service too)."""
        out = []
        busy = {self.plan["robot"]} if self.plan is not None else ({self.chasing} if self.chasing else set())
        if st.get("situation") == "service" and st.get("serving"):
            return out
        ents = sorted(robots)
        if st.get("situation") == "service" and self.serve_seen is not None:   # receiving: where a swing would meet
            flip = np.array([h, h, 1.0])                                      # their last service
            P, V = self.serve_seen[0] * flip, self.serve_seen[1] * flip
            pl = self._choose(robots, (np.arange(len(P)) * DT, P, V), 0, -1000, h, late=True)
            if pl is not None:
                for e in sorted(ents, key=lambda e: e != pl["robot"]):        # the receiver first
                    if e == pl["robot"]:
                        out.append(self._walk(e, robots[e], pl["stance"], pl["yaw"], k))
                    else:
                        side = -np.sign(pl["stance"][1] or 1.0)
                        out.append(self._walk(e, robots[e], np.array([h * BASE[0], side * BASE[1]]), self._yaw0(h), k))
                return out
        for e in ents:
            if e in busy or robots[e].get("fallen"):
                continue
            side = 1.0 if (len(ents) < 2 or e == ents[0]) else -1.0
            if len(busy) == 1:                    # the hitter's partner: away from it
                other = robots[next(iter(busy))]
                side = -1.0 if other["y"] > 0 else 1.0
            goal = np.array([h * BASE[0], side * BASE[1] * (1 if h > 0 else -1)])
            out.append(self._walk(e, robots[e], goal, self._yaw0(h), k))
        return out

    # ------------------------------------------------------------------ commands
    def _walk(self, e, rob, goal, yaw, k, stop=False):
        """Its walking law: towards goal (pelvis x, y) ahead of FALCON's lag, slower near it, turning to yaw; stop:
        standing still (no stepping, no turning); a new command only when it changes (or every 0.5 s)."""
        cmd = [0.0, 0.0, 0.0]
        if not stop:
            p = np.array([rob["x"], rob["y"]])
            v = np.array([rob.get("vx", 0.0), rob.get("vy", 0.0)])
            err = np.asarray(goal, float) - (p + v * LAG)
            d = float(np.linalg.norm(err))
            vw = np.zeros(2) if d < 0.04 else err / d * min(max(3.0 * d, 0.3), 0.8)
            vr = rotz(rob["yaw"])[:2, :2].T @ vw
            dy = wrap(yaw - rob["yaw"] - float(rob.get("wz", 0.0)) * LAG)       # ahead of the turn's lag too
            wz = 0.0 if abs(dy) < 0.05 else float(np.clip(2.5 * dy, -SPEED[2], SPEED[2]))
            if abs(wz) < 0.3 and abs(dy) > 0.1:      # (the walker ignores a slower turn while it stands)
                wz = math.copysign(0.3, wz)
            cmd = [round(float(np.clip(vr[0], -SPEED[0], SPEED[0])), 3),
                   round(float(np.clip(vr[1], -SPEED[1], SPEED[1])), 3), round(wz, 3)]
        last = self.walks.get(e)
        if last is not None and np.max(np.abs(np.subtract(last[1], cmd))) < 0.06 and k - last[0] < 30:
            return None
        return {"type": "walk", "entity": e, "v": cmd}

    def _joints(self, e, Q, V):
        Q = np.clip(Q, self.lo, self.hi)
        V = np.clip(V, -self.vmax, self.vmax)
        return {"type": "joints", "entity": e, "q": Q[:300].round(4).tolist(), "qd": V[:300].round(3).tolist(),
                "kp": KP, "kd": KD}

    def on_reply(self, reply):
        self.log = self.log[-200:] + [{"reply": reply}]

    def review(self, reply):
        return "practice partner", "practice partner: same policy"
