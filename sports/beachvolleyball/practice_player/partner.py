"""Beach volleyball's practice partner: the black-box practice player (sport.toml [devworld.practice_player]; decided 10-21).

A player program of its own, written for practice only: none of the scripted pair's levels (scripted.py), not the
reference player (builtin_players.py, lowlevel/reference) and not the platform's planner or stroke library (plan.py,
navigate.py, tactics.py, strokes.py); it imports none of them and copies nothing from them. It runs in its own
container next to a seat's practice service (core/practice_player.py serves it) and plays one side of a practice world (opponent
"practice_player") through the player's interface only: its side's observation (the whitelisted state + the camera tiles) and
/spec, and the low level's commands under open robot control, as a duel's other seat. No walking policy is given
([seat.low] policies = [], as a seat's): every command is joints with all 29 targets, the legs held in its own stance
at its own gains (the platform's gains alone let a robot fall within about 1.3 s), so its robots stand where they are
placed and never step. No ground truth, no simulator import.

  eyes      partner_eyes.py: the yellow ball in its tiles, a ray per camera, its own flight fit (drag, the wind)
  body      partner_body.py: its own kinematics of the G1's arms from /spec robot, the toss, the swings
  strokes   partner_strokes.json: its own swings (a windup posture, then each joint along a minimum-jerk curve of its
            own duration and delay; found by its author's own search) and serves, each swing with the palm's fast
            moments measured once in the physics by a robot standing on these legs (screen/practice_player_tables.py,
            offline): where the palm's face is, its normal, its velocity and its effective mass, k steps after the
            swing starts, in the robot's frame (x forward, y left from the pelvis, z up from the ground)
  stand     after every placement (each rally's start, a stand-up after a fall) the robot's first command holds the
            legs in STANCE at LEG_KP / LEG_KD; every later command carries the same legs
  wind      the windsocks read in its head tiles (partner_eyes.Socks) up to SOCK_READS reads: the median of the
            reads so far is its wind (the socks' mouths at 2 m, about its head camera's height: a sock seen nearly
            level shows little of its heading along the line of sight, and the reads lean that way by 10-35 deg);
            until then a free robot turns its trunk to a sock during the service's wait (the opponents' service: its
            first 1.5 s)
  watch     the robot that will not play the ball (the other one, or the farther from where the ball comes down)
            turns and leans its trunk back to keep the ball in its head camera's view (both cameras feed the eyes)
  return    one touch over the net, as a beginner plays, from where the robot stands: of the measured palm moments,
            the one that meets the ball's predicted path at a control step with the waist turned (the arm's moment
            turned about the pelvis to the ball, up to WAIST_MAX either side; the ball within REACH of the turned
            moment), whose ball (the finite-mass impact law) clears the net and lands in the far court (or falls
            short of that by less than OVER); the waist turns and the arm winds up and holds; at the last act
            before the swing its moment and turn are chosen again from the newest estimate, and it swings
  serve     its own underhand serve with the left arm (the ball rests on the left palm): the palm moves to its
            toss's start, raises the ball and brakes (the ball lifts off); the arm winds up, the waist turning, and
            swings through the ball coming down. Its serves (the toss, the swing's speed, the turn, the windup's
            start) were searched once in the physics from where a server stands, each with a wind table (the toss's
            start moved so that the tossed ball comes down to the contact in that wind; screen/
            practice_player_tables.py, offline: each played from 5 phases of the standing robot's slow sway, which
            moves its ball by up to a metre; the turn and the windup's start retuned for each wind); it plays the one
            landing in most often in the wind it reads (then the one nearest the far court's deep middle), its
            toss's start moved, its turn and windup's start as its table says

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
LEGS = 12                                        # /spec robot joints: the legs first (left 6, right 6)
STANCE = [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2    # rad: its legs (hip pitch, roll, yaw, knee, ankle pitch, roll)
LEG_KP = [800.0, 800.0, 800.0, 1200.0, 320.0, 320.0] * 2   # its legs' gains: 8 x the platform's (/spec
LEG_KD = [40.0, 40.0, 40.0, 80.0, 40.0, 40.0] * 2          # open_control pd), enough to stand through its swings;
                                                           # the damping 20 x: still within 1.5 s of a placement
                                                           # (at 8 x its trunk rocked 1 deg, 1 s a swing, for 3 s)
KP = LEG_KP + [400.0] * 3 + [300.0, 300.0, 300.0, 300.0, 100.0, 60.0, 60.0] * 2   # the waist's and arms' gains: the G1
KD = LEG_KD + [10.0] * 3 + [6.0, 6.0, 6.0, 6.0, 2.0, 1.0, 1.0] * 2              # body's servo gains (its swings' own)
WAIST_MAX = 1.2                                  # rad: the waist turns this far at most either side to meet a ball
WAIST_RATE = 4.0                                 # rad/s: the waist's turn during the windup at most
REACH = 0.08                                     # m: the ball's centre this close to a turned palm moment's
OVER = 0.6                                       # m: a return this far short of a safe one (0.5 m inside the lines,
                                                 # 0.25 m over the net) is still tried: the ball comes down on its
                                                 # half otherwise (its point lost either way)
AIM = ((1.75, 3.15), (-1.05, 1.05))              # m: where its returns should land (off the net, across): one spot
                                                 # a rally, drawn from these ranges
SETTLE_S = 1.5                                   # s: after the whistle before its serve (the robots settle; as found)
MOVE_S, SETTLE_ROWS = 0.5, 20                    # s, control steps: the left palm to its toss's start, held there
SERVE_AIM = 2.6                                  # m: where its serve should land (beyond the net, the middle)
SEND = 12                                        # control steps: a windup is sent this long before it must start
FIRE = 3                                         # control steps: a swing is sent at least this long before it starts
STALE_S = 1.5                                    # s: an estimate of 4 frames or more predicts this long unseen (a high
                                                 # ball leaves the level head cameras' view), a shorter one 0.35 s
LOOK_YAW, LOOK_LEAN = 2.0, 0.35                  # rad: the watcher's waist turns this far at most, leans back this far
GAZE_RATE = 3.0                                  # rad/s: the watcher's waist moves at most this fast
SOCK_READS = 12                                  # windsock reads (views) it gathers: the median of those so far is
                                                 # its wind (4: off by 1.1-1.4 m/s in 3 of 5 seeds, 11-01)
SOCK_LOOK = 3.5                                  # s on the service clock: until then the opponents' server waits, and
                                                 # its free robots may look at a sock (then at the ball)
TABLES = Path(__file__).resolve().with_name("partner_strokes.json")


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def turned(a, x):
    """Rows x (n, 3) each turned about z by its own angle a (n)."""
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1], x[:, 2]], 1)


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


class Toss:
    """A toss: the left palm's start posture (the ball resting on it), its rows (7 angles, their rates) and height."""

    def __init__(self, d: dict):
        self.q, self.Q, self.V = np.asarray(d["q"], float), np.asarray(d["rows"], float), np.asarray(d["qd"], float)
        self.height = float(d.get("height", 0.0))


class Serve:
    """A serve searched in the physics: its toss, its stroke, the waist's turn, the windup's start (steps after the
    toss's start), and its wind table: for each wind (the server's frame: x forward, y left from its pelvis behind
    the end line) the toss's start moved (m, the same frame) that brings the tossed ball down to the contact, the
    turn's and the windup start's change (rad, control steps) with which the serve then lands in most often, how
    often (0-1: a standing robot sways, and the serve with it) and where (the mean)."""

    def __init__(self, d: dict, strokes: dict):
        self.toss, self.stroke = Toss(d["toss"]), strokes[d["stroke"]]
        self.turn, self.k_wind = float(d["turn"]), int(d["k_wind"])
        rows = [(x["wind"], x["shift"], float(x["ok"]), x.get("land") or [0.0, 0.0, 0.0], x.get("turn", 0.0),
                 x.get("k", 0)) for x in d["winds"]]
        self.winds = np.array([r[0] for r in rows], float)
        self.shifts = np.array([r[1] for r in rows], float)
        self.ok = np.array([r[2] for r in rows])
        self.lands = np.array([r[3] for r in rows], float)
        self.turns = np.array([r[4] for r in rows], float)
        self.ks = np.array([r[5] for r in rows], int)


class Partner:
    def __init__(self, spec: dict, seat: str, seed: int = 0, lead: int | None = None):
        act = spec.get("action") or {}
        self.lead = int(lead if lead is not None else int(act.get("layer_delay_steps") or 0))
        self.spec = spec
        self.eyes = eyes.Eyes(spec)
        self.flight = eyes.Flight(spec)
        self.track = eyes.Track(self.flight)
        self.socks = eyes.Socks(spec)
        self.r = self.flight.r
        oc = spec.get("open_control") or {}
        rng = np.asarray(oc.get("range_rad") or [j["range"] for j in spec["robot"]["joints"]], float)
        self.lo, self.hi = rng[:, 0], rng[:, 1]
        self.vmax = np.asarray(oc.get("speed_rad_s") or [j["speed_rad_s"] for j in spec["robot"]["joints"]], float)
        self.rng = np.random.default_rng(int(seed) * 7919 + (1 if seat == "B" else 0))
        tables = json.loads(TABLES.read_text())
        every = [Stroke(d, side) for d in tables["returns"] for side in ("right", "left")]
        self.strokes = [s for s in every if not s.name.startswith("serve")]   # its returns (the serve's swing: serves)
        named = {s.name: s for s in every}
        self.serves = [Serve(d, named) for d in tables.get("serves", [])]
        self.arm = {s: body.Arm(spec["robot"]["arm_chain"][s], s) for s in ("left", "right")}
        stand = spec["robot"]["stand"]
        self.rest = {"left": stand[15:22], "right": stand[22:29]}
        self.rally = None
        self.log: list = []
        self._new_rally(None)

    # ------------------------------------------------------------------ bookkeeping
    def _new_rally(self, key):
        self.rally = key
        self.track.reset()
        self.plan = None                          # the return under way: {robot, stroke, i, k_start, yaw, wound, fired}
        self.served = False
        self.hits = 0
        self.aim = (float(self.rng.uniform(*AIM[0])), float(self.rng.uniform(*AIM[1])))
        self.last_hitter = None                   # our robot that touched the ball last (9.3.4)
        self.standing: set = set()                # robots whose legs it holds since their last placement
        self.busy: dict = {}                      # robot -> the step its serve's swing is through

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
        for e, rob in robots.items():             # a fallen robot is placed again when it is stood up
            if rob.get("fallen") or np.max(np.abs(np.subtract(rob["targets"][:LEGS], STANCE))) > 0.02:
                self.standing.discard(e)
        if int(st.get("your_hits") or 0) != self.hits:   # our touch: the ball's flight changed
            self.hits = int(st.get("your_hits") or 0)
            self.last_hitter = self.plan["robot"] if self.plan is not None and self.hits else None
            self.track.reset()
            self.plan = None
        if not any(r.get("holding_ball") for r in robots.values()):
            self._see(view, k)
        if len(self.socks.reads) < SOCK_READS:   # the wind off the windsocks
            if not self.eyes.heads:
                self.eyes.decode(view)
            still = [e for e, r in robots.items() if np.max(np.abs(np.asarray(r["joint_speeds"][LEGS:LEGS + 3]))) < 0.1]
            n = len(self.socks.reads)
            self.socks.read([(cam, eyes.orange(tile)) for e, cam, tile in self.eyes.heads if e in still])
            if len(self.socks.reads) > n:
                self.flight.wind, self.flight.read = self.socks.wind(), True
        self.eyes.heads = []
        c = None
        if st.get("situation") == "service" and st.get("serving") and st.get("server") in robots:
            c = self._serve(st, robots, st["server"], k_eff, h)
        elif st.get("situation") == "rally":
            c = self._play(st, robots, k, k_eff, h)
        if c is None:                             # else the legs of a robot just placed
            e = next((e for e in sorted(robots) if e not in self.standing and not robots[e].get("fallen")), None)
            if e is not None:
                q = np.asarray(robots[e]["targets"], float)
                c = self._joints(e, q[None, LEGS:], np.zeros((1, 29 - LEGS)))
        if c is None and st.get("situation") == "service" and (
                self.track.est is None or (not st.get("serving") and float(st.get("service_clock_s") or 0.0) > SOCK_LOOK)):
            c = self._look_sock(robots)
        if c is None and st.get("situation") in ("service", "rally"):
            c = self._watch(robots, k, h)
        if c is None:
            return None
        self.standing.add(c["entity"])
        self.log = self.log[-200:] + [{"k": k, "cmd": c.get("type"), "e": c.get("entity"), "rows": len(c["q"])}]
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
        if k * DT - t0 > (STALE_S if self.track.est[5] >= 4 else 0.35):   # an old estimate predicts nothing
            return None
        P, V = self.flight.run(p, v, k * DT - t0, wind=w)
        t, P2, V2 = self.flight.path(P[-1], V[-1], 3.0, wind=w)
        return t, P2, V2

    # ------------------------------------------------------------------ the service
    def _serve(self, st, robots, e, k_eff, h):
        """Its serve, from SETTLE_S after the whistle, in one command (serve_rows); None until then."""
        clock = st.get("service_clock_s")
        rob = robots[e]
        if self.served or clock is None or not rob.get("holding_ball"):
            return None
        whistle = int(round((float(st["time_s"]) - (5.0 - float(clock))) / DT))
        n_wait = whistle + int(round(SETTLE_S / DT)) - k_eff
        if n_wait > 12:                           # it stands until its toss
            return None
        self.served = True
        rows = self.serve_rows(rob, max(n_wait, 0), h)
        if rows is None:
            self.log = self.log[-200:] + [{"serve": "no serve found"}]
            return None
        self.busy[e] = k_eff + rows[2]            # no other command to the server until its swing is through
        return self._joints(e, *rows[:2])

    def serve_plan(self, rob, h):
        """Its serve in the wind it reads (the windsocks): of its serves, the one landing in most often at the 3 winds
        of their tables nearest it (the 3 rows weighted by nearness; to a tenth), of those the one landing nearest
        SERVE_AIM deep in the middle. (serve, the toss's start moved (m, the server's frame x, y), the turn's and
        the windup start's change: the nearest row's) or None."""
        w = (rotz(float(rob["yaw"])).T @ self.flight.wind)[:2]   # the wind in the server's frame
        best = None
        for sv in self.serves:
            d = np.linalg.norm(sv.winds - w, axis=1)
            i3 = np.argsort(d)[:3]
            wt = 1.0 / (d[i3] + 0.2)
            p, good = wt @ sv.ok[i3] / wt.sum(), sv.ok[i3] > 0
            land = wt[good] @ sv.lands[i3][good] / wt[good].sum() if good.any() else None
            miss = 9.0 if land is None else abs(land[0] - (HALF_L + 0.6 + SERVE_AIM)) + abs(land[1])
            key = (-round(float(p), 1), miss)
            if best is None or key < best[0]:
                best = (key, (sv, wt @ sv.shifts[i3] / wt.sum(), float(sv.turns[i3[0]]), int(sv.ks[i3[0]])))
        return None if best is None else best[1]

    def _legal(self, land, net, h):
        return (land[:, 0] * h < -0.5) & (np.abs(land[:, 0]) < HALF_L - 0.6) & (np.abs(land[:, 1]) < HALF_W - 0.5) & \
            (net > NET_TOP + self.r + 0.3)

    def serve_rows(self, rob, n_wait: int, h):
        """The serve's rows (17 targets each), n_wait steps from now (serve_rows_of), or None."""
        pl = self.serve_plan(rob, h)
        if pl is None:
            return None
        sv, shift, dturn, dk = pl
        toss = sv.toss
        if np.linalg.norm(shift) > 0.003:         # the toss from its start moved
            toss = self._toss_from(rob, sv.toss, shift) or toss
        return self.serve_rows_of(np.asarray(rob["targets"][LEGS:29], float), n_wait, toss, sv.stroke,
                                  sv.turn + dturn, sv.k_wind + dk)

    def _toss_from(self, rob, toss, shift):
        """toss with its start moved by shift (the server's frame x, y; the ball on the left palm, the face up within
        0.1 rad: its own IK) and its rows to the same height (partner_body.toss_rows), or None."""
        arm, tp, tR = self.arm["left"], *body.trunk(rob)
        pc, n, *_ = arm.fk(toss.q, tp, tR)
        n = n if n[2] > 0 else -n
        goal = pc + n * (self.r + FACE) + rotz(float(rob["yaw"])) @ np.r_[shift, 0.0]
        q, up = np.asarray(rob["targets"][LEGS + 3:LEGS + 10], float), np.array([0.0, 0.0, 1.0])
        for _ in range(3):
            q, _, _ = arm.ik(goal - up * (self.r + FACE), up, q, tp, tR, iters=80)
        pc, n, *_ = arm.fk(q, tp, tR)
        n = n if n[2] > 0 else -n
        if np.linalg.norm(pc + n * (self.r + FACE) - goal) > 0.01 or n[2] < math.cos(0.1):
            return None
        Q, V, _ = body.toss_rows(arm, q, tp, tR, toss.height, settle=0)
        return Toss({"q": q, "rows": Q, "qd": V, "height": toss.height})

    def serve_rows_of(self, q17, n_wait, ts, s, turn, k_wind):
        """A serve's rows (17 targets each), n_wait steps from now: the left palm (the ball on it) to its toss's
        start (MOVE_S), held SETTLE_ROWS, the toss (its rows); k_wind steps after the toss's start the striking
        arm's windup (the waist turning to `turn`), hold and swing, the arm and the waist back (the left palm back to
        rest after the toss when the right arm strikes). (Q, QD, rows until the swing's end)."""
        nm = int(round(MOVE_S / DT))
        r_toss = n_wait + nm + SETTLE_ROWS
        r_wind = r_toss + k_wind
        r_end = r_wind + s.windup + s.hold + 35 + 12
        n = min(r_end + 60, 300)
        Q, V = np.tile(q17, (n, 1)), np.zeros((n, 17))
        Qm, Vm = body.hermite(q17[3:10], np.zeros(7), ts.q, np.zeros(7), nm * DT, nm)
        r1 = r_toss + len(ts.Q)
        Q[n_wait:n_wait + nm, 3:10], V[n_wait:n_wait + nm, 3:10] = Qm, Vm
        Q[n_wait + nm:, 3:10] = ts.q
        Q[r_toss:r1, 3:10], V[r_toss:r1, 3:10] = ts.Q, ts.V
        Q[r1:, 3:10] = ts.Q[-1]
        if s.side == "right":                     # the tossing palm out of the way
            Qr, Vr = body.hermite(ts.Q[-1], np.zeros(7), np.asarray(self.rest["left"], float), np.zeros(7), 0.4, 40)
            Q[r1:r1 + 40, 3:10], V[r1:r1 + 40, 3:10] = Qr[:max(n - r1, 0)], Vr[:max(n - r1, 0)]
            Q[r1 + 40:, 3:10] = self.rest["left"]
        sl = slice(3, 10) if s.side == "left" else slice(10, 17)
        Qa, Va = s.rows(Q[r_wind, sl].copy(), 0, s.windup, s.hold, self.rest[s.side])
        Q[r_wind:, sl], V[r_wind:, sl] = Qa[:n - r_wind], Va[:n - r_wind]
        w = np.array([turn, 0.0, 0.0])
        Qw, Vw = body.hermite(np.zeros(3), np.zeros(3), w, np.zeros(3), s.windup * DT, s.windup)
        Qb, Vb = body.hermite(w, np.zeros(3), np.zeros(3), np.zeros(3), 0.6, 60)
        r_back = r_wind + s.windup + s.hold + 47
        Q[r_wind:r_wind + s.windup, :3], V[r_wind:r_wind + s.windup, :3] = Qw, Vw
        Q[r_wind + s.windup:, :3] = w
        Q[r_back:, :3], V[r_back:, :3] = Qb[:max(n - r_back, 0)], Vb[:max(n - r_back, 0)]
        return Q, V, r_end

    # ------------------------------------------------------------------ the rally
    def _play(self, st, robots, k, k_eff, h):
        """The return in two commands: the windup (the stroke and the hitter chosen from the estimates so far, the waist
        turned to its moment; then held), and the swing itself, its moment and turn chosen again from the newest
        estimate at the last act before it (the ball near: its estimate at its best)."""
        pl = self.plan
        if pl is not None and pl.get("fired"):
            return None                           # the swing is on its way: as planned
        path = self._path(k)
        if path is not None:                      # (unseen: the plan as it stands)
            land = path[1][-1]
            if land[0] * h <= -0.3 or int(st.get("your_hits") or 0) >= 3:   # not coming down on our half (or the net)
                self.plan = None
                return None
            if (abs(land[0]) > HALF_L + 0.5 or abs(land[1]) > HALF_W + 0.5) and int(st.get("your_hits") or 0) == 0:
                self.plan = None                  # the opponents' ball going out: let it
                return None
            if pl is None or not pl.get("wound"):
                self.plan = self._choose(robots, path, k, k_eff, h) or pl
            else:                                 # wound up: its stroke's moments only, a small turn more
                again = self._choose({pl["robot"]: robots[pl["robot"]]}, path, k, k_eff, h, stroke=pl["stroke"])
                if again is not None:
                    self.plan = dict(again, wound=True)
        pl = self.plan
        if pl is None:
            return None
        s, rob = pl["stroke"], robots[pl["robot"]]
        n_pre = pl["k_start"] - k_eff             # rows before the swing (row 0 at the step after the effect)
        q17 = np.asarray(rob["targets"][LEGS:29], float)
        sl = slice(3, 10) if s.side == "left" else slice(10, 17)
        turn = wrap(pl["yaw"] - rob["yaw"])
        if not pl.get("wound"):
            if n_pre < s.hold + 8:                # too late to wind up
                self.plan = None
                return None
            if n_pre > s.windup + s.hold + SEND:
                return None
            n_wind = min(s.windup, n_pre - s.hold)    # the windup, the waist turned and upright, then held
            Qa, Va = body.hermite(q17[sl], np.zeros(7), s.q_w, np.zeros(7), n_wind * DT, n_wind)
            Qw, Vw = body.hermite(q17[:3], np.zeros(3), np.array([turn, 0.0, 0.0]), np.zeros(3), n_wind * DT, n_wind)
            Q, V = np.tile(q17, (n_wind, 1)), np.zeros((n_wind, 17))
            Q[:, sl], V[:, sl], Q[:, :3], V[:, :3] = Qa, Va, Qw, Vw
            pl["wound"] = True
            return self._joints(pl["robot"], Q, V)
        if n_pre >= FIRE + 10:                    # (the next act comes 10 steps on)
            return None
        n_pre = max(n_pre, 1)                     # the swing: the waist to its turn, then the arm through the ball
        Qw, Vw = body.hermite(q17[:3], np.zeros(3), np.array([turn, 0.0, 0.0]), np.zeros(3), n_pre * DT, n_pre)
        Qs, Vs = body.swing_rows(s.q_w, s.q_e, s.T, s.delay, 35)
        Qb, Vb = body.hermite(Qs[-1], Vs[-1], Qs[-1] + Vs[-1] * 0.06, np.zeros(7), 0.12, 12)
        Qr, Vr = body.hermite(Qb[-1], np.zeros(7), np.asarray(self.rest[s.side], float), np.zeros(7), 0.6, 60)
        Qt, Vt = body.hermite(np.array([turn, 0.0, 0.0]), np.zeros(3), np.zeros(3), np.zeros(3), 0.6, 60)
        n = n_pre + 35 + 12 + 60
        Q, V = np.tile(q17, (n, 1)), np.zeros((n, 17))
        Q[:, sl] = np.vstack([np.tile(s.q_w, (n_pre, 1)), Qs, Qb, Qr])
        V[:, sl] = np.vstack([np.zeros((n_pre, 7)), Vs, Vb, Vr])
        Q[:, :3] = np.vstack([Qw, np.tile([turn, 0.0, 0.0], (47, 1)), Qt])
        V[:, :3] = np.vstack([Vw, np.zeros((47, 3)), Vt])
        pl["fired"] = k_eff
        return self._joints(pl["robot"], Q, V)

    def _choose(self, robots, path, k, k_eff, h, stroke=None):
        """The best measured palm moment (robot, stroke, moment, waist turn) that meets the ball's path from where the
        robot stands and returns it over the net into the far court, or None; stroke: the one wound up already (its
        swing at least 1 step on, the waist turning at most WAIST_RATE until then)."""
        t, P, V = path
        top = int(np.argmax(P[:, 2]))
        td, Pd = t[top:], P[top:]
        if len(td) < 3:
            return None
        zs = Pd[::-1, 2]
        best = None
        for e, rob in robots.items():
            if rob.get("fallen") or e not in self.standing or (e == self.last_hitter and len(robots) > 1) or \
                    self.busy.get(e, -1) > k_eff:
                continue
            here, byaw = np.array([rob["x"], rob["y"]]), float(rob["yaw"])
            waist = float(rob["targets"][LEGS])
            for s in (self.strokes if stroke is None else [stroke]):
                face = s.p + s.n * (self.r + FACE)                 # the ball's centre at each moment (robot frame)
                tc = np.interp(face[:, 2], zs, td[::-1], left=np.nan, right=np.nan)
                idx = np.flatnonzero(np.isfinite(tc))
                if not len(idx):
                    continue
                k_start = np.round((tc[idx] / DT + k) - s.k[idx]).astype(int)
                tc = (k_start + s.k[idx] - k) * DT                 # the ball where it is at the moment's control step
                Bc = np.stack([np.interp(tc, t, P[:, j]) for j in range(3)], 1)
                Vc = np.stack([np.interp(tc, t, V[:, j]) for j in range(3)], 1)
                off, rel = face[idx, :2], Bc[:, :2] - here
                miss = np.abs(np.linalg.norm(rel, axis=1) - np.linalg.norm(off, axis=1))   # turned, along the radius
                yaw = np.arctan2(rel[:, 1], rel[:, 0]) - np.arctan2(off[:, 1], off[:, 0])  # the arm's frame's heading
                turn = (yaw - byaw + math.pi) % (2 * math.pi) - math.pi
                n_pre = k_start - k_eff
                if stroke is None:
                    time_ok = (n_pre >= s.hold + 8) & (np.abs(turn - waist) / WAIST_RATE <= (n_pre - s.hold) * DT)
                else:
                    time_ok = (n_pre >= 1) & (np.abs(turn - waist) <= WAIST_RATE * n_pre * DT + 0.05)
                good = time_ok & (miss < REACH) & (np.abs(turn) <= WAIST_MAX) & \
                    (np.abs(Bc[:, 2] - face[idx, 2]) < 0.05)
                if not good.any():
                    continue
                n_w, v_w = turned(yaw, s.n[idx]), turned(yaw, s.v[idx])
                c = 1.6 * s.m[idx] / (s.m[idx] + 0.27)
                un = np.einsum("ij,ij->i", v_w - Vc, n_w)
                good &= un > 0
                if not good.any():
                    continue
                vout = Vc + (c * un)[:, None] * n_w
                land, net = self._flights(Bc[good], vout[good])
                tx, ty = -h * self.aim[0], self.aim[1]
                over = np.maximum(np.abs(land[:, 0]) - (HALF_L - 0.5), 0) + \
                    np.maximum(np.abs(land[:, 1]) - (HALF_W - 0.4), 0) + \
                    np.maximum(NET_TOP + self.r + 0.25 - net, 0)        # how far it falls short of a safe return
                inside = (land[:, 0] * h < -0.3) & (over < OVER)
                if not inside.any():
                    continue
                gi = np.flatnonzero(good)[inside]
                score = 5.0 * miss[gi] + 0.3 * np.hypot(land[inside, 0] - tx, land[inside, 1] - ty) + \
                    0.2 * np.abs(turn[gi]) + 3.0 * over[inside]
                j = int(np.argmin(score))
                if best is None or score[j] < best[0]:
                    i = int(gi[j])
                    best = (float(score[j]), {"robot": e, "stroke": s, "i": int(idx[i]), "k_start": int(k_start[i]),
                                              "yaw": float(yaw[i]), "land": land[inside][j], "ball": Bc[i],
                                              "t_c": float(tc[i]) + k * DT})
        return None if best is None else best[1]

    def _watch(self, robots, k, h):
        """The watcher's gaze: its waist turned and leaned back so that its head camera points at the ball (where it
        will be in 0.15 s), a new command when the gaze moves by 0.08 rad or more; None without an estimate."""
        path = self._path(k)
        if path is None:
            return None
        t, P, _ = path
        up = [e for e in sorted(robots) if e in self.standing and not robots[e].get("fallen")
              and self.busy.get(e, -1) <= k + self.lead]
        if self.plan is not None:
            up = [e for e in up if e != self.plan["robot"]]
        elif len(up) > 1:                         # the farther from where the ball comes down
            up = sorted(up, key=lambda e: -math.hypot(robots[e]["x"] - P[-1, 0], robots[e]["y"] - P[-1, 1]))
        if not up:
            return None
        e, rob = up[0], robots[up[0]]
        if rob.get("holding_ball"):
            return None
        cam = self.eyes.head_camera(rob)
        d = P[min(15, len(P) - 1)] - cam.o
        q17 = np.asarray(rob["targets"][LEGS:29], float)
        yaw = float(np.clip(wrap(math.atan2(d[1], d[0]) - rob["yaw"]), -LOOK_YAW, LOOK_YAW))
        lean = float(np.clip(-math.atan2(d[2], math.hypot(d[0], d[1])) + 0.15, -LOOK_LEAN, 0.0))
        goal = np.array([yaw, 0.0, lean])
        if np.max(np.abs(goal - q17[:3])) < 0.08:
            return None
        n = max(15, int(math.ceil(np.max(np.abs(goal - q17[:3])) / GAZE_RATE / DT * 1.5)))
        Qw, Vw = body.hermite(q17[:3], np.zeros(3), goal, np.zeros(3), n * DT, n)
        Q, V = np.tile(q17, (n, 1)), np.zeros((n, 17))
        Q[:, :3], V[:, :3] = Qw, Vw
        return self._joints(e, Q, V)

    def _look_sock(self, robots):
        """Until the windsocks are read: a robot free (not holding the ball, not serving) turns its trunk to the sock
        it turns least to (the mouth and the sock below it in its head camera's view); once read, back to the front.
        A command or None."""
        for e in sorted(robots):
            rob = robots[e]
            if e not in self.standing or rob.get("fallen") or rob.get("holding_ball") or e in self.busy:
                continue
            q17 = np.asarray(rob["targets"][LEGS:29], float)
            if len(self.socks.reads) >= SOCK_READS:
                goal = np.zeros(3)
            else:
                cam = self.eyes.head_camera(rob)
                best = None
                for M in self.socks.mouths:
                    d = M - np.array([0.0, 0.0, 0.5]) - cam.o
                    yaw = wrap(math.atan2(d[1], d[0]) - rob["yaw"])
                    if best is None or abs(yaw) < abs(best[0]):
                        best = (yaw, -math.atan2(d[2], math.hypot(d[0], d[1])))
                if best is None:
                    return None
                goal = np.array([float(np.clip(best[0], -LOOK_YAW, LOOK_YAW)), 0.0,
                                 float(np.clip(best[1], -LOOK_LEAN, 0.0))])
            if np.max(np.abs(goal - q17[:3])) < 0.08:
                continue
            n = max(15, int(math.ceil(np.max(np.abs(goal - q17[:3])) / GAZE_RATE / DT * 1.5)))
            Qw, Vw = body.hermite(q17[:3], np.zeros(3), goal, np.zeros(3), n * DT, n)
            Q, V = np.tile(q17, (n, 1)), np.zeros((n, 17))
            Q[:, :3], V[:, :3] = Qw, Vw
            return self._joints(e, Q, V)
        return None

    def _flights(self, p, v):
        """(landing points, heights over the net) of balls from p at v (stacks), with the wind estimate; a ball's
        landing point where its centre comes down to its radius (-1: it does not reach the net)."""
        p, v = p.copy(), v.copy()
        net = np.full(len(p), -1.0)
        land = p.copy()
        up = np.ones(len(p), bool)
        for _ in range(150):
            p0 = p.copy()
            u = v - self.flight.wind
            v = v + (eyes.G - self.flight.k * np.linalg.norm(u, axis=1, keepdims=True) * u) * 0.02
            p = p + v * 0.02
            cross = up & (p0[:, 0] * p[:, 0] <= 0) & (net < 0)
            net[cross] = 0.5 * (p0[cross, 2] + p[cross, 2])
            down = up & (p[:, 2] < self.r)
            f = ((p0[down, 2] - self.r) / np.maximum(p0[down, 2] - p[down, 2], 1e-9))[:, None]
            land[down] = p0[down] + f * (p[down] - p0[down])
            up &= ~down
            if not up.any():
                break
        land[up] = p[up]
        return land, net

    # ------------------------------------------------------------------ commands
    def _joints(self, e, Q17, V17):
        """All 29 targets a row: its legs in STANCE, the waist and arms as given (rows of 17), at its gains."""
        n = min(len(Q17), 300)
        Q = np.hstack([np.tile(STANCE, (n, 1)), np.asarray(Q17, float)[:n]])
        V = np.hstack([np.zeros((n, LEGS)), np.asarray(V17, float)[:n]])
        Q = np.clip(Q, self.lo, self.hi)
        V = np.clip(V, -self.vmax, self.vmax)
        return {"type": "joints", "entity": e, "q": Q.round(4).tolist(), "qd": V.round(3).tolist(), "kp": KP, "kd": KD}

    def on_reply(self, reply):
        self.log = self.log[-200:] + [{"reply": reply}]

    def review(self, reply):
        return "practice partner", "practice partner: same policy"
