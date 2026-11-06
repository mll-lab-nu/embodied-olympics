"""The game of tennis_g1: two Unitree G1s (g1world.World), the ITF referee, one tie-break game to 7 points (deviation D1).

Robot A (y < 0, facing +y) and robot B (y > 0, facing -y) at the two ends of the court (court.py). Format duel: both
are players' robots; format match: B is the platform's (plugin: its commands come through Match.platform_commands).
The rules are the ITF Rules of Tennis 2026 (sport.toml [rulebook]) with the deviations of sport.toml, judged as a
deterministic function of the world's events inside every 1 ms physics step (g1world.World.step's scan):

  the game (D1)        first to 7 points with a lead of 2; at 10:10 (each player has served 10 points) the game ends
                       LEVEL (the owner, 2026-10-31; ITF's next-point rule until tennis_g1-5); the tie-break order of
                       service (Rule 5 b: the first server serves point 1, then two each) from alternate halves (Rule
                       17, the first from the right); guards (D8): MAX_UNITS points played (point replays included)
                       and MAX_SIM_S of game time: the player ahead wins, at a level score the game ends LEVEL. A level
                       game has no winner here (winner None, level True): the plugin's tiebreaks make it a draw where
                       the fixture allows one (sport.toml [tiebreaks] draw_after = "game", core 0.5.2) and otherwise
                       the last resort decides, coin_toss(): a fair coin drawn from the match seed
  each point (G3)      both robots are placed standing still in the ready pose at their spots (the server behind its
                       baseline on the half of the point, the receiver behind its own), the walker holding them;
                       the serve opens READY_STEPS after the placement (Rule 21: the receiver is ready)
  the service          the server's toss device (D2: toss {pos, height}; the ball rests at pos TOSS_REST_STEPS, then
                       rises height metres straight up, no spin), struck by its strings before it hits the ground
                       (Rule 16); with the DROP_SERVE switch (D13, ON since revision tennis_g1-2) released from
                       rest, bounced once behind the baseline, then struck (the ITF wheelchair rules c iii). Refused (not a fault): out of turn, before the serve opens, out of the device's reach,
                       the server not at rest behind its baseline within its half (Rule 16, the toss would not start a
                       legal service). Faults (Rule 19; two in a point: the point, Rule 24 a): a foot fault (Rule 18:
                       a foot on the baseline, the court, beyond the sideline's or the centre mark's extension, or the
                       pelvis moving more than SERVE_STILL_M during the motion), the toss missed while swinging (19 b;
                       a toss let fall with no swing is tossed again within the clock: 19 Case 1), the served ball
                       touching the server's robot or the racket but its strings (19 d, D3), into the net, outside the
                       service court diagonally opposite (Rule 17), no toss within the serve clock (D10: undue delay; the
                       DELAY_LIMIT-th loses the match), not decided within SERVE_DECIDE_STEPS. A let (Rule 22 a): the
                       served ball touched the net cord and is otherwise good; the LET_LIMIT-th let since the last point
                       is a fault (D10). The receiver striking the service before it bounces loses the point (24 e)
                       unless the service touched the cord first (22 a: a let); the service hitting the receiver's
                       robot before it bounces is the server's point (24 Case 7) or a let after the cord
  the rally            the ball must be struck by the strings of the player whose turn it is (volleys allowed after
                       the service), before it bounces twice (24 b; court.BOUNCES: the wheelchair rule's 2), on its own
                       side of the net (24 h), and must bounce first in the opponent's court (24 c, lines are in;
                       cord balls are good, 25 a); into the net or out loses; a second touch before the opponent's
                       loses (24 f, D5); the ball touching a robot anywhere but its strings loses for that robot's
                       player (24 i, D3); a robot touching the net or a post while the ball is in play loses (24 g),
                       both at once a let (D7); a rally longer than UNIT_CAP_S of game time is a let (D9)
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque

import numpy as np

import ball as BL
import court as CO
import g1world as GW
from g1world import CONTROL_DT, OTHER, SIDES, own

REVISION = "tennis_g1-1"        # bump on any change that alters play (the world, the rules, the observation)
WIN_POINTS = 7                  # D1: the standard tie-break game (ITF Rule 5 b): first to 7 ...
WIN_BY = 2                      # ... with a lead of 2 ...
LEVEL_AT = 10                   # ... at 10:10 the game ends level (the owner 2026-10-31; 20 decided points at most)
CAP_POINTS = LEVEL_AT + 1       # the most points a player can have (11:9)
COIN_SALT = 0x7E1C0             # the last resort's coin (coin_toss): its own stream of the match seed
MAX_UNITS = 60                  # D8: points played, point replays (lets) included: then the player ahead wins
MAX_SIM_S = 1500.0              # D8: game time: then the player ahead wins (sport.toml [termination]: the derivation)
UNIT_CAP_S = 88.0               # D9: a point lasting this long (game time from its placement) is replayed (a let)
READY_STEPS = 100               # the serve opens 1.0 s after the placement (G3; Rule 21)
SERVE_CLOCK_S = 8.0             # D10: a serve's toss within this of its window opening (undue delay: a fault)
SECOND_GAP_STEPS = 50           # the next serve's window opens 0.5 s after a fault or a let is called
DELAY_LIMIT = 3                 # D10: a player's 3rd undue-delay fault loses it the match
LET_LIMIT = 3                   # D10: the server's 3rd service let since the last point is a fault
TOSS_REST_STEPS = 10            # D2: the ball rests on the device 0.1 s before it is projected
TOSS_REACH = 0.9                # D2 (G4): the toss point within this of the server's pelvis horizontally (ESTIMATE)
TOSS_Z = (0.3, 1.9)             # D2: the toss point's height above the court (ESTIMATE: the device's reach)
TOSS_H = (0.0, 1.5)             # D2: how far it rises (0: released from rest, Rule 16 "in any direction")
DROP_SERVE = True               # D13 (a switch, ON since revision tennis_g1-2, the owner 2026-10-27): the ITF wheelchair
                                # rules' drop serve (c iii) for every serve of the match: the toss device releases the
                                # ball from rest (height 0), it bounces once on the server's side behind the baseline,
                                # then it is struck (the only serve a G1 controller has been shown to make: sport.toml D13)
SERVE_STILL_M = 0.30            # Rule 18 a: the pelvis moving more than this from the toss to the strike: walking
AT_REST_M_S = 0.25              # Rule 16: at rest = the pelvis slower than this when the toss is sent
SWING_M_S = 2.0                 # Rule 19 b: the racket faster than this while the toss is in the air: a swing
SERVE_DECIDE_STEPS = 400        # a service not decided 4 s after its strike: a fault
DEAD_STEPS = 400                # 4 s with no ball event in a rally: the player to play has lost it (or the shot out)
CAM_EVERY = 2                   # 50 Hz camera snapshots
VIEW_BACK = (0, 2, 4, 6)        # camera frames back from the latest: 0, 40, 80, 120 ms
# the placement of every point (G3), own frame (x to the robot's right, y towards the net; half "right" = x > 0)
SERVE_SPOT = (CO.SERVE_SPOT_X, CO.COURT_Y + CO.SERVE_SPOT_BACK)        # |x| from the centre mark, distance from the
RECEIVE_SPOT = (CO.RECEIVE_SPOT_X, CO.COURT_Y + CO.RECEIVE_SPOT_BACK)  # net (pelvis): the venue's (court.py)


def match_winner(score):
    for s in SIDES:
        a, b = score[s], score[OTHER[s]]
        if a >= WIN_POINTS and a - b >= WIN_BY:
            return s
    return None


def level_end(score) -> bool:
    """D1: the tie-break reached 10:10 (each player served 10 points): the game ends level."""
    return score["A"] == score["B"] == LEVEL_AT


def coin_toss(seed: int, first: str) -> str:
    """The last resort (not from the rulebook) for a level game in a fixture without draws: a fair coin drawn from
    the match seed (its own stream, COIN_SALT): the first server or the other, each with probability 1/2; the same
    side for the same seed, whatever happened in the game."""
    heads = np.random.default_rng([int(seed), COIN_SALT]).random() < 0.5
    return first if heads else OTHER[first]


def server_index(n_scored: int) -> int:
    """0: the first server, 1: the other; the tie-break order (Rule 5 b): 0, 1, 1, 0, 0, 1, 1, ..."""
    return 0 if ((n_scored + 1) // 2) % 2 == 0 else 1


def serve_half(n_scored: int) -> str:
    """The server's half (Rule 17, tie-break: alternate, the first from the right)."""
    return "right" if n_scored % 2 == 0 else "left"


def spot(role: str, half: str):
    x, back = SERVE_SPOT if role == "server" else RECEIVE_SPOT
    return (x if half == "right" else -x, -back)


def toss_problem(pos, height, pelvis_xy) -> str | None:
    """Why a toss's parameters are refused (D2, G4), own frame; None if they are within the device's limits."""
    p = np.asarray(pos, float)
    if p.shape != (3,) or not np.all(np.isfinite(p)) or not math.isfinite(float(height)):
        return "toss needs pos [x, y, z] and height (finite numbers)"
    if DROP_SERVE and float(height) != 0.0:
        return "the drop serve (D13): the ball is released from rest: height must be 0"
    if not TOSS_H[0] <= float(height) <= TOSS_H[1]:
        return f"toss height must be in [{TOSS_H[0]}, {TOSS_H[1]}] m"
    if not TOSS_Z[0] <= p[2] <= TOSS_Z[1]:
        return f"the toss point must be {TOSS_Z[0]}-{TOSS_Z[1]} m above the court (the toss device's reach)"
    if float(np.hypot(*(p[:2] - np.asarray(pelvis_xy, float)[:2]))) > TOSS_REACH:
        return f"the toss point must be within {TOSS_REACH} m of your pelvis horizontally (the toss device's reach)"
    if p[1] > -CO.COURT_Y - BL.BALL_R:
        return f"the toss point must be behind your baseline (y <= {-CO.COURT_Y - BL.BALL_R:.3f})"
    return None


def feet_problem(feet_xy, half) -> str | None:
    """Rule 16 / 18 b-d: every foot contact behind the baseline, between the centre mark's and the sideline's
    imaginary extensions of the serving half (own frame; the lines belong to the court: touching one is a fault)."""
    for x, y in feet_xy:
        if y >= -CO.COURT_Y:
            return f"a foot on the baseline or the court (y = {y:.3f} >= {-CO.COURT_Y:.3f})"
        xs = x if half == "right" else -x
        if xs <= 0.025:
            return f"a foot on the centre mark's extension (x = {x:.3f})"
        if xs >= CO.COURT_X:
            return f"a foot beyond the sideline's extension (x = {x:.3f})"
    return None


class Game:
    """One game between side A and side B (module docstring)."""

    def __init__(self, seed: int = 1, first: str = "A", world=None, fixed_server: str | None = None,
                 modes: dict | None = None, level_to: str | None = None):
        if first not in SIDES:
            raise ValueError("first must be A or B")
        if fixed_server is not None and fixed_server not in SIDES:
            raise ValueError("fixed_server must be A, B or None")
        if level_to is not None and level_to not in SIDES:
            raise ValueError("level_to must be A, B or None")
        self.seed, self.first = int(seed), first
        self.level_to = level_to                # D14 (c): the side a level game goes to (format match: the platform's
                                                # level, B: the seat must break its serve to win); None: no one (duel)
        self.fixed_server = fixed_server        # practice only (sport.toml [devworld] none_server): this side serves
                                                # every point (halves alternating as usual); None: the tie-break order
        self.W = world or GW.World(SIDES, sensing_seed=self.seed, modes=modes)   # the joint sensors' noise from the
                                                # match seed; modes: each robot's (g1world.Robot: walker, none, held)
        self.m, self.d = self.W.m, self.W.d
        self.k = 0
        self.events: list[dict] = []
        self.serve_log: list[dict] = []
        self.delay_faults = {"A": 0, "B": 0}
        self.disqualified = None
        self.score = {"A": 0, "B": 0}
        self.points: list[dict] = []
        self.hits = 0
        self.done = False
        self.winner = None
        self.decided_by = None
        self.level = False                       # the game ended level (10:10, or a level score at a D8 guard)
        self.level_why = None                    # "10:10" | "points" | "game_time" (which bound, D8)
        self.hist: deque = deque(maxlen=12)
        self.review_hist: list = []
        self.review_due = False
        self.rejected = {s: 0 for s in SIDES}
        self.commands = {s: None for s in SIDES}
        self.machine = None
        self.max_racket = {s: 0.0 for s in SIDES}
        self._start_point(0)
        self._apply_reset()

    # ------------------------------------------------------------------ points
    def n_scored(self):
        return self.score["A"] + self.score["B"]

    def server(self) -> str:
        if self.fixed_server is not None:
            return self.fixed_server
        return self.first if server_index(self.n_scored()) == 0 else OTHER[self.first]

    def _start_point(self, k0):
        srv = self.server()
        n = self.n_scored()
        self.rs = {"point": len(self.points), "server": srv, "receiver": OTHER[srv], "half": serve_half(n),
                   "k0": int(k0), "serve_no": 1, "lets": 0, "state": "ready", "serve_phase": True,
                   "expect": OTHER[srv], "last_hitter": None, "bounces": {"A": 0, "B": 0}, "played_k": int(k0),
                   "ball_id": 0, "last_event_k": int(k0), "hits_in_point": 0, "net_touches": 0}
        self._new_serve(k0 + READY_STEPS)
        self.events = []
        self.hist.clear()
        self._pending_point = None
        self._reset_robots = True

    def _new_serve(self, open_k):
        self.rs["sv"] = {"phase": "waiting", "open_k": int(open_k),
                         "deadline_k": int(open_k + round(SERVE_CLOCK_S / CONTROL_DT)), "toss": None, "struck": None,
                         "cord": False, "swing": False, "pelvis0": None, "drops": 0, "verdict": None,
                         "drop_bounced": False}
        self.rs["state"] = "ready"

    def _apply_reset(self):
        rs = self.rs
        for s in SIDES:
            role = "server" if s == rs["server"] else "receiver"
            self.W.robots[s].place(self.d, spot(role, rs["half"]))
        self.commands = {s: None for s in SIDES}
        self.W.ball_clear()
        self.W.settle()
        self._reset_robots = False

    def in_play(self):
        return self.rs["state"] in ("toss", "live")

    def pelvis_own(self, side):
        r = self.W.robots[side]
        return own(side, self.d.qpos[r.root_q:r.root_q + 3])

    # ------------------------------------------------------------------ the service: the toss
    def toss_check(self, side, pos_own, height, k=None):
        rs, sv = self.rs, self.rs["sv"]
        k = self.k if k is None else k
        if self.done or rs["server"] != side or sv["phase"] not in ("waiting", "open"):
            return "no toss now: it is not your service, or the ball is already tossed", 409
        if self._pending_point is not None:
            return "no toss now: the point is over", 409
        if k < sv["open_k"]:
            return (f"no toss yet: the receiver is getting ready (the serve opens in "
                    f"{(sv['open_k'] - k) * CONTROL_DT:.2f} s)", 409)
        why = toss_problem(pos_own, height, self.pelvis_own(side)[:2])
        if why:
            return why, 400
        r = self.W.robots[side]
        if r.blocked():
            return r.blocked(), 409
        v = own(side, self.d.qvel[r.root_v:r.root_v + 3])
        if float(np.hypot(v[0], v[1])) > AT_REST_M_S:
            return f"the server must stand at rest before the service motion (Rule 16): pelvis speed > {AT_REST_M_S} m/s", 409
        bad = feet_problem(r.feet_xy(self.d), rs["half"])
        if bad:
            return f"the server must stand behind the baseline within its half (Rule 16): {bad}", 409
        return None

    def toss(self, side, pos_own, height):
        bad = self.toss_check(side, pos_own, height)
        if bad:
            return {"rejected": bad[0]}
        sv = self.rs["sv"]
        vz = BL.toss_vz(float(height))
        sv["toss"] = {"pos": [float(x) for x in pos_own], "height": float(height), "vz": vz, "k": int(self.k),
                      "world": [float(x) for x in own(side, pos_own)], "projected_k": int(self.k + TOSS_REST_STEPS)}
        sv["phase"] = "rest"
        sv["pelvis0"] = self.pelvis_own(side)[:2].tolist()
        sv["swing"] = False
        self.rs["state"] = "rest"
        self.rs["played_k"] = self.k
        self.rs["last_event_k"] = self.k
        self.serve_log.append({"point": self.rs["point"], "server": side, "half": self.rs["half"],
                               "serve_no": self.rs["serve_no"], "toss": {k: sv["toss"][k] for k in
                                                                         ("pos", "height", "vz", "k")}})
        self.W.ball_hold(sv["toss"]["world"])
        return {"toss": {k: sv["toss"][k] for k in ("pos", "height", "k")},
                "projected_at_step": int(self.k + TOSS_REST_STEPS)}

    # ------------------------------------------------------------------ commands
    def install(self, side, cmd) -> dict:
        """A validated joint command (plugin.JointLayer: joints / walk) of `side`, taking effect from this step."""
        r = self.W.robots[side]
        if cmd["type"] == "walk":
            why = r.command(self.d, walk=cmd["v"])
        else:
            why = r.command(self.d, q=cmd["q"], kp=cmd.get("kp"), kd=cmd.get("kd"), qd=cmd.get("qd"),
                            walk=cmd.get("walk"))
        if why:
            self.rejected[side] += 1
            return {"rejected": why}
        self.commands[side] = {"type": cmd["type"], "step": int(self.k),
                               **({"rows": int(np.asarray(cmd["q"]).reshape(-1, np.shape(cmd["q"])[-1]).shape[0])}
                                  if cmd["type"] == "joints" else {"v": [float(x) for x in cmd["v"]]})}
        return {"command": cmd["type"], "step": int(self.k)}

    # ------------------------------------------------------------------ one control step
    def step(self):
        if self.done:
            return
        rs, sv = self.rs, self.rs["sv"]
        if rs["state"] == "ready" and sv["phase"] == "waiting" and self.k >= sv["open_k"]:
            sv["phase"] = "open"
        if rs["state"] == "rest" and self.k >= sv["toss"]["projected_k"]:
            self.W.ball_set(sv["toss"]["world"], (0.0, 0.0, sv["toss"]["vz"]))
            rs["state"] = "toss"
            sv["phase"] = "toss"
        self.W.step(self._scan)
        self.k += 1
        if self.machine is None and self.k * CONTROL_DT >= MAX_SIM_S - 1e-9:
            self.force_end("game_time")                 # D8: the game-time guard, inside a point too
            return
        if self._pending_point is None:
            self._referee_time()
        if self.k % CAM_EVERY == 0 or self._pending_point is not None:
            self.hist.append(self._snap())
        if self._pending_point is not None:
            self._commit_point()
        if self._reset_robots and not self.done:
            self._apply_reset()

    def _snap(self):
        return {"k": self.k, "qpos": self.d.qpos.copy(), "ball": tuple(self.W.b_p), "played_k": self.rs["played_k"],
                "point": self.rs["point"], "wall_mono": time.monotonic()}

    def _scan(self, events):
        """One physics step's events (g1world): the referee's decisions."""
        rs = self.rs
        if self.done or self._pending_point is not None:
            return
        srv = rs["server"]
        if rs["state"] == "toss" and not rs["sv"]["swing"]:
            if self.W.robots[srv].speed(self.d) > SWING_M_S:
                rs["sv"]["swing"] = True
        if rs["state"] in ("toss", "live") and rs["serve_phase"] and rs["sv"]["struck"] is None:
            sv = rs["sv"]
            bad = feet_problem(self.W.robots[srv].feet_xy(self.d), rs["half"])
            p0 = np.asarray(sv["pelvis0"], float)
            moved = float(np.linalg.norm(self.pelvis_own(srv)[:2] - p0))
            if bad or moved > SERVE_STILL_M:
                return self._serve_fault("foot_fault", bad or f"the server's pelvis moved {moved:.2f} m during the "
                                         f"service motion (Rule 18 a)")
        if not events:
            return
        t = self.d.time
        nets = [e["side"] for e in events if e["kind"] == "net_touch"]
        ball_ev = [e for e in events if e["kind"] != "net_touch"]
        for e in ball_ev:
            self.events.append(e)
        if nets and (rs["state"] == "live" and not (rs["serve_phase"] and rs["sv"]["struck"] is None)):
            rs["net_touches"] += 1
            if len(set(nets)) == 2:
                return self._end_point(None, "let: both robots touched the net at once (D7)")
            s = nets[0]
            return self._end_point(s, f"{s}'s robot touched the net or a post while the ball was in play (Rule 24 g)")
        for e in ball_ev:
            rs["last_event_k"] = self.k
            if rs["serve_phase"]:
                self._serve_event(e)
            else:
                self._rally_event(e)
            if self._pending_point is not None or self.rs["state"] not in ("toss", "live"):
                break

    # ------------------------------------------------------------------ the service: the judge
    def _serve_event(self, e):
        rs, sv = self.rs, self.rs["sv"]
        srv, rcv = rs["server"], rs["receiver"]
        kind = e["kind"]
        if sv["struck"] is None:                                   # the toss in the air
            if DROP_SERVE and kind == "bounce" and not sv["drop_bounced"]:
                y = own(srv, np.array([e["x"], e["y"], 0.0]))[1]
                if y >= -CO.COURT_Y:
                    return self._serve_fault("drop_position", "the dropped ball must bounce behind the baseline "
                                             "(D13, ITF wheelchair rules c iii)")
                sv["drop_bounced"] = True                          # the drop serve's one bounce: now strike it
                return
            if DROP_SERVE and kind == "hit" and e["side"] == srv and not sv["drop_bounced"]:
                return self._serve_fault("drop_not_bounced", "the dropped ball was struck before its bounce (D13: the "
                                         "same method all match)")
            if kind == "hit" and e["side"] == srv:
                sv["struck"] = {"k": self.k, "speed": e["speed"], "racket_speed": e["racket_speed"],
                                "pos": e["pos"], "offcentre": e["offcentre"]}
                rs["state"] = "live"
                rs["last_hitter"] = srv
                rs["played_k"] = self.k
                rs["ball_id"] += 1
                rs["hits_in_point"] += 1
                self.hits += 1
                self._racket_max(srv, e)
                return
            if kind == "frame" or kind == "racket_handle":
                return self._serve_fault("frame", "the toss met the racket's frame or handle, not its strings (D3)")
            if kind == "body":
                return self._serve_fault("touched_server", "the toss touched the server's robot (Rule 19 d)")
            if kind == "bounce":
                if sv["swing"]:
                    return self._serve_fault("missed_toss", "the server missed the toss while swinging (Rule 19 b)")
                sv["drops"] += 1                                   # Rule 19 Case 1: let it drop, toss again
                self.serve_log[-1].update(verdict="dropped", why="the toss fell without a swing (Rule 19 Case 1)")
                sv["phase"], sv["toss"], rs["state"] = "open", None, "ready"
                self.W.ball_clear()
                return
            return
        # the service in flight (after the strike)
        if kind == "cord":
            sv["cord"] = True
            return
        if kind == "net":
            return self._serve_fault("net", "the service went into the net")
        if kind == "hit":
            if e["side"] == srv:
                return self._end_point(srv, "the server touched its service again before the receiver (Rule 24 f, D5)")
            if sv["cord"]:
                return self._serve_let("the service touched the net and the receiver's racket before the court "
                                       "(Rule 22 a)")
            return self._end_point(rcv, "the receiver struck the service before it bounced (Rule 24 e)")
        if kind in ("frame", "racket_handle", "body"):
            who = e["side"]
            if who == srv:
                return self._serve_fault("touched_server", "the service touched the server's robot or its racket "
                                         "frame (Rule 19 d, D3)")
            if sv["cord"]:
                return self._serve_let("the service touched the net and then the receiver's robot (Rule 22 a)")
            return self._end_point(rcv, "the service hit the receiver's robot before it bounced (Rule 24 Case 7)")
        if kind == "bounce":
            x, y = own(rcv, np.array([e["x"], e["y"], 0.0]))[:2]
            if not BL.in_box(x, y, rs["half"]):
                return self._serve_fault("out", f"the service landed outside the service court at "
                                         f"({x:.2f}, {y:.2f}) of the receiver's frame (Rule 17)")
            if sv["cord"]:
                return self._serve_let("the service touched the net and landed in (Rule 22 a)")
            self.serve_log[-1].update(verdict="good", bounce=[round(float(x), 3), round(float(y), 3)],
                                      speed=sv["struck"]["speed"])
            rs["serve_phase"] = False
            rs["expect"] = rcv
            rs["bounces"] = {srv: 0, rcv: 1}
            return

    def _serve_fault(self, code, why):
        rs = self.rs
        srv = rs["server"]
        log = self.serve_log[-1] if self.serve_log and self.serve_log[-1].get("verdict") in (None, "dropped") and \
            self.serve_log[-1]["point"] == rs["point"] else None
        if log is None:
            log = {"point": rs["point"], "server": srv, "half": rs["half"], "serve_no": rs["serve_no"]}
            self.serve_log.append(log)
        log.update(verdict="fault", code=code, why=why)
        if rs["serve_no"] >= 2:
            return self._end_point(srv, f"double fault: serve_fault:{code}: {why}")
        rs["serve_no"] = 2
        self.W.ball_clear()
        self._new_serve(self.k + SECOND_GAP_STEPS)
        rs["state"] = "ready"

    def _serve_let(self, why):
        rs = self.rs
        rs["lets"] += 1
        log = self.serve_log[-1]
        if rs["lets"] >= LET_LIMIT:
            log.update(verdict="fault", code="repeated_let", why=why + f" (the server's let {rs['lets']} of "
                       f"{LET_LIMIT}: a fault, D10)")
            rs["lets"] = 0
            return self._serve_fault("repeated_let", log["why"])
        log.update(verdict="let", why=why)
        self.W.ball_clear()
        self._new_serve(self.k + SECOND_GAP_STEPS)
        rs["state"] = "ready"

    # ------------------------------------------------------------------ the rally
    def _rally_event(self, e):
        rs = self.rs
        exp, hitter = rs["expect"], rs["last_hitter"]
        kind = e["kind"]
        if kind == "bounce":
            p = np.array([e["x"], e["y"], 0.0])
            half = "A" if p[1] < 0 else "B"
            if half == hitter and rs["bounces"][exp] == 0:
                return self._end_point(hitter, f"{hitter}'s shot did not pass the net (it bounced on its own side)")
            if half != exp:                                    # (a ball that came back over the net after bouncing)
                return self._end_point(exp, f"{exp} let the ball bounce back over the net")
            rs["bounces"][exp] += 1
            if rs["bounces"][exp] == 1:
                x, y = own(exp, p)[:2]
                if not BL.in_court(x, y, -1):
                    return self._end_point(hitter, f"{hitter}'s shot landed out at ({x:.2f}, {y:.2f}) of {exp}'s "
                                           "frame (Rule 24 c)")
                return
            if rs["bounces"][exp] > CO.BOUNCES:
                return self._end_point(exp, f"{exp} did not return the ball before it bounced "
                                       f"{CO.BOUNCES + 1} times (Rule 24 b)")
            return
        if kind == "hit":
            s = e["side"]
            if s != exp:
                return self._end_point(s, f"{s} touched the ball twice (Rule 24 f, D5)")
            if own(s, np.asarray(e["pos"], float))[1] > 0.0:
                return self._end_point(s, f"{s} struck the ball before it passed the net (Rule 24 h)")
            rs["last_hitter"] = s
            rs["expect"] = OTHER[s]
            rs["bounces"] = {"A": 0, "B": 0}
            rs["played_k"] = self.k
            rs["ball_id"] += 1
            rs["hits_in_point"] += 1
            self.hits += 1
            self._racket_max(s, e)
            return
        if kind in ("frame", "racket_handle"):
            s = e["side"]
            return self._end_point(s, f"the ball met {s}'s racket frame or handle, not its strings (D3)")
        if kind == "body":
            s = e["side"]
            return self._end_point(s, f"the ball touched {s}'s robot (Rule 24 i)")
        if kind == "net":
            return self._end_point(hitter, f"{hitter}'s shot went into the net")
        return                                                 # cord: play on (Rule 25 a)

    def _racket_max(self, s, e):
        self.max_racket[s] = max(self.max_racket[s], float(e.get("racket_speed") or 0.0))

    def _referee_time(self):
        rs = self.rs
        if self.k - rs["k0"] >= int(round(UNIT_CAP_S / CONTROL_DT)):
            return self._end_point(None, f"let: the point lasted {UNIT_CAP_S:.0f} s of game time (D9)")
        sv = rs["sv"]
        if rs["state"] == "ready":
            if sv["phase"] in ("waiting", "open") and self.k >= sv["deadline_k"] and self.machine is None:
                srv = rs["server"]
                self.delay_faults[srv] += 1
                if self.delay_faults[srv] >= DELAY_LIMIT:
                    self.disqualified = srv
                    self.serve_log.append({"point": rs["point"], "server": srv, "serve_no": rs["serve_no"],
                                           "verdict": "fault", "code": "undue_delay", "why": "no toss in time"})
                    return self._end_point(srv, f"serve_fault:undue_delay: {srv}'s undue-delay fault "
                                           f"{self.delay_faults[srv]} of {DELAY_LIMIT} loses the match (D10)")
                return self._serve_fault("undue_delay", f"no toss within {SERVE_CLOCK_S:.0f} s (D10; fault "
                                         f"{self.delay_faults[srv]} of {DELAY_LIMIT})")
            return
        if rs["state"] not in ("toss", "live"):
            return
        if rs["serve_phase"]:
            if sv["struck"] is not None and self.k - sv["struck"]["k"] >= SERVE_DECIDE_STEPS:
                return self._serve_fault("undecided", "the service was not decided within 4 s of its strike")
            return
        if self.W.b_mode != "live" or self.k - rs["last_event_k"] > DEAD_STEPS:
            exp, hitter = rs["expect"], rs["last_hitter"]
            if rs["bounces"][exp] >= 1:
                return self._end_point(exp, f"{exp} did not return the ball")
            return self._end_point(hitter, f"{hitter}'s shot did not land in")

    # ------------------------------------------------------------------ the end of a point
    def _end_point(self, loser, how):
        if self._pending_point is None:
            self._pending_point = (loser, how)

    def _commit_point(self):
        loser, how = self._pending_point
        winner = OTHER[loser] if loser is not None else None
        if winner is not None:
            self.score[winner] += 1
        self.review_hist = list(self.hist) or [self._snap()]
        self.points.append({"point": len(self.points) + 1, "winner": winner, "loser": loser, "how": how,
                            "score": dict(self.score), "hits": self.rs["hits_in_point"], "step": self.k,
                            "k0": self.rs["k0"], "server": self.rs["server"], "half": self.rs["half"],
                            "let": loser is None, "net_touches": self.rs["net_touches"],
                            "robots": {s: self.W.robots[s].status() for s in SIDES}})
        self.rs["state"] = "over"
        self.W.ball_clear()
        w = match_winner(self.score) if self.machine is None else None
        by = "game" if w else None
        if self.disqualified is not None:
            w, by = OTHER[self.disqualified], "undue_delay"
        if w is None and self.machine is None and level_end(self.score):
            return self._end_level("10:10")
        if w is None and self.machine is None and (len(self.points) >= MAX_UNITS or self.k * CONTROL_DT >= MAX_SIM_S):
            return self.force_end("points" if len(self.points) >= MAX_UNITS else "game_time")
        if w is not None:
            self.winner, self.decided_by = w, by
            self.done = True
            return
        self._start_point(self.k)
        self.review_due = True

    def guard_winner(self):
        """D8: the player ahead; None at a level score (0:0 included): the game ends level."""
        a, b = self.score["A"], self.score["B"]
        if a != b:
            return "A" if a > b else "B"
        return None

    def force_end(self, why="game_time"):
        """A D8 guard (why: "points" | "game_time", the latter also reached inside a point): the game ends now, the
        player ahead winning; at a level score it ends level."""
        if self.done:
            return
        w = self.guard_winner()
        if w is None:
            return self._end_level(why)
        self.winner, self.decided_by, self.done = w, "guard", True

    def _end_level(self, why):
        """The game ends level (D1 at 10:10, or D8 at a level score): no winner here; a draw where the fixture allows
        one, otherwise coin_toss() (the plugin's tiebreaks)."""
        self.winner, self.done, self.level, self.level_why = None, True, True, why
        self.decided_by = "level" if why == "10:10" else "guard_level"
        if self.level_to is not None:          # D14 (c), format match: a level game is won by the platform's level
            self.winner = self.level_to

    def coin_toss(self) -> str:
        return coin_toss(self.seed, self.first)

    def review_done(self):
        self.review_due = False

    def state_sha(self):
        h = hashlib.sha256(self.W.state_sha().encode())
        h.update(json.dumps([self.points, self.score, self.rs, self.delay_faults], sort_keys=True,
                            default=str).encode())
        return h.hexdigest()

    # ------------------------------------------------------------------ what a side hears (own frame)
    def heard(self, side) -> list:
        o = OTHER[side]
        t0 = self.rs["played_k"] * CONTROL_DT
        out = []
        for x in self.events[-12:]:
            if x["t"] < t0 - 0.011:
                continue
            kind = x["kind"]
            if kind == "bounce":
                name = "bounce on your side" if (x["y"] < 0) == (side == "A") else "bounce on the opponent's side"
            elif kind == "hit":
                name = "your hit" if x["side"] == side else "opponent hit"
            elif kind in ("body", "frame", "racket_handle"):
                name = ("your robot" if x["side"] == side else "opponent robot") + f" ({kind})"
            else:
                name = {"cord": "net cord", "net": "net"}.get(kind, kind)
            out.append({"event": name, "t": round(x["t"] - t0, 3)})
        return out
