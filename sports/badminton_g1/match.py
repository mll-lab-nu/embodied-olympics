"""One badminton match between two G1s (sides 0 and 1): their worlds in lockstep, the shuttle, the referee (BWF Laws
with the deviations of sport.toml), the score. Side 0's frame is the match's (the shuttle's); side 1's world is in its
own frame (rally.to_side). Who commands a side (a seat through the plugin, the platform's scripted opponent, a
practice machine) is not this module's business: it takes low-level commands per side (command()) and the toss.

A point: both robots are placed at their spots (court.spot: their right service courts when the server's score is
even, Law 10.1), standing; READY_STEPS later the receiver is ready (the feet are taken as they stand then) and the
server has SERVE_WINDOW_STEPS to toss (undue delay, Law 9.1.1, D6); the serve must be hit by the server's racket below
SERVE_MAX_Z and upwards (Laws 9.1.6, 9.1) and land in the receiver's diagonal service court; until it is hit each foot
of both robots keeps a heel or toe point on the court, and every point of it on the court stays within FOOT_TOL
horizontally of where it was at the ready step (sole_fault, Law 9.1.4; both at once: a let). In a rally a racket meets the shuttle only on its own half and only on its turn (rally.py).
A shot into the net (below its top between the posts), onto the hitter's own half or out loses the point for the
hitter; a shot landing in is the hitter's point; LEG_STEPS without a hit after a serve or a shot: the side to hit
loses (it let the shuttle hang). Falls (D10): in a match with a joint-layer
robot (the Engineer track: nothing given; 10-30, rule D) nobody lifts a fallen robot within a rally, on either side
(the platform's opponent too): the rally goes on; at the start of the next rally every robot is stood up and placed at
its spot as always. In a match of FALCON robots only (the Athlete track) a robot that falls is stood up where it lies at
once. First to WIN_POINTS (from 10-10 by two, at most CAP_POINTS); the match also ends at its MAX_HITS-th hit (at once, within the rally: the rally is a let; badminton-g1-7)
or after MAX_POINTS points played (lets included): the side ahead wins, level: the side that won the last point.
"""
from __future__ import annotations

from collections import deque

import numpy as np

import court as C
import rally as RL
import robot as RB
import world as W

WIN_POINTS, CAP_POINTS = 11, 15
MAX_HITS, MAX_POINTS = 400, 40
FOOT_TOL, FOOT_LIFT = 0.03, 0.03               # m: Law 9.1.4 judged on the feet (D4; FOOT_LIFT: the ankle rule before -17)
FOOT_CONTACT = 0.01                            # m: a sole point (badminton-g1-17) this close to the court touches it
LEG_STEPS = 600                                # 6 s after a toss or a hit without the next hit: the side to hit loses
CAM_EVERY = 2                                  # the camera history: a snapshot every 20 ms
HOLD_OFFSET = (-0.25, 0.35, 1.0)               # where the shuttle waits before the toss (the server's frame, from its spot)

def sole_fault(soles0, soles1, tol=FOOT_TOL, contact=FOOT_CONTACT):
    """Law 9.1.4 (badminton-g1-17): "some part of both feet ... in contact with the surface of the court in a stationary
    position until the service is delivered". soles0 / soles1: each foot's contact points at the ready step and now
    (World.soles: rows x, y, z, radius). A point touches the court when it is within `contact` of it. A foot keeps its
    place while at least one of its points touches the court now and EVERY point that touches the court now is within
    `tol` horizontally of where it was at the ready step (the part in contact stays stationary): rocking onto the heel
    or the toes, a heel or toe raise, or toppling over the planted toes is no fault; a foot lifted off the court, a
    foot sliding, and a sole dragged or swivelled across the court about one planted point are, and so is a foot that
    touches the court nowhere at the ready step itself (judged from that step on). None, or (foot, moved, lifted) for
    the first foot that did not keep its place: for a foot that kept no point in place the least horizontal travel and
    the least height off the court of its points, for a dragged one the largest travel of a point on the court and
    its height (before badminton-g1-17 the ankle had to stay within 3 cm horizontally and vertically, so a heel or toe
    raise with the rest of the foot planted was called)."""
    for name, a, b in zip(("left", "right"), soles0, soles1):
        if len(a) == 0:                                # no feet in this world (Absent): never a fault
            continue
        a, b = np.asarray(a, float), np.asarray(b, float)
        drift = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
        up = b[:, 2] - b[:, 3]
        on = up <= contact
        if not np.any(on & (drift <= tol)):
            return name, float(drift.min()), float(max(0.0, up.min()))
        if np.any(on & (drift > tol)):                 # a point on the court dragged across it (BWF Law 9.1.4)
            i = int(np.argmax(np.where(on, drift, -1.0)))
            return name, float(drift[i]), float(max(0.0, up[i]))
    return None


_SPEC = {}


def robot_spec():
    if "s" not in _SPEC:
        _SPEC["s"] = RB.spec()
    return _SPEC["s"]


class Absent:
    """The side whose robot is off the field (practice opponent none, 10-30): no robot is built for it (no MuJoCo
    world, no policy); this stand-in answers the match's per-side calls: it never moves, falls, plays the shuttle or
    shows in an image (its racket and pelvis are far outside the court; its qpos is empty)."""

    FAR = np.array([0.0, 1000.0, 0.0])

    class _Rig:
        @staticmethod
        def self_collisions():
            return {}

    def __init__(self):
        self.k = 0
        self.mode = "absent"
        self.data = type("NoData", (), {"qpos": np.zeros(0)})()
        self.rig = self._Rig()

    def begin(self):
        pass

    def substep(self, sub):
        pass

    def end(self):
        self.k += 1

    def place(self, i, x, y, yaw, arms=None):
        pass

    def fallen(self, i=0):
        return False

    def upright(self, i=0):
        return True

    def feet(self):
        return np.zeros((2, 3))

    def soles(self):
        return [np.zeros((0, 4)), np.zeros((0, 4))]          # no feet on the court: never a fault (sole_fault)

    def ground_xy(self, i=0):
        return self.FAR[:2].copy()

    def racket(self):
        return self.FAR.copy(), np.array([0.0, 0.0, 1.0]), np.zeros(3)

    def racket_face(self):
        return self.FAR.copy(), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])

    def command(self, i, cmd):
        return "the other side's robot is off the field (practice opponent none)"

    def digest_parts(self):
        return []


class G1Match:
    def __init__(self, first: int = 0, court: C.Court = C.COURT, modes=("falcon", "falcon"), toss_winner: int | None = None):
        self.court = court
        spec = robot_spec()
        self.modes = tuple(modes)                  # per side: world.MODES (falcon, joint, frozen) or "absent"
        self.lift = "joint" not in self.modes      # D10: lift at once (FALCON robots only) or not within a rally (rule D)
        self.worlds = [Absent() if md == "absent" else W.World(spec, md) for md in self.modes]
        self.sh = RL.Shuttle(court)
        self.sh.body_sides = tuple(s for s in (0, 1) if self.modes[s] not in ("frozen", "absent"))   # Law 13
        self.first = int(first)
        # badminton-g1-8 (Law 6, D7): the coin toss for service: its winner (a side; None: no toss, as in practice worlds) and its choice
        # (serve / receive first; None until made: it serves). The choice is open until the first point's serve opens
        self.coin = None if toss_winner is None else {"winner": int(toss_winner), "choice": None}
        self.score = [0, 0]
        self.points: list[dict] = []
        self.legs: list[dict] = []
        self.shots: list[dict] = []                # every hit: side, kind, speeds, landing
        self.hits = 0
        self.stance = [{}, {}]                     # each side's receiving stance per
                                                   # service court ({"right": (x, y), "left": (x, y)}, own frame)
        self.done, self.winner = False, None
        self.falls = [0, 0]
        self.down = [False, False]                 # rule D: a robot is down (fallen, not up again, not yet placed)
        self.down_steps = [0, 0]                   # control steps spent down within rallies (rule D)
        self.getups = [0, 0]                       # times a robot got up by itself within a rally (rule D)
        self.feet_moved: list[list] = []
        self.hist: deque = deque(maxlen=16)
        self.leg: dict = {}
        self.feet0 = None
        self.review_hist = None
        self.pending_toss = [None, None]           # a toss waiting for its step (a platform stroke's), per side
        self.toss_refused: list[dict] = []
        self._start_point()

    @property
    def k(self) -> int:
        return self.worlds[0].k

    # ------------------------------------------------------------------ points
    def next_server(self) -> int:
        """The first server (the toss, Law 6 / D7) serves the first point; then the winner of the last rally (Law 10.3); after a let the
        same server again (Law 14.3)."""
        if not self.points:
            return self.first
        last = self.points[-1]
        return last["server"] if last["winner"] is None else last["winner"]

    def _start_point(self):
        k = self.k
        server = self.next_server()
        right = self.score[server] % 2 == 0
        for s, w in enumerate(self.worlds):
            self.down[s] = False                   # every robot is placed standing for the rally (D4, D10)
            x, y = self.receive_spot(s, right) if s == 1 - server else self.court.spot(right)
            w.place(0, float(x), float(y), W.FACE)
        self.feet0 = None
        self.pending_toss = [None, None]
        hold = np.r_[self.court.spot(right) + np.array(HOLD_OFFSET[:2]), HOLD_OFFSET[2]]
        self.sh.hold(RL.to_side(server, hold))
        self.sh.events.clear()
        self.hist.clear()
        self.leg = {"point": len(self.points), "server": server, "receiver": 1 - server, "right": bool(right),
                    "state": "held", "start": k, "ready": k + C.READY_STEPS,
                    "deadline": k + C.READY_STEPS + C.SERVE_WINDOW_STEPS, "turn": server, "last_hitter": None,
                    "last_k": None, "feet_max": [0.0, 0.0]}
        self.legs.append(self.leg)

    # ------------------------------------------------------------------ the toss (Law 6)
    def toss_open(self) -> bool:
        """The toss's winner may still choose: no choice yet and the first point's serve has not opened."""
        return (self.coin is not None and self.coin["choice"] is None and not self.points and len(self.legs) == 1
                and self.leg.get("state") == "held" and self.k < self.leg["ready"])

    def choose_service(self, side: int, serve: bool) -> dict:
        """Law 6: the toss's winner chooses to serve or to receive first (badminton-g1-8, D7). Before the first point's
        serve opens (its ready step); once. If the order changes, both robots are placed again for it (the first
        point starts anew: its serve opens READY_STEPS later). {"rejected": why} when not allowed."""
        if self.coin is None:
            return {"rejected": "service: there is no toss in this world (practice worlds name who serves first)"}
        if side != self.coin["winner"]:
            return {"rejected": "service: only the side that won the toss chooses (state.serve.toss)"}
        if self.coin["choice"] is not None:
            return {"rejected": f"service: already chosen ({self.coin['choice']})"}
        if not self.toss_open():
            return {"rejected": "service: the choice closed when the first point's serve opened; the toss's winner serves"}
        self.coin["choice"] = "serve" if serve else "receive"
        first = side if serve else 1 - side
        if first != self.first:
            self.first = first
            self.legs.pop()
            self._start_point()
        return {"toss": {"choice": self.coin["choice"], "first_server": "you" if self.first == side else "opponent"}}

    def toss_view(self, side: int) -> dict | None:
        if self.coin is None:
            return None
        o = {"won": self.coin["winner"] == side, "choice": self.coin["choice"],
             "first_server": "you" if self.first == side else "opponent"}
        if self.toss_open():
            o["choose_until_s"] = round(max(0.0, (self.leg["ready"] - self.k) * W.DT), 3)
        return o

    # ------------------------------------------------------------------ the receiver's stance (Law 9)
    STANCE_LATE = 50                               # steps: a stance chosen this late before the ready step waits for
                                                   # the next point

    def receive_spot(self, side: int, right: bool) -> np.ndarray:
        """Where `side` is placed when it receives in its right (left) service court: its chosen stance, else its spot."""
        st = self.stance[side].get("right" if right else "left")
        return np.asarray(st, float) if st is not None else self.court.spot(right)

    def stance_problem(self, right: bool, xy) -> str | None:
        c = self.court
        x, y = float(xy[0]), float(xy[1])
        inside = ((0.0 < x < c.X) if right else (-c.X < x < 0.0)) and -c.Y < y < -c.SHORT
        if not inside:
            return (f"the {'right' if right else 'left'} stance {[round(x, 3), round(y, 3)]} is outside that service "
                    f"court ({'0 < x < ' + format(c.X, '.3f') if right else format(-c.X, '.3f') + ' < x < 0'}, "
                    f"{-c.Y:.3f} < y < {-c.SHORT:.3f}, your frame)")
        return None

    def set_stance(self, side: int, courts: dict) -> dict:
        """BWF Law 9.1.3 (the receiver stands anywhere within its service court): the
        pelvis point where `side` is placed when it receives, per service court ({"right": [x, y] | None, "left": ...};
        None: back to the spot). Taken at once when `side` receives in that court this point and the receiver is ready
        at least STANCE_LATE steps later (the robot is placed there again), else from the next point it receives
        there. A reply dict ({"rejected": why} when a point is outside its service court: nothing changes)."""
        new = dict(self.stance[side])
        for key in ("right", "left"):
            if key not in courts:
                continue
            v = courts[key]
            if v is None:
                new.pop(key, None)
                continue
            why = self.stance_problem(key == "right", v)
            if why:
                return {"rejected": why}
            new[key] = (round(float(v[0]), 4), round(float(v[1]), 4))
        self.stance[side] = new
        out = {"stance": {k: (list(new[k]) if k in new else None) for k in ("right", "left")}}
        leg = self.leg
        court = "right" if leg.get("right") else "left"
        if leg.get("receiver") == side and leg.get("state") == "held" and court in courts and not self.done and \
                not leg.get("machine") and self.k <= leg["ready"] - self.STANCE_LATE:
            x, y = self.receive_spot(side, bool(leg.get("right")))
            self.worlds[side].place(0, float(x), float(y), W.FACE)
            self.down[side] = False
            out["placed_now"] = True
        return out

    def delivered(self) -> bool:
        return self.leg.get("state") not in ("held", "tossed")

    def in_play(self) -> bool:
        return self.leg.get("state") in ("tossed", "served", "rally")

    # ------------------------------------------------------------------ commands
    def command(self, side: int, cmd: dict) -> str | None:
        """A low-level command of the robot's world (world.World.command: walk, walk_plan, plan, release; k0 waits
        for its step)."""
        if self.done or self.leg.get("state") == "done":
            return "the point is over"
        return self.worlds[side].command(0, cmd)

    def toss_problem(self, side: int, pos, h, k_eff=None) -> tuple | None:
        """(why, http code) a toss by `side` taking effect at k_eff is not allowed, or None."""
        leg = self.leg
        if self.done or leg.get("server") != side:
            return "it is not your serve", 409
        if leg.get("state") != "held":
            return "the shuttle was already tossed (one toss per serve)", 409
        k_eff = self.k if k_eff is None else k_eff
        if k_eff < leg["ready"]:
            return (f"the receiver is ready at step {leg['ready']}: the toss would take effect at step {k_eff}; send "
                    "it so that it takes effect then or later (state.serve.opens_in_s)"), 409
        why = C.toss_problem(pos, h, self.worlds[side].ground_xy())
        return (why, 400) if why else None

    def toss(self, side: int, pos, h=0.0):
        bad = self.toss_problem(side, pos, h)
        if bad:
            raise ValueError(bad[0])
        p = np.asarray(pos, float)
        self.sh.launch(RL.to_side(side, p), (0.0, 0.0, C.toss_vz(h)), hitter=side)
        self.leg.update(state="tossed", toss_k=self.k, toss=[round(float(x), 4) for x in p], toss_height=float(h),
                        last_k=self.k)

    # ------------------------------------------------------------------ one control step
    def step(self) -> list[dict]:
        if self.done or self.leg.get("state") == "done":
            return []
        for s, pt in enumerate(self.pending_toss):
            if pt is not None and pt[0] <= self.k:
                self.pending_toss[s] = None
                bad = self.toss_problem(s, pt[1], 0.0)
                if bad:
                    self.toss_refused.append({"k": self.k, "side": s, "why": bad[0]})
                else:
                    self.toss(s, pt[1], 0.0)
        RL.step_all(self.worlds, self.sh)
        out = []
        for s, w in enumerate(self.worlds):
            if not self.lift and self.modes[s] not in ("frozen", "absent"):   # rule D: not lifted within the rally
                if not self.down[s] and w.fallen(0):
                    self.down[s] = True
                    self.falls[s] += 1
                    out.append({"kind": "fall", "side": s, "k": self.k})
                elif self.down[s] and w.upright(0):
                    self.down[s] = False
                    self.getups[s] += 1
                    out.append({"kind": "get_up", "side": s, "k": self.k})
                if self.down[s]:
                    self.down_steps[s] += 1
                continue
            if w.fallen(0):
                self.falls[s] += 1
                xy = w.ground_xy(0)
                w.place(0, float(xy[0]), float(xy[1]), W.FACE)
                out.append({"kind": "fall", "side": s, "k": self.k})
        if self.k == self.leg["ready"]:
            self.feet0 = [w.feet() for w in self.worlds]
            self.soles0 = [w.soles() for w in self.worlds]
            self.leg["positions"] = self._positions()
        if self.k % CAM_EVERY == 0:
            self.hist.append(self.snapshot_view())
        n0 = len(self.points)
        self._referee()
        if len(self.points) > n0:
            out.append({"kind": "point", **{k: self.points[-1][k] for k in ("point", "winner", "how", "score")}})
        return out

    def snapshot_view(self) -> dict:
        return {"k": self.k, "qpos": [self.worlds[0].data.qpos.copy(), self.worlds[1].data.qpos.copy()],
                "sh": tuple(self.sh.p), "shv": tuple(self.sh.v), "live": bool(self.sh.live or self.sh.stopped)}

    # ------------------------------------------------------------------ the referee
    def _feet(self):
        """Law 9.1.4 from the ready step until the serve is delivered: the side(s) with a foot whose part in contact with
        the court did not stay in a stationary position (sole_fault); feet_max keeps the ankle's horizontal travel."""
        if self.feet0 is None or self.delivered():
            return []
        bad = []
        for s, w in enumerate(self.worlds):
            f, f0 = w.feet(), self.feet0[s]
            moved = float(np.max(np.hypot(*(f[:, :2] - f0[:, :2]).T)))
            self.leg["feet_max"][s] = max(self.leg["feet_max"][s], moved)
            soles0 = getattr(self, "soles0", None)
            if soles0 is None:
                continue
            fault = sole_fault(soles0[s], w.soles())
            if fault is not None:
                bad.append((s, *fault))
        return bad

    def _positions(self):
        """Law 9.1.3 at the ready step: the sides with a foot outside their service court (the
        server's and the receiver's diagonally opposite ones; both feet inside, not on a line: [(side, foot xy)])."""
        bad = []
        if self.leg.get("machine"):
            return bad
        for s, w in enumerate(self.worlds):
            if self.modes[s] in ("frozen", "absent"):
                continue
            for f in w.feet():
                x, y = float(f[0]), float(f[1])
                c = self.court
                inside = ((0.0 < x < c.X) if self.leg["right"] else (-c.X < x < 0.0)) and -c.Y < y < -c.SHORT
                if not inside:
                    bad.append((s, (round(x, 3), round(y, 3))))
                    break
        return bad

    def _referee(self):
        leg, sh = self.leg, self.sh
        ev, sh.events = list(sh.events), []
        server, receiver = leg["server"], leg["receiver"]
        pos = leg.pop("positions", None)
        if pos:
            if len(pos) == 2:
                return self._end_point(None, "let: both robots stood outside their service courts at the serve "
                                             "(Law 9.1.3)")
            s, f = pos[0]
            who = "serve_fault:position" if s == server else "receive_fault:position"
            return self._end_point(1 - s, f"{who}: side {s}'s foot at {f} is outside its service court when the "
                                          "serve opens (Law 9.1.3)", fault=s)
        bad = self._feet()
        if bad:
            if len(bad) == 2:
                return self._end_point(None, "let: both robots' feet moved before the serve was delivered (Law 14.2.2)")
            s, foot, moved, lift = bad[0]
            who = "serve_fault:moved" if s == server else "receive_fault:moved"
            return self._end_point(1 - s, f"{who}: side {s}'s {foot} foot moved {moved * 100:.1f} cm (lifted "
                                          f"{lift * 100:.1f} cm): the part of it on the court did not stay in place "
                                          "before the serve was delivered (Law 9.1.4)", fault=s)
        state = leg["state"]
        hit = next((e for e in ev if e["kind"] == "hit"), None)
        net = next((e for e in ev if e["kind"] == "net"), None)
        land = next((e for e in ev if e["kind"] == "land"), None)
        body = next((e for e in ev if e["kind"] == "body"), None)

        def touched():                                 # BWF Law 13: the shuttle touched a robot
            b = body["side"]                           # (any link but the racket): that side's fault
            what = ("serve_fault:body" if b == server else "receive_fault:body") if state in ("tossed", "served") \
                else "fault:body"
            return self._end_point(1 - b, f"{what}: the shuttle touched side {b}'s {body['geom']} at "
                                          f"{body['pos']} (Law 13)", fault=b)
        if state == "held":
            if self.k >= leg["deadline"]:
                self._end_point(receiver, f"serve_fault:undue_delay: the server did not toss within "
                                          f"{C.SERVE_WINDOW_STEPS * W.DT:.0f} s (Law 9.1.1)", fault=server)
            return
        if state == "tossed":
            if hit is not None:
                self._shot(hit)
                if hit["pos"][2] > C.SERVE_MAX_Z:
                    return self._end_point(receiver, f"serve_fault:too_high: the shuttle was hit {hit['pos'][2]:.2f} m "
                                                     f"high, above {C.SERVE_MAX_Z} m (Law 9.1.6)", fault=server)
                if hit["v_out"][2] <= 0.0:
                    return self._end_point(receiver, "serve_fault:not_upwards: the serve did not go upwards (Law 9.1)",
                                           fault=server)
                leg.update(state="served", turn=receiver, last_hitter=server, last_k=self.k, delivered_k=self.k)
                self.feet_moved.append([round(x, 4) for x in leg["feet_max"]])
                sh.hitter = receiver
                if body is not None and body["k"] >= hit["k"]:
                    state = "served"
                    return touched()
                self._hit_cap()
                if leg["state"] == "done" or (net is None and land is None):
                    return
                state = "served"                   # the serve's own net or floor contact in the same step: below
            elif body is not None:
                return touched()
            elif land is not None or net is not None or self.k - leg["last_k"] >= LEG_STEPS:
                return self._end_point(receiver, "serve_fault:missed: the server missed the shuttle (Law 9.1.8)",
                                       fault=server)
            else:
                return
        h, t = leg["last_hitter"], leg["turn"]
        serve = state == "served"
        if hit is not None and hit["side"] == t:
            self._shot(hit)
            leg.update(state="rally", turn=h, last_hitter=t, last_k=self.k)
            sh.hitter = h
            if body is not None and body["k"] >= hit["k"]:
                state = "rally"
                return touched()
            self._hit_cap()
            if leg["state"] == "done" or (net is None and land is None):
                return
            h, t, serve = t, h, False              # the shot's own net or floor contact in the same step: below
        if body is not None:
            return touched()
        if net is not None:
            what = "serve_fault:net: the serve" if serve else "fault: the shot"
            if net.get("outside"):                     # Law 13.3.2
                return self._end_point(t, f"{what} of side {h} passed outside the net post (x={net['x']:.2f}, "
                                          f"height {net['z']:.2f} m; Law 13.3.2)", fault=h)
            return self._end_point(t, f"{what} of side {h} hit the net (x={net['x']:.2f}, height {net['z']:.2f} m)",
                                   fault=h)
        if land is not None:
            Lh = RL.to_side(h, [land["x"], land["y"], 0.0])
            Lt = RL.to_side(t, [land["x"], land["y"], 0.0])
            where = f"x={Lt[0]:.2f}, y={Lt[1]:.2f} in side {t}'s frame"
            if Lh[1] < 0:
                return self._end_point(t, f"fault: side {h}'s shot came down on its own half", fault=h)
            if serve:
                if not self.court.in_service(Lt[0], Lt[1], leg["right"]):
                    return self._end_point(t, f"serve_fault:out: the serve landed outside the service court ({where})",
                                           fault=h)
                return self._end_point(h, f"winner: the serve landed in ({where}) unreturned")
            if self.court.in_court(Lh[0], Lh[1], +1):
                return self._end_point(h, f"winner: side {h}'s shot landed in ({where})")
            return self._end_point(t, f"fault: side {h}'s shot landed out ({where})", fault=h)
        if self.k - leg["last_k"] >= LEG_STEPS:
            return self._end_point(h, f"side {t} did not play the shuttle within {LEG_STEPS * W.DT:.0f} s", fault=t)

    def _hit_cap(self):
        """badminton-g1-7 (OURGAPS 11-03): the match's MAX_HITS-th hit ends the rally at once (no point: a let) and with it
        the match (_end_point: the side ahead wins, level: the side that won the last point), so a rally and the match
        have a finite length (sport.toml [termination]). A practice drill (balls_cap) has its own end."""
        if self.hits >= MAX_HITS and not getattr(self, "balls_cap", None):
            return self._end_point(None, f"match_limit: the match's {MAX_HITS}th hit ends the rally and the match")

    def _shot(self, hit):
        self.hits += 1
        self.shots.append({"point": self.leg["point"], "side": hit["side"], "k": hit["k"],
                           "serve": self.leg["state"] == "tossed", "pos": [round(x, 3) for x in hit["pos"]],
                           "speed": round(hit["speed"], 3), "racket_speed": round(hit["racket_speed"], 3),
                           "offcentre": round(hit["offcentre"], 4), "m_eff": round(hit["m_eff"], 4)})

    def match_over(self) -> bool:
        if getattr(self, "balls_cap", None):       # a practice machine drill of N feeds (plugin.Machine balls)
            return len(self.points) >= self.balls_cap
        hi, lo = max(self.score), min(self.score)
        return (hi >= WIN_POINTS and hi - lo >= 2) or hi >= CAP_POINTS

    def _end_point(self, winner, how: str, fault=None):
        """winner 0 / 1, or None (a let: the point is replayed)."""
        if winner is not None:
            self.score[winner] += 1
        self.review_hist = list(self.hist)
        self.points.append({"point": len(self.points), "winner": winner, "how": how, "score": list(self.score),
                            "step": self.k, "let": winner is None, "server": self.leg["server"], "fault": fault})
        self.leg["state"] = "done"
        self.sh.live, self.sh.hitter = False, None
        if self.match_over():
            self.winner, self.done = (0 if self.score[0] > self.score[1] else 1), True
        elif not getattr(self, "balls_cap", None) and (self.hits >= MAX_HITS or len(self.points) >= MAX_POINTS):
            # (a practice machine drill of N feeds, or /set's scene drills: the drill's own end)
            last = next((p["winner"] for p in reversed(self.points) if p["winner"] is not None), 1 - self.first)
            self.winner = 0 if self.score[0] > self.score[1] else 1 if self.score[1] > self.score[0] else last
            self.points[-1]["cap"] = True
            self.done = True

    def next_point(self):
        """After the review of a point: the next one (the robots placed at their spots)."""
        if not self.done and self.leg.get("state") == "done":
            self._start_point()

    # ------------------------------------------------------------------ hashes
    def digest_parts(self) -> list:
        out = []
        for w in self.worlds:
            out += w.digest_parts()
        return out

    def serve_view(self, side: int) -> dict:
        """The serve as `side` sees it: who serves, the court, the phase, the clock."""
        leg, k = self.leg, self.k
        you = leg.get("server") == side
        st = leg.get("state")
        phase = ("waiting" if k < leg["ready"] else "open") if st == "held" else \
            "tossed" if st == "tossed" else "done"
        o = {"you_serve": you, "court": "right" if leg.get("right") else "left", "phase": phase}
        if st == "held":
            o["opens_in_s"] = round(max(0.0, (leg["ready"] - k) * W.DT), 3)
            if you:
                o["deadline_in_s"] = round(max(0.0, (leg["deadline"] - k) * W.DT), 3)
        if leg.get("toss_k") is not None:
            o["tossed_at_step"] = int(leg["toss_k"])
        if self.coin is not None and not self.points:     # the toss for service (Law 6), until the first point ends
            o["toss"] = self.toss_view(side)
        return o
