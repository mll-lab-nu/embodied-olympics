"""The scripted pair of the single format (levels 1-3): two robots that read the ball's true state (they are part of
the world) and play it over the net through the same planner as the players' high level. A level is how late they
react, how well they judge the ball (read_m: their reading of its position, 4 x that of its velocity per second) and
the wind (wind_m_s: off by about that for the match), how far off they aim, how they serve and attack (a free ball or
a drive), how many touches they play (touches: a beginner plays every ball straight back over; L2 and L3 pass to the
partner, who plays it over: no set, a G1's overhead swings often meeting its own body) and whether they serve at the
receiver that has returned their services worse (target: L2, L3). They play the ball with one palm, both if neither
can (two side by side turn a ball a few cm off their middle aside). Every level aims its next service by half its
last one's error (landing and top) and first moves the palm upwind of the toss's drift. Their swings are the
platform's, previewed: one that would hit the body is not made; while none can be made, the robot walks to where it
would stand and looks again; its partner keeps GIVE out of its way. The levels are set so that simple players lose
to each and L2, L3 beat L1 (docs/screening/beachvolleyball.md)."""
from __future__ import annotations

import math

import numpy as np

import plan as P
from core.rng import stream
from court import HALF_L, HALF_W
from referee import in_service_flight
from tactics import SERVE_DROP, SERVE_SHIFT_MIN, SERVE_TOSS, SHIFT_S, Flight, serve_stand, stance

SETTLE = 50                    # control steps from a placement to the toss

# L1, a beginner: slow (1.0 s: the slowest of 1.2 / 1.0 / 0.8 s at which the simple players lose), misjudges the ball
# (by 6 cm its one touch went off a G1's palm, about 8 x 10 cm) and the wind, aims loose, serves high, short and in the
# middle. target: serves at the receiver that returns them worse.
LEVELS = {1: {"react": 100, "aim_m": 3.0, "attack": "free", "serve_apex": 4.8, "touches": 1, "read_m": 0.03,
              "wind_m_s": 1.0, "serve_x": (3.6, 4.6), "serve_y": 0.6, "serve_aim_m": 0.3},
          2: {"react": 15, "aim_m": 1.2, "attack": "drive", "serve_apex": 4.4, "touches": 2, "read_m": 0.02,
              "wind_m_s": 0.5, "serve_x": (3.6, 5.6), "serve_y": 1.8, "serve_aim_m": 0.8, "target": True},
          3: {"react": 15, "aim_m": 0.6, "attack": "drive", "serve_apex": 4.3, "touches": 2, "read_m": 0.0,
              "wind_m_s": 0.2, "serve_x": (3.6, 5.6), "serve_y": 2.3, "serve_aim_m": 0.6, "target": True}}
                                                       # (lengths: 2 x those of the 6 x 3.05 m court they were set on)
CONTACT = {1: 0.85, 2: 1.30, 3: 1.30}                  # contact height of the 1st, 2nd and 3rd hit
SET, ATTACK = (1.8, 0.0), (1.6, 1.2)                   # where the set and the attack are made (x from the net, y)
DEFEND = 4.0                                           # m off the net: where the pair waits after its attack
GIVE = 0.8                                             # m: the partner keeps at least this far from where the hitter
                                                       # stands (two robots after one ball meet arm to arm)


class Team:
    def __init__(self, match, robots, level):
        self.m, self.robots, self.tech = match, robots, LEVELS[level]
        self.g = stream(match.cfg, f"scripted/{level}")
        wind = match.W.wind[:2] + self.g.normal(0, self.tech["wind_m_s"], 2)   # its reading of the wind
        self.flight = Flight(match.W.spec["ball"] | {"air_density_kg_m3": match.W.spec["air_density_kg_m3"]}, wind)
        self.stand = match.robot_spec["walking"]["stand_trunk_m"]
        self.misses, self.served_to = {}, None   # the receivers' services not returned (the serves won), whose
        self.serve_err, self.aimed = {}, None    # half -> our services' (landing x, y, apex) past their aim (half the
        self.new_rally()                         # error more after each, as the reference's)

    def new_rally(self):
        self.watch(over=True)
        p = self.m.points[-1] if self.m.points else None         # our service won the last point: its receiver
        if p and self.served_to is not None and p["server"] in self.robots and p["winner"] == self.m.team[p["server"]]:
            self.misses[self.served_to] = self.misses.get(self.served_to, 0) + 1   # did not return it
        self.served_to = None
        self.ch = self.m.channels                                # robot -> (placement, channels): plan.channels
        self.planned, self.tossed, self.wait = None, False, int(self.tech["react"])
        self.aimed, self.seen, self.shifted = None, None, None   # (half, aim) of our service in flight, its
                                                                 # flight seen (last state, top); the step its palm
                                                                 # is upwind of the toss's drift

    def act(self):
        m = self.m
        r, b = m.rally, m.W.ball
        if not r.served:                                 # the service is the server's own timing, not a reaction
            if m.server in self.robots:
                self.serve()
            return
        self.watch()
        self.wait -= 1
        if self.wait > 0:
            return
        self.wait = int(self.tech["react"])
        h = m.side_of_robot(self.robots[0])
        hits = r.hits if r.owner == h else 0
        if hits >= 3:
            return
        e = self.tech["read_m"]                                  # how far off it judges the ball (per look)
        path = self.flight.path(b.p + self.g.normal(0, e, 3), b.v + self.g.normal(0, 4 * e, 3))
        nxt = hits + 1 if r.owner == h else 1
        if not self.coming(path, h):                     # going (or gone) to the other half: not ours to play
            if self.planned != "defend" and r.last_side == h:
                self.planned = "defend"
                self.defend(h)
            return
        last = r.last.get("robot") if r.owner == h and r.last else None
        if "ways" in self.tech:                                  # a level's own list (b9.py's upper bound: all)
            ways = [tuple(w) for w in self.tech["ways"]]
        else:                                                    # one palm first (two side by side turn a ball a
            ways = [("right", False), ("left", False), ("both", False)]   # few cm off their middle), then both
            if nxt > 1:
                ways = [("right", True), ("left", True)] + ways
        role = self.role(nxt)
        chase = None
        for arm, overhead in ways:
            plan = self.aim(path, h, nxt, arm, overhead, role)
            if plan is None:
                continue
            t, centre, n, speed, stand = plan
            who = self.pick(nxt, centre, last)
            key = (who, nxt, round(centre[0], 1), round(centre[1], 1))
            if key == self.planned:
                return
            steps = self.steps(h, t, arm, centre, n, speed, stand)
            chase = chase or (who, steps[0])
            if self.feasible(who, h, t, arm, centre, n, speed, stand) and self.together(who, steps):
                break
        else:                                            # no hit planned for this touch yet and none it can make: it
            if chase and not (isinstance(self.planned, tuple) and self.planned[1] == nxt):   # walks there, looks again
                self.intent(*chase)
            return
        yaw = 0.0 if h < 0 else math.pi
        self.planned = key
        other = next(i for i in self.robots if i != who)
        spot = self.clear_of(np.array({1: (h * (SET[0] + 0.5), SET[1]), 2: (h * (ATTACK[0] + 0.5), h * ATTACK[1]),
                                       3: (h * DEFEND, -1.0 * math.copysign(1, centre[1] or 1))}[role]), stand, h)
        self.intent(other, {"type": "move", "x": spot[0], "y": spot[1], "yaw": yaw})   # the partner gets ready

    @staticmethod
    def clear_of(spot, stand, h) -> list:
        """The partner's spot moved GIVE away from where the hitter stands if nearer (on our half)."""
        off = spot - np.asarray(stand[:2], float)
        if np.linalg.norm(off) < GIVE:
            u = off / np.linalg.norm(off) if np.linalg.norm(off) > 1e-6 else np.array([0.0, -math.copysign(1, stand[1])])
            spot = np.asarray(stand[:2], float) + GIVE * u
        return [h * min(HALF_L, max(0.5, h * float(spot[0]))), min(HALF_W, max(-HALF_W, float(spot[1])))]

    def watch(self, over=False):
        """Our service in flight: its last state and highest point; once it is played or down, half its landing's and
        top's error past the aim more into serve_err."""
        r, b = self.m.rally, self.m.W.ball
        if not self.aimed:
            return
        if not over and in_service_flight(r) and r.last["robot"] in self.robots:
            self.seen = (b.p.copy(), b.v.copy(), max(b.p[2], self.seen[2] if self.seen else 0.0))
            return
        if self.seen:
            h, aim = self.aimed
            path = self.flight.path(*self.seen[:2])
            got = np.array([*path[-1][1][:2], max(self.seen[2], max(q[1][2] for q in path))])
            self.serve_err[h] = self.serve_err.get(h, np.zeros(3)) + 0.5 * (got - aim)
        self.aimed = self.seen = None

    def feasible(self, who, h, t, arm, centre, n, speed, stand) -> bool:
        ch = dict(P.channels(self.ch, self.m.W, who))
        return not any(P.check(ch, self.m, who, cmd) for cmd in self.steps(h, t, arm, centre, n, speed, stand))

    @staticmethod
    def steps(h, t, arm, centre, n, speed, stand):
        yaw = 0.0 if h < 0 else math.pi
        return [{"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": yaw},
                {"type": "hit", "in_s": t, "arm": arm, "p": list(centre), "n": list(n), "speed": speed}]

    def aim(self, path, h, nxt, arm, overhead, role):
        """(time, palm centre, normal, speed, where to stand) for our hit number nxt in that role (outgoing): the
        contact height is the one at which the robot, standing, meets the ball with its arm square to the stroke
        (tactics.stance), found in a few rounds."""
        z = CONTACT[nxt] if overhead else CONTACT[1]
        facing = (-h, 0.0)
        for _ in range(4):
            got = self.flight.down_through(path, z)
            if got is None or got[0] < 0.3:
                return None
            t, p, v = got
            n, speed = self.flight.plate(v, self.outgoing(role, p, h))
            centre = p - n * (self.flight.r + 0.01)
            stand, dz = stance(centre, n, facing, arm, overhead, self.stand)
            if abs(dz) < 0.02:
                return t, centre, n, speed, stand
            z = min(1.55, max(0.55, z - dz))
        return None

    def defend(self, h):
        """After our attack: both back to defence."""
        yaw = 0.0 if h < 0 else math.pi
        for i, y in zip(self.robots, (1.5, -1.5)):
            self.intent(i, {"type": "move", "x": h * DEFEND, "y": y, "yaw": yaw})

    def coming(self, path, h) -> bool:
        """The ball comes down on our half (or near it)."""
        end = path[-1][1]
        return end[0] * h > -0.5

    def pick(self, nxt, p, last) -> int:
        if nxt == 1:
            return min(self.robots, key=lambda i: math.hypot(*(np.array(self.pos(i)) - p[:2])))
        return next(i for i in self.robots if i != last) if last in self.robots else self.robots[0]

    def pos(self, i):
        st = self.m.W.robot_state(i)
        return st["x"], st["y"]

    def role(self, nxt) -> int:
        """Our hit number nxt as 1 (the pass to the setter), 2 (the set) or 3 (over the net): a level that plays
        fewer touches sends its last one over."""
        return 3 if nxt >= self.tech.get("touches", 3) else nxt

    def outgoing(self, role, p, h) -> np.ndarray:
        """The ball's velocity after our hit in that role (1 the pass, 2 the set, 3 over) from point p (we defend half
        h)."""
        aim = self.tech["aim_m"]
        if role == 1:
            return self.flight.launch(p, [h * self.tech.get("set_x", SET[0]), SET[1], CONTACT[2]], 2.8)
        if role == 2:
            return self.flight.launch(p, [h * ATTACK[0], h * ATTACK[1], CONTACT[3]], CONTACT[3] + 1.0)
        tx, ty = -h * float(self.g.uniform(3.2, HALF_L - 0.8)), float(self.g.uniform(-HALF_W + 0.8, HALF_W - 0.8))
        tx += float(self.g.normal(0, aim))
        ty = float(np.clip(ty + self.g.normal(0, aim), -HALF_W + 0.2, HALF_W - 0.2))
        apex = {"free": 3.2, "drive": 2.6}[self.tech["attack"]]
        return self.flight.launch(p, [tx, ty, 0.1], apex)

    def serve(self):
        m = self.m
        i = m.server
        if not self.tossed and m.W.ball.held == i:
            if self.shifted is None:                                   # (the robots settle on their feet after
                self.shifted = max(self.shift(i), m.k + SETTLE)        # a placement: a toss then is weak)
            if m.k < self.shifted:
                return
            if self.together(i, [{"type": "toss", "height": SERVE_TOSS}]):   # the ball leaves the palm on its own
                self.tossed = float(m.W.ball.p[2])
                self.planned = None
            return
        if m.W.ball.held is not None or self.planned == "serve":
            return
        b = m.W.ball
        h = m.side_of_robot(i)
        tx = -h * float(self.g.uniform(*self.tech["serve_x"])) + float(self.g.normal(0, self.tech["serve_aim_m"]))
        y0 = float(self.g.uniform(-self.tech["serve_y"], self.tech["serve_y"]))
        them = [k for k in range(4) if self.m.team[k] != self.m.team[i]]
        if self.tech.get("target") and len(set(self.misses.get(k, 0) for k in them)) > 1:   # at the worse receiver
            y0 = float(np.clip(self.pos(max(them, key=lambda k: self.misses.get(k, 0)))[1], -self.tech["serve_y"],
                               self.tech["serve_y"]))
        self.served_to = min(them, key=lambda k: math.hypot(self.pos(k)[0] - tx, self.pos(k)[1] - y0))
        ty = float(np.clip(y0 + self.g.normal(0, self.tech["serve_aim_m"]), -HALF_W + 0.2, HALF_W - 0.2))
        got = self.flight.down_through(self.flight.path(b.p, b.v), self.tossed - SERVE_DROP)   # below its start:
        if got is None:                                                                        # the palm swings up
            return
        t, p, v = got
        aim = np.array([tx, ty, self.tech["serve_apex"]])
        tx_, ty_, apex = aim - self.serve_err.get(h, np.zeros(3))
        n, speed = self.flight.plate(v, self.flight.launch(p, [tx_, ty_, 0.1], apex))
        centre = p - n * (self.flight.r + 0.01)
        hit = {"type": "hit", "in_s": t, "arm": "right", "p": list(centre), "n": list(n), "speed": speed}
        stand = serve_stand(centre, h)                                         # the wind took it: a step
        stand[0] = h * max(HALF_L + 0.1, abs(stand[0]))                        # 12.4.3: behind the end line
        move = {"type": "move", "x": float(stand[0]), "y": float(stand[1]), "yaw": 0.0 if h < 0 else math.pi}
        if self.together(i, [hit]) or self.together(i, [move, hit]):
            self.planned, self.aimed = "serve", (h, aim)

    def shift(self, i) -> int:
        """The palm upwind of how far the wind takes our toss by the time the ball comes down to the contact (its
        drift goes as the toss's time squared), as the reference player's: the step from which to toss."""
        m = self.m
        b, c = m.W.ball.p, m.W.data.geom_xpos[m.W.palms[i][1]]
        got = self.flight.down_through(self.flight.path(b, [0.0, 0.0, math.sqrt(2 * 9.81 * SERVE_TOSS)]),
                                       b[2] - SERVE_DROP)
        drift = np.zeros(2) if got is None else got[1][:2] - b[:2]
        hit = {"type": "hit", "in_s": SHIFT_S, "arm": "right", "p": [float(c[0] - drift[0]), float(c[1] - drift[1]),
               float(c[2])], "n": [0.0, 0.0, 1.0], "speed": 0.0}
        if np.linalg.norm(drift) > SERVE_SHIFT_MIN and self.together(i, [hit]):
            return m.k + int(round(SHIFT_S * P.RATE)) + P.LEAD
        return m.k

    def intent(self, i, cmd) -> None:
        low, _ = P.lower_intent(P.channels(self.ch, self.m.W, i), self.m, i, cmd)
        if low:
            self.m.W.command(i, low)

    def together(self, i, cmds) -> bool:
        """Apply intents of robot i: all checked first (a hit that fails would leave the robot moved to the wrong spot),
        then lowered and sent in turn (a hit's preview sees the walk sent before it, and refuses a swing that would hit
        the body, as the players'). Whether every one was made (a walk may go without its hit: the robot is on its
        way)."""
        ch = dict(P.channels(self.ch, self.m.W, i))
        if any(P.check(ch, self.m, i, cmd) for cmd in cmds):
            return False
        for cmd in cmds:
            low, why = P.lower_intent(P.channels(self.ch, self.m.W, i), self.m, i, cmd)
            if why:
                return False
            if low:
                self.m.W.command(i, low)
        return True
