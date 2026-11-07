"""L3, the match format's strongest official level (scripted.TOP = 3; level 4 before revision 35): a world plugin of
the official world, declared non-peer (sport.toml [formats.match] peer_text, [[asymmetry]] BP2). Its robots are the scripted pair's (scripted.py: the same G1 model
and limits, the platform's runner on the legs, the server on FALCON, the impulse law at every contact, its strokes and
blocks through the same arbiter as rows of joint targets, its plays planned off the world thread); what it knows is
what no player knows:
  ground truth    the ball's and the wind's true state, and the other side's robots' (where they stand, how they move)
  their commands  the commands the other side has sent that are in force (joint rows, walking commands): it plays the
                  world on from its snapshot with them (foresee), so it sees where their hit already under way sends
                  the ball before the ball is hit, and it aims where their walking commands take their robots
Its play: the levels' receive planned a step a play (scripted.py receive: a stance by the runner's previews, the arm
aimed on them and planned again near the contact, the waist turning the trunk upright) on the true ball, its stance
taken early for a ball it foresees (their service once its commands are in force: the server's arm plan or
the toss; their hits);
a pass and an attack (two touches); its services at the receivers' weak spots (short, just behind the net: the hardest
to receive; or a deep corner: the spot farthest from both receivers), as low as legal; its attacks to the open space (the point of the
other half farthest from where their robots are going)."""
from __future__ import annotations

import math

import numpy as np

import scripted as S
from court import HALF_L, HALF_W, SCALE

TOP = S.TOP
TECH = {"react": 5, "aim_m": 0.0, "read_m": 0.0, "wind_m_s": 0.0, "touches": 2, "serve_x": (3.6 * SCALE, 5.6 * SCALE),
        "serve_y": 2.3 * SCALE, "serve_aim_m": 0.0, "serve_high": 0.1, "legs": "runner", "serves": "serves_fast.json",
        "swing": S.SWING, "rise": S.SWING_RISE, "ready": S.READY_STAGGER,
        **S.RX, **S.RX_FRESH, "policy": True, "second": True}                          # (its block search per play as the levels': scripted.receive;
                                                       # its services L3's: the flat, fast ones, scripted.recipes)
FORESEE = 120                                          # control steps the world is played on to see their hit's ball
GOING_S = 1.0                                          # s: where their robots are going (their walking commands)
SPOTS = [(1.2 * SCALE, y * SCALE) for y in (-1.8, 0.0, 1.8)] + [(HALF_L - 0.6, s * (HALF_W - 0.6)) for s in (-1, 1)]
                                                       # (m from the net, y): its services' spots (the receivers'
                                                       # weak spots: b9's services, 12 x 6 m, scaled; short ones behind
                                                       # the net received in 0-26 %)
BACKUP = [(x * SCALE, y * SCALE) for x in (4.2, 5.0) for y in (-1.5, 0.0, 1.5)]
                                                       # (m from the net, y): where no spot can be reached
NEAR = 1.2 * SCALE                                     # m: a spot is served if a recipe's ball comes down this close
OPEN = [(x, y) for x in np.arange(1.5 * SCALE, HALF_L - 0.45, 0.5)
        for y in np.arange(-HALF_W + 0.5, HALF_W - 0.45, 0.5)]
                                                       # (m from the net, y): the points its attacks may aim at


class Privileged(S.Team):
    def __init__(self, match, robots, level=TOP, lead=S.PLAN_LEAD, lag=None):
        super().__init__(match, robots, level, lead, tech=TECH, lag=lag)

    def play(self):
        r = self.m.rally
        if self.policy_play() or self.second_play():     # their service from the toss: the receiving policy,
            return                                       # then the second touch's (scripted.py; nothing foreseen)
        if (not r.served and self.m.server not in self.robots and not self.tech.get("policy")
                and (r.tossed or self.serve_in_force())):
            h = self.m.side_of_robot(self.robots[0])     # their service under way: where their stroke in force sends
            if r.tossed:                                 # it (foresee); before the toss, our block once it is seen,
                return self.away(h)                      # else as the levels (our receivers where they wait)
            self.plans()
            path = self.foresee(h)
            if path is not None and self.coming(path, h):
                return self.plan_block(path, h, 1, None)
        super().play()

    def serve_in_force(self) -> bool:
        """Their server's arms under a plan with rows still to come (or one waiting for its step): its service's
        commands in force, which foresee plays on before the toss."""
        i, W = self.m.server, self.m.W
        P = W.arbs[i].plans.get("arms")
        return W.pending[i] is not None or (P is not None and P["i"] < len(P["Q"]))

    def them(self) -> list:
        return [j for j in range(4) if self.m.team[j] != self.m.team[self.robots[0]]]

    def away(self, h):
        """The ball on the other side: where their committed commands send it (foresee); coming to us, our block for
        it now (its stance taken early); else back to defend, as the levels."""
        self.plans()
        path = self.foresee(h)
        if path is not None and self.coming(path, h):
            return self.plan_block(path, h, 1, None)
        super().away(h)

    def foresee(self, h):
        """The ball's path once it next comes over to half h or is next hit by them, the world played on from now with
        the commands in force (the other side's too: their swing under way meets the ball), FORESEE steps at most:
        [(s from now, position, velocity)] by the true flight from there, or None (it lands, or neither by then)."""
        W = self.m.W.copy()
        for k in range(FORESEE):
            events = W.step()
            if any(e["kind"] == "land" for e in events):
                return None
            b, hit = W.ball, any(e["kind"] == "touch" and e["robot"] in self.them() for e in events)
            if b.held is None and (hit or b.p[0] * h > 0 and b.v[0] * h > 0):
                return [(t + (k + 1) / S.P.RATE, p, v) for t, p, v in self.flight.path(b.p, b.v)]
        return None

    def serve_plan(self, i, tried=()):
        """Our service's aim: of SPOTS, then the levels' depths across the court (BACKUP), the first a recipe's legal
        service comes down near (NEAR), the ones farthest from both receivers (where they truly stand) first; a search,
        so planned off the world thread; none near: the levels' (scripted.py serve_plan)."""
        self.plans()
        h, them = self.m.side_of_robot(i), self.them()
        apex = self.tech["serve_high"]                    # (as low as legal: no apex minimum)
        aims = sorted((np.array([-h * x, y]) for x, y in SPOTS + BACKUP),
                      key=lambda a: -min(math.dist(a, self.pos(j)) for j in them))
        for aim in aims:
            target = aim - self.serve_err.get(h, np.zeros(2))
            got = [x for x in self.serve_recipes(i, target, h, apex, NEAR) if x[0] not in tried]
            if got:
                self.served_to = min(them, key=lambda j: math.dist(aim, self.pos(j)))
                return {"h": h, "aim": aim, "target": target, "apex": apex}
        return super().serve_plan(i, tried)                # (no spot near: any legal service, as the levels)

    def target(self, h) -> np.ndarray:
        """Our attack's aim: of OPEN, the point farthest from where their robots are going (their true positions
        moved GOING_S on by their walking commands in force), the deeper one of two as far."""
        going = []
        for j in self.them():
            st = self.m.W.robot_state(j)
            c, s = math.cos(st["yaw"]), math.sin(st["yaw"])
            vx, vy = st["walk"][0], st["walk"][1]
            going.append((st["x"] + GOING_S * (c * vx - s * vy), st["y"] + GOING_S * (s * vx + c * vy)))
        best = max(OPEN, key=lambda q: (min(math.dist((-h * q[0], q[1]), g) for g in going), q[0]))
        return np.array([-h * best[0], best[1]])
