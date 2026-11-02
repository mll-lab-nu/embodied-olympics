"""The referee of a rally (FIVB Official Beach Volleyball Rules 2025-2028): one function per rule, each reading the
world's events and the rally so far; the first fault or the ball's landing ends the rally. It never changes physics.

Events (from the world, in time order):
  touch     {robot, side, t, part: "palm"|"body", palm_x, palm_z, robot_x, robot_y, vx, top}   the ball met a robot
                                                (robot_x, robot_y: where it stands, its pelvis; vx: after; top: the
                                                highest its centre rose since its previous contact)
  net       {robot, side, t}                                                  a robot touched the net (between antennae)
  cross     {t, point, inside}                                                the ball crossed the net's plane
  under     {t}                                                               the ball passed completely under the net
  antenna   {t}                                                               the ball touched an antenna
  land      {t, point, top}                                                   the ball touched the sand
  toss      {robot, side, t}                                                  the server tossed it
  bump      {robots: [i, j], sides: [si, sj], t, point}                       two robots in contact (the plugin's,
                                                                              sampled every control step)
A touch also carries near: the robots of the other side standing past the net's plane within INTERFERE_M of the ball
(the plugin's; for 11.2).
A side is -1 or +1: the half of the court (x < 0 or x > 0) it defends at the moment. The service hit is the server's
palm touch after its toss (service_hit).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from court import HALF_L, HALF_W, NET_TOP, in_court

ONE_ACTION_S = 0.08              # contacts of one robot this close in time are one hit (9.2.2.1-2, the two palms)
SERVE_S = 5.0                    # 12.4.4
NEAR_NET = 1.0                   # m: a blocker is this close to the net (14.1.1)
HOLD_S = 0.2                     # s: one hit's contacts lasting longer than this from its first are a catch (9.2.2);
                                 # the longest one hit in 320 reference matches (both sides): 0.112 s
INTERFERE_M = 1.0                # m: a robot past the net's plane this close (horizontally, its pelvis) to the ball
                                 # when an opponent hits it hinders that hit (11.2): our choice (the rules give no
                                 # distance), about a G1's arm reach (0.6 m) and its half width (0.25 m) round the
                                 # hitter's swing; farther off, being there is no fault


@dataclass
class Rally:
    server: int                  # robot index
    serving_side: int
    whistle_t: float
    tossed: bool = False
    toss_t: float | None = None  # when the toss let the ball go
    served: bool = False
    hits: int = 0                # hits of the side in possession
    owner: int = 0               # the side in possession (0 before the serve)
    received: bool = False       # the receiving side has touched the ball (a fault before that is a service fault)
    last: dict | None = None     # the last hit
    last_side: int = 0           # the side that touched the ball last
    blocked: bool = False        # the side in possession's first contact was a block
    attack_done: bool = False    # the side in possession has made its attack hit (the ball heads across)


def decide(r: Rally, ev: dict):
    """(winning side, rule, reason) if this event ends the rally, else None; updates the rally."""
    kind = ev["kind"]
    if kind == "toss":
        r.tossed, r.toss_t = True, ev["t"]
        return None
    if kind == "touch" and service_hit(r, ev):
        return hinder(r, ev) or serve_position(r, ev) or start_play(r, ev)
    if kind == "touch":
        return (touch_before_serve(r, ev) or hinder(r, ev) or block_on_serve(r, ev) or reach_over(r, ev)
                or count_hit(r, ev))
    if kind == "bump":
        return opponent_contact(r, ev)
    if kind == "net":
        return net_touch(r, ev)
    if kind == "cross":
        return outside_crossing_space(r, ev)
    if kind == "under":
        return fault(r, r.last_side or r.serving_side, "8.4.5", "the ball passed completely under the net")
    if kind == "antenna":
        return fault(r, r.last_side or r.serving_side, "8.4.3", "the ball touched an antenna")
    if kind == "land":
        return landing(r, ev)
    return None


def fault(r: Rally, side: int, rule: str, why: str):
    return -side, rule, why


# ------------------------------------------------------------------------------------------------ the service
def serve_clock(r: Rally, t: float):
    """12.4.4: the server hits the ball within 5 s of the whistle."""
    if not r.served and t - r.whistle_t > SERVE_S:
        return fault(r, r.serving_side, "12.4.4", "no service within 5 s of the whistle")
    return None


def rally_clock(r: Rally, t: float, cap_s: float):
    """D6: a rally lasts at most cap_s from the whistle; past it the side in possession (before the service, the
    server's) loses it."""
    if t - r.whistle_t > cap_s:
        return fault(r, r.owner or r.serving_side, "D6", "the rally lasted too long")
    return None


def service_hit(r: Rally, ev) -> bool:
    """12.4.1: the service is the server's hit with a hand (a palm) after its toss."""
    return not r.served and r.tossed and ev["robot"] == r.server and ev["part"] == "palm"


def serve_position(r: Rally, ev):
    """12.4.3: at the hit (or the take-off of a jump serve) the server stands in the service zone: behind the end line,
    between the sidelines' extensions."""
    if abs(ev["robot_x"]) <= HALF_L or abs(ev["robot_y"]) > HALF_W:
        return fault(r, r.serving_side, "12.4.3", "the server was not in the service zone")
    return None


def start_play(r: Rally, ev):
    r.served, r.owner, r.hits, r.last_side = True, r.serving_side, 1, r.serving_side
    r.last = dict(ev, kind="serve", t0=ev["t"])
    r.attack_done = True
    return None


def in_service_flight(r: Rally) -> bool:
    """The ball is on its way from the service hit, untouched since."""
    return r.served and not r.received and bool(r.last) and r.last.get("kind") == "serve"


def touch_before_serve(r: Rally, ev):
    """12.4.1: before the service hit only the server's own toss is allowed; any other contact is a service fault."""
    if not r.served:
        return fault(r, r.serving_side, "12.4.1", "the ball was touched before the service hit")
    return None


def is_block(r: Rally, ev) -> bool:
    """14.1.1: a contact close to the net, above its top, with a ball coming from the opponent; by any part of the robot
    (14.1.1: blocking is reaching higher than the top of the net, with any part of the body; before this, the palms
    only: a forearm or a wrist above the net met the service unjudged, 14.5). The part's height is its centre's
    (palm_z: the palm's, else the part's)."""
    return abs(ev["robot_x"]) < NEAR_NET and ev["palm_z"] > NET_TOP and r.owner == -ev["side"]


def block_on_serve(r: Rally, ev):
    """14.5: blocking the opponent's service is forbidden."""
    if is_block(r, ev) and r.last and r.last.get("kind") == "serve":
        return fault(r, ev["side"], "14.5", "the service was blocked")
    return None


def reach_over(r: Rally, ev):
    """11.4.1 / 14.3: a contact in the opponent's space (the hand beyond the net) before the opponent's attack hit."""
    if ev["palm_x"] * ev["side"] < 0 and r.owner == -ev["side"] and not r.attack_done:
        return fault(r, ev["side"], "11.4.1", "touched the ball in the opponent's space before their attack hit")
    return None


def count_hit(r: Rally, ev):
    """9.1 (at most three hits, a block counts as one: 14.4.1) and 9.1.1 / 9.3.4 (no two consecutive hits by one
    player, except one action, and after a block: 14.4.2); 12.7.2: the service may not touch a player of the serving
    team."""
    side, last = ev["side"], r.last
    if last and last.get("robot") == ev["robot"] and ev["t"] - last["t"] < ONE_ACTION_S:
        last["t"] = ev["t"]                                 # the same action (both palms, a long contact)
        if ev["t"] - last.get("t0", ev["t"]) > HOLD_S:     # 9.2.2: the ball is hit, not caught or thrown: one hit's
            return fault(r, side, "9.2.2",                  # contacts longer than HOLD_S (the ball resting on a palm)
                         "held the ball: one hit's contacts lasted over 0.2 s (caught or carried)")
        return None
    if side == r.serving_side and not r.received:
        return fault(r, side, "12.7.2", "the service touched a player of the serving team")
    r.received = True
    block = is_block(r, ev)
    if side != r.owner:                                     # the ball comes over: a new possession
        r.owner, r.hits, r.blocked = side, 0, False
    elif last and last.get("robot") == ev["robot"] and not (r.blocked and r.hits == 1):
        return fault(r, side, "9.3.4", "double contact: the same player hit the ball twice in a row")
    r.hits += 1
    if r.hits == 1:
        r.blocked = block
    r.last, r.last_side = dict(ev, block=block, t0=ev["t"]), side
    r.attack_done = ev["vx"] * side < 0 or r.hits >= 3       # 13.1.1: the hit directs the ball towards the opponent
    if r.hits > 3:
        return fault(r, side, "9.3.1", "four hits")
    return None


def net_touch(r: Rally, ev):
    """11.3.1: a player touches the net between the antennae while the ball is in play."""
    if r.served:
        return fault(r, ev["side"], "11.3.1", "touched the net")
    return None


def hinder(r: Rally, ev):
    """11.2 (a player may enter the opponent's space, court and/or free zone provided this does not interfere with the
    opponent's play): a robot standing in the opponent's court or free zone (its pelvis past the net's plane) within
    INTERFERE_M of the ball when an opponent hits it hinders that hit: a fault of its side. Past the plane, away from
    the ball and touching no one, is no fault."""
    if ev.get("near"):
        return fault(r, -ev["side"], "11.2", "a robot in the opponent's court hindered their hit")
    return None


def opponent_contact(r: Rally, ev):
    """11.4.1 (2025-2028: a player touches the ball or an opponent in the opponent's space before or during the
    opponent's attack hit) and 11.2 (entering it only without interfering): from the whistle on (our choice, stricter
    than 11.4.1's "before or during the attack hit": a push is interference whenever it comes), a robot touching an
    opponent robot at a point in the opponent's space (past the net's plane, on the opponent's side) is at fault.
    Teammates touching is no fault."""
    (si, sj), x = ev["sides"], ev["point"][0]
    if si == sj:
        return None
    for side in (si, sj):
        if x * side < 0:                                    # the point on this robot's opponent's side
            return fault(r, side, "11.4.1", "touched an opponent robot in the opponent's space")
    return None


def outside_crossing_space(r: Rally, ev):
    """10.1.1 / 8.4.4: a ball sent to the opponent crosses the net's plane inside the crossing space."""
    if not ev["inside"]:
        return fault(r, r.last_side or r.serving_side, "8.4.4", "the ball crossed the net outside the crossing space")
    r.attack_done = True
    return None


def landing(r: Rally, ev):
    """8.3 / 8.4.1: a ball landing in the court scores against the side whose half it lands in; out, against the side
    that touched it last (before the service hit: a service fault)."""
    p = ev["point"]
    if not r.served:
        return fault(r, r.serving_side, "12.4.1", "the tossed ball was not served")
    if in_court(p):
        half = -1 if p[0] < 0 else 1
        return -half, "8.3", "the ball landed in"
    return fault(r, r.last_side, "8.4.1", "the ball landed out")


# ------------------------------------------------------------------------------------------------ falls (D11)
class Falls:
    """The falls rule (not in the rulebook; RoboCup's Humanoid League removes a robot not up within 20 s, made for
    continuous play): a fall is no fault; a robot not upright again within up_within_s of its fall is stood up where it
    lies (stand_spot). Reset when every robot is placed."""

    def __init__(self, n: int, up_within_s: float):
        self.up_within_s, self.down = up_within_s, [None] * n      # when each robot went down (until up again)

    def reset(self) -> None:
        self.down = [None] * len(self.down)

    def due(self, t: float, fallen, upright) -> list[int]:
        """The robots to stand up now; fallen(i) / upright(i) say how robot i is."""
        out = []
        for i in range(len(self.down)):
            if self.down[i] is None and fallen(i):
                self.down[i] = t
            elif self.down[i] is not None and upright(i):
                self.down[i] = None
            if self.down[i] is not None and t - self.down[i] >= self.up_within_s:
                self.down[i] = None
                out.append(i)
        return out


def stand_spot(p, others, apart: float, margin: float = 0.05):
    """(x, y): p moved sideways (along y) as little as possible to stand at least `apart` from every point of
    `others` (the other robots): the nearest of p and the spots just clear (by margin) of each robot on either side
    that clears them all."""
    p = np.array(p, float)
    others = [np.asarray(o, float) for o in others]
    ys = [p[1]] + [o[1] + s * math.sqrt((apart + margin) ** 2 - (p[0] - o[0]) ** 2)
                   for o in others if abs(p[0] - o[0]) < apart + margin for s in (1.0, -1.0)]
    for y in sorted(ys, key=lambda y: abs(y - p[1])):
        q = np.array([p[0], y])
        if all(np.linalg.norm(q - o) >= apart for o in others):
            return q
    return p
