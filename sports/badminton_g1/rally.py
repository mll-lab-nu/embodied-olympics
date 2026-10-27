"""The shuttle in play between the robots' worlds: its 1 ms flight (court.py) and its contact with a racket (contact.py).

The shuttle lives in robot A's frame (side 0); robot B's world (side 1) is in its own frame, A's turned 180 degrees
about z (court.mirror). Every physics substep, after both robots' MuJoCo steps: the side allowed to hit (its turn, the
shuttle on its half) is checked for the shuttle's centre crossing its string plane between the last substep and this
one within contact.R_HEAD of the head centre; a crossing is an impact (contact.impact with the robot's effective mass at
the contact point from its own model), the robot gets the opposite impulse, and that side may not hit again until
the referee gives it the next turn. Then the shuttle flies 1 ms; crossing the net plane below the net top (between the
posts) or reaching the floor ends its flight (events net / land).
"""
from __future__ import annotations

import numpy as np

import contact as CT
import court as C
import world as W


def to_side(side: int, x):
    """A point or vector from A's frame (the match's) to side's own frame and back (the same map)."""
    x = np.asarray(x, float)
    return x.copy() if side == 0 else C.mirror(x)


class Shuttle:
    def __init__(self, court: C.Court = C.COURT):
        self.court = court
        self.p, self.v = (0.0, 0.0, -5.0), (0.0, 0.0, 0.0)
        self.live = False
        self.hitter = None                      # the side whose racket may meet it now (None: nobody's)
        self.events: list[dict] = []
        self._prev = None                       # (side, head centre, normal, shuttle position) at the last substep
        self.k = 0

    def launch(self, p, v, hitter=None):
        self.p, self.v = tuple(float(x) for x in p), tuple(float(x) for x in v)
        self.live, self.hitter, self._prev = True, hitter, None

    def hold(self, p):
        self.p, self.v, self.live, self.hitter, self._prev = tuple(float(x) for x in p), (0.0, 0.0, 0.0), False, None, None

    def substep(self, worlds, k: int):
        """One 1 ms step after the robots' physics substep (worlds: [A's World, B's World])."""
        self.k = k
        if not self.live:
            return
        s = self.hitter
        if s is not None:
            w = worlds[s]
            c, n, _ = w.racket()
            sp = to_side(s, self.p)
            prev = self._prev
            if prev is not None and prev[0] == s and sp[1] < 0.0:
                self._check_hit(w, s, prev, c, n, sp)
            self._prev = (s, c, n, sp) if self.hitter == s else None
        p1, v1 = C.sh_step(self.p, self.v)
        x = C.net_cross(self.p, p1, self.court)
        if x is not None:
            self.p, self.v, self.live = (x[0], 0.0, x[1]), (0.0, 0.0, 0.0), False
            self.events.append({"kind": "net", "k": k, "x": x[0], "z": x[1]})
            return
        if p1[2] <= 0.0:
            f = self.p[2] / (self.p[2] - p1[2]) if self.p[2] != p1[2] else 1.0
            xx = self.p[0] + f * (p1[0] - self.p[0])
            yy = self.p[1] + f * (p1[1] - self.p[1])
            self.p, self.v, self.live = (xx, yy, 0.0), (0.0, 0.0, 0.0), False
            self.events.append({"kind": "land", "k": k, "x": xx, "y": yy})
            return
        self.p, self.v = p1, v1

    def _check_hit(self, w, side, prev, c, n, sp):
        _, cp, npv, spp = prev
        s0, s1 = float((spp - cp) @ npv), float((sp - c) @ n)
        if s0 * s1 > 0 or (s0 == 0 and s1 == 0):
            return
        f = s0 / (s0 - s1) if s0 != s1 else 0.0
        pc = cp + f * (c - cp)
        ps = spp + f * (sp - spp)
        nn = npv + f * (n - npv)
        nn = nn / np.linalg.norm(nn)
        r = ps - pc
        off = float(np.linalg.norm(r - (r @ nn) * nn))
        if off > CT.R_HEAD:
            return
        v_head = w.point_velocity(ps)
        v_in = to_side(side, self.v)
        rel = v_head - v_in
        n_out = nn if float(rel @ nn) >= 0 else -nn
        m_n = w.effective_mass(ps, n_out)
        slip = rel - (rel @ n_out) * n_out
        m_t = w.effective_mass(ps, slip) if np.linalg.norm(slip) > 1e-9 else m_n
        v_out, imp, info = CT.impact(v_head, v_in, n_out, m_n, m_t, off)
        if info["approach"] <= 0.0:
            return
        w.apply_impulse(ps, -imp)
        p_new = ps + n_out * 0.002
        self.p = tuple(float(x) for x in to_side(side, p_new))
        self.v = tuple(float(x) for x in to_side(side, v_out))
        self.hitter, self._prev = None, None
        self.events.append({"kind": "hit", "side": side, "k": self.k, "pos": [float(x) for x in ps],
                            "offcentre": off, "head_vel": [float(x) for x in v_head], "normal": [float(x) for x in n_out],
                            "v_in": [float(x) for x in v_in], "v_out": [float(x) for x in v_out],
                            "speed": float(np.linalg.norm(v_out)), "racket_speed": float(np.linalg.norm(v_head)),
                            "approach": info["approach"], "e": info["e"], "m_eff": m_n})

    def state(self) -> dict:
        return {"p": list(self.p), "v": list(self.v), "live": self.live, "hitter": self.hitter, "prev": self._prev,
                "events": list(self.events)}

    def set_state(self, st: dict):
        self.p, self.v, self.live, self.hitter = tuple(st["p"]), tuple(st["v"]), st["live"], st["hitter"]
        self._prev, self.events = st["prev"], list(st["events"])


def step_all(worlds, shuttle: Shuttle) -> None:
    """One control step of every robot and the shuttle, in lockstep (the 1 ms substeps interleaved)."""
    for w in worlds:
        w.begin()
    for sub in range(1, W.SUB + 1):
        for w in worlds:
            w.substep(sub)
        shuttle.substep(worlds, worlds[0].k)
    for w in worlds:
        w.end()
