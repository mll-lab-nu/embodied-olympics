"""The shuttle in play between the robots' worlds: its flight in 1 ms steps (court.py SHUTTLE_DT) and its contact with
a racket (contact.py).

The shuttle lives in robot A's frame (side 0); robot B's world (side 1) is in its own frame, A's turned 180 degrees
about z (court.mirror). After both robots' MuJoCo steps (their physics step, sport.toml [timing] physics_dt_s, 2 ms) the
shuttle takes its own steps, PER_SUB of them (2) with the racket's pose interpolated between the robot's last step and
this one; every shuttle step, the side allowed to hit (its turn, the shuttle on its half) is checked for the shuttle's
centre crossing its string plane between the last shuttle step and this one inside the strings' oval (contact.HEAD_W
across the face, contact.HEAD_H along the shaft: contact.rim <= 1); a crossing is an impact (contact.impact with the
robot's effective mass at the contact point from its own model), the robot gets the opposite impulse, and that side may not hit again until
the referee gives it the next turn. Then the shuttle flies one step; touching a robot's body (G1FIX, Chi 11-02, BWF
Law 13: the step's segment meets one of the robot's collision geoms, any link but the racket: mujoco.mj_ray over the
collision group; the shuttle stops where it touched, event body), crossing the net plane below the net top (between
the posts) or outside the posts, or reaching the floor ends its flight (events net / land).
"""
from __future__ import annotations

import mujoco
import numpy as np

import contact as CT
import court as C
import world as W

PER_SUB = int(round(W.H / C.SHUTTLE_DT))      # shuttle steps per robot physics step (2 ms physics, 1 ms shuttle: 2)
assert PER_SUB >= 1 and abs(PER_SUB * C.SHUTTLE_DT - W.H) < 1e-12, "the robots' physics step is whole shuttle steps"


BODY_GROUPS = np.array([0, 0, 0, 1, 0, 0], np.uint8)   # the robot's collision geoms (group 3); the racket is group 2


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
        self._prev = None                       # (side, head centre, normal, shuttle position, shaft axis) at the last
                                                # shuttle step
        self._rk = None                         # (side, head centre, normal, n, shaft axis) at the last robot physics step
        self._n = 0                             # shuttle steps taken (live)
        self.k = 0
        self.stopped = False                    # it touched a body and stays there (shown in the frames: Law 13)
        self.body_sides = ()                    # the sides whose robot bodies the shuttle can touch (the match sets
                                                # them; a planning copy's rehearsal leaves them off)

    def launch(self, p, v, hitter=None):
        self.stopped = False
        self.p, self.v = tuple(float(x) for x in p), tuple(float(x) for x in v)
        self.live, self.hitter, self._prev, self._rk = True, hitter, None, None

    def hold(self, p):
        self.stopped = False
        self.p, self.v, self.live, self.hitter = tuple(float(x) for x in p), (0.0, 0.0, 0.0), False, None
        self._prev, self._rk = None, None

    def substep(self, worlds, k: int, part: int = 1, parts: int = 1):
        """One shuttle step (SHUTTLE_DT), the part-th of parts after the robots' physics step (worlds: [A's World,
        B's World]): the racket at part / parts of the way from its pose at the robots' last physics step to now."""
        self.k = k
        if not self.live:
            return
        self._n += 1
        s = self.hitter
        if s is not None:
            w = worlds[s]
            c, n, h = w.racket_face()
            rk = self._rk
            if part == parts:
                self._rk = (s, c, n, self._n, h)
            elif rk is not None and rk[0] == s and self._n - rk[3] == part:
                f = part / parts
                c, n, h = rk[1] + f * (c - rk[1]), rk[2] + f * (n - rk[2]), rk[4] + f * (h - rk[4])
                n = n / np.linalg.norm(n)
            sp = to_side(s, self.p)
            prev = self._prev
            if prev is not None and prev[0] == s and sp[1] < 0.0:
                self._check_hit(w, s, prev, c, n, sp, h)
            self._prev = (s, c, n, sp, h) if self.hitter == s else None
        p1, v1 = C.sh_step(self.p, self.v)
        for s_ in self.body_sides:                # the shuttle touching a robot's body (any link but the racket)
            w = worlds[s_] if s_ < len(worlds) else None
            if getattr(w, "model", None) is None:
                continue
            a = to_side(s_, self.p)
            seg = to_side(s_, p1) - a
            gid = np.array([-1], np.int32)
            f = mujoco.mj_ray(w.model, w.data, a, seg, BODY_GROUPS, 1, -1, gid)
            if 0.0 <= f <= 1.0 and gid[0] >= 0:
                q = to_side(s_, a + f * seg)
                self.p, self.v, self.live, self.stopped = tuple(float(x_) for x_ in q), (0.0, 0.0, 0.0), False, True
                self.events.append({"kind": "body", "side": s_, "k": k, "pos": [round(float(x_), 4) for x_ in q],
                                    "geom": mujoco.mj_id2name(w.model, mujoco.mjtObj.mjOBJ_GEOM, int(gid[0])) or
                                    str(int(gid[0]))})
                return
        x = C.net_cross(self.p, p1, self.court)
        if x is not None:
            self.p, self.v, self.live = (x[0], 0.0, x[1]), (0.0, 0.0, 0.0), False
            self.events.append({"kind": "net", "k": k, "x": x[0], "z": x[1], "outside": bool(x[2])})
            return
        if p1[2] <= 0.0:
            f = self.p[2] / (self.p[2] - p1[2]) if self.p[2] != p1[2] else 1.0
            xx = self.p[0] + f * (p1[0] - self.p[0])
            yy = self.p[1] + f * (p1[1] - self.p[1])
            self.p, self.v, self.live = (xx, yy, 0.0), (0.0, 0.0, 0.0), False
            self.events.append({"kind": "land", "k": k, "x": xx, "y": yy})
            return
        self.p, self.v = p1, v1

    def _check_hit(self, w, side, prev, c, n, sp, h):
        _, cp, npv, spp, hp = prev
        s0, s1 = float((spp - cp) @ npv), float((sp - c) @ n)
        if s0 * s1 > 0 or (s0 == 0 and s1 == 0):
            return
        f = s0 / (s0 - s1) if s0 != s1 else 0.0
        pc = cp + f * (c - cp)
        ps = spp + f * (sp - spp)
        nn = npv + f * (n - npv)
        nn = nn / np.linalg.norm(nn)
        r = ps - pc
        rp = r - (r @ nn) * nn                    # the contact in the string plane
        off = float(np.linalg.norm(rp))
        hh = hp + f * (h - hp)                    # the shaft's axis in that plane, and across the face
        hh = hh - (hh @ nn) * nn
        hh = hh / np.linalg.norm(hh)
        rho = CT.rim(float(rp @ np.cross(nn, hh)), float(rp @ hh))
        if rho > 1.0:
            return
        v_head = w.point_velocity(ps)
        v_in = to_side(side, self.v)
        rel = v_head - v_in
        n_out = nn if float(rel @ nn) >= 0 else -nn
        m_n = w.effective_mass(ps, n_out)
        slip = rel - (rel @ n_out) * n_out
        m_t = w.effective_mass(ps, slip) if np.linalg.norm(slip) > 1e-9 else m_n
        v_out, imp, info = CT.impact(v_head, v_in, n_out, m_n, m_t, off, rho=rho)
        if info["approach"] <= 0.0:
            return
        w.apply_impulse(ps, -imp)
        p_new = ps + n_out * 0.002
        self.p = tuple(float(x) for x in to_side(side, p_new))
        self.v = tuple(float(x) for x in to_side(side, v_out))
        self.hitter, self._prev, self._rk = None, None, None
        self.events.append({"kind": "hit", "side": side, "k": self.k, "pos": [float(x) for x in ps],
                            "offcentre": off, "rim": rho, "head_vel": [float(x) for x in v_head], "normal": [float(x) for x in n_out],
                            "v_in": [float(x) for x in v_in], "v_out": [float(x) for x in v_out],
                            "speed": float(np.linalg.norm(v_out)), "racket_speed": float(np.linalg.norm(v_head)),
                            "approach": info["approach"], "e": info["e"], "m_eff": m_n})

    def state(self) -> dict:
        return {"p": list(self.p), "v": list(self.v), "live": self.live, "hitter": self.hitter, "prev": self._prev,
                "rk": self._rk, "n": self._n, "stopped": self.stopped,
                "events": list(self.events)}

    def set_state(self, st: dict):
        self.p, self.v, self.live, self.hitter = tuple(st["p"]), tuple(st["v"]), st["live"], st["hitter"]
        self._prev, self.events = st["prev"], list(st["events"])
        self._rk, self._n = st.get("rk"), int(st.get("n", 0))
        self.stopped = bool(st.get("stopped", False))


def step_all(worlds, shuttle: Shuttle) -> None:
    """One control step of every robot and the shuttle, in lockstep: every robot physics step, PER_SUB shuttle steps."""
    for w in worlds:
        w.begin()
    for sub in range(1, W.SUB + 1):
        for w in worlds:
            w.substep(sub)
        for part in range(1, PER_SUB + 1):
            shuttle.substep(worlds, worlds[0].k, part, PER_SUB)
    for w in worlds:
        w.end()
