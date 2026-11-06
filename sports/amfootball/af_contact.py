"""The contact digest of one control step (INTERFACES §5): everything the referee and the skills learn about contacts.

The world calls `Digest.begin()` before a control step's physics steps, `Digest.substep(d)` after each of them, and
`Digest.finish()` after the last; the result (`ContactDigest`) is `World.contacts`. The numbers are sums over the four
5 ms physics steps of the contacts' normal forces times the physics step (N s), read from MuJoCo's constraint forces
(the first row of a contact's constraint is its normal force, pyramidal or elliptic alike).

WS4 (x1 speed): `Digest` keeps each physics step's contact arrays (geom pairs, normal impulses) and builds the digest
once in finish() with numpy (no Python object per contact, no Python loop over contacts: a pile has ~150 contacts per
physics step). It is the same digest as `ReferenceDigest` (the per-contact accumulation, kept as the definition and for
tests/test_af_perf.py) bit for bit: every sum adds the same impulses in the same order (physics step, then contact
index), and every dict and set gets its keys and members in the same order (first occurrence).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ContactDigest:
    opp_imp: dict = field(default_factory=dict)      # (a, b) a < b opponents -> impulse this control step (N s)
    any_imp: dict = field(default_factory=dict)      # (a, b) a < b any two robots -> impulse
    head_imp: dict = field(default_factory=dict)     # (victim, hitter) opponents -> impulse on the victim's head geoms
    touch: dict = field(default_factory=dict)        # robot -> set of opponents it touched in any physics step
    touch_any: dict = field(default_factory=dict)    # robot -> set of robots it touched
    ground_bad: set = field(default_factory=set)     # robots with a geom other than feet / hands on the floor
    ball_touch: set = field(default_factory=set)     # robots whose geoms (or shells) touched the ball
    ball_cover: set = field(default_factory=set)     # ... with the trunk, the waist or a forearm (a cover, AF-D10)
    ball_bodies: set = field(default_factory=set)    # the bodies that touched the ball
    ball_floor: bool = False                         # the ball touched the floor
    pairs: set = field(default_factory=set)          # the (geom1, geom2) pairs in contact (flagfootball's `touched`)


class ReferenceDigest:
    """The definition (per contact, per physics step). Per-world lookup tables built once (geom -> robot index, head geoms, the geoms allowed on the ground)."""

    def __init__(self, m, robots, rob, floor_gid, ball_gid, phys_dt):
        self.m = m
        self.robots = list(robots)
        self.dt = float(phys_dt)
        n = m.ngeom
        self.g_robot = np.full(n, -1, np.int32)
        self.g_head = np.zeros(n, bool)
        self.g_okground = np.zeros(n, bool)
        self.g_cover = np.zeros(n, bool)
        self.team = np.array([0 if r[0] == "A" else 1 for r in self.robots], np.int32)
        import mujoco
        for i, r in enumerate(self.robots):
            rb = rob[r]
            for g in range(n):
                if int(m.geom_bodyid[g]) in rb.bodies:
                    self.g_robot[g] = i
                    bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or ""
                    if "head" in bname:
                        self.g_head[g] = True
            for g in rb.g_ok_ground:
                self.g_okground[g] = True
            cover = {rb.trunk, int(m.body(r + ":waist_yaw_link").id), *rb.hand_body.values()}
            for g in range(n):
                if int(m.geom_bodyid[g]) in cover:
                    self.g_cover[g] = True
        self.floor = int(floor_gid)
        self.ball = int(ball_gid)
        self.body_of = np.asarray(m.geom_bodyid, np.int32)
        self.begin()

    def begin(self):
        self.cur = ContactDigest()

    def substep(self, d):
        nc = int(d.ncon)
        if nc == 0:
            return
        c = self.cur
        con = d.contact
        g = np.asarray(con.geom[:nc], np.int64)
        g1, g2 = g[:, 0], g[:, 1]
        for a, b in zip(g1.tolist(), g2.tolist()):
            c.pairs.add((a, b))
        r1, r2 = self.g_robot[g1], self.g_robot[g2]
        efc = np.asarray(con.efc_address[:nc], np.int64)
        ef = np.asarray(d.efc_force)
        if ef.size:
            fn = np.where(efc >= 0, np.abs(ef[np.clip(efc, 0, ef.size - 1)]), 0.0) * self.dt
        else:
            fn = np.zeros(nc)
        # robot - robot
        rr = np.nonzero((r1 >= 0) & (r2 >= 0) & (r1 != r2))[0]
        for i in rr.tolist():
            a, b = self.robots[r1[i]], self.robots[r2[i]]
            key = (a, b) if a < b else (b, a)
            imp = float(fn[i])
            c.any_imp[key] = c.any_imp.get(key, 0.0) + imp
            c.touch_any.setdefault(a, set()).add(b)
            c.touch_any.setdefault(b, set()).add(a)
            if self.team[r1[i]] != self.team[r2[i]]:
                c.opp_imp[key] = c.opp_imp.get(key, 0.0) + imp
                c.touch.setdefault(a, set()).add(b)
                c.touch.setdefault(b, set()).add(a)
                if self.g_head[g1[i]]:
                    k2 = (a, b)
                    c.head_imp[k2] = c.head_imp.get(k2, 0.0) + imp
                if self.g_head[g2[i]]:
                    k2 = (b, a)
                    c.head_imp[k2] = c.head_imp.get(k2, 0.0) + imp
        # robot - floor (a geom other than the feet and the hands: down)
        fl = np.nonzero(((g1 == self.floor) & (r2 >= 0) & ~self.g_okground[g2]) |
                        ((g2 == self.floor) & (r1 >= 0) & ~self.g_okground[g1]))[0]
        for i in fl.tolist():
            ri = r2[i] if g1[i] == self.floor else r1[i]
            c.ground_bad.add(self.robots[ri])
        # the ball
        bl = np.nonzero((g1 == self.ball) | (g2 == self.ball))[0]
        for i in bl.tolist():
            o = int(g2[i] if g1[i] == self.ball else g1[i])
            if o == self.floor:
                c.ball_floor = True
                continue
            c.ball_bodies.add(int(self.body_of[o]))
            if self.g_robot[o] >= 0:
                c.ball_touch.add(self.robots[self.g_robot[o]])
                if self.g_cover[o]:
                    c.ball_cover.add(self.robots[self.g_robot[o]])

    def finish(self) -> ContactDigest:
        out = self.cur
        self.begin()
        return out


class Digest(ReferenceDigest):
    """The digest of ReferenceDigest, vectorised (see the module doc)."""

    def begin(self):
        self.cur = ContactDigest()
        self._g, self._fn = [], []

    def substep(self, d):
        nc = int(d.ncon)
        if nc == 0:
            return
        con = d.contact
        g = np.array(con.geom[:nc], np.int64)
        efc = np.asarray(con.efc_address[:nc], np.int64)
        ef = np.asarray(d.efc_force)
        if ef.size:
            fn = np.where(efc >= 0, np.abs(ef[np.clip(efc, 0, ef.size - 1)]), 0.0) * self.dt
        else:
            fn = np.zeros(nc)
        self._g.append(g)
        self._fn.append(fn)
        if not self.cur.ball_floor:                       # read by the world between physics steps (a grounded pass)
            b, f = self.ball, self.floor
            self.cur.ball_floor = bool((((g[:, 0] == b) & (g[:, 1] == f)) | ((g[:, 0] == f) & (g[:, 1] == b))).any())

    @staticmethod
    def _first(keys):
        """the distinct keys in order of first occurrence, and each element's slot in that list"""
        u, first, inv = np.unique(keys, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")
        slot = np.empty(len(u), np.int64)
        slot[order] = np.arange(len(u))
        return u[order], slot[inv.reshape(-1)]

    def _sums(self, keys, vals):
        """{key: sum of vals} in first-occurrence order, each sum 0.0 + v1 + v2 + ... in stream order"""
        u, slot = self._first(keys)
        acc = np.zeros(len(u))
        np.add.at(acc, slot, vals)
        return u, acc

    FIELDS = ("opp_imp", "any_imp", "head_imp", "touch", "touch_any", "ground_bad", "ball_touch", "ball_cover",
              "ball_bodies", "ball_floor", "pairs")   # the ContactDigest fields finish() builds (tests check the list)

    def finish(self) -> ContactDigest:
        c = self.cur
        if not self._g:
            self.begin()
            return c
        G = np.concatenate(self._g)
        FN = np.concatenate(self._fn)
        g1, g2 = G[:, 0], G[:, 1]
        ng = int(self.m.ngeom)
        u, _ = self._first(g1 * ng + g2)
        c.pairs = set(zip((u // ng).tolist(), (u % ng).tolist()))
        R = self.robots
        nr = len(R)
        r1, r2 = self.g_robot[g1].astype(np.int64), self.g_robot[g2].astype(np.int64)
        rr = np.nonzero((r1 >= 0) & (r2 >= 0) & (r1 != r2))[0]
        if len(rr):
            a, b, imp = r1[rr], r2[rr], FN[rr]
            rank = self._rank()
            lo = np.where(rank[a] < rank[b], a, b)
            hi = np.where(rank[a] < rank[b], b, a)
            u, acc = self._sums(lo * nr + hi, imp)
            c.any_imp = {(R[k // nr], R[k % nr]): v for k, v in zip(u.tolist(), acc.tolist())}
            c.touch_any = self._touch(a, b, nr)
            opp = self.team[a] != self.team[b]
            if opp.any():
                o = np.nonzero(opp)[0]
                u, acc = self._sums((lo * nr + hi)[o], imp[o])
                c.opp_imp = {(R[k // nr], R[k % nr]): v for k, v in zip(u.tolist(), acc.tolist())}
                c.touch = self._touch(a[o], b[o], nr)
                ga, gb = g1[rr][o], g2[rr][o]
                # head impulses: per contact first (a, b) if a's geom is a head geom, then (b, a) if b's is
                src = np.stack([a[o], b[o]], 1).reshape(-1)
                dst = np.stack([b[o], a[o]], 1).reshape(-1)
                hv = np.stack([imp[o], imp[o]], 1).reshape(-1)
                hm = np.stack([self.g_head[ga], self.g_head[gb]], 1).reshape(-1)
                if hm.any():
                    u, acc = self._sums((src * nr + dst)[hm], hv[hm])
                    c.head_imp = {(R[k // nr], R[k % nr]): v for k, v in zip(u.tolist(), acc.tolist())}
        fl1 = (g1 == self.floor) & (r2 >= 0) & ~self.g_okground[g2]
        fl2 = (g2 == self.floor) & (r1 >= 0) & ~self.g_okground[g1]
        fl = np.nonzero(fl1 | fl2)[0]
        if len(fl):
            ri = np.where(g1[fl] == self.floor, r2[fl], r1[fl])
            u, _ = self._first(ri)
            c.ground_bad = {R[i] for i in u.tolist()}
        bl = np.nonzero((g1 == self.ball) | (g2 == self.ball))[0]
        if len(bl):
            o = np.where(g1[bl] == self.ball, g2[bl], g1[bl])
            c.ball_floor = bool((o == self.floor).any())
            o = o[o != self.floor]
            if len(o):
                u, _ = self._first(self.body_of[o].astype(np.int64))
                c.ball_bodies = set(u.tolist())
                rob = self.g_robot[o].astype(np.int64)
                cov = self.g_cover[o]
                rob, cov = rob[rob >= 0], cov[rob >= 0]
                if len(rob):
                    u, _ = self._first(rob)
                    c.ball_touch = {R[i] for i in u.tolist()}
                    if cov.any():
                        u, _ = self._first(rob[cov])
                        c.ball_cover = {R[i] for i in u.tolist()}
        self.begin()
        return c

    def _rank(self):
        rk = getattr(self, "_rank_a", None)
        if rk is None:
            order = {r: i for i, r in enumerate(sorted(self.robots))}      # key = (a, b) if a < b (by name)
            rk = self._rank_a = np.array([order[r] for r in self.robots], np.int64)
        return rk

    def _touch(self, a, b, nr):
        """{robot: set of robots} as ReferenceDigest's touch.setdefault(a).add(b); touch.setdefault(b).add(a) per
        contact in order"""
        src = np.stack([a, b], 1).reshape(-1)
        dst = np.stack([b, a], 1).reshape(-1)
        u, _ = self._first(src * nr + dst)
        R, out = self.robots, {}
        for k in u.tolist():
            out.setdefault(R[k // nr], set()).add(R[k % nr])
        return out
