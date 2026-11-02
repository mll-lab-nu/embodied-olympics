"""curling_g1's practice player (sport.toml [devworld.practice_player]): a camera-only program of the platform's own,
not the official scripted team and not the reference. It plays at the low level, as a seat does, with public files
only: its eyes (see.py: the stones from the house camera), the sport's public ice and rules (curling.py: the ice law,
the collisions, the free guard zone rule, the scoring; Master aims a stone through a point), and its hands (lower.py:
deliver commands from the seat's toolkit, its release model data.json).

Each turn, a search two throws deep: it tries draws to the house (the button and 16 spots on two rings around it) and
takeouts of the other team's stones in or near the house (firm and soft), both spins, each simulated on its own picture
of the sheet and its estimate of the ice at its release; the best TOP of them again 1 sigma off in speed and in angle
(/spec execution_noise_1sigma), valued by the score if the end ended now (then: its own stone closest to the button).
When the other team throws after this stone in the end, the best DEEP of them and up to GUARD_LAST two guards (on the
centre line, in front of its best stone in the house) are valued after the other team's best reply (its draws to the
button and 4 spots, its takeouts of our stones, both spins, aimed exactly); it plays the best (then: the best of the
first valuation).
The ice: its deceleration scale kd starts at the middle of the documented range and is learnt from its own throws
that touched nothing: the kd whose path from its release ends where the stone is seen at its next turn (a stone off
that path was moved by the other team's throw: no fit).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):                 # curling.py: in this container beside us, in a checkout the sport's
    if (_p / "curling.py").is_file():
        sys.path.insert(0, str(_p))
        break
import curling as C  # noqa: E402  (public: the sport's ice and rules)

sys.path.insert(0, str(HERE))
import lower  # noqa: E402
import see  # noqa: E402

KD0, KD_LO, KD_HI = 0.95, C.KD_RANGE[0], C.KD_RANGE[1]
KD0_WEIGHT = 0.05                              # the prior's weight against one fit (a fit's error is about 1 %)
KD_GRID = np.linspace(0.70, 1.20, 51)          # the kd a rest point is fitted over (then refined, KD_FINE)
KD_FINE = np.linspace(-0.01, 0.01, 41)
STEP = 10                                      # ms: the path's pieces in Ice.rest
FIT_TOL = 0.12                                 # m off the throw's path: the stone was moved, no fit
DRAWS = [(0.0, 0.0)] + [(r * math.sin(a), r * math.cos(a)) for r in (0.35, 0.75)
                        for a in np.radians(np.arange(0, 360, 45))]     # (dx, dy) from the tee
HIT_V = (2.2, 1.2)                             # m/s at the struck stone: a firm takeout, a softer one
HIT_REACH = 1.0                                # m beyond the house: stones worth taking out
V_TOP = 3.2                                    # m/s: the fastest release it plays (a delivery fault above 3.35)
SCATTER = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]   # a shot tried at its release and 1 sigma off in speed, angle
TOP = 8                                        # the shots judged under the scatter (the best at their release)
DEEP = 5                                       # of these, the best judged with the other team's reply (at our release)
REPLY_DRAWS = [(0.0, 0.0)] + [(0.4 * math.sin(a), 0.4 * math.cos(a)) for a in np.radians(np.arange(0, 360, 90))]
REPLY_REACH = 0.3                              # m beyond the house: our stones the other team would take out
GUARD_LAST = 8                                 # guards are tried up to our stone number GUARD_LAST in the end
GUARD_Y = C.HOG_Y + 2.4                        # a centre guard's y, 2.2 m in front of the house
GUARD_GAP = 3.0                                # m: a guard in front of our best stone in the house


class Ice:
    """A stone's path from its release to rest on the ice of scale kd, from the documented law's path at kd = 1
    (curling.Master): the distance run and the heading turned between two speeds both scale by 1 / kd."""

    def __init__(self):
        self.m = {s: C.Master(s, 1.0) for s in ("ccw", "cw")}

    def rest(self, rel: dict, spin: str, kds: np.ndarray):
        """The rest points (x, y arrays over kds) of a stone released at rel (x, y, speed, direction_deg)."""
        M = self.m[spin]
        k = int(min(len(M.S) - 1, max(2, np.searchsorted(M.S, rel["speed"]))))
        i = np.append(np.arange(k, 0, -STEP), 0)                # every STEP ms of the path, to rest
        ds = np.hypot(np.diff(M.X[i]), np.diff(M.Y[i]))
        phi = M.H[np.maximum(i[:-1] - STEP // 2, 1)] - M.H[k]  # the heading half way along each piece
        kd = np.asarray(kds, float)[:, None]
        lx = (np.sin(phi / kd) * ds).sum(1) / kd[:, 0]
        ly = (np.cos(phi / kd) * ds).sum(1) / kd[:, 0]
        h = math.radians(rel["direction_deg"])
        return (rel["x"] + lx * math.cos(h) + ly * math.sin(h), rel["y"] - lx * math.sin(h) + ly * math.cos(h))


class Player:
    def __init__(self, spec, seat, seed=0):
        self.spec, self.seat = spec, seat
        self.hands = lower.Hands()
        self.ice = Ice()
        self.fits = []                         # kd fitted from its own throws' rest points
        self.bound = None                      # kd from a draw lost off the sheet (used while there is no fit)
        self.last = None                       # its last throw: the end, the stones before, the release, the spin

    # ------------------------------------------------------------------ the ice
    @property
    def kd(self) -> float:
        k0 = self.bound if self.bound is not None else KD0
        k = (KD0_WEIGHT * k0 + sum(self.fits)) / (KD0_WEIGHT + len(self.fits))
        return round(min(KD_HI, max(KD_LO, k)), 3)

    def learn(self, st: dict, stones: list):
        """Fit kd from the last throw when it touched nothing: the stone of its colour that is new since then and
        lies on that throw's path (Ice.rest over kd; off the path: moved by a later throw, not used); or, for a draw,
        its loss short of the far hog line or over the back line."""
        last, heard = self.last, st.get("throws_since_your_last") or []
        self.last = None
        if last is None or not heard or heard[0].get("by") != "you" or heard[0].get("end") != last["end"]:
            return
        mine_h = heard[0]
        why = " ".join(mine_h.get("removed_why") or [])
        if "(the thrown one)" in why:
            if last["draw"] and "delivery fault" not in why:      # a takeout that missed runs on: no bound
                if "hog line" in why:
                    self.bound = min(KD_HI, self.kd * 1.06)        # short of the far hog line: more friction
                elif "back line" in why:
                    self.bound = max(KD_LO, self.kd * 0.94)
            return
        if mine_h.get("collisions_heard") or mine_h.get("free_guard_zone_violation"):
            return
        before = [(x, y) for x, y, c in last["stones"] if c == last["colour"]]
        new = [(x, y) for x, y, c in stones if c == last["colour"]
               and all((x - b[0]) ** 2 + (y - b[1]) ** 2 > 0.1 ** 2 for b in before)]
        if not new:
            return
        fit = None
        for x, y in new:
            kd, kds = None, KD_GRID
            for _ in range(2):                 # coarse, then fine around the best
                xs, ys = self.ice.rest(last["release"], last["spin"], kds)
                d = np.hypot(xs - x, ys - y)
                j = int(np.argmin(d))
                kd, kds = float(kds[j]), kds[j] + KD_FINE
            if fit is None or d[j] < fit[0]:
                fit = (float(d[j]), kd)
        if fit is not None and fit[0] <= FIT_TOL:
            self.fits.append(min(KD_HI, max(KD_LO, fit[1])))

    # ------------------------------------------------------------------ aiming
    def aim(self, tx: float, ty: float, v_at: float, spin: str):
        """(push, delivery angle, release state) that sends the stone through (tx, ty) at v_at on the estimated ice;
        None if out of reach."""
        M = C.master(spin, self.kd)
        H = self.hands
        angle, push = math.degrees(math.atan2(tx, ty)), 2.5
        for _ in range(6):
            rel = H.release(push, angle, spin)
            a = M.aim_rel(tx - rel["x"], ty - rel["y"], v_at)
            if a is None or a[0] > V_TOP:
                return None
            p = H.push_for(a[0], angle, spin)
            if p is None:
                return None
            push = p
            angle = a[1] - (H.release(push, angle, spin)["direction_deg"] - angle)
            if abs(angle) > 5.0:
                return None
        rel = H.release(push, angle, spin)
        th = math.radians(rel["direction_deg"])
        state = {"x": rel["x"], "y": rel["y"], "vx": rel["speed"] * math.sin(th), "vy": rel["speed"] * math.cos(th),
                 "w": C.SPIN_W * lower.SPIN_SIGN[spin]}
        return push, angle, {**rel, "state": state}

    # ------------------------------------------------------------------ the choice
    def _after(self, sheet, sid, team, spin, rel, fgz, kv=0, ka=0):
        """The sheet after a stone released at rel, off by kv sigma in speed and ka sigma in angle."""
        v, th = rel["speed"] + kv * self.sv, math.radians(rel["direction_deg"] + ka * self.sa)
        sh = sheet.copy()
        sh.throw_rules(sid, team, 0.0, 0.0, spin, fgz, fast=True,
                       state={**rel["state"], "vx": v * math.sin(th), "vy": v * math.cos(th)})
        return sh

    def _value(self, sh, me):
        """(the end's score for us if it ended now, - the distance of our best stone)."""
        team, pts = C.score_end(sh)
        own = min([C.dist_tee(s["x"], s["y"]) for s in sh.stones if s["team"] == me] or [9.0])
        return (pts if team == me else -pts if team >= 0 else 0), -own

    def _aimed(self, tx, ty, v_at, spin):
        key = (round(tx, 2), round(ty, 2), v_at, spin)
        if key not in self._aims:
            self._aims[key] = self.aim(tx, ty, v_at, spin)
        return self._aims[key]

    def _reply(self, sh, me, sid, fgz):
        """The other team's best reply on sh (its draws and its takeouts of our stones, aimed exactly on our estimate
        of the ice, both spins): our value after it."""
        targets = [(C.TEE[0] + dx, C.TEE[1] + dy, 0.0) for dx, dy in REPLY_DRAWS]
        targets += [(s["x"], s["y"], HIT_V[0]) for s in sh.stones if s["team"] == me
                    and s["y"] > C.HOG_Y and C.dist_tee(s["x"], s["y"]) < C.HOUSE_R + REPLY_REACH]
        worst = None
        for tx, ty, v_at in targets:
            for spin in ("ccw", "cw"):
                a = self._aimed(tx, ty, v_at, spin)
                if a is not None:
                    v = self._value(self._after(sh, sid, 1 - me, spin, a[2], fgz), me)
                    worst = v if worst is None or v < worst else worst
        return worst if worst is not None else self._value(sh, me)

    def act(self, view):
        st = view.get("state") or {}
        if not st.get("your_turn", True) or st.get("done"):
            return None
        stones = see.stones(view["observation"], self.spec)
        colour = st.get("your_colour") or self.spec["match"]["your_colour"]
        self.learn(st, stones)
        me = 0 if colour == "yellow" else 1
        n = int(st.get("throw_in_end") or 1)                # this stone's number in the end, 1..2 N_STONES
        fgz = n <= C.FGZ_STONES
        sheet = C.Sheet(self.kd)
        ids = {0: iter(range(C.N_STONES)), 1: iter(range(C.N_STONES, 2 * C.N_STONES))}
        for x, y, c in stones:
            t = 0 if c == "yellow" else 1
            sid = next(ids[t], None)
            if sid is not None:
                sheet.stones.append({"id": sid, "team": t, "x": x, "y": y, "vx": 0.0, "vy": 0.0, "w": 0.0, "a": 0.0})
        mine_id = next(ids[me], 2 * C.N_STONES)
        their_id = next(ids[1 - me], 2 * C.N_STONES + 1)
        sd = self.spec.get("execution_noise_1sigma") or {}
        self.sv, self.sa = float(sd.get("push_off_m_s", 0.0076)), float(sd.get("angle_deg", 0.1031))
        self._aims = {}
        shots = [(C.TEE[0] + dx, C.TEE[1] + dy, 0.0) for dx, dy in DRAWS]
        shots += [(s["x"], s["y"], v) for s in sheet.stones if s["team"] != me
                  and s["y"] > C.HOG_Y and C.dist_tee(s["x"], s["y"]) < C.HOUSE_R + HIT_REACH for v in HIT_V]

        def judge(spin, rel, tries):           # the mean over tries of (the score if the end ended now, - distance)
            vs = [self._value(self._after(sheet, mine_id, me, spin, rel, fgz, kv, ka), me) for kv, ka in tries]
            return round(sum(v[0] for v in vs) / len(vs), 6), sum(v[1] for v in vs) / len(vs)

        cands = []                             # every shot at its release, then the best TOP under the scatter
        for tx, ty, v_at in shots:
            for spin in ("ccw", "cw"):
                a = self._aimed(tx, ty, v_at, spin)
                if a is not None:
                    cands.append((judge(spin, a[2], SCATTER[:1]), spin, a, (tx, ty, v_at)))
        cands.sort(key=lambda c: c[0], reverse=True)
        judged = sorted(((judge(c[1], c[2][2], SCATTER),) + c[1:] for c in cands[:TOP]), key=lambda c: c[0],
                        reverse=True)
        if judged and n < 2 * C.N_STONES:      # the other team throws after this stone: its best reply too
            pool = judged[:DEEP]
            if n <= GUARD_LAST:                # guards: on the centre line, and in front of our best stone
                gs = [(0.0, GUARD_Y)]
                mine = sorted((C.dist_tee(s["x"], s["y"]), s["x"], s["y"]) for s in sheet.stones
                              if s["team"] == me and C.in_house(s["x"], s["y"]))
                if mine:
                    gs.append((mine[0][1], max(GUARD_Y, mine[0][2] - GUARD_GAP)))
                for gx, gy in gs:              # each with the spin that keeps it nearer its spot under the scatter
                    g = [(judge(sp, a[2], SCATTER), sp, a, (gx, gy, 0.0)) for sp in ("ccw", "cw")
                         for a in [self._aimed(gx, gy, 0.0, sp)] if a is not None]
                    pool += sorted(g, key=lambda c: c[0], reverse=True)[:1]
            fgz2 = n + 1 <= C.FGZ_STONES

            def deep(c):                       # our value after the other team's best reply
                v = self._reply(self._after(sheet, mine_id, me, c[1], c[2][2], fgz), me, their_id, fgz2)
                return round(v[0], 6), round(v[1], 6)
            judged = sorted(((deep(c),) + c for c in pool), key=lambda c: (c[0], c[1]), reverse=True)
            judged = [c[1:] for c in judged]
        best = judged[0] if judged else None
        if best is None:                       # nothing in reach: a draw to the tee by the straight line
            best = ((0, 0), "ccw", (2.5, 0.0, self.hands.release(2.5, 0.0, "ccw")), C.TEE + (0.0,))
        key, spin, (push, angle, rel), target = best
        self.last = {"end": st.get("end"), "stones": stones, "release": rel, "spin": spin, "colour": colour,
                     "draw": target[2] == 0.0}
        self.choice = {"value": key, "spin": spin, "target": target, "push": push, "angle": angle}   # for screening
        return self.hands.command(push, angle, spin)
