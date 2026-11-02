"""curling_g1's practice player (sport.toml [devworld.practice_player]): a camera-only program of the platform's own,
not the official scripted team and not the reference. It plays at the low level, as a seat does, with public files
only: its eyes (see.py: the stones from the house camera), the sport's public ice and rules (curling.py: the ice law,
the collisions, the free guard zone rule, the scoring; Master aims a stone through a point), and its hands (lower.py:
deliver commands from the seat's toolkit, its release model data.json).

Each turn, a one-step greedy choice: it tries draws to the house (the button and four spots around it) and takeouts of
the other team's stones in or near the house, both spins, each simulated once without scatter on its own picture of
the sheet and its estimate of the ice; it plays the one that would score best if the end ended now (then: its own
stone closest to the button). No guards, no look ahead, no scatter in the choice.
The ice: its deceleration scale kd starts at the middle of the documented range and is learnt from its own throws
that touched nothing: where the stone came to rest (seen at its next turn when no throw in between touched anything)
against where its release would stop on the estimated ice.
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
KD0_WEIGHT = 0.25                              # the prior's weight against one fit (a fit's error is about 1 %)
DRAWS = [(0.0, 0.0), (0.45, -0.2), (-0.45, -0.2), (0.0, -0.6), (0.0, 0.45)]     # (dx, dy) from the tee
HIT_V = 2.2                                    # m/s at the struck stone: a firm takeout
HIT_REACH = 1.0                                # m beyond the house: stones worth taking out
V_TOP = 3.2                                    # m/s: the fastest release it plays (a delivery fault above 3.35)


class Player:
    def __init__(self, spec, seat, seed=0):
        self.spec, self.seat = spec, seat
        self.hands = lower.Hands()
        self.fits = []                         # kd fitted from its own throws
        self.last = None                       # its last throw: the end, the stones before, the release, the spin

    # ------------------------------------------------------------------ the ice
    @property
    def kd(self) -> float:
        k = (KD0_WEIGHT * KD0 + sum(self.fits)) / (KD0_WEIGHT + len(self.fits))
        return round(min(KD_HI, max(KD_LO, k)), 3)

    def learn(self, st: dict, stones: list):
        """Fit kd from the last throw: its stone at rest (when nothing touched anything since) or, for a draw, its
        loss short of the far hog line or over the back line."""
        last, heard = self.last, st.get("throws_since_your_last") or []
        self.last = None
        if last is None or not heard or heard[0].get("by") != "you" or heard[0].get("end") != last["end"]:
            return
        why = " ".join(heard[0].get("removed_why") or [])
        if "(the thrown one)" in why:
            if not last["draw"]:               # a takeout that missed runs on: no bound on the ice
                return
            if "hog line" in why and "delivery fault" not in why:
                self.fits.append(min(KD_HI, self.kd * 1.06))           # short of the far hog line: more friction
            elif "back line" in why:
                self.fits.append(max(KD_LO, self.kd * 0.94))
            return
        if any(h.get("collisions_heard") or h.get("pass") or h.get("free_guard_zone_violation") for h in heard):
            return                             # something may have moved its stone (without a collision only the
                                               # thrown stone leaves play)
        mine = [(x, y) for x, y, c in stones if c == last["colour"]]
        before = [(x, y) for x, y, c in last["stones"] if c == last["colour"]]
        new = [p for p in mine if all((p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2 > 0.1 ** 2 for b in before)]
        if len(new) != 1:
            return
        rel, (xr, yr) = last["release"], new[0]
        seen = math.hypot(xr - rel["x"], yr - rel["y"])
        kd = self.kd
        for _ in range(3):                     # chord ~ 1 / kd: refine on the master path of that kd
            M = C.master(last["spin"], round(kd, 3))
            k = int(min(len(M.S) - 1, max(1, np.searchsorted(M.S, rel["speed"]))))
            pred = math.hypot(*M._local(k, 0))
            kd = min(1.3, max(0.6, kd * pred / max(seen, 1e-3)))
        self.fits.append(min(KD_HI, max(KD_LO, kd)))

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
    def act(self, view):
        st = view.get("state") or {}
        if not st.get("your_turn", True) or st.get("done"):
            return None
        stones = see.stones(view["observation"], self.spec)
        colour = st.get("your_colour") or self.spec["match"]["your_colour"]
        self.learn(st, stones)
        me = 0 if colour == "yellow" else 1
        fgz = int(st.get("throw_in_end") or 1) <= C.FGZ_STONES
        sheet = C.Sheet(self.kd)
        ids = {0: iter(range(C.N_STONES)), 1: iter(range(C.N_STONES, 2 * C.N_STONES))}
        for x, y, c in stones:
            t = 0 if c == "yellow" else 1
            sid = next(ids[t], None)
            if sid is not None:
                sheet.stones.append({"id": sid, "team": t, "x": x, "y": y, "vx": 0.0, "vy": 0.0, "w": 0.0, "a": 0.0})
        mine_id = next(ids[me], 2 * C.N_STONES)
        shots = [(C.TEE[0] + dx, C.TEE[1] + dy, 0.0) for dx, dy in DRAWS]
        shots += [(s["x"], s["y"], HIT_V) for s in sheet.stones if s["team"] != me
                  and s["y"] > C.HOG_Y and C.dist_tee(s["x"], s["y"]) < C.HOUSE_R + HIT_REACH]
        best = None
        for tx, ty, v_at in shots:
            for spin in ("ccw", "cw"):
                a = self.aim(tx, ty, v_at, spin)
                if a is None:
                    continue
                sh = sheet.copy()
                sh.throw_rules(mine_id, me, 0.0, 0.0, spin, fgz, fast=True, state=a[2]["state"])
                team, pts = C.score_end(sh)
                value = pts if team == me else -pts if team >= 0 else 0
                own = min([C.dist_tee(s["x"], s["y"]) for s in sh.stones if s["team"] == me] or [9.0])
                key = (value, -own)
                if best is None or key > best[0]:
                    best = (key, spin, a, (tx, ty, v_at))
        if best is None:                       # nothing in reach: a draw to the tee by the straight line
            best = ((0, 0), "ccw", (2.5, 0.0, self.hands.release(2.5, 0.0, "ccw")), C.TEE + (0.0,))
        key, spin, (push, angle, rel), target = best
        self.last = {"end": st.get("end"), "stones": stones, "release": rel, "spin": spin, "colour": colour,
                     "draw": target[2] == 0.0}
        self.choice = {"value": key, "spin": spin, "target": target, "push": push, "angle": angle}   # for screening
        return self.hands.command(push, angle, spin)
