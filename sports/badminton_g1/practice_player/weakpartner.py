"""L1W (BADL1 11-15): a weaker first level of the Engineer track's scripted ladder, L1W < L2 < L3 at the shuttle's
true state (sport.toml [platform_seat] engineer_levels_read = "truth", declared asymmetry OP3). It is level 1's program
(truthpartner.TruthPartner: the Engineer reference planning every shot coming to it from the shuttle's true flight,
walking policy, canned strokes, no receive library) with four human-scale handicaps, each a parameter, every random
draw seeded by the match seed and the shot (point, step), so a replay of the same match draws the same errors:

  REACT_S     the shot is read only once it has flown this long (a reaction time; before it the robot keeps to its
              base, or holds its receiving spot on a serve, as before a first fit)
  TIMING_SD   s, one standard deviation: each shot's swing meets its contact step this much early or late (one draw
              per shot, rounded to control steps, clipped at 2.5 sd); the stroke, its aim and the walk are level 1's
  SPEED       the walking command's limits (forward, back, sideways, the norm) times this; the planner's own speed
              model (Eye.SPEED) with them
  SERVE_EASY  its random legal serve is drawn with weight rate ** -SERVE_EASY, rate = the share of reference duels
              that serve won outright (rl/g1_serve_aces.json, the table hardserve.py draws level 2's hard serves by,
              weight rate ** 2): it serves the most returnable of its legal serves most often; every serve stays legal

Robot, limits, rules, physics, scoring: unchanged (the same joint layer, the same body at Unitree's limits).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

import engref as E
import truthpartner as TP

HERE = os.path.dirname(os.path.abspath(__file__))


def _env(name, default):
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else float(default)


class WeakReference(E.EngReference):
    REACT_S = _env("BL1W_REACT_S", 0.10)
    TIMING_SD = _env("BL1W_TIMING_SD", 0.02)
    SPEED = _env("BL1W_SPEED", 0.75)
    SERVE_EASY = _env("BL1W_SERVE_EASY", 2.0)

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.weak_seed = int(seed)
        self.recv_lib = None                              # level 1: no receive library
        s = float(self.SPEED)
        self.V_FWD, self.V_BACK, self.V_SIDE = self.V_FWD * s, self.V_BACK * s, self.V_SIDE * s
        self.V_MAX = self.V_MAX * s
        sp = getattr(self.eye, "SPEED", E.Eye.SPEED)
        self.eye.SPEED = (float(sp[0]) * s, float(sp[1]) * s)   # (instance: other players keep the class's)
        self._dk = 0
        self.stats["weak"] = {"react_s": self.REACT_S, "timing_sd": self.TIMING_SD, "speed": s,
                              "serve_easy": self.SERVE_EASY, "dk": []}

    # the swing's timing error, one draw per shot
    def shot_dk(self, key):
        if not self.TIMING_SD or key is None:
            return 0
        kk = list(key) if isinstance(key, (list, tuple)) else [key]
        try:
            ent = [int(self.weak_seed) & 0xFFFFFFFF, 1515] + [int(x) & 0xFFFFFFFF for x in kk]
        except (TypeError, ValueError):
            return 0
        z = float(np.clip(np.random.default_rng(ent).normal(), -2.5, 2.5))
        return int(round(z * self.TIMING_SD / E.DT))

    def shift(self, scale):
        return super().shift(scale) + int(self._dk)

    def stroke_rows(self, k, pl):
        self._dk = self.shot_dk((pl or {}).get("key"))
        if self.swing is None and pl is not None and pl.get("k_c") is not None:
            d = self.stats["weak"]["dk"]
            if len(d) < 200 and (not d or d[-1][0] != list(pl["key"])):
                d.append([list(pl["key"]), self._dk])
        try:
            return super().stroke_rows(k, pl)
        finally:
            self._dk = 0

    # the easy serve draw (the reverse of hardserve.py's weight)
    def serve_random(self, right):
        if self.SERVE_EASY <= 0 or self.serves_measured is None:
            return super().serve_random(right)
        if not hasattr(self, "_aces"):
            self._aces = json.load(open(os.path.join(HERE, "rl", "g1_serve_aces.json")))["serves"]
        c = self.court
        short = 1.98 * c.scale

        def margin(x):
            lx, ly = abs(float(x["land"][0])), float(x["land"][1])
            return min(lx, c.X - lx, ly - short, c.Y - ly)
        cands = [None] + [x for x in self.serves_measured if x["right"] == right and x["legal"] and
                          x.get("hit") and x.get("scale") is not None and margin(x) >= self.SERVE_MARGIN]

        def weight(x):
            if x is None:
                key = "%s|None|%d|0.0" % (bool(right), 78 if right else 75)
            else:
                key = "%s|%s|%s|%s" % (bool(right), x["scale"], x["row"], float(x.get("yaw", 0.0)))
            r = (self._aces.get(key) or {}).get("rate", 0.3)
            return max(float(r), 0.02) ** (-self.SERVE_EASY)
        w = np.array([weight(x) for x in cands])
        x = cands[int(self.serve_rng.choice(len(cands), p=w / w.sum()))]
        self.stats.setdefault("serve_draws", []).append([bool(right), None if x is None else [x["scale"], x["row"]]])
        if x is None:
            return None
        r = next(r for r in self.serves.options if r["scale"] == x["scale"] and r["row"] == x["row"])
        return {"scale": x["scale"], "row": x["row"], "base": "fh", "land": x["land"], "rel": r["rel"],
                "yaw": float(x.get("yaw", 0.0))}


class WeakTruthPartner(TP.TruthPartner):
    """Level L1W's player: TruthPartner on WeakReference, reading a shot only REACT_S after it was played."""

    def __init__(self, spec, seat, seed=0):
        self.ref = WeakReference(spec, seat, seed)          # (as TruthHardPartner: its own reference)
        self.ref.eye.T_BIAS = 0.0
        self.seen = -1

    def _truth_plan(self, st):
        tsp = st.get("t_since_played")
        if st.get("ball_state") == "coming to you" and tsp is not None and float(tsp) < self.ref.REACT_S:
            return False                                    # not reacted yet: no plan (the base / the spot)
        return super()._truth_plan(st)
