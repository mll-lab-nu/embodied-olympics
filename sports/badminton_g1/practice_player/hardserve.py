"""PPTRAIN-G1 (11-02): the practice player variant "hard serves": today's practice player (the Engineer reference
through refpartner: its cameras, flight fit, walking policy, canned strokes, receive) whose random legal serve is
drawn by how hard it is. Each of its legal serves (the canned serve and the measured legal ones, rl/g1_serves_measured.json,
landing >= 10 cm inside the lines; the same set as engref.serve_random) is drawn with weight w ** SERVE_HARD, w = the
share of reference-vs-reference points that serve won outright in the 24 x1 duels of G1FIX round 3
(rl/g1_serve_aces.json, (aces + 1) / (n + 2)); every serve stays possible and the toss point / timing scatter is
engref's. Official x1 duels against today's practice player (screening/pptrain_badminton_g1_1102_zh.md): point share
0.665 vs 0.485 for the control, 19 of 24 games.

sport.toml [devworld.practice_player] player = "hardserve:HardServePartner" selects it; "refpartner:RefPartner" is
today's practice player.
"""
from __future__ import annotations

import json
import os

import numpy as np

import engref as E
import refpartner as RP

HERE = os.path.dirname(os.path.abspath(__file__))


class HardServeReference(E.EngReference):
    SERVE_HARD = float(os.environ.get("PP_SERVE_HARD", "2"))      # the weight's exponent (0: engref's uniform draw)

    def serve_random(self, right):
        if self.SERVE_HARD <= 0 or self.serves_measured is None:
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
            if x is None:                                    # the canned serve: its contact row per court
                key = "%s|None|%d|0.0" % (bool(right), 78 if right else 75)
            else:
                key = "%s|%s|%s|%s" % (bool(right), x["scale"], x["row"], float(x.get("yaw", 0.0)))
            r = (self._aces.get(key) or {}).get("rate", 0.3)
            return max(float(r), 0.02) ** self.SERVE_HARD
        w = np.array([weight(x) for x in cands])
        x = cands[int(self.serve_rng.choice(len(cands), p=w / w.sum()))]
        self.stats.setdefault("serve_draws", []).append([bool(right), None if x is None else [x["scale"], x["row"]]])
        if x is None:
            return None
        r = next(r for r in self.serves.options if r["scale"] == x["scale"] and r["row"] == x["row"])
        return {"scale": x["scale"], "row": x["row"], "base": "fh", "land": x["land"], "rel": r["rel"],
                "yaw": float(x.get("yaw", 0.0))}


class HardServePartner(RP.RefPartner):
    def __init__(self, spec, seat, seed=0):
        self.ref = HardServeReference(spec, seat, seed)
        self.seen = -1
