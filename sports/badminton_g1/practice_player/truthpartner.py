"""PPTRAIN-G1 (11-02): the practice player variants that read the shuttle's true state in the practice world (declared:
sport.toml [devworld.practice_player] truth_state; the practice world gives it to the practice player's own seat only,
state.robot.practice_truth). The Engineer reference (refpartner) plans every shot coming to it from the true flight
(engref's Eye.plan on the true position and velocity now) instead of its camera fit; everything else (walking policy,
canned strokes, serves) is engref's. TruthHardPartner also draws its serves as hardserve.HardServeReference.

    sport.toml [devworld.practice_player] player = "truthpartner:TruthPartner" (or TruthHardPartner), truth_state = true
"""
from __future__ import annotations

import numpy as np

import engref as E
import hardserve as HS
import refpartner as RP


class _TruthMixin:
    def _truth_plan(self, st):
        r = self.ref
        tr = ((st.get("robot") or {}).get("practice_truth")) or None
        sk = r.shot_key(st)
        if tr is None or sk is None or not tr.get("live"):
            return False
        k = int(st.get("step", tr.get("step", 0)))
        if r.eye.key != sk[0]:
            r.eye.key, r.eye.choice = sk[0], None
        rb = st.get("robot") or {}
        me = (float(rb.get("x", 0.0)), float(rb.get("y", -1.6)))
        pl = r.eye.plan((k * E.DT, np.asarray(tr["shuttle_pos"], float), np.asarray(tr["shuttle_vel"], float), 0.0),
                        k, me, r.side_fixed)
        if pl is not None:
            r.take_plan(pl)
        return True

    def act(self, view):
        st = dict(view.get("state") or {})
        if self._truth_plan(st):                          # the shot coming to it: the true flight, no camera fit
            return self.ref.decide(st)
        return super().act(view)                          # tosses, serves, everything else: refpartner's path


class TruthPartner(_TruthMixin, RP.RefPartner):
    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.ref.eye.T_BIAS = 0.0                         # (the camera fits' bias: not in the true flight)


class TruthHardPartner(_TruthMixin, RP.RefPartner):
    def __init__(self, spec, seat, seed=0):
        self.ref = HS.HardServeReference(spec, seat, seed)
        self.seen = -1
        self.ref.eye.T_BIAS = 0.0
