"""The practice player in mode strong (the default; sport.toml [devworld.practice_player], STANDARDS C3 11-02: our
strongest program): the reference player's planner (refplan.py) on the practice player's own true state, its throws
delivered by lower.py.

truth_state: in a practice world with opponent practice_player, the practice player's own seat (never the practising
seat) finds in its state "practice_player": {"mode", "truth": {"kd", "stones"}} (plugin.CurlingMatch.observe): the
practice ice's deceleration scale and every stone in play (x, y, colour). The planner takes them in place of the stones
it would see in the house camera and the ice it would learn (IceFit); without a truth (outside a practice world) it
plays as the reference does, by its camera and its ice fits. Its throw (release speed, direction, spin, released where
the reference's planner puts the release) becomes one deliver command of lower.Hands (for_release).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lower  # noqa: E402
import refplan  # noqa: E402


class Strong(refplan.Reference):
    def __init__(self, spec, seat, seed=0):
        super().__init__(dict(spec, action_level="high"), seat, seed)    # its throws: speed, angle, spin
        self.hands = lower.Hands()

    def act(self, view):
        st = view.get("state") or {}
        if not st.get("your_turn", True) or st.get("done"):
            return None
        truth = (st.get("practice_player") or {}).get("truth")
        if truth is None:                      # no truth: the reference's own eyes and ice
            t = super().act(view)
        else:
            stones = [(float(s["x"]), float(s["y"]), s["colour"]) for s in truth["stones"]]
            ctx = refplan.context(st, self.tie)
            if ctx is not None:
                ctx.update(kd_sd=0.0, kd_fits=99, opp_noise=self.opp_noise)   # the ice known
            v, a, spin, self.last = refplan.plan(stones, self.mine, fgz=(st.get("throw_in_end") or 99) <= 5,
                                                 kd=float(truth["kd"]), ctx=ctx)
            t = {"type": "throw", "speed": v, "angle": a, "spin": spin}
        if not isinstance(t, dict) or t.get("type") != "throw":
            return t
        return self.hands.for_release(t["speed"], t["angle"], t["spin"])
