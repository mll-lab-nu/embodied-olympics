"""The practice player in mode strong (the default; sport.toml [devworld.practice_player], STANDARDS C3 11-02: our
strongest program): the reference player's planner (refplan.py) on the practice player's own true state, its throws
delivered by lower.py.

truth_state: in a practice world with opponent practice_player, the practice player's own seat (never the practising
seat) finds in its state "practice_player": {"mode", "truth": {"kd", "stones", "noise"}} (plugin.CurlingMatch.observe):
the practice ice's deceleration scale, every stone in play (x, y, colour) and its own execution scatter's draw for this
throw (dv, da). The planner takes the first two in place of the stones it would see in the house camera and the ice it
would learn (IceFit); without a truth (outside a practice world) it plays as the reference does, by its camera and its
ice fits. Its throw (release speed, direction, spin, released where the reference's planner puts the release) becomes
one deliver command of lower.Hands (for_release) that cancels the draw (the command's push less dv, its angle less da)
and is corrected once by the toolkit's rehearsal; the planner then judges its own shots under the scatter that is left,
MY_NOISE, not the player's documented one, and searches as SEARCH says.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lower  # noqa: E402
import refplan  # noqa: E402

SEARCH = {"my_axes": 0, "reply_level": "mine", "fine": True, "top": 12}
                                              # its search with its draw cancelled (refplan.search ctx): its shot alone
                                              # (no scatter points), the other team's reply from every kind of shot (the
                                              # reference's own candidates: freezes, come-arounds, taps too), finer shots
                                              # of its own (refplan.shots fine), the best 12 answered; against the BOSS
                                              # 129 of 200 (seeds 1-200; the reference's search 53 of 100, without fine
                                              # and top 121 of 200): screen/practice_player_strength.py
MY_NOISE = (0.0012, 0.03)                     # 1 sigma (m/s, deg) left with the draw cancelled: the robot's joint
                                              # sensors (sport.toml execution_noise_1sigma: about 1 mm/s and 0.02 deg
                                              # for a draw) and the hands' rehearsal (lower: about 0.1 mm/s, 0.02 deg)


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
                ctx.update(kd_sd=0.0, kd_fits=99, opp_noise=self.opp_noise,    # the ice known, its draw cancelled
                           my_noise=MY_NOISE if truth.get("noise") is not None else refplan.NOISE_ME)
                if truth.get("noise") is not None:
                    ctx.update(SEARCH)
            v, a, spin, self.last = refplan.plan(stones, self.mine, fgz=(st.get("throw_in_end") or 99) <= 5,
                                                 kd=float(truth["kd"]), ctx=ctx)
            return self.hands.for_release(v, a, spin, scatter=truth.get("noise"), refine=1)
        if not isinstance(t, dict) or t.get("type") != "throw":
            return t
        return self.hands.for_release(t["speed"], t["angle"], t["spin"])
