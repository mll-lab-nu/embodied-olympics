"""tabletennis_g1's practice player since g1tt-12 (C3-strong, Chi 11-04: "the practice player is our strongest
program"): our reference program (refplayer.OpenReference, the practice player's own copy of
builtin_players.OpenReference with its library, screen/make_refpartner.py) playing the other G1 of a practice world,
with the ball's true position in place of its camera triangulation (declared: sport.toml [devworld.practice_player]
truth_state; the practice world gives it to the practice player's own seat only, state.robot.practice_truth).

  perception  the ball's true position (its own frame) at the control steps its cameras' frames would show (latency
              L = 2 steps: the last 4 frames 0 / 20 / 40 / 60 ms apart), while a ball comes to it; no images (sport.toml
              realtime_images = false). Without it (a world that does not give it) it uses its cameras as the
              reference does
  decisions   the reference's: the flight fit, the capability-aware stroke choice (the striker's measured capability),
              its preferred aim, a seeded mixed choice; a serve drawn from the G1 serve repertoire each point
  body        the reference's learned whole-body striker at 50 Hz on all 29 joints (every 2 control steps)

A black box to the seat: its own container, the player's interface only (its seat's observation and /spec), acts at
the joint layer. In-process form: every act() is one control cycle (the practice service calls it every `every`
control steps, sport.toml).

    RefPartner(spec, seat, seed=0).act(view) -> an act body or None     (core/local.py's player interface)
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import refplayer as R  # noqa: E402


class TruthPlayer(R.Player):
    """The reference's Player fed with the ball's true position at the frames' steps (state.ball_true)."""

    def update(self, obs, img, k_req):
        L = super().update(obs, None if obs.get("ball_true") else img, k_req)
        for k, pos in (obs.get("ball_true") or []):
            t = round((int(k) - L["launch"]) * R.DT, 3)
            if not L["done"] and t > 0.005:
                L["frames"][t] = np.asarray(pos, float)
        return L


class RefPartner(R.OpenReference):
    every_s = 0.02

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.period = None                     # in-process form: every act() is one control cycle, plans at once
        P = self.P
        self.P = TruthPlayer(P.cams, aim_y=P.aim_y, aim_x=P.aim_x, vys=P.vys, vp_max=P.vp_max,
                             tangential=P.tangential)

    def _decide(self, view):
        st = view.get("state") or {}
        tr = (st.get("robot") or {}).get("practice_truth")
        if tr is not None:                      # the truth frames go into the observation the Player reads
            view = dict(view, state=dict(st, ball_true=tr.get("ball") or []),
                        observation=dict(view.get("observation") or {}, image_png_b64=None))
        return super()._decide(view)

    def review(self, reply):
        return "practice player: scripted", "practice player: same policy"
