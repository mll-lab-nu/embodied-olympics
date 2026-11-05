"""G1 badminton's practice player since G1FIX 11-02 (decision: "the practice player is the agent's model to learn
from"): the platform's strongest program, the Engineer reference (engref.EngReference: the joint layer, the trained
walking policy, the canned stroke library, the receive planned from the other's toss, a random legal serve each
point), playing robot B of a practice world. A black box to the seat: its own container and CPUs (sport.toml
[devworld.practice_player]), the player's interface only (the robot's observation: whitelisted state and the head
cameras' frame, /spec), acts at the joint layer (plan / toss), called every `every` control steps.

    RefPartner(spec, seat, seed=0).act(view) -> an act body or None     (core/local.py's player interface)

The reference's HTTP loop (EngReference.play) runs its perception in a second process; here the practice service calls
it synchronously, so each call feeds the frame to the reference's eye in process (the other's toss before a serve,
the shot coming to it) and then decides.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import engref as E  # noqa: E402


# G1FIX round 3: as practice player the reference receives without the toss anticipation (D-g1fix-e B) and without
# the 0.6 / 0.7 x strokes (C): with them its returns of the 13 match serve types fell from 46.9 % to 38.2 % in the
# practice drill (called every 2 steps; GPU-cluster runs rp1 vs rp6); the environment can still switch them on.
if "ENGREF_ANTICIPATE" not in os.environ:
    E.Eye.ANTICIPATE = False
if "ENGREF_MIN_STROKE_SCALE" not in os.environ:
    E.MIN_STROKE_SCALE = 0.75


class RefPartner:
    every_s = 0.02

    def __init__(self, spec, seat, seed=0):
        self.ref = E.EngReference(spec, seat, seed)
        self.seen = -1                           # the newest frame step given to the eye

    def act(self, view):
        st = dict(view.get("state") or {})
        ob = view.get("observation") or {}
        r = self.ref
        tk, sk = r.toss_key(st), r.shot_key(st)
        ks, cams = ob.get("view_steps") or [], ob.get("view_cameras") or []
        if ob.get("image_png_b64") and ks and cams and (tk is not None or sk is not None):
            T = E.BP.tiles({"image_png_b64": ob["image_png_b64"]})   # every frame of the view not seen yet,
            rb = st.get("robot") or {}                                 # oldest first (the request view: 4 frames)
            me = (float(rb.get("x", 0.0)), float(rb.get("y", -1.6)))
            off = len(ks) - len(T or [])
            for j, k in enumerate(ks[off:] if T else []):
                i = off + j
                if k <= self.seen:
                    continue
                self.seen = int(k)
                if tk is not None:
                    r.eye.toss_frame(int(k), T[j], cams[i], tk[0], tk[1])
                else:
                    pl = r.eye.frame(int(k), T[j], cams[i], sk[0], sk[1], int(st.get("step", 0)), me, r.side_fixed,
                                     r.serve_court(st))
                    if pl is not None:
                        r.take_plan(pl)
        return r.decide(st)
