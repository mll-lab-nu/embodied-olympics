"""Step-4 screening hooks of tabletennis_g1 (tools/screen/play.py, tools/screen/README.md; the [reference] hook of
tools/check stage 5, screen/reference.py). Variants:

  reference        the sport's reference player (builtin_players.OpenReference): camera images only
  reference_truth  the same player with its perception replaced by the true state: the ball's true position at the
                   control steps of the frames the cameras would draw (the plugin's camera_job selection), on the ball's
                   own clock; no images. The sport declares no perception noise for a player, so none is added
  idle             never acts (the skill-necessity floor: it never serves, so it loses by its undue-delay faults)
  stand            holds the ready pose (one joints command) and never serves
  astra_serve      the open-loop service GPT-6 Astra found in its first trial (screen/astra_serve.json: a pose, the
                   lowest toss, one joint trajectory) on its own services, and nothing else (it never returns a ball):
                   the simple-baseline check of a service the lowest level could not return (screening report §7)

DELAY = 1 is the hooks' simulated program latency (tools/screen/play.py; core 0.5.0 has no declared reaction delay: an
act takes effect at e = r + L, L = 0 at the joint layer). It keeps the setting the levels and B9 were calibrated at
(the reaction delay D = 1 of core 0.4, g1tt-1 to g1tt-8; a program answering within a control step): play.py then
observes every control step while nothing is in flight; the reference sends its joint targets at 50 Hz of game time
(OpenReference: every 2 control steps, as its live control loop), so every observation cadence plays it the same way.
"""
from __future__ import annotations

import numpy as np

import builtin_players as bp

DELAY = 1                         # the simulated program latency (control steps; the docstring)
FORMAT = "match"
ACTION_LEVEL = "low"
LEVELS = [1, 2, 3]
REFERENCE = "reference"
REPLICAS = []
BASELINES = ["stand", "astra_serve"]
NECESSITY = ["idle"]
SENSITIVITY = {}
VARIANTS = ("reference", "reference_truth", "reference_noisy", "reference_25hz", "idle", "stand", "astra_serve")
TRUTH = ["reference_truth"]
REFERENCE_TRUTH = "reference_truth"
NO_IMAGES = {"reference_truth", "idle", "stand", "astra_serve"}


class TruthPlayer(bp.Player):
    """The reference's Player fed with the true ball position in the frames the cameras would show."""

    def update(self, obs, img, k_req):
        L = super().update(obs, None, k_req)
        for k, pos in (obs.get("ball_true") or []):
            t = round((int(k) - L["launch"]) * bp.DT, 3)
            if not L["done"] and t > 0.005:
                L["frames"][t] = np.asarray(pos, float)
        return L


class TruthReference(bp.OpenReference):
    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        P = self.P
        self.P = TruthPlayer(P.cams, aim_y=P.aim_y, aim_x=P.aim_x, vys=P.vys, vp_max=P.vp_max,
                             tangential=P.tangential)

    def _decide(self, view):
        st = view["state"]
        if st.get("ball_true") is not None:      # the truth frames go into the observation the Player reads
            view = dict(view, state=dict(st), observation=dict(view.get("observation") or {}, image_png_b64=None))
        return super()._decide(view)


class NoisyPlayer(bp.Player):
    """E2 control of perception (g1tt-10): the reference's camera triangulation with an extra Gaussian error of NOISE
    metres per axis on every ball position it detects (each frame once)."""
    NOISE = 0.02

    def update(self, obs, img, k_req):
        L = super().update(obs, img, k_req)
        seen = L.setdefault("_noised", set())
        rng = L.setdefault("_rng", np.random.default_rng([int(L["launch"]) & 0xFFFF, 77]))
        with self.lock:
            for t in list(L["frames"]):
                if t not in seen:
                    L["frames"][t] = np.asarray(L["frames"][t], float) + rng.normal(0.0, self.NOISE, 3)
                    seen.add(t)
        return L


class NoisyReference(bp.OpenReference):
    def __init__(self, spec, seat, seed=0, noise=0.02):
        super().__init__(spec, seat, seed)
        P = self.P
        self.P = NoisyPlayer(P.cams, aim_y=P.aim_y, aim_x=P.aim_x, vys=P.vys, vp_max=P.vp_max,
                             tangential=P.tangential)
        self.P.NOISE = float(noise)


class Reference25Hz(bp.OpenReference):
    """E2 control of whole-body control (g1tt-10): the same reference with its striker run at 25 Hz instead of 50 Hz
    (each joint target held 40 ms), in-process only."""

    def act(self, view):
        st = view.get("state") or {}
        if st.get("world") not in (None, "running") or st.get("step") is None:
            return None
        self.now = st
        toss = self._decide(view)
        if toss is not None:
            return toss
        k = int(st["step"])
        if self._joints_k is not None and 0 <= k - self._joints_k < 2 * bp.POLICY_EVERY:
            return None
        self._joints_k = k
        return self._joints(st)


class AstraServe:
    """Astra's recorded service on every own service (the same commands, the same step offsets), idle otherwise."""

    def __init__(self, spec, seat, seed=0):
        import json
        from pathlib import Path
        self.S = json.loads((Path(__file__).resolve().parent / "astra_serve.json").read_text())
        self.point, self.plan = None, []

    def act(self, view):
        st = view.get("state") or {}
        if st.get("world") not in (None, "running") or st.get("step") is None:
            return None
        k, sv = int(st["step"]), st.get("serve") or {}
        if st.get("point") != self.point:
            self.point, self.plan = st.get("point"), []
        if not self.plan and st.get("you_serve") and sv.get("server") == "you" and sv.get("phase") == "open":
            k_toss = k + 1 + int(self.S["toss_after_pose_steps"])        # the offsets of Astra's commands
            self.plan = [[k + 1, self.S["pose"]], [k_toss, self.S["toss"]],
                         [k_toss + int(self.S["swing_after_toss_steps"]), self.S["swing"]]]
        for row in self.plan:                       # the command due at the next step (D = 1), or the first overdue
            if row[1] is not None and row[0] <= k + 1:
                body, row[1] = row[1], None
                return body
        return None

    def review(self, reply):
        return "astra_serve: scripted", "astra_serve: same service"


def prepare(variant, opts):
    """Calibration experiments only (never a task): opts opp = JSON {level: {key: value}} overrides of the platform
    opponent's level dicts (sim/opponent.py LEVELS), e.g. --opt 'opp={"4": {"aim_x": 0.3}}'."""
    import json
    if opts.get("opp"):
        import opponent as OP
        for lv, over in json.loads(opts["opp"]).items():
            OP.LEVELS[int(lv)] = dict(OP.LEVELS[int(lv)], **over)


def make_player(variant, spec, seat, seed, delay, opts):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant} (one of {VARIANTS})")
    cls = {"reference": bp.OpenReference, "reference_truth": TruthReference, "idle": bp.Idle, "stand": bp.Stand,
           "astra_serve": AstraServe, "reference_noisy": NoisyReference, "reference_25hz": Reference25Hz}
    if variant == "reference_noisy":
        p = NoisyReference(spec, seat, seed, noise=float(opts.get("noise", 0.02)))
    else:
        p = cls[variant](spec, seat, seed)
    p.variant = variant
    return p


def augment_view(view, m, seat, player):
    """reference_truth: the ball's true position (the seat's own frame) at the steps of the frames the cameras would
    draw, only while a ball comes to the player (screening only; never in a task)."""
    if getattr(player, "variant", None) != "reference_truth" or not hasattr(m, "g"):
        return
    st = view["state"]
    if st.get("ball_state") == "coming to you" and st.get("ball_in_play"):
        import g1duel
        import g1world
        g = m.g
        side = "A" if seat == "A" else ("B" if m.duel else "A")
        hist = list(g.hist) or [g._snap()]
        sel = [hist[max(0, len(hist) - 1 - b)] for b in reversed(g1duel.VIEW_BACK)]
        st["ball_true"] = [(int(h["k"]), [float(x) for x in g1world.own(side, np.asarray(h["qpos"][0:3], float))])
                           for h in sel]


def wants_images(player, m, seat):
    """Speed only: images are drawn only while a ball comes to a player that looks at them (OpenReference decodes them
    only then)."""
    if getattr(player, "variant", None) in NO_IMAGES:
        return False
    if not hasattr(m, "g"):
        return True
    g = m.g
    side = "A" if seat == "A" else "B"
    return bool(g.in_play() and g.rs["expect"] == side)


def summary(res, players):
    ff = res["final_fields"]
    sc = ff.get("score") or {}
    pts = ff.get("points") or []
    if res.get("format") == "duel":
        return {"won": res.get("winner") == "A", "first_server": ff.get("first_server"), "score": sc}
    you, opp = sc.get("A", 0), sc.get("opponent", 0)
    serves = ff.get("serves") or []
    own_srv = [s for s in serves if s.get("server") == "A" and s.get("verdict")]
    rally = [p for p in pts if p.get("winner") is not None]
    return {"won": bool(ff.get("won")), "scores": [you, opp],
            "point_share": you / max(1, you + opp),
            "report": {"legal services": [sum(s.get("verdict") in ("good", "let") for s in own_srv), len(own_srv)],
                       "points won in a rally (hits >= 2)": [sum(p.get("winner") == "A" and (p.get("hits") or 0) >= 2
                                                                 for p in rally), len(rally)]}}
