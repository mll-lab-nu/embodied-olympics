"""racing_full's step-4 screening hooks (tools/screen/README.md): the variants the screening matches play, run by
tools/screen/play.py inside the sport's image (simulator at /srv; the sport's modules importable). Format passing
(levels 1-4) unless a variant says otherwise; FORMAT can be overridden by the batch.

reference        the camera reference (builtin_players.Reference), unchanged
reference_truth  the same driver with the defender's true position instead of the camera estimate (screening only:
                 augment_view hands it the match)
Simple baselines (truth perception first):
  slow           the reference line at 0.6 of the plan, never attacks
  flat_out       full throttle on the centre line (with the reference's traction control and gears)
  follow         the reference driver that never attacks (stays in the defender's wake)
  random         random pedals, steering and gears
Narrow play (evidence that the upper levels can be won, the user's rule of 2026-10-16): narrow / narrow_truth is the
  reference aimed at the defender's habits (it drives a fixed line at a fixed pace, does not defend, and backs off
  from a car ahead in its lane): it follows at 10 m without a dirty-air margin, tows at 7 m on the long straight,
  pulls out at 12 m to the inside of the next corner, out-brakes it there instead of giving up ("dive"), and moves
  back onto the line once 6 m ahead. narrow_truth also knows the defender's true position, speed and pace.
Necessity: nop (never drives).
Sensitivity (impair one capability of the camera reference):
  A1 3D perception   a1_blur (image at 1/2 resolution), a1_coarse (1/4)
  A2 dynamics        a2_grip_hi (plans with 15 % more grip than the tyres give), a2_grip_x13 (30 % more)
  A3 execution       a3_noise (steering noise sd 0.01 rad), a3_noise_big (sd 0.03 rad)
  A4 real time       a4_nocomp (no latency compensation), a4_hold3 (decides at every 3rd observation)
  B2 racecraft       b2_early (attacks wherever it is close, not only on the longest straight)
"""
from __future__ import annotations

import math
import random

import numpy as np

import builtin_players as bp

FORMAT = "passing"
ACTION_LEVEL = "low"
LEVELS = [1, 2, 3, 4]
REFERENCE = "reference"
REFERENCE_TRUTH = "reference_truth"
REPLICAS = ["reference_rep"]
BASELINES = ["slow", "flat_out", "follow", "random"]
NARROW = ["narrow", "narrow_truth"]
NECESSITY = ["nop"]
SENSITIVITY = {"A1": ["a1_blur", "a1_coarse"], "A2": ["a2_grip_hi", "a2_grip_x13"], "A3": ["a3_noise", "a3_noise_big"],
               "A4": ["a4_nocomp", "a4_hold3"]}
# B2 was not sensitive (docs/screening/racing_full.md §6): kept as a diagnostic
DIAGNOSTIC = ["b2_early"]
TRUTH = ["reference_truth", "narrow_truth", "slow", "flat_out", "follow"]
VARIANTS = [REFERENCE] + REPLICAS + BASELINES + NARROW + DIAGNOSTIC + NECESSITY + [v for vs in SENSITIVITY.values() for v in vs] + [REFERENCE_TRUTH]
NO_IMAGES = {"slow", "flat_out", "follow", "random", "nop", "reference_truth", "narrow_truth"}


class Variant(bp.Reference):
    def __init__(self, spec, seat, seed, variant):
        self.variant = variant
        super().__init__(spec, seat, seed)
        self.rng = random.Random(f"racing_full-screen:{variant}:{seat}:{seed}")
        self.m, self.n_obs = None, 0
        if variant in ("a2_grip_hi", "a2_grip_x13"):
            k = 1.15 if variant == "a2_grip_hi" else 1.30
            self.veh.mu_f *= k; self.veh.mu_r *= k
            self.v0, self.a0 = self.veh.profile(self.line)
        if variant in ("narrow", "narrow_truth"):              # aimed at the defender's habits (see the docstring)
            import os
            kf, kt, kp, kr, kg, kd = (float(x) for x in os.environ.get("RF_NARROW", "10,7,12,-6,1.0,1.0").split(","))
            self.veh.mu_f *= kg; self.veh.mu_r *= kg
            self.v0, self.a0 = self.veh.profile(self.line)
            self.k_follow, self.k_dirty, self.k_tow, self.k_pull, self.k_rejoin = kf, kd, kt, kp, kr
            self.k_dive = os.environ.get("RF_DIVE", "1") == "1"
            self.k_copy = True
            if os.environ.get("RF_NARROW2"):                   # attack window, start fraction, dive braking (decel, margin)
                self.k_window, self.k_start, self.k_decel, self.k_bmargin = (float(x) for x in os.environ["RF_NARROW2"].split(","))
            self.k_margin = 0.0 if variant == "narrow_truth" else 0.03
        if variant == "slow":
            self.v_scale = 0.6
            self.v0, self.a0 = self.v0 * 0.6, self.a0 * 0.36
        if variant == "flat_out":
            self.line = self.centre
            self.line_cs = np.arange(self.centre.n) * self.centre.ds
            self.v_def_base = self.veh.profile(self.centre)[0]   # the defender model on the same points
            self.v0, self.a0 = np.full(self.centre.n, 95.0), np.zeros(self.centre.n)
        self.reset()

    def reset(self):
        super().reset()
        if self.variant == "a4_nocomp":
            self.delay = 0.0                                     # and no allowance for the decision period
            self.obs_dt = 0.0

    def detect(self, img, ins):
        if self.variant in ("reference_truth", "narrow_truth") and self.m is not None:
            self.k_margin = 0.0 if self.variant == "narrow_truth" else self.k_margin
            w = self.m.w
            if 'B' not in w.cars:
                return None
            sB = w.st['B']['prog'] % w.tr.length
            pa = np.array([ins['x_m'], ins['y_m']])
            pb = np.asarray(w.data.xpos[w.cars['B'].bid][:2])
            import world as WD                                   # truth: its pace and speed too (screening only)
            self.b_pace = WD.PACE[w.level]
            self.b_v = float(np.linalg.norm(w.data.qvel[w.cars['B'].vadr:w.cars['B'].vadr + 2]))
            self.b_s = sB; self.b_since = 1.0
            return ((sB - 2.6) % w.tr.length, w.st['B']['lat'], float(np.linalg.norm(pb - pa)))
        return super().detect(img, ins)

    def racecraft(self, view, st, ins, dt):
        if self.variant in ("slow", "follow", "flat_out"):
            off, vl = super().racecraft(view, st, ins, dt)
            self.mode = 'follow' if self.mode == 'overtake' else self.mode
            return 0.0, vl
        if self.variant == "b2_early":
            self.straight_len = 0.0                              # any straight bit counts as the place to attack
        return super().racecraft(view, st, ins, dt)

    def act(self, view):
        v = self.variant
        if v == "a4_nocomp":
            self.delay, self.obs_dt = 0.0, 0.0
        if v == "nop":
            st = view.get("state") or {}
            return None if st.get("match_over") or st.get("awaiting_review") else {"type": "none"}
        if v == "a4_hold3":
            self.n_obs += 1
            if (self.n_obs - 1) % 3:
                return None
        if v in ("a1_blur", "a1_coarse"):
            view = degrade(view, 2 if v == "a1_blur" else 4)
        if v in ("slow", "follow", "flat_out", "reference_truth", "narrow_truth"):
            view = dict(view, observation={})                   # no images needed
        out = super().act(view)
        if out and v.startswith("a3_"):
            sd = 0.01 if v == "a3_noise" else 0.03
            out["steer"] = round(float(np.clip(out["steer"] + self.rng.gauss(0, sd), -0.3, 0.3)), 6)
        if out and v == "reference_rep":
            out["steer"] = round(float(np.clip(out["steer"] + 1e-6, -0.3, 0.3)), 6)
        return out


def degrade(view, f):
    import base64
    import io

    from PIL import Image
    obs = dict(view.get("observation") or {})
    b64 = obs.get("image_png_b64")
    if not b64:
        return view
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    w, h = im.size
    im = im.resize((max(1, w // f), max(1, h // f)), Image.BOX).resize((w, h), Image.NEAREST)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    obs["image_png_b64"] = base64.b64encode(buf.getvalue()).decode()
    return dict(view, observation=obs)


def make_player(variant, spec, seat, seed, delay, opts):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    if variant == "random":
        p = bp.Random(spec, seat, seed); p.variant = variant
        return p
    return Variant(spec, seat, seed, variant)


def augment_view(view, m, seat, player):
    if getattr(player, "variant", None) in ("reference_truth", "narrow_truth"):
        player.m = m


def wants_images(player, m, seat):
    return getattr(player, "variant", None) not in NO_IMAGES


def summary(res, players):
    ff = res.get("final_fields") or {}
    res_units = ff.get("results") or []
    passing = any(r.get("kind") == "attempt" for r in res_units)
    cont = float(ff.get("continuous") or 0.0)
    if passing:
        won = bool(ff.get("passed"))
        return {"won": won, "point_share": cont, "scores": [int(won), len(res_units) - int(won)],
                "report": {"attempts passed": [int(won), len(res_units)],
                           "attempts lost by fault": [sum(1 for r in res_units if r.get("why") in (
                               "barrier", "contact: the attacker at fault", "3 track-limit calls")), len(res_units)]}}
    valid = sum(1 for r in res_units for x in r.get("laps") or [] if x.get("valid"))
    laps = sum(len(r.get("laps") or []) for r in res_units)
    return {"won": valid > 0, "point_share": cont, "scores": [valid, laps - valid],
            "report": {"valid laps": [valid, laps], "DNF runs": [sum(1 for r in res_units if r.get("dnf")), len(res_units)]}}
