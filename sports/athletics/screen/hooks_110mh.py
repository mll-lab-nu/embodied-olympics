"""athletics' step-4 screening hooks for the 110 m hurdles at the low level (Agent as Robotics Engineer): the built-in
Reference driving our hurdle skill (lowlevel/reference_110mh) at 2.5 m/s with the camera hurdle estimate
(builtin_players.HurdleSight), and its truth twin (true lane offset and true distance to the next standing hurdle).
Play with tools/screen/play.py --every 2: one plan per 20 ms of game time, each from the state of the step before its
effect (D = 0), as the service gives the task's oracle (the HTTP loop of builtin_players.Reference.race_live); the head
camera on every third plan (IMAGE_EVERY), as over HTTP. The classes and summary() are hooks.py's."""
from __future__ import annotations

import builtin_players as bp
from hooks import (COARSE, REFERENCE, REFERENCE_TRUTH, Variant, augment_view, make_player as _make,  # noqa: F401
                   summary)

FORMAT = "110mh"
ACTION_LEVEL = "low"
EVERY = 2                                     # control steps between plans (play.py --every; bp.SKILL_EVERY)
LEVELS = [None]
REPLICAS = []
BASELINES = ["stand"]
NECESSITY = ["stand"]
SENSITIVITY = {"A1": ["a1_coarse4", "a1_coarse16"]}
CONTROLS = ["slow", "flat_skill"]             # the release card's E2 controls: the gait at 2.0 m/s; the 100 m skill
                                              # (lowlevel/reference: no hurdle input) over the hurdles at the same speed
VARIANTS = [REFERENCE, REFERENCE_TRUTH, "stand"] + CONTROLS + [v for vs in SENSITIVITY.values() for v in vs]
NO_IMAGES = {REFERENCE_TRUTH, "stand"}


def make_player(variant, spec, seat, seed, delay, opts):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    p = _make("reference" if variant == "flat_skill" else variant, spec, seat, seed, delay, opts)
    if variant == "flat_skill":                   # no hurdle skill and no hurdle sighting; the hurdles' speed kept
        p.variant, p.hurdles, p.skill_name = variant, False, "reference"
    p.act_every = EVERY
    return p


def wants_images(player, m, seat):
    if getattr(player, "variant", None) in NO_IMAGES:
        return False
    player.n_img = getattr(player, "n_img", 0) + 1
    return (player.n_img - 1) % bp.IMAGE_EVERY == 0
