"""Beach volleyball's hooks for tools/screen (step 4: reference, skill necessity, simple baselines, capability
sensitivity). Truth variants ("_truth", the replicas, the impairments) are the same players seeing the true ball and
wind (fast.truth; nothing they do changes); they read the match through patch_match. DELAY 0: the matches of
docs/screening/beachvolleyball.md ran so (A4's own variants delay their acts, sensitivity.Late)."""
from __future__ import annotations

import baselines as B
import builtin_players as bp
import fast
import sensitivity as SE

FORMAT = "single"
ACTION_LEVEL = "high"
DELAY = 0
LEVELS = [2, 3]                         # the official levels (sport.toml [official]; L1 is a warm-up)
REFERENCE = "reference_truth"           # the replicas and the impairments see the truth: they pair with it (the camera
REFERENCE_TRUTH = "reference_truth"     # reference, variant "reference", is the [reference] check's: tools/check stage 5)
REPLICAS = ["rep1", "rep2"]
BASELINES = ["fixed", "random", "reflect", "middle"]
TRUTH_OF = {"fixed": "fixed_truth", "random": "random_truth", "reflect": "reflect_truth", "middle": "middle_truth"}
NECESSITY = ["nohit"]
SENSITIVITY = {"A1": ["a1_weak", "a1_strong"], "A2": ["a2_weak", "a2_strong"], "A4": ["a4_weak", "a4_strong"],
               "B2": ["b2_weak", "b2_strong"]}

_M: dict = {}


class NoHit(bp.Reference):
    """Skill necessity: the reference player without its core skill (moves and tosses, never a hit)."""

    def send(self, st, e, cmd):
        return "no hits" if cmd["type"] == "hit" else super().send(st, e, cmd)


# variant -> (class, sensitivity's strength F, sees the truth)
VARIANTS = {"reference": (bp.Reference, None, False), "reference_truth": (bp.Reference, None, True),
            "rep1": (SE.Replica, 1.0, True), "rep2": (SE.Replica, 2.0, True),
            "a1_weak": (SE.Seeing, 0.05, True), "a1_strong": (SE.Seeing, 0.15, True),
            "a2_weak": (SE.Drag, 0.5, True), "a2_strong": (SE.Drag, 0.0, True),
            "a4_control": (SE.Late, 1.0, True), "a4_weak": (SE.Late, 0.5, True), "a4_strong": (SE.Late, 0.0, True),
            "b2_weak": (SE.Aim, 0.5, True), "b2_strong": (SE.Aim, 1.0, True),
            "nohit": (NoHit, None, True),
            **{b: (B.PLAYERS[b], None, False) for b in BASELINES},
            **{b + "_truth": (B.PLAYERS[b], None, True) for b in BASELINES}}


def prepare(variant, opts):
    f = VARIANTS[variant][1]
    if f is not None:
        SE.F = f


def patch_match(m, variant, opts):
    _M["m"] = m


def make_player(variant, spec, seat, seed, delay, opts):
    cls, _, truth = VARIANTS[variant]
    if cls is B.Random:
        out = B.Random(spec, seat, seed, serve=fast.truth(B.Fixed) if truth else B.Fixed)
        out.server.world = lambda: _M["m"].W
        return out
    out = (fast.truth(cls) if truth else cls)(spec, seat, seed)
    out.world = lambda: _M["m"].W
    return out


def wants_images(player, m, seat):
    """A truth player looks at no image (speed only)."""
    return not type(getattr(player, "server", player)).__name__.startswith("Truth")


def summary(result, players):
    """The match's result for the gates; necessity_share: the share of the points the program earned itself, without
    the scripted pair's double faults (its second service failed too: a point given away), for the skill-necessity
    gate (tools/screen/gates.py)."""
    m = _M["m"]
    mine = [p for p in m.points if p["winner"] == "A"]
    given = sum(1 for p in mine if p["service_fault"])
    return {"won": result["winner"] == "A", "point_share": round(m.continuous_score()["A"], 4),
            "necessity_share": round((len(mine) - given) / max(1, len(m.points)), 4),
            "points_from_opponent_service_faults": given}
