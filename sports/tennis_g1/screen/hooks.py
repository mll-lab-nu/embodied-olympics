"""tennis_g1's screening hooks (tools/screen/README.md; used by the stage 5 reference hook, screen/reference.py).

    make_player    variant "reference": the sport's [players] reference_class (builtin_players.TrainedReference, the
                   L3 program on the seat's interface), as tools/screen/reference_hook.py's built-in hooks
    patch_match    the seat's camera frames as the match service delivers them: the newest snapshot at least
                   [observation] latency_steps (6) old, then the history back from it (referee.VIEW_BACK); and, for
                   screening a level candidate only, $TENNIS_G1_SCREEN_LEVEL (JSON: rally, ball, aim_corner_p,
                   ball_noise_m) set on the platform side's level configuration before it starts (never in a task:
                   screen/ is not part of a task's simulator)

Why (tennis_g1-8, lever 0 of the 11-03 recalibration): in process (tools/screen/play.py through core/local.py Views)
a seat's observe drew the newest snapshot of the step itself, 0 steps old, while the service delivers each frame
latency_steps after it was taken (the Host holds it; sport.toml [observation] latency_steps) and the platform's levels
read the frames 6 steps old (sim/platform_side.py). The reference program then played on information it never has in
a real match, and its drop serve came out slower and shorter than the same networks' (stage 5, 20 seeds: 9.26 m/s
against the levels' 9.77; bounce 0.4-0.55 m shorter), which the levels returned more often. With this patch the
in-process reference sees the frames a real match gives it (its serve as in real time and as screen/duel.py's).
The platform's levels are untouched (they select their own frames from the history)."""
from __future__ import annotations

import os
import types

SRV = "/srv"


def _decl() -> dict:
    import tomllib
    for p in (os.path.join(SRV, "sport", "sport.toml"), os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "sport.toml")):
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                return tomllib.load(fh)
    raise FileNotFoundError("sport.toml")


def make_player(variant, spec, seat, seed, delay, opts):
    if variant != "reference":
        raise ValueError(f"tennis_g1's screening hooks have one variant, 'reference' (not {variant!r})")
    import importlib
    ref = (_decl().get("players") or {}).get("reference_class", "builtin_players:TrainedReference")
    mod, cls = ref.split(":")
    return getattr(importlib.import_module(mod), cls)(spec, seat, seed)


def delivered(hist, k: int, latency: int) -> list:
    """The snapshots a seat's observe at step k may show: those taken at least `latency` steps before k (the oldest one
    while none is that old yet, as at a point's first steps)."""
    out = [h for h in hist if int(h["k"]) <= int(k) - int(latency)]
    return out or list(hist)[:1]


SCREEN_KEYS = ("rally", "ball", "aim_corner_p", "ball_noise_m")   # a candidate's level settings (no timing lever)


def patch_match(m, variant, opts):
    cand = os.environ.get("TENNIS_G1_SCREEN_LEVEL")
    if cand and getattr(m, "platform", None) is not None:
        import json
        c = json.loads(cand)
        bad = sorted(set(c) - set(SCREEN_KEYS))
        if bad:
            raise ValueError(f"TENNIS_G1_SCREEN_LEVEL: unknown keys {bad} (allowed: {SCREEN_KEYS})")
        m.platform.cfg.update(c)
    latency = int((_decl().get("observation") or {}).get("latency_steps") or 0)
    if latency <= 0 or not hasattr(m, "camera_job"):
        return
    orig = m.camera_job

    def camera_job(self, seat):
        g = self.g
        if (len(g.points) > self.reviewed and not g.done) or not g.hist:   # a review shows the point's own history
            return orig(seat)
        keep = g.hist
        try:
            g.hist = delivered(keep, g.k, latency)
            return orig(seat)
        finally:
            g.hist = keep
    m.camera_job = types.MethodType(camera_job, m)
