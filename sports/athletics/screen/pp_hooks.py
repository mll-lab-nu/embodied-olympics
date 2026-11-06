"""athletics' strength hooks of the practice player (sport.toml [devworld.practice_player] strength): its program
(practice_player/runner.py Runner) in a match world, handed its declared truth (robot.practice_truth, as the practice
world gives its robot: plugin.practice_truth) by augment_view, next to the Reference variants of hooks.py for the same
seeds. tools/screen/batch.py copies practice_player/ next to these hooks (code/practice_player).

    python3 tools/screen/batch.py athletics --hooks pp_hooks.py --format 100m --action-level low --every 1 \
        --variants practice_player,reference --seeds 1-10 --data DIR
    (--format 110mh: the hurdles; --format 100m --action-level high: the Athlete task's 100 m)

Variants: practice_player (the practice player), reference (builtin_players.Reference unchanged: the camera; over
HTTP it runs its own loop, here hooks.py's in-process timing), reference_truth (hooks.py's truth twin),
stand. Format duel (--format 100m-duel / 110mh-duel, --opp-variant): the two in the next lanes."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "practice_player"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import hooks as H  # noqa: E402
import runner  # noqa: E402

FORMAT = "100m"
ACTION_LEVEL = "low"
EVERY = 2                                     # the Reference variants' plan interval (hooks_110mh.py --every 2); the practice
                                              # player observes every step (its `every` = 1) and plans every 20 ms
LEVELS = [None]
PP = "practice_player"
VARIANTS = [PP, H.REFERENCE, H.REFERENCE_TRUTH, "stand"]
summary = H.summary
PASS_M = 0.45


def truth(m, seat) -> dict:
    """plugin.practice_truth (the practice world's declared truth of the practice player's robot), from the match."""
    w = m.w
    r = w.runner(m.cfg.side_of(seat))
    x, y = float(w.d.qpos[r.rq]), float(w.d.qpos[r.rq + 1])
    nxt = None
    for i, h in enumerate(w.hurdles[r.lane]):
        if h["x"] - x > -PASS_M and i not in r.st["knocked"] and abs(float(w.d.qpos[h["q"]])) < 0.3:
            nxt = round(h["x"] - x, 4)
            break
    return {"x_m": round(x, 4), "lane_offset_m": round(y - r.y0, 4), "next_hurdle_m": nxt}


def make_player(variant, spec, seat, seed, delay, opts):
    if variant == PP:
        p = runner.Runner(spec, seat, seed)
        p.variant = PP
        if (opts or {}).get("vx"):               # --opt vx=V: another forward command (the speed sweep)
            p.vx = float(opts["vx"])
        return p
    p = H.make_player(variant, spec, seat, seed, delay, opts)
    if not p.__class__.__name__ == "Stand":
        p.act_every = EVERY
    return p


def augment_view(view, m, seat, player):
    if getattr(player, "variant", None) == PP:
        rob = view["state"].setdefault("robot", {})
        rob["practice_truth"] = truth(m, seat)
    else:
        H.augment_view(view, m, seat, player)


def wants_images(player, m, seat):
    v = getattr(player, "variant", None)
    if v in (PP, H.REFERENCE_TRUTH, "stand"):
        return False
    player.n_img = getattr(player, "n_img", 0) + 1
    return (player.n_img - 1) % 3 == 0       # the camera on every third plan (builtin_players.IMAGE_EVERY)
