"""The practice partner's strength check (sport.toml [devworld.practice_player] strength): tools/screen/play.py with
these hooks, at the low level (open robot control), observing every 10 steps (play.py --every 10, as
[devworld.practice_player] every).

  practice_player the practice partner (practice_player/partner.py), the black-box practice player
  open_reference  the camera-only reference of the low tasks (builtin_players.OpenReference: the reference's decisions
                  as raw commands, its hits by the toolkit-only reference skill)
  (other variants: screen/hooks.py's)

    format single, --level 1 / 2:   practice_player on side A against the scripted pair (vs L1 / L2)
    format duel:                    --variant open_reference --opp-variant practice_player (the reference on A, the
                                    partner on B), --first A / B alternating
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "practice_player"))
sys.path.insert(0, str(HERE))

import builtin_players as bp  # noqa: E402
import hooks as ref_hooks  # noqa: E402  (screen/hooks.py: the other variants)
import partner  # noqa: E402

FORMAT = "single"
ACTION_LEVEL = "low"


def make_player(variant, spec, seat, seed, delay, opts):
    if variant == "practice_player":
        return partner.Partner(spec, seat, seed, lead=delay)
    if variant == "open_reference":
        return bp.OpenReference(spec, seat, seed)
    return ref_hooks.make_player(variant, spec, seat, seed, delay, opts)


def wants_images(player, m, seat):
    return True


def summary(res, players):
    return {s: getattr(p, "log", [])[-60:] for s, p in players.items() if hasattr(p, "log")}
