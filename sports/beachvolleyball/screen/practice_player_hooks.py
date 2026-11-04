"""The practice partner's strength check (sport.toml [devworld.practice_player] strength): tools/screen/play.py with
these hooks, at the low level (open robot control), observing every 10 steps (play.py --every 10, as
[devworld.practice_player] every).

  practice_player the practice player's default mode (practice_player/strong.py, C3.2): its side's truth added to its
                  view (the plugin's practice_truth_of, as the practice world's pp_truth gives it), no camera images
  camera_partner  its weaker mode (practice_player/partner.py: camera images only)
  open_reference  the camera-only reference of the low tasks (builtin_players.OpenReference: the reference's decisions
                  as raw commands, its hits by the toolkit-only reference skill)
  --opt seat_every=10 with --every 1: the camera variants observe every 10 steps, the default practice player every step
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
import strong  # noqa: E402

FORMAT = "single"
ACTION_LEVEL = "low"


class Paced:
    """A camera player that observes every `every` steps of a run at --every 1 (--opt seat_every=N: the default practice
    player acts every step, as [devworld.practice_player] every = 1, the seat at its own cadence)."""

    def __init__(self, player, every: int):
        self.player, self.every, self.due = player, every, True

    def act(self, view):
        return self.player.act(view) if self.due else None

    def __getattr__(self, name):
        return getattr(self.player, name)


def make_player(variant, spec, seat, seed, delay, opts):
    if variant == "practice_player":
        return strong.Strong(spec, seat, seed)
    if variant == "camera_partner":
        p = partner.Partner(spec, seat, seed, lead=delay)
    elif variant == "open_reference":
        p = bp.OpenReference(spec, seat, seed)
    else:
        p = ref_hooks.make_player(variant, spec, seat, seed, delay, opts)
    return Paced(p, int(opts["seat_every"])) if opts.get("seat_every") else p


def wants_images(player, m, seat):
    if isinstance(player, Paced):
        player.due = m.k % player.every == 0
        return player.due
    return not isinstance(player, strong.Strong)


def augment_view(view, m, seat, player):
    """The default practice player reads its side's truth (declared truth_state), on each of its robots' states."""
    if isinstance(player, strong.Strong) and "robots" in view["state"]:
        mod = sys.modules.get(type(m).__module__)          # (the sport's plugin, as loaded: by name, else by the
        g = vars(mod) if mod is not None else next(           # globals of the match class's own functions)
            f.__globals__ for f in vars(type(m)).values() if hasattr(f, "__globals__"))
        t = g["practice_truth_of"](m, seat)
        for r in view["state"]["robots"].values():
            r["practice_truth"] = t


def summary(res, players):
    return {s: (getattr(p, "log", None) or [])[-60:] for s, p in players.items() if hasattr(p, "log")}
