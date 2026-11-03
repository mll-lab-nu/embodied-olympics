"""The practice player's strength check (sport.toml [devworld.practice_player] strength): tools/screen/play.py with these hooks,
high level (the practice player's own level).

  pp_strong       the practice player, mode strong (practice_player/partner.py: the reference's pilot on the true state)
  pp_moderate     the practice player, mode moderate (practice_player/moderate.py: the partner up to PRACTICEMAX)
  practice_player = pp_strong
  tref            the camera reference on the true state (the truth-fed reference: the same pilot as pp_strong, but
                  with the reference's duel pace variation)
  reference       the camera-only reference unchanged (camera + IMU, its own estimate; screen/hooks.py)
  hover           never acts (a simple baseline)

The practice player's drone reads the true state in a practice world (declared truth_state); here the seats named by
--opt truth=A,B get it (patch_match: their observation is plugin _observe(truth=True)).

    format racing (default), --level 1-3:    a pilot alone (rounds finished, times)
    format match, --level 1-3:               a pilot against the official opponent (L1 / L2 scripted, L3 the RL pilot)
    format duel:                             --variant reference --opp-variant pp_strong --opt truth=B
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "practice_player"))
sys.path.insert(0, str(HERE))

import partner  # noqa: E402

FORMAT = "racing"
ACTION_LEVEL = "high"
LEVELS = [1, 2, 3]


def _base():
    """hooks_match.py next to this file (the reference, the match summary), loaded by its path."""
    if "drone_hooks_match" not in sys.modules:
        sp = importlib.util.spec_from_file_location("drone_hooks_match", os.path.join(HERE, "hooks_match.py"))
        mod = importlib.util.module_from_spec(sp)
        sys.modules["drone_hooks_match"] = mod
        sp.loader.exec_module(mod)
    return sys.modules["drone_hooks_match"]


class Paced:
    """The partner as the practice service runs it: it observes every EVERY control steps (sport.toml [devworld.practice_player]
    every) when nothing of it is in flight; play.py offers a decision at its own period, so it skips the ones in between."""

    EVERY = 10

    def __init__(self, p):
        self.p, self.last = p, None

    def act(self, view):
        k = int((view.get("state") or {}).get("step") or 0)
        if self.last is not None and k - self.last < self.EVERY:
            return None
        self.last = k
        return self.p.act(view)

    def review(self, reply):
        return ("unit over", "same policy")


class Hover:
    def __init__(self, *a, **k):
        pass

    def act(self, view):
        return None


def patch_match(m, variant, opts):
    """The seats in --opt truth=... read the true state (as the practice player's seat of a practice world)."""
    seats = {x for x in str((opts or {}).get("truth") or "").split(",") if x}
    if seats:
        plain = m.observe
        m.observe = lambda seat, query=None: m._observe(seat, truth=True) if seat in seats else plain(seat, query)


def make_player(variant, spec, seat, seed, delay, opts):
    if variant in ("practice_player", "pp_strong", "pp_moderate"):
        spec = dict(spec, practice_player={"mode": "moderate" if variant == "pp_moderate" else "strong"})
        return Paced(partner.Partner(spec, seat, seed))
    if variant == "tref":
        variant = "reference"
    if variant == "hover":
        return Hover()
    return _base().make_player(variant, spec, seat, seed, delay, opts)


def wants_images(player, m, seat):
    if isinstance(player, Paced):                  # an image only for the decisions it takes
        return player.last is None or m.k - player.last >= player.EVERY
    if isinstance(player, Hover):
        return False
    return _base().wants_images(player, m, seat)


def summary(result, players):
    fmt = result.get("format")
    if fmt == "match":
        return _base().summary(result, players)
    ev = (result.get("final_fields") or {}).get("event") or {}
    if fmt == "racing":
        rounds = ev.get("rounds") or ev.get("heats") or []
        return {"won": float((result.get("scores") or {}).get("A") or 0) >= 1, "point_share": 0.0,
                "report": {"final": result.get("final_fields", {}).get("standing")}}
    heats = [h for h in ev.get("heats") or [] if h.get("end") != "restart"]
    fin = {s: sum(1 for h in heats if (h.get("results") or {}).get(s, {}).get("finished")) for s in players}
    gates = {s: [(h.get("results") or {}).get(s, {}).get("gates_passed") for h in heats] for s in players}
    return {"won": result.get("winner") == "A", "point_share": 0.0,
            "report": {"heats finished": fin, "gates": gates, "winner": result.get("winner")}}
