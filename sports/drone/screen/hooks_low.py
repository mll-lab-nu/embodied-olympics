"""Drone: the screening hooks of the low level under open robot control (sport.toml [modes.low] official = "open",
the user's decision of 2026-10-18). Not part of the simulator. The player's own program sends the flight
controller's acro commands; every variant below is a high-level strategy of hooks.py / hooks_match.py lowered to acro
commands IN THE PLAYER'S PROCESS by a velocity skill called as a library (builtin_players.Lowering), one acro command
at every decision point (every D = 3 control steps, the declared reaction delay). Formats: racing (default; one seat,
levels 1-3), match (`--format match`: A against the scripted pilot, levels 1-3), duel and race (every seat the same
variant: playability).

  reference        builtin_players.OpenReference: the camera reference's decisions lowered by our reference skill
                   (lowlevel/reference/fly.py) - the low tasks' oracle
  reference_truth  the same with the true course (calibration)
  ctrl             reference_truth with every number of its fly decision rounded to 3 decimals (the noise floor)

simple baselines (they must lose the majority at every level)
  idle             never acts: the start's hover throttle with the sticks centred (no velocity loop)
  random           random valid acro commands (builtin_players.Random at the low level)
  boundary         the truth reference's decisions lowered by the boundary skill (lowlevel/boundary/fly.py: the
                   toolkit's hover throttle, sticks centred; the strategy without a flight controller of its own)
  beeline_truth    straight at the next gate's centre at 5 m/s (true course), lowered by our reference skill
  rush_truth       the same at 25 m/s

latency (the on-board path, for comparison; not a gate)
  onboard, onboard_truth  the reference's fly decisions sent as fly actions to OUR reference skill run as the
                   on-board controller (the skill container's in-loop layer: its step() every 2 control steps, no
                   network round trip); the job sets RCB_SKILL_INLOOP_A to a copy of lowlevel/reference
"""
from __future__ import annotations

import importlib.util
import os
import sys

import builtin_players as bp

FORMAT = "racing"
ACTION_LEVEL = "low"
LEVELS = [1, 2, 3]
REFERENCE = "reference"
REPLICAS = ["ctrl"]
BASELINES = ["idle", "random", "boundary", "beeline_truth", "rush_truth"]
NECESSITY: list = []
SENSITIVITY: dict = {}
TRUTH = ["reference_truth", "beeline_truth", "rush_truth", "boundary"]
REFERENCE_TRUTH = "reference_truth"
VARIANTS = [REFERENCE] + REPLICAS + BASELINES + ["reference_truth"]
BOUNDARY = os.path.join(bp.HERE, "lowlevel", "boundary", "fly.py")


def _base():
    """hooks_match.py next to this file (it covers hooks.py's variants too), loaded by its path."""
    if "drone_hooks_match" not in sys.modules:
        sp = importlib.util.spec_from_file_location("drone_hooks_match",
                                                    os.path.join(os.path.dirname(__file__), "hooks_match.py"))
        mod = importlib.util.module_from_spec(sp)
        sys.modules["drone_hooks_match"] = mod
        sp.loader.exec_module(mod)
    return sys.modules["drone_hooks_match"]


class Lowered:
    """A high-level strategy p (its acts are fly) lowered to acro commands in the player's process."""

    def __init__(self, p, spec, skill=None):
        self.p, self.low = p, bp.Lowering(spec, skill)

    def act(self, view):
        st = view["state"]
        if not bp.flying(st):
            return None
        return self.low.command(st, self.p.act(view))

    def review(self, reply):
        return getattr(self.p, "review", lambda r: ("unit over", "same policy"))(reply)


class Idle:
    def __init__(self, *a, **k):
        pass

    def act(self, view):
        return None


def make_player(variant, spec, seat, seed, delay, opts):
    p = _make(variant, spec, seat, seed, delay, opts)
    low = getattr(p, "low", None)
    if isinstance(low, bp.Lowering) and (opts or {}).get("predict") == "0":
        low.PREDICT = False                       # experiment: no roll-out over the reaction delay
    if isinstance(p, bp.OpenReference) and (opts or {}).get("persist") == "0":
        p.PERSIST = False                         # experiment: keep clear at the first sighting (as Reference)
    if int((opts or {}).get("every", 1)) > 1:     # experiment: a slower loop (the live client's cadence)
        return Every(p, int(opts["every"]))
    return p


class Every:
    """Latency experiment: the player acts at every n-th decision point only (an act every n x D control steps, as a
    slower program over the network); its acro command holds in between (Lowering.DURATION)."""

    def __init__(self, p, n):
        self.p, self.n, self.i = p, n, -1

    def act(self, view):
        self.i += 1
        return self.p.act(view) if self.i % self.n == 0 else None

    def review(self, reply):
        return getattr(self.p, "review", lambda r: ("unit over", "same policy"))(reply)


def _make(variant, spec, seat, seed, delay, opts):
    B = _base()
    level = int(spec["configuration"].get("level") or 2)
    if variant == "reference":
        return bp.OpenReference(spec, seat, seed)
    if variant == "reference_truth":
        return bp.OpenReference(spec, seat, seed, truth=B.truth_fn(seed, level))
    if variant == "onboard":
        return bp.Reference(spec, seat, seed)
    if variant == "onboard_truth":
        return bp.Reference(spec, seat, seed, truth=B.truth_fn(seed, level))
    if variant == "idle":
        return Idle()
    if variant == "random":
        return bp.Random(spec, seat, seed)
    if variant == "boundary":
        return Lowered(bp.Reference(spec, seat, seed, truth=B.truth_fn(seed, level)), spec, BOUNDARY)
    return Lowered(B.make_player(variant, spec, seat, seed, delay, opts), spec)


def wants_images(player, m, seat):
    while isinstance(player, (Lowered, Every)):
        player = player.p
    return _base().wants_images(player, m, seat)


def augment_view(view, m, seat, player):
    return _base().augment_view(view, m, seat, getattr(player, "p", player))


def summary(result, players):
    fmt = result.get("format")
    if fmt == "match":
        return _base().summary(result, players)
    if fmt == "racing":
        return _base()._hooks().summary(result, players)
    ev = (result.get("final_fields") or {}).get("event") or {}
    heats = [h for h in ev.get("heats") or [] if h.get("end") != "restart"]
    fin = {s: sum(1 for h in heats if (h.get("results") or {}).get(s, {}).get("finished")) for s in players}
    return {"won": result.get("winner") == "A", "point_share": 0.0,
            "report": {f"{s} heats finished": [fin[s], len(heats)] for s in players}}
