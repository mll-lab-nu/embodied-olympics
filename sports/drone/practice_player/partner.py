"""Drone racing's practice player, a black box (decided 10-21; sport.toml [devworld.practice_player]): a pilot of the
platform's in its own container next to a seat's practice service (core/practice_player.py serves it), flying the other
drone of a practice world (opponent "practice_player") through the player's interface: its drone's observation (the
telemetry + the FPV PNG; declared, sport.toml [devworld.practice_player] truth_state: its telemetry carries the true
position, velocity and attitude and the per-gate calls, the course only from its camera) and /spec, acts at the high
action level (fly). Declared non-official: none of the official opponent's levels (opponent_pilot.py, rl_pilot.py) and
it imports none of the sport's modules.

    Partner(spec, seat, seed=0).act(view) -> a fly body or None     (core/local.py's player interface)

Two modes (PRACTICEMAX, Chi 11-02: the practice player as strong as we can make it, the other kept selectable):

  strong    (default) the strongest pilot we have at this interface: the camera reference's pilot on the true state
            (pilot.py; the revision-13 truth-fed reference: course mapped from the FPV image, the racing line at up
            to the fly limit of 25 m/s, its traffic rules in shared airspace)
  fair      the same pilot on the player's own telemetry (no true state: IMU + attitude estimate, its own estimator;
            the camera + IMU reference of drone-race-15, as the match's L1 / L2 fly): /new scene {"practice_player": "fair"}
  moderate  the moderate partner up to PRACTICEMAX (moderate.py: at most 6 m/s, about level 1): /new scene
            {"practice_player": "moderate"} (the spec's practice_player.mode)
"""
from __future__ import annotations

import moderate
import pilot

MODES = ("strong", "fair", "moderate")


def mode_of(spec) -> str:
    m = str(((spec.get("practice_player") or {}).get("mode")) or "strong")
    return m if m in MODES else "strong"


class Partner:
    """The practice player of the mode its spec names (default strong)."""

    def __init__(self, spec, seat, seed=0):
        self.mode = mode_of(spec)
        self.p = moderate.Partner(spec, seat, seed) if self.mode == "moderate" else pilot.Reference(spec, seat, seed)
        if self.mode != "moderate":
            self.p.duel = False               # full pace every heat (the reference varies its pace between two copies)

    def act(self, view):
        return self.p.act(view)

    def review(self, reply):
        return f"practice player ({self.mode})", "same policy"
