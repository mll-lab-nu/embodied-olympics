"""basketball3x3's practice player (sport.toml [devworld.practice_player]; core/practice_player.py): a program of the
platform's in its own container, reached only through the practice service, playing the other team of a practice
world against it (devworld.py). Its files (this directory) are never in the simulator, the seat image or the practice
tree.

It is a separate, non-official tier (the owner's level rule of 2026-11-06: the official level 3 is never the
practice player's program): official level 3's players (levels.Level3: the walk-in shot, the pick-up, the press) with
the platform side's handicaps lifted, on a declared advantage. Its code is repackaged here so that no file has an
official file's content or imports an official module (framework/task/practice.py):
  reference_play.py  builtin_players.py, vendored (screen/pp_vendor.py; tests/test_practice.py keeps it in sync)
  levels.py          coach.py's players (OnTime, ShootNow, Level3), vendored the same way
  team.py            this file: PracticeTeam, three Players (levels.Level3 on this tier's perception, delay and cadence)
                     under the reference coach's act scheduler (reference_play.CoachReference, as coach.TeamQueue), one
                     act a call (the act names its robot), its robots walking on the robot library's FALCON in the
                     practice world (its seat is offered the walker, as the scripted team's)

Its three differences from the official L3 (the match's platform side), all in its favour:
  perception  mode "truth" (the default; declared: sport.toml [devworld.practice_player] truth_state): the ball's true
              position, which the practice world gives its seat only (referee.practice_truth), in place of the head
              camera's estimate (official L3 sees the ball through its cameras); mode "camera" (scene {"practice_player":
              "camera"}): its head cameras, as official L3
  delay       it decides for its act's effect step as the practice world times it (the spec's layer_delay_steps L,
              0 here: an act takes effect at once) where official L3 decides 3 steps ahead (coach.LEAD_STEPS, its
              reaction delay as the platform side)
  cadence     it is asked every world step (EVERY = 1 = sport.toml [devworld.practice_player] every, when nothing of
              its is in flight) where official L3 decides every 5 (coach.EVERY): each robot's next command goes out
              about five times sooner (low-20)
"""
from __future__ import annotations

import numpy as np

import levels as L
import reference_play as BP

MODES = ("truth", "camera")
DEFAULT_MODE = "truth"
EVERY = 1  # world steps between its calls (= sport.toml [devworld.practice_player] every; official L3: coach.EVERY 5)


def mode_of(spec) -> str:
    m = str(((spec.get("practice_player") or {}).get("mode")) or DEFAULT_MODE)
    return m if m in MODES else DEFAULT_MODE


def lead_of(spec) -> int:
    """The act's effect step after the state it answers, as the practice world times the practice player (steps)."""
    return int(((spec.get("action") or {}).get("layer_delay_steps")) or 0)


class Player(L.Level3):
    """One robot: official L3's player (levels.Level3) on this tier's perception (the ball's true position, or its head
    camera) and delay (lead_steps: its act's effect step after the state it answers)."""

    def __init__(self, spec, seat, seed=0, truth=True, lead_steps=0):
        super().__init__(spec, seat, seed)
        self.use_truth = bool(truth)
        self.lead_s = int(lead_steps) * self.dt  # (official L3: coach.LEAD_STEPS)

    def perceive(self, view, st, t):
        tr = ((view.get("state") or {}).get("referee") or {}).get("practice_truth") if self.use_truth else None
        if tr is None:
            return super().perceive(view, st, t)
        if st.get("has_ball"):
            return None
        self.note_ball(np.asarray(tr["ball"], float), t)
        return None


class PracticeTeam(BP.CoachReference):
    """The practice player's coach seat: three Players under the reference coach's act scheduler (one act a call),
    called every EVERY world steps (local_every_s: core/local.py's in-process cadence, as its practice world's)."""

    def __init__(self, spec, seat, seed=0):
        self.mode = mode_of(spec)
        lead = lead_of(spec)
        players = {n: Player({**spec, "your_robot": n}, f"{seat}{n}", seed, truth=self.mode == "truth", lead_steps=lead)
                   for n in (int(x) for x in spec["your_robots"])}
        super().__init__(spec, seat, seed, players=players)
        self.local_every_s = EVERY * self.dt
