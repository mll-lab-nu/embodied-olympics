"""soccer_hsl's black-box practice player (sport.toml [devworld.practice_player]): the practice team a seat may play
against in a practice world (opponent "practice_player"), a program of the platform's in its own container
(core/practice_player.py, core/practice_player_server.py), at the high action level (walk / stand / kick per robot; one
act per call, every [devworld.practice_player] every control steps). Declared non-official: it is none of the scripted
levels L1-L4 (coach.py) and imports none of the sport's files.

    Practice(spec, seat, seed).act(view) -> {"type": ..., "entity": "N", ...} | None

Seven modes (PRACTICEMAX, Chi 11-02: the practice player as strong as we can make it, the others kept selectable;
PPTRAIN 11-02, soccer-rc-15: mode tactic, learned in the official world; PPTRAIN-HSL2 11-02, soccer-rc-16: tactic2,
from the continual league search, is the default):

  tactic4 (default) tactic3's plan with line B's champion of the same search (tactic4.json; PPTRAIN-HSL3 11-04, soccer-rc-23:
          shielding, passing, defending goal-side, stepping back in contact) on tactic3's gait
  tactic3 tactic's plan with the next champion of the same continual league search (tactic3.json; PPTRAIN-HSL3
          11-03, soccer-rc-17) on its own practice-world gait (rl/scripted/<body>/loco_nat_pp3.npz; review doc pptrainhsl2)
  tactic2 tactic's plan with the league search's parameters (tactic2.json: also team-mate spacing, calm
          walking after a get-up, no charging into opponents, the kick line-up tolerances) on its own push-robust
          practice-world gait (rl/scripted/<body>/loco_nat_pp2.npz: the nat gait's trainer, warm-started from it,
          trained against shoves; review doc pptrainhsl2)
  tactic  the strong plan below with team play (carrying the ball, chasing where the ball will be, the
          goalkeeper's rush) and its decision parameters learned by search over official-world matches (tactic.py,
          tactic.json; review doc pptrainsoccerhsl), on the declared true state and the nat gait
  strong  the strongest program we have at this interface: the truth reference's plan (ref_plan.py: every
          field robot goes for the ball with the in-walk kick, the goalkeeper on its line between the ball and the goal,
          the kick-off / penalty / shoot-out roles from the referee) on the true state its seat gets in a practice
          world (declared, sport.toml [devworld.practice_player] truth_state: the referee's `practice_truth`, the
          ball and every robot in its team's frame, no latency); the practice world walks its robots on the scripted
          levels' gait (soccer-rc-14). Without that field (a view with no true state) it
          perceives with the camera reference's detector instead.
  loco    the same plan with its robots on the skill layer's Loco gait (the Athlete track's walking skill; about the truth
          reference): /new scene {"practice_player": "loco"} (the practice world gives the gait; the program is the same)
  camera  the camera-only practice team up to PRACTICEMAX (camera_team.py, about level 1): /new scene
          {"practice_player": "camera"} (the spec's practice_player.mode).
Deterministic: no randomness.
"""
from __future__ import annotations

import numpy as np

import camera_team
import ref_plan as RP
import tactic as TP

MODES = ("tactic4", "tactic3", "tactic2", "tactic", "strong", "loco", "camera")
DEFAULT_MODE = "tactic4"                      # PPTRAIN-HSL3 11-04 (soccer-rc-23); tactic3 (-20); PPTRAIN-HSL3 11-03 (soccer-rc-17); tactic2 (-16), tactic (-15), strong stay selectable


class Strong(RP.CamCoach):
    """The truth reference's plan (CamCoach's decide) on the declared true state."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.head_on = False                      # the true state needs no look commands
        self.stats = {"acts": 0, "kicks": 0, "truth": 0, "camera": 0}

    def perceive(self, obs, now, lock=None):
        tr = (now.get("referee") or {}).get("practice_truth")
        if tr is None:                            # no declared true state: the camera reference's perception
            self.stats["camera"] += 1
            return super().perceive(obs, now, lock)
        self.stats["truth"] += 1
        t = float(now.get("t_sim", 0.0))
        self.ball = (np.array(tr["ball"][:2], float), t)
        self.ball_v = np.array(tr["ball_v"][:2], float)
        self.opps = [(np.array([o["x"], o["y"]], float), t) for k, o in sorted(tr["robots"].items())
                     if k.startswith("them") and not o.get("bench")]
        return None

    def act(self, view):
        body = super().act(view)
        if body is not None:
            self.stats["acts"] += 1
            self.stats["kicks"] += int(body.get("type") == "kick")
        return body


class Tactic(TP.TacticMixin, Strong):
    """Mode tactic (PPTRAIN 11-02): the strong plan with team play and learned decision parameters (tactic.py,
    tactic.json) on the declared true state."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.P = TP.load_params()


class Tactic2(Tactic):
    """Mode tactic2 (PPTRAIN-HSL2 11-02): tactic's plan with the parameters of the continual league search
    (tactic2.json: team-mate spacing, calm after a get-up, kick alignment, ...), on its own push-robust gait in the
    practice world (rl/scripted/<body>/loco_nat_pp2.npz, plugin.PRACTICE_GAIT; the world gives the gait)."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.P = TP.load_params("tactic2.json")


class Tactic3(Tactic):
    """Mode tactic3 (PPTRAIN-HSL3 11-03): tactic's plan with the parameters of the continual league search's next
    champion (tactic3.json), on its own practice-world gait (rl/scripted/<body>/loco_nat_pp3.npz, plugin.PRACTICE_GAIT)."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.P = TP.load_params("tactic3.json")


class Tactic4(Tactic):
    """Mode tactic4 (PPTRAIN-HSL3 11-04): tactic's plan with line B's champion of the continual league search
    (tactic4.json: also ball shielding, passes to a free team-mate, the second robot goal-side when an opponent has the
    ball first, stepping back in contact, keeping off the own goal frame), on tactic3's practice-world gait
    (rl/scripted/<body>/loco_nat_pp3.npz, plugin.PRACTICE_GAIT)."""

    def __init__(self, spec, seat, seed=0):
        super().__init__(spec, seat, seed)
        self.P = TP.load_params("tactic4.json")


def mode_of(spec) -> str:
    m = str(((spec.get("practice_player") or {}).get("mode")) or DEFAULT_MODE)
    return m if m in MODES else DEFAULT_MODE


class Practice:
    """The practice player of the mode its spec names (default tactic)."""

    def __init__(self, spec, seat, seed=0):
        self.mode = mode_of(spec)
        self.p = {"camera": camera_team.Practice, "tactic": Tactic, "tactic2": Tactic2, "tactic3": Tactic3, "tactic4": Tactic4}.get(self.mode, Strong)(spec, seat, seed)

    @property
    def stats(self):
        return getattr(self.p, "stats", None)

    @property
    def ball(self):
        return getattr(self.p, "ball", None)

    def act(self, view):
        return self.p.act(view)

    def review(self, reply):
        return f"practice player ({self.mode})", "same plan"
