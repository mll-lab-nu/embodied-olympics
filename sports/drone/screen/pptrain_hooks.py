"""PPTRAIN (11-02): the strength check of the practice racer (practice_player/racer.py, sport.toml
[devworld.practice_player], the default practice player since drone-race-21) with tools/screen/play.py, at the LOW level (acro), `--every 1`:
every pilot paces itself as it is paced in its own world.

  racer            the practice racer (weights practice_player/racer_v1.npz, or --opt racer_A=/path.npz /
                   racer_B=... per seat): one decision every 3 control steps, at once (L = 0); its seat reads the
                   true state and `truth_world` (the true course + the other drone), as the practice service gives it
  pp_strong        the current practice player (mode strong: the camera reference's pilot on its true state, fly
                   commands every 10 steps) flown through the platform's velocity controller (flyskill.FlyController
                   on the true state, a new acro command every 2 steps: plugin.FlyLayer, in the seat's process)
  reference        the camera + IMU reference at the low level (builtin_players.OpenReference: the Engineer track's
                   reference program; also the match's L1 / L2 pilot), a decision every 3 control steps
  reference_truth  the same with the true course (calibration)
  hover            never acts
  l3rl             the official L3's policy (rl/rl_pilot_v1.npz) as a seat, in its trained protocol (decision every 3
                   steps, effect 3 steps later), through the same truth view: screening comparison only

The seats named in --opt truth=A,B read the true state (as a practice player's seat); the racer's seat always does.

    format racing --level L:     a pilot alone (3 rounds)
    format duel --opt duel_level=L:  --variant X --opp-variant racer   (heats until two wins, collisions and fault calls)
    format match --level L:      --variant racer against the official opponent of level L (L3: the official RL pilot)
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "practice_player"))
sys.path.insert(0, str(HERE))

import builtin_players as bp  # noqa: E402
import flyskill  # noqa: E402
import partner  # noqa: E402
import race as R  # noqa: E402
import racer  # noqa: E402

FORMAT = "racing"
ACTION_LEVEL = "low"
LEVELS = [1, 2, 3]
VARIANTS = ["racer", "pp_strong", "reference", "reference_truth", "hover", "l3rl"]


def _low():
    """hooks_low.py next to this file (the low-level reference variants), loaded by its path."""
    if "drone_hooks_low" not in sys.modules:
        sp = importlib.util.spec_from_file_location("drone_hooks_low", os.path.join(HERE, "hooks_low.py"))
        mod = importlib.util.module_from_spec(sp)
        sys.modules["drone_hooks_low"] = mod
        sp.loader.exec_module(mod)
    return sys.modules["drone_hooks_low"]


class Every:
    """A pilot that decides at control steps k % n == 0 only (its own world's cadence)."""

    def __init__(self, p, n):
        self.p, self.n = p, int(n)

    def due(self, k):
        return k % self.n == 0

    def act(self, view):
        k = int((view.get("state") or {}).get("step") or 0)
        return self.p.act(view) if self.due(k) else None

    def review(self, reply):
        return ("unit over", "same policy")


class RacerSeat(Every):
    """The practice racer every 3 steps; augment_view adds its truth_world (plugin.Drone.truth_world)."""

    def __init__(self, spec, seat, seed, weights=None):
        super().__init__(racer.Racer(spec, seat, seed, weights=weights), 3)


class DelayedRacer(Every):
    """The official L3's policy (rl/rl_pilot_v1.npz; screening only, never a practice player) through the same truth
    view, in its trained protocol: a decision every 3 control steps that takes effect 3 steps later (its command now
    is the one it decided at the last call)."""

    def __init__(self, spec, seat, seed, weights):
        super().__init__(racer.Racer(spec, seat, seed, weights=weights), 3)
        self.prev = None

    def act(self, view):
        st = view.get("state") or {}
        k = int(st.get("step") or 0)
        if not self.due(k):
            return None
        if st.get("heat") != self.p.heat:
            self.prev = None
        new = self.p.act(view)
        out, self.prev = self.prev, new
        return out


class FlyOnAcro:
    """The practice player of mode strong as its practice world runs it, at the low level here: the partner decides
    fly commands every 10 control steps (sport.toml [devworld.practice_player] every = 10) on its true state and FPV
    image; the platform's velocity controller (plugin.FlyLayer: flyskill.FlyController on the true state) lowers each
    to acro commands at once and every 2 control steps after (FlyLayer.STEP_EVERY)."""

    EVERY, STEP_EVERY = 10, 2

    def __init__(self, p):
        self.p, self.ctl, self.heat = p, None, None

    def due(self, k):
        return k % self.STEP_EVERY == 0 or k % self.EVERY == 0

    def act(self, view):
        st = view.get("state") or {}
        k = int(st.get("step") or 0)
        if st.get("heat") != self.heat or self.ctl is None:
            self.heat = st.get("heat")
            self.ctl = flyskill.FlyController({"vehicle": {**R.VEHICLE, "flight_controller": R.FC},
                                               "race_timing": {"control_dt_s": R.DT}})
        if not bp.flying(st):
            return None
        state = {**st, "step": k}
        if k % self.EVERY == 0:
            body = self.p.act(view)
            if body and body.get("type", "fly") == "fly":
                return self.ctl.fly(body["vx"], body["vy"], body["vz"], body.get("yaw_rate", 0.0),
                                    body["duration"], state)
        if k % self.STEP_EVERY == 0:
            return self.ctl.step(state)
        return None

    def review(self, reply):
        return ("unit over", "same policy")


class Hover:
    def __init__(self, *a, **k):
        pass

    def act(self, view):
        return None


TRUTH_SEATS: set = set()
RACER_SEATS: set = set()


def prepare(variant, opts):
    """--opt duel_level=L: the duel's circuit level (a practice world's scene level; play.py's duel has no practice
    params, so the duel would fly race.DUEL_LEVEL = 2)."""
    if (opts or {}).get("duel_level"):
        R.DUEL_LEVEL = int(opts["duel_level"])


def patch_match(m, variant, opts):
    """The seats in --opt truth=... and every racer seat read the true state (as a practice player's seat)."""
    seats = {x for x in str((opts or {}).get("truth") or "").split(",") if x}
    racers = {s for s in ("A", "B") if str((opts or {}).get(f"var_{s}") or "") == "racer"}
    TRUTH_SEATS.update(seats | racers)
    plain = m.observe                             # make_player adds the racer seats later (read at each call)
    m.observe = lambda seat, query=None: (m._observe(seat, truth=True) if seat in TRUTH_SEATS
                                          else plain(seat, query))


def make_player(variant, spec, seat, seed, delay, opts):
    opts = opts or {}
    if variant == "racer":
        RACER_SEATS.add(seat)
        TRUTH_SEATS.add(seat)
        return RacerSeat(spec, seat, seed, weights=opts.get(f"racer_{seat}") or opts.get("racer"))
    if variant == "l3rl":
        RACER_SEATS.add(seat)
        TRUTH_SEATS.add(seat)
        return DelayedRacer(spec, seat, seed, str(HERE.parent / "rl" / "rl_pilot_v1.npz"))
    if variant == "pp_strong":
        spec = dict(spec, practice_player={"mode": "strong"})
        p = partner.Partner(spec, seat, seed)
        return FlyOnAcro(p)
    if variant == "hover":
        return Hover()
    if variant in ("reference", "reference_truth"):
        return Every(_low().make_player(variant, spec, seat, seed, delay, opts), 3)
    raise ValueError(f"unknown variant {variant!r}")


def augment_view(view, m, seat, player):
    if seat in RACER_SEATS:
        view.setdefault("state", {})["truth_world"] = m.truth_world(seat)


def wants_images(player, m, seat):
    if isinstance(player, (RacerSeat, Hover)):
        return False
    if isinstance(player, FlyOnAcro):
        return m.k % FlyOnAcro.EVERY == 0
    if isinstance(player, Every):
        return player.due(m.k) and _low().wants_images(player.p, m, seat)
    return True


def summary(result, players):
    ev = (result.get("final_fields") or {}).get("event") or {}
    heats = [h for h in ev.get("heats") or [] if h.get("end") != "restart"]
    out = {"won": result.get("winner") == "A", "point_share": 0.0}
    out["report"] = {"heats": len(heats), "winner": result.get("winner")}
    return out
