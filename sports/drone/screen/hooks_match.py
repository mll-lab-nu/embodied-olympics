"""Drone, revision 7: the screening hooks of the format match (seat A against the scripted pilot, opponent_pilot.py, levels 1-3;
one shared airspace), high level. The racing format's hooks (hooks.py) are unchanged: racing flies one drone per
world as before. Not part of the simulator.

  reference        the camera-only reference (builtin_players.Reference: start delay per slot, the traffic rules with
                   the drones it sees)
  reference_truth  the same pilot with the true course (it still sees the other drone only in its FPV image)
  ctrl             reference_truth with every number of its fly rounded to 3 decimals (the noise floor)

simple baselines (they must lose the majority against the scripted pilot at every level)
  hover, straight, random, beeline(_truth), rush(_truth)   as in hooks.py
  rammer_truth     flies at the scripted pilot's true position at 12 m/s (screening only: the opponent's position is
                   given to it), else the reference's line: ramming must not pay (E13)
  rammer           the same from its own camera (the nearest drone it sees), else the reference's line
  blocker_truth    flies to gate 1, then hovers in the opening of gate 2 and stays (E15: obstruction)

capability sensitivity (B2 racecraft in one airspace; each changes reference_truth)
  b2_close3        it closes on a drone at up to 3 m/s within 2 m (the rule: 1 m/s) and never passes
  b2_blind         no traffic rules at all (no start delay, no keeping clear, no passing)

can L3 be won (a search over the reference's tunables, truth; screening only)
  tune_f<F>_l<L>_d<D>  reference_truth with its cornering limit A_LAT x F (its speed through the turns), its gate-1
                   lane L m off the centre (its slot's side) and its start D s late
  solo_truth       reference_truth with the scripted pilot left on the start line (its flight alone in the shared
                   world: the diagnosis of the L3 crashes)
  kcaxis_truth[_p<P>]  reference_truth whose keep_clear limits only its velocity towards the drone ahead (the
                   sideways part, its line-keeping against the wind, kept), optionally against an L3 pilot at pace P
  opp3_p<P>_g<G>[_cam]  reference_truth (camera reference with _cam) against an L3 scripted pilot at pace P that
                   leaves the start line G s late (the candidates for a lower L3)
"""
from __future__ import annotations

import math

import numpy as np

import builtin_players as bp
import race as R


def _hooks():
    """hooks.py next to this file (the racing format's hooks: the shared variants), loaded by its path."""
    import importlib.util
    import os
    import sys
    if "drone_hooks" not in sys.modules:
        spec = importlib.util.spec_from_file_location("drone_hooks", os.path.join(os.path.dirname(__file__), "hooks.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["drone_hooks"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["drone_hooks"]


truth_fn = _hooks().truth_fn

FORMAT = "match"
ACTION_LEVEL = "high"
LEVELS = [1, 2, 3]
REFERENCE = "reference"
REPLICAS = ["ctrl"]
BASELINES = ["hover", "straight", "random", "beeline", "rush", "rammer", "blocker"]
NECESSITY: list = []
SENSITIVITY = {"B2": ["b2_close3", "b2_blind"]}
TRUTH = ["reference_truth", "beeline_truth", "rush_truth", "rammer_truth", "blocker_truth"]
TRUTH_OF = {"beeline": "beeline_truth", "rush": "rush_truth", "rammer": "rammer_truth", "blocker": "blocker_truth"}
REFERENCE_TRUTH = "reference_truth"
VARIANTS = [REFERENCE] + REPLICAS + BASELINES + [v for vs in SENSITIVITY.values() for v in vs] + TRUTH


class Rammer(bp.Reference):
    """The reference's line, but straight at the other drone at 12 m/s whenever it knows where it is (truth: given by
    augment_view; camera: the nearest drone its Traffic sees)."""

    def act(self, view):
        a = super().act(view)
        if a is None or self.pilot is None:
            return a
        st = view["state"]
        p = np.asarray(st["robot"]["position"], float)
        target = view.get("opponent_truth")
        if target is None and self.traffic is not None and self.traffic.tracks:
            target = min((t[0] for t in self.traffic.tracks), key=lambda q: float(np.linalg.norm(q - p)))
        if target is None:
            return a
        d = np.asarray(target, float) - p
        v = 12.0 * d / max(float(np.linalg.norm(d)), 1e-6)
        R_ = bp.quat_matrix(st["robot"]["quaternion_wxyz"])
        yr = 2.0 * bp.wrap(math.atan2(d[1], d[0]) - math.atan2(R_[1, 0], R_[0, 0]))
        return bp.fly_cmd(v, yr, 0.3)


class Blocker:
    """Through gate 1, then to the middle of gate 2's opening, and hover there."""

    def __init__(self, spec, seat, seed, level):
        self.truth = truth_fn(seed, level)

    def act(self, view):
        st = view["state"]
        if st.get("flight_over") or "robot" not in st:
            return None
        gates = self.truth(st["heat"])["gates"]
        k = 0 if int(st["gates_passed"]) == 0 else 1
        c = np.asarray(gates[k][0], float) + (0.0 if k else 1.0) * np.asarray(gates[k][1], float)
        p = np.asarray(st["robot"]["position"], float)
        d = c - p
        dist = float(np.linalg.norm(d))
        v = min(4.0, 1.5 * dist) * d / max(dist, 1e-6)
        return bp.fly_cmd(v, 0.0, 0.3)


class Tuned(bp.Reference):
    """b2_close3 (traffic closing limit 3 m/s, no passing) or b2_blind (no traffic rules)."""

    def __init__(self, spec, seat, seed=0, truth=None, mode="close3"):
        super().__init__(spec, seat, seed, truth)
        self.mode = mode
        if mode == "blind":
            self.shared = False                          # no start delay, no Traffic

    def act(self, view):
        a = super().act(view)
        if self.mode == "close3" and self.traffic is not None and not getattr(self.traffic, "_tuned", False):
            tr = self.traffic

            def adjust(v, pos, gate=None, tr=tr, corr=None):
                v = np.asarray(v, float)
                s = 1.0
                for p, vo, _ in tr.tracks:
                    d = p - pos
                    dist = float(np.linalg.norm(d))
                    if dist > 8.0 or dist < 1e-6:
                        continue
                    u = d / dist
                    along = float(v @ u)
                    if along > 1e-6:
                        lim = 3.0 if dist < 2.0 else 3.0 + 2.0 * (dist - 2.0)
                        s = min(s, max(0.0, (lim + float(vo @ u)) / along))
                return v * min(1.0, s)
            tr.adjust = adjust
            tr._tuned = True
        return a

    def wants(self):
        return self.mode != "blind" or self.truth is None


class Search(bp.Reference):
    """tune_f<F>_l<L>_d<D>: the reference's cornering limit x F, gate-1 lane L, start delay D (set for each heat)."""

    def __init__(self, spec, seat, seed=0, truth=None, f=1.0, lane=None, delay=None):
        super().__init__(spec, seat, seed, truth)
        self.f, self.lane, self.delay = float(f), lane, delay

    def act(self, view):
        if view["state"].get("heat") == self.heat or "robot" not in view["state"]:
            return super().act(view)
        a_lat, lane_fn = bp.Planner.A_LAT, bp.start_lane

        def start_lane(slot, slots, exact=True):
            lane, go = lane_fn(slot, slots, exact)
            return ((lane if self.lane is None else math.copysign(self.lane, lane)),
                    (go if self.delay is None else self.delay))
        bp.Planner.A_LAT, bp.start_lane = a_lat * self.f, start_lane   # only while this heat's pilot is built
        try:
            return super().act(view)
        finally:
            bp.Planner.A_LAT, bp.start_lane = a_lat, lane_fn


def keep_clear_axis(v, pos, others):
    """keep_clear (builtin_players) that removes only the excess closing speed along the line to the drone it would
    meet (the rest of v, e.g. the correction back to the racing line, stays)."""
    v = np.asarray(v, float).copy()
    for p, vo in others:
        d = np.asarray(p, float) - pos
        dist = float(np.linalg.norm(d))
        if dist > 8.0 or dist < 1e-6:
            continue
        vr = np.asarray(vo, float) - v
        vv = float(vr @ vr)
        t = 0.0 if vv < 1e-9 else min(max(-float(d @ vr) / vv, 0.0), bp.CPA_S)
        if float(np.linalg.norm(d + vr * t)) > bp.CLEAR_M:
            continue
        u = d / dist
        along = float(v @ u)
        if along <= 1e-6:
            continue
        limit = 0.0 if dist < 1.5 else (1.0 if dist < 2.0 else 1.0 + 2.0 * (dist - 2.0))
        allowed = max(0.0, limit + float(np.asarray(vo, float) @ u))
        if along > allowed:
            v = v - (along - allowed) * u
    return v


class KcAxis(bp.Reference):
    def act(self, view):
        if self.traffic is not None and not getattr(self.traffic, "_axis", False):
            tr = self.traffic
            tr.adjust = lambda v, pos, gate=None, tr=tr, corr=None: keep_clear_axis(v, pos, [(p, vo) for p, vo, _ in tr.tracks])
            tr._axis = True
        a = super().act(view)
        if self.traffic is not None and not getattr(self.traffic, "_axis", False):
            tr = self.traffic                     # a new heat built a new Traffic in this act: patched from now on
            tr.adjust = lambda v, pos, gate=None, tr=tr, corr=None: keep_clear_axis(v, pos, [(p, vo) for p, vo, _ in tr.tracks])
            tr._axis = True
        return a


def _search(variant):
    """tune_f1.05_l0.2_d0 -> (1.05, 0.2, 0.0)"""
    f, l, d = variant.split("_")[1:]
    return float(f[1:]), float(l[1:]), float(d[1:])


def prepare(variant, opts):
    """solo_truth: the scripted pilot never leaves the start line (process-wide: one match per process)."""
    if variant == "solo_truth":
        import opponent_pilot
        for lv in (1, 2, 3):
            opponent_pilot.GIVE_START_S[lv] = 1e4
    if variant.startswith("kcaxis_truth_p"):
        import opponent_pilot
        opponent_pilot.PACE[3] = float(variant.rsplit("_p", 1)[1])
    if variant.startswith("opp3_"):
        import opponent_pilot
        p, g = variant.split("_")[1:3]
        opponent_pilot.PACE[3], opponent_pilot.GIVE_START_S[3] = float(p[1:]), float(g[1:])


def make_player(variant, spec, seat, seed, delay, opts):
    H = _hooks()
    if variant.startswith("kcaxis_truth"):
        return KcAxis(spec, seat, seed, truth=truth_fn(seed, int(spec["configuration"]["level"])))
    if variant.startswith("tune_"):
        f, lane, d = _search(variant)
        return Search(spec, seat, seed, truth=truth_fn(seed, int(spec["configuration"]["level"])), f=f, lane=lane,
                      delay=d)
    if variant == "solo_truth" or (variant.startswith("opp3_") and not variant.endswith("_cam")):
        variant = "reference_truth"
    elif variant.startswith("opp3_"):
        variant = "reference"
    level = int(spec["configuration"]["level"])
    if variant == "rammer_truth":
        return Rammer(spec, seat, seed, truth=truth_fn(seed, level))
    if variant == "rammer":
        return Rammer(spec, seat, seed)
    if variant in ("blocker", "blocker_truth"):
        return Blocker(spec, seat, seed, level)
    if variant == "b2_close3":
        return Tuned(spec, seat, seed, truth=truth_fn(seed, level), mode="close3")
    if variant == "b2_blind":
        return Tuned(spec, seat, seed, truth=truth_fn(seed, level), mode="blind")
    return H.make_player(variant, spec, seat, seed, delay, opts)


def wants_images(player, m, seat):
    p = getattr(player, "p", player)
    if isinstance(p, Tuned):
        return p.wants()
    return isinstance(p, bp.Reference) and (p.truth is None or p.shared)


def augment_view(view, m, seat, player):
    """rammer_truth only: the scripted pilot's true position (screening only, never in a task)."""
    if isinstance(player, Rammer) and player.truth is not None:
        c = m.ev.heat.races.get(R.OPP)
        if c is not None and not c.done:
            view["opponent_truth"] = c.pos().tolist()


def summary(result, players):
    """won = the match won (two heat wins); point_share = A's share of the counted heats it won; report: heats won,
    A's rounds finished, A's at-fault collisions (warnings), heats restarted."""
    ev = (result.get("final_fields") or {}).get("event") or {}
    heats = [h for h in ev.get("heats") or [] if h.get("end") != "restart"]
    won = sum(1 for h in heats if h.get("winner") == "A")
    fin = sum(1 for h in heats if h["results"]["A"]["finished"])
    best = min((h["results"]["A"]["finish_time_s"] for h in heats if h["results"]["A"]["finished"]), default=None)
    warn = (ev.get("warnings") or {}).get("A", 0)
    return {"won": result.get("winner") == "A", "point_share": round(won / max(1, len(heats)), 4),
            "scores": [won, len(heats) - won], "best_time_s": best,
            "report": {"heats won": [won, len(heats)], "rounds finished": [fin, len(heats)],
                       "warnings": [warn, 3], "restarts": [len(ev.get("heats") or []) - len(heats),
                                                           len(ev.get("heats") or [])]}}
