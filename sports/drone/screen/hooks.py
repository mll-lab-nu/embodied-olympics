"""Drone: the screening hooks (tools/screen/README.md; docs/construction_zh.md step 4). Not part of the simulator
(tools/sportlib.py leaves sports/<sport>/screen/ out of a task). Format racing (one seat, levels 1-3), high level.

  reference        the camera-only reference (builtin_players.Reference): it maps the circuit from the FPV images
  reference_truth  the same pilot with the true course (gates, panels, shutter periods and phases of the round)
  ctrl             reference_truth with every number of its fly rounded to 3 decimals (the noise floor)

simple baselines (true course where they need one: the gate is conservative)
  hover        never acts (the platform holds zero velocity)
  straight     flies along +x at 3 m/s, holding the height of the start
  random       random fly commands (builtin_players.Random)
  beeline      flies straight at the next gate's centre at 5 m/s, ignoring the gate's orientation, the panels and the
               shutters; the gate from the reference's own camera map (the reference's search while it is not mapped)
  beeline_truth  the same with the true course
  rush, rush_truth  the beeline at full speed (25 m/s, the fly limit): straight at the next gate as fast as the drone goes

capability sensitivity (each changes one capability of reference_truth)
  a1_n15, a1_n35  A1 3-D perception: the gate centres off by Gaussian 0.15 / 0.35 m per axis and the gate yaws by
                  3 / 8 degrees (seeded per course)
  a2_lat2, a2_lat4 A2 dynamics: the planner believes the drone turns with 2x / 4x the lateral acceleration it can
  a4_c3, a4_c6    A4 time: a decision every 0.3 / 0.6 game seconds instead of 0.1 (the world runs on meanwhile)
"""
from __future__ import annotations

import math

import numpy as np

import builtin_players as bp
import race as R

FORMAT = "racing"
ACTION_LEVEL = "high"
LEVELS = [1, 2, 3]
REFERENCE = "reference"
REPLICAS = ["ctrl"]
BASELINES = ["hover", "straight", "random", "beeline", "rush"]
NECESSITY: list = []                     # the drone has no action besides its core skill (fly)
SENSITIVITY = {"A1": ["a1_n15", "a1_n35"], "A2": ["a2_lat2", "a2_lat4"], "A4": ["a4_c3", "a4_c6"]}
TRUTH = ["reference_truth", "beeline_truth", "rush_truth"]
TRUTH_OF = {"beeline": "beeline_truth", "rush": "rush_truth"}       # baselines that perceive: their truth-perception variant
REFERENCE_TRUTH = "reference_truth"
VARIANTS = [REFERENCE] + REPLICAS + BASELINES + [v for vs in SENSITIVITY.values() for v in vs] + TRUTH


def truth_fn(seed: int, level: int, noise: float = 0.0, yaw_noise_deg: float = 0.0):
    """heat -> the true course of that round (gates, panels, shutters), optionally with seeded map errors."""
    gates = R.course(seed, level)
    panels = R.panels_for(gates, seed, level)
    rng = np.random.default_rng([seed, level, 0xA1])
    off = rng.normal(0.0, noise, (len(gates), 3)) if noise else np.zeros((len(gates), 3))
    dyaw = np.radians(rng.normal(0.0, yaw_noise_deg, len(gates))) if yaw_noise_deg else np.zeros(len(gates))

    def f(heat):
        sh = R.shutters_for(gates, seed, level, heat)
        out = []
        for g, o, dy in zip(gates, off, dyaw):
            y = g.yaw + dy
            out.append((g.center + o, np.array([math.cos(y), math.sin(y), 0.0])))
        return {"gates": out,
                "panels": [{"center": p.center, "dir": np.array([math.cos(p.yaw), math.sin(p.yaw), 0.0])}
                           for p in panels],
                "shutters": [{"gate": s.gate.number, "amplitude": s.amplitude, "period": s.period, "phase": s.phase}
                             for s in sh]}
    return f


class Rounded(bp.Reference):
    def act(self, view):
        a = super().act(view)
        if a and a.get("type") == "fly":
            a = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()}
        return a


class Cadence(bp.Reference):
    def __init__(self, spec, seat, seed=0, truth=None, cadence=0.1):
        super().__init__(spec, seat, seed, truth)
        self.cad = cadence

    def act(self, view):
        st = view["state"]
        if st.get("world", "running") != "running" or st.get("flight_over") or "robot" not in st:
            return None
        if self.heat == st["heat"] and st["time_s"] < self.next_t - 1e-6:
            return None
        a = super().act(view)
        if a is not None:
            self.next_t = st["time_s"] + self.cad
        return a


class Hover:
    def __init__(self, *a, **k):
        pass

    def act(self, view):
        return None


class Straight:
    def __init__(self, spec, seat, seed=0):
        self.z0 = None

    def act(self, view):
        st = view["state"]
        if st.get("flight_over") or "robot" not in st:
            return None
        z = st["robot"]["position"][2]
        if self.z0 is None or st["tick"] == 0:
            self.z0 = z
        return bp.fly_cmd([3.0, 0.0, 1.5 * (self.z0 - z)], 0.0, 0.5)


class Beeline:
    def __init__(self, spec, seat, seed=0, truth=None, speed=5.0):
        self.truth = truth
        self.gates = None
        self.speed = speed

    def act(self, view):
        st = view["state"]
        if st.get("flight_over") or "robot" not in st:
            return None
        if self.gates is None:
            self.gates = self.truth(st["heat"])["gates"]
        c = np.asarray(self.gates[st["next_gate"] - 1][0])
        p = np.asarray(st["robot"]["position"])
        d = c - p
        v = self.speed * d / max(float(np.linalg.norm(d)), 1e-6)
        R_ = bp.quat_matrix(st["robot"]["quaternion_wxyz"])
        yr = 2.0 * bp.wrap(math.atan2(d[1], d[0]) - math.atan2(R_[1, 0], R_[0, 0]))
        return bp.fly_cmd(v, yr, 0.3)


class BeelineCam(bp.Reference):
    """The camera reference's perception and map, but a straight line at `speed` to the next gate's centre once it is
    mapped (no racing line, no shutter timing, no panel detour)."""

    speed = 5.0

    def act(self, view):
        a = super().act(view)
        if a is None or self.pilot is None:
            return a
        st = view["state"]
        tr = self.pilot.map.by_number(st["next_gate"])
        if tr is None:
            return a                              # not mapped yet: the reference's search
        p = np.asarray(st["robot"]["position"])
        d = tr.center - p
        v = self.speed * d / max(float(np.linalg.norm(d)), 1e-6)
        R_ = bp.quat_matrix(st["robot"]["quaternion_wxyz"])
        yr = 2.0 * bp.wrap(math.atan2(d[1], d[0]) - math.atan2(R_[1, 0], R_[0, 0]))
        return bp.fly_cmd(v, yr, 0.3)


class Tuned:
    """A reference whose planner takes the --opt settings (vmax, vgate, alat, aacc, adec): the speed study."""

    def __init__(self, p, opts):
        self.p, self.o = p, {k: float(v) for k, v in (opts or {}).items()
                             if k in ("vmax", "vgate", "alat", "aacc", "adec")}
        if "vmax" in self.o:
            p.VMAX = self.o["vmax"]

    def act(self, view):
        a = self.p.act(view)
        pl = self.p.pilot
        if pl is not None and not getattr(pl, "_tuned", False):
            m = {"vgate": "V_GATE", "alat": "A_LAT", "aacc": "A_ACC", "adec": "A_DEC"}
            for k, attr in m.items():
                if k in self.o:
                    setattr(pl.plan, attr, self.o[k])
            pl._tuned = True
        return a

    def review(self, reply):
        return self.p.review(reply)


def make_player(variant, spec, seat, seed, delay, opts):
    level = int(spec["configuration"]["level"])
    if variant == "reference":
        return Tuned(bp.Reference(spec, seat, seed), opts) if opts else bp.Reference(spec, seat, seed)
    if variant == "reference_truth":
        p = bp.Reference(spec, seat, seed, truth=truth_fn(seed, level))
        return Tuned(p, opts) if opts else p
    if variant == "rush_truth":
        return Beeline(spec, seat, seed, truth=truth_fn(seed, level), speed=25.0)
    if variant == "rush":
        p = BeelineCam(spec, seat, seed)
        p.speed = 25.0
        return p
    if variant == "ctrl":
        return Rounded(spec, seat, seed, truth=truth_fn(seed, level))
    if variant == "hover":
        return Hover()
    if variant == "straight":
        return Straight(spec, seat, seed)
    if variant == "random":
        return bp.Random(spec, seat, seed)
    if variant == "beeline_truth":
        return Beeline(spec, seat, seed, truth=truth_fn(seed, level))
    if variant == "beeline":
        return BeelineCam(spec, seat, seed)
    if variant in ("a1_n15", "a1_n35"):
        sig, yd = (0.15, 3.0) if variant == "a1_n15" else (0.35, 8.0)
        return bp.Reference(spec, seat, seed, truth=truth_fn(seed, level, sig, yd))
    if variant in ("a2_lat2", "a2_lat4"):
        p = bp.Reference(spec, seat, seed, truth=truth_fn(seed, level))
        p.lat_scale = 2.0 if variant == "a2_lat2" else 4.0
        return LatScaled(p)
    if variant in ("a4_c3", "a4_c6"):
        return Cadence(spec, seat, seed, truth=truth_fn(seed, level), cadence=0.3 if variant == "a4_c3" else 0.6)
    raise ValueError(f"unknown variant {variant!r}")


class LatScaled:
    """reference_truth whose planner believes in lat_scale x the lateral acceleration (A2 impaired)."""

    def __init__(self, p):
        self.p = p

    def act(self, view):
        a = self.p.act(view)
        if self.p.pilot is not None and not getattr(self.p.pilot, "_scaled", False):
            self.p.pilot.plan.A_LAT = bp.Planner.A_LAT * self.p.lat_scale
            self.p.pilot.plan.V_GATE = bp.Planner.V_GATE * min(self.p.lat_scale, 1.25)
            self.p.pilot._scaled = True
        return a


def wants_images(player, m, seat):
    p = getattr(player, "p", player)
    return isinstance(p, bp.Reference) and (p.truth is None or p.shared)


def summary(result, players):
    """won = at least one finished round (the racing format's success); point_share = the mean course progress of
    the rounds / 2 (sport.toml [score]: 0..2); report: rounds finished, gate crossings."""
    ev = (result.get("final_fields") or {}).get("event") or {}
    heats = ev.get("heats") or []
    flights = [h["results"]["A"] for h in heats]
    limit = 180.0
    prog = [(1 + (limit - f["finish_time_s"]) / limit) if f["finished"] else f["gates_passed"] / f["gates_total"]
            for f in flights]
    fin = sum(1 for f in flights if f["finished"])
    best = min((f["finish_time_s"] for f in flights if f["finished"]), default=None)
    return {"won": fin >= 1, "point_share": round(sum(prog) / max(1, len(prog)) / 2, 4),
            "scores": [round(max(prog, default=0.0), 4), 0.0], "best_time_s": best,
            "report": {"rounds finished": [fin, len(flights)],
                       "gate crossings": [sum(f["gates_passed"] for f in flights),
                                          sum(f["gates_total"] for f in flights)]}}

