"""stuntcar: the screening hooks (tools/screen/README.md; docs/ARCHITECTURE.md §7 step 4). Not part of the simulator.
Solo formats: a "win" is the format's success line; point_share = the event's points / 40 (a strong event).

  reference     the reference program (builtin_players.Reference: point-mass planner + the platform's skills)
  ctrl          the reference with its planned run-up speed 0.01 m/s faster (the noise floor)
baselines
  nop           never acts (the car stands on the run-up)
  drive         drives at 22 m/s and never fires a nozzle
  driveland     drives at 22 m/s and engages the landing law at once (no boost)
  maxboost      drives at 22 m/s, boosts 0.4 s at the lip, lands (no planning)
  random        random skill commands (builtin_players.Random)
capability sensitivity (each changes one capability of the reference)
  a2_e13, a2_e16  A2 dynamics: the planner believes the lift is 1.3x / 1.6x as effective as it is
  a4_c20, a4_c40  A4 time: a decision every 0.2 / 0.4 game seconds instead of every 0.03 (late boost, late landing)
  b2_roll, b2_always  B2 strategy: a roll whenever the planner finds any plan ignoring the air check / always a roll
  ref_nocal, ref_p0   ID: no calibration from its own boosts and touchdowns (the published lift) / no practice runs
  hi_noline           NOISE_HIGH: the high level without the line skill (no lateral loop against wind and gusts)
  low_nolead, low_nolat  NOISE_LOW (vs low_ref, the low-level reference): no lead for the valve and sensor latency in
                      the landing law / no side-nozzle loop
controls
  ref_oracle, ref_p4  the hidden errors published in /spec (reveal_errors) / 4 practice runs
  low_ref             the low-level reference (builtin_players.LowReference: its own copy of the platform controller)
world options (--opt): calm=1 (no wind, no sensor or thrust noise, no nozzle errors), reveal=1 (the per-seed nozzle
errors in the observation's spec), runs=N (more practice runs)
"""
from __future__ import annotations

import builtin_players as bp

FORMAT = "bigair"
ACTION_LEVEL = "high"
LEVELS = [1, 2, 3, 4]
REFERENCE = "reference"
REPLICAS = ["ctrl"]
BASELINES = ["nop", "drive", "driveland", "maxboost", "random"]
NECESSITY: list = []
SENSITIVITY = {"A2": ["a2_e13", "a2_e16"], "A4": ["a4_c20", "a4_c40"], "B2": ["b2_roll", "b2_always"],
               "ID": ["ref_nocal", "ref_p0"], "NOISE_HIGH": ["hi_noline"], "NOISE_LOW": ["low_nolead", "low_nolat"]}
# 10-17 controls: practice identification (ref_oracle: the hidden errors published; ref_p4: 4 practice runs) and the low
# level's reference (low_ref) that the NOISE_LOW impairments compare against
CONTROLS = ["ref_oracle", "ref_p4", "low_ref"]
PARAMS = {"ref_oracle": {"reveal_errors": 1}, "ref_p0": {"practice_runs": 0}, "ref_p4": {"practice_runs": 4}}
ACTION_LEVELS = {"low_ref": "low", "low_nolat": "low", "low_nolead": "low", "flat_ref": "low", "reference_low": "low"}
ACTION_LEVELS.update({f"flat_{p}": "low" for p in ("straight", "roll", "roll_left", "yaw180", "roll2")})   # one trick per run
TRUTH: list = []
VARIANTS = [REFERENCE] + REPLICAS + BASELINES + [v for vs in SENSITIVITY.values() for v in vs] + CONTROLS


class Rounded(bp.Reference):
    """The noise floor: the planned run-up speed 0.01 m/s faster (an irrelevant change that lets the chaotic
    simulation diverge)."""

    def _plan_jump(self, ji, air):
        trick, v, tb = super()._plan_jump(ji, air)
        return trick, v + 0.01, tb


class Cadence(bp.Reference):
    def __init__(self, spec, seat, seed=0, every_s=0.2):
        super().__init__(spec, seat, seed)
        self.every_s, self.next_t = every_s, -1.0

    def act(self, view):
        st = view["state"]
        t = (st.get("ins") or {}).get("t", 0.0)
        if st.get("run") != self.run:
            self.next_t = -1.0
        if t < self.next_t - 1e-6:
            return None
        self.next_t = t + self.every_s
        return super().act(view)


class Effective(bp.Reference):
    """The planner's lift model scaled (the reference believes in a stronger lift)."""

    def __init__(self, spec, seat, seed=0, scale=1.3):
        super().__init__(spec, seat, seed)
        self.F_lift *= scale


class Greedy(bp.Reference):
    def __init__(self, spec, seat, seed=0, always=False):
        super().__init__(spec, seat, seed)
        self.always = always
        self.RESERVE = -1e9                  # no air check

    def trick_for(self, run, practice_runs, results=()):
        return "roll" if self.always else super().trick_for(run, practice_runs, results) if self.kind == "bigair" else "roll"

    def _plan_jump(self, ji, air):
        if not self.always:
            return super()._plan_jump(ji, air)
        trick = "roll" if ji == len(self.c["jumps"]) - 1 else "straight"
        pl = bp.plan(self.c, ji, trick, self.m_dry + air, self.F_lift * self.scale, pad=self.c["pad"], roll_dur=self.roll_dur()) or (22.0, 0.25)
        return trick, pl[0], pl[1]


class Nop:
    def __init__(self, *a, **k):
        pass

    def act(self, view):
        return None


class Fixed:
    """Drive at 22 m/s; optional boost at the lip and the landing law (no planning)."""

    def __init__(self, spec, seat, seed=0, boost=0.0, land=False, land_now=False):
        sp = spec.get("stunt") or spec
        self.c = sp["course"]
        self.boost, self.land, self.land_now = boost, land, land_now
        self.run, self.phase, self.box = None, None, []

    def act(self, view):
        st = view["state"]
        if st.get("run_over") or "ins" not in st:
            return None
        ins = st["ins"]
        if st["run"] != self.run:
            self.run, self.phase = st["run"], "start"
            self.box = [{"type": "drive", "speed": 22.0}] + ([{"type": "land", "sink": 0.8}] if self.land_now else [])
        air = not any(ins["tyre_contact"])
        ji = max([i for i, j in enumerate(self.c["jumps"]) if ins["pos"][0] > j["kicker"]["lip"][0] - 0.3] or [-1])
        if self.phase in ("start", "drive") and ji >= 0 and air:
            self.phase = "air"
            if self.boost > 0:
                self.box.insert(0, {"type": "boost", "duration": self.boost})
            if self.land:
                self.box.append({"type": "land", "sink": 0.8})
        elif self.phase == "start":
            self.phase = "drive"
        elif self.phase == "air" and not air and ins["t"] > 0.5:
            self.phase = "landed"
            self.box.append({"type": "drive", "speed": 0.0})        # brake after the landing
        return self.box.pop(0) if self.box else None


def make_player(variant, spec, seat, seed, delay=0, opts=None):
    flat = bool(((spec.get("stunt") or spec).get("course") or {}).get("flat"))
    if variant in ("reference", "flat_ref") and flat:      # gen-2 flat formats: the open-control reference (thrust)
        return bp.FlatReference(spec, seat, seed)
    if variant.startswith("flat_") and flat:             # flat_<plan>: one trick every run (measurement)
        return bp.FlatReference(spec, seat, seed, plan=variant[5:])
    if variant == "reference":
        return bp.Reference(spec, seat, seed)
    if variant == "ctrl":
        return Rounded(spec, seat, seed)
    if variant == "nop":
        return Nop()
    if variant == "drive":
        return Fixed(spec, seat, seed)
    if variant == "driveland":
        return Fixed(spec, seat, seed, land_now=True)
    if variant == "maxboost":
        return Fixed(spec, seat, seed, boost=0.4, land=True)
    if variant == "random":
        return bp.Random(spec, seat, seed)
    if variant in ("a2_e13", "a2_e16"):
        return Effective(spec, seat, seed, scale={"a2_e13": 1.3, "a2_e16": 1.6}[variant])
    if variant in ("a4_c20", "a4_c40"):
        return Cadence(spec, seat, seed, every_s={"a4_c20": 0.2, "a4_c40": 0.4}[variant])
    if variant == "b2_roll":
        return Greedy(spec, seat, seed)
    if variant == "b2_always":
        return Greedy(spec, seat, seed, always=True)
    if variant in ("ref_oracle", "ref_p0", "ref_p4"):
        return bp.Reference(spec, seat, seed)
    if variant == "ref_nocal":
        return bp.Reference(spec, seat, seed, calibrate=False)
    if variant == "hi_noline":
        return NoLine(spec, seat, seed)
    if variant == "low_ref":
        return bp.LowReference(spec, seat, seed)
    if variant == "low_nolat":
        return bp.LowReference(spec, seat, seed, lat_on=False)
    if variant == "low_nolead":
        return bp.LowReference(spec, seat, seed, lead=0.0)
    raise ValueError(variant)


class NoLine(bp.Reference):
    """The reference without the side nozzles' lateral loop (it switches the platform's line off)."""

    def _start_cmds(self, v, line):
        return [{"type": "drive", "speed": round(v, 3)}, {"type": "line", "y": 0.0, "on": False}]


def prepare(variant, opts):
    """World options of the environment ablations, before the world is built (opts: calm)."""
    opts = opts or {}
    if str(opts.get("calm", "0")) == "1":
        import stunt as S
        S.INS.update(pos_m=0.0, vel_m_s=0.0, att_deg=0.0, rate_deg_s=0.0, tank_bar=0.0)
        S.GAS.update(bias_sd=0.0, noise_sd=0.0, misalign_deg=0.0, reg_scale=(1.0, 1.0))
        S.C.LEVEL = {k: dict(v, cross=0.0, head=0.0, gust=0.0) for k, v in S.C.LEVEL.items()}


def summary(result, players):
    f = result.get("sport_fields") or result.get("final_fields") or {}      # host_batch / tools/screen/play.py
    total = float(f.get("total") or 0.0)
    return {"won": bool(f.get("success")), "point_share": round(min(total / 40.0, 1.0), 4), "total": total,
            "runs": [(r.get("points"), r.get("trick"), r.get("fail"), r.get("air_used_kg"), r.get("air_start_kg"),
                      r.get("practice"), [(j.get("trick"), j.get("points")) for j in r.get("jumps") or []])
                     for r in f.get("results") or []],
            "skill_air": f.get("skill_air_runs")}
