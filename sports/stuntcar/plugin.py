"""stuntcar: a rocket (cold-gas) stunt car, on the v0.2 core (docs/framework_zh.md §4.2). Design: reader doc
`stuntcar` (review-notes read/docs/stuntcar_design_zh.md). The four groups of contract ② (core/sport.py):

  world        Stunt: one stunt.Event per match (format bigair / precision / slopestyle / standard, a seeded course
               of course.py, level 1-4); the event is a sequence of runs (practice, then scored), each a stunt.Run in
               its own MuJoCo world; one control step = Run.step() (10 ms, 10 physics substeps); the world freezes
               after every run for the review, and the next run starts at resume()
  actions      low (Agent as Robotics Engineer): {"type": "thrust", nozzles[10] 0-1, wheels[4] N m, duration}, the
               valve and motor commands, applied at the effect step; high (Agent as Athlete): the platform's skills
               (skills.Platform: drive, boost, attitude, roll, land, line, main, cut), lowered to a thrust command at
               every control step by the layer's tick (logged like any other: the episode replays from thrust alone)
  referee      stunt.Run.judge (clearance, landing zone or pad, peak load, sink, attitude, lateral deviation; degree of
               difficulty x execution), stunt.Event.total (bigair: best + best of another trick; precision: best two;
               slopestyle / standard: best run); solo: no tiebreaks
  observation  observe = the car's INS + GNSS estimate (noisy, 10 ms late), its wheels, tank and manifold pressure and
               air, the command in force, the referee's calls (results); cameras = a chase camera on a boom behind the
               car (its pose one step old), drawn by the task's renderer from scene() and render_state()
"""
from __future__ import annotations

import math
import os

import numpy as np

import course as C
import skills as K
import stunt as S
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, check_command, sha_json

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = {"type": "number"}
LOW_SCHEMA = {
    "thrust": {
        "nozzles": {"type": "vector", "len": S.NN, "min": 0.0, "max": 1.0,
                    "doc": "valve openings 0-1 of the 10 nozzles in /spec nozzles order (main_c, lift_fl, lift_fr, lift_rc, "
                           "att_l, att_r, lat_lf, lat_lr, lat_rf, lat_rr); the valves follow with 20 ms lag + 5 ms dead time"},
        "wheels": {"type": "vector", "len": 4, "min": -S.CAR["T_wheel_max"], "max": S.CAR["T_wheel_max"], "unit": "N m",
                   "doc": "motor torque of the wheels fl, fr, rl, rr (+ = forward)"},
        "duration": {**NUM, "min": 0.01, "max": 1.0, "unit": "s", "doc": "game seconds; then every valve closes and the motors stop"},
        "steer": {**NUM, "min": -S.STEER_MAX, "max": S.STEER_MAX, "default": 0.0, "unit": "rad",
                  "doc": "front road-wheel angle (+ = left); holds until the next command"}},
    "noop": {},
}
AIR = {"throttle": {**NUM, "min": 0.0, "max": 1.0, "default": 1.0,
                    "doc": "the most the platform may open the nozzles for this skill (its authority)"},
       "air_kg": {**NUM, "min": 0.0, "max": 300.0, "default": 0.0,
                  "doc": "the air this skill may use, kg (0 = no budget); the skill stops when it has used it"}}
HIGH_SCHEMA = {
    "drive": {"speed": {**NUM, "min": 0.0, "max": 30.0, "unit": "m/s", "doc": "wheel speed on the ground (0 = brake); in the air the wheels follow the car"}},
    "boost": {"duration": {**NUM, "min": 0.01, "max": 2.0, "unit": "s"}, **AIR},
    "attitude": {"roll_deg": {**NUM, "min": -45.0, "max": 45.0}, "pitch_deg": {**NUM, "min": -40.0, "max": 40.0, "doc": "+ = nose up"}, **AIR},
    "roll": {"turns": {**NUM, "min": -3.0, "max": 3.0, "doc": "full turns about the long axis, + = right side down first"},
             "duration": {**NUM, "min": 0.5, "max": 4.0, "unit": "s"}, **AIR},
    "land": {"sink": {**NUM, "min": -1.0, "max": 5.0, "unit": "m/s", "doc": "the sink rate to reach the surface with; < 0 = off"},
             "decel": {**NUM, "min": 0.1, "max": 1.0, "default": 0.4, "doc": "the share of the spare lift used to brake (lower = earlier, gentler)"}, **AIR},
    "line": {"y": {**NUM, "min": -10.0, "max": 10.0, "unit": "m"}, "on": {"type": "boolean", "default": True}, **AIR},
    "main": {"duration": {**NUM, "min": 0.01, "max": 2.0, "unit": "s"}, **AIR},
    "cut": {},
}
SEATS = ("A",)
CHASE = dict(back=11.0, up=3.5, ahead=4.0, fovy_deg=50, width=320, height=240)


def level_of(cfg) -> int:
    lv = int(cfg.level or 1)
    if lv not in C.LEVEL:
        raise ValueError("level must be 1, 2, 3 or 4")
    return lv


def fmt_of(cfg) -> str:
    f = cfg.format if cfg.format in S.FORMATS else (cfg.params or {}).get("stunt_format", "bigair")
    if f not in S.FORMATS:
        raise ValueError(f"format must be one of {sorted(S.FORMATS)}")
    return f


class Stunt(MatchBase):
    def __init__(self, cfg):
        self.cfg, self.seats = cfg, tuple(cfg.seats)
        if self.seats != SEATS:
            raise ValueError("stuntcar: one seat (A)")
        self.level, self.fmt = level_of(cfg), fmt_of(cfg)
        prm = cfg.params or {}
        self.ev = S.Event(int(cfg.seed), self.level, self.fmt, practice=prm.get("practice_runs"))
        self.reveal = bool(prm.get("reveal_errors"))     # an experiment: the hidden nozzle errors in /spec
        self.k, self.dt = 0, S.DT
        self.review = False
        self.skill_air = {}            # high level: the platform's air per skill in this run (not part of the digest)
        self.skill_air_runs = []

    # ------------------------------------------------------------------ world
    def step(self):
        if self.review or self.ev.over:
            raise RuntimeError("the world is frozen")
        run = self.ev.run
        before = (len(run.jumps), [j.mt["touchdown_t"] for j in run.jumps], run.crash)
        run.step()
        self.k += 1
        events = []
        if len(run.jumps) > before[0]:
            events.append({"kind": "airborne", "run": run.number, "jump": len(run.jumps), "t": round(run.k * S.DT, 3)})
        for i, j in enumerate(run.jumps):
            if j.mt["touchdown_t"] is not None and (i >= len(before[1]) or before[1][i] is None):
                events.append({"kind": "touchdown", "run": run.number, "jump": i + 1, "t": round(j.mt["touchdown_t"], 3)})
        if run.crash and not before[2]:
            events.append({"kind": "crash", "run": run.number, "with": run.crash["with_"]})
        if run.done:
            res = self.ev.close_run()
            self.skill_air_runs.append({"run": res["run"], **{k: round(v, 2) for k, v in self.skill_air.items()}})
            self.skill_air = {}
            events.append({"kind": "run_over", "run": run.number, "points": res["points"], "end": res["end"]})
            self.review = not self.ev.over
        return events

    def state_digest(self):
        return sha_json({"run": self.ev.run.state_hash(), "k": self.ev.run.k, "results": self.ev.results})

    def running(self) -> bool:
        return not (self.review or self.ev.over or self.ev.run.done)

    # ------------------------------------------------------------------ actions
    def schema(self, seat):
        return LOW_SCHEMA

    def apply(self, seat, cmd):
        if not self.running():
            return {"rejected": "the world is frozen"} if (self.review or self.ev.over) else {"ignored": "the run is over"}
        if cmd.get("type") == "noop":
            return {"noop": True}
        self.ev.run.set_command(cmd["nozzles"], cmd["wheels"], cmd["duration"], cmd.get("steer", 0.0))
        return {"applied_step": self.ev.run.k, "run": self.ev.run.number}

    # ------------------------------------------------------------------ referee
    def phase(self):
        if self.ev.over:
            return Phase(FINISHED, reason="event_over")
        if self.review:
            last = self.ev.results[-1]
            return Phase(UNIT_OVER, review=self.seats, reason=f"run {last['run']} over ({last['end']}, {last['points']} points)")
        return Phase(PLAYING)

    def resume(self):
        if self.review and not self.ev.over:
            self.ev.start_run()
        self.review = False

    def unit(self):
        return len(self.ev.results)

    def scores(self):
        if self.fmt == "standard":
            return {"A": float(self.ev.success())}
        return {"A": float(self.ev.total())}

    def continuous_score(self):
        """sport.toml [score] (from = "hook"): the event's points (format's rule), 0 if nothing landed."""
        return {self.cfg.side_of("A"): round(float(self.ev.total()), 6)}

    def tiebreaks(self):
        return []

    # ------------------------------------------------------------------ observation
    def observe(self, seat, query=None):
        ev, run = self.ev, self.ev.run
        cmd = run.cmd
        return {"run": run.number, "runs": ev.n_runs, "practice_runs": ev.f["practice"], "practice": ev.is_practice(run.number),
                "run_time_s": round(run.k * S.DT, 3), "run_over": bool(run.done), "run_end": run.reason or None,
                "ins": run.ins(),
                "command": {"nozzles": [round(float(v), 4) for v in cmd["u"]], "wheels": [round(float(v), 2) for v in cmd["wheels"]],
                            "steer": round(float(cmd.get("steer", 0.0)), 4),
                            "until_s": round(cmd["until"] * S.DT, 3)},
                "jumps_landed": sum(1 for j in run.jumps if j.mt["touchdown_t"] is not None),
                "skill_air": {"this_run": {k: round(v, 2) for k, v in self.skill_air.items()}, "runs": self.skill_air_runs},
                "results": [_public_result(r) for r in ev.results], "total": ev.total(), "level": self.level,
                "format": self.fmt, "event_over": ev.over}

    def cameras(self, seat, query=None):
        """A chase camera on a boom behind and above the car (its pose one step old: the INS estimate's latency)."""
        ins = self.ev.run.ins()
        p = np.array(ins["pos"])
        q = ins["quat"]
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        pos = p - CHASE["back"] * f + np.array([0, 0, CHASE["up"]])
        look = p + CHASE["ahead"] * f + np.array([0, 0, 0.5])
        return [{"name": "chase", "pos": pos.tolist(), "lookat": look.tolist(), "up": [0.0, 0.0, 1.0],
                 "fovy_deg": CHASE["fovy_deg"], "width": CHASE["width"], "height": CHASE["height"]}]

    def render_state(self):
        pos, quat = self.ev.run.render_pose()
        return {"qpos": [], "mocap_pos": np.round(pos, 5).ravel().tolist(), "mocap_quat": np.round(quat, 6).ravel().tolist()}

    def broadcast_frame(self):
        r = self.ev.run
        return {"q": np.round(r.d.qpos, 5).tolist(), "F": np.round(r.thr.F, 1).tolist(), "run": r.number}

    def final_fields(self):
        ev = self.ev
        return {"version": S.VERSION, "format": self.fmt, "level": self.level, "results": ev.results, "total": ev.total(),
                "skill_air_runs": self.skill_air_runs,
                "success": ev.success(), "event_over": ev.over, "n_jumps": len(ev.course["jumps"]),
                "final_hash": ev.run.state_hash()}


def _public_result(r):
    return {k: r[k] for k in ("run", "practice", "end", "fail", "points", "trick", "turns", "execution", "air_used_kg",
                              "air_left_kg", "air_start_kg", "air_by_nozzle_group_kg", "jumps") if k in r}


class ThrustLayer:
    """Low level (Agent as Robotics Engineer): the thrust command (valves and motors), checked against LOW_SCHEMA."""
    level = "low"
    worker = None
    delay_steps = 0

    def schema(self, match, seat):
        return LOW_SCHEMA

    def parse(self, seat, body, match, ctx):
        cmd = check_command(LOW_SCHEMA, body)
        if "entity" in cmd:
            raise Refused("the car takes no entity")
        if match is not None and (match.review or match.ev.over):
            raise Refused("the world is frozen", 409)
        return cmd

    def snapshot(self, seat, cmd, match, ordinal):
        return None

    def prepare(self, job):
        return None

    def lower(self, seat, cmd, prepared, match):
        return cmd, {}

    def reply(self, seat, cmd, info, match):
        return info


class SkillLayer:
    """High level (Agent as Athlete): the platform's skills (skills.Platform, one per seat and run). lower() hands the
    request to the platform and returns its thrust command now; tick() returns its command at every control step
    while the run is on (before any request the car stands still with every valve closed)."""
    level = "high"
    worker = None
    delay_steps = 0

    def __init__(self):
        self.plat: dict = {}

    def schema(self, match, seat):
        return HIGH_SCHEMA

    def _platform(self, seat, match):
        unit = match.unit()
        p = self.plat.get(seat)
        if p is None or p[0] != unit or p[2] is not match:
            p = self.plat[seat] = (unit, K.Platform(S.public_spec(match.ev.course)), match)
        return p[1]

    def parse(self, seat, body, match, ctx):
        cmd = check_command(HIGH_SCHEMA, body)
        if "entity" in cmd:
            raise Refused("the car takes no entity")
        if match is not None and (match.review or match.ev.over):
            raise Refused("the world is frozen", 409)
        return cmd

    def snapshot(self, seat, cmd, match, ordinal):
        return None

    def prepare(self, job):
        return None

    def _low(self, plat, match):
        run = match.ev.run
        u, w, st = plat.command(run.ins(), run.k * S.DT)
        return {"type": "thrust", "nozzles": [round(float(v), 6) for v in u], "wheels": [round(float(v), 4) for v in w],
                "duration": S.DT, "steer": round(float(st), 5)}

    def lower(self, seat, cmd, prepared, match):
        if not match.running():
            return {"type": "noop"}, {"skill": "not running"}
        plat = self._platform(seat, match)
        req = dict(cmd)
        if req["type"] == "line" and not req.get("on", True):
            req["y"] = None
        plat.request(req, match.ev.run.k * S.DT)
        return self._low(plat, match), {"skill": cmd["type"]}

    def tick(self, seat, match):
        if not match.running():
            return None
        plat = self._platform(seat, match)
        low = self._low(plat, match)
        match.skill_air = dict(plat.used)
        return low

    def reply(self, seat, cmd, info, match):
        return info


class StuntSport:
    name, protocol, revision, source_dirs, workers = "stuntcar", "realtime", "stuntcar-1+core-0.2", [HERE], ()

    def build(self, cfg):
        return Stunt(cfg)

    def action_layer(self, level):
        return SkillLayer() if level == "high" else ThrustLayer()

    def scene(self, cfg):
        from renderers.base import Scene
        return Scene(xml=S.scene_xml(C.generate(int(cfg.seed), level_of(cfg), fmt_of(cfg)), physics=False))

    def spec(self, cfg, seat, match):
        sp = S.public_spec(match.ev.course)
        out = {"simulator_version": sp.pop("version"), "stunt_timing": sp.pop("timing"), "stunt": sp,
               "level": match.level, "chase_camera": CHASE,
               "event_format": {"kind": match.fmt, "practice_runs": match.ev.f["practice"], "scored_runs": match.ev.f["scored"],
                                "rule": {"bigair": "the best scored run plus the best scored run of a different trick",
                                         "precision": "the best two scored runs", "slopestyle": "the best scored run (every jump of it scores)",
                                         "standard": "one run: success = a clean landing (execution >= 6) of the level's trick "
                                                     "(levels 3-4: a full roll)"}[match.fmt],
                                "success": S.SUCCESS.get(match.fmt)},
               "skills": {k: list(v) for k, v in HIGH_SCHEMA.items()}}
        if getattr(match, "reveal", False):              # experiment only (never in a task): the errors made public
            t = match.ev.run.thr
            out["revealed_errors"] = {"bias": [round(float(b), 5) for b in t.bias], "regulator_scale": round(t.reg_scale, 5)}
        return out

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "random": bp.Random}


SPORT = StuntSport()
