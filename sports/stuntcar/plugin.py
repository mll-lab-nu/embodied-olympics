"""stuntcar: a rocket (cold-gas) stunt car, on the v0.2 core (docs/ARCHITECTURE.md §2). Design: reader doc
`stuntcar` (internal design notes). The four groups of contract ② (core/sport.py):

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
               air, the command in force, the referee's calls (results); cameras = the driver's camera, bolted to the
               car body at the driver's eye (stuntcar-16), drawn by the task's renderer from scene() and render_state()
"""
from __future__ import annotations

import math
import os

import numpy as np

import course as C
import skills as K
import stunt as S
from skill_api import CONTRACTS
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, check_command, sha_json

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = {"type": "number"}
LOW_SCHEMA = {
    "thrust": {
        "nozzles": {"type": "vector", "len": S.NN, "min": 0.0, "max": 1.0,
                    "doc": "valve openings 0-1 of the 10 nozzles in /spec nozzles order (" + ", ".join(n[0] for n in S.NOZZLES)
                           + "); the valves follow with 20 ms lag + 5 ms dead time"},
        "wheels": {"type": "vector", "len": 4, "min": -S.CAR["T_wheel_max"], "max": S.CAR["T_wheel_max"], "unit": "N m",
                   "doc": "motor torque of the wheels fl, fr, rl, rr (+ = forward); rear-wheel drive: fl and fr have no "
                          "motor (ignored), rl and rr up to this limit and above their base speed no more than the motor's "
                          "power (/spec stunt.car motor_power_W)"},
        "brake": {**NUM, "min": 0.0, "max": 1.0, "default": 0.0,
                  "doc": f"friction brakes on all four wheels, 0-1 of {S.CAR['T_brake_max']:.0f} N m per wheel (on top of the motors)"},
        "duration": {**NUM, "min": 0.01, "max": 1.0, "unit": "s",
                     "doc": "game seconds; then the safe state: every valve closes, the motors stop and the brakes go full on"},
        "steer": {**NUM, "min": -S.STEER_MAX, "max": S.STEER_MAX, "default": 0.0, "unit": "rad",
                  "doc": "front road-wheel angle (+ = left); holds until the next command"}},
    "noop": {},
}
HIGH_SCHEMA = {k: {f: dict(v) for f, v in c.args.items()} for k, c in CONTRACTS.items()}   # skill_api.py: one source
SEATS = ("A",)


def _modes_low():
    """sport.toml [modes.low] (the deliverable and the toolkit the low level's /spec names)."""
    import tomllib
    with open(os.path.join(HERE, "sport.toml"), "rb") as f:
        return ((tomllib.load(f).get("modes") or {}).get("low")) or {}
def _revision():
    """sport.toml [sport] revision: the one place it is bumped (stuntcar-12: final.json and the episode header carried
    a hard-coded "stuntcar-1+core-0.2" since revision 2)."""
    import tomllib
    with open(os.path.join(HERE, "sport.toml"), "rb") as f:
        return tomllib.load(f)["sport"]["revision"]


# stuntcar-16 (STUNTCAM 11-03: the camera is what the driver sees): the seat's camera is bolted to the car body at
# the driver's eye (left seat), looking forward along the body's x axis through the windshield; it turns with the body
# about every axis (no stabilisation) and its pose is the true body pose of the step it shows. 90 deg horizontal field
# (an onboard / FPV camera's; 73.7 deg vertical at 4:3), 320 x 240. Eye 1.15 m above the floor at rest (CG 0.48 m).
# Before: a chase camera on a boom behind the car (11 m back, 3.5 m up, following the INS estimate's heading).
ONBOARD = dict(x=-0.35, y=0.37, z=0.67, hfov_deg=90.0, width=320, height=240)
ONBOARD["fovy_deg"] = round(math.degrees(2 * math.atan(math.tan(math.radians(ONBOARD["hfov_deg"] / 2))
                                                          * ONBOARD["height"] / ONBOARD["width"])), 3)
# stuntcar-11: /spec gives the camera's mount, no world pose (core 0.5.15)
MOUNT = {"body": "the car body (rigid: it turns with the car in roll, pitch and yaw; no stabilisation)",
         "position_in_body_m": [ONBOARD["x"], ONBOARD["y"], ONBOARD["z"]],
         "position_frame": "the body frame (origin: the car's reference point, 0.48 m above the floor at rest; x forward, y left, z up): the driver's eye, left "
                           "seat, 1.15 m above the floor at rest",
         "looks_along": "body +x (forward, through the windshield)", "up": "body +z",
         "fov_deg": {"horizontal": ONBOARD["hfov_deg"], "vertical": ONBOARD["fovy_deg"]}}


def level_of(cfg) -> int:
    lv = int(cfg.level or 1)
    flat = (cfg.format if cfg.format in S.FORMATS else (cfg.params or {}).get("stunt_format")) in C.FLAT_FORMATS
    if lv not in (C.FLAT_LEVEL if flat else C.LEVEL):
        raise ValueError("level must be 1, 2 or 3" if flat else "level must be 1, 2, 3 or 4")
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
        self.trick_log = prm.get("practice_trick_log")   # practice worlds only (practice_config): every run's trick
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
        for i, j in enumerate(run.jumps):        # one airborne event per jump, once it is a jump (a start bounce that the
            if not getattr(j, "announced", False) and S.jump_confirmed(run, j):   # referee drops is none)
                j.announced = True
                events.append({"kind": "airborne", "run": run.number, "jump": i + 1, "t": round(j.airborne_t, 3)})
        for i, j in enumerate(run.jumps):
            if j.mt["touchdown_t"] is not None and (i >= len(before[1]) or before[1][i] is None):
                events.append({"kind": "touchdown", "run": run.number, "jump": i + 1, "t": round(j.mt["touchdown_t"], 3)})
        if run.crash and not before[2]:
            events.append({"kind": "crash", "run": run.number, "with": run.crash["with_"]})
        if run.done:
            res = self.ev.close_run()
            if self.trick_log:
                _log_trick(self.trick_log, self, res)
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
        self.ev.run.set_command(cmd["nozzles"], cmd["wheels"], cmd["duration"], cmd.get("steer", 0.0), brake=cmd.get("brake", 0.0))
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

    def failsafe(self, seat, mode: str = "hold"):
        """sport.toml [safe_action]: valves closed, motors off, brakes full on (the run then ends as the rules say)."""
        return {"type": "thrust", "nozzles": [0.0] * S.NN, "wheels": [0.0] * 4, "brake": 1.0, "duration": 1.0, "steer": 0.0}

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
        """The driver's camera (stuntcar-16): bolted to the car body at the driver's eye, its pose the true body pose of
        this step (the image shows the step it is taken at)."""
        run = self.ev.run
        p = np.array(run.d.xpos[run.bid], float)
        R = S.quat_mat(run.d.xquat[run.bid])
        eye = p + R @ np.array([ONBOARD["x"], ONBOARD["y"], ONBOARD["z"]])
        return [{"name": "driver", "pos": eye.tolist(), "lookat": (eye + 10.0 * R[:, 0]).tolist(), "up": R[:, 2].tolist(),
                 "fovy_deg": ONBOARD["fovy_deg"], "width": ONBOARD["width"], "height": ONBOARD["height"], "mount": MOUNT}]

    def render_state(self):
        run = self.ev.run
        pos, quat = run.render_pose()
        # stuntcar-24: every picture shows the thrust plumes (renderers' "markers"); "thrust" = each nozzle's thrust
        # fraction, in the order of stunt.NOZZLES
        return {"qpos": [], "mocap_pos": np.round(pos, 5).ravel().tolist(), "mocap_quat": np.round(quat, 6).ravel().tolist(),
                "thrust": run.thrust_fractions(), "markers": run.plume_markers()}

    def broadcast_frame(self):
        r = self.ev.run
        return {"q": np.round(r.d.qpos, 5).tolist(), "F": np.round(r.thr.F, 1).tolist(), "run": r.number}

    def final_fields(self):
        ev = self.ev
        return {"version": S.VERSION, "format": self.fmt, "level": self.level, "results": ev.results, "total": ev.total(),
                "skill_air_runs": self.skill_air_runs,
                "success": ev.success(), "event_over": ev.over, "n_jumps": len(ev.course["jumps"]),
                "final_hash": ev.run.state_hash()}


PRACTICE_TRICK_LOG = "/app/output/.practice_tricks.jsonl"   # the seat's output volume (kept in the Run's evidence)


def _log_trick(path, match, res):
    """Practice worlds only: one line per finished run (wall time, the trick's signature, points, failure) for the
    post-match analysis (screen/trick_analysis.py); best effort, never part of a match or its digest."""
    import json
    import time
    j = (res.get("jumps") or [{}])[0]
    row = {"t": round(time.time(), 3), "seed": match.ev.seed, "format": match.fmt, "level": match.level, "run": res["run"],
           "trick": j.get("trick") or res.get("trick"), "points": res.get("points"), "fail": res.get("fail"),
           "rot_deg": j.get("rot_deg"), "rise_m": j.get("rise_m"), "airtime_s": j.get("airtime_s"),
           "content": {k: (j.get("content") or {}).get(k) for k in ("turns", "reversals", "axis_changes", "combo_turns")},
           "holds": len((j.get("content") or {}).get("holds") or [])}
    try:
        with open(path, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
    except OSError:
        pass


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
    name, protocol, revision, source_dirs, workers = "stuntcar", "realtime", _revision(), [HERE], ()

    def build(self, cfg):
        return Stunt(cfg)

    def action_layer(self, level):
        return SkillLayer() if level == "high" else ThrustLayer()

    def scene(self, cfg):
        """The players' scene (the driver's camera): stuntcar-16, the onboard look (stunt.scene_xml onboard=True)."""
        from renderers.base import Scene
        return Scene(xml=S.scene_xml(C.generate(int(cfg.seed), level_of(cfg), fmt_of(cfg)), physics=False, onboard=True))

    def spectator_scene(self, cfg):
        """The replay video's scene (core 0.2.28): the course as before stuntcar-16, the reflective floor included."""
        from renderers.base import Scene
        return Scene(xml=S.scene_xml(C.generate(int(cfg.seed), level_of(cfg), fmt_of(cfg)), physics=False))

    def spec(self, cfg, seat, match):
        sp = S.public_spec(match.ev.course)
        out = {"simulator_version": sp.pop("version"), "stunt_timing": sp.pop("timing"), "stunt": sp,
               "level": match.level, "onboard_camera": {k: ONBOARD[k] for k in ("hfov_deg", "fovy_deg", "width", "height")},
               "event_format": {"kind": match.fmt, "practice_runs": match.ev.f["practice"], "scored_runs": match.ev.f["scored"],
                                "rule": {"bigair": "the best scored run plus the best scored run of a different trick",
                                         "precision": "the best two scored runs", "slopestyle": "the best scored run (every jump of it scores)",
                                         "standard": "one run: success = a clean landing (execution >= 6) of the level's trick "
                                                     "(levels 3-4: a full roll)",
                                         "trick": "up to two scored jumps count, each its points x novelty (as trickopen); "
                                                  "points = the degree of difficulty measured from the attitude trajectory in the "
                                                  "air (stunt.scoring; flight_content, trick_difficulty) x execution (10 minus the "
                                                  "landing deductions)",
                                         "trickopen": "the FIS Big Air rule: the best two scored jumps of different tricks count; "
                                                      "\"different\" is judged by novelty: the counted pair is the one with the "
                                                      "highest points(A) + points(B) x novelty(B vs A), novelty = min(1, max(0.1, "
                                                      "d / 0.4)), d = the trajectory distance between the two (a near-duplicate "
                                                      "counts 10 %); with one landed jump, its points; points per run as in trick",
                                         "distanceflight": "the longest clean scored jump: the distance in metres from the take-off line "
                                                     "to the first touchdown (the car's centre of mass); a take-off past the line, a "
                                                     "failed landing, a sink above 3 m/s or no stop before the stop line scores 0"}[match.fmt],
                                **({"success": "a clean landing (execution >= 6) of the level's trick"}
                                   if match.fmt == "standard" else
                                   {"objective": "score as high as possible: maximize your total score; there is no target "
                                                 "to stop at"})},
               "skills": {k: list(v) for k, v in HIGH_SCHEMA.items()}}
        lo = _modes_low()
        if cfg.action_level == "low" and lo:              # the skill API to implement, the deliverable, the toolkit
            out["skill_contract"] = {k: c.describe(lo["deliverable"]) for k, c in CONTRACTS.items()}
            out["toolkit"] = {"manifest": lo["toolkit_path"], "practice_requests": lo["cases"]["practice_path"],
                              "tools": lo["tools"], "forbidden": lo["forbidden"]}
        else:
            out["skill_contract"] = {k: c.describe() for k, c in CONTRACTS.items()}
        if getattr(match, "reveal", False):              # experiment only (never in a task): the errors made public
            t = match.ev.run.thr
            out["revealed_errors"] = {"bias": [round(float(b), 5) for b in t.bias],
                                      "regulator_scale": {c: round(v, 5) for c, v in t.reg_scale.items()}}
        return out

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Oracle, "random": bp.Random}       # Oracle: Reference / LowReference / FlatReference

    # ------------------------------------------------------------------ the practice world (core/practice.py hooks)
    def practice_config(self, cfg, seat, opponent, seed, scene):
        """The default practice cfg (core/practice.py default_config) plus the practice trick log: a practice world
        appends every finished run's trick to PRACTICE_TRICK_LOG (the seat's /app/output) for the analysis."""
        import dataclasses
        from core.practice import default_config
        cfg_p = default_config(cfg, seat, opponent, seed, scene)
        if scene and isinstance(scene, dict) and scene.get("level"):
            cfg_p = dataclasses.replace(cfg_p, level=int(scene["level"]))
        elif cfg_p.level is None:
            cfg_p = dataclasses.replace(cfg_p, level=cfg.level)
        return dataclasses.replace(cfg_p, params={**(cfg_p.params or {}), "practice_trick_log": PRACTICE_TRICK_LOG})

    def practice_set(self, match, seat, body):
        """sport.toml [devworld] set: put the car at a chosen state in the practice world's current run (pos, vel,
        quat, omega = body rates; fill_bar refills both tanks to that pressure)."""
        run = match.ev.run
        if not match.running():
            return {"ok": False, "error": "the run is over: step on to the next run first"}
        d = run.d
        if "pos" in body:
            pos = [float(v) for v in body["pos"]]
            if len(pos) != 3 or not (0.3 <= pos[2] <= 40.0) or abs(pos[1]) > 30.0:
                return {"ok": False, "error": "pos: [x, y, z] with 0.3 <= z <= 40 m and |y| <= 30 m"}
            d.qpos[0:3] = pos
        if "quat" in body:
            q = np.array([float(v) for v in body["quat"]])
            if len(q) != 4 or np.linalg.norm(q) < 1e-6:
                return {"ok": False, "error": "quat: [w, x, y, z]"}
            d.qpos[3:7] = q / np.linalg.norm(q)
        if "vel" in body:
            d.qvel[0:3] = [float(v) for v in body["vel"]]
        if "omega" in body:
            d.qvel[3:6] = [float(v) for v in body["omega"]]
        if "fill_bar" in body:
            fb = float(body["fill_bar"])
            if not 0.0 <= fb <= S.P_RATED / 1e5:
                return {"ok": False, "error": f"fill_bar: 0-{S.P_RATED / 1e5:.0f}"}
            fresh = S.Tanks.at_pressure(fb, run.cond["T_fill"])
            for c, t in fresh.by.items():
                run.tank.by[c].m0 = run.tank.by[c].m = t.m
            run.tank.m0 = fresh.m0
        import mujoco
        mujoco.mj_forward(run.m, d)
        run.ins_hist = [run._ins_sample()]
        return {"ok": True}

    def practice_truth(self, match, seat):
        """The open practice package: the practice world's true car state and this world's hidden nozzle errors."""
        run = match.ev.run
        d, t = run.d, run.thr
        return {"pos": np.round(d.qpos[0:3], 5).tolist(), "quat": np.round(d.qpos[3:7], 6).tolist(),
                "vel": np.round(d.qvel[0:3], 5).tolist(), "omega_body": np.round(d.qvel[3:6], 5).tolist(),
                "air_kg": {c: round(tk.m, 3) for c, tk in run.tank.by.items()},
                "nozzle_thrust_bias": [round(float(b), 5) for b in t.bias],
                "nozzle_direction": [[round(float(v), 5) for v in r] for r in t.dir_true],
                "regulator_scale": {c: round(v, 5) for c, v in t.reg_scale.items()},
                "conditions": {k: (list(v) if isinstance(v, tuple) else v) for k, v in run.cond.items()}}


SPORT = StuntSport()
