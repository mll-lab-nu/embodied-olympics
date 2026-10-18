"""drone: drone racing after FAI F9U on the v0.2 core (docs/framework_zh.md §4.2), revision 6 (race.py drone-race/6.0):
a 5-inch racing quadrotor with a Betaflight-like acro flight controller on an F9U-sized closed circuit (3 laps).
The four groups of contract ② (core/sport.py):

  world        Drone: one race.Event per match. The Event holds the current Heat, and a Heat holds one race.Race per
               seat, each in its own MuJoCo world (the drones cannot touch and no seat sees the other's drone); one
               control step = race.Heat.step() (every seat's world 10 ms, 5 physics substeps)
  actions      low (Agent as Robotics Engineer): {"type": "acro", throttle, rates [p, q, r], duration}, the flight
               controller's stick command, applied at the next control step; with the skill in the loop
               (sport.toml [modes.low.inloop]) the seat's `fly` calls are lowered by the player's own fly.py.
               high (Agent as Athlete): {"type": "fly", vx, vy, vz, yaw_rate, duration}, the platform's fly skill
               (flyskill.FlyController): lowered to an acro command now and, every 2 control steps, the layer's tick
               sends the controller's next acro command (logged like any other: the episode replays from the acro
               commands alone)
  referee      a unit = a round (format racing: 3 qualifying rounds, solo) or a heat (format duel: the first seat with
               2 heat wins, at most 5 heats, then the stated tiebreak chain of race.Event); the world freezes after
               every unit for the reviews
  observation  observe = the seat's own telemetry and the referee's calls (no gate, panel or shutter coordinate, no
               seed); cameras = the FPV camera on the seat's own drone CAMERA latency_steps (30 ms) ago, as a
               world-frame camera definition, drawn by the task's renderer from scene() (the course without any drone)
               and render_state() (the shutters as they were then)
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

import flyskill
import race as R
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, check_command, sha_json
from skill_api import CONTRACTS, FLY

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = {"type": "number"}
RMAX = R.FC["rate_max_rad_s"]
SCHEMA = {
    "acro": {
        "throttle": {**NUM, "min": 0.0, "max": 1.0, "doc": "collective: every motor's base ESC duty (0-1); thrust "
                                                          "~ duty^2 x (battery voltage / v_ref)^2"},
        "rates": {"type": "vector", "len": 3, "min": -RMAX[0], "max": RMAX[0], "unit": "rad/s",
                  "doc": f"body rates [roll, pitch, yaw] for the rate loop; |roll|, |pitch| <= {RMAX[0]:.4f}, "
                         f"|yaw| <= {RMAX[2]:.4f} rad/s (670 / 670 / 400 deg/s)"},
        "duration": {**NUM, "min": 0.01, "max": 1.0, "unit": "s",
                     "doc": "game seconds; then rates 0 and the throttle stays (sticks centred)"}},
    "noop": {},
}
HIGH_SCHEMA = FLY.request_schema()             # the skill API fly(vx, vy, vz, yaw_rate, duration) (skill_api.py)
TIEBREAKS = ("heat_wins", "most_heat_wins", "best_results", "last_heat_winner", "lot")
SEATS = ("A", "B")


def level_of(cfg) -> int:
    """The course level: the duel always flies level 2 (race.DUEL_LEVEL); the single format the task's level (1-3)."""
    if len(cfg.seats) == 2:
        return R.DUEL_LEVEL
    lv = int(cfg.level or 1)
    if lv not in R.LEVELS:
        raise ValueError("level must be 1, 2 or 3")
    return lv


def low_action(cmd) -> dict:
    return {"throttle": cmd["throttle"], "rates": list(cmd["rates"]), "duration": cmd["duration"]}


class Drone(MatchBase):
    def __init__(self, cfg):
        self.cfg, self.seats = cfg, tuple(cfg.seats)
        if len(self.seats) not in (1, 2) or (len(self.seats) == 2 and self.seats != ("A", "B")):
            raise ValueError("drone: one seat (A) or two (A, B)")
        self.duel = len(self.seats) == 2
        self.level = level_of(cfg)
        self.ev = R.Event(int(cfg.seed), self.level, self.seats)
        self.k, self.dt = 0, R.DT
        self.review = False

    # ------------------------------------------------------------------ world
    def step(self):
        if self.review or self.ev.over:
            raise RuntimeError("the world is frozen")
        heat = self.ev.heat
        before = {s: (r.passed, r.done) for s, r in heat.races.items()}
        heat.step()
        self.k += 1
        events = []
        for s, r in heat.races.items():
            events += [{"kind": "gate", "seat": s, "gate": g + 1, "number": g % r.n + 1, "t": r.gate_times[g]}
                       for g in range(before[s][0], r.passed)]
            if r.done and not before[s][1]:
                events.append({"kind": "flight_end", "seat": s, "reason": r.reason, "gates": r.passed})
        if heat.done:
            summary = self.ev.close_heat()
            self.review = not self.ev.over
            events.append({"kind": "heat", "number": summary["number"], "winner": summary["winner"]})
        return events

    def last_heat(self):
        return self.ev.closed_heats[-1] if self.ev.over else self.ev.heat

    def state_digest(self):
        races = {s: r.state_hash() for s, r in self.last_heat().races.items()}
        return sha_json({"races": races, "heats": self.ev.closed})

    def flying(self, seat) -> bool:
        return not (self.review or self.ev.over or self.ev.heat.races[seat].done)

    # ------------------------------------------------------------------ actions
    def schema(self, seat):
        return SCHEMA

    def apply(self, seat, cmd):
        heat = self.ev.heat
        if self.review or self.ev.over:
            return {"rejected": "the world is frozen"}
        if cmd.get("type") == "noop":
            return {"noop": True, "heat": heat.number}
        if heat.races[seat].done:
            return {"ignored": "your flight of this unit is over", "heat": heat.number}
        heat.act(seat, low_action(cmd))
        return {"applied_tick": heat.k, "heat": heat.number}

    # ------------------------------------------------------------------ referee
    def phase(self):
        if self.ev.over:
            return Phase(FINISHED, reason="match_over")
        if self.review:
            last = self.ev.closed[-1]
            return Phase(UNIT_OVER, review=self.seats, reason=f"heat {last['number']} over ({last['end']})")
        return Phase(PLAYING)

    def resume(self):
        self.review = False

    def unit(self):
        return len(self.ev.closed)

    def scores(self):
        if self.duel:
            return self.ev.wins()
        return {"A": self.ev.standing("A")["finished"]}

    def continuous_score(self):
        """sport.toml [score] (from = "hook"): the best flight's course progress in [0, 2]: an unfinished flight the
        share of the course's gate crossings it made, a finished one 1 + (time limit - time) / time limit."""
        limit = R.LEVELS[self.level]["limit"]
        out = {}
        for s in self.seats:
            best = 0.0
            for r in self.ev.flights(s):
                v = (1.0 + (limit - r["finish_time_s"]) / limit if r["finished"]
                     else r["gates_passed"] / r["gates_total"])
                best = max(best, v)
            out[self.cfg.side_of(s)] = round(best, 6)
        return out

    def tiebreaks(self):
        if not self.duel:
            return []

        def by(how):
            def rule(m):
                w, h = m.ev.duel_winner()
                return w if h == how else None
            return rule
        return [(name, by(name)) for name in TIEBREAKS]

    # ------------------------------------------------------------------ observation
    def observe(self, seat, query=None):
        heat, ev = self.ev.heat, self.ev
        race = heat.races[seat]
        st = race.status()
        out = {"heat": heat.number, "heat_tick": heat.k, "tick": st["tick"], "time_s": st["time_s"],
               "gates_passed": st["gates_passed"], "gates_total": st["gates_total"], "next_gate": st["next_gate"],
               "lap": st["lap"], "laps": st["laps"], "gate_times": st["gate_times"], "flight_over": st["done"],
               "flight_reason": st["reason"], "finished": st["finished"], "time_limit_s": st["time_limit_s"],
               "robot": st["robot"], "command": st["command"], "command_until_tick": st["command_until_tick"],
               "event_over": ev.over, "results": ev.flights(seat), "standing": ev.standing(seat),
               "level": self.level}
        if ev.closed:
            last = ev.closed[-1]
            out["last_heat"] = {"number": last["number"], "result": last["results"][seat]}
            if self.duel:
                other = "B" if seat == "A" else "A"
                out["last_heat"].update(winner=last["winner"], opponent_result=last["results"][other])
        if self.duel:
            other = "B" if seat == "A" else "A"
            w = ev.wins()
            out["heat_wins"] = {"you": w[seat], "opponent": w[other]}
        return out

    def cameras(self, seat, query=None):
        """The seat's FPV camera as it was CAMERA latency_steps control steps ago (race.Race.view)."""
        v = self.ev.heat.races[seat].view()
        c = R.CAMERA
        return [{"name": "fpv", "pos": v["pos"].tolist(), "lookat": (v["pos"] + v["forward"]).tolist(),
                 "up": v["up"].tolist(), "fovy_deg": c["fovy_deg"], "width": c["width"], "height": c["height"]}]

    def render_state(self):
        """The course scene has no drone (nq = 0); the shutters as the oldest kept view of the race that is furthest
        on saw them (the worlds that still fly share one clock)."""
        races = list(self.ev.heat.races.values())
        r = max(races, key=lambda x: float(x.data.time))
        return {"qpos": [], "mocap_pos": np.asarray(r.view()["mocap"]).ravel().tolist()}

    def spectator_state(self):
        """The replay video's state (core 0.2.28, spectators only): the shutters now and every seat's drone where it is
        (mocap bodies of plugin.DroneSport.spectator_scene, after the shutters)."""
        races = self.ev.heat.races
        r = max(races.values(), key=lambda x: float(x.data.time))
        pos = [np.asarray(r.data.mocap_pos).reshape(-1, 3)]
        quat = [np.array([[math.cos(h.gate.yaw / 2), 0.0, 0.0, math.sin(h.gate.yaw / 2)] for h in r.shutters]
                         ).reshape(-1, 4)]
        for s in self.seats:
            q = races[s].data.qpos
            pos.append(np.asarray(q[:3], float).reshape(1, 3))
            quat.append(np.asarray(q[3:7], float).reshape(1, 4))
        return {"qpos": [], "mocap_pos": np.vstack(pos).ravel().tolist(), "mocap_quat": np.vstack(quat).ravel().tolist()}

    def broadcast_frame(self):
        races = self.ev.heat.races
        first = races[self.seats[0]]
        extra = {"h": self.ev.heat.number, "m": np.round(first.data.mocap_pos, 4).ravel().tolist()}
        if self.duel:
            return {"q": [], "qA": np.round(races["A"].data.qpos, 5).tolist(),
                    "qB": np.round(races["B"].data.qpos, 5).tolist(), **extra}
        return {"q": np.round(first.data.qpos, 5).tolist(), **extra}

    def final_fields(self):
        summary = self.ev.summary()
        return {"version": R.VERSION, "kind": self.ev.kind, "level": self.level, "fingerprint": self.ev.fingerprint,
                "event": summary, "event_over": self.ev.over,
                "final_hash": {s: r.state_hash() for s, r in self.last_heat().races.items()}}


def _refuse_if_over(seat, match):
    if match.ev.heat.races[seat].done and not match.review:
        raise Refused("your flight of this unit is over; wait for the heat to end", 409)


class AcroLayer:
    """Low level (Agent as Robotics Engineer): the acro command, checked against SCHEMA and race.validate_action (the
    yaw rate's own limit); an act for a seat whose flight of this unit is over is refused (409)."""
    level = "low"
    worker = None
    delay_steps = 0

    def schema(self, match, seat):
        return SCHEMA

    def parse(self, seat, body, match, ctx):
        cmd = check_command(SCHEMA, body)
        if "entity" in cmd:
            raise Refused("the drone takes no entity")
        if cmd["type"] == "acro":
            try:
                R.validate_action(low_action(cmd))
            except (TypeError, ValueError) as exc:
                raise Refused(str(exc)) from exc
        if match is not None:
            _refuse_if_over(seat, match)
        return cmd

    def snapshot(self, seat, cmd, match, ordinal):
        return None

    def prepare(self, job):
        return None

    def lower(self, seat, cmd, prepared, match):
        return cmd, {}

    def reply(self, seat, cmd, info, match):
        return info


class FlyLayer:
    """High level (Agent as Athlete): the fly skill, our implementation flyskill.FlyController per seat. lower() sets
    the target and returns the controller's acro command now; tick() returns its next one every STEP_EVERY control
    steps while the seat flies (also before the first fly: the drone then holds zero velocity)."""
    level = "high"
    worker = None
    delay_steps = 0
    STEP_EVERY = 2

    def __init__(self):
        self.ctl: dict = {}

    def schema(self, match, seat):
        return HIGH_SCHEMA

    def _controller(self, seat, match):
        unit = match.unit()
        c = self.ctl.get(seat)
        if c is None or c[0] != unit:
            c = self.ctl[seat] = (unit, flyskill.FlyController(skill_spec()))
        return c[1]

    @staticmethod
    def state(seat, match):
        st = match.observe(seat)
        st["step"] = int(match.k)
        return st

    def parse(self, seat, body, match, ctx):
        cmd = check_command(HIGH_SCHEMA, body)
        if "entity" in cmd:
            raise Refused("the drone takes no entity")
        if match is not None:
            _refuse_if_over(seat, match)
        return cmd

    def snapshot(self, seat, cmd, match, ordinal):
        return None

    def prepare(self, job):
        return None

    def lower(self, seat, cmd, prepared, match):
        if not match.flying(seat):
            return {"type": "noop"}, {"fly": "not flying"}
        c = self._controller(seat, match)
        low = c.fly(cmd["vx"], cmd["vy"], cmd["vz"], cmd["yaw_rate"], cmd["duration"], self.state(seat, match))
        return low, {"fly_until_step": c.until}

    def tick(self, seat, match):
        if match.k % self.STEP_EVERY or not match.flying(seat):
            return None
        return self._controller(seat, match).step(self.state(seat, match))

    def reply(self, seat, cmd, info, match):
        return info


def skill_spec() -> dict:
    """What a fly implementation reads of the spec: the vehicle with its flight controller, and the control step."""
    return {"vehicle": {**R.VEHICLE, "flight_controller": R.FC}, "race_timing": {"control_dt_s": R.DT}}


def inloop_skill_spec() -> dict:
    """The spec a skill call gets in the match: the low level's public vehicle, camera, action and skill contract
    (nothing of the course)."""
    sp = R.Race(1, 1, 1).spec()
    return {"simulator_version": sp["version"], "race_timing": sp["timing"], "vehicle": sp["vehicle"],
            "camera": sp["camera"], "action": sp["action"], "skill_contract": FLY.describe()}


_INLOOP: dict = {}


def inloop_layer():
    """The low level with `fly` lowered by the player's own /app/output/skill/fly.py (skilleval/inloop.py,
    sport.toml [modes.low.inloop]) when the environment names a seat's skill, else None. Raw acro commands are
    refused while the seat's drone flies (the core skill cannot be bypassed); noop at any time."""
    if "layer" not in _INLOOP:
        from skilleval.inloop import layer_from_env
        _INLOOP["layer"] = layer_from_env(AcroLayer(), CONTRACTS, _decl(), spec=inloop_skill_spec, control_dt=R.DT,
                                          seats=SEATS, raw_allowed=lambda seat, m, cmd: not m.flying(seat))
    return _INLOOP["layer"]


def _decl() -> dict:
    import tomllib
    return tomllib.loads((Path(HERE) / "sport.toml").read_text())


def course_scene_xml(seed: int, level: int) -> str:
    """race.scene_xml (dressed: looks.py) of the event's course without the drone: the players' renderer draws the
    course and the shutters (mocap) only, so no seat ever sees a drone (the replay video: DroneSport.spectator_scene)."""
    gates = R.course(seed, level)
    return R.scene_xml(gates, R.panels_for(gates, seed, level), R.shutters_for(gates, seed, level, 1), drone=False,
                       dressed=True)


class DroneSport:
    name, protocol, revision, source_dirs, workers = "drone", "realtime", "drone-race-6+core-0.2", [HERE], ("render",)

    def build(self, cfg):
        return Drone(cfg)

    def action_layer(self, level):
        if level == "high":
            return FlyLayer()
        return inloop_layer() or AcroLayer()

    def scene(self, cfg):
        from renderers.base import Scene
        return Scene(xml=course_scene_xml(int(cfg.seed), level_of(cfg)))

    def spectator_scene(self, cfg):
        """The replay video's scene (core 0.2.28): the course the pilots see plus the drones (spectators only)."""
        from renderers.base import Scene
        seed, level = int(cfg.seed), level_of(cfg)
        gates = R.course(seed, level)
        return Scene(xml=R.spectator_scene_xml(gates, R.panels_for(gates, seed, level),
                                               R.shutters_for(gates, seed, level, 1), tuple(cfg.seats)))

    def spec(self, cfg, seat, match):
        """race.Race.spec(): the public geometry, vehicle and limits (no seed). Its "timing", "protocol" and "version"
        keys are renamed so that they do not shadow the core's /spec fields."""
        sp = match.ev.heat.races[seat].spec()
        sp.pop("protocol", None)
        out = {"simulator_version": sp.pop("version"), "race_timing": sp.pop("timing"), **sp}
        out["camera"]["world_definition"] = ("the `cameras` entry fpv is this camera's world pose 30 ms before /spec "
                                              "was read; it moves with the drone (use your own pose from the state)")
        out["fly"] = {"skill": "fly(vx, vy, vz, yaw_rate, duration)",
                      "high_level": "the platform's velocity controller (flyskill.py) on the acro flight controller: "
                                    "a new acro command every 20 ms; after the duration zero velocity and the heading "
                                    "held (it brakes; it does not hold a position)",
                      "low_level": "your own fly.py lowers each fly call (and step() every 20 ms) to acro commands "
                                   "(the skill in the loop)"}
        out["skill_contract"] = FLY.describe()
        if match.duel:
            out["event_format"] = {"kind": "duel", "heats_to_win": R.HEATS_TO_WIN, "max_heats": R.MAX_HEATS,
                                   "opponent": "the other seat flies the same course at the same time in its own "
                                               "world: no contact, not visible, no progress during a heat; heat "
                                               "results after each heat"}
        else:
            out["event_format"] = {"kind": "single", "rounds": R.ROUNDS,
                                   "rule": "qualifying rounds: the best round ranks; second and third best split ties"}
        return out

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "random": bp.Random}


SPORT = DroneSport()
