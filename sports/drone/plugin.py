"""drone: drone racing after FAI F9U on the v0.2 core (docs/ARCHITECTURE.md §2), revision 9 (race.py drone-race/8.0;
revision 8 = open robot control at the low level; 9 = the match's peer pilot, the failsafe, practice duels):
a 5-inch racing quadrotor with a Betaflight-like acro flight controller on an F9U-sized closed circuit (3 laps).
The four groups of contract ② (core/sport.py):

  world        Drone: one race.Event per match. The Event holds the current Heat. racing: a Heat holds one race.Race
               (one drone, its own world). duel, race, match: a Heat holds one shared race.Race world with every
               seat's drone (and the scripted pilot's, opponent_pilot.py, in the match): they can collide (race.Race.blame) and
               see each other. One control step = race.Heat.step() (10 ms, 5 physics substeps)
  actions      low (Agent as Robotics Engineer): {"type": "acro", throttle, rates [p, q, r], duration}, the flight
               controller's stick command, applied at the next control step, sent by the player's program at any
               time (open robot control, sport.toml [modes.low] official = "open"). The on-board controller of
               sport.toml [modes.low.inloop] (the player's own fly.py) is a diagnostic only: since fw-v1 the plugin
               does not wire it in (the in-loop tools and tests build skilleval.inloop's layer themselves).
               high (Agent as Athlete): {"type": "fly", vx, vy, vz, yaw_rate, duration}, the platform's fly skill
               (flyskill.FlyController): lowered to an acro command now and, every 2 control steps, the layer's tick
               sends the controller's next acro command (logged like any other: the episode replays from the acro
               commands alone)
  referee      a unit = a round (format racing: 3 qualifying rounds, solo) or a heat (duel and match: the first with
               2 heat wins, at most 5 heats, then the stated tiebreak chain of race.Event; race: 4 heats and F9U points,
               Match.ranking / Match.retire); mid-air collisions: fault calls, warnings, a restart before gate 1; the
               world freezes after every unit for the reviews
  observation  observe = the seat's own flight controller's telemetry (revision 14: IMU, attitude estimate, battery,
               rotors; no position or velocity) and the referee's calls (in flight the timing system's laps at gate 1
               and the count of gates passed in order with the next gate's number, IN_FLIGHT_TIMING; the other gates'
               times after the flight; no gate, panel or shutter coordinate, no seed); cameras = the FPV camera on the seat's own drone CAMERA latency_steps (30 ms) ago, as a
               world-frame camera definition, drawn by the task's renderer from scene() (racing: the course without any
               drone; the shared formats: the course and every drone in its seat's LED colour) and render_state() (the
               shutters and the drones as they were then)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

import flyskill
import race as R
from core import parity  # noqa: E402  (core 0.4.7: the peer pilot under the seat's timing)
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, check_command, sha_json
from skill_api import CONTRACTS, FLY

HERE = os.path.dirname(os.path.abspath(__file__))


def _jd(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)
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
TIEBREAKS = ("disqualification", "heat_wins", "most_heat_wins", "best_results", "last_heat_winner", "points",
             "seeding", "last_heat_placing", "lot")   # seeding: format heat only (revision 20, F9U C.6.4)
SEATS = ("A", "B", "C", "D")
KINDS = {"racing": "solo", "duel": "duel", "race": "race", "heat": "race", "match": "match"}
HEAT_SEATS = SEATS[:3]                         # format heat: three drones, the race kind's rules
# revision 17: the FPV camera moves with the drone, so /spec gives where it sits on the drone and no
# world pose (core 0.5.15 service.spec_cameras); before, /spec read Match.cameras() and gave the camera's true pose
MOUNT = {"body": "the drone", "position_m": list(R.CAMERA["body_position"]), "uptilt_deg": R.CAMERA["uptilt_deg"],
         "camera_to_body_rotation": R.CAM_TO_BODY.tolist(), "frame": "the drone's body frame (spec camera)"}


def kind_of(cfg) -> str:
    """The event kind of a format: racing = single (alone), duel (A, B), race (A-D), match (A against the scripted
    pilot); a format named otherwise by its seats (one: single, two: duel, four: race)."""
    k = KINDS.get(getattr(cfg, "format", None) or "")
    if k is None:
        k = {1: "solo", 2: "duel", R.HEAT_SEATS: "race", R.RACE_SEATS: "race"}.get(len(cfg.seats))
    if k is None:
        raise ValueError("drone: formats racing (A), duel (A, B), heat (A-C), race (A-D), match (A)")
    return k


MATCH_COURSE = {1: 1, 2: 3, 3: 3}   # format match (revision 10): the circuit each opponent level flies (L2, L3: level 3)


def level_of(cfg) -> int:
    """The course (circuit) level: duel and race always fly level 2 (race.DUEL_LEVEL); racing the task's (1-3);
    match the opponent level's circuit (MATCH_COURSE: L1 the level-1 circuit, L2 and L3 the level-3 circuit)."""
    if kind_of(cfg) in ("duel", "race"):
        pr = (getattr(cfg, "params", None) or {}).get("practice") or {}
        if pr.get("level") in R.LEVELS:
            return int(pr["level"])               # a practice world: its scene level
        screen = os.environ.get("RCB_SHARED_LEVEL")   # screening only (like RCB_DRILL): another circuit level for the
        if screen and int(screen) in R.LEVELS:        # shared formats' studies; the official tasks fly DUEL_LEVEL
            return int(screen)
        return R.DUEL_LEVEL
    lv = int(cfg.level or 1)
    if kind_of(cfg) == "match" and lv in MATCH_COURSE:
        return MATCH_COURSE[lv]
    if lv not in R.LEVELS:
        raise ValueError("level must be 1, 2 or 3")
    return lv


def opponent_level_of(cfg) -> int:
    """Format match: the opponent's level (1-3; its circuit: MATCH_COURSE)."""
    return int(cfg.level or 1)


IN_FLIGHT_TIMING = "count"  # revision 18 (11-02, DRONEGATES): during a flight the observation carries the race's
                           # timing system at the start / finish gate (lap, lap_times: each pass of gate 1) and the
                           # referee's count of the gates passed in order (gates_passed) with the next gate's number
                           # (next_gate), so a program that misses a gate knows it; the gate times of the other gates
                           # (gate_times) stay null until the flight is over. Information only: no position, no gate
                           # coordinate. "lap" (revisions 14-17): gates_passed and next_gate null in flight too;
                           # "gate": every per-gate call in flight (revision 13; tests only)


def low_action(cmd) -> dict:
    return {"throttle": cmd["throttle"], "rates": list(cmd["rates"]), "duration": cmd["duration"]}


class Drone(MatchBase):
    # The delta replies (core/wire.py): the lists inside `now` whose items never change once shown. The IMU history's
    # samples (race.py Race._imu_sample: [tick, gyro, accel, attitude, rotor], made once per 10 ms sample with
    # .tolist() and kept in Race.imu_hist until they leave the window, never written to again; telemetry() hands out
    # those very lists): a client that reads the wire gets each sample once (~31 of 32 per reply it already holds)
    wire_lists = (("robot", "imu", "gyro_rad_s"), ("robot", "imu", "accel_m_s2"), ("robot", "imu", "attitude_wxyz"),
                  ("robot", "imu", "rotor_speed_rad_s"))

    def __init__(self, cfg):
        self.cfg, self.seats = cfg, tuple(cfg.seats)
        self.kind = kind_of(cfg)
        want = {"solo": ("A",), "duel": ("A", "B"), "race": SEATS, "match": ("A",)}[self.kind]
        if self.kind == "race" and (getattr(cfg, "format", None) == "heat"
                                    or (cfg.format not in KINDS and len(self.seats) == R.HEAT_SEATS)):
            want = HEAT_SEATS
        if self.seats != want:
            raise ValueError(f"drone: format {cfg.format} has seats {', '.join(want)}")
        self.duel = self.kind == "duel"
        self.shared = self.kind != "solo"
        self.level = level_of(cfg)
        pilot = None
        self.opponent_level = None
        # core 0.4.7 (core/parity.py): the peer pilot plays under the seat's timing: its decisions take effect L
        # steps after the state they answer (core 0.5.0: no reaction delay D) and its camera image is the seat's, camera_latency_steps late
        timing = parity.seat_timing(cfg, _decl())
        self.D = timing.lead()                     # the seat's act lead L (the name D predates core 0.5.0)
        self.cam_latency = timing.latency("camera")
        if self.kind == "match":
            import opponent_pilot as OPPMOD
            self.opponent_level = opponent_level_of(cfg)
            pilot = (OPPMOD.PeerPilot(self.opponent_level, cfg.action_level, int(cfg.seed))
                   if self.opponent_level in OPPMOD.PEER else OPPMOD.ScriptedPilot(self.level))
        self.drill = os.environ.get("RCB_DRILL") or None   # a training-ground drill (drill.py), never a match
        if self.drill:
            import drill
            self.ev = drill.make_event(self.drill, cfg, self.level, self.seats, self.kind)
        else:
            self.ev = R.Event(int(cfg.seed), self.level, self.seats, self.kind, pilot, cfg.first)
        self.incidents_seen = 0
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
        if heat.world is not None:
            for inc in heat.world.incidents[self.incidents_seen:]:
                events.append({"kind": "midair", **inc})
            self.incidents_seen = len(heat.world.incidents)
        if heat.done:
            summary = self.ev.close_heat()
            self.incidents_seen = 0
            self.review = not self.ev.over
            events.append({"kind": "heat", "number": summary["number"], "winner": summary["winner"],
                           "end": summary["end"]})
        return events

    def last_heat(self):
        return self.ev.closed_heats[-1] if self.ev.over else self.ev.heat

    def state_digest(self):
        races = {s: r.state_hash() for s, r in self.last_heat().races.items()}
        return sha_json({"races": races, "heats": self.ev.closed})

    def flying(self, seat) -> bool:
        races = self.ev.heat.races
        return not (self.review or self.ev.over or seat not in races or races[seat].done)

    # ------------------------------------------------------------------ actions
    def schema(self, seat):
        return SCHEMA

    def apply(self, seat, cmd):
        heat = self.ev.heat
        if self.review or self.ev.over:
            return {"rejected": "the world is frozen"}
        if seat == R.OPP:                                 # the peer pilot's command (Match.platform_commands)
            return heat.pilot.apply(heat.world, cmd) if getattr(heat.pilot, "peer", False) else {"ignored": "no peer"}
        if cmd.get("type") == "noop":
            return {"noop": True, "heat": heat.number}
        if cmd.get("type") == "park":                     # the safe exit of a side that left (Match.failsafe)
            r = heat.races.get(seat)
            if r is not None and not r.done:
                r._finish("retired")
                if heat.world is not None:
                    r.done_tick = heat.world.tick
                    heat.world._park(r)
            return {"parked": True, "heat": heat.number}
        if seat not in heat.races or heat.races[seat].done:
            return {"ignored": "your flight of this unit is over", "heat": heat.number}
        heat.act(seat, low_action(cmd))
        return {"applied_tick": heat.k, "heat": heat.number}

    def failsafe(self, seat, mode="park"):
        """Core 0.4.0 (sport.toml [safe_action] on_exit = park): a side that left a match that goes on (format race)
        has its drone disarmed and taken off the course (it lies on the floor without contacts), at once."""
        r = self.ev.heat.races.get(seat)
        return {"type": "park"} if r is not None and not r.done else None

    def platform_commands(self, k, wait=True):
        """Core 0.4.1: the peer pilot's commands due at the boundary before step k (format match, opponent_pilot.PeerPilot),
        planned in its own process from its own observation and camera; recorded, so a replay applies them."""
        pilot = self.ev.pilot
        if not getattr(pilot, "peer", False) or self.review or self.ev.over:
            return []
        return pilot.due(self, int(k), bool(wait))

    def peer_init(self) -> dict:
        """What the peer pilot's process needs: the players' scene (its camera draws it as a player's does) and its
        /spec (the public geometry, vehicle, camera, start and other drones)."""
        from core.observe import players_scene
        return {"scene": players_scene(SPORT, str(Path(HERE) / "plugin.py"), self.cfg),
                "renderer": os.environ.get("RCB_RENDERER") or None,
                "spec": json.loads(json.dumps(SPORT.spec(self.cfg, R.OPP, self), default=_jd))}

    # ------------------------------------------------------------------ referee
    def phase(self):
        if self.ev.over:
            return Phase(FINISHED, reason="match_over")
        if self.review:
            last = self.ev.closed[-1]
            review = tuple(s for s in self.seats if s not in self.ev.retired)
            return Phase(UNIT_OVER, review=review, reason=f"heat {last['number']} over ({last['end']})")
        return Phase(PLAYING)

    def resume(self):
        self.review = False

    def unit(self):
        return len(self.ev.closed)

    def scores(self):
        if self.kind in ("duel", "match"):
            return {self.cfg.side_of(s) if s != R.OPP else s: v for s, v in self.ev.wins().items()}
        if self.kind == "race":
            pts = self.ev.points()
            return {s: -pts[s] for s in self.seats}          # F9U C.6.5.3: fewer points is better
        return {"A": self.continuous_score()["A"]}         # revision 16: the best round's course progress (F9U C.6.3 a)

    def ranking(self):
        """race: the classification (points, the last heat's placing, a seeded lot; then the retired seats)."""
        return self.ev.classification() if self.kind == "race" else None

    def retire(self, side, why):
        """race: a seat that never started or missed a review leaves the event; the others race on."""
        if self.kind != "race" or self.ev.over:
            return False
        done = self.ev.retire(side, why)
        races = self.ev.heat.races
        if done and side in races and not races[side].done:
            races[side]._finish("retired")
            races[side].done_tick = self.ev.heat.world.tick
            self.ev.heat.world._park(races[side])
        return done

    def continuous_score(self):
        """sport.toml [score] (from = "hook"): the best flight's course progress in [0, 2) (race.course_progress,
        revision 16): a finished flight 1 + (time limit - time) / time limit; an unfinished one its gate crossings in
        order plus at most half a crossing for an earlier time at its last gate, as a share of the 3 N + 1 crossings.
        Format racing: this is the score (Match.scores); the shared formats: the best counted heat's flight."""
        limit = R.LEVELS[self.level]["limit"]
        out = {}
        for s in self.seats:
            flights = (self.ev.flights(s) if not self.shared else
                       [h["results"][s] for h in self.ev.counted() if s in h["results"]
                        and not h["results"][s].get("disqualified")])
            best = max((R.course_progress(r, limit) for r in flights), default=0.0)
            out[self.cfg.side_of(s)] = round(best, 6)
        return out

    def tiebreaks(self):
        """One rulebook for the shared formats (each rule names the winner only where it decides): duel and match by
        Event.duel_winner(); race by its classification (Match.ranking gives the same winner): the only seat left
        running when the others retired ("disqualification"), fewer points, the better placing in the last counted
        heat, the seeded lot."""
        if self.kind not in ("duel", "match", "race"):
            return []

        def by(how):
            def rule(m):
                w, h = m.ev.duel_winner() if m.kind != "race" else m._race_decision()
                return w if h == how else None
            return rule
        return [(name, by(name)) for name in TIEBREAKS]

    def _race_decision(self):
        """race: (the winner, the rule that put it ahead of the next running seat), or (None, None) before the end."""
        ev = self.ev
        if not ev.over:
            return None, None
        cls = ev.classification()
        running = [s for s in cls if s not in ev.retired]
        if len(running) <= 1:
            return (cls[0] if cls else None), "disqualification"
        a, b = running[0], running[1]
        pts = ev.points()
        if pts[a] != pts[b]:
            return a, "points"
        if ev.seeded():                           # revision 20: format heat, the better seed (seat order)
            return a, "seeding"
        last = ev.counted()[-1]["placing"] if ev.counted() else []
        if a in last and b in last and last.index(a) != last.index(b):
            return a, "last_heat_placing"
        return a, "lot"

    # ------------------------------------------------------------------ observation
    def observe(self, seat, query=None):
        pr = (getattr(self.cfg, "params", None) or {}).get("practice") or {}
        if pr.get("opponent") in PP_KINDS and seat != pr.get("seat") and pr.get("mode") != "fair":
            # practice only: a practice player's drone (a seat you do not fly) reads its true state and the per-gate
            # calls (declared, sport.toml [devworld.practice_player]); your seat never does; the practice pilot's mode
            # fair (drone-race-19): the player's own telemetry, as yours
            out = self._observe(seat, truth=True)
            if pr.get("opponent") == PP_NAME:
                out["truth_world"] = self.truth_world(seat)   # drone-race-21: the practice racer's declared world truth
            return out
        return self._observe(seat)

    def truth_world(self, seat):
        """The practice racer's declared world truth (sport.toml [devworld.practice_player], drone-race-21;
        practice worlds only, its own drone's seat only, never a practising seat's observation): this heat's true
        course (gates: centre and yaw; panels: centre and yaw; shutters: gate number, amplitude, width, period, phase)
        and the other drones' true position and velocity (flying: not yet out of this heat)."""
        heat = self.ev.heat
        race = heat.races.get(seat)
        if race is None:
            return None
        w = race if isinstance(race, R.Race) else race.w   # racing: a world per seat; shared formats: one world
        others = []
        for s, c in heat.races.items():
            if s != seat and getattr(c, "w", None) is w:
                others.append({"seat": s, "position": c.pos().tolist(), "velocity": c.vel().tolist(),
                               "flying": not c.done})
        return {"gates": [{"center": g.center.tolist(), "yaw": float(g.yaw)} for g in w.gates],
                "panels": [{"center": p.center.tolist(), "yaw": float(p.yaw)} for p in w.panels],
                "shutters": [{"gate": int(h.gate.number), "amplitude": float(h.amplitude), "width": float(h.width),
                              "period": float(h.period), "phase": float(h.phase)} for h in w.shutters],
                "wind_mean_m_s": float(w.cfg["wind"]), "others": others}

    def _observe(self, seat, truth=False):
        """The seat's observation; truth=True (the platform's own controllers only: the high level's fly, the RL
        opponent of declared asymmetry DP2) adds nothing to a player's: the true rigid-body state replaces the
        sensors and the per-gate calls are always there."""
        heat, ev = self.ev.heat, self.ev
        race = heat.races.get(seat)
        if race is None:                                  # race: a retired seat (no drone in this heat)
            race = next(iter(heat.races.values()))
            st = {**race.status(), "done": True, "reason": "retired", "finished": False, "gates_passed": 0,
                  "gate_times": [], "next_gate": 1, "lap": 0, "robot": {}, "command": {}, "command_until_tick": 0}
        else:
            st = race.status(truth=truth)
        n = max(1, int(race.n))
        lap_times = [t for j, t in enumerate(st["gate_times"]) if j % n == 0]   # the passes of gate 1 (start / finish)
        flying = not st["done"] and not truth
        hide = flying and IN_FLIGHT_TIMING in ("lap", "count")         # the gate times of gates 2..N: after the flight
        hide_count = flying and IN_FLIGHT_TIMING == "lap"              # revisions 14-17: no count in flight either
        out = {"heat": heat.number, "heat_tick": heat.k, "tick": st["tick"], "time_s": st["time_s"],
               "gates_passed": None if hide_count else st["gates_passed"], "gates_total": st["gates_total"],
               "next_gate": None if hide_count else st["next_gate"], "lap": st["lap"], "lap_times": lap_times,
               "laps": st["laps"], "gate_times": None if hide else st["gate_times"], "flight_over": st["done"],
               "flight_reason": st["reason"], "finished": st["finished"], "time_limit_s": st["time_limit_s"],
               "robot": st["robot"], "command": st["command"], "command_until_tick": st["command_until_tick"],
               "event_over": ev.over, "results": ev.flights(seat), "standing": ev.standing(seat),
               "level": self.level}
        if ev.closed:
            last = ev.closed[-1]
            out["last_heat"] = {"number": last["number"], "end": last["end"],
                                "result": last["results"].get(seat)}
            if self.shared:
                out["last_heat"].update(placing=last["placing"], incidents=last["incidents"],
                                        results={s: r for s, r in last["results"].items() if s != seat})
                if self.kind in ("duel", "match"):
                    out["last_heat"]["winner"] = last["winner"]
        if self.shared:
            world = heat.world
            out["start_slot"] = heat.slots.get(seat)
            out["warnings"] = dict(ev.warnings)
            out["midair_this_heat"] = list(world.incidents)
            out["restart_of"] = heat.restart_of
            if self.kind in ("duel", "match"):
                other = [x for x in ev.sides if x != seat][0]
                w = ev.wins()
                out["heat_wins"] = {"you": w[seat], "opponent": w[other]}
            else:
                out["points"] = ev.points()
                out["retired"] = sorted(ev.retired)
        return out

    def cameras(self, seat, query=None):
        """The seat's FPV camera as it was CAMERA latency_steps control steps ago (race.Race.view)."""
        if seat not in self.ev.heat.races:
            return []                                     # race: a retired seat has no drone in this heat
        v = self.ev.heat.races[seat].view()
        c = R.CAMERA
        return [{"name": "fpv", "pos": v["pos"].tolist(), "lookat": (v["pos"] + v["forward"]).tolist(),
                 "up": v["up"].tolist(), "fovy_deg": c["fovy_deg"], "width": c["width"], "height": c["height"],
                 "mount": MOUNT}]                         # revision 17: it moves with the drone, /spec gives the mount only

    def render_state(self):
        """The players' scene has no physics bodies (nq = 0): the shutters, and in a shared format every drone (mocap
        bodies of race.players_scene_xml, after the shutters), as the oldest kept view (CAMERA latency_steps ago)."""
        heat = self.ev.heat
        if heat.world is None:
            races = list(heat.races.values())
            r = max(races, key=lambda x: float(x.data.time))
            return {"qpos": [], "mocap_pos": np.asarray(r.view()["mocap"]).ravel().tolist()}
        v = heat.world.views[0]
        return _mocap_state(heat.world, v["mocap"], v["drones"], self.drawn())

    def drawn(self):
        """The drones of the shared scenes, in body order (the seats, then the scripted pilot)."""
        return self.ev.sides

    def spectator_state(self):
        """The replay video's state (core 0.2.28, spectators only): the shutters now and every drone where it is
        (mocap bodies of plugin.DroneSport.spectator_scene, after the shutters): the shared world's drones (duel, race,
        match), or every seat's drone from its own world (racing)."""
        heat = self.ev.heat
        if heat.world is not None:
            w = heat.world
            now = {s: (w.data.qpos[c.qa:c.qa + 3].copy(), w.data.qpos[c.qa + 3:c.qa + 7].copy())
                   for s, c in w.crafts.items()}
            return _mocap_state(w, w.data.mocap_pos, now, self.drawn())
        races = heat.races                                # racing: one world per seat, drawn together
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
        heat = self.ev.heat
        if heat.world is not None:
            w = heat.world
            out = {"q": [], "h": heat.number, "m": np.round(w.data.mocap_pos, 4).ravel().tolist()}
            for s, c in w.crafts.items():
                out["q" + ("O" if s == R.OPP else s)] = np.round(w.data.qpos[c.qa:c.qa + 7], 5).tolist()
            return out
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
                "final_hash": {s: r.state_hash() for s, r in self.last_heat().races.items()},
                **({"drill": self.ev.drill_summary()} if self.drill else {})}


def _mocap_state(world, shutters, drones, order):
    """mocap_pos / mocap_quat for a shared scene: the shutters (yawed like their gates), then each drone of `order`
    absent from the heat (a retired seat) parked out of sight."""
    pos = [np.asarray(shutters, float).reshape(-1, 3)]
    quat = [np.array([[math.cos(h.gate.yaw / 2), 0.0, 0.0, math.sin(h.gate.yaw / 2)] for h in world.shutters]
                     ).reshape(-1, 4)]
    for s in order:
        p, q = drones.get(s, (np.array([0.0, 0.0, -5.0]), np.array([1.0, 0.0, 0.0, 0.0])))
        pos.append(np.asarray(p, float).reshape(1, 3))
        quat.append(np.asarray(q, float).reshape(1, 4))
    return {"qpos": [], "mocap_pos": np.vstack(pos).ravel().tolist(), "mocap_quat": np.vstack(quat).ravel().tolist()}


def _refuse_if_over(seat, match):
    races = match.ev.heat.races
    if (seat not in races or races[seat].done) and not match.review:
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
        """The platform's velocity controller (an automatic flight mode, D10) flies on the drone's true state: it is
        the platform's controller, never the player's observation."""
        st = match._observe(seat, truth=True)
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


def inloop_state(seat, match, cmd=None) -> dict:
    """The legacy skill-in-the-loop diagnostic's state (framework/skilleval/inloop.py layer_from_env state_of): the
    observation with the drone's true state, as the fly diagnostic gets it (the controller measured on an ideal
    estimate); no task wires the in-loop skill since fw-v1."""
    return match._observe(seat, truth=True)


def skill_spec() -> dict:
    """What a fly implementation reads of the spec: the vehicle with its flight controller, and the control step."""
    return {"vehicle": {**R.VEHICLE, "flight_controller": R.FC}, "race_timing": {"control_dt_s": R.DT}}


def inloop_skill_spec() -> dict:
    """The spec a skill call gets in the match: the low level's public vehicle, camera, action and skill contract
    (nothing of the course)."""
    sp = R.Race(1, 1, 1).spec()
    return {"simulator_version": sp["version"], "race_timing": sp["timing"], "vehicle": sp["vehicle"],
            "camera": sp["camera"], "action": sp["action"], "skill_contract": FLY.describe()}


_DECL: list = []


def _decl() -> dict:
    if not _DECL:
        import tomllib
        _DECL.append(tomllib.loads((Path(HERE) / "sport.toml").read_text()))
    return _DECL[0]


def course_scene_xml(seed: int, level: int, sides=None) -> str:
    """The players' scene. racing (sides None): race.scene_xml (dressed: looks.py) of the course without any drone.
    Shared formats: race.players_scene_xml, the course plus every drone in its seat's LED colour (mocap bodies; the
    pilots see each other, D5)."""
    gates = R.course(seed, level)
    panels, shutters = R.panels_for(gates, seed, level), R.shutters_for(gates, seed, level, 1)
    if sides is None:                         # revision 12: as the FPV cameras draw it (race.camera_lite)
        return R.camera_lite(R.scene_xml(gates, panels, shutters, drone=False, dressed=True))
    return R.camera_lite(R.players_scene_xml(gates, panels, shutters, tuple(sides)))


def _course_seed(cfg) -> int:
    """The seed of the course: the match seed, or under RCB_DRILL the drill circuit's (drill.py)."""
    if not os.environ.get("RCB_DRILL"):
        return int(cfg.seed)
    import drill
    return drill.course_seed(cfg, level_of(cfg))


def sides_of(cfg):
    """The drones of a shared format's scenes in body order (the seats, then the scripted pilot); None for racing."""
    k = kind_of(cfg)
    if k == "solo":
        return None
    return tuple(cfg.seats) + ((R.OPP,) if k == "match" else ())


OPPONENT_TEXT = {
    1: "L1 (seat 'opponent', yellow LEDs) on the level-1 circuit: the platform's camera reference program with your "
       "observation (its own flight controller's telemetry and FPV image: no position or velocity, which it estimates "
       "from its camera and IMU as you must), your action level and your act timing, no course or drone "
       "position; it maps the circuit on lap 1 and flies a racing line at 0.3 x the reference's cornering pace, at most "
       "5 m/s, leaving the start line 10 s late; it keeps clear of the drones it sees ahead (sport.toml D11)",
    2: "L2 (seat 'opponent', yellow LEDs) on the level-3 circuit: the platform's camera reference program with your "
       "observation, action level and act timing at the reference's own pace (at most 25 m/s, 0.5 s late); one "
       "declared asymmetry: it knows the true course (gates, panels, each heat's shutter timing) instead of mapping "
       "it (its own position and velocity it estimates from its camera and IMU, as you do); it sees your drone only through its camera and keeps clear of the drones it sees ahead (sport.toml D11)",
    3: "L3 (seat 'opponent', yellow LEDs) on the level-3 circuit: a racing policy trained with reinforcement learning "
       "in this simulator (PPO on progress toward the next gate, as the Swift drone-racing agent). It flies the "
       "engineer interface at either action level: acro commands (throttle and body rates within the flight "
       "controller's limits, 0.05 s each), one decision every 3 control steps taking effect as your acts do after the "
       "state it answers, from a process of its own. Declared asymmetries (sport.toml D11): it reads the true world state "
       "instead of a camera and an IMU: its own drone's true position, velocity and attitude, the true course (gates, panels, each heat's shutter timing) and "
       "your drone's true position and velocity (it passes and keeps clear of you); it leaves the start line at once",
}


class DroneSport:
    # revision: sport.toml [sport] revision, the one place it is bumped (final.json and the episode header carried a
    # hard-coded "drone-race-11+core-0.2" since revision 12; integration batch 2, 11-02, as stuntcar-12 did)
    name, protocol, source_dirs, workers = "drone", "realtime", [HERE], ("render",)
    revision = _decl()["sport"]["revision"]

    def build(self, cfg):
        return Drone(cfg)

    def action_layer(self, level):
        return FlyLayer() if level == "high" else AcroLayer()   # no on-board controller (fw-v1: the dormant
                                                                # skill-in-the-loop wiring removed)

    def scene(self, cfg):
        from renderers.base import Scene
        return Scene(xml=course_scene_xml(_course_seed(cfg), level_of(cfg), sides_of(cfg)))

    def spectator_scene(self, cfg):
        """The replay video's scene (core 0.2.28): the course the pilots see plus the drones (spectators only)."""
        from renderers.base import Scene
        seed, level = _course_seed(cfg), level_of(cfg)
        gates = R.course(seed, level)
        return Scene(xml=R.spectator_scene_xml(gates, R.panels_for(gates, seed, level),
                                               R.shutters_for(gates, seed, level, 1),
                                               sides_of(cfg) or tuple(cfg.seats)))

    def spec(self, cfg, seat, match):
        """race.Race.spec(): the public geometry, vehicle and limits (no seed). Its "timing", "protocol" and "version"
        keys are renamed so that they do not shadow the core's /spec fields."""
        races = match.ev.heat.races
        sp = races[seat].spec() if seat in races else match.ev.heat.races[next(iter(races))].spec()
        sp.pop("protocol", None)
        out = {"simulator_version": sp.pop("version"), "race_timing": sp.pop("timing"), **sp}
        out["fly"] = {"skill": "fly(vx, vy, vz, yaw_rate, duration)",
                      "high_level": "the platform's velocity controller (flyskill.py) on the acro flight controller: "
                                    "a new acro command every 20 ms; after the duration zero velocity and the heading "
                                    "held (it brakes; it does not hold a position)",
                      "low_level": "open robot control: your program sends acro commands through act at any time; "
                                   "the simulator runs none of your code (no on-board controller): your velocity "
                                   "loop, if any, runs in your own program"}
        out["skill_contract"] = FLY.describe()
        pr = (getattr(cfg, "params", None) or {}).get("practice") or {}
        if pr.get("opponent") == PP_PILOT and seat != pr.get("seat"):
            # practice only: the practice pilot's drone learns its mode (scene practice_player)
            out["practice_player"] = {"mode": pr.get("mode") or "strong"}
        elif pr.get("opponent") == PP_NAME and seat != pr.get("seat"):
            out["practice_player"] = {"mode": "racer"}
        if cfg.action_level == "low":
            out["skill_contract"]["status"] = ("low level: an optional diagnostic (the post-match test of your fly.py, "
                                               "reported separately, not scored), not a rule of the match")
        shared = ("all drones fly one world: they can collide, and each pilot's FPV image shows the others in "
                  "their seat's LED colour; a mid-air collision knocks both drones down (both flights end) and the "
                  "referee names the one at fault (placed last in the heat and warned; the third warning disqualifies "
                  "from the event): correcting a missed gate, slow in a gate's opening or exit, hovering on the course "
                  "(game spec rules: midair); both before gate 1: a start incident, nobody at fault, the heat restarts "
                  "once (it does not count, the restart does); hovering while another drone is held up behind you "
                  "blocks it (stopped, placed last, warned)")
        if match.kind in ("duel", "match"):
            out["event_format"] = {"kind": match.kind, "heats_to_win": R.HEATS_TO_WIN, "max_heats": R.MAX_HEATS,
                                   "start_slots": "heat 1 in seat order (A leftmost), heat 2 swapped, then a seeded lot",
                                   "airspace": shared}
            if match.kind == "match":
                olv = match.opponent_level or match.level
                lv = {"level": olv, "circuit_level": match.level}
                try:
                    import opponent_pilot as OPPMOD
                    lv.update({k: v for k, v in OPPMOD.PEER.get(olv, {}).items() if k != "weights"})
                except ImportError:                       # (the practice sandbox has no opponent_pilot.py)
                    pass
                out["event_format"]["opponent"] = OPPONENT_TEXT.get(olv, OPPONENT_TEXT[1])
                out["event_format"]["opponent_level"] = lv
        elif match.kind == "race":
            n = len(match.seats)
            shared_race = ("all drones fly one world: they can collide, and each pilot's FPV image shows the others in "
                           "their seat's LED colour; a mid-air collision knocks both drones down (both flights end, "
                           "each placed by its progress); incidental contact is not penalised (no fault, no warning), "
                           "but correcting a missed gate, slowing in a gate's opening or exit, hovering on the "
                           "course and cutting in on a drone beside or behind you are (the drone at fault is placed last and warned; game spec rules: midair); a "
                           "collision before gate 1 restarts the heat once (it does not count, the restart does); a "
                           "drone that blocks a gate or another drone is stopped, placed last and warned (the third "
                           "warning retires it)")
            seeding = ("format heat: seat A is the best seed of the time trial, then B, C (the competition runner "
                       "seats each heat in seeding order); a points tie goes to the better seed (F9U C.6.4)"
                       if n == R.HEAT_SEATS else
                       "the final: the heat winners on A, B, the heat seconds on C, D (each pair in time-trial order); "
                       "a points tie goes to the better placing in the last heat (F9U C.6.5.3)")
            out["event_format"] = {"kind": "race", "drones": n, "heats": R.race_heats(n),
                                   "points": "F9U C.6.5.3: " + ", ".join(str(i + 1) for i in range(n)) + " per "
                                   "place in each heat, fewer is better; ties by " + ("the seeding (seat order)"
                                   if n == R.HEAT_SEATS else "the last heat's placing") + ", then a seeded lot",
                                   "seeding": seeding, "event": ("time trial (format racing) ranks the entrants -> "
                                   "two snake-seeded heats of three (format heat) -> the first two of each fly the "
                                   "four-drone final (format race); the heat thirds are 5th and 6th"),
                                   "start_slots": "rotated by one slot per heat (every seat starts once from "
                                   "every slot)", "heat_end": f"every flight over, or {R.RACE_GRACE_S:g} s after the "
                                   "first finish (the others placed by progress)", "airspace": shared_race}
        else:
            out["event_format"] = {"kind": "solo", "rounds": getattr(match.ev, "rounds", R.ROUNDS),
                                   "rule": "qualifying rounds: the best round ranks; second and third best split ties"}
        return out

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "random": bp.Random}

    # ------------------------------------------------------------------ development world (D1, core/practice.py)
    def practice_config(self, cfg, seat, opponent, seed, scene):
        """The practice world of a drone task, on a circuit of the public generator (race.course) with the world seed
        PRACTICE_SEED0 + S, S in [0, 1 000 000): disjoint from the hidden official seeds (six digits, core/seeds.py
        SEED_RANGE), the public ones (1-3) and the training ground's fixed circuits. The circuit level is the task's
        (racing / match: RCB_LEVEL; duel / race: 2) unless scene {"level": 1 | 2 | 3} picks another level of the same
        generator (gates, wind and gusts, shutters, panels). Opponents (sport.toml [devworld] opponents_by_format):

          none   a solo time trial (format racing, seat A): 3 qualifying rounds, then the world is over (/new)
          practice_player the duel's shared world (seats A and B; heats until two wins, at most 5, mid-air collisions and the
                 referee's fault calls as in the duel): you fly your seat (format duel: your duel seat; format match:
                 A), the practice player (sport.toml [devworld.practice_player], its own container; since drone-race-21
                 the practice racer, the RL policy of practice_player/racer.py) the other drone; scene
                 {"first": "you" | "opponent"}: who starts from the left slot in heat 1 (default you)
          practice_pilot the same world against the scripted pilot of drone-race-19 (practice_player/partner.py, a variant
                 of the practice player); scene {"practice_player": "strong" (default) | "fair" | "moderate"}: its mode
          self   format duel only: the duel's world with both drones yours (acts {"A": [...], "B": [...]})

        Revision 20: formats heat and race against practice players: the format's own world (three or four drones,
        its heats, points and rules), you on your seat, the practice player of the opponent named (practice_player:
        the practice racer; practice_pilot: the scripted pilot, its mode by scene) on every other drone; scene
        {"first": "you" | "opponent"}: who starts from the leftmost slot in heat 1.

        No official opponent (the match's scripted pilot at any level) is ever a practice opponent (decided 10-21)."""
        if opponent in (None, "none"):
            kind = "none"
        elif opponent in (*PP_KINDS, "self"):
            kind = opponent
        else:
            raise Refused(f"drone practice opponents: none, {PP_NAME} (the practice racer, the default practice player) "
                          f"and {PP_PILOT} (formats duel, match, heat and race) and self (format duel)")
        own = kind_of(cfg)
        if kind == "self" and own != "duel":
            raise Refused("opponent self: format duel only (both drones yours)")
        if kind in PP_KINDS and own not in ("duel", "match", "race"):
            raise Refused(f"opponent {kind}: the shared worlds of formats duel, match, heat and race")
        if type(seed) is not int or not 0 <= seed < PRACTICE_SEEDS:
            raise Refused(f"seed must be an integer in [0, {PRACTICE_SEEDS})")
        scene = dict(scene or {})
        allowed = {"level"} | ({"first"} if kind != "none" else set()) | ({"practice_player"} if kind == PP_PILOT else set())
        bad = sorted(set(scene) - allowed)
        if bad:
            raise Refused(f"scene: unknown keys {bad} (only {', '.join(sorted(allowed))})")
        mode = scene.get("practice_player")
        if mode is not None and mode not in ("strong", "fair", "moderate"):
            raise Refused('scene practice_player must be "strong" (default), "fair" or "moderate"')
        level = scene.get("level", level_of(cfg))
        if type(level) is not int or level not in R.LEVELS:
            raise Refused("scene level must be 1, 2 or 3")
        from dataclasses import replace
        if kind == "none":
            return replace(cfg, format="racing", seats=("A",), sides=None, first="A", level=level,
                           seed=PRACTICE_SEED0 + seed)
        if own == "race" and kind in PP_KINDS:    # revision 20: formats heat and race, the format's own world (three or
            seats = HEAT_SEATS if cfg.format == "heat" else SEATS   # four drones), you on your seat, practice players
            me = seat if seat in seats else "A"   # (the strongest we have, scene practice_player) on all the others
            first = scene.get("first", "you")
            if first not in ("you", "opponent"):
                raise Refused("scene first must be you or opponent")
            lead = me if first == "you" else seats[(seats.index(me) + 1) % len(seats)]
            return replace(cfg, seats=tuple(seats), sides=None, first=lead, level=level, seed=PRACTICE_SEED0 + seed,
                           params={**(cfg.params or {}), "practice": {"opponent": kind, "seat": me, "level": level,
                                                                      **({"mode": mode} if mode else {})}})
        me = seat if own == "duel" and seat in ("A", "B") else "A"
        other = "B" if me == "A" else "A"
        first = scene.get("first", "you" if kind in PP_KINDS else "A")
        pick = {"you": me, "opponent": other} if kind in PP_KINDS else {"A": "A", "B": "B"}
        if first not in pick:
            raise Refused("scene first must be " + (" or ".join(pick)))
        return replace(cfg, format="duel", seats=("A", "B"), sides=None, first=pick[first], level=level,
                       seed=PRACTICE_SEED0 + seed,
                       params={**(cfg.params or {}), "practice": {"opponent": kind, "seat": me, "level": level,
                                                                  **({"mode": mode} if mode else {})}})

    def practice_scene(self, match, seat, scene):
        """/new scene: already applied by practice_config (the circuit level is part of the world's config)."""
        return None

    def practice_seats(self, cfg_practice, seat):
        """The seats the practising seat flies: the solo trial's only drone (A); against the practice player its own
        drone of the duel's world; opponent self both."""
        pr = (cfg_practice.params or {}).get("practice") or {}
        if pr.get("opponent") == "self":
            return ("A", "B")
        if pr.get("opponent") in PP_KINDS:
            return (pr["seat"],)
        return ("A",)

    def practice_set(self, match, seat, body):
        """/set: place the drone, hovering level (or at `speed` m/s along the gate's axis), either `back_m` before
        gate `gate` (1..N) of lap `lap` (1..3) on the gate's axis facing it, or at `pos` [x, y, z] (inside the safety
        line) with heading `yaw` (rad) and world velocity `vel`, the referee's next crossing `crossing` (1..3N+1;
        default: unchanged). The gates before it count as passed at the present time. The rotors spin at hover, the
        rate loop's memory is cleared, the acro command in force is the hover throttle with zero rates (until your next
        command; the failsafe disarms the drone 1.5 s after it ran out, race.FAILSAFE_S)
        and the camera's 30 ms history restarts at the new pose; `battery: "full"` also recharges
        the battery. The reply is {"ok": true} only (no gate or course coordinate; the observation is the match's)."""
        known = {"id", "gate", "lap", "back_m", "speed", "pos", "yaw", "vel", "crossing", "battery"}
        bad = sorted(set(body) - known)
        if bad:
            raise Refused(f"/set: unknown keys {bad} (gate, lap, back_m, speed | pos, yaw, vel, crossing; battery)")
        if match.ev.over:
            raise Refused("this practice world is over (3 rounds): open a new one with /new", 409)
        if not match.flying(seat):
            raise Refused("the drone is not flying now (between rounds): step once and set again", 409)
        heat = match.ev.heat
        world = heat.world or heat.races[seat]
        craft = world.crafts[seat if world.shared else "A"]
        n = world.n

        def num(key, lo, hi, default):
            v = body.get(key, default)
            if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
                raise Refused(f"{key} must be a number in [{lo}, {hi}]")
            return float(v)

        def vec(key, lim, default):
            v = body.get(key, default)
            if (not isinstance(v, list) or len(v) != 3
                    or any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > lim for x in v)):
                raise Refused(f"{key} must be a list of 3 numbers within +-{lim}")
            return np.asarray(v, float)

        if "gate" in body:
            if any(k in body for k in ("pos", "yaw", "vel", "crossing")):
                raise Refused("/set takes either gate (+ lap, back_m, speed) or pos (+ yaw, vel, crossing)")
            g_no, lap = body["gate"], body.get("lap", 1)
            if type(g_no) is not int or not 1 <= g_no <= n or type(lap) is not int or not 1 <= lap <= R.LAPS:
                raise Refused(f"gate must be 1..{n} and lap 1..{R.LAPS}")
            back = num("back_m", 1.0, 10.0, R.START_BACK)
            speed = num("speed", 0.0, 15.0, 0.0)
            g = world.gates[g_no - 1]
            pos, yaw, vel = g.center - back * g.normal, float(g.yaw), speed * g.normal
            passed = (lap - 1) * n + g_no - 1
        elif "pos" in body:
            if any(k in body for k in ("lap", "back_m", "speed")):
                raise Refused("lap, back_m and speed go with gate")
            pos = vec("pos", 1e3, None)
            b = R.BOUNDS
            if not all(b[a][0] + 0.3 < pos[i] < b[a][1] - 0.3 for i, a in enumerate(("x", "y", "z"))):
                raise Refused("pos must be at least 0.3 m inside the safety line (game spec arena)")
            yaw = num("yaw", -math.pi, math.pi, 0.0)
            vel = vec("vel", 15.0, [0.0, 0.0, 0.0])
            cr = body.get("crossing", craft.passed + 1)
            if type(cr) is not int or not 1 <= cr <= world.total:
                raise Refused(f"crossing must be 1..{world.total}")
            passed = cr - 1
        else:
            raise Refused("/set needs gate (1..N) or pos [x, y, z]")
        battery = body.get("battery", "keep")
        if battery not in ("keep", "full"):
            raise Refused("battery must be \"keep\" or \"full\"")
        place(world, craft, pos, yaw, vel, passed, battery == "full")
        return {"ok": True}

    def practice_truth(self, match, seat):
        """Package 1 (fully open practice; core/practice.py truth_of): a practice world's ground truth, never served in
        a match: the drone's rigid body (MuJoCo qpos: position, attitude quaternion w x y z; qvel: velocity, body
        rates), its rotors (omega rad/s, ESC duty), the battery (state of charge, terminal voltage, current, used mAh),
        the rate loop's integrator, the gust, the round and the gate crossings passed."""
        heat = match.ev.heat
        world = heat.world or heat.races.get("A") or next(iter(heat.races.values()))
        craft = world.crafts[seat if world.shared and seat in world.crafts else world.seats[0]]
        d, f = world.data, (lambda a: [float(x) for x in a])
        return {"drone": {"qpos": f(d.qpos[craft.qa:craft.qa + 7]), "qvel": f(d.qvel[craft.va:craft.va + 6]),
                          "omega": f(craft.omega), "duty": f(craft.duty), "rate_i": f(craft.rate_i),
                          "battery": {"soc": float(craft.soc), "v": float(craft.v_term), "current_a": float(craft.current),
                                      "used_mah": float(craft.used_mah)},
                          "passed": int(craft.passed), "done": bool(craft.done)},
                "gust": f(world.gust), "round": int(world.round_no), "t_sim": float(d.time)}


PRACTICE_SEED0 = 1_000_000        # the practice world's seed = PRACTICE_SEED0 + S (D1 spec §0.2)
PP_NAME = "practice_player"                  # sport.toml [devworld.practice_player]: the default practice player, since drone-race-21 the practice racer (practice_player/racer.py, PPTRAIN 11-02)
PP_PILOT = "practice_pilot"                  # its variant (core 0.5.17; drone-race-21): the scripted pilot of drone-race-19, modes strong / fair / moderate (practice_player/partner.py)
PP_KINDS = (PP_NAME, PP_PILOT)
PRACTICE_SEEDS = 1_000_000


def place(world, craft, pos, yaw, vel, passed, full_battery=False):
    """Practice only (DroneSport.practice_set; never in a match): a flying drone put at a pose with a velocity, its
    rotors at hover, the rate loop cleared, the hover throttle in force, `passed` crossings counted (the skipped ones
    at the present time) and the camera history restarted at the new pose."""
    import mujoco
    d, c = world.data, craft
    d.qpos[c.qa:c.qa + 3] = pos
    d.qpos[c.qa + 3:c.qa + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    d.qvel[c.va:c.va + 3] = vel
    d.qvel[c.va + 3:c.va + 6] = 0.0
    d.xfrc_applied[c.body] = 0.0
    if full_battery:
        c.soc = R.VEHICLE["battery"]["soc_start"]
        c.used_mah = 0.0
        c.v_term = R.ocv(c.soc)
    c.current = 0.0
    c.omega = np.full(4, R.W_HOVER)
    c.thrust = np.full(4, R.HOVER_THRUST)
    c.rate_i = np.zeros(3)
    c.duty = np.full(4, math.sqrt(R.HOVER_THRUST / c.max_thrust_now()))
    c.command = {"throttle": float(c.duty[0]), "rates": [0.0, 0.0, 0.0], "duration": 0.01}
    c.command_until = world.tick
    c.gate_times = (list(c.gate_times) + [float(d.time)] * passed)[:passed]
    c.passed = passed
    c.correcting, c.history, c.loiter = False, [], 0
    mujoco.mj_forward(world.model, world.data)
    c.reset_ahrs()
    world.views = [world._view()]


SPORT = DroneSport()
