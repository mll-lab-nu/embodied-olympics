"""racing_full: full-size autonomous racing after A2RL and the Indy Autonomous Challenge on the v0.2 core.

  world        RacingFullMatch: one world.World per match; one control step = World.step() (10 ms, 5 physics substeps)
  actions      one level, drive-by-wire as the real autonomy interface: {"type": "drive", throttle, brake, steer,
               gear} held until replaced, or {"type": "none"} (no throttle, full brake, straight, same gear)
  referee      a unit = a run (time_trial: two timed laps) or an attempt (passing: the scripted defender); the world
               freezes after each unit for the review
  observation  observe = the car's own sensors (a GNSS/INS fix with noise, wheel speeds, engine, applied commands),
               lap timing and race control (flag, yellow sector, calls); no other car, no seed. cameras = the onboard
               camera (front, or rear) or the broadcast chase camera, as world-frame definitions drawn by the task's
               renderer from scene() and render_state() (qpos and the mocap wheels).
"""

from __future__ import annotations

import math
import os
import tomllib

import numpy as np

import car as C
import grandprix as GP
import spectator_view as SV
import world as WD
from core import parity  # core 0.4.7: the platform opponent under the seat's timing
from core.sport import FINISHED, PLAYING, UNIT_OVER, LowLayer, MatchBase, Phase, Refused, check_command

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("LP_NUM_THREADS", "4")          # Mesa llvmpipe threads per render worker (see sports/racing)
DECL = tomllib.loads(open(os.path.join(HERE, "sport.toml"), "rb").read().decode())
REVISION = DECL["sport"]["revision"]
OPP = "opponent"
P = C.derived(C.PARAMS)
SCHEMA = {
    "drive": {
        "throttle": {"type": "number", "min": 0.0, "max": 1.0, "doc": "accelerator pedal 0-1 (engine torque share)"},
        "brake": {"type": "number", "min": 0.0, "max": 1.0, "doc": "brake pressure 0-1 of the maximum"},
        "steer": {"type": "number", "min": -P["steer_max"], "max": P["steer_max"], "unit": "rad",
                  "doc": "road-wheel steering angle, positive turns left (the actuator moves at most %.2f rad/s)" % P["steer_rate"]},
        "gear": {"type": "integer", "min": 1, "max": len(P["gears"]), "doc": "target gear; the box shifts one gear at a time"},
    },
    "none": {},
}
FWD = ((0.0, -1.0, 0.0), (math.sin(math.radians(C.FRONT_CAM["pitch_deg"])), 0.0, math.cos(math.radians(C.FRONT_CAM["pitch_deg"]))))
MOUNTS = {   # body frame (origin at the centre of gravity, 0.30 m above the road): position, image right, image up
    "front": (C.FRONT_CAM["pos"], *FWD),
    "rear": ((-0.62, 0.0, 0.72), (0.0, 1.0, 0.0), (-math.sin(math.radians(2.0)), 0.0, math.cos(math.radians(2.0)))),
    "chase": (C.CHASE_CAM["pos"], (0.0, -1.0, 0.0), (math.sin(math.radians(C.CHASE_CAM["pitch_deg"])), 0.0,
                                                     math.cos(math.radians(C.CHASE_CAM["pitch_deg"])))),
}
INS_NOISE = dict(pos_m=0.02, vel_m_s=0.03, yaw_rad=0.002, yaw_rate_rad_s=0.003, acc_m_s2=0.05)


def config_of(cfg) -> dict:
    seats = tuple(cfg.seats)
    fmt = cfg.format or "time_trial"
    if fmt in GP.FIELDS:                              # racing-full-5: six cars, one world (grandprix.py); racing-full-5.6:
        field_seats = GP.FIELDS[fmt]                  # race7, the same race with seven cars
        if seats != field_seats:
            raise ValueError(f"racing_full {fmt}: seats {', '.join(field_seats)}")
        params = getattr(cfg, "params", None) or {}
        laps = int(params.get("laps", GP.RACE_LAPS))
        if not 1 <= laps <= GP.RACE_LAPS:
            raise ValueError(f"race laps 1-{GP.RACE_LAPS}")
        pr = params.get("practice") or {}            # a practice world (practice_config): who drives, which cars run
        field = tuple(pr.get("field") or field_seats)
        return dict(seed=int(cfg.seed), fmt=fmt, level=0, grid=race_grid(cfg), laps=laps, field=field,
                    practice=dict(pr) if pr else None)
    pr = ((getattr(cfg, "params", None) or {}).get("practice") or None) if fmt in ("time_trial", "passing") else None
    if pr:                                            # B13 (11-04): a practice world (practice_config): car A alone,
        if seats not in (("A",), ("A", "B")):         # or A and car B (the practice player's or yours)
            raise ValueError("racing_full practice world: seats A, or A and B")
    elif seats != ("A",):
        raise ValueError("racing_full: one seat A (time_trial; passing against the scripted defender), six for race")
    if fmt not in ("time_trial", "passing"):
        raise ValueError("racing_full formats: time_trial, passing, race, race7")
    level = int(cfg.level or 1)
    if level not in (1, 2, 3):
        raise ValueError("level must be 1-3")
    out = dict(seed=int(cfg.seed), fmt=fmt, level=level)
    if pr:
        out["field"] = seats
        out["practice"] = dict(pr)
    return out


def series_race(seats=GP.SEATS) -> int:
    """This race's place in a persistent series: the Runner's continuity (core.taskspec.fixture: each seat's carry_in
    position, 1-based); 1 for race 1 of a series and for a fresh match."""
    from core import taskspec
    c = taskspec.fixture(seats).get("continuity") or {}
    if c.get("mode") != "persistent":
        return 1
    return max([int(x.get("position") or 1) for x in (c.get("carry_in") or {}).values() if isinstance(x, dict)] or [1])


def race_grid(cfg) -> tuple:
    """The race's grid, pole first (racing-full-5.2, the review of 11-05 item 5; before, the grid was the seat order
    and the lot of race 1 was drawn only in the tests): params.grid when given (a practice world, stage 4's series);
    else, in race 2 or later of a persistent series, the seat order (grand_prix@1 seats the previous race's finishing
    order, the winner in seat A); else (a fresh race, race 1 of a series) a lot drawn from the match seed
    (grandprix.grid_lot). The grid is written into the match configuration's params (the episode header), so a
    replay builds the same grid without the Runner's continuity."""
    params = cfg.params if isinstance(getattr(cfg, "params", None), dict) else {}
    seats = GP.FIELDS[cfg.format]                     # race: A-F, race7: A-G (the same lot over its field)
    if params.get("grid"):
        return GP.grid_order(params, seats)
    grid = seats if series_race(seats) > 1 else GP.grid_lot(cfg.seed, seats)
    if isinstance(getattr(cfg, "params", None), dict):
        cfg.params["grid"] = list(grid)
    return grid


def camera_of(query) -> str:
    if not query:
        return "front"
    if set(query) - {"camera"} or query.get("camera", "front") not in MOUNTS:
        raise Refused('observation query: {"camera": "front"} (default), {"camera": "rear"} or {"camera": "chase"}')
    return query.get("camera", "front")


def mount_camera(w, seat, name):
    off, x, y = (np.asarray(v, float) for v in MOUNTS[name])
    y = y - (y @ x) * x
    y /= np.linalg.norm(y)
    fwd = -np.cross(x, y)
    c = w.cars[seat]
    rot = np.asarray(w.data.xmat[c.bid]).reshape(3, 3)
    pos = np.asarray(w.data.xpos[c.bid]) + rot @ off
    fovy = C.CHASE_CAM["fovy"] if name == "chase" else WD.CAM_FOVY
    # D1.2 (core 0.5.14 / 0.5.15 service.spec_cameras): the camera moves with the car, so it declares its mount and
    # /spec never shows its world pose (that pose is the car's true one, which the observation gives only as a noisy
    # INS fix); the renderer still gets pos / lookat / up
    return {"name": name, "pos": pos.tolist(), "lookat": (pos + rot @ fwd).tolist(), "up": (rot @ y).tolist(),
            "fovy_deg": fovy, "width": WD.CAM_W, "height": WD.CAM_H, "mount": mount_of(name)}


def mount_of(name) -> dict:
    """Where camera `name` sits on the car (the same numbers as /spec camera.mounts)."""
    pos, right, up = MOUNTS[name]
    return {"body": "your car", "position_m": [float(v) for v in pos], "image_right": [float(v) for v in right],
            "image_up": [float(v) for v in up],
            "frame": "the car's body frame: origin at the centre of gravity, x forward, y left, z up"}


RACE_MARKS = {"finished": "fin", "retired": "out", "dsq": "out"}   # the broadcast tower's marks (spectator_view.py)
UNIT_LAPS = WD.DEF_LAPS              # the broadcast lap counter's total in time_trial (a run: two timed laps) and passing
#                                      (the defender's two laps)


def car_pose(w, s):
    """(x, y, yaw) of car s of a world.World (the broadcast view)."""
    c = w.cars[s]
    R = w.data.xmat[c.bid].reshape(3, 3)
    return float(w.data.xpos[c.bid, 0]), float(w.data.xpos[c.bid, 1]), math.atan2(R[1, 0], R[0, 0])


def public_result(r):
    return {k: v for k, v in r.items()}


class RacingFullMatch(MatchBase):
    def __init__(self, cfg):
        self.cfg = cfg
        self.config = config_of(cfg)
        # re-test only (run parameter own_status, RO_PARAMS {"own_status": true}): the seat's own state also carries
        # `status` as the race API gives it (running | finished | retired), as the racing time-trial rows of the
        # Checkpoint Evaluation ran; unset or false (every released task): the observation exactly as before
        self.own_status = (getattr(cfg, "params", None) or {}).get("own_status") is True
        if self.config["fmt"] in GP.FIELDS:           # racing-full-5: the six-car race (RaceMatch); 5.6: race7
            raise TypeError("build the race with RaceMatch")
        self.seats = ("A",)
        timing = parity.seat_timing(cfg, DECL)
        # racing-full-4 (core 0.5.6, framework v0.1 rule 1.4): with MatchConfig.platform_seat the defender plays as a
        # player seat: its program (WD.Defender) in a process of its own, its view after every step (platform_observe:
        # its own car now, yours as the camera shows it, L steps late), its commands received like your acts
        self.practice = self.config.get("practice")   # B13 (11-04): a practice world (car B, if any, is driven by
                                                      # the practice player or by you: its commands come as a seat's)
        self.seat_mode = (self.config["fmt"] == "passing" and bool(getattr(cfg, "platform_seat", None))
                          and not self.practice)
        self.w = WD.World(**{k: v for k, v in self.config.items() if k != "practice"},
                          seat_mode=self.seat_mode or bool(self.practice), view_lag=int(timing.camera or 0))
        self.seats = self.w.seats if self.practice else ("A",)
        self.dt = WD.DT
        # core 0.4.7 (10-24, core/parity.py): without a platform seat the defender decides inside the world and its
        # commands take effect L steps after the state it answers, as the attacker's (core 0.5.0: L = 0)
        if self.w.passing and not self.seat_mode and not self.practice:
            self.w.platform_link = parity.PlatformLink(timing, "B")

    def platform_report(self):
        """core 0.4.7: the defender's measured timing (core/parity.py) when it decides inside the world; as a platform
        seat the core's queue measures it."""
        link = getattr(self.w, "platform_link", None)
        return {"B": link.report()} if link is not None else {}

    def platform_seats(self):
        """core 0.5.6: the defender plays as a player seat (passing, MatchConfig.platform_seat)."""
        return [OPP] if self.seat_mode else []

    def platform_observe(self, side, k):
        """core 0.5.6, under the lock after step k: the defender's view of step k (WD.World.defender_view: plain data),
        with the steps of the information it answers (its own state now; your car L steps late, the declared RFP1)."""
        w = self.w
        if side != OPP or not self.seat_mode or w.done or w.awaiting_review:
            return None
        view = w.defender_view(int(k))
        att = view.get("att")
        return {"view": view, "info_steps": {"state": int(k), "truth": int(att["k"] if att else k)}}

    @property
    def k(self):
        return self.w.k

    # world
    def step(self):
        return [dict(e) for e in self.w.step()]

    def state_digest(self):
        return self.w.digest()

    # actions
    def schema(self, seat):
        return SCHEMA

    def apply(self, seat, cmd):
        w = self.w
        if w.done or w.awaiting_review:
            return {"rejected": "the world is frozen"}
        if self.practice and seat == "B":             # a practice world's car B (the practice player's or yours)
            if cmd["type"] == "none":
                cmd = dict(type="drive", throttle=0.0, brake=1.0, steer=0.0, gear=int(w.commands["B"]["gear"]))
            w.set_command({k: cmd[k] for k in ("throttle", "brake", "steer", "gear")}, "B")
            return {}
        if seat == OPP:                    # core 0.5.6: the defender's command (its platform seat, received by the core)
            if not self.seat_mode:
                return {"rejected": "no platform seat in this match"}
            w.set_command({k: cmd[k] for k in ("throttle", "brake", "steer", "gear")}, "B")
            return {}
        if cmd["type"] == "none":
            g = int(w.commands["A"]["gear"])
            w.set_command(dict(throttle=0.0, brake=1.0, steer=0.0, gear=g))
        else:
            w.set_command({k: cmd[k] for k in ("throttle", "brake", "steer", "gear")})
        return {}

    # referee
    def phase(self):
        w = self.w
        if w.done:
            return Phase(FINISHED, reason="match_over")
        if w.awaiting_review:
            last = w.results[-1]
            return Phase(UNIT_OVER, review=("A",), reason=f"{last['kind']} {last['unit']} over ({last['why']})")
        return Phase(PLAYING)

    def resume(self):
        self.w.ready()

    def unit(self):
        return len(self.w.results)

    def scores(self):
        sc = self.w.scores()
        if self.practice:                             # a practice world's sides are its seats
            return {s: sc.get(s, 0) for s in self.seats}
        return {("A" if s == "A" else OPP): v for s, v in sc.items()}

    def tiebreaks(self):
        """time_trial: no opponent (success by the score). passing: the attacker wins with a complete pass (or a
        defender fault), else the defender."""
        if not self.w.passing:
            return []

        other = "B" if self.practice else OPP

        def passing(m):
            w = m.w
            if not (w.done and w.passing):
                return None
            if w.passed():
                return "A"
            return other if other == OPP or other in m.seats else None   # a practice world without car B: no winner
        return [("pass", passing)]

    def continuous_score(self):
        v = self.w.continuous()
        out = {"A": v}
        if self.w.passing and not self.practice:
            out[OPP] = round(1.0 - v, 6)
        elif self.practice and "B" in self.seats:
            out["B"] = round(1.0 - v, 6) if self.w.passing else 0.0
        return out

    # observation
    def ins(self, seat):
        w, c = self.w, self.w.cars[seat]
        d = w.data
        rng = np.random.Generator(np.random.PCG64([w.seed, w.k, 0x1E5] + ([1] if seat == "B" else [])))
        R = np.asarray(d.xmat[c.bid]).reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        v = np.asarray(d.qvel[c.vadr:c.vadr + 3])
        acc = np.asarray(d.qacc[c.vadr:c.vadr + 3])
        n = INS_NOISE
        g = rng.standard_normal(9)
        r6 = lambda x: round(float(x), 6)
        return dict(x_m=r6(d.xpos[c.bid, 0] + n["pos_m"] * g[0]), y_m=r6(d.xpos[c.bid, 1] + n["pos_m"] * g[1]),
                    yaw_rad=r6(yaw + n["yaw_rad"] * g[2]), vx_m_s=r6(v[0] + n["vel_m_s"] * g[3]),
                    vy_m_s=r6(v[1] + n["vel_m_s"] * g[4]), yaw_rate_rad_s=r6(d.qvel[c.vadr + 5] + n["yaw_rate_rad_s"] * g[5]),
                    ax_m_s2=r6(acc @ R[:, 0] + n["acc_m_s2"] * g[6]), ay_m_s2=r6(acc @ R[:, 1] + n["acc_m_s2"] * g[7]))

    def car_of(self, seat):
        """The car a seat drives: A, or a practice world's car B."""
        return "B" if self.practice and seat == "B" else "A"

    def practice_player_seat(self, seat):
        """A practice world's car that the practice player drives (not the practising seat's, not opponent self)."""
        pr = self.practice or {}
        return pr.get("opponent") == PP_NAME and seat != pr.get("seat")

    def truth_world(self, seat):
        """The practice racer's declared truth (sport.toml [devworld.practice_player] truth_state; practice worlds only,
        a practice player's car only, never a practising seat's observation): the other cars' true centre-line s,
        lateral offset and speed now."""
        w, L = self.w, self.w.tr.length
        d = w.data
        return dict(cars=[dict(seat=s, s_m=round(float(w.st[s]["prog"] % L), 3), lat_m=round(float(w.st[s]["lat"]), 3),
                               v_m_s=round(float(np.linalg.norm(d.qvel[w.cars[s].vadr:w.cars[s].vadr + 2])), 3))
                          for s in w.seats if s != seat and not w.st[s]["dnf"]])

    def observe(self, seat, query=None):
        camera_of(query)
        w = self.w
        car = self.car_of(seat)
        c = w.cars[car]
        st = w.st[car]
        t = round(w.unit_k * WD.DT, 2)
        rc = dict(flag="red" if st["dnf"] else w.flag, yellow=None)
        if not w.passing and w.unit == 1 and not w.done:
            rc["yellow"] = dict(start_s_m=round(w.yellow[0], 1), length_m=WD.YELLOW_LEN, limit_kmh=WD.YELLOW_KMH)
        own = dict(ins=self.ins(car), wheel_speeds_m_s=[round(float(x), 4) for x in c.omega * c.p["r_wheel"]],
                   rpm=round(float(c.rpm), 1), gear=int(c.gear), shifting=bool(c.shift_left > 0),
                   applied=dict(throttle=round(c.cmd["throttle"], 6), brake=round(float(c.brake), 4),
                                steer=round(float(c.delta), 5)),
                   command=dict(w.commands[car]),
                   lap=st["laps"] + (1 if st["lap_start"] is not None else 0),
                   lap_time_s=round(t - st["lap_start"], 2) if st["lap_start"] is not None else None,
                   laps=list(st["lap_times"]), current_lap_valid=bool(st["lap_valid"] and not st["yellow_viol"]),
                   track_limits=st["limits"], dnf=st["dnf"])
        if self.own_status:                            # re-test only (own_status): the race API's field
            own["status"] = "retired" if st["dnf"] else ("finished" if w.done else "running")
        out = dict(format=w.fmt, unit=w.unit + (0 if w.done else 1), unit_kind="attempt" if w.passing else "run",
                   units=w.max_units, unit_time_s=t, awaiting_review=w.awaiting_review, race_control=rc,
                   own=own, calls=list(w.calls) if car == "A" else [], results=[public_result(r) for r in w.results],
                   match_over=w.done)
        if w.passing:
            out["passing"] = dict(pass_complete=w.pass_k is not None, passed=w.passed(),
                                  level=None if self.practice else w.level)
        if self.practice_player_seat(seat):
            out["truth_world"] = self.truth_world(car)
        return out

    def cameras(self, seat, query=None):
        if self.practice_player_seat(seat):
            return []                                # the practice racer drives from truth_world: no image drawn
        return [mount_camera(self.w, self.car_of(seat), camera_of(query))]

    def render_state(self):
        return self.w.render_state()

    def spectator_state(self):
        """The broadcast view (spectator_view.py; spectators only): the cars on the course, ordered by progress."""
        w = self.w
        if getattr(self, "_view", None) is None:
            self._view = SV.View(w.tr)
        cars = {s: car_pose(w, s) for s in w.seats if not w.st[s]["dnf"]}
        rows = [(s, "out" if w.st[s]["dnf"] else None) for s in sorted(w.seats, key=lambda s: -w.st[s]["prog"])]
        lead = w.st["B"] if w.passing and "B" in w.seats else w.st["A"]
        return SV.state(self._view, w.seats, cars, rows, min(UNIT_LAPS, lead["laps"] + 1), UNIT_LAPS,
                        w.flag == "chequered")

    def final_fields(self):
        w = self.w
        return dict(config=self.config, level=w.level, results=w.results, t_plan_s=round(w.t_plan, 3),
                    circuit_length_m=round(w.tr.length, 2), continuous=w.continuous(), passed=w.passed() if w.passing else None,
                    race_scores=w.scores())


class RaceMatch(MatchBase):
    """racing-full-5: format race, six cars (seats A-F) on one circuit in one world (grandprix.RaceWorld): one unit,
    the race; no review inside it (a persistent series carries each seat's work from race to race). racing-full-5.6:
    format race7, the same with seven cars (seats A-G)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.config = config_of(cfg)
        self.seats = GP.FIELDS[self.config["fmt"]]
        self.w = GP.RaceWorld(self.config["seed"], grid=self.config["grid"], laps=self.config["laps"],
                              field=self.config["field"], seats=self.seats)
        self.dt = WD.DT
        self.left = set()

    @property
    def k(self):
        return self.w.k

    def step(self):
        return [dict(e) for e in self.w.step()]

    def state_digest(self):
        return self.w.digest()

    def schema(self, seat):
        return SCHEMA

    def apply(self, seat, cmd):
        w = self.w
        if w.done:
            return {"rejected": "the world is frozen"}
        if seat not in self.seats:
            return {"rejected": "no such car"}
        if cmd.get("type") == "park":                # the safe exit of a side that left (Match.failsafe)
            w.retire(seat, "left the race")
            return {"parked": True}
        if w.st[seat]["status"] != "running":
            return {"ignored": f"your car is out of the race ({w.st[seat]['status']})"}
        if cmd["type"] == "none":
            g = int(w.commands[seat]["gear"])
            w.set_command(dict(throttle=0.0, brake=1.0, steer=0.0, gear=g), seat)
        else:
            w.set_command({k: cmd[k] for k in ("throttle", "brake", "steer", "gear")}, seat)
        return {}

    def failsafe(self, seat, mode="park"):
        """sport.toml [safe_action] on_exit = park: a side that left a race that goes on has its car taken off the
        course at once (retired)."""
        return {"type": "park"} if self.w.st[seat]["status"] == "running" else None

    def retire(self, side, why):
        """N sides (core 0.4.0): a seat that never started or left retires; the others race on."""
        if self.w.done:
            return False
        self.left.add(side)
        self.w.retire(side, f"retired by the platform: {why}")
        return True

    def phase(self):
        return Phase(FINISHED, reason="match_over") if self.w.done else Phase(PLAYING)

    def resume(self):
        pass

    def unit(self):
        return len(self.w.results)

    def scores(self):
        return {s: self.w.scores().get(s, 0) for s in self.seats}

    def ranking(self):
        cls = self.w.classification()                # a practice world's absent cars after the field
        return cls + [s for s in self.seats if s not in cls]

    def tiebreaks(self):
        """sport.toml [formats.race] tiebreaks_order (decided by the owner 11-04; core 0.5.31 per-format order): a
        race of six sides is decided by its classification (core/outcome.py: Match.ranking), and the names say how a
        series of races ranks (framework/competition/aggregate.py points_total+last_race@1): the points, then the last
        race's order, then count-back. Within one race all three come down to the classification: the most points
        (25 to the winner, unique once a car is classified), the race's own order, the most wins (the winner)."""
        def points(m):
            sc = m.scores()
            top = max(sc.values(), default=0)
            best = [s for s, v in sc.items() if v == top]
            return best[0] if top > 0 and len(best) == 1 else None

        def last_race(m):
            r = m.ranking()
            return r[0] if r else None

        return [("points", points), ("last_race", last_race), ("count_back", last_race)]

    def continuous_score(self):
        return {s: self.w.continuous().get(s, 0.0) for s in self.seats}

    def practice_player_seat(self, seat):
        """A practice world's car that the practice player drives (not the practising seat's, not opponent self)."""
        pr = self.config.get("practice") or {}
        return pr.get("opponent") == PP_NAME and seat != pr.get("seat")

    def truth_world(self, seat):
        """The practice racer's declared truth (sport.toml [devworld.practice_player] truth_state; practice worlds only,
        a practice player's car only, never a practising seat's observation): the other running cars' true centre-line
        s, lateral offset and speed now."""
        w, L = self.w, self.w.tr.length
        return dict(cars=[dict(seat=s, s_m=round(float(w.st[s]["prog"] % L), 3), lat_m=round(float(w.st[s]["lat"]), 3),
                               v_m_s=round(w.speed(s), 3)) for s in w.running() if s != seat])

    def ins(self, seat):
        w, c = self.w, self.w.cars[seat]
        d = w.data
        rng = np.random.Generator(np.random.PCG64([w.seed, w.k, 0x1E5, self.seats.index(seat)]))
        R = np.asarray(d.xmat[c.bid]).reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        v = np.asarray(d.qvel[c.vadr:c.vadr + 3])
        acc = np.asarray(d.qacc[c.vadr:c.vadr + 3])
        n = INS_NOISE
        g = rng.standard_normal(9)
        r6 = lambda x: round(float(x), 6)
        return dict(x_m=r6(d.xpos[c.bid, 0] + n["pos_m"] * g[0]), y_m=r6(d.xpos[c.bid, 1] + n["pos_m"] * g[1]),
                    yaw_rad=r6(yaw + n["yaw_rad"] * g[2]), vx_m_s=r6(v[0] + n["vel_m_s"] * g[3]),
                    vy_m_s=r6(v[1] + n["vel_m_s"] * g[4]), yaw_rate_rad_s=r6(d.qvel[c.vadr + 5] + n["yaw_rate_rad_s"] * g[5]),
                    ax_m_s2=r6(acc @ R[:, 0] + n["acc_m_s2"] * g[6]), ay_m_s2=r6(acc @ R[:, 1] + n["acc_m_s2"] * g[7]))

    def observe(self, seat, query=None):
        camera_of(query)
        w = self.w
        st = w.st[seat]
        c = w.cars[seat]
        t = w.t()
        running = st["status"] == "running"
        rc = dict(flag=("red" if st["status"] in ("retired", "dsq") else w.flag), yellow=None,
                  max_velocity_kmh=GP.FORM_KMH if w.flag == "formation" else None,
                  blue=bool(st["blue"]) and running, black_white=bool(st["bw"]), penalties_s=w.penalty_s(seat),
                  grid_slot=st["slot"], laps_total=w.laps_total, yellow_sectors=w.yellow_sectors(),
                  race_time_s=round(t - w.t_green, 2) if w.t_green is not None else None, timing=w.tower())
        own = dict(ins=self.ins(seat) if running else None,
                   wheel_speeds_m_s=[round(float(x), 4) for x in c.omega * c.p["r_wheel"]],
                   rpm=round(float(c.rpm), 1), gear=int(c.gear), shifting=bool(c.shift_left > 0),
                   applied=dict(throttle=round(c.cmd["throttle"], 6), brake=round(float(c.brake), 4),
                                steer=round(float(c.delta), 5)),
                   command=dict(w.commands[seat]), car=seat, number=C.SEAT_NUMBERS[seat], status=st["status"],
                   lap=len(st["lap_times"]) + (1 if st["lap_start"] is not None and running else 0),
                   lap_time_s=round(t - st["lap_start"], 2) if st["lap_start"] is not None and running else None,
                   laps=[dict(time_s=x) for x in st["lap_times"]], track_limits=st["limits"],
                   at_fault_contacts=st["at_fault"], dnf=st["status"] in ("retired", "dsq"))
        mine = [e for e in w.calls if seat in (e.get("car"), e.get("other"))]
        out = dict(format=w.fmt, unit=1, unit_kind="race", units=1, unit_time_s=t, awaiting_review=False,
                   race_control=rc, own=own, calls=mine, results=list(w.results), match_over=w.done)
        if self.practice_player_seat(seat):
            out["truth_world"] = self.truth_world(seat)
        return out

    def cameras(self, seat, query=None):
        if self.practice_player_seat(seat):
            return []                                # the practice racer drives from truth_world: no image drawn
        # a car out of the race (finished, retired, disqualified) keeps its camera, parked off the course with it (an
        # empty view, cheap to draw): with no camera the every-step stream took no frame and each of the seat's later
        # observations counted as a render miss (11-04 VM runs: 85 % misses after five cars retired, the run void)
        return [mount_camera(self.w, seat, camera_of(query))]

    def render_state(self):
        return self.w.render_state()

    def spectator_state(self):
        """The broadcast view (spectator_view.py; spectators only): the cars on the course and the tower in the
        race's classification order (laps, then distance; finished cars by time with penalties), the marks of the
        cars that finished or are out, the leader's lap."""
        w = self.w
        if getattr(self, "_view", None) is None:
            self._view = SV.View(w.tr)
        cars = {s: w.pose(s) for s in w.field if w.st[s]["status"] == "running"}
        rows = [(s, RACE_MARKS.get(w.st[s]["status"])) for s in w.classification()]
        lead = max((len(w.st[s]["lap_times"]) for s in w.field), default=0)
        return SV.state(self._view, self.seats, cars, rows, min(w.laps_total, lead + 1), w.laps_total,
                        w.t_cheq is not None)

    def final_fields(self):
        w = self.w
        return dict(config=dict(self.config, grid=list(self.config["grid"])), level=0, results=w.results,
                    t_plan_s=round(w.t_plan, 3), circuit_length_m=round(w.tr.length, 2), continuous=w.continuous(),
                    race_scores=w.scores(), classification=w.classification_rows(), passed=None)


class DriveLayer(LowLayer):
    def __init__(self):
        super().__init__(None)

    def parse(self, seat, body, match, ctx):
        cmd = check_command(SCHEMA, body)
        if "entity" in cmd:
            raise Refused("a car takes no entity")
        return cmd


class DefenderSeat:
    """core 0.5.6 (core/platform_seat.py): the defender's program in its platform seat's process: WD.Defender of the
    match's level, fed every view of the match in order (a new unit starts it afresh)."""

    def __init__(self, cfg):
        c = config_of(cfg)
        self.d = WD.Defender(WD.T.circuit(c["seed"]), c["level"])

    def decide(self, job):
        obs = job["obs"]
        return {"commands": [self.d.decide(obs["view"], job.get("unit"))], "info_steps": obs.get("info_steps")}


class RacingFull:
    name = "racing_full"
    protocol = "realtime"
    revision = REVISION
    source_dirs = [HERE]
    workers = ("render",)

    def build(self, cfg):
        return RaceMatch(cfg) if (cfg.format or "time_trial") in GP.FIELDS else RacingFullMatch(cfg)

    def platform_program(self, side, cfg):
        """core 0.5.6: the defender's program (DefenderSeat), built in the platform seat's process."""
        return DefenderSeat(cfg)

    def action_layer(self, level):
        return DriveLayer()

    def spectator_scene(self, cfg):
        """The broadcast view's scene (spectator_view.py; core/spectator.py: spectators and the series feed only): the
        circuit as a map with the cars as numbered discs and a timing tower. The players' images never use it."""
        from renderers.base import Scene

        c = config_of(cfg)
        if c["fmt"] in GP.FIELDS:
            seats, laps = GP.FIELDS[c["fmt"]], c["laps"]
        else:
            seats, laps = c.get("field") or (WD.SEATS if c["fmt"] == "passing" else ("A",)), UNIT_LAPS
        return Scene(xml=SV.scene_xml(WD.T.circuit(c["seed"]), seats, WD.COLORS, C.SEAT_NUMBERS, laps))

    def scene(self, cfg):
        from renderers.base import Scene

        c = config_of(cfg)
        if c["fmt"] in GP.FIELDS:
            seats = GP.FIELDS[c["fmt"]]
            return Scene(xml=GP.scene_xml(c["seed"], c["grid"], look="formula", seats=seats),
                         assets=WD.scene_assets(seats))
        seats = c.get("field") or (WD.SEATS if c["fmt"] == "passing" else ("A",))
        return Scene(xml=WD.scene_xml(c["seed"], seats, look="formula"), assets=WD.scene_assets())

    @staticmethod
    def car_spec(w):
        """The /spec parts every format shares: the action, the cameras, the INS noise, the circuit and the car."""
        geo = w.tr.summary()
        return dict(
            action=dict(type="drive", fields=["throttle", "brake", "steer", "gear"],
                        hold="until replaced; none = no throttle, full brake, straight wheels, same gear"),
            camera=dict(width=WD.CAM_W, height=WD.CAM_H, fovy_deg=WD.CAM_FOVY, chase_fovy_deg=C.CHASE_CAM["fovy"],
                        mounts={k: dict(pos_m=list(v[0]), image_right=list(v[1]), image_up=list(v[2])) for k, v in MOUNTS.items()},
                        frame="body frame: origin at the centre of gravity (%.2f m above the road), x forward, y left, z up" % P["h_cg"],
                        query='POST /observe {"query": {"camera": "rear"}} (front by default; chase = broadcast view)'),
            ins_noise_sd=INS_NOISE,
            geometry=dict(geo, car_length_m=P["length"], car_width_m=P["width"], wheelbase_m=P["wheelbase"],
                          track_front_m=P["track_f"], track_rear_m=P["track_r"], wheel_radius_m=P["r_wheel"]),
            vehicle=dict(mass_kg=P["mass"], yaw_inertia_kg_m2=P["Iz"], cg_height_m=P["h_cg"], front_weight_share=P["w_front"],
                         cg_to_front_axle_m=round(P["lf"], 4), cg_to_rear_axle_m=round(P["lr"], 4),
                         power_max_w=P["P_max"], torque_max_nm=P["T_max"], rpm_idle=P["rpm_idle"], rpm_max=P["rpm_max"],
                         gear_ratios_overall=list(P["gears"]), driveline_efficiency=P["eta"], shift_time_s=P["shift_time"],
                         drive="rear wheels, open differential", brake_torque_max_nm=P["T_brake_max"],
                         brake_front_share=P["brake_bias"], brake_lag_s=P["brake_tau"], steer_max_rad=P["steer_max"],
                         steer_rate_rad_s=P["steer_rate"], ClA_m2=P["ClA"], CdA_m2=P["CdA"], aero_front_share=P["aero_front"],
                         air_density=C.RHO,
                         tyres=dict(kind="slicks, Magic Formula, combined slip", peak_mu_front=P["mu_f"], peak_mu_rear=P["mu_r"],
                                    nominal_load_n=P["Fz0"], load_sensitivity=P["load_sens"],
                                    note="peak friction falls by load_sensitivity per nominal load above Fz0"),
                         assists="none: no traction control, no ABS, no automatic gearbox"))

    @staticmethod
    def slipstream_spec():
        return dict(max_m=WD.DRAFT_MAX, min_m=WD.DRAFT_MIN, lateral_m=WD.DRAFT_LAT, drag_cut=WD.DRAFT_DRAG,
                    downforce_cut=WD.DRAFT_DOWN)

    def spec(self, cfg, seat, match):
        w = match.w
        if w.fmt in GP.FIELDS:
            return self.race_spec(cfg, seat, match)
        out = dict(
            config=dict(format=w.fmt, level=None if match.practice else w.level, units=w.max_units,
                        opponent=self.practice_opponent(match) if match.practice else
                        "the scripted defender (side 'opponent')" if w.passing else None),
            race_timing=dict(control_dt=WD.DT, physics_dt=WD.PHYSICS_DT,
                             run_laps=2 if not w.passing else None,
                             start=f"at rest {WD.START_BACK} m before the timing line (centreline[0])"),
            **self.car_spec(w),
            referee=dict(track_limits_lateral_m=round(WD.LIMIT_LAT, 3), barrier_lateral_m=round(WD.BARRIER_LAT, 3),
                         track_limit_rearm_s=WD.LIMIT_REARM_S, wrong_way_m=WD.WRONG_WAY_M,
                         yellow=dict(length_m=WD.YELLOW_LEN, limit_kmh=WD.YELLOW_KMH,
                         when="run 2 of time_trial; announced in race_control"),
                         slipstream=self.slipstream_spec(),
                         reference_lap_s=round(w.t_plan, 3)),
        )
        if w.passing:
            pr = match.practice or {}
            out["defender"] = dict(
                car="the scripted car #23 (blue paint), same car as yours" if not pr else
                "car #23 (blue paint), same car as yours: " + ("not on the course (practice opponent none)" if
                                                              "B" not in w.cars else self.practice_opponent(match)),
                start_gap_m=WD.DEF_AHEAD, start=f"{WD.DEF_AHEAD} m ahead of you, at rest, on its line",
                behaviour="drives its own racing line at a fixed share of a reference pace that rises with the level; never blocks; brakes to keep its distance to a car ahead in its lane; its line and speeds are not published: find it with your cameras"
                if not pr else "a practice world: see the practice service's opponents (GET /)",
                pass_lead_m=WD.PASS_LEAD, attempt_laps=WD.DEF_LAPS, pass_clean_s=WD.PASS_CLEAN_S,
                max_track_limit_calls=WD.MAX_LIMITS, alongside_m=WD.ALONGSIDE_M)
        return out

    def race_spec(self, cfg, seat, match):
        """/spec of format race: the shared car and circuit parts, the start, the race and every referee number."""
        w = match.w
        own = DECL["formats"][w.fmt]                  # the race's own rule texts over the sport's [spec] ones (core's
        texts = {k: (v or None) for k, v in own["spec"].items() if k != "referee"}   # public_spec puts [spec] first;
                                                      # this overrides it; the referee's text goes with its numbers
        return dict(
            **texts, tiebreaks=own["tiebreaks_text"],
            config=dict(format=w.fmt, level=None, units=1, cars=len(w.seats), opponent=None,
                        your_car=dict(seat=seat, number=C.SEAT_NUMBERS[seat], paint_rgba=WD.COLORS[seat],
                                      grid_slot=w.st[seat]["slot"]),
                        field=[dict(seat=s, number=C.SEAT_NUMBERS[s], paint_rgba=WD.COLORS[s], grid_slot=w.st[s]["slot"])
                               for s in w.seats]),
            race_timing=dict(control_dt=WD.DT, physics_dt=WD.PHYSICS_DT, laps=w.laps_total,
                             start=dict(kind="rolling start from a staggered single file",
                                        grid="drawn by lot from the match seed (race 1 of a series too); in a later "
                                             "race of a persistent series the previous race's finishing order; "
                                             "config.field gives every car's grid slot", pole_before_line_m=GP.GRID_POLE_M,
                                        gap_m=GP.GRID_GAP_M, stagger_m=GP.GRID_STAGGER_M,
                                        formation_max_kmh=GP.FORM_KMH, formation_tolerance_kmh=GP.FORM_TOL_KMH,
                                        green="when the first car crosses the timing line, at the latest %.0f s after "
                                              "the start" % GP.FORM_MAX_S, delayed_below_m_s=GP.FORM_DELAYED_M_S),
                             finish="the chequered flag when the leader completes the laps; every other car finishes "
                                    "at its next crossing of the timing line and leaves the circuit",
                             finish_grace_s=round(w.finish_grace(), 2), time_limit_s=round(w.time_limit(), 2)),
            **self.car_spec(w),
            referee=dict(rules=own["spec"]["referee"],
                         track_limits_lateral_m=round(WD.LIMIT_LAT, 3), barrier_lateral_m=round(WD.BARRIER_LAT, 3),
                         track_limit_rearm_s=WD.LIMIT_REARM_S, track_limits_free=GP.LIMIT_FREE,
                         time_penalty_s=GP.PEN_S, contact_disqualify_at=GP.CONTACT_DSQ, victim_retire_s=GP.VICTIM_S,
                         contact_consequence=dict(stopped_below_m_s=GP.SLOW_V, within_s=GP.VICTIM_S,
                                                  racing_at_least_m_s=GP.VICTIM_V, penalty_s=GP.DRIVE_THROUGH_S,
                                                  retired_within_s=GP.VICTIM_S + GP.STOP_S),
                         car_length_m=GP.CAR_LEN, overlap_m=GP.OVERLAP_M, cut_in=dict(window_s=GP.WINDOW_S, moved_m=GP.CUT_M,
                                                             other_kept_m=GP.KEEP_M, clear_m=GP.CLEAR_M),
                         squeeze_m=GP.SQUEEZE_M,
                         squeeze_needs_view=dict(half_fov_deg=round(math.degrees(GP.CAM_HALF_FOV), 2),
                                                 within_s=GP.WINDOW_S, camera="front"),
                         rejoin_s=GP.REJOIN_S, reverse_m=GP.REVERSE_M, wrong_way_m=GP.WRONG_WAY_M,
                         brake_test=dict(window_s=GP.BRAKE_WINDOW_S, decel_m_s2=GP.BRAKE_DECEL,
                                         plan_faster_m_s=GP.BRAKE_SLACK),
                         weaving=dict(move_m=GP.WEAVE_M, changes=GP.WEAVE_N, within_s=GP.WEAVE_S,
                                      defended_within_m=GP.DEFEND_M, attacking_within_m=GP.ATTACK_M,
                                      straight_curvature_below=GP.STRAIGHT_K,
                                      line="changes of direction of the car's lateral offset from the referee's plan "
                                           "line (the minimum-curvature line within the white lines less 1.8 m), on "
                                           "straights only, while a car is close behind and none close ahead"),
                         contact_rearm_s=GP.CONTACT_REARM_S,
                         blue_flag=dict(behind_m=GP.BLUE_M, let_by_s=GP.BLUE_S),
                         stopped=dict(below_m_s=GP.STOP_V, for_s=GP.STOP_S),
                         stopped_on_road=dict(below_m_s=GP.SLOW_V, for_s=GP.SLOW_S),
                         local_yellow_m=GP.YELLOW_BACK_M, slipstream=self.slipstream_spec(),
                         reference_lap_s=round(w.t_plan, 3)),
            result=dict(points=list(w.points_table), classified_share=GP.CLASSIFIED_SHARE,
                        order="finished cars by laps, then race time + time penalties; then the cars still running; "
                              "then the retired; the disqualified last"),
        )


    # ------------------------------------------------------------------ development world (D1, core/practice.py)
    def practice_config(self, cfg, seat, opponent, seed, scene):
        """The practice worlds (sport.toml [devworld]): format race (race_practice_config, #649), formats
        time_trial and passing (car_practice_config, B13 11-04)."""
        if (cfg.format or "time_trial") in GP.FIELDS:
            return self.race_practice_config(cfg, seat, opponent, seed, scene)
        return self.car_practice_config(cfg, seat, opponent, seed, scene)

    def race_practice_config(self, cfg, seat, opponent, seed, scene):
        """The practice world of format race (sport.toml [devworld]: format race only), on the circuit of world seed
        1 000 000 + S (the practice seeds, never a match's). Opponents:

          none            your car alone on the circuit (the other five are not on the course), from your grid slot
          practice_player the race's six-car world: you drive your seat's car, the practice racer (the platform's
                          reference race driver with racecraft, practice_player/racer.py, its own container) the
                          other five. It drives conservatively: it follows, passes only on a straight in a free
                          lane, gives way on blue flags and never moves towards a car beside it
          self            the race's six-car world, every car yours (acts {"A": [...], ..., "F": [...]})

        scene {"laps": 1-10 (default 10), "grid_slot": 1-6 (your car's slot; default your seat's, the seat order)}.
        racing-full-5.6, format race7: the same with its seven cars (the other six; grid_slot 1-7; acts up to "G")."""
        from dataclasses import replace
        kind = "none" if opponent in (None, "none") else opponent
        if kind not in ("none", PP_NAME, "self"):
            raise Refused(f"racing_full race practice opponents: none, {PP_NAME}, self")
        scene = dict(scene or {})
        bad = sorted(set(scene) - {"laps", "grid_slot"})
        if bad:
            raise Refused(f"scene: unknown keys {bad} (only laps, grid_slot)")
        laps = scene.get("laps", GP.RACE_LAPS)
        if type(laps) is not int or not 1 <= laps <= GP.RACE_LAPS:
            raise Refused(f"scene laps must be an integer 1-{GP.RACE_LAPS}")
        seats = GP.FIELDS[cfg.format]
        me = seat if seat in seats else "A"
        slot = scene.get("grid_slot", seats.index(me) + 1)
        if type(slot) is not int or not 1 <= slot <= len(seats):
            raise Refused(f"scene grid_slot must be an integer 1-{len(seats)}")
        rest = [x for x in seats if x != me]
        grid = rest[:slot - 1] + [me] + rest[slot - 1:]
        pr = {"opponent": kind, "seat": me}
        if kind == "none":
            pr["field"] = [me]
        return replace(cfg, seats=seats, sides=None, level=None, seed=1_000_000 + int(seed),
                       params={**(cfg.params or {}), "laps": laps, "grid": grid, "practice": pr})

    def car_practice_config(self, cfg, seat, opponent, seed, scene):
        """B13 (11-04): the practice world of formats time_trial and passing (sport.toml [devworld]), on the circuit
        of world seed 1 000 000 + S (the practice seeds, never a match's). Opponents:

          none            your car alone on the circuit: time_trial its two runs; passing two attempts without a
                          defender (an attempt ends after your two laps)
          practice_player your car and car B (#23, blue), which starts 25 m ahead on its line: the practice racer (the
                          platform's reference driver with racecraft, practice_player/racer.py, its own container)
                          drives it at its full pace; passing: you attack it under the passing rules (as the
                          defender it is its strongest: harder to pass than the official level 3); time_trial: the
                          run's rules for your car, car B a car on the circuit to follow (contacts are reported as
                          calls); its pace there is the reference pace, a pace to beat, not
                          the best possible lap
          self            the same two-car world, both cars yours (acts {"A": [...], "B": [...]})

        No scene keys. The levels of the official defender are never offered (the practice racer is not it)."""
        from dataclasses import replace
        fmt = cfg.format or "time_trial"
        if fmt not in ("time_trial", "passing"):
            raise Refused("racing_full practice worlds: formats time_trial and passing")
        kind = "none" if opponent in (None, "none") else opponent
        if kind not in ("none", PP_NAME, "self"):
            raise Refused(f"racing_full practice opponents: none, {PP_NAME}, self")
        if scene:
            raise Refused("racing_full practice worlds take no scene")
        field = ("A",) if kind == "none" else ("A", "B")
        pr = {"opponent": kind, "seat": "A"}
        return replace(cfg, seats=field, sides=None, level=None, platform_seat=None, seed=1_000_000 + int(seed),
                       params={**(cfg.params or {}), "practice": pr})

    def practice_seats(self, cfg_practice, seat):
        """The cars the practising seat drives: its own; opponent self every car of the world."""
        pr = (cfg_practice.params or {}).get("practice") or {}
        if pr.get("opponent") == "self":
            return tuple(cfg_practice.seats)
        return (pr.get("seat") or seat,)

    @staticmethod
    def practice_opponent(match):
        kind = (match.practice or {}).get("opponent")
        return {PP_NAME: "the practice racer on car B (#23)", "self": "car B (#23) is yours too"}.get(kind)

    def practice_scene(self, match, seat, scene):
        """/new scene: already applied by practice_config (laps and the grid are the world's config)."""
        return None

    def players(self):
        import builtin_players as bp

        return {"reference": bp.Reference, "random": bp.Random}


PP_NAME = "practice_player"                  # sport.toml [devworld.practice_player]: the practice racer

SPORT = RacingFull()
