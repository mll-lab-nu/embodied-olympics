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
    pr = ((getattr(cfg, "params", None) or {}).get("practice") or None) if fmt in ("time_trial", "passing") else None
    if pr:                                            # B13 (11-04): a practice world (practice_config): car A alone,
        if seats not in (("A",), ("A", "B")):         # or A and car B (the practice player's or yours)
            raise ValueError("racing_full practice world: seats A, or A and B")
    elif seats != ("A",):
        raise ValueError("racing_full: one seat A (time_trial; passing against the scripted defender)")
    if fmt not in ("time_trial", "passing"):
        raise ValueError("racing_full formats: time_trial, passing")
    level = int(cfg.level or 1)
    if level not in (1, 2, 3, 4):
        raise ValueError("level must be 1-4")
    out = dict(seed=int(cfg.seed), fmt=fmt, level=level)
    if pr:
        out["field"] = seats
        out["practice"] = dict(pr)
    return out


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


def public_result(r):
    return {k: v for k, v in r.items()}


class RacingFullMatch(MatchBase):
    def __init__(self, cfg):
        self.cfg = cfg
        self.seats = ("A",)
        self.config = config_of(cfg)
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
        # core 0.4.7 (Chi 10-24, core/parity.py): without a platform seat the defender decides inside the world and its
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

    def final_fields(self):
        w = self.w
        return dict(config=self.config, level=w.level, results=w.results, t_plan_s=round(w.t_plan, 3),
                    circuit_length_m=round(w.tr.length, 2), continuous=w.continuous(), passed=w.passed() if w.passing else None,
                    race_scores=w.scores())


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
        return RacingFullMatch(cfg)

    def platform_program(self, side, cfg):
        """core 0.5.6: the defender's program (DefenderSeat), built in the platform seat's process."""
        return DefenderSeat(cfg)

    def action_layer(self, level):
        return DriveLayer()

    def scene(self, cfg):
        from renderers.base import Scene

        c = config_of(cfg)
        seats = c.get("field") or (WD.SEATS if c["fmt"] == "passing" else ("A",))
        return Scene(xml=WD.scene_xml(c["seed"], seats, look="formula"), assets=WD.scene_assets())

    def spec(self, cfg, seat, match):
        w = match.w
        tr = w.tr
        geo = tr.summary()
        out = dict(
            config=dict(format=w.fmt, level=None if match.practice else w.level, units=w.max_units,
                        opponent=self.practice_opponent(match) if match.practice else
                        "the scripted defender (side 'opponent')" if w.passing else None),
            race_timing=dict(control_dt=WD.DT, physics_dt=WD.PHYSICS_DT,
                             run_laps=2 if not w.passing else None,
                             start=f"at rest {WD.START_BACK} m before the timing line (centreline[0])"),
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
                         assists="none: no traction control, no ABS, no automatic gearbox"),
            referee=dict(track_limits_lateral_m=round(WD.LIMIT_LAT, 3), barrier_lateral_m=round(WD.BARRIER_LAT, 3),
                         track_limit_rearm_s=WD.LIMIT_REARM_S, yellow=dict(length_m=WD.YELLOW_LEN, limit_kmh=WD.YELLOW_KMH,
                         when="run 2 of time_trial; announced in race_control"),
                         slipstream=dict(max_m=WD.DRAFT_MAX, min_m=WD.DRAFT_MIN, lateral_m=WD.DRAFT_LAT,
                                         drag_cut=WD.DRAFT_DRAG, downforce_cut=WD.DRAFT_DOWN),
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

    # ------------------------------------------------------------------ development world (D1, core/practice.py)
    def practice_config(self, cfg, seat, opponent, seed, scene):
        """B13 (11-04): the practice world of formats time_trial and passing (sport.toml [devworld]), on the circuit
        of world seed 1 000 000 + S (the practice seeds, never a match's). Opponents:

          none            your car alone on the circuit: time_trial its two runs; passing two attempts without a
                          defender (an attempt ends after your two laps)
          practice_player your car and car B (#23, blue), which starts 25 m ahead on its line: the practice racer (the
                          platform's strongest driving program, practice_player/racer.py, its own container) drives
                          it at its full pace; passing: you attack it under the passing rules; time_trial: the run's
                          rules for your car, car B a car on the circuit to follow (contacts are reported as calls)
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

    def players(self):
        import builtin_players as bp

        return {"reference": bp.Reference, "random": bp.Random}


PP_NAME = "practice_player"                  # sport.toml [devworld.practice_player]: the practice racer

SPORT = RacingFull()
