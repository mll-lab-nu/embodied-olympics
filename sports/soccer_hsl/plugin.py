"""soccer_hsl: humanoid soccer on the RoboCup HSL Rule Book 2026 (revision soccer-rc-1; a copy of sports/soccer, the
2 v 2 sport soccer-2v2-11, changed to the HSL rules: README). The RoboOlympics v0.2 sport (docs/framework_zh.md §4.2), wrapping the unchanged legacy simulator.

Robot soccer 2 v 2 under the RoboCup Humanoid Soccer League rules (sport.toml lists the deviations): four Booster T1
lower bodies on the released walking policy, one ball, a boarded 10 x 7 m pitch, two halves of 2.5 game minutes and a
penalty shoot-out when level. Three formats on one world (soccer.World):
  match   one seat (A) plays both robots of team A against the scripted team B inside the world (levels 1-3; 2 and 3
          official, 1 a warm-up)
  duel    format A: one seat per team (A, B), each commands its two robots
  team    format B: one seat per robot (A1, A2 against B1, B2; sides A and B); teammates talk only through the core's
          team channel (sport.toml [team_channel])
  team_match  one seat per robot of team A (A1, A2; one side A) against the scripted team B inside the world, the
          levels of `match`; the two seats talk only through the team channel

The simulator: soccer.py (world, walking policy batch, kick skill, referee, the scripted coach; since soccer-2v2-4 the
real T1's leg limits of bodies/booster_t1 and the swing kick of swing_kick.py), soccer_scene.py (the MuJoCo scene, the
head camera) and models/ (the walking policy). The four groups of contract ②:
  world        SoccerMatch.step() = World.advance() (one 20 ms control step); state_digest() = World.state_sha() (qpos,
               qvel, time, step, score)
  actions      low level only: walk [vx, vy, wz] | stand | kick power aim style, per robot = per entity ("1", "2": the robot's
               number in its team); one act in flight per (seat, robot); applied at the next control step, replacing
               the robot's command under way (World.command); a penalized or fallen robot's command is refused
  referee      phase(): a stoppage (goal, half time, dropped ball, each shoot-out kick, ...) is a unit end reviewed by
               every seat; resume() = World.resume(); tiebreaks(): goals -> shoot-out -> sudden death -> coin toss,
               the legacy winner rule split into named steps (the world decides, the core reads it)
  observation  observe(): own robots' state (team frame), the referee's information, the referee events of the
               current unit, no ball or opponent coordinates; cameras(): one head camera per own robot (its pose from
               the robot's current trunk pose, or from the last frame before the stoppage during a review), drawn by
               the task's renderer from scene() (soccer_scene's MJCF + the T1 meshes) and render_state() (qpos)
"""
from __future__ import annotations

import math
import os
import threading
import tomllib
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = tomllib.loads(open(os.path.join(HERE, "sport.toml"), "rb").read().decode())
REVISION = DECL["sport"]["revision"]
FORMAT_SEATS = {name: tuple(f["seats"]) for name, f in DECL["formats"].items()}
FORMAT_SIDES = {name: f.get("sides") for name, f in DECL["formats"].items()}
# perception (sport.toml [formats.<f>] perception): "onboard" = each robot's head camera (match, duel, team);
# "overhead" = the fixed overhead cameras of overhead.py, no head cameras (match_overhead, duel_overhead)
FORMAT_PERCEPTION = {name: f.get("perception", "onboard") for name, f in DECL["formats"].items()}


def _service_defaults():
    """Work around a setting the v0.2 generator does not pass to the sim service yet (tools/generate.py sim_env; see
    README "Core hooks"): the seats' sides of the team format (RO_SIDES; without them every seat would be its own side
    and the team channel would stay off). core.serve imports the plugin before it reads the environment, so this
    default reaches its MatchConfig; a set value always wins. (The slowdown comes from the generator: RCB_SLOWDOWN,
    default [timing] slowdown.)"""
    e = os.environ
    if e.get("RO_SPORT") != DECL["sport"]["name"] or e.get("RO_FORMAT") not in FORMAT_SEATS:
        return
    sides = FORMAT_SIDES.get(e["RO_FORMAT"])
    if sides and not e.get("RO_SIDES"):
        e["RO_SIDES"] = ",".join(f"{k}={v}" for k, v in sides.items())


_service_defaults()
# Mesa's llvmpipe (MUJOCO_GL=osmesa) starts one render thread per host CPU in every render worker: with four seats'
# camera workers that alone exceeds the generated sim container's pids_limit (256) and the service cannot fork. Two
# threads per worker draw the same pixels (the thread count never changes an image).
os.environ.setdefault("LP_NUM_THREADS", "2")

import soccer as S  # noqa: E402  (the legacy simulator; reads its own defaults from the environment at import)
import soccer_scene as SC  # noqa: E402
import overhead as OH  # noqa: E402
from core import parity  # noqa: E402  (core 0.4.7: the scripted team under the seat's timing)
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, SchemaLayer  # noqa: E402

OPP = "opponent"                        # the scripted team's side in the `match` format
PRIVATE_EVENTS = ("pass", "fall", "get_up", "kick_cancelled", "kick_late")
VEC = {"type": "vector", "len": 3, "min": -1.0, "max": 1.0, "digits": 4}
SCHEMA = {
    "walk": {"v": {**VEC, "unit": "[m/s, m/s, rad/s]",
                   "doc": "body-frame velocity command [vx forward, vy left, wz counter-clockwise], each in [-1, 1]"}},
    "stand": {},
    "kick": {"power": {"type": "number", "min": 0.0, "max": 1.0, "digits": 4, "default": 1.0,
                       "doc": "swing: the swing's speed (nominal peak foot speed 0.8 + 3.2 power m/s; a clean hit sends "
                              "the ball off at about 0.8 m/s at power 0 to 4.9 m/s at power 1); step: " + (
                              "the ball's speed off the foot %g + %g power m/s, power 1 = the strong kick (about %g m/s); "
                              "`speed` sets it directly" % (S.KICK_SPEED["min"], S.KICK_SPEED["max"] - S.KICK_SPEED["min"],
                                                            S.KICK_SPEED["strong"]) if S.KICK_RL
                              else "the in-walk swing's speed (2.4 + 1.6 power m/s; the ball off at about 2.4-4.2 m/s)")
                              + "; push: the run speed 0.6 + 0.4 power m/s"},
             "speed": {"type": "number", "min": S.KICK_SPEED["min"], "max": S.KICK_SPEED["strong"], "digits": 3,
                       "default": None, "unit": "m/s",
                       "doc": "step only, optional (instead of power): the ball's target speed off the foot, a pass at "
                              "%g-%g m/s; above %g the strong kick (about %g m/s). The ball then skids for about 0.1 s "
                              "(it rolls on at about 0.55 of that speed) and rolls at %g m/s^2: off at 3.5 m/s it rolls "
                              "about 6.5 m. The kick's direction scatters by about %g deg (sd; the real robot's)"
                              % (S.KICK_SPEED["min"], S.KICK_SPEED["max"], S.KICK_SPEED["max"], S.KICK_SPEED["strong"],
                                 S.ROLL_DECEL, round(math.degrees(S.KICK_AIM_SD), 1))},
             "aim": {"type": "number", "min": -S.SWING["aim_max"], "max": S.SWING["aim_max"], "digits": 4,
                     "default": 0.0, "unit": "rad",
                     "doc": "swing and step: the kick's direction relative to the robot's heading (+ = to the left); "
                            "up to %g rad away from the support foot's side (right foot: to the right, left foot: to "
                            "the left) and up to %g rad across it (a larger value across is clipped)"
                            % (S.SWING["aim_max"], S.SWING["aim_in_max"])},
             "at": {"type": "vector", "len": 3, "min": -10.0, "max": 10.0, "digits": 3, "default": None,
                    "unit": "[s, m, m]",
                    "doc": "swing only, optional: the timed kick [t, x, y]: the ball's centre will be at (x, y) "
                           "(your team's frame) t seconds from now (0 <= t <= %g); the kick does not wait for the "
                           "ball to be still and does not look at it: the swing is timed so that the strike point "
                           "meets (x, y) at t (preparation about 2.6 s: a shorter t strikes as soon as it can, the "
                           "event kick_late says by how much). The same command again (same foot and aim) before "
                           "the swing starts updates t and (x, y) without a new preparation" % S.SWING["at_t_max"]},
             "foot": {"type": "enum", "values": ["right", "left"], "default": "right",
                      "doc": "swing and step: the kicking foot (the strike zones are mirrored for the left foot)"},
             "v": {**VEC, "default": None, "unit": "[m/s, m/s, rad/s]",
                   "doc": "step only, optional: the walking command while the robot walks on to the kicking step "
                          "(default: the walk under way, else [%g, 0, 0])" % S.STEP["v_default"][0]},
             "style": {"type": "enum", "values": ["swing", "push", "step"], "default": "swing",
                       "doc": "swing: the right leg's swing kick from a standing stance (about 5 s, the ball hit after "
                              "about 2.5 s; the ball should lie in strike_zone.swing); push: the toe-poke run-up (walk "
                              "straight through the ball; strike_zone.push; about 2.6 s, slower balls, never falls); "
                              "step: the in-walk kick (" + S.STEP_DOC + ")"}},
}


# The low level (Agent as Robotics Engineer, the joint level; pilot on branch soccer-joint): per robot a row of 12 leg
# joint targets for the next control step, or a plan of rows; no walking policy, no kick skill (soccer.World joint).
JOINT_ORDER = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
               "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch",
               "right_ankle_roll"]
LOW_SCHEMA = {
    "joints": {"q": {"type": "vector", "len": 12, "min": -3.2, "max": 3.2, "digits": 5, "unit": "rad",
                     "doc": "the 12 leg joint targets for the next control step (order: spec robot.joint_level.joints); "
                            "limited: at most speed x 20 ms from the row before, inside the joint ranges"}},
    "traj": {"k0": {"type": "integer", "min": 0, "doc": "control step of the first row (earlier: now)"},
             "q": {"type": "rows", "len": 12, "max_rows": S.TRAJ_MAX,
                   "doc": "row i = the 12 leg joint targets of control step k0 + i (each limited like joints); after "
                          "the last row the robot holds it; a new joints / traj replaces the rest of the plan"}},
    "hold": {},
}
# No ground truth at either level (Chi, 2026-10-21): the joint level sees what the Athlete level sees (the head cameras,
# its own robots' state, the referee); sports/soccer's pilot switch RCB_SOCCER_FULLSTATE does not exist here. A task
# with the true state would be a separate, declared Task.


def robots_of(seat: str) -> tuple[str, ...]:
    """The robots a seat commands: a team seat (A, B) both of its team's, a robot seat (A1 ... B2) its own."""
    return (seat,) if seat in SC.ROBOTS else S.TEAM_ROBOTS[seat[0]]


def head_camera(m, d, robot: str) -> dict:
    """The robot's head camera as a renderer camera definition (pose from MjData d after mj_kinematics + mj_camlight)."""
    c = m.camera(f"{robot}:egocentric").id
    pos, R = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)          # MuJoCo camera: looks along -z, image up = +y
    return {"name": f"robot{robot[1]}", "pos": [float(x) for x in pos],
            "lookat": [float(x) for x in pos - R[:, 2]], "up": [float(x) for x in R[:, 1]],
            "fovy_deg": SC.CAM_FOVY_DEG, "width": SC.TILE[0], "height": SC.TILE[1]}


DECENTRAL_FORMATS = ("team", "team_match")   # the one-seat-per-robot formats, both levels (Chi 2026-10-22): no exact
                                    # pose; the coach formats (match, duel) keep exact self-localization (D14)
ODO = dict(scale_sd=0.03, yaw_scale_sd=0.02, gyro_bias_sd=0.005, teleport_m=0.08)


def _tilt_quat(q):
    """The attitude (w x y z) with its yaw removed: roll and pitch as an IMU measures them without a heading."""
    w, x, y, z = (float(v) for v in q)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s_ = math.cos(-yaw / 2), math.sin(-yaw / 2)              # q_tilt = q_z(-yaw) * q
    return [c * w - s_ * z, c * x - s_ * y, c * y + s_ * x, c * z + s_ * w]


class Odometry:
    """A leg-odometry estimate per robot (the decentralized format): the trunk's horizontal motion and heading change
    each control step, in the robot's own odometry frame (zero at the match start), with a seeded per-robot scale
    error and gyro bias (ODO; no other noise), integrated from the robot's own motion: a referee's placement (a
    teleport: period start, the bench, the shoot-out) is not seen, as a real robot does not feel being carried."""

    def __init__(self, w, robots):
        self.k = {}
        for r in robots:
            g = np.random.default_rng([int(w.seed), 31337, ord(r[0]), int(r[1:])])
            self.k[r] = dict(scale=1.0 + g.normal(0, ODO["scale_sd"]), yscale=1.0 + g.normal(0, ODO["yaw_scale_sd"]),
                             bias=g.normal(0, ODO["gyro_bias_sd"]), pose=np.zeros(3), prev=None)
        self.update(w)

    def update(self, w):
        for r, o in self.k.items():
            rb = w.rob[r]
            xy, yaw = rb.xy(w.d), rb.yaw(w.d)
            if o["prev"] is not None:
                pxy, pyaw = o["prev"]
                d = xy - pxy
                dyaw = (yaw - pyaw + math.pi) % (2 * math.pi) - math.pi
                if float(np.hypot(*d)) <= ODO["teleport_m"] and abs(dyaw) < 0.5:
                    c, s_ = math.cos(pyaw), math.sin(pyaw)
                    db = np.array([c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]]) * o["scale"]
                    th = o["pose"][2]
                    o["pose"][0] += math.cos(th) * db[0] - math.sin(th) * db[1]
                    o["pose"][1] += math.sin(th) * db[0] + math.cos(th) * db[1]
                    o["pose"][2] += dyaw * o["yscale"] + o["bias"] * S.CONTROL_DT
            o["prev"] = (xy.copy(), yaw)

    def view(self, w, r, st):
        """The robot's state without the simulator's pose: no pose, velocity, heading or trunk velocity; the attitude
        without its yaw; the odometry estimate instead."""
        st = dict(st)
        for k in ("pose", "velocity", "trunk_vel"):
            st.pop(k, None)
        if isinstance(st.get("imu"), dict):
            st["imu"] = {k: v for k, v in st["imu"].items() if k != "yaw"}
        if st.get("trunk_quat") is not None:
            st["trunk_quat"] = [round(v, 6) for v in _tilt_quat(st["trunk_quat"])]
        p = self.k[r]["pose"]
        st["odometry"] = {"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "yaw": round(float(p[2]), 4)}
        return st


class SoccerMatch(MatchBase):
    def __init__(self, cfg):
        self.cfg = cfg
        self.single = len(set(cfg.side_of(s) for s in cfg.seats)) == 1   # one side (match, team_match): vs Coach
        pr = (cfg.params or {}).get("practice") or {}
        # the practice service's opponent "none" (core/practice.py, Soccer.practice_config): team B stands still on the
        # walking policy (no scripted coach); never set by a match (RO_PARAMS has no such key)
        self.no_opponent = pr.get("opponent") == "none" and self.single
        self.level = 0 if self.no_opponent else int(cfg.level or 2) if self.single else 0   # default: level 2
        if self.single and not self.no_opponent and self.level not in S.SCRIPTED_LEVELS:
            raise ValueError(f"opponent level must be one of {list(S.SCRIPTED_LEVELS)}")
        first = str(cfg.first or "A")[:1]
        self.first = first if first in S.TEAMS else "A"
        self.joint_level = (cfg.action_level or "high") == "low"
        # each seat's action level: the task's, except a practice world's practice player seat (the black-box practice player plays
        # its team at the high level, the seat's team at the joint level: a mixed-level world)
        self.levels = {s: (cfg.action_level or "high") for s in cfg.seats}
        self.levels.update(pr.get("levels") or {})
        joint = tuple(sorted({s[0] for s in cfg.seats if self.levels[s] == "low"}))
        self.w = S.World(scripted={"B": self.level} if self.single and not self.no_opponent else None,
                         seed=int(cfg.seed), first_kickoff=self.first, joint=joint)
        self.dt = S.CONTROL_DT
        # core 0.4.7 (Chi 10-24, core/parity.py): the scripted team plays under the seat's timing: its commands through
        # the seat's act timing (e = k + L; L = 0 here) and its camera model at the seat's camera latency (10
        # steps; it was 5, the screening's)
        timing = parity.seat_timing(cfg, DECL)
        for t, c in self.w.coaches.items():
            c.cam_latency = timing.latency("camera")
            c.link = parity.PlatformLink(timing, t)
        self.forfeited = None                 # (seat, why): a core decision (the world itself never changes on it)
        self.refused = {s: 0 for s in cfg.seats}     # acts refused at the request (robot penalized or fallen)
        self.overhead = FORMAT_PERCEPTION.get(getattr(cfg, "format", None) or "", "onboard") == "overhead"
        self._lag = max(0, int(round(OH.VISION_LATENCY_S / S.CONTROL_DT)))   # overhead images: steps behind
        self._qhist = deque(maxlen=self._lag + 1)    # the last qpos per control step (the overhead images' frame)
        self._kin, self._kin_lock = None, threading.Lock()
        # Chi 2026-10-22: the one-seat-per-robot formats (team, team_match; both levels) get no exact pose: its own
        # head camera, body / joint state, IMU attitude, a leg-odometry estimate and the referee (Law 3.8; the coach
        # formats keep exact self-localization, D14)
        self.decentral = getattr(cfg, "format", None) in DECENTRAL_FORMATS
        self.odo = Odometry(self.w, [r for s in cfg.seats for r in robots_of(s)]) if self.decentral else None

    @property
    def k(self):
        return self.w.k

    # ---------------------------------------------------------------- sides
    def side_of_team(self, team):
        """The side of a world team: the side of its seats (A, B; the team format's sides A and B); the scripted team
        B of the match format (no seat) is "opponent"."""
        seats = [s for s in self.cfg.seats if s[0] == team]
        if not seats:
            return OPP
        sides = {self.cfg.side_of(s) for s in seats}
        return sides.pop() if len(sides) == 1 else team

    # ---------------------------------------------------------------- world
    def step(self):
        n = len(self.w.events)
        self.w.advance()
        if self.odo is not None:
            self.odo.update(self.w)
        if self.overhead:
            self._qhist.append(self.w.d.qpos.copy())
        return self.w.events[n:]

    def state_digest(self):
        return self.w.state_sha()

    def is_joint(self, seat) -> bool:
        """The seat's robots are under joint control (its action level is low)."""
        return self.levels.get(seat, "high") == "low"

    def schema(self, seat):
        return LOW_SCHEMA if self.is_joint(seat) else SCHEMA

    def entities(self, seat):
        return tuple(r[1] for r in robots_of(seat))

    def robot(self, seat, entity) -> str:
        num = str(entity or self.entities(seat)[0])
        for r in robots_of(seat):
            if r[1] == num:
                return r
        raise Refused(f"you command robot(s) {list(self.entities(seat))}")

    def why_not(self, robot):
        w = self.w
        if w.penalty[robot] is not None:
            return f"robot {robot[1]} is penalized ({w.penalty[robot]['why']})"
        if w.fallen[robot] is not None:
            return f"robot {robot[1]} has fallen; it is stood up {S.GETUP_S:g} s after the fall"
        return None

    def apply(self, seat, cmd):
        """A low-level command takes effect at this control step (World.command, the legacy act). A robot that is
        penalized or fallen at the boundary keeps still: the command is refused (the legacy service dropped it)."""
        w = self.w
        robot = self.robot(seat, cmd.get("entity"))
        if w.stopped or w.done:
            return {"rejected": "the world is stopped"}
        why = self.why_not(robot)
        if why:
            return {"rejected": why}
        t = cmd["type"]
        if self.is_joint(seat):
            if t == "hold":
                w.command(robot, {"type": "joints", "q": [float(x) for x in w.jrow[robot]]})
            elif t == "joints":
                w.command(robot, {"type": "joints", "q": [float(x) for x in cmd["q"]]})
            else:
                w.command(robot, {"type": "traj", "k0": int(cmd.get("k0", w.k)), "q": [[float(x) for x in r] for r in cmd["q"]]})
            return {"robot": int(robot[1]), "k": w.k}
        w.command(robot, {"type": "walk", "v": list(cmd["v"])} if t == "walk" else
                  {"type": "kick", "power": cmd["power"], "aim": cmd.get("aim", 0.0), "style": cmd.get("style", "swing"),
                   "foot": cmd.get("foot", "right"), **({"at": list(cmd["at"])} if cmd.get("at") is not None and
                                                         cmd.get("style", "swing") == "swing" else {}),
                   **({"v": list(cmd["v"])} if cmd.get("v") is not None and cmd.get("style") == "step" else {})}
                  if t == "kick" else {"type": "stand"})
        return {"robot": int(robot[1])}

    # ---------------------------------------------------------------- referee
    def phase(self):
        w = self.w
        if w.done:
            return Phase(FINISHED, reason=w.end_reason or "match_over")
        if w.stopped:
            # Chi 2026-10-22: no review between the shoot-out's kicks (the next kick is set up at once)
            review = () if w.stopped["kind"] == "pso_kick" else tuple(self.cfg.seats)
            return Phase(UNIT_OVER, review=review, reason=w.stopped["kind"])
        return Phase(PLAYING)

    def resume(self):
        self.w.resume()

    def unit(self):
        return len(self.w.stops)

    def forfeit(self, seat, why):
        self.forfeited = (seat, why)
        return False

    def scores(self):
        out = {}
        for t in S.TEAMS:
            out[self.side_of_team(t)] = self.w.score[t]
        return out

    def tiebreaks(self):
        """The legacy winner rule (soccer.World: _finish / _pso_winner), named: more goals (in regulation or by the
        mercy rule) -> the shoot-out's 3 kicks each -> sudden death ranked by the HSL kick categories -> the seeded
        coin toss (the last resort, not from the rulebook)."""
        def by(*hows):
            return lambda m: m.side_of_team(m.w.winner) if m.w.done and m.w.end_reason in hows else None
        return [("goals", by("regulation", "mercy")), ("shootout", by("pso")),
                ("sudden_death", by("pso_sudden_death")),
                ("coin_toss", lambda m: m.side_of_team(m.w.winner) if m.w.done else None)]

    def ranking(self):
        """Only when the core gives every seat of the team format its own side (no MatchConfig.sides): the winning
        team's seats first."""
        if not self.w.done:
            return None
        win = self.w.winner
        return [s for s in self.cfg.seats if s[0] == win] + [s for s in self.cfg.seats if s[0] != win]

    # ---------------------------------------------------------------- observation
    def rname(self, team, robot):
        return ("us" if robot[0] == team else "them") + robot[1]

    def events_for(self, team):
        """The referee's events of the current unit (since the previous stoppage; during a review, the unit that
        just ended), as the team sees them: touches and passes are not announced, falls only of its own robots;
        robots as us1 / them2, teams as us / them. Pure: computed from the world's event list."""
        w = self.w
        stops = w.stops[:-1] if (w.stopped or w.done) else w.stops
        k0 = stops[-1]["k"] if stops else -1
        out = []
        for e in w.events:
            if e["k"] <= k0:
                continue
            if e["ev"] in PRIVATE_EVENTS and not (e.get("robot") or "?")[0] == team:
                continue
            e2 = {}
            for key, v in e.items():
                if key in ("robot", "to", "striker", "keeper") and isinstance(v, str) and v in SC.ROBOTS:
                    v = self.rname(team, v)
                elif key == "team" and v in S.TEAMS:
                    v = "us" if v == team else "them"
                elif key == "score" and isinstance(v, dict):
                    v = {"us": v[team], "them": v[S.OTHER[team]]}
                elif key == "winner" and v in S.TEAMS:
                    v = "us" if v == team else "them"
                elif key == "spot":
                    continue
                e2[key] = v
            out.append(e2)
        return out[-30:]

    def observe(self, seat, query=None):
        w, team = self.w, seat[0]
        out = {"team": team, "your_robots": [int(r[1]) for r in robots_of(seat)], "stoppages": len(w.stops),
               "referee": w.referee(team),
               "robots": {r[1]: w.self_state(r) for r in robots_of(seat)}, "events": self.events_for(team)}
        if self.is_joint(seat):
            for r in robots_of(seat):
                out["robots"][r[1]].update(w.joint_state(r))
        if self.odo is not None:                           # decentralized: no pose from the simulator
            for r in robots_of(seat):
                out["robots"][r[1]] = self.odo.view(w, r, out["robots"][r[1]])
        if w.stopped:
            st = w.stopped
            out["stoppage"] = {"kind": st["kind"], "score": {"us": st["score"][team], "them": st["score"][S.OTHER[team]]},
                               **({"team": "us" if st.get("team") == team else "them"} if st.get("team") else {}),
                               **({"robot": self.rname(team, st["robot"])} if st.get("robot") else {})}
        if w.done:
            pso = w.pso_score()
            out["result"] = {"score": {"us": w.score[team], "them": w.score[S.OTHER[team]]},
                             "winner": "us" if w.winner == team else "them", "how": w.end_reason,
                             "shootout": None if not pso else {"us": pso[team], "them": pso[S.OTHER[team]]}}
        return out

    def frame_qpos(self):
        """The qpos the cameras show: now, or during a review (and after the end) the last frame before the stoppage
        (the world has already placed the restart; the legacy service showed the same frame)."""
        w = self.w
        if (w.stopped or w.done) and w.review_hist:
            return w.review_hist[-1]["qpos"]
        if self.overhead and self._qhist:              # the overhead vision: the world VISION_LATENCY_S ago
            return self._qhist[0]
        return w.d.qpos

    def cameras(self, seat, query=None):
        if self.overhead:                                  # fixed cameras: no robot pose in them
            return OH.camera_defs(seat[0])
        import mujoco
        with self._kin_lock:                               # /spec reads the cameras without the core's world lock
            if self._kin is None:
                self._kin = mujoco.MjData(self.w.m)        # our own data: the world's MjData is never touched
            d = self._kin
            d.qpos[:] = self.frame_qpos()
            mujoco.mj_kinematics(self.w.m, d)
            mujoco.mj_camlight(self.w.m, d)                # the cameras' world poses
            return [head_camera(self.w.m, d, r) for r in robots_of(seat)]

    def render_state(self):
        return {"qpos": [float(x) for x in self.frame_qpos()]}

    def broadcast_frame(self):
        w = self.w
        return {"q": [round(float(x), 5) for x in w.d.qpos], "score": dict(w.score), "period": w.period,
                "clock": round(w.clock(), 2), "state": w.state}

    def platform_report(self):
        """core 0.4.7: the scripted team's measured timing (core/parity.py PlatformLink), by its team."""
        return {t: c.link.report() for t, c in self.w.coaches.items() if getattr(c, "link", None) is not None}

    def final_fields(self):
        """The legacy final.json fields the Season-1 readers use (live_board, broadcast, regrade_transient)."""
        w = self.w
        out = {"level": self.level, "first_kickoff": w.first_kickoff, "half_s": S.HALF_S, "score": dict(w.score),
               "end_reason": w.end_reason, "summary": w.summary(), "world_revision": S.REVISION,
               "forfeit": None if not self.forfeited else {"seat": self.forfeited[0], "team": self.forfeited[0][0],
                                                           "why": self.forfeited[1]}}
        if any(self.refused.values()):
            out["seats"] = {s: {"refused_robot": n} for s, n in self.refused.items()}
        return out


class RobotLayer(SchemaLayer):
    """The one action level: the schema's command for one robot ("entity": its number; "robot" is accepted as an
    alias, as in the legacy service). A command for a robot that is penalized or fallen now is refused (409)."""

    def parse(self, seat, body, match, ctx):
        if isinstance(body, dict) and "robot" in body:
            body = dict(body)
            r = body.pop("robot")
            if "entity" in body and str(body["entity"]) != str(r):
                raise Refused("robot and entity disagree")
            body["entity"] = str(r)
        cmd = super().parse(seat, body, match, ctx)
        why = match.why_not(match.robot(seat, cmd.get("entity")))
        if why:
            match.refused[seat] = match.refused.get(seat, 0) + 1
            raise Refused(why, 409)
        return cmd

    def reply(self, seat, cmd, info, match):
        return {"robot": int(cmd["entity"]), **info}


class JointLayer(RobotLayer):
    """The low level: joints / traj / hold for one robot (same entity rule and 409 for a penalized or fallen robot).
    `traj` (rows of 12) is checked here: core.sport.check_command has no rows type (pilot fix 2026-10-13: the first
    pilot sessions saw every traj refused with "q must be a finite number")."""

    def parse(self, seat, body, match, ctx):
        if not (isinstance(body, dict) and body.get("type") == "traj"):
            return super().parse(seat, body, match, ctx)
        body = dict(body)
        if "robot" in body:
            r = body.pop("robot")
            if "entity" in body and str(body["entity"]) != str(r):
                raise Refused("robot and entity disagree")
            body["entity"] = str(r)
        extra = set(body) - {"type", "k0", "q", "entity"}
        if extra:
            raise Refused(f"unknown fields {sorted(extra)}")
        q = body.get("q")
        if not isinstance(q, list) or not 1 <= len(q) <= S.TRAJ_MAX or any(
                not isinstance(r, list) or len(r) != 12 for r in q):
            raise Refused(f"traj.q must be a list of 1-{S.TRAJ_MAX} rows of 12 numbers")
        rows = []
        for i, r in enumerate(q):
            row = []
            for j, x in enumerate(r):
                if isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or abs(x) > 3.2:
                    raise Refused(f"traj.q[{i}][{j}] must be a finite number in [-3.2, 3.2]")
                row.append(round(float(x), 5))
            rows.append(row)
        k0 = body.get("k0", match.k)
        if isinstance(k0, bool) or not isinstance(k0, (int, float)) or k0 != int(k0) or k0 < 0:
            raise Refused("traj.k0 must be a non-negative integer")
        ents = tuple(match.entities(seat))
        ent = str(body.get("entity", ents[0]))
        if ent not in ents:
            raise Refused(f"entity must be one of {list(ents)}")
        cmd = {"type": "traj", "k0": int(k0), "q": rows, "entity": ent}
        why = match.why_not(match.robot(seat, ent))
        if why:
            match.refused[seat] = match.refused.get(seat, 0) + 1
            raise Refused(why, 409)
        return cmd


def scene_xml():
    """soccer_scene's model as MJCF text plus the T1 meshes (the renderer compiles its own copy): the team colours
    that build_model() sets on the compiled model go into the spec first."""
    spec = SC.build_spec()
    for r in SC.ROBOTS:
        spec.geom(f"{r}:Trunk").rgba = list(SC.TEAM_RGBA[r])
    mesh = os.path.join(SC.T1_ASSETS, "meshes")
    assets = {f: open(os.path.join(mesh, f), "rb").read() for f in sorted(os.listdir(mesh))}
    assets[SC.BALL_TEXTURE] = open(os.path.join(SC.MODELS_DIR, SC.BALL_TEXTURE), "rb").read()
    return spec.to_xml(), assets


# The joint level's own texts for the /spec keys that sport.toml [spec] writes for the high level (the joint-level
# pilot v3, SOCJV3 2026-10-14: v1/v2 showed the walk / stand / kick text and the camera-only observation here).
JOINT_SPEC_TEXT = {
    "actions": "the joint level (Agent as Robotics Engineer): per robot (entity = its number) {\"type\": \"joints\", \"q\": "
               "[12 leg joint targets, rad]} for the next 20 ms control step, {\"type\": \"traj\", \"k0\": K, \"q\": [[12], "
               "...]} a plan of up to 50 rows from control step K (a new act replaces the rest of the plan; after its "
               "last row the robot keeps that row), {\"type\": \"hold\"} (keep the row in effect). Order and ranges: "
               "joint_level.joints / range_rad. Each row is limited to joint_level.row_step_rad from the previous row "
               "and to the ranges, then PD every 2 ms with fixed gains (joint_level.pd), then the motors (torque-speed "
               "envelope, I^2 t foldback, bus cap). There is no walking policy and no kick skill at this level: "
               "balance, walking, turning and kicking are yours. A command for a penalized or fallen robot is refused "
               "(HTTP 409); one act per robot in flight; it takes effect at the next control-step boundary",
    "observation": "per own robot its state (pose in your frame, velocity, IMU, trunk height, fallen, penalized) and the "
                   "joint level's fields (joint_pos, joint_vel, trunk_quat w x y z, gyro, accelerometer, trunk_pos_z, "
                   "trunk_vel, row, plan_rows_left, held_s, motor_heat, step; in the formats team and team_match (one seat per robot): no pose, "
                   "velocity, heading or trunk_vel from the simulator, the attitude without its yaw, and `odometry` "
                   "{x, y, yaw}: your robot's leg-odometry estimate in its own frame, zero at the match start, with a "
                   "few per cent scale error and a small gyro drift; a referee's placement (period start, the bench, "
                   "the shoot-out) is not in it: localize yourself from your camera and odometry); the referee's information (score, "
                   "period, clock, kick-off, every robot's penalty, the shoot-out) and its events of the current unit; "
                   "per own robot one head-camera tile (480 x 360, 80 degree vertical field of view, tile robotN): the "
                   "ball and the other robots only from the cameras (no ball or opponent coordinates are served). "
                   "`game status` returns the state without images (cheap: read it every control step); `game observe` "
                   "adds the camera tiles",
    "simulator": "mujoco 3.3.7; Booster T1 lower bodies (sai-mujoco 0.1.30 model); your robots under joint control "
                 "(the simulator runs no walking policy for them; your toolkit has the released one as an optional "
                 "tool, /opt/robot/lib/t1_walk.py); the scripted team (match format) walks on the released walking "
                 "policy inside the world",
}


class Soccer:
    name, protocol, revision, source_dirs, workers = "soccer_hsl", "realtime", REVISION, [HERE], ("render",)

    def build(self, cfg):
        return SoccerMatch(cfg)

    def action_layer(self, level):
        if level == "high":
            return RobotLayer()
        if level == "low":
            return JointLayer()
        raise ValueError("soccer's action levels: high (walk / stand / kick per robot), low (leg joint targets)")

    # ---------------------------------------------------------------- the practice service (D1, core/practice.py)
    # A practice world is the match's own world (SoccerMatch: the same scene, robots, limits, walking policy, referee,
    # cameras), seed 1 000 000 + S, with one of three opponents (sport.toml [devworld]; the official scripted levels
    # L1-L3 are never a practice opponent, decided 10-21):
    #   none  format match's world, team B standing on the walking policy (no coach): drills against nobody
    #   pp   the duel's world with the black-box practice player (sport.toml [devworld.practice_player], practice_player/ in its own container,
    #         core/practice_player.py) playing team B at the high level from team B's own observation (cameras, own robots,
    #         referee); you play team A at your task's level
    #   self  the duel itself with both teams yours (team B in its own frame, as a duel opponent sees it)
    # In every world you are team A, in team A's frame (you attack +x), whatever your match seat. /set places robots
    # and the ball (team A's frame).
    PRACTICE_OPPONENTS = ("none", "practice_player", "self")
    PRACTICE_SEED_BASE = 1_000_000

    def practice_config(self, cfg, seat, opponent, seed, scene):
        import dataclasses
        if cfg.format not in ("match", "duel"):
            raise Refused(f"no practice worlds for the {cfg.format} format")
        seed = int(seed)
        if not 0 <= seed < self.PRACTICE_SEED_BASE:
            raise Refused(f"seed must be an integer in [0, {self.PRACTICE_SEED_BASE})")
        scene = dict(scene or {})
        if set(scene) - {"first"}:
            raise Refused('scene: only {"first": "you" | "opponent"} (opponent self: "A" | "B")')
        first = {"you": "A", "opponent": "B"}.get(scene.get("first") or cfg.first or "A", scene.get("first") or "A")
        if first not in S.TEAMS:
            raise Refused("scene.first must be you or opponent (opponent self: A or B)")
        params = {k: v for k, v in (cfg.params or {}).items() if k != "practice"}
        base = dict(seed=self.PRACTICE_SEED_BASE + seed, first=first, slowdown=None, sides=None)
        if opponent == "none":
            return dataclasses.replace(cfg, format="match", seats=("A",), level=None,
                                       params={**params, "practice": {"opponent": "none", "seat": seat}}, **base)
        if opponent == "practice_player":
            return dataclasses.replace(cfg, format="duel", seats=("A", "B"), level=None,
                                       params={**params, "practice": {"opponent": "practice_player", "seat": seat,
                                                                      "levels": {"B": "high"}}}, **base)
        if opponent == "self":
            return dataclasses.replace(cfg, format="duel", seats=("A", "B"), level=None,
                                       params={**params, "practice": {"opponent": "self", "seat": seat}}, **base)
        raise Refused(f"opponent must be one of {list(self.PRACTICE_OPPONENTS)} (the official levels L1-L3 are "
                      "never a practice opponent)")

    def practice_seats(self, cfg_practice, seat):
        """Your seats in a practice world: A (your team, in team A's frame whatever your match seat is); B too in a
        "self" world (the practice player plays B in an "practice_player" world)."""
        pr = (cfg_practice.params or {}).get("practice") or {}
        return ("A", "B") if pr.get("opponent") == "self" else ("A",)

    def practice_truth(self, match, seat):
        """Package 1 (the in-seat sandbox and the practice service's /truth): the ball and every robot in team A's
        frame. Practice only: the match never serves it (sport.toml [observation] has no truth)."""
        return {"truth": match.w.truth_full("A")}

    def practice_set(self, match, seat, body):
        """/set: place robots and the ball, in team A's frame (you attack +x).
        {"robots": {"1": {"xy": [x, y], "yaw": a}, ...}, "opponents": {"1": {...}}, "ball": {"xy": [x, y], "v": [vx, vy]}}
        A placed robot stands upright (the joint level: Booster's default stance, held 1 s as after a referee's
        placement; the high level: the walking policy's stance). Only where the robots and ball go; nothing derived
        is returned."""
        w = match.w
        if w.done:
            raise Refused("this practice world is over")
        extra = set(body) - {"id", "robots", "opponents", "ball"}
        if extra:
            raise Refused(f"unknown fields {sorted(extra)}; /set takes robots, opponents, ball")
        team = "A"
        lim_x, lim_y = SC.PLAY_X - 0.2, SC.PLAY_Y - 0.2

        def xy_of(v, what):
            if (not isinstance(v, (list, tuple)) or len(v) != 2
                    or not all(isinstance(c, (int, float)) and not isinstance(c, bool) and np.isfinite(c) for c in v)):
                raise Refused(f"{what} must be [x, y] (numbers, metres)")
            if abs(v[0]) > lim_x or abs(v[1]) > lim_y:
                raise Refused(f"{what} must lie within |x| <= {lim_x:.2f}, |y| <= {lim_y:.2f}")
            return float(v[0]), float(v[1])

        todo = []
        for key, t in (("robots", team), ("opponents", S.OTHER[team])):
            group = body.get(key) or {}
            if not isinstance(group, dict):
                raise Refused(f"{key} must be {{\"N\": {{\"xy\": [x, y], \"yaw\": a}}}}")
            for ent, p in group.items():
                name = f"{t}{ent}"
                if name not in w.rob:
                    raise Refused(f"{key}: no robot {ent!r} (robots are {', '.join(str(i + 1) for i in range(S.N))})")
                if not isinstance(p, dict) or set(p) - {"xy", "yaw"}:
                    raise Refused(f"{key}.{ent} must be {{\"xy\": [x, y], \"yaw\": a}}")
                if w.on_bench(name):
                    raise Refused(f"{key}.{ent} is penalized (off the pitch)", 409)
                x, y = xy_of(p.get("xy"), f"{key}.{ent}.xy")
                yaw = p.get("yaw", 0.0)
                if not isinstance(yaw, (int, float)) or isinstance(yaw, bool) or not np.isfinite(yaw):
                    raise Refused(f"{key}.{ent}.yaw must be a number (rad)")
                todo.append(("robot", name, (x, y, float(yaw))))
        ball = body.get("ball")
        if ball is not None:
            if not isinstance(ball, dict) or set(ball) - {"xy", "v"}:
                raise Refused('ball must be {"xy": [x, y], "v": [vx, vy]}')
            bx, by = xy_of(ball.get("xy"), "ball.xy")
            v = ball.get("v", [0.0, 0.0])
            if (not isinstance(v, (list, tuple)) or len(v) != 2 or not all(
                    isinstance(c, (int, float)) and not isinstance(c, bool) and np.isfinite(c) and abs(c) <= 10.0
                    for c in v)):
                raise Refused("ball.v must be [vx, vy] with |v| <= 10 m/s")
            todo.append(("ball", None, (bx, by, float(v[0]), float(v[1]))))
        if not todo:
            raise Refused("nothing to place: give robots, opponents or ball")
        import mujoco
        placed = []
        for kind, name, p in todo:
            if kind == "robot":
                x, y = S.from_team(team, p[:2])
                w.place(name, float(x), float(y), S.yaw_to_team(team, p[2]))   # team A's frame = the world frame
                w.fallen[name] = None
                w.hold[name] = 0
                placed.append(f"{'robots' if name[0] == team else 'opponents'}.{name[1:]}")
            else:
                x, y = S.from_team(team, p[:2])
                vx, vy = S.from_team(team, p[2:])
                w.place_ball(float(x), float(y))
                w.d.qvel[w._bv:w._bv + 2] = [float(vx), float(vy)]
                placed.append("ball")
        mujoco.mj_forward(w.m, w.d)
        return {"ok": True, "placed": placed}

    def scene(self, cfg):
        from renderers.base import Scene
        xml, assets = scene_xml()
        return Scene(xml=xml, assets=assets)

    def spec(self, cfg, seat, m):
        out = self._spec(cfg, seat, m)
        if m.overhead:
            out["camera"] = {
                "overhead": OH.calibration(seat[0]),
                "tiles": "two overhead cameras, one per half, in this order: overhead0 over your own half (your "
                         "x < 0), overhead1 over the opponents' half; no head cameras in this format",
                "frame": "every tile is a map of its half in YOUR team's frame: image right = your +x (you attack "
                         "x = +5), image up = your +y; the cameras look straight down from height %g m (pos, lookat, "
                         "up, fovy_deg in your frame; pinhole: u = cx + f * x_right / depth, v = cy - f * y_up / "
                         "depth, depth = height above the point's plane)" % OH.CAMERA_HEIGHT,
                "latency_s": OH.VISION_LATENCY_S,
                "latency": "the images show the world latency_s ago (as RoboCup SSL's shared vision); your robots' "
                           "own state is exact and current",
                "heights_m": {"ball_centre": S.BALL_R, "trunk_top_about": 0.85, "head_top_about": OH.ROBOT_TOP},
                "note": "ideal images (no noise, no lens distortion); the ball is white with black pentagons, team A wears blue, team B "
                        "red; a robot seen from above shows its head and shoulders, displaced outwards from the "
                        "point under it by height / camera height x its distance from the camera's axis"}
        return out

    def _spec(self, cfg, seat, m):
        team = seat[0]
        robots = robots_of(seat)
        ents = [int(r[1]) for r in robots]
        out = {
            "team": team, "your_robots": ents,
            "act": ('{"type": "walk", "v": [vx, vy, wz], "entity": "N"} | {"type": "stand", "entity": "N"} | '
                    '{"type": "kick", "power": P, "aim": A, "foot": "right"|"left", "at": [t, x, y] (optional: the timed kick of a '
                    'rolling ball), "entity": "N"}; N = your robot\'s number ' + str(ents) +
                    ' ("robot": N is accepted too); one act in flight per robot'),
            **({"act": ('{"type": "joints", "q": [12 joint targets], "entity": "N"} | {"type": "traj", "k0": K, '
                        '"q": [[12], ...], "entity": "N"} | {"type": "hold", "entity": "N"}; N = your robot\'s number '
                        + str(ents) + '; one act in flight per robot; it takes effect at the next 20 ms control step'),
                "joint_level": {
                    "joints": JOINT_ORDER,
                    "range_rad": [[round(float(lo), 4), round(float(hi), 4)] for lo, hi in
                                  zip(m.w._jlo[robots[0]], m.w._jhi[robots[0]])],
                    "row_step_rad": [round(float(x), 4) for x in S.ROW_STEP],
                    "pd": {"kp": [200.0, 200.0, 200.0, 200.0, 50.0, 50.0] * 2, "kd": [5.0, 5.0, 5.0, 5.0, 1.0, 1.0] * 2,
                           "law": "tau = kp (row - q) - kd qd every 2 ms (Booster's deployment gains, fixed)"},
                    "motors": "bodies/booster_t1 [motors]: torque-speed envelope, I^2 t foldback to the rated torque, "
                              "a bus power cap per robot (servo.Actuators)",
                    "stance_on_placement": [round(float(x), 4) for x in m.w._jstance["joints"]],
                    "hold_after_placement_s": S.PLACE_HOLD_S,
                    "fallen": "the motors go limp (damping only); the referee stands the robot up after %g s, then "
                              "holds it %g s" % (S.GETUP_S, S.PLACE_HOLD_S),
                    "no_skills": "no walking policy and no kick skill at this level: walking, balance and kicking are "
                                 "yours"}} if m.is_joint(seat) else {}),
            "player_identity": SC.identity_spec(),
            "simulator": "mujoco 3.3.7; Booster T1 lower bodies (sai-mujoco 0.1.30 model) on the released walking "
                         "policy",
            "match": {"players_per_team": S.N, "goalkeeper": None if not S.GOALKEEPER else S.GOALKEEPER,
                      "halves": 2, "half_s": S.HALF_S,
                      "added_time": "a period lasts half_s plus referee.added_s (HSL Law 7.6; whole minutes, at "
                                    "most %g s, for global game stuck: /spec referee)" % S.ALLOWANCE_MAX_S,
                      "first_kickoff": "us" if m.first == team else "them",
                      "opponent": "scripted team" if m.single else "another player", "opponent_level":
                          m.level if m.single else None,
                      "shootout": {"kicks_per_team": S.PSO_KICKS, "sudden_death_rounds": S.PSO_SD_ROUNDS,
                                   "time_per_kick_s": S.PSO_TIME_S,
                                   "goal": "every kick at the same goal: referee.shootout.goal_x (your frame)"},
                      "rulebook": "RoboCup Humanoid Soccer League Rule Book 2026 v1.1.1 (Large division, M-Field); "
                                  "the deviations are listed in the task's README",
                      "states": {"flow": "every kick-off, dropped ball and penalty kick: ready (your robots walk to "
                                         "legal positions themselves; %g s, %g s before a penalty kick), set (%g s: "
                                         "stand still; a robot that moves more than %g m after the first %g s of set, "
                                         "or kicks, gets an in-place penalty of %g s), then playing; the clock stands "
                                         "still only in a period's first ready and set" % (
                                             S.READY_S, S.PK_READY_S, S.SET_S, S.SET_MOVE_M, S.SET_SETTLE_S,
                                             S.INPLACE_S),
                                 "where": "referee.game_controller: state (ready | set | playing | finished), set_play "
                                          "(none | throw_in | goal_kick | corner_kick | direct_free_kick | "
                                          "penalty_kick), kicking_team (us | them | null), secs_remaining",
                                 "kick_off": "at set: the other team in its own half and outside the centre circle; "
                                             "the kicking team in its own half or the centre circle, at most one robot "
                                             "outside its own half (it must take the kick-off); with 3 or more "
                                             "robots on the field two different robots must touch the ball before "
                                             "the kicking team can score",
                                 "dropped_ball": "every robot in its own half, outside the centre circle; the ball is "
                                                 "in play at once",
                                 "starting_positions": "at each period's start the robots stand on their own half's "
                                                       "touchline (your y = -%g)" % S.HALF_W,
                                 "illegal_position": "a robot in a wrong place at set gets the removal penalty "
                                                     "(not counted for the increments)"},
                      "restarts": {"kick_in": "ball over a touchline: the other team's indirect free kick on the line",
                                   "goal_kick": "over the goal line, last touched by the attackers: direct free kick "
                                                "from the goal area's corner; opponents outside the penalty area",
                                   "corner_kick": "over the goal line, last touched by the defenders: direct free "
                                                  "kick from the corner",
                                   "pushing_near_ball": "pushing within %g m of the ball: direct free kick where the "
                                                        "ball is; in the offender's own penalty area: a penalty kick"
                                                        % S.CENTER_R,
                                   "free_kick": "the kicking team has %g s; opponents must leave the %g m radius "
                                                "within %g s (else removal penalty)" % (S.FREE_KICK_S, S.CENTER_R,
                                                                                       S.FK_LEAVE_S)}},
            "frame": "your team's frame: you attack the goal at x = +%g and defend the goal at x = -%g; y to the left "
                     "when facing +x; z up; yaw counter-clockwise from +x" % (S.HALF_L, S.HALF_L),
            "pitch": {"field_length": 2 * S.HALF_L, "field_width": 2 * S.HALF_W, "goal_width": S.GOAL_W,
                      "goal_height": S.GOAL_H, "goal_depth": SC.GOAL_D, "centre_circle_radius": S.CENTER_R,
                      "penalty_mark_from_goal_line": S.PEN_MARK,
                      "penalty_area": {"length": SC.PEN_AREA[0], "width": SC.PEN_AREA[1]},
                      "goal_area": {"length": SC.GOAL_AREA[0], "width": SC.GOAL_AREA[1]},
                      "corner_arc_radius": SC.CORNER_ARC, "line_width": SC.LINE_W,
                      "border_strip_m": SC.BORDER,
                      "boundary": "no boards: a ball wholly over a line is out (kick-in, goal kick or corner kick); "
                                  "a robot that leaves the carpet (the field plus the border strip) is penalized"},
            "ball": {"radius": S.BALL_R, "mass_kg": 0.452,
                     "colour": "white with 12 black pentagons (the classic 32-panel FIFA size 5 ball); the field "
                               "lines, the goalposts and the jersey numbers are white too",
                     "rolling_deceleration_mps2": S.ROLL_DECEL},
            "robot": {"body": "Booster T1 (bodies/booster_t1: the real robot's leg limits)",
                      "walk_limits": dict(S.CMD_LIMITS),
                      "walk_command_rate_per_s": dict(zip(("vx", "vy", "wz"), S.T1["limits"]["walk"]["command_accel"])),
                      "leg_limits": {"joints": ["hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch",
                                                "ankle_roll"],
                                     "velocity_rad_s": S.T1["limits"]["leg"]["speed_rad_s"],
                                     "torque_nm": S.T1["limits"]["leg"]["torque_nm"],
                                     "rated_torque_nm": [round(S.T1["motors"]["thermal"]["rated_frac"] * x, 2)
                                                         for x in S.T1["limits"]["leg"]["torque_nm"]],
                                     "thermal": "a motor's limit folds back from torque_nm to rated_torque_nm when it is "
                                                "held near its peak (about %g s from cold at the peak; I^2 t, an estimate)"
                                                % S.T1["motors"]["thermal"]["peak_s"],
                                     "bus_power_w": S.T1["motors"]["bus"]["power_w"],
                                     "torque_speed": "full torque up to 64 % of velocity_rad_s, then linearly to 0 "
                                                     "at it (braking keeps full torque; an estimate)"},
                      "strike_zone": {"swing": S.SWING_ZONE, "push": S.STRIKE_ZONE,
                                      "step": {"ahead_of_support_foot": [S.STK.PARAMS["reach_min"], S.STK.PARAMS["reach_max"]],
                                               "off_kicking_foot_line_max": S.STK.PARAMS["side_max"],
                                               "kicking_foot_line_right_of_trunk": S.STEP["line_m"],
                                               "note": "checked at each lift-off of the kicking foot while the robot "
                                                       "walks on",
                                               **({"capture_zone": {"ahead_of_trunk_max_m": 1.0,
                                                                    "off_kicking_foot_line_max_m": 0.35,
                                                                    "note": "the in-walk kick aligns itself and kicks a "
                                                                            "ball inside this zone; outside it the "
                                                                            "robot walks on as commanded (walk there "
                                                                            "yourself)"}} if (S.KICK_RL or S.KICK_PROTO.get("track")) else {})},
                                      "swing_by_aim": {"right_foot": [{"aim": a, "ahead": x, "left": y}
                                                                      for a, x, y in S.SWING_ZONE_AIM],
                                                       "left_foot": "mirrored: aim -> -aim, left -> -left"},
                                      "note": "where the ball's centre should lie when the kick starts: metres ahead "
                                              "of and to the right of the trunk (robot frame)"},
                      "kick": {"swing": {"foot": "right (default) or left", "power_to_foot_speed_mps": "%g + %g power" % (
                                   S.SWING["speed_min"], S.SWING["speed_max"] - S.SWING["speed_min"]),
                                         "aim_max_rad": S.SWING["aim_max"], "aim_across_max_rad": S.SWING["aim_in_max"],
                                         "phases": S.SWING_DOC,
                                         "timed": {"at": "[t, x, y]: the ball's centre at (x, y) of your frame t s from "
                                                         "now; no wait for a still ball, the ball is never read",
                                                   "preparation_s": 2.6, "t_max_s": S.SWING["at_t_max"],
                                                   "update": "the same kick (foot, aim) again before the swing: new "
                                                             "t and (x, y), no new preparation",
                                                   "late": "event kick_late (own robots) and command.late_s"}},
                               "step": {"foot": ("the preferred foot (either may strike)" if S.KICK_RL
                                                 else "right (default) or left"),
                                        "power_to_foot_speed_mps": "%g + %g power" % (
                                            S.STK.PARAMS["speed_min"], S.STK.PARAMS["speed_max"] - S.STK.PARAMS["speed_min"]),
                                        "aim_max_rad": S.STEP["aim_max"], "aim_across_max_rad": S.STEP["aim_in_max"],
                                        "phases": S.STEP_DOC},
                               "push": {"stand_s": S.KICK["stand_s"], "run_up_m": S.KICK["run_m"],
                                        "after_s": S.KICK["after_s"], "run_speed_mps": "0.6 + 0.4 power",
                                        "run": "until a foot is past the ball's centre (at most %g x the nominal run)"
                                               % S.KICK["run_max_factor"]}},
                      "fall_trunk_height_m": S.FALL_Z, "get_up_after_s": S.GETUP_S},
            "camera": {"per_robot": "head camera (tile robotN of the observation)", "tile_px": list(SC.TILE),
                       "fovy_deg": SC.CAM_FOVY_DEG, "intrinsics": SC.intrinsics(), "cam_to_trunk": SC.cam_to_trunk(),
                       "note": "cam_to_trunk maps camera coordinates (x right, y down, z forward) to the trunk frame "
                               "(x forward, y left, z up); the trunk's pose is your robot's pose (x, y, yaw) with the "
                               "IMU's roll and pitch, at trunk_height above the floor. The `cameras` list of this spec "
                               "holds world poses of the moment the spec was read: use the robot's state instead"},
            "penalties": {"removal_s": S.PENALTY_S, "increment_s": S.PENALTY_INC_S, "ball_holding_s": S.HOLD_S,
                          "ball_holding_keeper_s": S.HOLD_KEEPER_S, "in_place_s": S.INPLACE_S,
                          "served": "beside your own penalty mark just outside your touchline (your y < -%g); when "
                                    "it ends your robot walks back onto the field itself" % S.HALF_W},
            "referee": {"robot_radius_m": S.ROBOT_R,
                        "distances": "from a robot's edge = the distance from its trunk centre minus robot_radius_m "
                                     "(the HSL GameController autoreferee's)",
                        "local_game_stuck": {"ball_moved_at_most_m": S.LOCAL_STUCK_M, "for_s": S.LOCAL_STUCK_S,
                                             "robot_within_m": S.LOCAL_STUCK_NEAR_M,
                                             "counted": "the for_s are counted only while a robot is within "
                                                        "robot_within_m of the still ball; nobody there for more than "
                                                        "%g s and they start again; the ball stays where it is"
                                                        % S.LOCAL_STUCK_GAP_S,
                                             "then": "the robot nearest the ball (of those within) gets a removal "
                                                     "penalty that does not count towards the increments"},
                        "global_game_stuck": {"no_robot_within_m": S.GLOBAL_STUCK_NEAR_M, "for_s": S.GLOBAL_STUCK_S,
                                              "then": "dropped ball",
                                              "also": "a ball that has not moved %g m in %g s of play, whoever is "
                                                      "near it (stoppage why: ball still)"
                                                      % (S.LOCAL_STUCK_M, S.STILL_STUCK_S),
                                              "time_added": "HSL Law 7.6 allowance for time lost: each call (either "
                                                            "kind) adds %g s (the %g s nobody played the ball, the "
                                                            "dropped ball's ready and set) to the period's time lost; "
                                                            "the period runs on by that total rounded up to whole "
                                                            "minutes, at most %g s a period, from the call (referee "
                                                            "added_s)" % (S.GLOBAL_STUCK_S + S.READY_S + S.SET_S,
                                                                          S.GLOBAL_STUCK_S, S.ALLOWANCE_MAX_S)},
                        "clear_ball": {"touching_with_centre_within_m_of_trunk": S.ROBOT_R, "for_s": S.CLEAR_BALL_S,
                                       "touch_gap_s": S.TOUCH_DEBOUNCE_S,
                                       "placed_ahead_of_edge_m": S.CLEAR_BALL_M, "penalty": None},
                        "untangling": {"locked_s": S.UNTANGLE_S, "moving_less_than_m": S.UNTANGLE_MOVE_M,
                                       "moved_to_from_ball_m": S.UNTANGLE_BALL_M,
                                       "locked": "two opponents touching each other (gaps up to %g s) or both "
                                                 "touching the ball" % S.PUSH_GAP_S, "penalty": None}},
        }
        if m.is_joint(seat):
            out.update(JOINT_SPEC_TEXT)        # sport.toml [spec] describes the high level (SOCJV3 2026-10-14)
            out["robot"] = dict(out["robot"], walk_limits_note="walk_limits, walk_command_rate_per_s, strike_zone and "
                                "kick describe the scripted team's walking controller and kicks, not your robots")
        return out

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "chase": bp.Chase, "stand": bp.Stand, "random": bp.Random,
                "reference_step": bp.StepReference, "chase_step": bp.StepChase,
                "reference_overhead": bp.OverheadReference, "chase_overhead": bp.OverheadChase}


SPORT = Soccer()
