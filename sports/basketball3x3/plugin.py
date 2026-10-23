"""basketball3x3 (low level): the RoboOlympics v0.2 sport (docs/framework_zh.md §4.2): FIBA 3x3 basketball for six
Unitree G1 of the robot library, one seat per robot ("team": A1-A3 against B1-B3, sides A and B; teammates talk only
through the core's team channel). Only the low level is published ("Agent as Robotics Engineer", sport.toml
[modes.low]): a player gets its robot's model, the joint interface with the real limits and a public toolkit (FALCON's
walking and balance policy, an IK library, a practice simulator) and develops the sport's skills itself; the throw
(its deliverable /app/output/skill/throw.py) is evaluated after the match.

The four groups of contract ②:
  world        BasketballMatch.step() = World.advance() (one 20 ms world step); state_digest() = World.state_sha()
  actions      low (the robot's commands, world.py): walk {v, waist} (FALCON) | plan {groups, q, qd, tau, kp, kd, grip}
               (rows of joint targets through the library's arbiter) | release {group} | grip {left, right}
  referee      phase(): a stoppage (violation, foul, held ball, end of regulation) is a unit end reviewed by
               every seat; resume() = World.resume() (the check ball); tiebreaks(): points -> overtime -> coin toss
  observation  observe(): the own robot's state, the referee's information, the team's events of the current unit; no
               ball or other robot coordinates; cameras(): the robot's head camera (the G1's D435i colour stand-in)
"""

from __future__ import annotations

import json
import os
import threading
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = tomllib.loads(open(os.path.join(HERE, "sport.toml"), "rb").read().decode())
REVISION = DECL["sport"]["revision"]
FORMAT_SEATS = {name: tuple(f["seats"]) for name, f in DECL["formats"].items()}
FORMAT_SIDES = {name: f.get("sides") for name, f in DECL["formats"].items()}


def _service_defaults():
    """As soccer: the team format's sides reach core.serve through RO_SIDES (the generator does not pass them yet)."""
    e = os.environ
    if e.get("RO_SPORT") != DECL["sport"]["name"] or e.get("RO_FORMAT") not in FORMAT_SEATS:
        return
    sides = FORMAT_SIDES.get(e["RO_FORMAT"])
    if sides and not e.get("RO_SIDES"):
        e["RO_SIDES"] = ",".join(f"{k}={v}" for k, v in sides.items())


_service_defaults()
os.environ.setdefault("LP_NUM_THREADS", "2")

import court as C  # noqa: E402
import world as W  # noqa: E402
from core.rng import stream  # noqa: E402
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, SchemaLayer  # noqa: E402
from skill_api import THROW as THROW_CONTRACT  # noqa: E402

ROBOT_SPEC = json.loads(open(os.path.join(HERE, "seat", "lib", "g1_spec.json")).read())
OPP = "opponent"
PRIVATE_EVENTS = ("fall", "get_up", "catch", "release", "slip", "refused")
CAMERA = dict(name="head", width=480, height=360)  # the head_left camera of bodies/unitree_g1 (58 deg vertical)
ROW_LENS = "3 12 14 15 17 26 29"  # a plan's columns: the joints of its groups (legs 12, waist 3, arms 14)
SCHEMA = {
    "walk": {
        "v": {
            "type": "vector",
            "len": 3,
            "min": -1.6,
            "max": 1.6,
            "digits": 4,
            "unit": "[m/s, m/s, rad/s]",
            "doc": "FALCON's velocity command in the robot's frame [vx forward, vy left, wz counter-clockwise], held "
            "until replaced; clipped to [-0.8, 0.8] x [-0.5, 0.5] x [-1, 1] (the G1's real joystick range "
            "and FALCON's training range) and rate-limited; the legs and the waist go (back) to FALCON",
        },
        "waist": {
            "type": "vector",
            "len": 3,
            "min": -1.0,
            "max": 1.0,
            "digits": 4,
            "unit": "rad",
            "doc": "optional: FALCON's waist command [yaw, roll, pitch] while standing (yaw within +-1 rad; "
            "roll and pitch 0: FALCON's G1 was trained on the yaw)",
        },
    },
    "plan": {
        "groups": {"type": "list", "doc": "the joint groups the rows drive, in order: some of legs, waist, arms"},
        "q": {
            "type": "rows",
            "len": ROW_LENS,
            "max_rows": 300,
            "unit": "rad",
            "doc": "one row of joint targets per 10 ms control step from the next one (the groups' joints side by "
            "side in the robot's joint order)",
        },
        "qd": {"type": "rows", "len": ROW_LENS, "max_rows": 300, "unit": "rad/s", "doc": "optional velocity targets"},
        "tau": {
            "type": "rows",
            "len": ROW_LENS,
            "max_rows": 300,
            "unit": "N m",
            "doc": "optional feed-forward torques",
        },
        "kp": {"type": "number or list", "doc": "optional: one gain or one per joint, within [0, kp_max]"},
        "kd": {"type": "number or list", "doc": "optional: one gain or one per joint, within [0, kd_max]"},
        "grip": {
            "type": "list",
            "doc": "optional hand events [[t_s, hand, state], ...]: hand left | right | both, "
            "state open | close, t_s after the plan's start (1 ms resolution, <= 3 s)",
        },
    },
    "release": {
        "group": {
            "type": "enum",
            "values": ["legs", "waist", "arms"],
            "doc": "legs / waist back to FALCON (the legs through the library's handover), arms held",
        }
    },
    "grip": {
        "left": {"type": "enum", "values": ["open", "close"]},
        "right": {"type": "enum", "values": ["open", "close"]},
    },
}
GROUP_N = {"legs": 12, "waist": 3, "arms": 14}
# The safe action (sport.toml [safe_action.engineer]; never zero torque: the robot stands on the walking policy).
# on_silence finish_then_ready: a seat that has sent no command for SILENCE_S of world time (the world frozen for a
# review does not count) gets each robot whose leg and waist plan rows are done stood on the walking policy (STAND:
# legs and waist back to it, walking command 0; the arms hold their last targets, the hands stay as they are); its
# next command takes over. SILENCE_S = None switches to hold_last (the commands in force stay). on_exit park:
# Match.failsafe stands every robot of a side that left at once (the internal command PARK, never a player's).
SILENCE_S = 2.0
STAND = {"type": "walk", "v": [0.0, 0.0, 0.0], "waist": [0.0, 0.0, 0.0]}
PARK = {"type": "park"}


def robots_of(seat: str) -> tuple[str, ...]:
    """The robots a seat commands: a robot seat (A1 ... B3) its own."""
    return (seat,) if seat in W.ROBOTS else ()


def head_camera(m, d, robot: str) -> dict:
    c = m.camera(f"{robot}_head_left").id
    pos, R = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
    return {
        "name": CAMERA["name"],
        "pos": [float(x) for x in pos],
        "lookat": [float(x) for x in pos - R[:, 2]],
        "up": [float(x) for x in R[:, 1]],
        "fovy_deg": float(m.cam_fovy[c]),
        "width": CAMERA["width"],
        "height": CAMERA["height"],
    }


class BasketballMatch(MatchBase):
    def __init__(self, cfg):
        self.cfg = cfg
        first = str(cfg.first or "A")[:1]
        self.first = first if first in W.TEAMS else "A"
        self.w = W.World(seed=int(cfg.seed), first=self.first, stream=lambda name: stream(cfg, name))
        self.dt = W.CONTROL_DT
        self.forfeited = None
        self._kin, self._kin_lock = None, threading.Lock()
        self.silence_k = None if SILENCE_S is None else int(round(SILENCE_S / W.CONTROL_DT))
        self.last_cmd_k = {s: 0 for s in cfg.seats}  # the world step of each seat's latest command
        self.stood = {s: set() for s in cfg.seats}  # its robots the safe action has stood since then

    @property
    def k(self):
        return self.w.k

    def robot(self, seat) -> str:
        if seat in W.ROBOTS:
            return seat
        raise Refused(f"seat {seat} has no robot")

    def side_of_team(self, team):
        seats = [s for s in self.cfg.seats if s[0] == team]
        if not seats:
            return OPP
        sides = {self.cfg.side_of(s) for s in seats}
        return sides.pop() if len(sides) == 1 else team

    # ---------------------------------------------------------------- world
    def step(self):
        self._silence()
        n = len(self.w.events)
        self.w.advance()
        return self.w.events[n:]

    def _silence(self):
        """The safe action on silence (SILENCE_S, finish_then_ready): at the boundary of this step, after the
        commands due (a replay applies the same commands at the same steps, so it does the same)."""
        w = self.w
        if self.silence_k is None or w.stopped or w.done:
            return
        for seat, k0 in self.last_cmd_k.items():
            if w.k - k0 < self.silence_k:
                continue
            for r in robots_of(seat):
                if r not in self.stood[seat] and self._stand(r):
                    self.stood[seat].add(r)

    def _stand(self, r) -> bool:
        """Robot r stood on the walking policy (True: done, or it stands already, or it is down: a fallen robot is
        stood up on the walking policy); False while the plan rows of its legs or waist still run."""
        w = self.w
        if w.fallen[r] is not None:
            return True
        st = w.self_state(r)
        own, plans = st["owners"], st["plans"]
        if own.get("legs") == "walk" and own.get("waist") == "walk" and not any(st["walk"]["requested"]):
            return True
        if any(g in plans and plans[g]["done"] < plans[g]["rows"] for g in ("legs", "waist")):
            return False
        w.command(r, dict(STAND))
        return True

    def state_digest(self):
        return self.w.state_sha()

    def schema(self, seat):
        return SCHEMA

    def apply(self, seat, cmd):
        w = self.w
        if cmd.get("type") == "park":  # Match.failsafe (on_exit park): every robot of the seat stands, at once
            if w.stopped or w.done:
                return {"rejected": "the world is stopped"}  # the check ball places them standing anyway
            for r in robots_of(seat):
                if w.fallen[r] is None:
                    w.command(r, dict(STAND))
            return {"parked": [int(r[1]) for r in robots_of(seat)]}
        if seat in self.last_cmd_k:
            self.last_cmd_k[seat], self.stood[seat] = w.k, set()
        robot = self.robot(seat)
        if w.stopped or w.done:
            return {"rejected": "the world is stopped"}
        why = w.why_not(robot, cmd)
        if why:
            return {"rejected": why}
        out = w.command(robot, cmd)
        return {"robot": int(robot[1]), **out}

    def failsafe(self, seat, mode="park"):
        """eo-world/1 safe_action on_exit (sport.toml [safe_action.engineer] park; any mode): the robots of a side that
        left a match that goes on stand on the walking policy at once (never zero torque); the Host applies and logs
        it as the seat's command row."""
        return dict(PARK)

    # ---------------------------------------------------------------- referee
    def phase(self):
        w = self.w
        if w.done:
            return Phase(FINISHED, reason=w.end_reason or "match_over")
        if w.stopped:  # D23: a stoppage beyond the reviewed ones (world.UNREVIEWED_RESTART "unit") has no review
            review = tuple(self.cfg.seats) if w.stopped.get("reviewed", True) else ()
            return Phase(UNIT_OVER, review=review, reason=w.stopped["kind"])
        return Phase(PLAYING)

    def resume(self):
        self.w.resume()

    def unit(self):
        return self.w.units

    def forfeit(self, seat, why):
        self.forfeited = (seat, why)
        return False

    def scores(self):
        return {self.side_of_team(t): self.w.score[t] for t in W.TEAMS}

    def tiebreaks(self):
        """The world's winner rule, named: more points (in regulation, the score limit, or at the world-time cap of
        D23) -> overtime (the first to score 2 points, or more points when its time runs out) -> the seeded coin toss
        (the last resort: overtime level, or the cap reached level)."""

        def by(*hows):
            return lambda m: m.side_of_team(m.w.winner) if m.w.done and m.w.end_reason in hows else None

        return [
            ("points", by("regulation", "score_limit", "time_cap")),
            ("overtime", by("overtime")),
            ("coin_toss", lambda m: m.side_of_team(m.w.winner) if m.w.done else None),
        ]

    def ranking(self):
        if not self.w.done:
            return None
        win = self.w.winner
        return [s for s in self.cfg.seats if s[0] == win] + [s for s in self.cfg.seats if s[0] != win]

    # ---------------------------------------------------------------- observation
    def rname(self, team, robot):
        return ("us" if robot[0] == team else "them") + robot[1]

    def events_for(self, team):
        """The referee's events of the current unit as the team sees them: its own robots' private events only;
        robots as us1 / them2, teams as us / them."""
        w = self.w
        stops = w.unit_stops()  # D23: a stoppage restarted at once does not end the unit
        if w.stopped or w.done:  # the unit that just ended (a stoppage and the cap's end in one step: one unit)
            stops = [s for s in stops[:-1] if s["k"] < stops[-1]["k"]]
        k0 = stops[-1]["k"] if stops else -1
        out = []
        for e in w.events:
            if e["k"] <= k0:
                continue
            if e["ev"] in PRIVATE_EVENTS and not (e.get("robot") or "?")[0] == team:
                continue
            e2 = {}
            for key, v in e.items():
                if key in ("robot", "fouled", "victim") and isinstance(v, str) and v in W.ROBOTS:
                    v = self.rname(team, v)
                elif key in ("team", "restart", "winner") and v in W.TEAMS:
                    v = "us" if v == team else "them"
                elif key == "score" and isinstance(v, dict):
                    v = {"us": v[team], "them": v[W.OTHER[team]]}
                elif key in ("at",):
                    continue
                e2[key] = v
            out.append(e2)
        return out[-30:]

    def observe(self, seat, query=None):
        w, team = self.w, seat[0]
        robot = self.robot(seat)
        out = {
            "team": team,
            "your_robot": int(robot[1]),
            "t": round(w.t(), 3),
            "step": w.k,
            "stoppages": len(w.stops),
            "referee": w.referee(team),
            "robot": w.self_state(robot),
            "events": self.events_for(team),
        }
        if w.stopped:
            st = w.stopped
            out["stoppage"] = {
                "kind": st["kind"],
                "why": st.get("why"),
                "score": {"us": st["score"][team], "them": st["score"][W.OTHER[team]]},
                "ball_to": "us" if st["restart"] == team else "them",
                **({"robot": self.rname(team, st["robot"])} if st.get("robot") else {}),
            }
        if w.done:
            out["result"] = {
                "score": {"us": w.score[team], "them": w.score[W.OTHER[team]]},
                "winner": "us" if w.winner == team else "them",
                "how": w.end_reason,
            }
        return out

    def frame_qpos(self):
        w = self.w
        if (w.stopped or w.done) and w.review_hist:
            return w.review_hist[-1]["qpos"]
        return w.d.qpos

    def cameras(self, seat, query=None):
        import mujoco

        with self._kin_lock:
            if self._kin is None:
                self._kin = mujoco.MjData(self.w.m)
            d = self._kin
            d.qpos[:] = self.frame_qpos()
            mujoco.mj_kinematics(self.w.m, d)
            mujoco.mj_camlight(self.w.m, d)
            return [head_camera(self.w.m, d, self.robot(seat))]

    def render_state(self):
        return {"qpos": [float(x) for x in self.frame_qpos()]}

    def broadcast_frame(self):
        w = self.w
        return {
            "q": [round(float(x), 5) for x in w.d.qpos],
            "score": dict(w.score),
            "period": w.period,
            "clock": round(w.clock(), 2),
            "shot_clock": round(w.shot_clock(), 2),
        }

    def final_fields(self):
        w = self.w
        out = {
            "first": w.first,
            "game_s": w.game_s,
            "score": dict(w.score),
            "end_reason": w.end_reason,
            "summary": w.summary(),
            "world_revision": REVISION,
            "refused_commands": dict(w.refusals),
            "forfeit": None
            if not self.forfeited
            else {"seat": self.forfeited[0], "team": self.forfeited[0][0], "why": self.forfeited[1]},
        }
        return out


def _rows(name, v, n_cols, maxn=300):
    if not isinstance(v, list) or not 1 <= len(v) <= maxn:
        raise Refused(f"{name}: 1..{maxn} rows")
    for r in v:
        if not isinstance(r, list) or len(r) != n_cols:
            raise Refused(f"{name}: every row has {n_cols} numbers (the groups' joints)")
    return v


class RobotLayer(SchemaLayer):
    """The low level: one robot's command (walk, plan, release, grip), checked here for shape; the real limits (the
    joint ranges, the speed limits, the gains) are checked by the library's arbiter when the command takes effect
    (a plan it refuses is answered with {"refused": reason} and changes nothing). A fallen robot's commands are
    refused (409)."""

    def schema(self, match, seat):
        return SCHEMA

    def parse(self, seat, body, match, ctx):
        if not isinstance(body, dict) or body.get("type") not in SCHEMA:
            raise Refused(f"type must be one of {list(SCHEMA)}")
        t = body["type"]
        extra = set(body) - set(SCHEMA[t]) - {"type", "entity", "robot"}
        if extra:
            raise Refused(f"unknown field(s) {sorted(extra)} for {t}")
        cmd = {"type": t}
        if t == "walk":
            cmd["v"] = [round(float(x), 4) for x in body["v"]] if "v" in body else None
            if cmd["v"] is None:
                raise Refused("walk needs v")
            if "waist" in body:
                cmd["waist"] = [round(float(x), 4) for x in body["waist"]]
        elif t == "plan":
            groups = body.get("groups")
            if (
                not isinstance(groups, list)
                or not groups
                or any(g not in GROUP_N for g in groups)
                or len(set(groups)) != len(groups)
                or groups != sorted(groups, key=list(GROUP_N).index)
            ):
                raise Refused("groups: some of legs, waist, arms, in that order")
            n = sum(GROUP_N[g] for g in groups)
            cmd["groups"] = list(groups)
            cmd["q"] = _rows("q", body.get("q"), n)
            for k in ("qd", "tau"):
                if body.get(k) is not None:
                    cmd[k] = _rows(k, body[k], n)
                    if len(cmd[k]) != len(cmd["q"]):
                        raise Refused(f"{k} needs as many rows as q")
            for k in ("kp", "kd"):
                v = body.get(k)
                if v is None:
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    cmd[k] = float(v)
                elif isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) for x in v):
                    cmd[k] = [float(x) for x in v]
                else:
                    raise Refused(f"{k}: a number or one per joint ({n})")
            if body.get("grip") is not None:
                g = body["grip"]
                if not isinstance(g, list) or len(g) > 20:
                    raise Refused("grip: a list of at most 20 [t_s, hand, state] events")
                out = []
                for e in g:
                    if not (
                        isinstance(e, list)
                        and len(e) == 3
                        and isinstance(e[0], (int, float))
                        and not isinstance(e[0], bool)
                        and 0 <= e[0] <= 3.0
                        and e[1] in ("left", "right", "both")
                        and e[2] in ("open", "close")
                    ):
                        raise Refused("grip events are [t_s (0..3), left|right|both, open|close]")
                    out.append([round(float(e[0]), 3), e[1], e[2]])
                cmd["grip"] = out
        elif t == "release":
            if body.get("group") not in GROUP_N:
                raise Refused("release needs group: legs, waist or arms")
            cmd["group"] = body["group"]
        elif t == "grip":
            for side in ("left", "right"):
                if side in body:
                    if body[side] not in ("open", "close"):
                        raise Refused(f"{side}: open or close")
                    cmd[side] = body[side]
            if len(cmd) == 1:
                raise Refused("grip needs left and/or right")
        robot = match.robot(seat)
        why = match.w.why_not(robot, cmd)
        if why:
            raise Refused(why, 409)
        return cmd

    def reply(self, seat, cmd, info, match):
        return info


class ThrowLayer(SchemaLayer):
    """The throw skill's request schema (skill_api.py THROW): the high level of this sport is not published (sport.toml
    [modes] action_levels = ["low"]: the skill is the low-level player's deliverable); the layer exists so that the
    post-match evaluator can check that the contract is one schema (framework/skilleval/evaluate.py --checks)."""

    level = "high"

    def schema(self, match, seat):
        return THROW_CONTRACT.request_schema()

    def parse(self, seat, body, match, ctx):
        raise Refused("basketball3x3 publishes the low level only: implement the throw yourself (/spec skill_contract)")


def scene_xml(fmt="team", lod="25k"):
    """The format's model as MJCF text (the renderer compiles its own copy; the players' meshes: bodies 25k)."""
    return W.scene_xml(W.ROBOTS, lod=lod)


class Basketball3x3:
    name, protocol, revision, source_dirs, workers = "basketball3x3", "realtime", REVISION, [HERE], ("render",)

    def build(self, cfg):
        return BasketballMatch(cfg)

    def action_layer(self, level):
        if level == "high":
            return ThrowLayer()
        if level != "low":
            raise ValueError("basketball3x3 has the low level (and the throw contract's schema as 'high')")
        return RobotLayer()

    def scene(self, cfg):
        from renderers.base import Scene

        return Scene(xml=scene_xml(cfg.format))

    def spec(self, cfg, seat, m):
        team = seat[0]
        w = m.w
        lo = DECL["modes"]["low"]
        cam = head_camera_intrinsics()
        return {
            "team": team,
            "your_robot": int(m.robot(seat)[1]),
            "mode": "3v3, one robot per seat",
            "act": (
                '{"type": "walk", "v": [vx, vy, wz], "waist": [yaw, 0, 0]} | {"type": "plan", "groups": [...], '
                '"q": rows, "qd": rows, "tau": rows, "kp": .., "kd": .., "grip": [[t_s, hand, state]]} | '
                '{"type": "release", "group": G} | {"type": "grip", "left": open|close, "right": open|close}'
            ),
            "simulator": "mujoco 3.3.7; the robot library's Unitree G1 (bodies/unitree_g1 " + W.B.revision + ", 29 "
            "DOF), every motor torque through the library's output stage (Unitree's motor curves, the "
            "URDF effort); the joints through the library's arbiter (plans of joint targets, the real "
            "joint ranges and speed limits); walking and balance: FALCON's released policy (the toolkit)",
            "match": {
                "players_per_team": 3,
                "game_s": w.game_s,
                "win_score": w.win_score,
                "shot_clock_s": W.SHOT_CLOCK_S,
                "check_ball_live_s": W.CHECK["live_s"],
                "overtime": {"target_points": W.OT_TARGET, "max_s": W.OT_MAX_S},
                "reviewed_stoppages_max": W.MAX_REVIEWED_STOPS,  # D23: every later stoppage restarts at once
                "world_time_cap_s": W.TIME_CAP_S,  # D23: the match ends here (points, then the coin toss)
                "first_possession": "us" if m.first == team else "them",
                "opponent": "another team of players",
                "world_step_s": W.CONTROL_DT,
            },
            "frame": "the court's frame, the same for both teams (one basket): origin on the floor under the ring's "
            "centre, +x from the baseline into the court, +y to the left when facing +x, z up; yaw "
            "counter-clockwise from +x",
            "court": dict(
                baseline_x_m=round(C.BASE_X, 4),
                top_x_m=round(C.TOP_X, 4),
                half_width_m=C.HALF_W,
                arc_radius_m=C.ARC_R,
                arc_side_y_m=C.ARC_SIDE_Y,
                free_throw_x_m=round(C.FT_X, 4),
                lane_half_width_m=C.LANE_HALF,
                scale_floor=C.COURT_SCALE,
                scale_hoop=C.SCALE,
            ),
            "hoop": dict(
                ring_centre_xy_m=[0.0, 0.0],
                ring_height_m=C.RIM_Z,
                ring_inner_radius_m=C.RIM_R,
                backboard_front_x_m=round(C.BOARD_X, 4),
                backboard_size_m=[2 * C.BOARD_HALF[0], 2 * C.BOARD_HALF[1]],
                backboard_lower_edge_m=C.BOARD_Z0,
            ),
            "ball": dict(
                radius_m=C.BALL_R,
                mass_kg=C.BALL_KG,
                air_density=C.AIR_RHO,
                drag_coefficient=C.BALL_CD,
                magnus_k=C.MAGNUS_K,
                colour="orange",
                restitution_floor=0.85,
                rolling_deceleration_mps2=C.ROLL_DECEL,
            ),
            "robot": ROBOT_SPEC,
            "camera": cam,
            "check_ball": {
                "holder_distance_m": list(W.CHECK["holder_r"]),
                "holder_angle_rad": W.CHECK["holder_angle"],
                "holder_facing_jitter_rad": W.CHECK["holder_yaw"],
                "mates_xy_m": [list(x) for x in W.CHECK["mates"]],
                "defence": f"its robot 1 {W.CHECK['guard_ahead']:.1f} m in front of the holder, towards the ring; "
                "the others at "
                + str([list(x) for x in W.CHECK["guards"]]),
                "jitter_m": W.CHECK["jitter"],
                "holder_pose": "robot 1 of the team with the ball, on a seeded spot outside the arc, its right "
                "arm in carry_right_arm, the ball in its closed right hand",
            },
            "rules": {
                "two_point": "a field goal counts 2 when the shooter's pelvis is outside the arc at the release",
                "clear": "after the defence gains the ball, it must be taken out beyond the arc (the holder's "
                "pelvis) before a basket counts",
                "after_a_basket": "play goes on (FIBA Art. 9.1): the ball drops through the net, the other team takes "
                "it under the ring and clears it beyond the arc; the scoring team may not take it inside the no-charge "
                f"semicircle; not taken within {W.TAKE_S:g} s or dead on the floor: the referee hands it to that "
                "team's robot nearest the ring (D5)",
                "dribble": f"walking with the ball is dribbling (your robot's dribble: held, dribbling, ended): a "
                f"holder that walks (its walking command non-zero) or whose pelvis gets {W.DRIBBLE_START_M} m from "
                f"where it took the ball is dribbling until for {W.DRIBBLE_STOP_S} s it has not walked and its pelvis "
                f"has moved less than {W.DRIBBLE_STOP_M} m; then it may not dribble again "
                "(D19); while it dribbles an opponent's closed hand that reaches the ball takes it (the hand rule)",
                "travelling_m": W.TRAVEL_M,
                "dead_ball": f"a loose ball whose centre stays below {W.DEAD_Z} m for {W.DEAD_S} s is dead: the "
                "defence's ball (D22)",
                "loose_ball_s": W.LOOSE_S,
                "fall": f"pelvis below {W.FALL_Z} m or a body link on the floor: limp, stood up after {W.GETUP_S} s",
                "hand": "D18 (sport.toml): the Dex3-1 stand-in; a closed hand takes a ball whose centre comes "
                f"within {W.REACH_M:.3f} m of its palm point moving at most {W.CATCH_VREL} m/s relative "
                f"to the palm; a held ball slips out when holding it takes more than {W.GRIP_SLIP_N} N; "
                f"an opening hand lets go {W.HAND_OPEN_S} s after its command, in a game plus N(0, "
                f"{W.RELEASE_JITTER_S} s) (the ball keeps the hand's velocity)",
            },
            "skill_contract": THROW_CONTRACT.describe(lo["deliverable"]),
            "toolkit": {
                "manifest": lo["toolkit_path"],
                "practice_requests": lo["cases"]["practice_path"],
                "tools": lo["tools"],
                "forbidden": lo["forbidden"],
            },
        }

    def players(self):
        import builtin_players as bp

        return {"reference": bp.Reference, "stand": bp.Stand, "random": bp.Random}


_CAM: dict = {}


def head_camera_intrinsics() -> dict:
    """The head camera relative to the pelvis (the waist at 0), in the vision convention (x right, y down, z ahead),
    and its pinhole intrinsics."""
    if "c" not in _CAM:
        import math

        import mujoco
        import numpy as np

        w = W.World(mode="solo")
        m, d = w.m, w.d
        rig = w.rigs[0]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        c = m.camera("A1_head_left").id
        Rp = d.xmat[rig.base_body].reshape(3, 3)
        Rc = d.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T = np.eye(4)
        T[:3, :3] = Rp.T @ Rc
        T[:3, 3] = Rp.T @ (d.cam_xpos[c] - d.xpos[rig.base_body])
        fy = (CAMERA["height"] / 2) / math.tan(math.radians(float(m.cam_fovy[c])) / 2)
        _CAM["c"] = dict(
            tile_px=[CAMERA["width"], CAMERA["height"]],
            fovy_deg=float(m.cam_fovy[c]),
            intrinsics=[[fy, 0.0, CAMERA["width"] / 2], [0.0, fy, CAMERA["height"] / 2], [0.0, 0.0, 1.0]],
            cam_to_pelvis=[[round(float(x), 5) for x in row] for row in T],
            mount=f"the G1's head (bodies/unitree_g1 head_left, the D435i stand-in), tilted {W.HEAD_PITCH} rad down",
        )
    return _CAM["c"]


SPORT = Basketball3x3()
