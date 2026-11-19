"""amfootball: tackle American football 8 v 8 on the NFL rules mapped onto the Booster T1 (the field scaled 1/3;
sport.toml lists the deviations), sixteen full Booster T1 humanoids, one junior-size football. The Embodied Olympics
v0.2 sport (docs/framework_zh.md §4.2), built from flagfootball rc-14. Formats on one world (af_world.World):
  match   one seat (A) plays the robots of team A against the scripted team B (levels 1-3, a platform seat)
  duel    one seat per team (A, B)

The simulator: af_world.py (world, skill layer), af_referee.py (the referee), af_contact.py (the contact digest),
af_coach.py (the scripted levels), skills.py / af_skills.py (the platform's skills), af_scene.py (the MuJoCo scene,
the head cameras). The four groups of contract ②:
  world        FootballMatch.step() = World.advance() (one 20 ms control step); state_digest() = World.state_sha()
  actions      Engineer (low, the release track): per robot a row of joint targets for every joint (joints / traj /
               hold) with the rule-level ball actions and declarations in the same act (snap, handoff, release, grip,
               kick, try); Athlete (high): walk / stand / throw / tackle / block / snap / handoff per robot on the
               platform's skill layer
  referee      phase(): every score (a touchdown with its try, a field goal), half time and the overtime's series end
               a unit reviewed by every seat; tiebreaks(): points -> overtime -> coin toss
  observation  observe(): own robots' state (team frame), the referee's information (down, distance, line to gain,
               clocks, possession, kick options, the ball's spot when it is dead), the events of the unit; no ball or
               opponent coordinates in play; cameras(): one head camera per own robot
"""
from __future__ import annotations

import math
import os
import threading
import tomllib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = tomllib.loads(open(os.path.join(HERE, "sport.toml"), "rb").read().decode())
REVISION = DECL["sport"]["revision"]
FORMAT_SEATS = {name: tuple(f["seats"]) for name, f in DECL["formats"].items()}
os.environ.setdefault("LP_NUM_THREADS", "2")

import af_world as F  # noqa: E402
import af_referee as AR  # noqa: E402
import afconst as FC  # noqa: E402
import af_scene as SC  # noqa: E402
from core import parity  # noqa: E402
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused, SchemaLayer  # noqa: E402

OPP = "opponent"
OPP_ROLE = "B"           # SEATVAR: the opponent's role letter, keying its random streams on either team
PP_SEAT = "opponent_pp"  # SEATVAR: the retest practice player's act seat when it plays team A (rc4: "B")
# retest-only platform levels (sport.toml [devworld.practice_player] platform_levels; tools/sportlib.py retest_levels):
# at such a level the match format's platform seat plays team B with the practice player (practice_player/team.py, in
# the simulator directory only when the sport declares them; [package] private_official) as it plays in a practice
# world: the high level, the declared true state, one act every `every` steps. Never a task level, never offered to a
# seat, refused in the duel and without a platform seat.
PP_DECL = (DECL.get("devworld") or {}).get("practice_player") or {}
PP_LEVELS = tuple(int(x) for x in PP_DECL.get("platform_levels") or ())
PP_EVERY = max(1, int(PP_DECL.get("every") or 1))
PP_DIR = os.path.join(HERE, "practice_player")
PRIVATE_EVENTS = ("fall", "get_up", "snap_refused", "kick_refused")
VEC3 = {"type": "vector", "len": 3, "min": -1.0, "max": 1.0, "digits": 4}
_WLO, _WHI = F.WALK_LO, F.WALK_HI
WALK_DOC = ("body-frame velocity command [vx forward, vy left, wz counter-clockwise], each in [-1, 1], scaled per axis "
            "onto the walking skill's range: a positive component times (%g m/s, %g m/s, %g rad/s), a negative one "
            "times (%g m/s, %g m/s, %g rad/s); the T1 walks steadily up to about 0.6-0.9 m/s" % (
                _WHI[0], _WHI[1], _WHI[2], -_WLO[0], -_WLO[1], -_WLO[2]))
TRY_FIELD = {"type": "integer", "min": 1, "max": 2, "default": None,
             "doc": "optional, after your touchdown: the try (1: the kick, executed by the referee: 1 point; 2: one down "
                    "from the 2-yard line, %g m: 2 points); within %g s of the touchdown, else the kick" % (
                        FC.TRY2, AR.TRY_CHOICE_S)}
KICK_FIELD = {"type": "enum", "values": ["punt", "field_goal"], "default": None,
              "doc": "a declared kick, executed by the referee (your possession, the ball dead or ready, outside a try; "
                     "it uses the down): punt = the other team's series %g m downfield (never inside its own 20, "
                     "%g m from its goal line); field_goal = 3 points, only with the scrimmage line at or beyond the "
                     "opponents' 25 (x >= %g)" % (FC.PUNT_NET, FC.HALF_L + FC.PUNT_MIN, FC.FG_RANGE)}
TOV = {"type": "vector", "len": 2, "min": -20.0, "max": 20.0, "digits": 3}
GRIP_DOC = ("the hands (FF-D5): \"close\" (a closed arm takes a ball within %g m of its hand or forearm, at most %g m/s "
            "relative to it, or both closed the cradle) | \"open\" (the hand holding the ball lets it go %g s later: a "
            "pass with the hand's velocity)" % (F.CATCH_R, F.CATCH_VREL, F.HAND_OPEN_S))
GRIP_FIELDS = {"grip": {"type": "enum", "values": ["open", "close"], "default": None, "doc": "both hands: " + GRIP_DOC},
               "grip_left": {"type": "enum", "values": ["open", "close"], "default": None, "doc": "the left hand"},
               "grip_right": {"type": "enum", "values": ["open", "close"], "default": None, "doc": "the right hand"}}
SCHEMA = {
    "walk": {"v": {**VEC3, "unit": "[-1, 1] x the walking skill's range", "doc": WALK_DOC}, "try": TRY_FIELD,
             "kick": KICK_FIELD, "stiff_arm": {"type": "enum", "values": ["left", "right"], "default": None,
                                               "doc": "the ball carrier pushes its free arm out on that side"},
             **GRIP_FIELDS},
    "stand": {"try": TRY_FIELD, "kick": KICK_FIELD, **GRIP_FIELDS},
    "grip": dict(GRIP_FIELDS),
    "throw": {"to": {"type": "vector", "len": 2, "min": -15.0, "max": 15.0, "digits": 3, "unit": "m",
                     "doc": "the point (your team's frame) where the ball should come down at catch height (%g m)"
                            % F.CATCH_Z},
              "speed": {"type": "number", "min": 1.0, "max": F.THROW_VMAX, "digits": 3, "default": F.THROW_VMAX,
                        "unit": "m/s", "doc": "the release speed (the low arc that reaches `to` at it)"}, **GRIP_FIELDS},
    "tackle": {"to": {**TOV, "unit": "m", "doc": "where you see the opponent to tackle (your team's frame)"},
               "tv": {**TOV, "default": [0.0, 0.0], "unit": "m/s", "doc": "its velocity as you see it"},
               **GRIP_FIELDS},
    "block": {"v": {**VEC3, "default": [0.0, 0.0, 0.0], "doc": "the walk command, arms up at the chest"}, **GRIP_FIELDS},
    "snap": {"to": {"type": "integer", "min": 1, "max": SC.TEAM_SIZE, "doc": "your robot that receives the snap"},
             **GRIP_FIELDS},
    "handoff": {"to": {"type": "integer", "min": 1, "max": SC.TEAM_SIZE, "doc": "your robot that takes the ball"},
                **GRIP_FIELDS},
}
JOINT_ORDER = list(F.JOINT_NAMES)
NJ = F.NJ
BALL_FIELDS = {
    "release": {"type": "boolean", "default": False,
                "doc": "open the hand that holds the ball: it lets the ball go %g s later (a seeded jitter of sd %g s), "
                       "with the velocity your hand gave it (a pass)" % (F.HAND_OPEN_S, F.RELEASE_JITTER_S)},
    **GRIP_FIELDS,
    "snap": {"type": "integer", "min": 1, "max": SC.TEAM_SIZE, "default": None,
             "doc": "this robot snaps the ball to your robot N (ready for play; within 0.6 m of the ball)"},
    "handoff": {"type": "integer", "min": 1, "max": SC.TEAM_SIZE, "default": None,
                "doc": "the ball carrier hands the ball to your robot N (trunks within 1 m, both behind the line)"},
    "try": TRY_FIELD,
    "kick": KICK_FIELD,
}
LOW_SCHEMA = {
    "joints": {"q": {"type": "vector", "len": NJ, "min": -3.3, "max": 3.3, "digits": 5, "unit": "rad",
                     "doc": "the %d joint targets for the next control step (order: spec robot.joint_level.joints)" % NJ},
               **BALL_FIELDS},
    "traj": {"k0": {"type": "integer", "min": 0, "doc": "control step of the first row"},
             "q": {"type": "rows", "len": NJ, "max_rows": F.TRAJ_MAX,
                   "doc": "row i = the %d joint targets of control step k0 + i" % NJ}, **BALL_FIELDS},
    "hold": dict(BALL_FIELDS),
}


def robots_of(seat: str) -> tuple[str, ...]:
    return F.TEAM_ROBOTS[seat[0]]


def seat_side(cfg) -> str:
    """SEATVAR (the match format's seat-B variant): params.seat_side "A" (default, rc4) | "B": the team the match
    format's one seat plays; the scripted opponent (or the retest practice player) plays the other team, in-world as
    in rc4. The seat keeps its name A. Only the match format against an opponent level; elsewhere "B" is refused."""
    s = str((cfg.params or {}).get("seat_side") or "A").upper()
    if s not in F.TEAMS:
        raise ValueError('params.seat_side must be "A" or "B"')
    return s


def match_first(cfg, seat_team: str) -> str:
    """The team that receives the opening kickoff. params.first "A" | "B" names the team (the duel's FIRST_PLAYER
    meaning); without it the fixture's first names the seat's team ("A", the match format's only side = the seat) or
    its opponent: rc4's behaviour when the seat plays team A."""
    p = (cfg.params or {}).get("first")
    if p not in (None, ""):
        p = str(p).upper()[:1]
        if p not in F.TEAMS:
            raise ValueError('params.first must be "A" or "B"')
        return p
    first = str(cfg.first or "A")[:1]
    first = first if first in F.TEAMS else "A"
    return first if seat_team == "A" else F.OTHER[first]


def head_camera(m, d, robot: str) -> dict:
    c = m.camera(f"{robot}:egocentric").id
    pos, R = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
    return {"name": f"robot{robot[1:]}", "pos": [float(x) for x in pos],
            "lookat": [float(x) for x in pos - R[:, 2]], "up": [float(x) for x in R[:, 1]],
            "fovy_deg": SC.CAM_FOVY_DEG, "width": SC.TILE[0], "height": SC.TILE[1], "mount": head_mount(m, c, robot)}


def head_mount(m, c: int, robot: str) -> dict:
    import mujoco
    body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.cam_bodyid[c])) or ""
    return {"body": body[len(robot) + 1:] if body.startswith(robot + ":") else body,
            "position_m": [round(float(x), 5) for x in m.cam_pos[c]],
            "quat_wxyz": [round(float(x), 6) for x in m.cam_quat[c]],
            "convention": "MuJoCo camera in the body's frame: looks along its -z, image up = its +y; it turns with "
                          "the head joints"}


def _half_s(cfg):
    """params.half_time_s: a shorter game (goldens, tests; never a task's), 60 s up to the full half"""
    h = (cfg.params or {}).get("half_time_s")
    if h is None:
        return None
    h = float(h)
    if not 60.0 <= h <= F.HALF_S:
        raise ValueError(f"half_time_s must lie in [60, {F.HALF_S:g}]")
    return h


def _ball_act(cmd):
    if cmd.get("snap"):
        return {"snap": int(cmd["snap"])}
    if cmd.get("handoff"):
        return {"handoff": int(cmd["handoff"])}
    if cmd.get("release"):
        return "release"
    return None


class FootballMatch(MatchBase):
    def __init__(self, cfg):
        self.cfg = cfg
        self.single = len(set(cfg.side_of(s) for s in cfg.seats)) == 1
        pr = (cfg.params or {}).get("practice") or {}
        self.no_opponent = pr.get("opponent") == "none" and self.single
        self.level = 0 if self.no_opponent else int(cfg.level or 2) if self.single else 0
        if not self.single and cfg.level not in (None, "") and int(cfg.level) in PP_LEVELS:
            raise ValueError(f"level {int(cfg.level)} (the practice player, retest only) plays only in the match format")
        # a retest level: the practice player plays team B in the platform seat (no scripted coach in the world)
        self.pp = self.single and not self.no_opponent and self.level in PP_LEVELS
        if self.pp and not getattr(cfg, "platform_seat", None):
            raise ValueError(f"level {self.level} (the practice player) plays only as a platform seat "
                             "(MatchConfig.platform_seat)")
        if self.pp and not os.path.isfile(os.path.join(PP_DIR, "team.py")):
            raise ValueError(f"level {self.level} needs the practice player in the simulator directory")
        if self.single and not self.no_opponent and not self.pp and self.level not in F.SCRIPTED_LEVELS:
            raise ValueError(f"opponent level must be one of {list(F.SCRIPTED_LEVELS)}")
        # SEATVAR: the seat's team (params.seat_side) and the opponent's; rc4 = the seat on A, the opponent on B
        self.seat_team = seat_side(cfg)
        if self.seat_team != "A" and not (cfg.format == "match" and self.single and not self.no_opponent and not pr):
            raise ValueError("params.seat_side B: only the match format against an opponent level")
        self.opp_team = F.OTHER[self.seat_team]
        self.swapped = self.seat_team != "A"
        if self.swapped or (cfg.params or {}).get("first") not in (None, ""):
            self.first = match_first(cfg, self.seat_team)
        else:
            first = str(cfg.first or "A")[:1]
            self.first = first if first in F.TEAMS else "A"
        self.levels = {s: (cfg.action_level or "high") for s in cfg.seats}
        self.levels.update(pr.get("levels") or {})
        joint = tuple(sorted({self.team_of(s) for s in cfg.seats if self.levels[s] == "low"}))
        self.seat_mode = bool(getattr(cfg, "platform_seat", None)) and self.single and not self.no_opponent
        o = self.opp_team
        self.w = F.World(scripted={o: self.level} if self.single and not self.no_opponent and not self.pp else None,
                         seed=int(cfg.seed), first=self.first, joint=joint,
                         absent=(o,) if self.no_opponent else (), remote=(o,) if self.seat_mode else (),
                         draws=bool(getattr(cfg, "draws", None)),
                         half_s=_half_s(cfg), role=OPP_ROLE if self.swapped else None)
        self.w.toss_team = self.seat_team         # the last-resort coin by role (rc4: "A", the seat's team)
        self.dt = F.CONTROL_DT
        timing = parity.seat_timing(cfg, DECL)
        for t, c in self.w.coaches.items():
            c.cam_latency = timing.latency("camera")
        self.forfeited = None
        self.refused = {s: 0 for s in cfg.seats}
        self._kin, self._kin_lock = None, threading.Lock()

    @property
    def k(self):
        return self.w.k

    def team_of(self, seat) -> str:
        """SEATVAR: the team a seat commands (the platform's opponent: OPP); rc4 = seat[0]"""
        if seat in (OPP, PP_SEAT):
            return self.opp_team
        if getattr(self, "swapped", False) and seat in self.cfg.seats:
            return self.seat_team
        return seat[0]

    def robots_of(self, seat) -> tuple[str, ...]:
        return F.TEAM_ROBOTS[self.team_of(seat)]

    def side_of_team(self, team):
        seats = [s for s in self.cfg.seats if self.team_of(s) == team]
        if not seats:
            return OPP
        sides = {self.cfg.side_of(s) for s in seats}
        return sides.pop() if len(sides) == 1 else team

    def step(self):
        n = len(self.w.events)
        self.w.advance()
        return self.w.events[n:]

    def state_digest(self):
        return self.w.state_sha()

    def is_joint(self, seat) -> bool:
        return self.levels.get(seat, "high") == "low"

    def schema(self, seat):
        return LOW_SCHEMA if self.is_joint(seat) else SCHEMA

    def entities(self, seat):
        return tuple(r[1:] for r in self.robots_of(seat))

    def robot(self, seat, entity) -> str:
        num = str(entity or self.entities(seat)[0])
        for r in self.robots_of(seat):
            if r[1:] == num:
                return r
        raise Refused(f"you command robot(s) {list(self.entities(seat))}")

    def why_not(self, robot):
        w = self.w
        if w.injured[robot]:
            return f"robot {robot[1:]} is off the field (injured: back on after the next snap)"
        if w.fallen[robot] is not None and robot not in w.joint:
            return f"robot {robot[1:]} has fallen; its skill layer is getting it up"
        return None

    def platform_seats(self):
        return [OPP] if self.seat_mode else []

    def platform_observe(self, side, k):
        if self.pp:
            return self._pp_view(k)
        import af_coach as _coach
        c = self.w.coaches[self.opp_team]
        if k % c.lv["every"]:
            return None
        return _coach.snapshot(self.w, self.opp_team)

    def _pp_view(self, k):
        """A retest level's observation: the practice player's view as a practice world gives it (core/practice.py
        pp_view: the match's observation of team B through the whitelist, with the declared true state as the
        referee's practice_truth), every PP_EVERY steps while in play; its /spec with the first one."""
        w = self.w
        if k % PP_EVERY or w.stopped or w.done:
            return None
        from core import spec as _spec
        from core.observe import filter_fields
        if getattr(self, "_pp_allowed", False) is False:
            self._pp_allowed = _spec.whitelist(DECL)
        pseat = OPP if self.swapped else "B"        # rc4: the practice player is addressed as seat "B"
        state, _ = filter_fields(self.observe(pseat), self._pp_allowed)
        state = {"seat": "B", "phase": "running", "world": "running", "step": int(k), "t_sim": k * self.dt,
                 "done": False, **state}
        state["referee"] = dict(state["referee"], practice_truth=w.truth_full(self.opp_team))
        view = {"state": state}
        if not getattr(self, "_pp_spec_sent", False):
            import dataclasses
            view["spec"] = SPORT.spec(dataclasses.replace(self.cfg, action_level="high"), pseat, self)
            self._pp_spec_sent = True
        import json as _json
        return _json.loads(_json.dumps(view, default=float))

    def apply(self, seat, cmd):
        w = self.w
        if seat == OPP and self.seat_mode and self.pp:     # a retest level: the practice player's act body, team B's
            if w.stopped or w.done:                        # high level, checked as a seat's act
                return {"rejected": "the world is stopped"}
            from core.sport import parse_action
            pseat = PP_SEAT if self.swapped else "B"   # rc4: seat "B" (= team B)
            try:
                c = parse_action(SchemaLayer(), pseat, cmd, self, {})
            except Refused as e:
                return {"rejected": str(e)}
            return self.apply(pseat, c)
        if seat == OPP and self.seat_mode:
            if w.stopped or w.done:
                return {"rejected": "the world is stopped"}
            r = cmd["robot"]
            if r not in F.TEAM_ROBOTS[self.opp_team]:
                return {"rejected": f"robot {r} is not the opponent's"}
            if w.fallen[r] is None and not w.injured[r]:
                w._set_prog(r, cmd["cmd"])
            return {}
        robot = self.robot(seat, cmd.get("entity"))
        if w.stopped or w.done:
            return {"rejected": "the world is stopped"}
        why = self.why_not(robot)
        if why:
            return {"rejected": why}
        t = cmd["type"]
        if self.is_joint(seat):
            extra = {}
            b = _ball_act(cmd)
            if b is not None:
                extra["ball"] = b
            if cmd.get("try"):
                extra["try"] = int(cmd["try"])
            if cmd.get("kick"):
                extra["kick"] = cmd["kick"]
            for f in GRIP_FIELDS:
                if cmd.get(f):
                    extra[f] = cmd[f]
            if t == "hold":
                w.command(robot, {"type": "hold", **extra})
            elif t == "joints":
                w.command(robot, {"type": "joints", "q": [float(x) for x in cmd["q"]], **extra})
            else:
                w.command(robot, {"type": "traj", "k0": int(cmd.get("k0", w.k)),
                                  "q": [[float(x) for x in r] for r in cmd["q"]], **extra})
            return {"robot": int(robot[1:]), "k": w.k}
        extra = {"try": int(cmd["try"])} if cmd.get("try") else {}
        if cmd.get("kick"):
            extra["kick"] = cmd["kick"]
        for f in GRIP_FIELDS:
            if cmd.get(f):
                extra[f] = cmd[f]
        if t == "grip":
            w.command(robot, {"type": "grip", **extra})
        elif t == "walk":
            w.command(robot, {"type": "walk", "v": list(cmd["v"]), **({"stiff_arm": cmd["stiff_arm"]} if
                                                                         cmd.get("stiff_arm") else {}), **extra})
        elif t == "throw":
            w.command(robot, {"type": "throw", "to": list(cmd["to"]), "speed": float(cmd.get("speed") or F.THROW_VMAX),
                              **extra})
        elif t == "tackle":
            w.command(robot, {"type": "tackle", "to": list(cmd["to"]), "tv": list(cmd.get("tv") or [0.0, 0.0]), **extra})
        elif t == "block":
            w.command(robot, {"type": "block", "v": list(cmd.get("v") or [0.0, 0.0, 0.0]), **extra})
        elif t in ("snap", "handoff"):
            w.command(robot, {"type": t, "to": int(cmd["to"]), **extra})
        else:
            w.command(robot, {"type": "stand", **extra})
        return {"robot": int(robot[1:])}

    def phase(self):
        w = self.w
        if w.done:
            return Phase(FINISHED, reason=w.end_reason or "match_over")
        if w.stopped:
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats), reason=w.stopped["kind"])
        return Phase(PLAYING)

    def resume(self):
        self.w.resume()

    def unit(self):
        return len(self.w.stops)

    def forfeit(self, seat, why):
        self.forfeited = (seat, why)
        return False

    def scores(self):
        return {self.side_of_team(t): self.w.score[t] for t in F.TEAMS}

    def tiebreaks(self):
        def by(*hows):
            return lambda m: m.side_of_team(m.w.winner) if m.w.done and m.w.end_reason in hows and m.w.winner else None
        return [("points", by("regulation", "refusal_to_play")), ("overtime", by("overtime", "overtime_tries")),
                ("coin_toss", lambda m: m.side_of_team(m.w.winner) if m.w.done and m.w.winner else None)]

    def rname(self, team, robot):
        return ("us" if robot[0] == team else "them") + robot[1:]

    def events_for(self, team):
        """the unit's last 30 events team may see, in its terms (WS1: walked from the end, O(30) per call; a full
        scan of the match's events every observation made long matches quadratic)"""
        w = self.w
        stops = w.stops[:-1] if (w.stopped or w.done) else w.stops
        k0 = stops[-1]["k"] if stops else -1
        out = []
        for e in reversed(w.events):
            if e["k"] <= k0 or len(out) == 30:
                break
            if e["ev"] in PRIVATE_EVENTS and not (e.get("robot") or "?")[0] == team:
                continue
            out.append(self._event_for(team, e))
        out.reverse()
        return out

    def _event_for(self, team, e):
        e2 = {}
        for key, v in e.items():
            if isinstance(v, str) and v in SC.ROBOTS:
                v = self.rname(team, v)
            elif isinstance(v, list) and v and all(isinstance(x, str) and x in SC.ROBOTS for x in v):
                v = [self.rname(team, x) for x in v]
            elif key in ("team", "receiving") and v in F.TEAMS:
                v = "us" if v == team else "them"
            elif key == "score" and isinstance(v, dict):
                v = {"us": v[team], "them": v[F.OTHER[team]]}
            elif key == "winner" and v in F.TEAMS:
                v = "us" if v == team else "them"
            elif key in ("x", "from_x", "to_x", "los", "to_gain") and isinstance(v, (int, float)):
                tm = e.get("team")                   # positions are in the event's team's frame
                if tm in F.TEAMS and tm != team:
                    v = -v
            e2[key] = v
        return e2

    def observe(self, seat, query=None):
        w, team = self.w, self.team_of(seat)
        out = {"team": team, "your_robots": [int(r[1:]) for r in self.robots_of(seat)], "units": len(w.stops),
               "referee": w.referee(team), "robots": {r[1:]: w.self_state(r) for r in self.robots_of(seat)},
               "events": self.events_for(team)}
        if self.is_joint(seat):
            for r in self.robots_of(seat):
                out["robots"][r[1]].update(w.joint_state(r))
        if w.stopped:
            st = w.stopped
            out["stoppage"] = {"kind": st["kind"], "score": {"us": st["score"][team], "them": st["score"][F.OTHER[team]]}}
        pr = (self.cfg.params or {}).get("practice") or {}
        if pr.get("opponent") == "practice_player" and seat[0] == "B":
            out["referee"] = dict(out["referee"], practice_truth=w.truth_full(team))
        if w.done:
            out["result"] = {"score": {"us": w.score[team], "them": w.score[F.OTHER[team]]},
                             "winner": None if w.winner is None else "us" if w.winner == team else "them",
                             "how": w.end_reason}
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
            return [head_camera(self.w.m, d, r) for r in self.robots_of(seat)]

    def render_state(self):
        return {"qpos": [float(x) for x in self.frame_qpos()]}

    def broadcast_frame(self):
        w = self.w
        return {"q": [round(float(x), 5) for x in w.d.qpos], "score": dict(w.score), "period": w.period,
                "clock": round(w.clock(), 2), "state": w.state, "down": w.down, "offense": w.offense}

    def final_fields(self):
        w = self.w
        out = {"level": self.level, "first": w.first, "half_s": w.half_s, "score": dict(w.score),
               **({"seat_team": self.seat_team} if self.swapped else {}),
               "end_reason": w.end_reason, "summary": w.summary(), "world_revision": F.REVISION,
               "forfeit": None if not self.forfeited else {"seat": self.forfeited[0], "why": self.forfeited[1]}}
        if any(self.refused.values()):
            out["seats"] = {s: {"refused_robot": n} for s, n in self.refused.items()}
        return out


class RobotLayer(SchemaLayer):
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


TRAJ_ABS = 3.3
_PLAIN = frozenset((int, float))


def traj_rows(q):
    rows = []
    for i, r in enumerate(q):
        row = []
        for j, x in enumerate(r):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or abs(x) > TRAJ_ABS:
                raise Refused(f"traj.q[{i}][{j}] must be a finite number in [-{TRAJ_ABS}, {TRAJ_ABS}]")
            row.append(round(float(x), 5))
        rows.append(row)
    return rows


class JointLayer(RobotLayer):
    """The low level: joints / traj / hold for one robot, with the ball fields (release, snap, handoff, try)."""

    def parse(self, seat, body, match, ctx):
        if not (isinstance(body, dict) and body.get("type") == "traj"):
            return super().parse(seat, body, match, ctx)
        body = dict(body)
        if "robot" in body:
            r = body.pop("robot")
            body["entity"] = str(r)
        extra = set(body) - {"type", "k0", "q", "entity"} - set(BALL_FIELDS)
        if extra:
            raise Refused(f"unknown fields {sorted(extra)}")
        q = body.get("q")
        if not isinstance(q, list) or not 1 <= len(q) <= F.TRAJ_MAX or any(
                not isinstance(r, list) or len(r) != NJ for r in q):
            raise Refused(f"traj.q must be a list of 1-{F.TRAJ_MAX} rows of {NJ} numbers")
        rows = traj_rows(q)
        k0 = body.get("k0", match.k)
        if isinstance(k0, bool) or not isinstance(k0, (int, float)) or k0 != int(k0) or k0 < 0:
            raise Refused("traj.k0 must be a non-negative integer")
        ents = tuple(match.entities(seat))
        ent = str(body.get("entity", ents[0]))
        if ent not in ents:
            raise Refused(f"entity must be one of {list(ents)}")
        cmd = {"type": "traj", "k0": int(k0), "q": rows, "entity": ent}
        for f, decl in BALL_FIELDS.items():
            v = body.get(f, decl["default"])
            if f in GRIP_FIELDS:
                if v is not None and v not in decl["values"]:
                    raise Refused(f"{f} must be one of {decl['values']}")
                cmd[f] = v
                continue
            if v is not None and f != "release":
                if isinstance(v, bool) or not isinstance(v, int) or not decl["min"] <= v <= decl["max"]:
                    raise Refused(f"{f} must be an integer in [{decl['min']}, {decl['max']}]")
            if f == "release" and not isinstance(v, bool):
                raise Refused("release must be true or false")
            cmd[f] = v
        why = match.why_not(match.robot(seat, ent))
        if why:
            match.refused[seat] = match.refused.get(seat, 0) + 1
            raise Refused(why, 409)
        return cmd


def scene_xml():
    return SC.scene_text(SC.build_spec())


SIM_TEXT = ("mujoco 3.3.7 (5 ms physics, 20 ms control steps); %d Booster T1 robots (bodies/booster_t1_23dof revision "
            "%s: the vendor's official model, joint ranges, armature and torque-speed curves; the platform's fixed PD "
            "from the armature every 5 ms behind a 20 ms action latency); a junior-size football (0.265 x 0.15 m "
            "ellipsoid, 0.33 kg) under gravity and air drag" % (2 * SC.TEAM_SIZE, F.BODY.revision))
JOINT_SPEC_TEXT = {
    "actions": ("the joint level (Agent as Robotics Engineer): per robot (entity = its number) {\"type\": \"joints\", \"q\": "
                "[%d joint targets, rad]} for the next 20 ms control step, {\"type\": \"traj\", \"k0\": K, \"q\": [[%d], "
                "...]} a plan of up to %d rows from control step K, {\"type\": \"hold\"} (keep the row in effect). Every "
                "act may also carry the rule-level ball actions: \"snap\": N (this robot snaps the ball to your robot N: "
                "ready for play, this robot's trunk within %g m of the ball, N behind the line within %g m of it), "
                "\"handoff\": N (the carrier hands the ball to your robot N: trunks within %g m, both behind the line), "
                "\"kick\": \"punt\" | \"field_goal\" (a declared kick, executed by the referee), "
                "\"grip\" / \"grip_left\" / \"grip_right\": \"close\" | \"open\" (your hands: only a closed arm takes "
                "the ball; a hand stays as last set, closed after a placement (a command opens them)), \"release\": true (open the hand that "
                "holds the ball: it lets go %g s later, N(0, %g s) of seeded jitter, with the velocity your hand gave "
                "it: your pass), \"try\": 1 | 2 (after your touchdown). The T1 has no fingers: a held ball lies along "
                "the forearm (its inner side) and slips out when holding it takes more grip than its hold allows: %g N "
                "tucked against the trunk, %g N with the other closed forearm against it, %g N on one arm away from the "
                "body (a fumble: the ball is loose and live; the observation's hold says which); there is no skill layer at this "
                "level: balance, walking, throwing, catching, tackling, blocking, protecting the ball and getting up "
                "after a fall are yours") % (
                    NJ, NJ, F.TRAJ_MAX, AR.SNAP_R, AR.SNAP_TO_M, F.HANDOFF_M, F.HAND_OPEN_S, F.RELEASE_JITTER_S,
                    F.GRIP_LIMIT_N["tuck"], F.GRIP_LIMIT_N["two_hands"], F.GRIP_LIMIT_N["one_arm"]),
    "observation": "per own robot its state (pose in your frame, velocity, IMU, trunk height, fallen, injured, has_ball, "
                   "ball_hand, hold (tuck, two_hands or one_arm), grip (each hand open, opening or closed), the hand positions) and the joint level's fields (joint_pos, joint_vel, trunk_quat w x y z, "
                   "gyro, accelerometer, trunk_pos_z, trunk_vel, row, plan_rows_left, held_s, step); the referee's "
                   "information (score, period, clock, possession, down, distance_m, scrimmage_x, to_gain_x, the play "
                   "clock, the kick and try options, the ball's spot while it is dead, the last play) and its events of "
                   "the current unit; per own robot one "
                   "head-camera tile (320 x 240, 80 degree vertical field of view): the ball in play and the other robots "
                   "only from the cameras",
    "simulator": SIM_TEXT + "; your robots under joint control (the simulator runs no skill for them); the scripted "
                 "team (match format) plays on the platform's skill layer as a player seat",
}


class Football:
    name, protocol, revision, source_dirs, workers = "amfootball", "realtime", REVISION, [HERE], ("render",)

    def build(self, cfg):
        return FootballMatch(cfg)

    def platform_program(self, side, cfg):
        if cfg.level not in (None, "") and int(cfg.level) in PP_LEVELS:
            return PPProgram(int(cfg.seed))
        import af_coach as _coach
        opp = F.OTHER[seat_side(cfg)]                  # SEATVAR: the opponent's team, its draws keyed by its role B
        return _coach.CoachProgram(opp, int(cfg.level or 2), parity.seat_timing(cfg, DECL).latency("camera"),
                                   role=OPP_ROLE if opp != "B" else None)

    def action_layer(self, level):
        if level == "high":
            return RobotLayer()
        if level == "low":
            return JointLayer()
        raise ValueError("amfootball's action levels: high (skill layer), low (joint targets)")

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
            raise Refused('scene: only {"first": "you" | "opponent"}')
        first = {"you": "A", "opponent": "B"}.get(scene.get("first") or "you", "A")
        params = {k: v for k, v in (cfg.params or {}).items() if k not in ("practice", "seat_side", "first")}
        # (SEATVAR: a practice world is always team A in team A's frame, whatever the match seat's team)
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

    def practice_scene(self, match, seat, scene):
        return None

    def practice_seats(self, cfg_practice, seat):
        pr = (cfg_practice.params or {}).get("practice") or {}
        return ("A", "B") if pr.get("opponent") == "self" else ("A",)

    def practice_truth(self, match, seat):
        return {"truth": match.w.truth_full("A")}

    def practice_set(self, match, seat, body):
        """/set: place your robots, the opponents and the ball (team A's frame; a placed ball is dead at its spot
        unless `holder` names one of your robots, which then holds it in play, or `loose` puts it live on the turf
        there, as after a fumble of yours: picked up by an upright robot's closed arm, covered by a downed one)."""
        w = match.w
        if w.done:
            raise Refused("this practice world is over")
        extra = set(body) - {"id", "robots", "opponents", "ball"}
        if extra:
            raise Refused(f"unknown fields {sorted(extra)}; /set takes robots, opponents, ball")
        lim_x, lim_y = SC.PLAY_X - 0.2, SC.PLAY_Y - 0.2

        def xy_of(v, what):
            if (not isinstance(v, (list, tuple)) or len(v) != 2
                    or not all(isinstance(c, (int, float)) and not isinstance(c, bool) and np.isfinite(c) for c in v)):
                raise Refused(f"{what} must be [x, y] (numbers, metres)")
            if abs(v[0]) > lim_x or abs(v[1]) > lim_y:
                raise Refused(f"{what} must lie within |x| <= {lim_x:.2f}, |y| <= {lim_y:.2f}")
            return float(v[0]), float(v[1])

        placed = []
        if body.get("opponents") and w.absent:
            raise Refused("opponents: there are none in this practice world (opponent none)", 409)
        for key, t in (("robots", "A"), ("opponents", "B")):
            for ent, p in (body.get(key) or {}).items():
                name = f"{t}{ent}"
                if name not in w.rob or not isinstance(p, dict) or set(p) - {"xy", "yaw"}:
                    raise Refused(f"{key}.{ent} must be a robot 1-{SC.TEAM_SIZE} with {{\"xy\": [x, y], \"yaw\": a}}")
                x, y = xy_of(p.get("xy"), f"{key}.{ent}.xy")
                yaw = p.get("yaw", 0.0)
                if not isinstance(yaw, (int, float)) or isinstance(yaw, bool) or not np.isfinite(yaw):
                    raise Refused(f"{key}.{ent}.yaw must be a number (rad)")
                w.place(name, x, y, float(yaw))
                placed.append(f"{key}.{ent}")
        ball = body.get("ball")
        if ball is not None:
            if not isinstance(ball, dict) or set(ball) - {"xy", "holder", "loose"} or len(ball) != 1:
                raise Refused('ball must be {"xy": [x, y]}, {"holder": N} or {"loose": [x, y]}')
            if ball.get("loose") is not None:                  # a live loose ball (WS5): your fumble, nobody excluded
                x, y = xy_of(ball.get("loose"), "ball.loose")
                w.spot_ball(x, y)
                w.state = "play"
                w.play = dict(k0=w.k, qb=None, snapper=None, handed=True, passed=False, forward=False, turnover=False,
                              carried_beyond=False, passer=None, release_k=None, target=None, poss_x=None,
                              flagged=set())
                w.flags = []
                w.offense = "A"
                w._make_loose(None, "A", x, why="practice")
            elif ball.get("holder") is not None:
                h = f"A{int(ball['holder'])}"
                if h not in w.rob:
                    raise Refused("ball.holder must be one of your robots")
                w.state = "play"
                w.play = dict(k0=w.k, qb=h, snapper=h, handed=True, passed=False, forward=False, turnover=False,
                              carried_beyond=False, passer=None, release_k=None, target=None, poss_x=None,
                              flagged=set())
                w.flags = []
                w.offense = "A"
                w._hold(h, "right")
                w.ball_state = "held"
            else:
                x, y = xy_of(ball.get("xy"), "ball.xy")
                w.spot_ball(x, y)
                w.ball_state, w.air = "dead", None             # dead at its spot (not still held, loose or in the air)
            placed.append("ball")
        if not placed:
            raise Refused("nothing to place: give robots, opponents or ball")
        import mujoco
        mujoco.mj_forward(w.m, w.d)
        return {"ok": True, "placed": placed}

    def scene(self, cfg):
        from renderers.base import Scene
        xml, assets = scene_xml()
        return Scene(xml=xml, assets=assets)

    def spec(self, cfg, seat, m):
        team = m.team_of(seat) if hasattr(m, "team_of") else seat[0]
        robots = F.TEAM_ROBOTS[team]
        ents = [int(r[1:]) for r in robots]
        Y = SC.YD
        out = {
            "team": team, "your_robots": ents,
            "act": ('{"type": "walk", "v": [vx, vy, wz], "entity": "N"} | {"type": "stand", "entity": "N"} | '
                    '{"type": "throw", "to": [x, y], "speed": S, "entity": "N"} | {"type": "tackle", "to": [x, y], '
                    '"tv": [vx, vy], "entity": "N"} | {"type": "block", "v": [vx, vy, wz], "entity": "N"} | '
                    '{"type": "snap", "to": M, "entity": "N"} | {"type": "handoff", "to": M, "entity": "N"} | '
                    '{"type": "grip", "grip": "close" | "open", "entity": "N"}; walk and stand also take "try": 1 | 2 '
                    'and "kick": "punt" | "field_goal", walk "stiff_arm": "left" | "right"; every act takes "grip" '
                    '(both hands) or "grip_left" / "grip_right": "close" | "open" (only a closed arm catches); N = '
                    'your robot\'s number ' + str(ents)),
            "player_identity": SC.identity_spec(),
            "simulator": SIM_TEXT + " on the platform's learned skill layer (walking, get-up; the throw, the tackle "
                                    "and the block of the platform)",
            "match": {"players_per_team": SC.TEAM_SIZE, "halves": 2, "half_s": m.w.half_s,
                      "opponent": "scripted team" if m.single else "another player",
                      "opponent_level": m.level if m.single else None,
                      "first_possession": "us" if m.first == team else "them",
                      "rulebook": "the NFL rules (2025) for %d v %d humanoids, the field scaled 1/3 (1 yard = %g m); "
                                  "the deviations are listed in the task's README" % (SC.TEAM_SIZE, SC.TEAM_SIZE, Y),
                      "downs": "%d downs to gain 10 yards (%g m) from the scrimmage line (to_gain_x; the goal line when "
                               "nearer): a first down starts a new series; after a 4th down short of it the other "
                               "team takes over at the dead-ball spot" % (AR.DOWNS, FC.TO_GAIN),
                      "kicks": "kicks are declared and executed by the referee: the kickoff (each half's start, after a "
                               "touchdown with its try and after a field goal: the receiving team starts at its own 25, "
                               "x = %g); a punt (\"kick\": \"punt\": the other team starts %g m downfield, never "
                               "inside its own 20); a field goal (\"kick\": \"field_goal\", only from x >= %g: 3 "
                               "points); the try's kick (\"try\": 1: 1 point); after every kick both teams are placed "
                               "in the standard formation" % (FC.KICKOFF_START, FC.PUNT_NET, FC.FG_RANGE),
                      "scoring": "touchdown 6 (the ball carried across the opponents' goal line, or caught or recovered "
                                 "in their end zone); then the try: the kick (1 point) or one down from the 2-yard line "
                                 "(%g m: 2 points; the defence returning it to the other end zone scores 2); field goal 3; "
                                 "safety 2 (the ball dead in your own end zone with you responsible: the other team "
                                 "receives the kickoff)" % FC.TRY2,
                      "dead_ball": "the runner down (any part but hands and feet on the ground, contacted or not), the "
                                   "runner's forward progress stopped (in contact with an opponent and less than %g m "
                                   "forward over the last %g s: dead at its most forward point), the runner out of "
                                   "bounds (a foot on or beyond a side or end line), a forward pass that touches the "
                                   "ground (incomplete: back to the previous spot), a score, a recovery by a downed "
                                   "robot. A dead ball keeps rolling %g s out of play (it touches no robot: nobody can "
                                   "kick, carry or catch it), then the officials spot it at the next scrimmage line: "
                                   "laterally where it died if that is between the hash marks (y = +-%g), else on the "
                                   "nearer hash mark (also after out of bounds); after an incomplete pass, a replayed "
                                   "down or a penalty from the previous spot at the previous spot; after a kick, a "
                                   "touchback or a score in the middle" % (FC.PROGRESS_M, FC.PROGRESS_S,
                                                                          FC.DEAD_ROLL_S, round(FC.HASH_Y, 3)),
                      "fumbles": "a ball that slips out of a robot's hold, and a backward pass that touches the ground, "
                                 "is loose and live: a closed arm of an upright robot takes it as a catch (either team; "
                                 "it may run on), a downed robot touching it recovers it there (dead); out of bounds the "
                                 "team that last had it keeps it (never ahead of where it was fumbled); loose for %g s: "
                                 "dead, the team that last had it, never ahead of the fumble" % FC.LOOSE_MAX_S,
                      "snap": "the ball is spotted between the hash marks (dead_ball; ball_spot in the referee's "
                              "information); once ready for play your team has "
                              "%g s to snap (else delay of game: %g m back; a third delay in one down also costs the "
                              "down; %d delays of game in a row by your offence without a snap are a refusal to play: "
                              "the match ends and your team loses by %d points, a forfeit); at the snap every trunk centre at least %g m behind (offence) or beyond (defence) "
                              "the scrimmage line (a robot down or getting up is never offside: one in the neutral zone or "
                              "beyond its side of it is taken to its team area for the down the snap starts), "
                              "at least %d offensive robots within %g m behind it, every offensive "
                              "robot set (its trunk under %g m/s over the last %g s; one robot moving sideways or "
                              "backwards excepted), no contact with an opponent in the last second before the snap from the neutral zone or beyond; each a %g m foul"
                              % (FC.PLAY_CLOCK_S, FC.PEN5, FC.REFUSAL_DELAYS, FC.FORFEIT_MARGIN, round(FC.NEUTRAL / 2 + AR.LINE_MARGIN - 0.12, 3),
                                 FC.LINE_MIN, FC.LINE_DEPTH, FC.SET_V, FC.SET_S, FC.PEN5),
                      "passes": "one forward pass per down, from behind the scrimmage line; backward passes and "
                                "hand-offs anywhere behind the line; the quarterback may run",
                      "catch": "a ball in flight is caught by a closed arm (grip \"close\"): its centre within %g m "
                               "of the hand or of two points along the forearm, or, both hands closed, of the cradle %g "
                               "m ahead of the trunk at the chest while both hands are within %g m of it; the robot "
                               "upright, facing it (within %g deg of its heading), the ball at most %g m/s relative to "
                               "that hand; either team (an opponent's catch is an interception); passes are aimed at "
                               "%g m above the floor. A held ball lies along the forearm; it slips out when holding it "
                               "takes more grip than its hold allows (%g N tucked against the trunk, %g N two-handed, %g "
                               "N on one arm away from the body): a fumble; an opened hand lets the ball go %g s "
                               "later with the hand's velocity"
                               % (F.CATCH_R, F.CRADLE[0], F.CRADLE_HANDS_M, round(math.degrees(F.CATCH_FACING)),
                                  F.CATCH_VREL, F.CATCH_Z, F.GRIP_LIMIT_N["tuck"], F.GRIP_LIMIT_N["two_hands"],
                                  F.GRIP_LIMIT_N["one_arm"], F.HAND_OPEN_S),
                      "contact": "tackling and blocking are allowed (any body contact, the head included: robots run "
                                 "no injury risk, so head contact, roughing the passer and unnecessary roughness are not "
                                 "called); two contact fouls, each by the contact impulse between two opponents against "
                                 "the robot that moved into the other: pass interference (from the release of a forward "
                                 "pass until any robot but the passer touches the ball: %g N s or more within %g s between "
                                 "the pass's target beyond the scrimmage line and an opponent, by the robot not playing the "
                                 "ball; a robot plays the ball while it is no more than %g m farther than the other from "
                                 "where the pass comes down to %g m and closes on that point at %g m/s or more or stands "
                                 "within %g m of it; the defence's is called only if the pass is not completed: the "
                                 "offence gets the ball at the spot of the foul, at least 1 yard beyond the line, and a "
                                 "first down; the offence's costs %g m) and the late hit (a new contact after the whistle that "
                                 "knocks the opponent down: two opponents not touching at the dead moment nor in the "
                                 "%g s after it, a robot on its feet moving into the other (closing at %g m/s or more) "
                                 "until %g s after it, %g N s or more over the contact's first %g s, the other on its "
                                 "feet then and down within %g s: %g m from the next spot; contact continuing from the "
                                 "play, with a robot already down or knocking nobody down is no foul); fouls during the play are flagged, the play goes on and the other team gets "
                                 "the better of the play's result and the penalty"
                                 % (FC.PI_NS, FC.CONTACT_WINDOW_S, FC.PI_SIDE_M, FC.CATCH_Z, FC.PI_PLAY_V, FC.PI_PLAY_R, FC.PEN10,
                                    FC.LATE_S, AR.LATE_V, AR.LATE_WIN_S, FC.LATE_NS, FC.CONTACT_WINDOW_S, FC.LATE_FALL_S,
                                    FC.PEN15),
                      "piles": "%g s after the ball is dead the referee lifts robots still down and touching another "
                               "robot and places them upright at least %g m apart" % (FC.UNPILE_S, FC.UNPILE_GAP),
                      "clock": "running; it stops from a score to the next snap and, in the last %g s of a half, also "
                               "after an incomplete pass, out of bounds, a first down, a change of possession, a "
                               "penalty; a declared punt or field goal takes %g s; a half ends once the ball is dead "
                               "after its time" % (AR.LAST_MIN_S, FC.KICK_CLOCK_S),
                      "injured": "a robot down for %g s is taken to its team area beside your side line (your y < "
                                 "-%g) and stands there; it may walk back on after the next snap" % (AR.INJURED_S, SC.HALF_W),
                      "overtime": "a fixture that needs a winner: one series each from the opponents' 25, then "
                                  "2-point tries, at most %d rounds, then a coin toss" % AR.OT_TRY_ROUNDS},
            "frame": "your team's frame: you attack +x (the opponents' goal line at x = +%g, their end zone to x = +%g) "
                     "and defend the goal line at x = -%g; y to the left when facing +x; z up" % (SC.HALF_L, SC.END_X, SC.HALF_L),
            "field": {"goal_line_x": SC.HALF_L, "end_line_x": SC.END_X, "side_line_y": SC.HALF_W,
                      "middle_line_x": 0.0, "try_spot_m": FC.TRY2, "yard_m": Y, "safety_area_m": SC.BORDER,
                      "markings": "white lines; a line every 5 yards (%g m) across the field, hash marks at y = +-%g; "
                                  "the end zone you defend is a muted shade of your colour (slate blue: team A, dull "
                                  "red: team B), orange pylons at its corners" % (5 * Y, round(FC.HASH_Y, 3))},
            "ball": {"length_m": 2 * SC.BALL_C, "diameter_m": 2 * SC.BALL_A, "mass_kg": SC.BALL_MASS,
                     "colour": "brown with two white stripes", "drag_cd": F.BALL_CD},
            "robot": {"body": "Booster T1 (bodies/%s, revision %s; %d joints: %s)" % (
                          F.BODY_NAME, F.BODY.revision, NJ, ", ".join(JOINT_ORDER)),
                      "body_id": F.BODY_NAME, "stand_height_m": m.w.base_z,
                      "walk": {"scale": WALK_DOC, "range_min": [round(float(x), 3) for x in _WLO],
                               "range_max": [round(float(x), 3) for x in _WHI]},
                      "throw": "throw {to, speed}: the robot stops and winds up %g s (the holding arm lifts the ball "
                               "in front of its shoulder) and the ball leaves its hand on the low arc to `to` at catch "
                               "height, at most %g m/s, with an execution error (direction sd %g deg, speed sd %g %%); "
                               "it collides with the thrower too (aim clear of your own head and arm). A runner tucks the "
                               "ball against its flank (the quarterback too)" % (F.THROW_WINDUP_S, F.THROW_VMAX,
                                                            round(math.degrees(F.THROW_SD_DIR), 1), 100 * F.THROW_SD_SPEED),
                      "tackle": "tackle {to, tv}: the robot walks at the point `to` (led by `tv`), slowing to %g m/s "
                                "within %g m with both arms forward at the chest (the platform's tackle skill where "
                                "present)" % (F.TACKLE_SLOW_V, F.TACKLE_SLOW_M),
                      "block": "block {v}: walk at v with both arms up at the chest",
                      "hands": "the hand centres (robots.N.hands, your frame, x y z)",
                      "fallen": "the trunk below %g m or tilted more than %g deg; standing again (%g m, %g deg) for %g s "
                                "ends the fall" % (F.FALL_Z, math.degrees(F.FALL_TILT), F.UP_Z,
                                                    math.degrees(F.UP_TILT), F.UP_HOLD_S)},
            "camera": {"per_robot": "head camera (tile robotN of the observation)", "tile_px": list(SC.TILE),
                       "fovy_deg": SC.CAM_FOVY_DEG, "intrinsics": SC.intrinsics(),
                       "mount": {"link": SC.BW["head_link"], "cam_to_head": SC.cam_to_head(), "head_joints": F.HEAD_JOINTS},
                       "cam_to_trunk": m.w.cam_to_trunk([0.0, 0.0] if m.is_joint(seat) else list(F.HEAD_HOLD)),
                       "cam_to_trunk_head": [0.0, 0.0] if m.is_joint(seat) else list(F.HEAD_HOLD),
                       "head_chain": {k: (np.round(v, 6).tolist() if k.startswith("T_") else v)
                                      for k, v in m.w.head_chain.items()}},
        }
        if m.is_joint(seat):
            out["act"] = ('{"type": "joints", "q": [%d], "entity": "N"} | {"type": "traj", "k0": K, "q": [[%d], ...], '
                          '"entity": "N"} | {"type": "hold", "entity": "N"}; each may add "snap": M, "handoff": M, '
                          '"grip" | "grip_left" | "grip_right": "close" | "open", "release": true, "try": 1 | 2, '
                          '"kick": "punt" | "field_goal"' % (NJ, NJ))
            out["joint_level"] = {
                "joints": JOINT_ORDER,
                "range_rad": [[round(float(lo), 4), round(float(hi), 4)] for lo, hi in
                              zip(m.w._jlo[robots[0]], m.w._jhi[robots[0]])],
                "pd": {"kp": [round(float(x), 3) for x in F.BODY.kp], "kd": [round(float(x), 4) for x in F.BODY.kd],
                       "law": "tau = kp (target - q) - kd qd every 5 ms; the target is your row of 20 ms ago",
                       "action_latency_s": F.BODY.latency_s, "physics_dt_s": F.PHYS_DT},
                "stance_on_placement": [round(float(x), 4) for x in m.w.rest_q],
                "stand_height_m": m.w.base_z, "hold_after_placement_s": F.PLACE_HOLD_S,
                "joint_limits": {"velocity_rad_s": [round(float(x), 3) for x in F.BODY.limits()["speed_rad_s"]],
                                 "torque_nm": [round(float(x), 2) for x in F.BODY.limits()["torque_nm"]]}}
            out.update(JOINT_SPEC_TEXT)
            out["robot"] = {k: v for k, v in out["robot"].items() if k not in ("walk", "throw", "tackle", "block")}
        return out

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "stand": bp.Stand, "random": bp.Random, "truth": bp.TruthReference,
                "joint_reference": bp.JointReference}


class PPProgram:
    """A retest level's platform seat program: the practice player (practice_player/team.py Practice, its default
    mode) on the views FootballMatch._pp_view gives; its act body is the command (FootballMatch.apply parses it)."""

    def __init__(self, seed):
        self.seed, self.p = int(seed), None

    def decide(self, job):
        view = job["obs"]
        if self.p is None:
            import importlib.util
            import sys
            if PP_DIR not in sys.path:
                sys.path.append(PP_DIR)                     # its own plays.py / ffrules.py
            sp = importlib.util.spec_from_file_location("flagfootball_practice_team", os.path.join(PP_DIR, "team.py"))
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
            self.p = mod.Practice(view["spec"], "B", self.seed)
        body = self.p.act({"state": view["state"], "observation": {}})
        if body and "acts" in body:                         # a batch (amfootball-2: every robot in one call)
            return {"commands": list(body["acts"])}
        return {"commands": [body] if body else []}


SPORT = Football()
