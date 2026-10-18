"""beachvolleyball: 2 v 2 beach volleyball by Unitree G1 humanoids, real time. The four groups of contract ②
(core/sport.py):
  world        World (world.py): four G1s of the robot library in MuJoCo, each driven only through its joint-group
               arbiter (FALCON walking the legs); the ball (court.py) by impulses on the palms, bodies and the net
  actions      low: the arbiter's own commands for a robot: walk (FALCON's velocity command), plan (rows of joint
               targets for some of legs / waist / arms), release (a group back), walk_plan (a walk: v, v as rows or a
               goal the world walks to; with a plan), and toss; high: move / hit / toss, lowered by plan.py into
               walk_plan commands (move: a goal; hit: the arms' plan)
  referee      referee.py rules a rally from the world's events; this file keeps the score, the side switches every
               5 points and the service order (FIVB 12.2); one set to 15 (2 ahead), capped at 21-all; and the falls
               (D11: a robot not up within 3 s of a fall is stood up where it lies)
  observation  observe: score, service, the side's hits, its half, its own robots' bodies; cameras: each own robot's
               head camera (the G1's) + the sideline camera (the ball and the other robots only in the images)
The side that serves first starts on the half x < 0 with robots 0 and 1; a seat commands its robots as entities
"1" and "2" (team format: one robot, "1").
"""
from __future__ import annotations

import math
import os

import mujoco
import numpy as np

import plan as P
import referee as R
import robot as RB
import scenery
import tactics
import wind as windmod
from court import HALF_L
from core.spec import load
from core.sport import FINISHED, PLAYING, UNIT_OVER, LowLayer, MatchBase, Phase, Refused, check_command, sha_json
from skill_api import HIT
from world import DT, World, scene_xml

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = load(HERE)
WALKER = DECL["body"]["walker"]                              # the legs' walking policy; /spec walking: its table
DECL["spec"].update(walker=WALKER, walking=DECL["walking"][WALKER])
LOW = DECL["modes"]["low"]
OPEN = LOW.get("official", "skill") == "open"                # the low level is open robot control (the user's decision
if OPEN:                                                     # of 2026-10-18): its players' robots on an OpenArbiter
    DECL["spec"]["open_walker"] = LOW.get("walker", "falcon_legs")   # with this walker (FALCON on the legs only)
PRACTICE_SEED0 = 1_000_000                                   # D1: practice seed S runs world seed 1 000 000 + S
PRACTICE_OPPONENTS = {"none": None, "L1": 1}                 # sport.toml [devworld] opponents -> the scripted level


def _service_defaults():
    """(As soccer's.) Work around a setting the v0.2 generator does not pass to the sim service yet (tools/generate.py
    sim_env): the seats' sides of the team format (RO_SIDES; without them every seat is its own side and a team seat
    finds no robot of its own). core.serve imports the plugin before it reads the environment, so this default reaches
    its MatchConfig; a set value always wins. Mesa's llvmpipe starts one render thread per host CPU in every render
    worker: with four seats' camera workers that alone exceeds the sim container's pids_limit, and two threads draw the
    same pixels."""
    e = os.environ
    sides = DECL["formats"].get(e.get("RO_FORMAT", ""), {}).get("sides")
    if e.get("RO_SPORT") == DECL["sport"]["name"] and sides and not e.get("RO_SIDES"):
        e["RO_SIDES"] = ",".join(f"{k}={v}" for k, v in sides.items())
    e.setdefault("LP_NUM_THREADS", "2")


_service_defaults()
S = DECL["spec"]
REVISION = DECL["sport"]["revision"]
WIND_POLES = [[-2.0, 3.6, 2.8], [2.0, 3.6, 2.8]]
SIDELINE = {"name": "sideline", "pos": [0.0, -6.5, 3.4], "lookat": [0.0, 0.0, 0.9], "fovy_deg": 64.0,
            "width": 480, "height": 270}
HEAD = {"width": 360, "height": 270}                         # the head camera's image (its optics: /spec robot)
ROBOT = RB.spec(S["walking"], S["walker"])
BODY = P.Body(ROBOT)
SERVE_PALM = (0.30, -0.12, 0.08)                             # the server's right palm (trunk frame), facing up:
                                                             # the tossed ball falls clear of the trunk
SERVER_ARMS = RB.ARM_REST[:7] + [round(float(x), 4) for x in BODY.ik(np.zeros(3), np.eye(3), "right",
                                                                     np.array(SERVE_PALM), np.array([0.0, 0.0, 1.0]),
                                                                     np.array(RB.ARM_REST[7:]))]
MAX_ROWS = P.HORIZON
NUM = {"type": "number", "digits": 4}
TOSS_DOC = "the server lets the ball go straight up, fast enough to rise this high without drag"
FALL_UP_S = 3.0                                              # D11: not up within 3 s of a fall: stood up
STAND_UP_NET, STAND_UP_APART = 0.5, 0.7                      # m: where (off the net, off the other robots)
RECEIVERS_X = 1.8                                            # D4: the receivers' spot off the net


class Volley(MatchBase):
    dt = DT

    def __init__(self, cfg):
        self.cfg, self.k = cfg, 0
        self.robot_spec, self.body = ROBOT, BODY
        sides = cfg.side_list()
        self.single = len(sides) == 1
        first = cfg.first if cfg.first in sides else sides[0]
        self.order = [first] + [s for s in sides if s != first] + (["scripted"] if self.single else [])
        self.team = {0: self.order[0], 1: self.order[0], 2: self.order[1], 3: self.order[1]}
        self.practice = dict((cfg.params or {}).get("practice") or {})     # a practice world (D1; core/practice.py)
        self.no_opponent = self.single and self.practice.get("opponent") == "none"   # the launcher only
        self.open = cfg.action_level == "low" and OPEN       # open robot control: the players' robots
        players = [i for i in range(4) if self.team[i] != "scripted"] if self.open else []
        self.W = World(S, windmod.draw(cfg, "match", S["wind_max_m_s"]), WIND_POLES, open_robots=players)
        self.launches = 0                                    # practice: balls launched (practice_set)
        self.fall = R.Falls(4, FALL_UP_S)                    # D11
        self.score = {s: 0 for s in self.order[:2]}
        self.half = {self.order[0]: -1, self.order[1]: 1}
        self.serving, self.last_server = self.order[0], {self.order[0]: None, self.order[1]: None}
        self.server = 0                                      # 12.2: robot 0 serves first
        self.points: list[dict] = []
        self.serve_faults: list[dict] = []                   # first services that were faults (served again: D10)
        self.attempt = 1                                     # the service's attempt (1, or 2 after a fault)
        self.scored = False                                  # the last rally ended with a point
        self.rally = None
        self.channels: dict = {}                             # robot -> (placement, its planner channels: plan.py)
        self.over = False
        self.waiting = False                                 # a rally ended: frozen until resume()
        self.scripted = None
        if self.single and not self.no_opponent:
            import scripted
            self.scripted = scripted.Team(self, [2, 3], int(cfg.level or 1))
        self.setup()

    # ------------------------------------------------------------------ seats and robots
    def robots_of(self, seat) -> list[int]:
        side = self.cfg.side_of(seat)
        own = [i for i in range(4) if self.team[i] == side]
        if len(self.cfg.seats_of(side)) == 2:                # team format: one robot per seat
            return [own[self.cfg.seats_of(side).index(seat)]]
        return own

    def entities(self, seat):
        return tuple(str(k + 1) for k in range(len(self.robots_of(seat))))

    def robot(self, seat, entity) -> int:
        return self.robots_of(seat)[int(entity) - 1]

    def side_of_robot(self, i) -> int:
        return self.half[self.team[i]]

    # ------------------------------------------------------------------ rallies
    def setup(self):
        """Between rallies (frozen): the robots to their places, the ball to the server, the whistle."""
        srv_side, rcv_side = self.serving, [s for s in self.order[:2] if s != self.serving][0]
        self.last_server[srv_side] = self.server
        h = self.half[srv_side]
        for i in range(4):
            hi = self.half[self.team[i]]
            yaw = 0.0 if hi < 0 else math.pi
            if self.no_opponent and self.team[i] == "scripted":     # practice without an opponent: parked away
                self.W.place(i, hi * PARK[0], PARK[1] * (1 if i == 2 else -1), yaw)
            elif i == self.server:                             # holding the ball forward on its right palm
                self.W.place(i, hi * (HALF_L + 0.6), 0.0, yaw, SERVER_ARMS)
            elif self.team[i] == srv_side:
                self.W.place(i, hi * 1.2, 0.6, yaw)
            else:
                k = [j for j in range(4) if self.team[j] == rcv_side].index(i)
                self.W.place(i, hi * RECEIVERS_X, (-0.75, 0.75)[k], yaw)
        self.fall.reset()
        mujoco.mj_forward(self.W.model, self.W.data)
        self.W.hold(self.server)
        self.W.ball.v = np.zeros(3)
        self.W.ball_step()
        self.rally = R.Rally(self.server, h, float(self.W.data.time))
        if self.scripted:
            self.scripted.new_rally()

    def step(self):
        if self.over or self.waiting:
            return []
        self.control()
        events = self.W.step()
        self.k += 1
        t = float(self.W.data.time)
        self.falls(t)
        if self.no_opponent:                                 # practice, the launcher: no service clock; a rally's
            out = R.rally_clock(self.rally, t, S["rally_cap_s"]) if self.rally.served else None   # from its ball
        else:
            out = R.serve_clock(self.rally, t) or R.rally_clock(self.rally, t, S["rally_cap_s"])
        for ev in events:
            if out:
                break
            ev = dict(ev)
            if ev["kind"] in ("touch", "net"):
                ev["side"] = self.side_of_robot(ev["robot"])
            out = R.decide(self.rally, ev)
        if out:
            self.end_rally(*out)
        return events

    def control(self):
        """The platform's part of a control step: the scripted pair's play."""
        if self.scripted:
            self.scripted.act()

    def falls(self, t):
        """D11 (referee.Falls): a fall is no fault; a robot not back in a standing or walking posture within FALL_UP_S
        of its fall is stood up where its pelvis lies, on its own half at least STAND_UP_NET off the net and
        STAND_UP_APART from the other robots, facing the net, its plan dropped."""
        W = self.W
        for i in self.fall.due(t, W.fallen, W.upright):
            h = self.side_of_robot(i)
            p = W.ground_xy(i)
            p[0] = h * max(STAND_UP_NET, h * p[0])
            p = R.stand_spot(p, [W.ground_xy(j) for j in range(4) if j != i], STAND_UP_APART)
            self.W.place(i, float(p[0]), float(p[1]), 0.0 if h < 0 else math.pi)

    def toss(self, i, height):
        if self.W.ball.held == i and not self.rally.tossed:
            self.W.toss(i, height)
            R.decide(self.rally, {"kind": "toss", "robot": i, "t": float(self.W.data.time)})

    def launch(self, p, v):
        """Practice without an opponent (D1 /set): the ball in flight from p at v now, as the opposing side's ball
        just played over (any rally under way ends without a point: a new rally from this ball). The referee rules
        it as a ball coming over (not a service: D12 does not apply), your side's hits and the landing as in a match."""
        W, t = self.W, float(self.W.data.time)
        opp_half = -self.half[self.order[0]]
        r = R.Rally(next(i for i in range(4) if self.team[i] == self.order[1]), opp_half, t)
        r.tossed = r.served = True
        r.owner, r.hits, r.last_side, r.attack_done = opp_half, 1, opp_half, True
        r.last = {"kind": "launch", "robot": -1, "t": t, "side": opp_half}
        self.rally = r
        W.ball.held, W.ball.p, W.ball.v = None, np.asarray(p, float).copy(), np.asarray(v, float).copy()
        W.ball.top = W.ball.top_before = float(W.ball.p[2])
        W.data.mocap_pos[W.ball_mocap] = W.ball.p
        self.launches += 1

    def end_rally(self, winner_half, rule, why):
        winner = next(s for s in self.order[:2] if self.half[s] == winner_half)
        srv = self.half[self.serving]
        service_fault = winner_half != srv and not self.rally.received                  # D10
        if self.no_opponent:                                 # practice, the launcher: no second service, no set end,
            self.score[winner] += 1                          # no side switch; your side serves (or a launch comes)
            launched = self.rally.last is not None and self.rally.last.get("kind") == "launch" or \
                self.rally.serving_side != srv
            self.points.append({"winner": winner, "rule": rule, "why": why, "server": None if launched else self.server,
                                "launched": launched, "service_fault": winner_half != self.rally.serving_side and not
                                self.rally.received and not launched, "score": dict(self.score),
                                "t": round(float(self.W.data.time), 3)})
            self.attempt, self.scored, self.waiting = 1, False, True
            return
        if self.attempt == 1 and service_fault:
            self.serve_faults.append({"side": self.serving, "rule": rule, "why": why, "server": self.server,
                                      "t": round(float(self.W.data.time), 3)})
            self.attempt, self.scored, self.waiting = 2, False, True           # the same server serves again
            return
        self.attempt, self.scored = 1, True
        self.score[winner] += 1
        self.points.append({"winner": winner, "rule": rule, "why": why, "server": self.server,
                            "service_fault": service_fault, "score": dict(self.score),
                            "t": round(float(self.W.data.time), 3)})
        a, b = (self.score[s] for s in self.order[:2])
        if (max(a, b) >= S["set_points"] and abs(a - b) >= 2) or max(a, b) > S["cap_points"]:
            self.over = True
            return
        if winner != self.serving:                           # 12.2.2.2: the other player of the new serving team
            self.serving = winner
            mates, prev = [i for i in range(4) if self.team[i] == winner], self.last_server[winner]
            self.server = mates[0] if prev is None else next(i for i in mates if i != prev)
        self.waiting = True

    def resume(self):
        if self.waiting and not self.over:
            if self.scored and sum(self.score.values()) % S["switch_every"] == 0:
                for s in self.half:
                    self.half[s] = -self.half[s]
            self.waiting = False
            self.setup()

    # ------------------------------------------------------------------ referee
    def phase(self):
        if self.over:
            return Phase(FINISHED, reason="match_over")
        if self.waiting:
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats), reason="point")
        return Phase(PLAYING)

    def scores(self):
        return {s: self.score[s] for s in self.order[:2] if s != "scripted"}

    def continuous_score(self):
        """sport.toml [score] (core 0.2.14): each side's share of the set's points, 0-1 (0.5 before any point); the
        scripted pair's points count (scores() leaves them out)."""
        total = sum(self.score.values())
        return {s: self.score[s] / total if total else 0.5 for s in self.score}

    def tiebreaks(self):
        def points(m):
            a, b = (m.score[s] for s in m.order[:2])
            return None if a == b else (m.order[0] if a > b else m.order[1])
        return [("set_score", points)]

    def state_digest(self):
        return sha_json({"k": self.k, "score": self.score, "points": self.points, "attempt": self.attempt,
                         "serve_faults": self.serve_faults, "ball": self.W.ball.state(), "down": self.fall.down,
                         "q": [round(float(x), 6) for x in self.W.data.qpos],
                         "arbiters": [[round(float(x), 6) for x in a.memory()] for a in self.W.arbs],
                         "navigators": [g.memory() if g else None for g in self.W.goals],
                         "waiting": [w.memory() for w in self.W.waiting]})

    # ------------------------------------------------------------------ observation
    def observe(self, seat, query=None):
        side = self.cfg.side_of(seat)
        opp = [s for s in self.order[:2] if s != side][0]
        mine = self.robots_of(seat)
        r = self.rally
        out = {"score": {"you": self.score[side], "opponent": self.score[opp]}, "half": self.half[side],
               "time_s": round(float(self.W.data.time), 3),
               "situation": "between_rallies" if self.waiting or self.over else ("rally" if r.served else "service"),
               "serving": self.serving == side,
               "server": str(mine.index(self.server) + 1) if self.server in mine else None,
               "service_clock_s": round(max(0.0, R.SERVE_S - (float(self.W.data.time) - r.whistle_t)), 3)
               if not r.served else None,
               "serve_attempt": self.attempt,
               "your_hits": r.hits if r.owner == self.half[side] else 0,
               "robots": {str(n + 1): self.W.robot_state(i) | {
                   "holding_ball": self.W.ball.held == i,
                   "tossed_s": round(r.toss_t, 3) if r.toss_t is not None and r.server == i else None}
                          for n, i in enumerate(mine)}}
        if self.points:
            p = self.points[-1]
            out["last_point"] = {"winner": "you" if p["winner"] == side else "opponent", "rule": p["rule"],
                                 "why": p["why"]}
        if self.attempt == 2:
            f = self.serve_faults[-1]
            out["first_serve_fault"] = {"by": "you" if f["side"] == side else "opponent", "rule": f["rule"],
                                        "why": f["why"]}
        return out

    def cameras(self, seat, query=None):
        W = self.W
        return [head_camera(W.model, W.data, i, f"head{n + 1}")
                for n, i in enumerate(self.robots_of(seat))] + [SIDELINE]

    def render_state(self):
        d, W = self.W.data, self.W
        ball = [float(x) for x in W.ball.p]
        shadows = [scenery.shadow_at(d.xpos[W.pelvis[i]], 0.45) for i in range(4)]
        shadows.append(scenery.shadow_at(ball) if ball[2] > 0 else [0.0, 0.0, -5.0])
        pos = [list(p) for p in WIND_POLES] + [ball] + shadows
        quat = [windmod.sock_quat(W.wind)] * 2 + [[1.0, 0.0, 0.0, 0.0]] * (1 + len(shadows))
        return {"qpos": [float(x) for x in d.qpos], "mocap_pos": pos, "mocap_quat": quat}

    def unit(self) -> int:
        """The rally under way (an act begun in an earlier one is dropped): one per point or replayed service."""
        return len(self.points) + len(self.serve_faults)

    def final_fields(self):
        """The sport's fields, and each robot's self-collision record (bodies/selfcollision.py Monitor: recorded
        only)."""
        return {"points": self.points, "serve_faults": self.serve_faults, "order": self.order[:2],
                "wind": [round(float(x), 3) for x in self.W.wind[:2]],
                "self_collision": {RB.prefix(i).rstrip("_"): a.rig.selfcol.summary() for i, a in enumerate(self.W.arbs)},
                **({"walker_usage": self.walker_usage()} if self.W.open else {}),
                **({"level": int(self.cfg.level or 1)} if self.single else {})}

    def walker_usage(self) -> dict:
        """Open robot control (S3, recorded only, not scored): per side and robot (its entity), whether the player used
        the walking policy for its legs (bodies/control/opencontrol.py walker_usage: steps, the legs' steps per owner,
        walker_share, used, switches)."""
        out: dict = {}
        for side in self.order[:2]:
            if side == "scripted":
                continue
            mine = [i for i in range(4) if self.team[i] == side]
            out[side] = {str(n + 1): self.W.walker_usage(i) for n, i in enumerate(mine)}
        return out

    def broadcast_frame(self):
        """The spectator frame (core.spectator): the robots' poses (qpos) with the time, the ball and the score."""
        return {"q": [round(float(x), 5) for x in self.W.data.qpos], "t": round(float(self.W.data.time), 3),
                "ball": [round(float(x), 3) for x in self.W.ball.p], "score": dict(self.score)}

    # ------------------------------------------------------------------ actions
    def schema(self, seat):
        return low_schema(self.entities(seat), open_control=self.open)

    def apply(self, seat, cmd):
        if cmd["type"] == "noop":                         # the skill in the loop gave no valid command
            return {}
        i = self.robot(seat, cmd["entity"])
        if cmd["type"] == "toss":
            self.toss(i, cmd["height"])
            return {"tossed": self.W.ball.held is None}
        why = self.W.command(i, cmd)
        return {"refused": why} if why else {"effect_step": self.k}


PARK = (6.5, 4.0)                                            # practice without an opponent: the other pair stands
                                                             # here (x times its half's sign, y +-), out of the play


def head_camera(m, d, i, name):
    """Robot i's head camera (the library's head_left, the D435i stand-in) where it is now."""
    c = m.camera(f"{RB.prefix(i)}{RB.CAMERA}").id
    pos, Rc = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
    return {"name": name, "pos": [float(x) for x in pos], "lookat": [float(x) for x in pos - Rc[:, 2]],
            "up": [float(x) for x in Rc[:, 1]], "fovy_deg": float(m.cam_fovy[c]), **HEAD}


# ------------------------------------------------------------------------------------------------ action layers
GROUPS = RB.layout(RB.B)[1]                                  # the arbiter's joint groups: legs, waist, arms


K0_DOC = ("optional: the control step it takes over at (row 0 of its rows); until then the robot goes on with the "
          "commands before it; a step past: at once, its rows of steps past skipped")


JOINTS_DOC = ("open robot control (bodies/control/opencontrol.py OpenArbiter.command, passed unchanged): q = joint "
              "targets in /spec robot joints order, all 29 (the legs become yours) or the 17 of the waist and arms "
              "(the legs keep their owner), one row or up to 300 rows (one per 10 ms control step from the next; the "
              "last row stays the target); walk = the walking service's command [vx, vy, wz] (the legs to the "
              "walker from the next step; with 29 targets their leg values are ignored); qd = optional velocity "
              "targets (q's shape or one row). Targets are saturated at the joint ranges and speed limits, not "
              "refused; the PD gains are the platform's (/spec open_control); no feed-forward torques")


def low_schema(entities, open_control: bool = False):
    """The low level: the robot library's arbiter commands for one robot (bodies/control/arbiter.py), and the toss;
    with open_control also joints (OpenArbiter.command)."""
    ents = list(entities)
    ent = {"type": "enum", "values": ents, "default": ents[0], "doc": "which of your robots"}
    rows = {"type": "rows", "max_rows": RB.B.decl["lowlevel"]["max_rows"]}
    joints = {"joints": {"entity": ent, "q": {"type": "vector or rows", "unit": "rad", "doc": JOINTS_DOC},
                         "walk": {"type": "vector", "len": 3, "unit": "[m/s, m/s, rad/s]",
                                  "doc": "the walking service's command (the legs to the walker)"},
                         "qd": {"type": "vector or rows", "unit": "rad/s", "doc": "optional velocity targets"}}}
    return ({**joints} if open_control else {}) | {"walk": {"entity": ent, "v": {"type": "vector", "len": 3, "unit": "[m/s, m/s, rad/s]",
                                          "doc": "FALCON's velocity command [vx forward, vy left, wz] in the robot's "
                                                 "frame, held until replaced; the legs go (back) to FALCON"}},
            "plan": {"entity": ent, "groups": {"type": "list", "doc": "some of legs, waist, arms, in that order"},
                     "q": {**rows, "unit": "rad", "doc": "one row of joint targets per 10 ms control step from the "
                                                         "next one: the groups' joints side by side"},
                     "qd": {**rows, "unit": "rad/s", "doc": "optional velocity targets"},
                     "tau": {**rows, "unit": "N m", "doc": "optional feed-forward torques"},
                     "kp": {"type": "number or list", "doc": "optional: one gain or one per joint"},
                     "kd": {"type": "number or list", "doc": "optional: one gain or one per joint"},
                     "k0": {"type": "integer", "doc": K0_DOC}},
            "release": {"entity": ent, "group": {"type": "enum", "values": list(GROUPS),
                                                 "doc": "legs back to FALCON (the handover), waist / arms held"}},
            "walk_plan": {"entity": ent,
                          "v": {"type": "vector or rows", "unit": "[m/s, m/s, rad/s]",
                                "doc": "a walking command (held), or one per control step (then standing)"},
                          "goal": {"type": "vector", "len": 3, "unit": "[m, m, m/s]",
                                   "doc": "walk to (x, y) at up to speed (FALCON, the world's navigation: navigate.py)"},
                          "face": {**NUM, "unit": "rad", "doc": "with goal: the facing at the end"},
                          "hold_face": {"type": "boolean", "doc": "with goal: face `face` all the way (stepping "
                                        "sideways or back); else face the way it goes, keep the heading over the last "
                                        "metre and turn to face once there"},
                          "groups": {"type": "list", "doc": "the plan's groups, as plan's"},
                          "q": {**rows, "unit": "rad"}, "qd": {**rows, "unit": "rad/s"}, "tau": {**rows, "unit": "N m"},
                          "kp": {"type": "number or list"}, "kd": {"type": "number or list"},
                          "k0": {"type": "integer", "doc": K0_DOC}},
            "toss": {"entity": ent, "height": {**NUM, "min": 0.3, "max": 3.0, "unit": "m", "doc": TOSS_DOC}}}


def numbers(v, what, rows=False):
    """v as finite floats (a list of rows of equal length with rows=True), or Refused."""
    try:
        a = np.asarray(v, float)
    except (TypeError, ValueError):
        raise Refused(f"{what} must be numbers") from None
    if (rows and a.ndim != 2) or not np.isfinite(a).all():
        raise Refused(f"{what} must be {'rows of ' if rows else ''}finite numbers")
    return a.tolist()


class PlanLayer(LowLayer):
    """The low level: the arbiter's commands (their content is checked by the arbiter when applied: a refused one is
    answered with the reason and changes nothing), or the server's toss."""

    def __init__(self):
        super().__init__(None)

    def parse(self, seat, body, match, ctx):
        if not isinstance(body, dict):
            raise Refused("the action must be a JSON object")
        kinds = match.schema(seat)
        kind = body.get("type")
        if kind == "joints" and "joints" in kinds:           # open control: to the arbiter as it is (its checks)
            fields = ("q", "walk", "qd", "tau", "kp", "kd")
            out = check_command({"joints": {"entity": kinds["joints"]["entity"]}},
                                {k: v for k, v in body.items() if k not in fields})
            for k in fields:
                if k in body:
                    out[k] = numbers(body[k], k)
            if "q" not in out and "walk" not in out:
                raise Refused("joints needs q, walk or both")
            return out
        if kind == "walk":
            out = check_command({"walk": {"entity": kinds["walk"]["entity"]}},
                                {k: v for k, v in body.items() if k != "v"})
            v = numbers(body.get("v"), "v")
            if len(v) != 3:
                raise Refused("v must be [vx, vy, wz]")
            return {**out, "v": v}
        if kind in ("plan", "walk_plan"):
            fields = ("groups", "q", "qd", "tau", "kp", "kd", "k0", "v", "goal", "face", "hold_face")
            out = check_command({kind: {"entity": kinds[kind]["entity"]}},
                                {k: v for k, v in body.items() if k not in fields})
            if kind == "plan" and any(k in body for k in ("v", "goal", "face", "hold_face")):
                raise Refused("plan takes groups, q, qd, tau, kp, kd (a walk too: walk_plan)")
            if "v" in body and "goal" in body:
                raise Refused("walk_plan walks by v or by goal, not both")
            if "v" in body:
                v = numbers(body["v"], "v")
                if np.shape(v)[-1:] != (3,) or np.ndim(v) not in (1, 2) or len(v) > MAX_ROWS:
                    raise Refused(f"v must be [vx, vy, wz] or up to {MAX_ROWS} rows of them")
                out["v"] = v
            if "goal" in body:
                g = numbers(body["goal"], "goal")
                if len(g) != 3 or not 0 < g[2] <= 2.0:
                    raise Refused("goal must be [x, y, speed] with 0 < speed <= 2 m/s")
                out["goal"] = g
            if "face" in body or "hold_face" in body:
                if "goal" not in body:
                    raise Refused("face and hold_face go with goal")
                if "face" in body:
                    out["face"] = numbers([body["face"]], "face")[0]
                if "hold_face" in body:
                    if not isinstance(body["hold_face"], bool):
                        raise Refused("hold_face is true or false")
                    out["hold_face"] = body["hold_face"]
            if kind == "plan" or "q" in body:
                groups = body.get("groups")
                if not isinstance(groups, list) or not groups or any(g not in GROUPS for g in groups):
                    raise Refused(f"groups must be a list of some of {list(GROUPS)}")
                out["groups"] = groups
                for k in ("q", "qd", "tau"):
                    if k in body or k == "q":
                        out[k] = numbers(body.get(k), k, rows=True)
                for k in ("kp", "kd"):
                    if k in body:
                        out[k] = numbers(body[k], k)
            elif any(k in body for k in ("groups", "qd", "tau", "kp", "kd")):
                raise Refused("a plan needs q")
            if "k0" in body:
                k0 = body["k0"]
                if isinstance(k0, bool) or not isinstance(k0, (int, float)) or k0 != int(k0) or k0 < 0:
                    raise Refused("k0 must be a control step (an integer)")
                out["k0"] = int(k0)
            return out
        return check_command({k: kinds[k] for k in ("release", "toss")}, body)


class HighLayer(LowLayer):
    """The high level: intents per robot channel (walk, arms), lowered to walk_plan commands (plan.py)."""
    level = "high"

    def __init__(self):
        super().__init__(None)

    def schema(self, match, seat):
        ents = list(match.entities(seat))
        ent = {"type": "enum", "values": ents, "default": ents[0], "doc": "which of your robots"}
        return {"move": {"entity": ent, "x": {**NUM, "min": -7.0, "max": 7.0, "unit": "m"},
                         "y": {**NUM, "min": -5.0, "max": 5.0, "unit": "m"},
                         "yaw": {**NUM, "min": -math.pi, "max": math.pi, "unit": "rad", "doc": "the facing at the end"}},
                "hit": {"entity": ent, **HIT.request_schema()["hit"]},           # the skill (skill_api.py)
                "toss": {"entity": ent, "height": {**NUM, "min": 0.3, "max": 3.0, "unit": "m", "doc": TOSS_DOC}}}

    def parse(self, seat, body, match, ctx):
        return check_command(self.schema(match, seat), body)

    def snapshot(self, seat, cmd, match, ordinal):
        """A hit's job for prepare (off the world lock): the world as it is now, copied."""
        if cmd.get("type") != "hit":
            return None
        i = match.robot(seat, cmd["entity"])
        walk = P.walk_of(P.channels(match.channels, match.W, i), match.k)
        return {"k": match.k, "i": i, "cmd": cmd, "world": match.W.copy(), "body": match.body, "walk": walk}

    def prepare(self, job):
        """A hit's swing, planned and previewed on the copied world (plan.swing)."""
        return dict(P.swing(job["body"], job["world"], job["i"], job["cmd"], job["walk"]), k=job["k"])

    def lower(self, seat, cmd, prepared, match):
        """The intent as the low-level command it lowers to (plan.lower_intent: walk_plan; a hit's swing prepared off
        the lock, its rows from this step on); one the robot cannot do lowers to an empty walk_plan (nothing changes)
        and says why."""
        i = match.robot(seat, cmd["entity"])
        if cmd["type"] == "toss":
            return cmd, {}
        low, why = P.lower_intent(P.channels(match.channels, match.W, i), match, i, cmd, prepared)
        info = {"not_done": why, **hit_hint(match, i, cmd, why)} if why else {}
        return {"type": "walk_plan", "entity": cmd["entity"], **(low or {})}, info


def hit_hint(match, i, cmd, why: str) -> dict:
    """What would let robot i make a hit it cannot (its body's facts): too soon -> the least in_s; out of reach ->
    where to stand for it (stand_at: tactics.stance), about how long the walk there takes (walk_s: forward at the
    walking speed, sideways at vy_gain of it, plus the walking policy's lag) and the nearest point the palm reaches
    from where the trunk will be (/spec robot reach); into the body or too fast -> what to change."""
    if cmd["type"] != "hit":
        return {}
    if why == "too soon":
        return {"least_in_s": round(P.LEAD / P.RATE + P.CRUISE + 0.06, 2)}
    if not why.startswith("the palm cannot be there"):
        return {"try": "the other arm, or a contact farther from the trunk"} if "body" in why else {}
    st, w = match.W.robot_state(i), match.robot_spec["walking"]
    p, n = np.asarray(cmd["p"], float), np.asarray(cmd["n"], float) / np.linalg.norm(cmd["n"])
    facing = (math.cos(st["yaw"]), math.sin(st["yaw"]))
    stand, _ = tactics.stance(p, n, facing, cmd["arm"], p[2] > 1.1, w["stand_trunk_m"])
    d = P.rot_z(-st["yaw"])[:2, :2] @ (stand - [st["x"], st["y"]])          # the robot's frame
    walk_s = max(abs(d[0]) / w["vx_max_m_s"], abs(d[1]) / (w["vy_max_m_s"] * w["vy_gain"])) + P.LAG[0]
    root = P.trunk_at(st, cmd["in_s"], P.walk_of(P.channels(match.channels, match.W, i), match.k), w["vy_gain"])
    tp, tR = P.torso_frame(st, root)
    q = tR.T @ (p - tp)                                                  # the trunk's frame at the contact
    bands = match.robot_spec["reach"]
    band = min(bands, key=lambda b: abs(q[2] - sum(b["z"]) / 2))
    ys = {"left": band["y"], "right": [-band["y"][1], -band["y"][0]],
          "both": [max(band["y"][0], -band["y"][1]), min(band["y"][1], -band["y"][0])]}[cmd["arm"]]
    near = np.clip(q, [band["x"][0], ys[0], band["z"][0]], [band["x"][1], ys[1], band["z"][1]])
    return {"stand_at": [round(float(x), 2) for x in stand], "walk_s": round(float(walk_s), 1),
            "nearest_p": [round(float(x), 3) for x in tp + tR @ near]}


class VolleySport:
    name, protocol, revision, source_dirs, workers = "beachvolleyball", "realtime", REVISION, [HERE], ()

    def build(self, cfg):
        drill = os.environ.get("RCB_DRILL")               # a training-ground drill (drill.py), never a match
        if drill:
            import drill as D
            return D.make(drill, cfg, Volley)
        return Volley(cfg)

    def action_layer(self, level):
        return HighLayer() if level == "high" else inloop_layer() or PlanLayer()

    def scene(self, cfg):
        from renderers.base import Scene
        return Scene(xml=scene_xml(S, WIND_POLES))

    def spec(self, cfg, seat, match):
        """/spec: the cameras, the robot, the windsocks; the skill API's contract at both levels; at the low level also
        the deliverable and the toolkit (sport.toml [modes.low]: implement hit yourself, evaluated after the match)."""
        from renderers.base import CameraDef
        cams = match.cameras(seat)
        lo = DECL["modes"]["low"]
        skill = {"skill_contract": HIT.describe()} if cfg.action_level != "low" else {
            "skill_contract": HIT.describe(lo["deliverable"]),
            "toolkit": {"manifest": lo["toolkit_path"], "practice_requests": lo["cases"]["practice_path"],
                        "tools": lo["tools"], "forbidden": lo["forbidden"]}}
        if cfg.action_level == "low" and getattr(match, "open", False):    # open robot control: the interface's numbers
            arb = match.W.arbs[match.robots_of(seat)[0]]
            skill["open_control"] = {
                **arb.spec(), "action": "joints: " + JOINTS_DOC,
                "observation": "observation robots[E] also has targets (the 29 in force), owners (legs / waist / arms: "
                               "walk = the walker, plan = yours, hold = the body holds them), walker (name, active: it has "
                               "the legs, targets: its latest 12 leg targets, computed in the shadow while you have the "
                               "legs) and saturated (the joints whose targets were saturated this step)",
                "walker_usage": "whether you used the walking policy for the legs is recorded per robot (the match "
                                "record, final.json walker_usage); it is not scored",
                "skills": "none: no hit, no kick (a kick is refused); the walker is an optional service"}
        layer = _INLOOP.get("layer")
        if cfg.action_level == "low" and layer is not None and seat in layer.loops:   # sport.toml [modes.low.inloop]
            il = lo["inloop"]
            skill["skill_in_loop"] = {
                "skills": il["skills"], "deliverable": lo["deliverable"]["path"], "step_every_steps": il["step_every"],
                "free": il["free"], "joint_commands": "any time (open robot control)" if OPEN else il["raw_rule"],
                "act": "{'type': 'hit', 'entity': E, 'in_s': S, 'arm': ARM, 'p': [x, y, z], 'n': [nx, ny, nz], "
                       "'speed': V}: your hit.py makes robot E's stroke",
                "robots": ("one skill process for your seat: hit() gets the called robot's state (state['entity'] "
                           "names it); step() gets the state of the robot of your last hit, and a command it returns "
                           "without an entity goes to that robot"),
                "timing": ("your skill's compute counts: the world runs on while it computes; its command takes "
                           "effect at the first control step after it returns; in_s counts from state['step'] (the "
                           "step your call arrived)"),
                "reload": "at the start of every rally, if the skill's files changed"}
        return {**skill, "cameras": [dict(c, **CameraDef.from_dict(c).intrinsics()) for c in cams],
                "head_camera": {**match.robot_spec["head_camera"], **HEAD,
                                "looks": "the G1's head camera (head_left, the D435i stand-in) on the trunk: pos, "
                                         "forward and up in the trunk's frame (torso_link: x forward, z up), so it "
                                         "rolls and pitches with the trunk"},
                "windsocks": WIND_POLES, "robot": match.robot_spec, "walker": S["walker"], "walking": S["walking"]}

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "random": bp.Random, "open_reference": bp.OpenReference}

    # ------------------------------------------------------------------ the development world (D1, core/practice.py)
    def practice_config(self, cfg, seat, opponent, seed, scene=None):
        """The practice world's config: the single format (your side A against nothing but the launcher, or the
        public scripted L1 as a black box), world seed PRACTICE_SEED0 + seed, the task's action level (the same
        robots, arbiters and walker as your match's); a duel seat practises as side A of a single world."""
        from core.sport import MatchConfig
        if opponent not in PRACTICE_OPPONENTS:
            raise Refused(f"opponent must be one of {list(PRACTICE_OPPONENTS)}")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < PRACTICE_SEED0:
            raise Refused(f"seed must be an integer in [0, {PRACTICE_SEED0})")
        if cfg.format not in ("single", "duel"):
            raise Refused("practice worlds are for the single and duel formats")
        return MatchConfig(sport=cfg.sport, format="single", seats=("A",), seed=PRACTICE_SEED0 + seed, first="A",
                           slowdown=cfg.slowdown, level=PRACTICE_OPPONENTS[opponent], action_level=cfg.action_level,
                           play=cfg.play, params={**(cfg.params or {}), "practice": {"opponent": opponent}},
                           renderer=cfg.renderer)

    def practice_seats(self, cfg_practice, seat):
        return ("A",)

    def practice_set(self, match, seat, body):
        """/set (opponent "none" only): the launcher. {"launch": {"p": [x, y, z], "v": [vx, vy, vz]}}: a ball in flight
        from p (the opponents' side of the net) at v; or {"serve": {"depth": [lo, hi], "apex": [lo, hi], "seed": n}}
        (all optional): a legal service drawn from the public distribution of b9.py (from behind the opponents' end
        line, coming down depth m off the net in your half, its arc's top apex m high, in this world's wind). The ball
        is the opposing side's, just played over: a new rally (D1: the reply has no world quantities)."""
        if not getattr(match, "no_opponent", False):
            raise Refused('/set launches balls in a practice world without an opponent (opponent "none")')
        extra = sorted(set(body) - {"id", "launch", "serve"})
        if extra:
            raise Refused(f"unknown fields {extra}: /set takes launch or serve")
        if ("launch" in body) == ("serve" in body):
            raise Refused("/set takes one of launch {p, v} or serve {depth, apex, seed}")
        mine = match.half[match.order[0]]
        if "launch" in body:
            L = body["launch"]
            if not isinstance(L, dict) or set(L) != {"p", "v"}:
                raise Refused("launch is {p: [x, y, z], v: [vx, vy, vz]}")
            p, v = (np.asarray(numbers(L[k], k), float) for k in ("p", "v"))
            if p.shape != (3,) or v.shape != (3,):
                raise Refused("p and v have 3 numbers each")
            lo, hi = np.array(LAUNCH_BOX[0]), np.array(LAUNCH_BOX[1])
            if (p < lo).any() or (p > hi).any() or p[0] * mine > -0.2:
                raise Refused(f"p must be on the opponents' side of the net (at least 0.2 m), within {LAUNCH_BOX}")
            if np.linalg.norm(v) > LAUNCH_SPEED:
                raise Refused(f"the launch speed is at most {LAUNCH_SPEED} m/s")
        else:
            sv = body["serve"] if body["serve"] is not None else {}
            if not isinstance(sv, dict) or set(sv) - {"depth", "apex", "seed"}:
                raise Refused("serve is {depth?: [lo, hi], apex?: [lo, hi], seed?: n}")
            import b9
            rng = {}
            for k, full in (("depth", b9.DEPTH), ("apex", b9.APEX)):
                r = numbers(sv.get(k, list(full)), k)
                if len(r) != 2 or not full[0] - 1e-9 <= r[0] <= r[1] <= full[1] + 1e-9:
                    raise Refused(f"{k} is [lo, hi] within {[round(x, 3) for x in full]}")
                rng[k] = r
            n = sv.get("seed", 0)
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                raise Refused("seed is a non-negative integer")
            g = np.random.default_rng([match.cfg.seed, match.launches, n])
            got = public_service(g, match.W.wind, rng["depth"], rng["apex"])
            if got is None:
                raise Refused("no legal service of that depth and apex in this world (try wider ranges)")
            p, v = got
            if mine < 0:                                     # b9's services go from x < 0 into x > 0
                p, v = p * [-1, 1, 1], v * [-1, 1, 1]
        if match.over:
            raise Refused("the practice world is over")
        if match.waiting:
            match.resume()
        match.launch(p, v)
        return {"ok": True, "launched": match.launches}

    def practice_scene(self, match, seat, scene):
        """/new scene: {"robots": {"1": [x, y, yaw], "2": [...]}}: your robots placed standing there (on your half, at
        least 0.3 m off the net, within 3 m of the middle line) before play; the next rally places them as a match
        does."""
        if not scene:
            return
        if set(scene) - {"robots"} or not isinstance(scene.get("robots"), dict):
            raise Refused('scene is {"robots": {"1": [x, y, yaw], ...}}')
        mine, h = match.robots_of("A"), match.half[match.order[0]]
        for e, xyz in scene["robots"].items():
            if e not in match.entities("A"):
                raise Refused(f"no robot {e!r} of yours")
            x, y, yaw = numbers(xyz, f"robot {e}")
            if x * h < 0.3 or abs(x) > 7.0 or abs(y) > 3.0:
                raise Refused("a robot stands on your half, at least 0.3 m off the net, |x| <= 7, |y| <= 3")
            match.W.place(mine[int(e) - 1], x, y, yaw, SERVER_ARMS if mine[int(e) - 1] == match.server else None)
        mujoco.mj_forward(match.W.model, match.W.data)


LAUNCH_BOX = ((-7.0, -4.0, 0.1), (7.0, 4.0, 5.0))           # m: where the practice launcher may put a ball
LAUNCH_SPEED = 20.0                                          # m/s


def public_service(g, wind, depth, apex):
    """A legal service from the half x < 0 (b9.py's public distribution, in this wind): (p, v), or None."""
    import b9
    import court
    from tactics import Flight
    fl = Flight(S["ball"] | {"air_density_kg_m3": S["air_density_kg_m3"]}, np.asarray(wind, float)[:2])
    for _ in range(200):
        p0 = np.array([-(court.HALF_L + g.uniform(*b9.CONTACT[0])), g.uniform(-b9.CONTACT[1], b9.CONTACT[1]),
                       g.uniform(*b9.CONTACT[2])])
        d, a = g.uniform(*depth), g.uniform(*apex)
        target = np.array([d, g.uniform(-court.HALF_W + 0.1, court.HALF_W - 0.1), fl.r])
        v0 = fl.launch(p0, target, a)
        if v0 is not None and b9.legal(fl, p0, v0):
            return p0, np.asarray(v0, float)
    return None


SPORT = VolleySport()


# ------------------------------------------------------------------------------------------------ the skill in the loop
_INLOOP: dict = {"hitter": {}}                    # the layer (once per process) and each seat's last hitting robot


def rally_live(m) -> bool:
    """From the server's toss until the rally is decided: then a robot's arms move only through the player's hit."""
    return not (m.waiting or m.over) and m.rally is not None and bool(m.rally.tossed)


def raw_allowed(seat, m, cmd) -> bool:
    """The player's own commands besides the free ones (walk, toss): any while no rally is live, else walking only
    (a walk_plan without arm rows)."""
    return not rally_live(m) or (cmd.get("type") == "walk_plan" and "q" not in cmd)


def skill_state(seat, m, cmd=None) -> dict:
    """What an in-loop call gets as state, as in the competition test: the robot's observed state and t. hit(): the
    called robot's (its entity); step(): the robot of the seat's last hit."""
    if cmd is not None and cmd.get("entity") is not None:
        _INLOOP["hitter"][seat] = str(cmd["entity"])
    e = _INLOOP["hitter"].get(seat, "1")
    obs = m.observe(seat)
    return obs["robots"][e] | {"t": obs["time_s"], "entity": e}


class InLoopPlanLayer(PlanLayer):
    """The low level under the skill in the loop: a command of the skill's (its parse gets no context) that names no
    robot goes to the robot of the seat's last hit, the one step() was given. The player's own acts name their robot
    (the schema requires it before this parse)."""

    def parse(self, seat, body, match, ctx):
        if not ctx and isinstance(body, dict) and "entity" not in body:
            body = {**body, "entity": _INLOOP["hitter"].get(seat, "1")}
        return super().parse(seat, body, match, ctx)


def inloop_skill_spec() -> dict:
    """What every in-loop call of the player's hit receives as spec: the low level's seat spec of the single format,
    as the post-match evaluator's (lowlevel/evaluator.skill_spec)."""
    if "spec" not in _INLOOP:
        from core import local
        from core.sport import MatchConfig
        cfg = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A",
                          action_level="low", level=1)
        _INLOOP["spec"] = local.seat_spec(SPORT, cfg, "A", plugin=os.path.join(HERE, "plugin.py"))
    return _INLOOP["spec"]


def inloop_layer():
    """The low level with hit lowered by the player's own /app/output/skill/hit.py (skilleval/inloop.py, sport.toml
    [modes.low.inloop]) when the environment names a seat's skill (RCB_SKILL_INLOOP_<seat>), else None. One layer
    per process; while it is built (it takes the spec) the low level is the plain one."""
    if "layer" not in _INLOOP:
        from skilleval.inloop import layer_from_env
        _INLOOP["layer"] = None
        _INLOOP["layer"] = layer_from_env(InLoopPlanLayer(), {"hit": HIT}, DECL, spec=inloop_skill_spec, control_dt=DT,
                                          raw_allowed=raw_allowed, state_of=skill_state)
    return _INLOOP["layer"]
