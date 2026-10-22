"""The match: the world (world.py), the umpire (referee.py) and the innings (innings.py), stage by stage.

A pitch: READY (the robots placed: the batter in the box with its bat, the pitcher on the rubber with a new ball, the
fielders at their side's stations; the pitch clock running) -> the pitch and its play (referee.Play) -> DEAD (DEAD_S
for the result) -> the next pitch, or (3 outs or the run limit) a review between half-innings, the sides changing
roles. Robot 0 bats (the batting side's), robots 1-4 field (the fielding side's: pitcher, fielder1-3, their entities).
The fielding side sets its fielders' stations (align): from the next pitch on every fielder is placed there (D8), the
default stations otherwise. Fallen robots are stood up GETUP_S later where they are (world.py).
Under open robot control (a low-level match, sport.toml [modes.low] official = "open") the robots a player's side
commands at a pitch are on the library's OpenArbiter (set at each placement: the batting side's robot 0 and the
fielding side's 1-4 change hands every half-inning), the scripted team's on the plain arbiter; whether the players
used the walking policy is recorded per side and role (final.json walker_usage, not scored).
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

from bodies.control.arbiter import Arbiter
from bodies.control.opencontrol import walker_usage

import field as F
import robots as R
from core.rng import stream
from core.spec import load
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, sha_json
from innings import ON_BASE, Innings
from referee import Play
from world import DT, World

DEAD_S = 1.0                                    # s: a pitch's result shown before the next
ROLES = {R.BATTER: "batter", R.PITCHER: "pitcher", 2: "fielder1", 3: "fielder2", 4: "fielder3"}
ROBOT = {v: k for k, v in ROLES.items()}
BATTING, FIELDING = ("batter",), ("pitcher", "fielder1", "fielder2", "fielder3")
DECL = load(os.path.dirname(os.path.abspath(__file__)))
BROADCAST = {"name": "broadcast", **{k: v for k, v in DECL["broadcast"]["camera"].items() if k != "name"}}
LOW = DECL["modes"]["low"]
OPEN = LOW.get("official", "skill") == "open"   # the low level is open robot control (the user's decision, 2026-10-18)
OPEN_WALKER = LOW.get("walker") if OPEN else None   # its players' robots' walker ([modes.low] walker)
CENTREFIELD = {"name": "centrefield", "pos": [9.0, -1.3, 3.0], "lookat": [0.2, 0.3, 0.6], "fovy_deg": 24.0,
               "width": 640, "height": 360}       # the pitch from behind the pitcher (a G1 has no neck: the batter's
                                                  # head camera faces the plate, not the pitcher)
HEAD = {"fovy_deg": 80.0, "width": 320, "height": 240}
HEAD_POS, HEAD_DOWN = (0.08, 0.0, 0.42), 0.3     # the head camera from (x, y, z) by the trunk's heading, looking down
WAIST_YAW = R.JOINTS.index("waist_yaw_joint")


def head_camera(st, name):
    """A level head camera HEAD_POS from the robot's (x, y, z), turned by the trunk's heading (yaw plus the waist's
    yaw joint: as in every G1 sport), looking along it and down HEAD_DOWN per metre."""
    h = st["yaw"] + st["joints"][WAIST_YAW]
    c, s = math.cos(h), math.sin(h)
    pos = [st["x"] + HEAD_POS[0] * c - HEAD_POS[1] * s, st["y"] + HEAD_POS[0] * s + HEAD_POS[1] * c,
           st["z"] + HEAD_POS[2]]
    return {"name": name, "pos": pos, "lookat": [pos[0] + c, pos[1] + s, pos[2] - HEAD_DOWN], **HEAD}


def facing_home(x, y) -> float:
    return math.atan2(-y, F.PLATE_FRONT / 2 - x)


class Baseball(MatchBase):
    dt = DT

    def __init__(self, cfg):
        self.cfg, self.k = cfg, 0
        sides = cfg.side_list()
        self.single = len(sides) == 1
        self.sides = sides if not self.single else [sides[0], "opponent"]
        first = cfg.first if cfg.first in self.sides else self.sides[0]
        self.name = {"A": self.sides[0], "B": self.sides[1]}             # innings' sides -> the match's
        self.inn = Innings("A" if first == self.sides[0] else "B", lot="AB"[int(stream(cfg, "lot").integers(2))])
        self.open = cfg.action_level == "low" and OPEN       # open robot control: the players' robots
        self.seat_sides = set(sides)                         # the sides a seat plays (single: not the scripted team)
        self.W = World(open_walker=OPEN_WALKER)
        self.commander: list = [None] * R.N                  # open control: (side, role) commanding each robot now
        self.usage: dict = {}                                # (side, role) -> its robots' owner log (walker_usage)
        self.scatter = {s: stream(cfg, f"scatter/{s}") for s in self.sides}   # rule 11: one stream per side
        self.stations = {s: [list(x) for x in F.default_stations()] for s in self.sides}
        self.stage, self.play, self.dead_until = "ready", None, None
        self.n_unit, self.review, self.half_over, self.log = 0, False, False, []
        self.scripted = None
        if self.single:
            import scripted
            self.scripted = scripted.Team(self, self.sides[1], int(cfg.level or 1))
        self.reset()

    # ------------------------------------------------------------------ sides and robots
    def batting(self) -> str:
        return self.name[self.inn.batting()]

    def fielding(self) -> str:
        return self.name[self.inn.fielding()]

    def side_of_seat(self, seat) -> str:
        return self.cfg.side_of(seat) if hasattr(self.cfg, "side_of") else seat

    def entities(self, seat):
        return BATTING if self.side_of_seat(seat) == self.batting() else FIELDING

    def robot(self, seat, entity) -> int:
        if entity not in self.entities(seat):
            raise KeyError(entity)
        return ROBOT[entity]

    def roles_of(self, side) -> tuple:
        return BATTING if side == self.batting() else FIELDING

    # ------------------------------------------------------------------ placing (frozen time)
    def reset(self):
        """The next pitch: the robots placed (module docstring), standing ready in frozen time (World.stand_ready)."""
        W = self.W
        self.hand_over()
        W.place(R.BATTER, *F.BATTER_SPOT)
        W.place(R.PITCHER, *F.MOUND)
        for (x, y), i in zip(self.stations[self.fielding()], R.FIELDERS):
            W.place(i, x, y, facing_home(x, y))
        W.settle()
        W.hands.give(R.PITCHER, "hand")
        W.pending_release.clear()
        W.stand_ready()
        self.stage, self.play, self.dead_until, self.drop_at = "ready", Play(self.k, DT), None, None
        W.reacher.jobs.clear()
        self.n_unit += 1

    def hand_over(self):
        """Open control, before a pitch's placing: each robot's owner log since the last pitch to the side and role
        that commanded it; the robots a player's side commands now under open control, the others not."""
        for i in range(R.N):
            log = self.W.team.take_log(i)
            if self.commander[i] is not None:
                self.usage.setdefault(self.commander[i], []).extend(log)
            side = self.batting() if i == R.BATTER else self.fielding()
            self.commander[i] = (side, ROLES[i]) if self.open and side in self.seat_sides else None
            self.W.set_open(i, self.commander[i] is not None)

    def walker_usage(self) -> dict:
        """Open robot control (S3, recorded only, not scored): per side and role, whether the player used the walking
        policy for that robot's legs (bodies/control/opencontrol.py walker_usage over the control steps it commanded
        it: steps, the legs' steps per owner, walker_share, used, switches)."""
        logs = {k: list(v) for k, v in self.usage.items()}
        for i, who in enumerate(self.commander):
            if who is not None:
                logs.setdefault(who, []).extend(self.W.team.peek_log(i))
        out: dict = {}
        for side in [s for s in self.sides if s in self.seat_sides]:
            for role in ROLES.values():
                if (side, role) in logs:
                    log = SimpleNamespace(owner_log=logs[(side, role)])
                    log.switches = lambda log=log: Arbiter.switches(log)
                    out.setdefault(side, {})[role] = walker_usage(log)
        return out

    def align(self, side, stations) -> str | None:
        """The fielding side's stations for its fielders from the next pitch on (each where a fielder may stand at
        the pitch: field.station_problem, D11)."""
        if side != self.fielding():
            return "only the fielding side aligns its fielders"
        for x, y in stations:
            why = F.station_problem(x, y)
            if why:
                return f"a station must be {why}: ({x}, {y})"
        self.stations[side] = [[float(x), float(y)] for x, y in stations]
        return None

    # ------------------------------------------------------------------ one control step
    def step(self):
        if self.scripted is not None:
            self.scripted.act()
        if self.drop_at is not None and self.drop_at <= self.k:          # the batter's hands let the bat go
            self.drop_at = None
            if self.W.bat_held():
                self.W.drop_bat()
        events = self.W.step()
        if self.stage in ("ready", "pitch", "play"):
            self.play.step(self.k, self.W, events)
            if self.play.released is not None and self.stage == "ready":
                self.stage = "pitch"
            if self.play.state != "pitch" and self.stage == "pitch":
                self.stage = "play"
            if self.play.decision is not None:
                self.decide(self.play.decision)
        elif self.stage == "dead" and self.k >= self.dead_until:
            if self.inn.over:
                self.stage = "over"
            elif self.half_over:
                self.review = True
            else:
                self.reset()
        self.k += 1
        return events

    def decide(self, decision):
        kind, what = decision
        half, batter, fielder = (self.inn.inning, self.inn.top), self.batting(), self.fielding()
        result = self.inn.pitch(what) if kind == "call" else self.inn.ball_in_play(what)
        self.log.append({"k": self.k, "inning": half[0], "top": half[1], "batting": batter,
                         "call": what if kind == "call" else None, "reached": what if kind == "play" else None,
                         "result": result})
        self.half_over = (self.inn.inning, self.inn.top) != half
        self.stage, self.dead_until = "dead", self.k + round(DEAD_S / DT)
        if result and self.scripted is not None and self.scripted.side == fielder:
            self.scripted.learned(result in ON_BASE)          # the plate appearance's end: level 3's memory

    def resume(self):
        """After the review between half-innings: the sides changed roles; the next pitch."""
        self.review = False
        self.reset()

    # ------------------------------------------------------------------ the core's hooks
    def phase(self):
        if self.stage == "over":
            return Phase(FINISHED, reason="match_over")
        if self.review:
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats), reason="half_inning")
        return Phase(PLAYING)

    def unit(self):
        return self.n_unit

    def scores(self):
        return {self.name[s]: n for s, n in self.inn.runs.items()}

    def tiebreaks(self):
        return [("runs", lambda m: m.name.get(m.inn.leader())),
                ("hits", lambda m: m.name.get(m.inn.hits_leader())),
                ("lot", lambda m: m.name[m.inn.lot])]

    def state_digest(self):
        d = self.W.data
        return sha_json({"k": self.k, "inn": self.inn.state(), "stage": self.stage, "unit": self.n_unit,
                         "q": [round(float(x), 6) for x in d.qpos], "v": [round(float(x), 6) for x in d.qvel],
                         "control": self.W.team.memory(), "hands": self.W.hands.memory(),
                         "reach": self.W.reacher.memory(), "stations": self.stations, "drop_at": self.drop_at,
                         "log": self.log})

    # ------------------------------------------------------------------ observation
    def game(self, side) -> dict:
        """The referee's information as `side` sees it."""
        g = self.inn.state()
        who = lambda s: None if s is None else ("you" if self.name[s] == side else "opponent")    # noqa: E731
        clock = None
        if self.stage == "ready" and self.play is not None:
            clock = round(max(0.0, 15.0 - (self.k - self.play.k0) * DT), 2)
        return {"inning": g["inning"], "half": "top" if g["top"] else "bottom", "batting": who(g["batting"]),
                "outs": g["outs"], "balls": g["balls"], "strikes": g["strikes"], "bases": g["bases"],
                "runs": {"you": g["runs"][self.inv(side)], "opponent": g["runs"][self.inv(self.other(side))]},
                "hits": {"you": g["hits"][self.inv(side)], "opponent": g["hits"][self.inv(self.other(side))]},
                "stage": self.stage, "pitch_clock_s": clock, "last": self.log[-1] if self.log else None}

    def inv(self, side) -> str:
        return "A" if self.name["A"] == side else "B"

    def other(self, side) -> str:
        return self.sides[1] if side == self.sides[0] else self.sides[0]

    def observe(self, seat, query=None):
        side = self.side_of_seat(seat)
        roles = self.roles_of(side)
        out = {"game": self.game(side), "robots": {r: self.W.robot_state(ROBOT[r]) for r in roles}}
        if side == self.fielding():
            out["stations"] = self.stations[side]
        return out

    def cameras(self, seat, query=None):
        """Each own robot's head camera, the broadcast camera and the centre-field camera."""
        return [head_camera(self.W.team.state(ROBOT[r]), r) for r in self.roles_of(self.side_of_seat(seat))] + \
            [BROADCAST, CENTREFIELD]

    def render_state(self):
        return {"qpos": [float(x) for x in self.W.data.qpos]}

    def final_fields(self):
        return {"runs": self.scores(), "innings": self.inn.state(), "log": self.log,
                **({"level": int(self.cfg.level or 1)} if self.single else {}),
                "self_collision": {ROLES[i]: self.W.team.self_collisions(i) for i in range(R.N)},
                **({"walker_usage": self.walker_usage()} if self.open else {})}

    # ------------------------------------------------------------------ actions
    def schema(self, seat):
        import lowcmd
        return lowcmd.schema(self.entities(seat), self.open)

    def apply(self, seat, cmd):
        return self.do(self.side_of_seat(seat), cmd)

    def do(self, side, cmd):
        """Side's low-level command now (a seat's, or the scripted team's: not logged, part of the world)."""
        if cmd["type"] == "noop":
            return {}
        if cmd["type"] == "batch":
            infos = [self.do(side, c) for c in cmd["cmds"]]
            bad = [i["rejected"] for i in infos if "rejected" in i]
            return {"rejected": "; ".join(bad)} if bad else {}
        if cmd["type"] == "align":
            why = self.align(side, cmd["stations"])
            return {"rejected": why} if why else {}
        if cmd["entity"] not in self.roles_of(side):
            return {"rejected": f"{cmd['entity']} is not your robot now"}
        i = ROBOT[cmd["entity"]]
        if self.W.fallen(i):
            return {"rejected": "the robot is down (stood up 3 s after its fall)"}
        if cmd["type"] == "drop_bat":
            why = None if i == R.BATTER and self.W.bat_held() else "the batter holds no bat"
            if why is None:
                self.drop_at = max(self.k, cmd.get("k0") or self.k)
        else:
            why = self.W.command(i, cmd, self.k, lambda: tuple(self.scatter[side].normal(size=2).tolist()))
        return {"rejected": why} if why else {"effect_step": cmd.get("k0", self.k)}
