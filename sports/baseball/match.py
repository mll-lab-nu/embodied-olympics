"""The match: the world (world.py), the umpire (referee.py: physics -> events) and the rules engine (rules.py: events ->
decisions), stage by stage. Five a side (sport.toml D2): the fielding side commands its five defence robots (pitcher,
catcher, first, short, centre), the batting side its lineup b1-b5 by name, each on the field (an offence slot of the
world, robots.OFFENCE) while it bats or is on base; out, scored or not up it is parked off the field.

A pitch: READY (the robots placed, deviation D8: the runners on the bases the rules give them, the batter in the box
with the bat, the pitcher on the rubber with a new ball, the catcher in its box, the fielders at their side's
stations; the pitch timer running) -> the pitch and its play (referee.Umpire reports every event to the rules engine,
whose decisions park the robots that are out or scored and drop the bat of a batter who runs) -> time (the umpire's,
or a dead ball shown DEAD_S) -> the next pitch, or (the half over) a review between half-innings, the sides changing
roles. A half-inning also ends after its 32nd pitch (rules.py D15) or at its time limit (HALF_S of the match's time from
its first pitch's placing, the last result's display included: rules.py D13, sport.toml [termination] max_unit_sim_s).
A robot over the power cap commits a foul (referee.Umpire._power, rules.py D16). The fielding side sets its fielders' stations (align): from the next pitch on its first, short and centre
are placed there (D8, D11), the default stations otherwise. Fallen robots are stood up GETUP_S later where they are,
their motors damped meanwhile (world.py, D15: every robot's, or with sport.toml [falls] damping "opponents" the
official opponent's only: set at each placing).
Under open robot control (a low-level match, sport.toml [modes.low] official = "open") the robots a player's side
commands at a pitch are on the library's OpenArbiter (set at each placing: the player's gains within the caps,
feed-forward torques, FALCON on the legs); the official opponent's (format match: scripted.make, levels 1-2 the peers
on the same OpenArbiter, 3 the top level on the plain arbiter) with the platform's runner on the legs
(scripted.runner_legs: one for every level; a level's speed is its program's), every other robot on the plain arbiter with FALCON; whether the
players used the walking policy is recorded per side and robot (final.json walker_usage, not scored).
"""
from __future__ import annotations

import json
import math
import os
from operator import itemgetter

import numpy as np

from bodies.control.arbiter import OWNERS

import field as F
import robots as R
import rules
import simplify
from core import parity
from core.rng import stream
from core.spec import load
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, sha_json
from g1team import motion_end
from referee import PITCH_CLOCK, PITCH_CLOCK_ON, Umpire
from world import DT, FALL_DAMPING, World

DEAD_S = 1.0                                    # s: a dead ball's result shown before the next pitch
FIELDING = ("pitcher", "catcher", "first", "short", "centre")   # the fielding side's entities (robots.POSITIONS)
POS_ROBOT = {v: k for k, v in R.POSITIONS.items()}
LINEUP = tuple(f"b{j + 1}" for j in range(rules.LINEUP))    # the batting order's names (rules' lineup ids 0-4)
DECL = load(os.path.dirname(os.path.abspath(__file__)))
BROADCAST = {"name": "broadcast", **{k: v for k, v in DECL["broadcast"]["camera"].items() if k != "name"}}
LOW = DECL["modes"]["low"]
OPEN = LOW.get("official", "skill") == "open"   # the low level is open robot control (the user's decision, 2026-10-18)
assert LOW.get("walker") == "none", "[modes.low] walker: none (the players are given no walking policy: g1team.OwnLegs)"
HALF_S = float(DECL["termination"]["max_unit_sim_s"])   # s: a half-inning's time limit, its last result shown (D13)
CENTREFIELD = {"name": "centrefield", "pos": [F.MOUND[0] + 4.75, -1.3, 3.2], "lookat": [0.2, 0.3, 0.6],
               "fovy_deg": 20.0, "width": 640, "height": 360}   # the pitch from behind the pitcher: the broadcast's
                                                                # second camera (the user's decision of 2026-10-30)
BROADCAST_SCALE = float(((DECL.get("observation") or {}).get("camera_lod") or {}).get("broadcast_scale", 1))
PLAYER_FIXED = [dict(c, up=[0.0, 0.0, 1.0]) if BROADCAST_SCALE == 1 else dict(   # the broadcast's two cameras in the
    c, up=[0.0, 0.0, 1.0], width=round(c["width"] * BROADCAST_SCALE), height=round(c["height"] * BROADCAST_SCALE))
    for c in (BROADCAST, CENTREFIELD)]          # players' images and /spec, their full pose (pos, lookat, up: core 0.5.15
                                                # gives a fixed camera's pose in /spec only when all three are there)
                                                # (sport.toml [observation.camera_lod] broadcast_scale, baseball's own:
                                                # the same pose and field of view, fewer pixels; the spectators' video and
                                                # the peer levels' sight (scripted.Sight) keep BROADCAST and CENTREFIELD)
HEAD = {"fovy_deg": R.D435I_FOVY, "width": 320, "height": 180}  # the real G1's head camera: the D435i's colour camera
                                                                # (69.4 x 42.5 deg, Intel's D435 brief) in its 320 x 180
                                                                # mode (16:9, the same field of view; 424 x 240 up to
                                                                # 2026-11-02: x1, task 31, the user's decision)
D435I_POS = R.D435I_POS                         # m: the D435i on torso_link (Unitree g1_29dof.urdf d435_joint), mounted
                                                # level (the real one looks 47.6 deg down: the pitch and the fly balls
                                                # out of sight; the user's decision of 2026-10-29)
WAIST_YAW = R.JOINTS.index("waist_yaw_joint")
LAST = 8                                        # the latest decisions in the observation


def head_camera(pos, T, name):
    """The real G1's head camera on a trunk (torso_link) at pos with orientation T: the D435i at D435I_POS, level on
    it, so it turns with the waist and leans with the trunk (T = the pelvis's orientation x the waist's yaw, roll and
    pitch joints)."""
    p = np.asarray(pos, float) + T @ D435I_POS
    return {"name": name, "pos": p.tolist(), "lookat": (p + T[:, 0]).tolist(), "up": T[:, 2].tolist(), **HEAD,
            "mount": HEAD_MOUNT}


HEAD_MOUNT = {"body": "torso_link", "position_m": [round(float(x), 5) for x in D435I_POS],   # core
              "convention": "on the trunk (torso_link), level: looks along the trunk's +x, image up = its +z; it "  # 0.5.15:
                            "turns with the waist's yaw and leans with the trunk"}  # /spec gives a moving camera's mount only


def _letter(cfg, key: str) -> str | None:
    v = (cfg.params or {}).get(key)
    if v in (None, ""):
        return None
    v = str(v).strip().upper()
    if v not in rules.SIDES:
        raise ValueError(f"{key} must be A or B, not {v!r}")
    return v


def seat_side(cfg) -> str:
    """Format match (SEATVAR 11-11): the rules' side the seat plays, run parameter `seat_side` (RO_PARAMS
    {"seat_side": "A" | "B"}): A (the default: as before) or B (as seat B of the duel); the official opponent plays the
    other. Both sides play the same field, robots and cameras in turn, so the side changes only the rules' letter (the
    final decision's text, final.json game); the lot stays keyed by role (Baseball.__init__)."""
    return _letter(cfg, "seat_side") or "A"


def match_first(cfg) -> str | None:
    """Format match (SEATVAR 11-11): the rules' side that bats first (the top of every inning, the visitors), run
    parameter `first` (RO_PARAMS {"first": "A" | "B"}: the duel's meaning of [formats.duel] first; every published duel
    and Checkpoint Evaluation match had A); none: the fixture's first (cfg.first, the seat "A" in format match: as
    before). The seat's /spec `first` still names cfg.first."""
    return _letter(cfg, "first")


def facing_home(x, y) -> float:
    return math.atan2(-y, F.PLATE_FRONT / 2 - x)


def facing_next(b: int) -> float:
    """A runner on base b faces the next base (third: home)."""
    (x0, y0), (x1, y1) = F.base_xy(b), F.base_xy(b + 1)
    return math.atan2(y1 - y0, x1 - x0)


def compact(events: list) -> list:
    """A control step's events for the record (the episode's event rows): a ball's touch of the same thing once per
    step (rolling, it touches the ground every physics step); every other event as it is."""
    seen, out = set(), []
    for e in events:
        if e["ev"] == "touch":
            if e["what"] in seen:
                continue
            seen.add(e["what"])
        out.append(e)
    return out


class LegsUsage:
    """bodies/control/opencontrol.py walker_usage of owner logs given as parts ((a list, its first row) each, joined),
    each part counted on from the rows counted before (the lists only grow): final.json is rewritten every second
    under the world's lock, and the whole match's control steps counted again took 0.14 s of it by a duel's end."""

    WALK, HANDOVER = OWNERS.index("walk"), OWNERS.index("handover")

    def __init__(self):
        self.done: dict = {}            # (id of the list, first row) -> [the list, rows counted, counts per owner,
                                        # first and last owner (handover as walk), switches within]

    def part(self, rows: list, a: int) -> list:
        key = (id(rows), a)
        c = self.done.get(key)
        if c is None or c[0] is not rows or len(rows) < c[1]:
            c = self.done[key] = [rows, a, np.zeros(len(OWNERS), np.int64), None, None, 0]
        if len(rows) > c[1]:
            codes = np.fromiter(map(itemgetter(0), rows[c[1]:]), np.int64)
            seq = np.where(codes == self.HANDOVER, self.WALK, codes)
            c[2] += np.bincount(codes, minlength=len(OWNERS))
            c[5] += int(np.count_nonzero(seq[1:] != seq[:-1])) + int(c[4] is not None and c[4] != seq[0])
            c[3] = int(seq[0]) if c[3] is None else c[3]
            c[4], c[1] = int(seq[-1]), len(rows)
        return c

    def __call__(self, logs: list) -> list:
        """walker_usage of each log (its parts); the parts not asked for again are dropped."""
        old, self.done, out = self.done, {}, []
        for parts in logs:
            n, counts, switches, last = 0, np.zeros(len(OWNERS), np.int64), 0, None
            for rows, a in parts:
                key = (id(rows), a)
                if key in old:
                    self.done[key] = old[key]
                c = self.part(rows, a)
                if c[1] > a:
                    n, counts = n + c[1] - a, counts + c[2]
                    switches, last = switches + c[5] + int(last is not None and last != c[3]), c[4]
            by = {o: int(counts[j]) for j, o in enumerate(OWNERS)}
            w = by["walk"] + by["handover"]
            out.append(dict(steps=n, legs_steps=by, walker_steps=w, agent_steps=by["plan"],
                            walker_share=round(w / n, 6) if n else 0.0, used=by["walk"] > 0, switches=switches))
        return out


class Baseball(MatchBase):
    dt = DT
    MIRROR = False                                  # scripted.Mirror: the platform seat's copy of the match in its own
                                                    # program (no official opponent of its own)

    def __init__(self, cfg):
        self.cfg, self.k = cfg, 0
        sides = cfg.side_list()
        self.single = len(sides) == 1
        self.sides = sides if not self.single else [sides[0], "opponent"]
        first = cfg.first if cfg.first in self.sides else self.sides[0]
        self.name = {"A": self.sides[0], "B": self.sides[1]}             # the rules' sides -> the match's
        lot = None
        if self.single:                                      # SEATVAR (11-11): format match, RO_PARAMS seat_side / first
            if seat_side(cfg) == "B":                        # the seat plays the rules' side B, the opponent side A; the
                self.name = {"A": self.sides[1], "B": self.sides[0]}   # lot keyed by role: on this seed it favours
                lot = rules.OTHER[rules.draw_lot(cfg.seed)]            # the same team as in rc4
            fl = match_first(cfg)
            if fl is not None:                               # the rules' side that bats first (the duel's meaning)
                first = self.name[fl]
        # (two-sided worlds, e.g. the practice world that copies the task's params, ignore seat_side and first)
        self.game = rules.Game(first="A" if first == self.name["A"] else "B", seed=cfg.seed, lot=lot)
        self.open = cfg.action_level == "low" and OPEN       # open robot control: the players' robots
        self.seat_sides = set(sides)                         # the sides a seat plays (single: not the scripted team)
        self.W = World()
        self.W.team.sense_seed = int(cfg.seed or 0)       # the joint sensing's seed: the match's (bodies/README.md §3.1)
        self.slots: dict = {}                                # the batting side's lineup id -> its offence slot
        self.commander: list = [None] * R.N                  # open control: (side, entity) commanding each robot
        self.usage: dict = {}                                # (side, entity) -> its robots' owner log (walker_usage)
        self.legs = LegsUsage()                              # walker_usage's counts so far
        self.scatter = {s: stream(cfg, f"scatter/{s}") for s in self.sides}   # rule 11: one stream per side (D9:
                                                             # one draw per release, its timing scatter)
        self.stations = {s: [list(x) for x in F.default_stations()] for s in self.sides}
        self.stage, self.ump, self.dead_until, self.drop_at = "ready", None, None, None
        self.n_unit, self.review, self.half_over = 0, False, False
        self.half_k0 = 0                                     # the control step the half-inning's first pitch began
        self.clock_k0 = None                                 # a slipped ball's pitch timer, kept by the next placing
        self.power: dict = {}                                # (side, entity) -> [peak W, max 1 s mean W] (meter)
        self.pitches: list = []                              # one record per pitch (the umpire's info)
        self.errors: list = []                               # events the rules engine refused (none expected)
        self.scripted = None                                 # the official opponent (format match)
        self.extra: list = []                                # screening only (screen/opponents.py): a platform team
                                                             # playing seat A's side (the top level against a level)
        self.platform_legs: dict = {}                        # side -> the platform's legs for its robots (a tool's
                                                             # world: b9.py), besides the scripted team's (legs_for)
        # core 0.5.6 (core/platform_seat.py; UPDATE v0.1 1.4): with MatchConfig.platform_seat the official opponent
        # plays as a player seat: its program (scripted.Program: the same team, levels 1-2 the peers, 3 the top level) runs
        # in a process of its own on the seat's CPUs; the world gives it each step's observation (platform_observe:
        # scripted.Feed, the seat's latencies) and applies its commands as they are received, like a seat's acts
        # (apply: platform_apply); step() decides nothing for it. Without it (old episodes, tools) the team plays inside
        # the world (scripted.make, step)
        self._mut = 0                                        # bumped by every change of the match between steps
        self._obs_cache = {} if cfg.slowdown is not None else None   # observe's (real-time worlds; speed-up item 7)
        self.seat_mode = self.single and bool(getattr(cfg, "platform_seat", None))
        self.feed = None                                     # scripted.Feed: its observations (seat mode)
        self.pnote: dict = {}                                # its program's record (its "note" commands: final.json)
        self.prefused: dict = {}                             # its commands refused as they took effect (why -> n)
        if self.single:                                      # the official opponent: levels 1-2 peers, 3 the top level
            import scripted
            if self.seat_mode or self.MIRROR:
                self.platform_legs[self.sides[1]] = scripted.runner_legs()   # every level's runner
                if not self.MIRROR:
                    self.feed = scripted.Feed(self, self.sides[1], int(cfg.level or 1))
            else:
                self.scripted = scripted.make(self, self.sides[1], int(cfg.level or 1))
        self.reset()

    # ------------------------------------------------------------------ sides and robots
    def batting(self) -> str:
        return self.name[self.game.batting()]

    def fielding(self) -> str:
        return self.name[self.game.fielding()]

    def side_of_seat(self, seat) -> str:
        return self.cfg.side_of(seat) if hasattr(self.cfg, "side_of") else seat

    def entities(self, seat):
        return self.roles_of(self.side_of_seat(seat))

    def roles_of(self, side) -> tuple:
        return LINEUP if side == self.batting() else FIELDING

    def robot_of(self, side, entity) -> int | None:
        """The robot `entity` of `side` is now (None: a lineup member not on the field); KeyError if not its."""
        if entity not in self.roles_of(side):
            raise KeyError(entity)
        if entity in POS_ROBOT:
            return POS_ROBOT[entity]
        return self.slots.get(LINEUP.index(entity))

    def robot(self, seat, entity) -> int:
        i = self.robot_of(self.side_of_seat(seat), entity)
        if i is None:
            raise KeyError(entity)
        return i

    def on_field(self, side) -> dict:
        """Side's robots on the field now: entity -> robot."""
        if side == self.fielding():
            return {e: POS_ROBOT[e] for e in FIELDING}
        return {LINEUP[rid]: s for rid, s in sorted(self.slots.items())}

    def batter_slot(self) -> int | None:
        """The offence slot of the batter at the plate (None between plate appearances)."""
        b = self.game.batter
        return None if b is None else self.slots.get(b)

    def entity_of(self, i: int) -> str | None:
        if i in R.POSITIONS:
            return R.POSITIONS[i]
        rid = next((r for r, s in self.slots.items() if s == i), None)
        return None if rid is None else LINEUP[rid]

    # ------------------------------------------------------------------ the rules engine
    def report(self, t: float, event: str, *args, **kw) -> list:
        """An umpire's event to the rules engine; its decisions acted on (park, the bat) and kept in its log."""
        try:
            out = getattr(self.game, event)(t, *args, **kw)
        except (ValueError, RuntimeError) as e:
            self.errors.append({"t": t, "event": event, "args": [str(a) for a in args], "error": str(e)})
            return []
        for d in out:
            self._act(d)
        return out

    def _act(self, d: dict):
        kind = d["kind"]
        if kind in ("out", "run", "run_void") and isinstance(d["who"], int):
            s = self.slots.pop(d["who"], None)
            if s is not None:
                self.W.park(s)
        elif kind == "batter_runner":
            s = self.slots.get(d["who"])
            if s is not None and self.W.bat_held(s):   # the batter-runner drops its bat (a bat boy takes it away),
                end = motion_end(self.W.team, s)       # once its swing has run its rows: the bat leaves the field at
                                                       # once, and let go within 0.05 s of the contact its momentum
                if end is None:                        # went with it and the batter tipped over on its held legs
                    self.W.drop_bat()                  # (round 10: 2 batter falls, a third strike not caught then)
                else:
                    self.drop_at = end[0]
        elif kind == "half_over":
            self.half_over = True
            for s in list(self.slots.values()):        # the side's robots leave the field
                self.W.park(s)
            self.slots = {}

    # ------------------------------------------------------------------ placing (frozen time)
    def reset(self):
        """The next pitch: the robots placed (module docstring), the held stances settled at once (World.stand_ready:
        no steps, so a pitch's placing never stalls the real-time world)."""
        self._mut += 1
        W, g = self.W, self.game
        self.take_logs()
        want = {rid: b for b, rid in enumerate(g.bases(), 1) if rid is not None}
        batter = g.next_batter()
        want[batter] = 0
        slots = {rid: s for rid, s in self.slots.items() if rid in want}
        free = [s for s in R.OFFENCE if s not in slots.values()]
        for rid in sorted(want):
            if rid not in slots:
                slots[rid] = free.pop(0)
        self.slots = slots
        self.hand_over()
        for s in R.OFFENCE:
            if s not in slots.values():
                W.park(s)
        for rid, s in sorted(slots.items()):
            if rid == batter:
                W.place(s, *F.BATTER_SPOT, bat=True)
            else:
                W.place(s, *F.base_xy(want[rid]), facing_next(want[rid]), bat=False)
        W.place(R.PITCHER, *F.MOUND)
        W.place(R.CATCHER, *F.CATCHER)
        for (x, y), i in zip(self.stations[self.fielding()], R.FIELDERS):
            W.place(i, x, y, facing_home(x, y))
        W.settle()
        W.hands.give(R.PITCHER, "hand")
        W.pending_release.clear()
        W.stand_ready()
        W.reacher.jobs.clear()
        if FALL_DAMPING == "opponents":                     # D15: only the official opponent's robots damped when down
            opp = self.opponent_side()
            W.damp_only = set() if opp is None else set(self.on_field(opp).values())
        k0, self.clock_k0 = (self.k if self.clock_k0 is None else self.clock_k0), None
        self.stage, self.ump, self.dead_until, self.drop_at = "ready", Umpire(self, k0), None, None
        self.pitch_half = {"inning": self.game.inning, "batting": self.batting()}   # the pitch's half (end_pitch)
        self.half_over = False
        for team in self.platform_teams():                  # core 0.4.7: its commands still queued never take effect
            team.link.clear()                               # (none: D + L = 0), as a seat's acts at a unit's end
        self.n_unit += 1

    def take_logs(self):
        """Open control: each robot's owner log since the last pitch to the side and robot that commanded it."""
        for i in range(R.N):
            log = self.W.team.take_log(i)
            if self.commander[i] is not None:
                self.usage.setdefault(self.commander[i], []).extend(log)

    def hand_over(self):
        """Before a pitch's placing, each robot's control (g1team.Players.set_control): the robots a player's side
        commands now at the low level under open control (its five fielders, or its lineup members on the field) and
        a peer level's (scripted.PeerTeam: placed held as the platform's, plain_hold) on the OpenArbiter, the official
        opponent's with the platform's runner on the legs (every level's: scripted.runner_legs), the
        others (the high level's, the parked) on the plain arbiter with FALCON."""
        for i in range(R.N):
            ent = self.entity_of(i)
            side = self.fielding() if i in R.DEFENCE else self.batting()
            self.commander[i] = (side, ent) if self.open and ent is not None and side in self.seat_sides else None
            team = self.platform_team(side)
            peer = team is not None and team.OPEN or (self.seat_mode or self.MIRROR) and side == self.opponent_side()
            if ent is not None:
                self.W.set_control(i, self.commander[i] is not None or peer, self.legs_for(side), plain_hold=peer)

    def legs_for(self, side):
        """The platform's legs for side's robots (g1team.Players.set_control): the scripted team's runner, or None
        (FALCON)."""
        if side in self.platform_legs:
            return self.platform_legs[side]
        team = self.platform_team(side)
        return team.legs if team is not None else None

    def opponent_side(self) -> str | None:
        """The official opponent's side (format match), or None."""
        return self.sides[1] if self.single else None

    def platform_seats(self) -> list:
        """Core 0.5.6: the official opponent plays as a player seat (MatchConfig.platform_seat; module text)."""
        return [self.feed.side] if self.feed is not None else []

    def platform_observe(self, side, k):
        """Core 0.5.6, under the lock after step k: the official opponent's observation of step k (scripted.Feed: the
        referee and its own robots at the seat's state latency, the ball, your robots and (the top level) your commands at
        the seat's camera latency; plain data)."""
        return self.feed.observe(k) if self.feed is not None and side == self.feed.side else None

    def platform_apply(self, cmd) -> dict:
        """Core 0.5.6: one command of the official opponent's program, received like a seat's act and in effect now:
        its low-level command (do; the top level's release scatter drawn and cancelled, D14), its runner's pelvis height
        (height: the runner's input, the user's exception of 2026-10-22) or its record (note: final.json opponent)."""
        side, kind = self.feed.side, cmd.get("type")
        if kind == "note":
            self.pnote = dict(cmd.get("record") or {})
            return {}
        if kind == "height":
            info = self.runner_height(side, cmd)
        else:
            import scripted
            info = self.do(side, cmd, exact=self.feed.level >= scripted.TOP)
        if "rejected" in info:
            why = str(info["rejected"])[:100]
            self.prefused[why] = self.prefused.get(why, 0) + 1
        return info

    def runner_height(self, side, cmd) -> dict:
        """The runner's pelvis height command of side's robot (v2; height None: its nominal walking height)."""
        try:
            i = self.robot_of(side, cmd.get("entity"))
        except KeyError:
            i = None
        T = self.W.team
        pol = T.arbs[i].rig.policy if i is not None and T.walker_on[i] == "run" else None
        if pol is None or getattr(pol, "height_nominal", None) is None:
            return {"rejected": "its legs are not on the runner"}
        pol.set_height(pol.height_nominal if cmd.get("height") is None else cmd["height"])
        return {}

    def opponent_record(self) -> dict:
        """final.json opponent: the team's record (in the world), or its program's last (seat mode: its note) with
        the commands refused as they took effect."""
        if self.scripted is not None:
            return self.scripted.record()
        import scripted
        lv = int(self.cfg.level or 1)
        out = {**self.pnote, "level": lv, "kind": "privileged" if lv >= scripted.TOP else "peer", "seat": "platform"}
        if self.prefused:
            out["refused_at_effect"] = dict(sorted(self.prefused.items()))
        return out

    def platform_team(self, side):
        """The platform's team playing `side` (the official opponent, or a screening team), or None."""
        return next((t for t in self.platform_teams() if t.side == side), None)

    def platform_teams(self) -> list:
        return [t for t in (self.scripted, *self.extra) if t is not None]

    def link_for(self, side) -> parity.PlatformLink:
        """A platform team's path to the world with the seat's timing (core 0.4.7, core/parity.py; 10-24): its
        commands take effect D + L control steps after the state they answer (scripted.Team.submit), as a seat's acts
        (D + L = 0: at once, sport.toml [timing])."""
        return parity.PlatformLink(parity.seat_timing(self.cfg, DECL), side)

    def platform_report(self) -> dict:
        """Core 0.4.7: the platform teams' measured timing (core/parity.py PlatformLink.report), by side."""
        return {t.side: t.link.report() for t in self.platform_teams()}

    def walker_usage(self) -> dict:
        """Open robot control (S3, recorded only, not scored): per side and robot (its entity), whether the player
        used the walking policy for that robot's legs (bodies/control/opencontrol.py walker_usage over the control
        steps it commanded it: steps, the legs' steps per owner, walker_share, used, switches; LegsUsage)."""
        parts = {k: [(v, 0)] for k, v in self.usage.items()}
        for i, who in enumerate(self.commander):
            if who is not None:
                parts.setdefault(who, []).extend(self.W.team.log_parts(i))
        keys = [(side, ent) for side in self.sides if side in self.seat_sides for ent in FIELDING + LINEUP
                if (side, ent) in parts]
        out: dict = {}
        for (side, ent), u in zip(keys, self.legs([parts[k] for k in keys])):
            out.setdefault(side, {})[ent] = u
        return out

    def align(self, side, stations) -> str | None:
        """The fielding side's stations for first, short and centre from the next pitch on (each where a fielder may
        stand at the pitch: field.station_problem, D11)."""
        if side != self.fielding():
            return "only the fielding side aligns its fielders"
        for x, y in stations:
            why = F.station_problem(x, y)
            if why:
                return f"a station must be {why}: ({x}, {y})"
        self.stations[side] = [[float(x), float(y)] for x, y in stations]
        return None

    # ------------------------------------------------------------------ one control step
    def time_limit(self):
        """The half-inning's time limit (D13): HALF_S of the match's time from its first pitch's placing, less the last
        result's display (DEAD_S): the ball dead at once, the runners holding, the half over (rules.Game.time_limit)."""
        if self.stage == "over" or self.review or self.half_over or self.game.over or \
                (self.k - self.half_k0) * DT < HALF_S - DEAD_S - 1e-9:
            return
        self.report(round(self.k * DT, 3), "time_limit")
        if self.half_over or self.game.over:
            self.end_pitch()
            self.dead()

    def dead(self):
        """A dead ball's result shown DEAD_S (a half's last one within the half's time limit, HALF_S)."""
        self.stage, self.dead_until = "dead", self.k + round(DEAD_S / DT)
        if self.half_over:                         # the review from the half's HALF_S / DT-th step on, at most
            self.dead_until = min(self.dead_until, self.half_k0 + round(HALF_S / DT) - 1)

    def step(self):
        self._mut += 1
        self.time_limit()
        if self.scripted is not None:
            self.scripted.act()
        for team in self.extra:
            team.act()
        if self.drop_at is not None and self.drop_at <= self.k:          # the batter's hands let the bat go
            self.drop_at = None
            if self.W.bat_held():
                self.W.drop_bat()
        events = self.W.step()
        self.meter()
        g = self.game
        if self.stage in ("ready", "pitch", "play"):
            ump = self.ump
            if ump.released is not None:
                for e in events:
                    if e["ev"] == "release" and e["robot"] in R.DEFENCE and self.k != ump.released:
                        ump.throw_released(self.k)
            ump.step(self.k, self.W, events)
            if ump.released is not None and self.stage == "ready":
                self.stage = "pitch"
            if ump.judged and self.stage == "pitch":
                self.stage = "play"
            if g.over or g.phase == rules.DEAD:
                self.end_pitch()
                self.dead()
            elif g.phase == rules.PITCH and ump.over:
                self.end_pitch()
                self.reset()
        elif self.stage == "dead" and self.k >= self.dead_until:
            if g.over:
                self.stage = "over"
            elif self.half_over:
                self.review = True
            else:
                self.report(round(self.k * DT, 3), "time")
                if g.phase == rules.PITCH:
                    self.reset()
                else:                                                     # the play's end made the third out
                    self.dead()
        self.k += 1
        return compact(events)

    def meter(self):
        """The power meter's readings (world.World.meter_power) kept per side and entity: the peak of a control
        step's mean and the largest 1 s mean of each robot while it played that part (final.json power; audited
        against robots.POWER_PEAK_W, POWER_SUSTAINED_W, not enforced)."""
        W, p1 = self.W, self.W.power_1s()
        for i in range(R.N):
            if W.parked(i):
                continue
            ent = self.entity_of(i)
            if ent is None:
                continue
            rec = self.power.setdefault((self.fielding() if i in R.DEFENCE else self.batting(), ent), [0.0, 0.0])
            rec[0], rec[1] = max(rec[0], float(W.power[i])), max(rec[1], float(p1[i]))

    def power_record(self) -> dict:
        """final.json power: per side and entity the peak and sustained positive mechanical power (W), the caps, and
        the parts over a cap."""
        out = {"cap_w": {"peak": R.POWER_PEAK_W, "sustained": R.POWER_SUSTAINED_W, "window_s": R.POWER_WINDOW_S},
               "sides": {}, "over": []}
        for (side, ent), (pk, sus) in sorted(self.power.items()):
            out["sides"].setdefault(side, {})[ent] = {"peak_w": round(pk, 1), "sustained_w": round(sus, 1)}
            if pk > R.POWER_PEAK_W or sus > R.POWER_SUSTAINED_W:
                out["over"].append({"side": side, "entity": ent, "peak_w": round(pk, 1), "sustained_w": round(sus, 1)})
        return out

    def end_pitch(self):
        """The pitch's record (the umpire's info) once its play is over, under the half it was thrown in (a play that
        ended the half is over in the next one)."""
        if self.ump is not None and self.ump.released is not None and not getattr(self.ump, "recorded", False):
            self.ump.recorded = True
            self.pitches.append({**self.ump.info, **self.pitch_half})

    def resume(self):
        """After the review between half-innings: the sides changed roles; the next pitch."""
        self._mut += 1
        self.review, self.clock_k0 = False, None
        self.report(round(self.k * DT, 3), "time")
        self.half_k0 = self.k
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
        return {self.name[s]: n for s, n in self.game.runs.items()}

    def tiebreaks(self):
        def lead(d):
            a, b = d["A"], d["B"]
            return None if a == b else ("A" if a > b else "B")
        return [("runs", lambda m: m.name.get(lead(m.game.runs))),
                ("hits", lambda m: m.name.get(lead(m.game.hits))),
                ("walks", lambda m: m.name.get(lead(m.game.walks))),     # walks drawn: the side that drew more issued
                ("lot", lambda m: m.name[m.game.lot])]                   # fewer (rules.py D3, sport.toml [tiebreaks])

    def state_digest(self):
        d = self.W.data
        return sha_json({"k": self.k, "game": self.game.state(log=True), "stage": self.stage, "unit": self.n_unit,
                         "q": [round(float(x), 6) for x in d.qpos], "v": [round(float(x), 6) for x in d.qvel],
                         "control": self.W.team.memory(), "hands": self.W.hands.memory(),
                         "reach": self.W.reacher.memory(), "stations": self.stations, "drop_at": self.drop_at,
                         "slots": sorted(self.slots.items()), "pitches": self.pitches, "errors": self.errors,
                         "half_k0": self.half_k0, "support": [round(float(x), 3) for x in self.W.support.ravel()]})

    # ------------------------------------------------------------------ observation
    def decision_view(self, d: dict, side) -> dict:
        """A rules decision as `side` reads it: lineup names for robots, you / opponent for sides."""
        who = d["who"]
        if d["kind"] in ("half_over", "game_over"):
            who = None if who is None else ("you" if self.name[who] == side else "opponent")
        elif isinstance(who, int):
            who = LINEUP[who]
        return {k: (who if k == "who" else v) for k, v in d.items()}

    def game_view(self, side) -> dict:
        """The referee's information as `side` sees it."""
        g = self.game
        who = lambda s: "you" if self.name[s] == side else "opponent"      # noqa: E731
        name = lambda rid: None if rid is None else LINEUP[rid]            # noqa: E731
        clock = None
        if self.stage == "ready" and self.ump is not None:
            limit = PITCH_CLOCK_ON if any(r is not None for r in g.bases()) else PITCH_CLOCK
            clock = round(max(0.0, limit - (self.k - self.ump.k0) * DT), 2)
        balls, strikes, outs = g.count()
        mine, theirs = self.inv(side), self.inv(self.other(side))
        return {"inning": g.inning, "half": "top" if g.top else "bottom", "batting": who(g.batting()),
                "outs": outs, "balls": balls, "strikes": strikes,
                "bases": {str(b): name(rid) for b, rid in enumerate(g.bases(), 1)},
                "batter": name(g.next_batter()) if not g.over else None,
                "runners": [{"name": LINEUP[r["rid"]], "base": r["base"], "on_base": r["on_base"],
                             "forced": r["forced"], "must_retouch": r["must_retouch"]} for r in g.runners()],
                "runs": {"you": g.runs[mine], "opponent": g.runs[theirs]},
                "hits": {"you": g.hits[mine], "opponent": g.hits[theirs]},
                "phase": g.phase, "batted": g.play.get("batted"), "stage": self.stage, "pitch_clock_s": clock,
                "last": [self.decision_view(d, side) for d in g.log[-LAST:]]}

    def inv(self, side) -> str:
        return "A" if self.name["A"] == side else "B"

    def other(self, side) -> str:
        return self.sides[1] if side == self.sides[0] else self.sides[0]

    def observe(self, seat, query=None):
        """The seat's state, built once per seat and world state in a real-time world (speed-up item 7, as soccer_ssl
        14e663637: a program's observe and its act's reply `now` at the same step read the world once, under the
        service's lock): the cache holds while nothing changed the match (a step, a command, a resume, a reset, a
        practice /set or scene: _mut)."""
        if self._obs_cache is None:
            return self._observe(seat, query)
        try:
            key = (self.k, float(self.W.data.time), self._mut, self.stage, self.n_unit,
                   None if query is None else json.dumps(query, sort_keys=True))
        except (TypeError, ValueError):
            return self._observe(seat, query)
        hit = self._obs_cache.get(seat)
        if hit is not None and hit[0] == key:
            return dict(hit[1])
        out = self._observe(seat, query)
        self._obs_cache[seat] = (key, out)
        return dict(out)

    def _observe(self, seat, query=None):
        side = self.side_of_seat(seat)
        out = {"game": self.game_view(side),
               "robots": {e: self.W.robot_state(i) for e, i in self.on_field(side).items()}}
        if side == self.fielding():
            out["stations"] = self.stations[side]
        return out

    def cameras(self, seat, query=None):
        """Each own robot's head camera (those on the field) and the broadcast's two cameras (the user's decisions of
        2026-10-29 and 2026-10-30)."""
        side, t = self.side_of_seat(seat), self.W.team
        return [head_camera(t.data.xpos[t.torso[i]], t.data.xmat[t.torso[i]].reshape(3, 3), e)
                for e, i in self.on_field(side).items()] + PLAYER_FIXED

    def render_state(self):
        return {"qpos": self.W.data.qpos.tolist()}       # the same floats, one call (speed-up item 7)

    def stats(self) -> dict:
        """The match's numbers (final.json): per side batting, the pitches, strikes, balls in play, hits, runs, the
        outs by kind (the decisions' rules)."""
        out = {}
        for s in rules.SIDES:
            side = self.name[s]
            ps = [p for p in self.pitches if p["batting"] == side]
            bat = [d for d in self.game.log if (self.game.first if d["top"] else rules.OTHER[self.game.first]) == s]
            outs: dict = {}
            for d in bat:
                if d["kind"] == "out":
                    why = d["text"].split(" (")[0]
                    key = ("strikeout" if "strikeout" in why else "fly" if "fly" in why else "force" if "force" in why
                           or "touched 1st" in why else "tag" if "tag" in why else "other")
                    outs[key] = outs.get(key, 0) + 1
            kinds = [p.get("result") for p in ps]
            strikes = sum(k in ("called_strike", "swinging_strike", "foul", "foul_tip", "in_play") for k in kinds)
            out[side] = {"pitches": len(ps), "strikes": strikes, "strike_pct": round(100 * strikes / len(ps), 1)
                         if ps else None, "balls_in_play": kinds.count("in_play"), "hits": self.game.hits[s],
                         "runs": self.game.runs[s], "outs": outs, "plate_appearances": self.game.pa[s],
                         "walks": sum(d["kind"] == "award" and "walk" in d["text"] for d in bat),
                         "hbp": kinds.count("hbp")}
        return out

    def final_fields(self):
        return {"runs": self.scores(), "game": self.game.state(log=False), "decisions": self.game.log,
                "pitches": self.pitches, "stats": self.stats(), "umpire_errors": self.errors,
                **({"level": int(self.cfg.level or 1), "opponent": self.opponent_record()} if self.single else {}),
                "self_collision": {str(i): self.W.team.self_collisions(i) for i in range(R.N)},
                "power": self.power_record(),
                **({"walker_usage": self.walker_usage()} if self.open else {}),
                **({"simplify": simplify.active()} if simplify.active() else {})}

    # ------------------------------------------------------------------ actions
    def schema(self, seat):
        import lowcmd
        return lowcmd.schema(self.entities(seat), self.open, walker=not self.open)   # a player: no walking policy

    def apply(self, seat, cmd):
        self._mut += 1
        if self.feed is not None and seat == self.feed.side:      # core 0.5.6: the official opponent's program
            return self.platform_apply(cmd)
        return self.do(self.side_of_seat(seat), cmd)

    def do(self, side, cmd, exact: bool = False):
        """Side's low-level command now (a seat's, or the scripted team's: not logged, part of the world). exact: the
        release scatter drawn from the side's stream and cancelled (the top level's, D14)."""
        if cmd["type"] == "noop":
            return {}
        if cmd["type"] == "batch":
            infos = [self.do(side, c, exact) for c in cmd["cmds"]]
            bad = [i["rejected"] for i in infos if "rejected" in i]
            return {"rejected": "; ".join(bad)} if bad else {}
        if cmd["type"] == "align":
            why = self.align(side, cmd["stations"])
            return {"rejected": why} if why else {}
        if cmd["entity"] not in self.roles_of(side):
            return {"rejected": f"{cmd['entity']} is not your robot now"}
        i = self.robot_of(side, cmd["entity"])
        if i is None:
            return {"rejected": f"{cmd['entity']} is not on the field now (it bats later, is out or has scored)"}
        if self.W.fallen(i):
            return {"rejected": "the robot is down (stood up 3 s after its fall)"}
        if cmd["type"] == "drop_bat":
            why = None if self.W.bat_held(i) else "this robot holds no bat"
            if why is None:
                self.drop_at = max(self.k, cmd.get("k0") or self.k)
        else:
            draw = lambda: float(self.scatter[side].normal())                          # noqa: E731  (D9's timing)
            why = self.W.command(i, cmd, self.k, (lambda: (draw(), 0.0)[1]) if exact else draw)
        if not why and self.scripted is not None and side != self.scripted.side:
            self.scripted.heard(side, cmd, self.k)        # the top level reads your commands as they take effect (D14)
        elif not why and self.feed is not None and side != self.feed.side:
            self.feed.heard(side, cmd, self.k)            # (seat mode: in its observation, at the camera latency)
        return {"rejected": why} if why else {"effect_step": cmd.get("k0", self.k)}
