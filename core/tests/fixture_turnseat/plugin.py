"""A turn-protocol game against a platform side, for the turn platform seat (core/platform_seat.py TurnSeat; our
branch): format `match` has one seat A against the scripted side P, which answers inside A's action (as a curling
match's scripted team does). Each A move adds v to A's score; P then adds its program's answer, a function of the
state (and of the level) only, so a program in its own process plays the in-process match. TURNS moves each."""
import copy
import os

from core import platform_seat
from core.sport import FINISHED, PLAYING, LowLayer, MatchBase, Phase, Refused, sha_json

TURNS = 4
PLUGIN = os.path.abspath(__file__)


def answer(level: int, mine: float, theirs: float, k: int) -> float:
    """The scripted side's move: the level's share of the gap, plus a step's wobble (plain arithmetic)."""
    return round(min(1.0, max(0.0, 0.1 * level + 0.3 * (theirs - mine) + 0.05 * (k % 3))), 6)


class Program:
    """The platform side's program (Sport.platform_program): decide(job) -> {"v", "pid"}."""

    def __init__(self, level):
        self.level, self.calls = int(level), 0

    def decide(self, job):
        self.calls += 1
        return {"v": answer(self.level, job["mine"], job["theirs"], job["k"]), "pid": os.getpid(),
                "calls": self.calls}


class Scripted:
    """The scripted side as the match holds it: through its TurnSeat when the match has one, else in this process.
    A copy (a match's clone) decides in-process: the same answers."""

    def __init__(self, level, seat=None):
        self.level, self.seat, self.local = int(level), seat, Program(level)
        self.pids = []

    def move(self, job):
        if self.seat is None:
            return self.local.decide(job)["v"]
        res = self.seat.decide(job)
        self.pids.append(res["pid"])
        return res["v"]

    def __deepcopy__(self, memo):
        return Scripted(self.level)


class Game(MatchBase):
    def __init__(self, cfg):
        self.cfg, self.k = cfg, 0
        self.score = {"A": 0.0, "P": 0.0}
        self.moves = {"A": 0, "P": 0}
        self.p = Scripted(cfg.level or 1, platform_seat.turn_seat(PLUGIN, cfg, "P", SPORT))

    def platform_turn_seats(self):
        return {"P": self.p.seat} if self.p.seat is not None else {}

    def clone(self):
        return copy.deepcopy(self)

    def schema(self, seat):
        return {"add": {"v": {"type": "number", "min": 0, "max": 1}}}

    def apply(self, seat, cmd):
        self.score["A"] = round(self.score["A"] + cmd["v"], 6)
        self.moves["A"] += 1
        self.k += 1
        v = self.p.move({"k": self.k, "mine": self.score["P"], "theirs": self.score["A"]})
        self.score["P"] = round(self.score["P"] + v, 6)
        self.moves["P"] += 1
        self.k += 1
        return {"p": v}

    def to_move(self):
        return None if self.phase().state == FINISHED else "A"

    def phase(self):
        if self.moves["A"] >= TURNS:
            return Phase(FINISHED, reason="match_over")
        return Phase(PLAYING)

    def scores(self):
        return dict(self.score)

    def tiebreaks(self):
        return [("score", lambda m: None if m.score["A"] == m.score["P"] else
                 ("A" if m.score["A"] > m.score["P"] else "P"))]

    def state_digest(self):
        return sha_json({"k": self.k, "score": self.score, "moves": self.moves})

    def observe(self, seat, query=None):
        return {"unit": self.k, "pos": self.score["A"]}


def validate(seat, body, match, ctx):
    try:
        v = float(body.get("v"))
    except (TypeError, ValueError):
        raise Refused("v must be a number") from None
    if not 0 <= v <= 1:
        raise Refused("v must be in [0, 1]")
    return {"type": "add", "v": v}


class Steady:
    def __init__(self, spec, seat, seed):
        self.n = 0

    def act(self, view):
        self.n += 1
        return {"type": "add", "v": round(0.2 * (self.n % 4), 3)}


class Fixture:
    name, protocol, revision, workers = "fixture_turnseat", "turn", "fixture-turnseat-1", ()
    source_dirs = [os.path.dirname(os.path.abspath(__file__))]

    def build(self, cfg):
        return Game(cfg)

    def action_layer(self, level):
        return LowLayer(validate)

    def players(self):
        return {"reference": Steady}

    def platform_program(self, side, cfg):
        return Program(cfg.level or 1)


SPORT = Fixture()
