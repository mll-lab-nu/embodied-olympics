"""The realtime fixture (core/tests/fixture) with a platform seat (core 0.5.6, core/platform_seat.py): in format
match a scripted side "P" (one entity) plays as a player seat. Its observation of step k is the world of step k - 2
(the seats' latency, [observation] latency_steps) from a ring the match keeps; its program (Program, in a process of
its own) is stateful: it counts its observations and sets a velocity from the observation and the count every EVERY
steps. P's position enters the state digest, so a replay that applied a command at another step would disagree.
FIXTURE_SEAT_SLEEP (seconds) slows the program down (a late reply is received later, never a plan miss)."""
import importlib.util
import os
import time

from core import parity
from core.sport import sha_json

_BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixture", "plugin.py")
_spec = importlib.util.spec_from_file_location("ro_fixture_seat_base", _BASE)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

SIDE, EVERY, LAT = "P", 4, 2


class SeatWorld(base.World):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.ppos, self.pvel = 0.0, 0.0
        self.ring = {}                                  # k -> the world P sees (its own and A's positions)
        self.seat_mode = bool(getattr(cfg, "platform_seat", None)) and cfg.format == "match"
        self.inline = None if self.seat_mode or cfg.format != "match" else Program(seed=int(cfg.seed))
        self.timing = parity.seat_timing(cfg, {"observation": {"latency_steps": LAT}})

    def snapshot(self, k):
        self.ring[k] = {"p": self.ppos, "a": self.pos.get("A.e0", 0.0)}
        for old in [x for x in self.ring if x < k - LAT - 2]:
            del self.ring[old]
        seen = self.ring.get(k - LAT)
        return None if seen is None else {"k_seen": k - LAT, **seen}

    def platform_seats(self):
        return [SIDE] if self.seat_mode else []

    def platform_observe(self, side, k):
        return self.snapshot(k)

    def apply(self, seat, cmd):
        if seat == SIDE:
            self.pvel = cmd["v"]
            return {}
        return super().apply(seat, cmd)

    def step(self):
        if self.inline is not None:                     # the old way: decided inside the world step (zero time)
            obs = self.snapshot(self.k)
            if obs is not None:
                for low in self.inline.decide({"k": self.k, "unit": self.u, "obs": obs})["commands"]:
                    self.apply(SIDE, low)
        self.ppos = round(self.ppos + self.pvel, 6)
        return super().step()

    def resume(self):
        super().resume()
        self.ring.clear()

    def state_digest(self):
        return sha_json({"k": self.k, "pos": self.pos, "out": self.out, "p": self.ppos})


class Program:
    """The scripted side's program (stateful: its observation count)."""

    def __init__(self, seed=1):
        self.n, self.seed, self.pid = 0, seed, os.getpid()
        self.sleep = float(os.environ.get("FIXTURE_SEAT_SLEEP", "0") or 0)

    def decide(self, job):
        self.n += 1
        if self.sleep:
            time.sleep(self.sleep)
        obs = job["obs"]
        if job["k"] % EVERY:
            return {"commands": []}
        v = round(0.01 * (((self.n * 7919 + self.seed) % 13) - 6) + 0.001 * (obs["a"] - obs["p"]), 6)
        return {"commands": [{"type": "plan", "v": v, "pid": self.pid}], "info_steps": {"state": obs["k_seen"]}}


class SeatFixture(base.Fixture):
    name, revision = "fixture_seat", "fixture-seat-1"

    def build(self, cfg):
        return SeatWorld(cfg)

    def platform_program(self, side, cfg):
        return Program(seed=int(cfg.seed))


SPORT = SeatFixture()
