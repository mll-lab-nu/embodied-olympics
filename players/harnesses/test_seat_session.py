"""Offline tests of the seat lifecycle (players/harnesses/seat_session.py run_seat; fw_pattern_1020.md §7 decision 3):
  * a harness that exits early is an event: the seat stays until the world reports the match over, then the grace;
  * a harness still running when the match is over is reclaimed after the grace period;
  * a harness that failed keeps its failure (re-raised after the hold), so Harbor's record shows it;
  * a world that stays unreachable counts as over after RO_SEAT_LOST_S.
No Harbor, no container: a fake agent whose exec_as_agent answers `game status`. Standard library only:
    python3 players/harnesses/test_seat_session.py"""
import asyncio
import importlib.util
import os
import time
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("ro_seat_session", Path(__file__).with_name("seat_session.py"))
ss = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ss)
os.environ.update(RO_SEAT_POLL_S="0.05", RO_SEAT_GRACE_S="0.2", RO_SEAT_LOST_S="0.5")


class Result:
    def __init__(self, stdout):
        self.stdout = stdout


class FakeAgent:
    def __init__(self, over_at: float | None, reachable: bool = True):
        self.t0 = time.monotonic()
        self.over_at, self.reachable = over_at, reachable
        self.cmds: list[str] = []

    async def exec_as_agent(self, environment, command, timeout_sec=None):
        self.cmds.append(command)
        if command.startswith("game status"):
            if not self.reachable:
                raise RuntimeError("connection refused")
            done = self.over_at is not None and time.monotonic() - self.t0 >= self.over_at
            return Result('{"now": {"phase": "%s", "done": %s}}' % ("over" if done else "running",
                                                                     "true" if done else "false"))
        return Result("")


async def harness(seconds, fail=False):
    await asyncio.sleep(seconds)
    if fail:
        raise RuntimeError("harness failed")


def test_early_exit_holds_the_seat_until_the_match_is_over():
    a = FakeAgent(over_at=0.6)
    t = time.monotonic()
    asyncio.run(ss.run_seat(a, None, harness(0.05)))
    took = time.monotonic() - t
    assert took >= 0.6 + 0.2 - 0.05, took                     # the match end, then the grace period
    assert any("harness_exit.json" in c for c in a.cmds), a.cmds  # the exit is recorded as an event


def test_running_harness_is_reclaimed_after_the_grace():
    a = FakeAgent(over_at=0.2)
    t = time.monotonic()
    asyncio.run(ss.run_seat(a, None, harness(30)))
    took = time.monotonic() - t
    assert took < 2.0, took                                   # not the harness's 30 s


def test_failed_harness_is_reraised_after_the_hold():
    a = FakeAgent(over_at=0.3)
    t = time.monotonic()
    try:
        asyncio.run(ss.run_seat(a, None, harness(0.01, fail=True)))
        raise AssertionError("the failure was swallowed")
    except RuntimeError as e:
        assert "harness failed" in str(e)
    assert time.monotonic() - t >= 0.3


def test_unreachable_world_counts_as_over():
    a = FakeAgent(over_at=None, reachable=False)
    t = time.monotonic()
    asyncio.run(ss.run_seat(a, None, harness(0.01)))
    assert 0.5 <= time.monotonic() - t < 3.0


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok  ", name)
    print(f"{n}/{n} passed")
