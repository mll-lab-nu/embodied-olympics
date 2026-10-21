"""Offline tests of the seat lifecycle (players/harnesses/seat_session.py run_seat; fw_pattern_1020.md §7 decision 3):
  * a harness that exits early is an event: the seat stays until the world reports the match over, then the grace;
  * a harness still running when the match is over is reclaimed after the grace period;
  * a harness that failed keeps its failure (re-raised after the hold), so Harbor's record shows it;
  * a world that stays unreachable counts as over after RO_SEAT_LOST_S.
No Harbor, no container: a fake agent whose exec_as_agent answers `game status`. Standard library only:
    python3 players/harnesses/test_seat_session.py"""
import asyncio
import json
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


def test_only_the_replys_own_phase_and_done_count():
    obs = {"robots": [{"id": "r1", "kick": {"done": True}, "set_piece": {"phase": "over"}} for _ in range(300)]}
    running = json.dumps({"phase": "running", "done": False, "step": 9000, **obs}, indent=1)
    assert len(running) > 8000                                      # the old `tail -c 8000` cut the top off
    assert ss.match_state(running) == (True, False)                 # nested done/phase never end the match
    over = json.dumps({"phase": "over", "done": True, "reason": "match_over", **obs}, indent=1)
    assert ss.match_state(over) == (True, True)
    assert ss.match_state('{"now": {"phase": "over", "done": true}}') == (True, True)     # earlier cores: under now
    assert ss.match_state('{"now": {"phase": "running", "done": false}}') == (True, False)
    turn = {"state": {"seat": "A", "phase": "over", "done": True, "last_shot": {"hole_finished": True}},
            "deadlines": {"match_left_s": None}}                   # a turn-based reply: the state under `state`
    assert ss.match_state(json.dumps(turn, indent=1)) == (True, True)
    turn["state"].update(phase="play", done=False, last_shot={"done": True, "phase": "over"})
    assert ss.match_state(json.dumps(turn, indent=1)) == (True, False)
    assert ss.match_state("connection refused") == (False, False)  # no answer
    assert ss.match_state('{"phase": "runn') == (False, False)     # a cut reply is no answer either
    assert ss.match_state('saved obs.png\n{"phase": "finished"}') == (True, True)


def test_a_harness_that_ignores_its_cancellation_is_reclaimed_all_the_same():
    a = FakeAgent(over_at=0.2)
    ss.RECLAIM_WAIT_S = 0.3

    async def stubborn():
        """An exec that does not return when cancelled; it ends 1.5 s after its processes are killed."""
        while not any(c == ss.RECLAIM_COMMAND for c in a.cmds):
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                continue
        await asyncio.sleep(1.5)

    async def main():
        t = time.monotonic()
        await ss.run_seat(a, None, stubborn())
        return time.monotonic() - t
    took = asyncio.run(main())
    assert took < 0.2 + 0.2 + 0.3 + 1.0, took                     # match end + grace + the bounded wait, not 1.5 s
    assert any(c == ss.RECLAIM_COMMAND for c in a.cmds), a.cmds     # the seat user's processes were stopped
    assert any("harness_reclaimed.json" in c for c in a.cmds), a.cmds   # recorded as an event


def test_an_unreadable_reply_never_holds_the_seat_past_the_outer_bound():
    class Odd(FakeAgent):
        async def exec_as_agent(self, environment, command, timeout_sec=None):
            self.cmds.append(command)
            return Result('{"something": {"else": 1}}') if command.startswith("game status") else Result("")
    a = Odd(over_at=None)
    os.environ["RO_SEAT_HOLD_MAX_S"] = "0.4"
    try:
        t = time.monotonic()
        asyncio.run(ss.run_seat(a, None, harness(0.01)))
        assert 0.4 <= time.monotonic() - t < 2.0, time.monotonic() - t     # the bound, then the grace
    finally:
        os.environ.pop("RO_SEAT_HOLD_MAX_S", None)


class FakeEnv:
    """exec / upload / download of a seat, recorded."""

    def __init__(self, home="/root", owner="0:0"):
        self.cmds, self.up, self.down = [], [], []
        self.home, self.owner = home, owner

    async def exec(self, command, user=None, timeout_sec=None, env=None, cwd=None):
        self.cmds.append((user, command))
        if command.startswith('printf "%s %s:%s"'):
            return Result(f"{self.home} {self.owner}")
        r = Result("")
        r.return_code = 0
        return r

    async def upload_file(self, src, dst):
        self.up.append((str(src), dst))

    async def download_file(self, src, dst):
        self.down.append((src, str(dst)))
        Path(dst).write_bytes(b"")


def test_carry_in_clears_unpacks_and_reads_back_without_credentials():
    import tempfile  # noqa: PLC0415
    env = FakeEnv(home="/home/agent", owner="1000:1000")
    a = FakeAgent(over_at=None)
    a.exec_as_agent = lambda environment, command, timeout_sec=None: env.exec(command)
    with tempfile.TemporaryDirectory() as d:
        spec = {"carry_in": "/snap.tar", "carry_dir": d, "carry_seat": "A", "carry_include": "/app/output,$HOME",
                "carry_exclude": "$HOME/.claude/.credentials.json"}
        assert asyncio.run(ss.carry_in(a, env, spec)) is True
        text = "\n".join(c for _, c in env.cmds)
        assert "find /app/output -mindepth 1" in text and "find /home/agent -mindepth 1" in text, text
        assert env.up == [("/snap.tar", "/tmp/eo_carry_in.tar")], env.up
        assert "tar -xpf /tmp/eo_carry_in.tar -C /" in text, text
        assert "chown -R 1000:1000 /app/output /home/agent" in text, text            # the agent user owns them again
        assert "--exclude=home/agent/.claude/.credentials.json" in text, text        # never read back
        assert env.down and env.down[0][1].endswith("A.in.state.tar"), env.down
        root = [c for u, c in env.cmds if u == "root"]
        assert any("tar -xpf" in c for c in root) and any("find /app/output" in c for c in root)
    assert asyncio.run(ss.carry_in(a, env, {})) is False                         # fresh: nothing to load


def test_carry_in_makes_and_reads_back_only_the_roots_the_snapshot_holds():
    """A declared root the seat did not have at the snapshot (Codex's /tmp/codex-home/sessions after a session that
    ended on its own) is neither made nor read back, so the loaded state can equal the snapshot (host-3, 10-21: the
    second match of a Codex line was refused, the empty dir made at the carry-in changed the read-back digest)."""
    import io  # noqa: PLC0415
    import tarfile  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    env = FakeEnv(home="/home/agent", owner="1000:1000")
    a = FakeAgent(over_at=None)
    a.exec_as_agent = lambda environment, command, timeout_sec=None: env.exec(command)
    with tempfile.TemporaryDirectory() as d:
        snap = Path(d) / "snap.tar"
        with tarfile.open(snap, "w") as tf:
            for name in ("app/output", "home/agent", "logs/agent/sessions", "logs/agent/sessions/2026"):
                ti = tarfile.TarInfo(name)
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            ti = tarfile.TarInfo("logs/agent/sessions/2026/rollout-1.jsonl")
            ti.size = 2
            tf.addfile(ti, io.BytesIO(b"{}"))
        spec = {"carry_in": str(snap), "carry_dir": d, "carry_seat": "A",
                "carry_include": "/app/output,$HOME,/logs/agent/sessions,/tmp/codex-home/sessions",
                "carry_exclude": "$HOME/.codex/auth.json", "carry_skip": "$HOME/.nvm"}
        assert asyncio.run(ss.carry_in(a, env, spec)) is True
        text = "\n".join(c for _, c in env.cmds)
        assert "codex-home" not in text, text                                       # not made, not read back
        assert "find /logs/agent/sessions -mindepth 1" in text, text
        assert "mkdir -p /logs/agent 2>/dev/null" in text, text                       # the parent, as the agent
        assert "chown -R 1000:1000 /app/output /home/agent /logs/agent/sessions" in text, text
        assert "-C / app/output home/agent logs/agent/sessions" in text, text
        assert "--exclude=home/agent/.nvm" in text, text


def test_carry_in_refuses_to_clear_system_paths():
    env = FakeEnv(home="/")
    a = FakeAgent(over_at=None)
    a.exec_as_agent = lambda environment, command, timeout_sec=None: env.exec(command)
    try:
        asyncio.run(ss.carry_in(a, env, {"carry_in": "/s.tar", "carry_dir": "/tmp", "carry_seat": "A",
                                         "carry_include": "$HOME", "carry_exclude": ""}))
        raise AssertionError("cleared /")
    except RuntimeError as e:
        assert "refusing" in str(e)


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok  ", name)
    print(f"{n}/{n} passed")
