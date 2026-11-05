"""Offline tests of the seat lifecycle (players/harnesses/seat_session.py run_seat; fw_pattern_1020.md §7 decision 3):
  * a harness that exits early is an event: the seat stays until the world reports the match over, then the grace;
  * a harness still running when the match is over is reclaimed after the grace period;
  * a harness that failed keeps its failure (re-raised after the hold), so Harbor's record shows it;
  * a world that stays unreachable counts as over after RO_SEAT_LOST_S;
  * the re-wake (wake.py, wake_watch.py): an exited harness is run again on its session at each review window due from
    its seat and once at full time (a post-match request), with one prompt text for every harness, within its
    budget (model calls, wall time) and the per-match cap; never while its session runs; off when the seat's wake
    settings say so; the seat's watch blocks on the world and reports reviews, events and programs.
No Harbor, no container: a fake agent whose exec_as_agent answers `game status`. Standard library only:
    python3 players/harnesses/test_seat_session.py"""
import asyncio
import json
import sys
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



class WakeWorld(FakeAgent):
    """A seat whose watch (wake_watch.py) reports the scripted events in turn; `grep -c` on the guard log counts
    model calls (each check adds `per_check`); `game status` after a wake says whether the review was sent."""

    def __init__(self, script, per_check=0, sent=True):
        super().__init__(over_at=None)
        self.script, self.per_check, self.sent = list(script), per_check, sent
        self.calls, self.stops, self.records = 0, 0, []

    async def exec_as_agent(self, environment, command, timeout_sec=None):
        self.cmds.append(command)
        if "wake_watch.py" in command and command.startswith("python3"):
            await asyncio.sleep(0.01)
            w = self.script.pop(0) if self.script else {"why": "over", "seat": "A"}
            return Result(json.dumps(w) + "\n")
        if command.startswith("grep -c"):
            self.calls += self.per_check
            return Result(f"{self.calls}\n")
        if command == ss.STATUS_COMMAND:                   # the adapter's own hold (wait_match_over)
            done = self.over_at is not None and time.monotonic() - self.t0 >= self.over_at
            return Result('{"phase": "%s", "done": %s}' % ("over" if done else "running", "true" if done else "false"))
        if command.startswith("game status"):
            return Result(json.dumps({"ready": {"A": self.sent}, "phase": "review", "step": 100}) + "\n")
        if command.startswith("python3 -c") and "SIGTERM" in command:
            self.stops += 1
            return Result("")
        if "harness_wakes.jsonl" in command:
            self.records.append(json.loads(shlex_split_record(command)))
            return Result("")
        return Result("")


def shlex_split_record(command):
    import shlex
    return shlex.split(command.split("printf '%s\\n' ", 1)[1].split(" >> ")[0])[0]


REVIEW = {"why": "review", "seat": "A", "phase": "review", "step": 100, "t_sim": 412.3, "score": {"us": 1, "them": 0},
          "review_left_s": 0.2, "events": [{"ev": "goal", "k": 20000, "t": 400.1, "team": "us", "by": "A2"},
                                           {"ev": "penalty", "k": 19000, "t": 380.0, "robot": "A3", "why": "pushing"}],
          "events_total": 2, "programs": {"running": [["python3", "/app/output/run.py"]], "new": []}}


def _wake_run(script, wake=None, env=None, rerun_s=0.01, per_check=0, sent=True):
    a = WakeWorld(script, per_check=per_check, sent=sent)
    a._wake = {"check_s": 0.02, **(wake or {})}
    prompts = []

    async def rerun(prompt):
        prompts.append(prompt)
        await asyncio.sleep(rerun_s)

    asyncio.run(asyncio.wait_for(ss.run_seat(a, env, harness(0.01), rerun=rerun), 10))
    return a, prompts


def test_an_exited_seat_is_woken_at_each_review_and_at_full_time():
    over = {"why": "over", "seat": "A", "post_match": {"text": "Write /app/output/controller.toml.", "left_s": 0.5,
                                                    "window_s": 240}}
    a, prompts = _wake_run([REVIEW, dict(REVIEW, step=200), over])
    assert len(prompts) == 3, prompts
    assert prompts[0] == prompts[0].strip() and "a review is due from your seat" in prompts[0]
    assert '"us": 1' in prompts[0] and "goal x1" in prompts[0] and "/app/output/run.py" in prompts[0]
    assert "a short review that says so is a valid review" in prompts[0] and len(prompts[0]) < 1500
    assert "Write /app/output/controller.toml." in prompts[2]
    assert a.records[2]["end"] - a.records[2]["start"] < 5                    # bounded by post_match.left_s
    assert [r["why"] for r in a.records] == ["review", "review", "full_time"], a.records
    assert all(r["review_sent"] is not False for r in a.records[:2])
    assert not any(c == ss.STATUS_COMMAND for c in a.cmds[a.cmds.index(next(c for c in a.cmds if "wake_watch" in c)):]), \
        "no status polling while the watch waits"


def test_the_prompt_is_the_same_text_for_every_harness():
    w = sys.modules["ro_wake"] if "ro_wake" in sys.modules else ss.wake_mod
    s = dict(w.DEFAULTS)
    assert w.wake_prompt(REVIEW, s) == w.wake_prompt(dict(REVIEW), dict(s))      # a function of the world's report


def test_the_review_prompt_names_the_unit():
    """core 0.5.32 (REVIEWUNIT): the watch reports the window's review_unit; the prompt asks for `game ready --unit N`
    (without it, as before)."""
    w = sys.modules["ro_wake"] if "ro_wake" in sys.modules else ss.wake_mod
    s = dict(w.DEFAULTS)
    assert '`game ready --unit 15 "WHY" "PLAN"`' in w.wake_prompt(dict(REVIEW, review_unit=15), s)
    assert '`game ready "WHY" "PLAN"`' in w.wake_prompt(REVIEW, s) and "--unit" not in w.wake_prompt(REVIEW, s)


def test_a_wake_that_spends_its_calls_is_stopped():
    a, prompts = _wake_run([REVIEW], wake={"max_calls": 3}, rerun_s=5.0, per_check=1)
    assert len(prompts) == 1 and a.stops >= 1, (prompts, a.stops)
    assert a.records[0]["stopped"] == "calls" and a.records[0]["calls"] >= 3, a.records


def test_a_wake_is_stopped_after_the_window_and_its_margin():
    a, _ = _wake_run([REVIEW], wake={"after_window_s": 0.1}, rerun_s=5.0)
    assert a.records[0]["stopped"] == "wall", a.records


def test_the_per_match_cap_on_wakes():
    a, prompts = _wake_run([REVIEW, dict(REVIEW, step=200), dict(REVIEW, step=300)], wake={"max_wakes": 2})
    assert len(prompts) == 2, prompts


def test_waking_off_keeps_the_plain_lifecycle():
    a = FakeAgent(over_at=0.3)
    a._wake = False
    prompts = []

    async def rerun(p):
        prompts.append(p)
    asyncio.run(ss.run_seat(a, None, harness(0.01), rerun=rerun))
    assert prompts == [] and not any("wake_watch" in c for c in a.cmds)


def test_a_seat_in_session_is_never_woken():
    a = WakeWorld([REVIEW])
    a.over_at = 0.3                                 # the harness runs until after the match
    prompts = []

    async def rerun(p):
        prompts.append(p)
    asyncio.run(ss.run_seat(a, None, harness(0.6), rerun=rerun))
    assert prompts == [] and not any("wake_watch" in c for c in a.cmds)



def test_a_seat_that_stays_until_full_time_is_not_woken_at_full_time():
    over = {"why": "over", "seat": "A", "post_match": {"text": "Write controller.toml.", "left_s": 5}}
    a = WakeWorld([over])
    a.over_at = 0.0                                 # the harness ends after the whistle
    prompts = []

    async def rerun(p):
        prompts.append(p)
    asyncio.run(ss.run_seat(a, None, harness(0.05), rerun=rerun))
    asyncio.run(ss.run_seat(a, Holding(), harness(0.05), rerun=rerun))
    assert prompts == [] and not any("wake_watch" in c for c in a.cmds), prompts


def test_a_harness_that_ended_in_an_error_is_woken_and_its_error_kept():
    for env in (None, Holding()):
        a = WakeWorld([REVIEW, {"why": "over", "seat": "A"}])
        a._wake = {"check_s": 0.02}
        prompts = []

        async def rerun(p):
            prompts.append(p)
        try:
            asyncio.run(asyncio.wait_for(ss.run_seat(a, env, harness(0.01, fail=True), rerun=rerun), 10))
            raise AssertionError("the harness's error was swallowed")
        except RuntimeError as e:
            assert "harness failed" in str(e)
        assert len(prompts) == 1, prompts

class Holding:
    holds_seat = True


def test_waking_on_a_backend_that_holds_the_seat():
    a, prompts = _wake_run([REVIEW, {"why": "over", "seat": "A"}], env=Holding())
    assert len(prompts) == 1 and a.records[0]["why"] == "review"


def test_the_seat_watch_reports_a_due_review_its_events_and_skips_a_woken_window():
    import tempfile
    import types
    spec = importlib.util.spec_from_file_location("ro_wake_watch", Path(__file__).with_name("wake_watch.py"))
    ww = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ww)
    replies = [{"now": {"phase": "running", "step": 10, "events": [{"ev": "penalty", "k": 9, "robot": "A1"}],
                        "referee": {"score": {"us": 0, "them": 0}}, "ready": {"A": False}}},
               {"now": {"phase": "review", "step": 50, "events": [{"ev": "goal", "k": 49, "team": "us"},
                                                                  {"ev": "penalty", "k": 9, "robot": "A1"}],
                        "referee": {"score": {"us": 1, "them": 0}}, "ready": {"A": False}},
                "deadlines": {"review_left_s": 118.0}}]

    class Seat:
        def __init__(self, *a, **k):
            pass

        def call(self, ep, body=None):
            if ep == "spec":
                return {"protocol": "eai-standard-realtime/1.0"}
            return replies.pop(0) if replies else {"now": {"phase": "over", "done": True, "step": 99,
                                                           "post_match": {"text": "pm"}}}
    sys.modules["ro_client"] = types.SimpleNamespace(settings=lambda: {"seat": "A", "sim_url": "x"}, Seat=Seat)
    try:
        st = os.path.join(tempfile.mkdtemp(), "state.json")
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ww.main([st, "5"])
        out = json.loads(buf.getvalue())
        assert out["why"] == "review" and out["step"] == 50 and out["review_left_s"] == 118.0, out
        assert out["score"] == {"us": 1, "them": 0} and [e["ev"] for e in out["events"]] == ["penalty", "goal"], out
        replies[:] = [{"now": {"phase": "review", "step": 50, "ready": {"A": False}}}]   # the same window again
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ww.main([st, "5"])
        out = json.loads(buf.getvalue())
        assert out["why"] == "over" and out["post_match"] == {"text": "pm"}, out          # skipped, then the end
    finally:
        sys.modules.pop("ro_client", None)


def test_the_seat_watch_waits_while_the_series_video_is_drawn():
    """core 0.5.25 (Chi 11-04): after a persistent match the world draws the broadcast video before the post-match
    step opens; its replies carry post_match {"pending": "video"} without text. The watch keeps waiting (no full-time
    wake on a notice) and reports `over` with the request once it opens; the adapter never wakes on a pending one."""
    import tempfile
    import types
    spec = importlib.util.spec_from_file_location("ro_wake_watch3", Path(__file__).with_name("wake_watch.py"))
    ww = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ww)
    real_sleep = ww.time.sleep
    ww.time.sleep = lambda s: None                         # the watch's pause between polls (restored below)
    pending = {"now": {"phase": "over", "done": True, "step": 99,
                       "post_match": {"pending": "video", "notice": "drawing", "window_s": 600, "left_s": 600}}}
    replies = [pending, pending, pending]
    calls = []

    class Seat:
        def __init__(self, *a, **k):
            pass

        def call(self, ep, body=None):
            calls.append(ep)
            if ep == "spec":
                return {"protocol": "eai-standard-realtime/1.0"}
            return replies.pop(0) if replies else {"now": {"phase": "over", "done": True, "step": 99,
                                                           "post_match": {"text": "pm", "left_s": 600}}}
    sys.modules["ro_client"] = types.SimpleNamespace(settings=lambda: {"seat": "A", "sim_url": "x"}, Seat=Seat)
    try:
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ww.main([os.path.join(tempfile.mkdtemp(), "state.json"), "5"])
        out = json.loads(buf.getvalue())
        assert out["why"] == "over" and out["post_match"] == {"text": "pm", "left_s": 600}, out
        assert calls.count("wait") == 4, calls                 # three pending replies, then the open request
    finally:
        ww.time.sleep = real_sleep
        sys.modules.pop("ro_client", None)
    a, prompts = _wake_run([{"why": "over", "seat": "A", "post_match": {"pending": "video", "notice": "drawing"}}])
    assert prompts == [], prompts                              # a notice is never a wake prompt


def test_the_seat_watch_fetches_the_review_deadline_when_the_freeze_came_without_one():
    import tempfile
    import types
    import io
    import contextlib
    spec = importlib.util.spec_from_file_location("ro_wake_watch2", Path(__file__).with_name("wake_watch.py"))
    ww = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ww)
    replies = [{"now": {"phase": "review", "step": 70, "ready": {"A": False}}},          # a unit's end: no deadlines
               {"now": {"phase": "review", "step": 70, "ready": {"A": False}}, "deadlines": {"review_left_s": 299.0}}]

    class Seat:
        def __init__(self, *a, **k):
            pass

        def call(self, ep, body=None):
            return {"protocol": "eai-standard-realtime/1.0"} if ep == "spec" else replies.pop(0)
    sys.modules["ro_client"] = types.SimpleNamespace(settings=lambda: {"seat": "A", "sim_url": "x"}, Seat=Seat)
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ww.main([os.path.join(tempfile.mkdtemp(), "s.json"), "5"])
        out = json.loads(buf.getvalue())
        assert out["why"] == "review" and out["review_left_s"] == 299.0, out
    finally:
        sys.modules.pop("ro_client", None)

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
