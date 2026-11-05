"""Offline tests of the preparation wake (Chi 11-05; wake.py prep_settings / prep_prompt, session_end.py, seat_session.py
run_seat / harness_only): a seat whose harness session ends ABNORMALLY while the match is still in its preparation is
woken once more on its session; a normal end is not, nor anything after the kick-off.
  * per harness, a fake end of each kind (session_end.py): Claude Code, Codex, Antigravity (agy), DeepSeek Harness;
    the terminal events are the pinned versions' real forms (claude-code.txt, codex.txt, antigravity.jsonl of
    GEMRERUN 11-05 GRA-F0001: exit code 0 after "This request was blocked by Gemini's filters", dsh.jsonl of HARNESS4);
  * run_seat on a fake seat: abnormal (exit, or stream only) in the preparation -> one wake with the same prompt for
    every harness, its record and the exit notes; normal end -> none; abnormal after the kick-off -> none (the review
    wakes as before); at most prep_wakes per match; off with the wake settings; the backend that holds the seat too;
  * the adapters declare their stream (Harbor's interpreter only: skipped where harbor does not import).
Standard library only:
    python3 players/harnesses/test_prep_wake.py"""
import asyncio
import importlib.util
import json
import os
import shlex
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("ro_seat_session", HERE / "seat_session.py")
ss = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ss)
se, wk = ss.session_end, ss.wake_mod
os.environ.update(RO_SEAT_POLL_S="0.05", RO_SEAT_GRACE_S="0.1", RO_SEAT_LOST_S="5")


def lines(*evs) -> str:
    return "\n".join(json.dumps(e) for e in evs) + "\n"


# ------------------------------------------------------------------ per harness: normal vs abnormal ends
CLAUDE_OK = lines({"type": "system", "subtype": "init"}, {"type": "assistant", "message": {"content": []}},
                  {"type": "result", "subtype": "success", "is_error": False, "result": "Deployed; started.",
                   "stop_reason": "end_turn"})
CLAUDE_API = lines({"type": "system", "subtype": "init"},
                   {"type": "result", "subtype": "success", "is_error": True, "stop_reason": "stop_sequence",
                    "result": "API Error: 500 {\"type\":\"error\",\"error\":{\"type\":\"api_error\"}}"})
CLAUDE_LIMIT = lines({"type": "result", "subtype": "success", "is_error": True,
                      "result": "You've hit your session limit · resets 8:20pm (UTC)"})
CLAUDE_TURNS = lines({"type": "result", "subtype": "error_max_turns", "is_error": False})

CODEX_OK = lines({"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"},
                 {"type": "error", "message": "Reconnecting... 1/5 (stream disconnected before completion: idle timeout)"},
                 {"type": "item.completed", "item": {"type": "agent_message", "text": "done"}},
                 {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}})
CODEX_FAIL = lines({"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"},
                   {"type": "error", "message": "Reconnecting... 5/5 (stream disconnected before completion)"},
                   {"type": "error", "message": "stream disconnected before completion: stream closed"},
                   {"type": "turn.failed", "error": {"message": "stream disconnected before completion: stream closed"}})
CODEX_LIMIT = lines({"type": "turn.started"}, {"type": "turn.failed", "error": {
    "message": "You’ve hit your usage limit. Visit https://chatgpt.com/codex/settings/usage"}})

AGY_STEP = {"event": "step_update", "step_update": {"step_index": 93, "state": "DONE", "step_type": "tool",
                                                     "tool_name": "run_command"}}
AGY_OK = lines(AGY_STEP, {"event": "result", "result": {"status": "SUCCESS", "num_turns": 1,
                                                        "response": "I have implemented the controller in /app/output."}})
AGY_BLOCKED = lines(AGY_STEP, {"event": "step_update", "step_update": {"step_index": 94, "state": "ACTIVE",
                                                                       "text_delta": "This request was blocked"}},
                    {"event": "result", "result": {
                        "status": "SUCCESS", "num_turns": 1, "duration_seconds": 1662.0,
                        "response": "This request was blocked by Gemini's filters. They can occasionally trigger by "
                                    "mistake on safe coding, security, or biology-related queries. Please try "
                                    "rephrasing your prompt.\n"}})
AGY_ERROR = lines(AGY_STEP, {"event": "result", "result": {"status": "ERROR", "response": "", "error": "quota",
                                                           "finished_reason": "error"}})
AGY_QUOTES = lines({"event": "result", "result": {"status": "SUCCESS", "response": "Done. (Earlier a tool printed "
                                                  "'This request was blocked by Gemini's filters' once.)"}})

DSH_OK = lines({"type": "session", "sessionId": "session-1", "cwd": "/app"},
               {"type": "status", "phase": "turn_start", "turn": 1},
               {"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "completed"}},
               {"type": "final", "text": "done"})
DSH_FAIL = lines({"type": "session", "sessionId": "session-1", "cwd": "/app"},
                 {"type": "status", "phase": "turn_start", "turn": 1},
                 {"type": "status", "phase": "turn_end", "turn": 1, "reason": {"kind": "error", "error": {
                     "message": "DeepSeek Messages stream: invalid cache_read_input_tokens",
                     "code": "MALFORMED_RESPONSE"}}},
                 {"type": "final", "text": ""})
DSH_ERR = lines({"type": "error", "message": "headless-runner: sessionId must not be blank"})


def test_claude_code_ends():
    assert se.classify("claude-code", CLAUDE_OK) is None
    assert se.classify("claude-code", CLAUDE_API).startswith("claude-code result success: API Error: 500")
    assert "session limit" in se.classify("claude-code", CLAUDE_LIMIT)
    assert se.classify("claude-code", CLAUDE_TURNS).startswith("claude-code result error_max_turns")
    assert se.classify("claude-code", "") is None                         # no terminal event: no evidence


def test_codex_ends():
    assert se.classify("codex", CODEX_OK) is None                         # retried streams are no end
    assert se.classify("codex", CODEX_FAIL).startswith("codex turn.failed: stream disconnected")
    assert "usage limit" in se.classify("codex", CODEX_LIMIT)
    assert se.classify("codex", CODEX_FAIL + CODEX_OK) is None            # the last turn decides


def test_antigravity_ends():
    assert se.classify("antigravity", AGY_OK) is None
    assert se.classify("antigravity", AGY_BLOCKED).startswith("antigravity provider block: This request was blocked")
    assert se.classify("antigravity", AGY_ERROR).startswith("antigravity result ERROR: quota")
    assert se.classify("antigravity", AGY_QUOTES) is None                 # only a whole-answer notice counts
    assert se.classify("antigravity", AGY_BLOCKED + AGY_OK) is None       # the run's last result decides


def test_dsh_ends():
    assert se.classify("dsh", DSH_OK) is None
    assert se.classify("dsh", DSH_FAIL) == ("dsh turn_end error: MALFORMED_RESPONSE DeepSeek Messages stream: invalid "
                                            "cache_read_input_tokens")
    assert se.classify("dsh", DSH_ERR).startswith("dsh error: headless-runner")


def test_an_exception_is_an_abnormal_end_and_exit_0_alone_is_not():
    class NonZeroAgentExitCodeError(RuntimeError):
        pass
    assert se.from_exit(NonZeroAgentExitCodeError("exit 1")) == "exit:NonZeroAgentExitCodeError"
    assert se.from_exit(None) is None
    assert se.classify("kimi-code", CLAUDE_API) is None                   # a stream this module cannot read


def test_the_stream_tail_reads_this_runs_part_of_an_appended_stream():
    assert se.tail_command("/logs/agent/x.jsonl", 0).startswith("cat /logs/agent/x.jsonl")
    assert se.tail_command("/logs/agent/x.jsonl", 1200).startswith("tail -c +1201 /logs/agent/x.jsonl")


def test_the_prompt_is_one_text_for_every_harness_and_reason():
    p = wk.prep_prompt(1312.0)
    assert p == wk.prep_prompt(1312.0) and "ended unexpectedly during the preparation" in p
    assert "About 21 minutes of preparation remain" in p and "game time" in p and "Continue" in p
    assert "About 1 minute of" in wk.prep_prompt(61) and "Less than a minute" in wk.prep_prompt(30)
    assert "game time" in wk.prep_prompt(None)
    for reason_word in ("Gemini", "filter", "error", "crash", "API"):
        assert reason_word not in p, reason_word                          # neutral: no reason, no vendor


def test_settings():
    class A:
        _wake = None
    assert wk.prep_settings(A())["prep_wakes"] == 1                       # on by default
    A._wake = {"on": []}                                                  # a turn-based task: no review wakes
    assert wk.prep_settings(A())["prep_wakes"] == 1 and wk.settings(A()) is None
    A._wake = {"prep_wakes": 0.0}                                         # wake_prep_wakes=0 (a seat kwarg)
    assert wk.prep_settings(A()) is None
    A._wake = False
    assert wk.prep_settings(A()) is None
    kw = {"wake_prep_wakes": "2", "x": 1}
    assert wk.pop_kwargs(kw) == {"prep_wakes": 2.0} and kw == {"x": 1}


# ------------------------------------------------------------------ the lifecycle on a fake seat
class Result:
    def __init__(self, stdout):
        self.stdout = stdout


class PrepSeat:
    """A fake seat: `game status` answers the scripted phase (prepare until `kick_at` s after the start, then running;
    over at `over_at`), with deadlines; the adapter's stream file is `stream` (a str, read with cat / tail); records
    and exit notes are collected; wake_watch reports the match over at once."""

    END_STREAM = None

    def __init__(self, kick_at=5.0, over_at=6.0, prep_left=1500.0, wake=None, stream=None):
        self.t0 = time.monotonic()
        self.kick_at, self.over_at, self.prep_left = kick_at, over_at, prep_left
        self._wake = {"check_s": 0.02, **(wake or {})}
        self.stream = stream or ""
        self.cmds, self.records, self.exits = [], [], []

    def phase(self):
        t = time.monotonic() - self.t0
        return "over" if t >= self.over_at else ("running" if t >= self.kick_at else "prepare")

    async def exec_as_agent(self, environment, command, timeout_sec=None):
        self.cmds.append(command)
        if command == ss.STATUS_COMMAND:
            ph = self.phase()
            left = max(0.0, self.prep_left - (time.monotonic() - self.t0)) if ph == "prepare" else None
            return Result(json.dumps({"phase": ph, "done": ph == "over", "ready": {"A": False},
                                      "deadlines": {"prepare_left_s": left, "match_left_s": None}}))
        if "wake_watch.py" in command and command.startswith("python3"):
            while self.phase() != "over":
                await asyncio.sleep(0.02)
            return Result(json.dumps({"why": "over", "seat": "A"}) + "\n")
        if command.startswith("stat -c %s"):
            return Result(f"{len(self.stream.encode())}\n")
        if command.startswith(("cat ", "tail -c +")):
            off = int(command.split("+", 1)[1].split()[0]) - 1 if command.startswith("tail -c +") else 0
            return Result(self.stream.encode()[off:].decode())
        if command.startswith("grep -c"):
            return Result("7\n")
        if "harness_wakes.jsonl" in command:
            self.records.append(json.loads(shlex.split(command.split("printf '%s\\n' ", 1)[1].split(" >> ")[0])[0]))
        if "harness_exits.jsonl" in command:
            self.exits.append(json.loads(shlex.split(command.split("printf '%s\\n' ", 1)[1].split(" >> ")[0])[0]))
        return Result("")


async def ends(seconds, fail=None, seat=None, append=""):
    await asyncio.sleep(seconds)
    if seat is not None and append:
        seat.stream += append
    if fail:
        raise fail


class NonZeroAgentExitCodeError(RuntimeError):
    pass


def _run(seat, first, rerun_s=0.05, rerun_fail=None, rerun_append="", env=None, timeout=15):
    prompts = []

    async def rerun(prompt):
        prompts.append(prompt)
        await ends(rerun_s, rerun_fail, seat, rerun_append)
    err = None
    try:
        asyncio.run(asyncio.wait_for(ss.run_seat(seat, env, first, rerun=rerun), timeout))
    except Exception as exc:  # noqa: BLE001
        err = exc
    return prompts, err


class Holding:
    holds_seat = True


def test_an_abnormal_exit_in_the_preparation_is_woken_once():
    for env in (None, Holding()):
        s = PrepSeat(kick_at=0.6, over_at=0.9)
        prompts, err = _run(s, ends(0.05, NonZeroAgentExitCodeError("exit 1")), env=env)
        assert len(prompts) == 1 and "ended unexpectedly during the preparation" in prompts[0], prompts
        assert "About 24 minutes of preparation remain" in prompts[0], prompts[0]
        assert isinstance(err, NonZeroAgentExitCodeError), err           # the first error is kept (as for wakes)
        r = [x for x in s.records if x["why"] == "prepare"]
        assert len(r) == 1 and r[0]["n"] == 1 and r[0]["reason"] == "exit:NonZeroAgentExitCodeError", s.records
        assert r[0]["prepare_left_s"] > 1400 and r[0]["exit"] == "normal" and r[0]["end"] >= r[0]["start"], r
        assert "_base" not in r[0] and r[0]["calls"] == 0, r
        assert s.exits[0]["end"] == "abnormal" and s.exits[0]["woken"] == "prepare", s.exits
        assert s.exits[1]["end"] == "normal" and "woken" not in s.exits[1], s.exits


def test_an_exit_0_with_a_provider_block_in_the_stream_is_woken():
    """GEMRERUN 11-05 (agy, exit code 0): only the stream tells; an appended stream is read from this run's start."""
    s = PrepSeat(kick_at=0.6, over_at=0.9, stream=AGY_OK)                # an earlier run's normal end in the file
    s.END_STREAM = ("/logs/agent/antigravity.jsonl", "antigravity", True)
    prompts, err = _run(s, ends(0.05, None, s, AGY_BLOCKED), rerun_append=AGY_OK)
    assert err is None and len(prompts) == 1, (prompts, err)
    r = [x for x in s.records if x["why"] == "prepare"][0]
    assert r["reason"].startswith("antigravity provider block") and r["exit"] == "normal", r
    assert [e["end"] for e in s.exits] == ["abnormal", "normal"], s.exits


def test_a_normal_end_in_the_preparation_is_not_woken():
    s = PrepSeat(kick_at=0.4, over_at=0.6, stream=CLAUDE_OK)
    s.END_STREAM = ("/logs/agent/claude-code.txt", "claude-code", False)
    prompts, err = _run(s, ends(0.05))
    assert prompts == [] and err is None and not s.records, (prompts, s.records)
    assert s.exits[0]["end"] == "normal" and s.exits[0]["reason"] is None, s.exits


def test_an_abnormal_end_after_the_kick_off_is_not_woken_for_the_preparation():
    s = PrepSeat(kick_at=0.0, over_at=0.5, stream=CODEX_FAIL)
    s.END_STREAM = ("/logs/agent/codex.txt", "codex", False)
    prompts, err = _run(s, ends(0.1, NonZeroAgentExitCodeError("exit 1")))
    assert prompts == [] and not any(r["why"] == "prepare" for r in s.records), (prompts, s.records)
    assert s.exits[0]["end"] == "abnormal" and "woken" not in s.exits[0], s.exits


def test_once_per_match():
    """The woken session ends abnormally again, still in the preparation: no second preparation wake."""
    s = PrepSeat(kick_at=0.8, over_at=1.0, stream="")
    s.END_STREAM = ("/logs/agent/dsh.jsonl", "dsh", True)
    prompts, err = _run(s, ends(0.05, None, s, DSH_FAIL), rerun_append=DSH_FAIL)
    assert len(prompts) == 1, prompts
    r = [x for x in s.records if x["why"] == "prepare"]
    assert len(r) == 1 and r[0]["exit"].startswith("dsh turn_end error"), r
    assert [e["end"] for e in s.exits] == ["abnormal", "abnormal"] and "woken" not in s.exits[1], s.exits
    s2 = PrepSeat(kick_at=0.8, over_at=1.0, wake={"prep_wakes": 2})        # a task may allow more
    prompts, _ = _run(s2, ends(0.05, NonZeroAgentExitCodeError("x")), rerun_fail=NonZeroAgentExitCodeError("y"))
    assert len(prompts) == 2 and [r["n"] for r in s2.records if r["why"] == "prepare"] == [1, 2], s2.records


def test_too_little_preparation_left_or_waking_off():
    s = PrepSeat(kick_at=0.4, over_at=0.6, prep_left=5.0)                # below prep_min_left_s (10 s)
    prompts, _ = _run(s, ends(0.05, NonZeroAgentExitCodeError("x")))
    assert prompts == [], prompts
    for off in (False, {"prep_wakes": 0}):
        s = PrepSeat(kick_at=0.4, over_at=0.6, wake=None)
        s._wake = off
        prompts, _ = _run(s, ends(0.05, NonZeroAgentExitCodeError("x")))
        assert prompts == [], (off, prompts)


def test_a_woken_session_still_running_at_match_end_is_reclaimed_and_recorded():
    s = PrepSeat(kick_at=0.2, over_at=0.4)
    t = time.monotonic()
    prompts, _ = _run(s, ends(0.05, NonZeroAgentExitCodeError("x")), rerun_s=30)
    assert len(prompts) == 1 and time.monotonic() - t < 10
    r = [x for x in s.records if x["why"] == "prepare"]
    assert len(r) == 1 and r[0]["stopped"] == "reclaimed", r
    assert any(c.startswith("kill -TERM -1") for c in s.cmds)               # the reclaim, as for the first session


def test_review_wakes_number_on_after_the_preparation_wake():
    """A woken session that ends normally after the kick-off: the review / full-time wakes go on as before, numbered
    after the preparation wake (the transcripts' .before-wake-<n> copies never collide)."""
    s = PrepSeat(kick_at=0.3, over_at=0.8)
    over = {"why": "over", "seat": "A", "post_match": {"text": "Write /app/output/controller.toml.", "left_s": 0.2}}
    orig = s.exec_as_agent

    async def exec_as_agent(environment, command, timeout_sec=None):
        if "wake_watch.py" in command and command.startswith("python3"):
            s.cmds.append(command)
            while s.phase() != "over":
                await asyncio.sleep(0.02)
            return Result(json.dumps(over) + "\n")
        return await orig(environment, command, timeout_sec)
    s.exec_as_agent = exec_as_agent
    prompts, _ = _run(s, ends(0.05, NonZeroAgentExitCodeError("x")), rerun_s=0.5)
    assert [r["why"] for r in s.records] == ["prepare", "full_time"] and [r["n"] for r in s.records] == [1, 2], \
        s.records
    keeps = [c for c in s.cmds if ".before-wake-" in c]
    assert "before-wake-1" in keeps[0] and "before-wake-2" in keeps[1], keeps


# ------------------------------------------------------------------ the adapters declare their streams
def test_adapters_declare_their_streams():
    try:
        import harbor  # noqa: F401
    except ImportError:
        print("     (skipped: harbor does not import here; run with the pinned fork's interpreter)")
        return
    sys.path.insert(0, str(HERE.parent.parent))
    from players.harnesses import (antigravity_think, claude_think, codex_azure_think, codex_chatgpt_think,  # noqa: PLC0415
                                   codex_openrouter, dsh_think, stub_wake)
    want = {claude_think.ClaudeThink: ("claude-code", False), codex_chatgpt_think.CodexChatGPTThink: ("codex", False),
            codex_openrouter.CodexOpenRouter: ("codex", False), codex_azure_think.CodexAzureThink: ("codex", False),
            antigravity_think.AntigravityThink: ("antigravity", True), dsh_think.DshThink: ("dsh", True),
            stub_wake.StubWake: ("antigravity", True)}
    for cls, (kind, appended) in want.items():
        st = se.stream_of(cls)
        assert st is not None and st[1:] == (kind, appended) and st[0].startswith("/logs/agent/"), (cls, st)
    assert dsh_think.DshThink.END_STREAM[0] == dsh_think.OUTPUT
    # appended streams are appended by the adapters' own commands (`tee -a`): this run's part starts at the offset
    assert "tee -a /logs/agent/antigravity.jsonl" in (HERE / "antigravity_think.py").read_text()
    assert "| tee -a {OUTPUT}" in (HERE / "dsh_think.py").read_text()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, repr(exc))
    n = sum(1 for k in globals() if k.startswith("test_"))
    print(f"{n - fails}/{n} passed")
    sys.exit(1 if fails else 0)
