"""Offline tests of the preparation wake (wake.py prep_settings / prep_prompt, session_end.py, seat_session.py
run_seat / harness_only): a seat whose harness session ends while the match is still in its preparation is woken again
on its session: after an abnormal end (a provider's content / safety block included), and after a normal end while its
seat has not sent `game start`; never after the kick-off, and within the limits (prep_wakes, prep_min_gap_s,
prep_min_left_s).
  * per harness, a fake end of each kind (session_end.py): Claude Code, Codex, Antigravity (agy), DeepSeek Harness;
    the terminal events are the pinned versions' real forms (claude-code.txt, codex.txt, antigravity.jsonl of
    a real run: exit code 0 after "This request was blocked by Gemini's filters", the session's answers joined into
    one response, the block notices' times in agy's trajectory; dsh.jsonl);
  * run_seat on a fake seat: a normal end before the seat started -> woken; after it started -> not; an abnormal end
    (exit, or stream only) -> woken, started or not; the block notices recorded with the exit (count, time); the same
    prompt for every harness and reason, with no hint on how to play; the cap, the minimum gap, the last minute;
    after the kick-off -> none (the review wakes as before); off with the wake settings; the backend that holds the
    seat too;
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
    assert se.blocks("claude-code", CLAUDE_API) == []                     # no known block notice in this stream


def test_codex_ends():
    assert se.classify("codex", CODEX_OK) is None                         # retried streams are no end
    assert se.classify("codex", CODEX_FAIL).startswith("codex turn.failed: stream disconnected")
    assert "usage limit" in se.classify("codex", CODEX_LIMIT)
    assert se.classify("codex", CODEX_FAIL + CODEX_OK) is None            # the last turn decides


# the run of a real failure: the session's answers joined into one response, the last of them the block notice (two
# block notices: steps 169 and 171, the second streamed in pieces); agy then ends the session with exit code 0
NOTICE = ("This request was blocked by Gemini's filters. They can occasionally trigger by mistake on safe coding, "
          "security, or biology-related queries. Please try rephrasing your prompt.\n")
AGY_JOINED = lines(
    {"event": "step_update", "step_update": {"step_index": 167, "state": "DONE", "step_type": "agent_response",
                                             "text_delta": "I have started the smoke test and will wait for it.\n"}},
    {"event": "step_update", "step_update": {"step_index": 168, "state": "DONE", "step_type": "tool",
                                             "tool_name": "run_command", "duration_seconds": 202.1}},
    {"event": "step_update", "step_update": {"step_index": 169, "state": "DONE", "step_type": "agent_response",
                                             "text_delta": NOTICE, "duration_seconds": 8.3}},
    {"event": "step_update", "step_update": {"step_index": 170, "state": "DONE", "step_type": "system_message"}},
    {"event": "step_update", "step_update": {"step_index": 171, "state": "ACTIVE", "step_type": "agent_response",
                                             "text_delta": NOTICE[:48]}},
    {"event": "step_update", "step_update": {"step_index": 171, "state": "DONE", "step_type": "agent_response",
                                             "text_delta": NOTICE[48:], "duration_seconds": 28.3}},
    {"event": "result", "result": {"status": "SUCCESS", "num_turns": 1, "duration_seconds": 1666.8,
                                   "response": "I have reviewed the rules and started the smoke test.\nI will wait "
                                               "for it to finish.\n" + NOTICE + NOTICE}})
AGY_TRAJECTORY = "\n".join(json.dumps(x) for x in (
    {"step_index": 169, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
     "created_at": "2026-11-06T04:12:55Z", "content": NOTICE},
    {"step_index": 171, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
     "created_at": "2026-11-06T04:16:01Z", "content": NOTICE})) + "\n"
# a block in the middle of a session that went on and ended normally
AGY_BLOCK_THEN_OK = lines(
    {"event": "step_update", "step_update": {"step_index": 5, "state": "DONE", "step_type": "agent_response",
                                             "text_delta": NOTICE}},
    {"event": "step_update", "step_update": {"step_index": 7, "state": "DONE", "step_type": "agent_response",
                                             "text_delta": "Deployed; `game start` sent."}},
    {"event": "result", "result": {"status": "SUCCESS", "response": NOTICE + "Deployed; `game start` sent.\n"}})


def test_antigravity_ends():
    assert se.classify("antigravity", AGY_OK) is None
    assert se.classify("antigravity", AGY_BLOCKED).startswith("antigravity provider block: This request was blocked")
    assert se.classify("antigravity", AGY_ERROR).startswith("antigravity result ERROR: quota")
    assert se.classify("antigravity", AGY_QUOTES) is None                 # only a whole-answer notice counts
    assert se.classify("antigravity", AGY_BLOCKED + AGY_OK) is None       # the run's last result decides
    # the real form: the notice is the last answer of a joined response -> abnormal (a retryable block)
    assert se.classify("antigravity", AGY_JOINED).startswith("antigravity provider block: This request was blocked")
    assert se.classify("antigravity", AGY_BLOCK_THEN_OK) is None          # the session went on: a normal end


def test_block_notices_are_counted_with_their_times():
    assert se.blocks("antigravity", AGY_JOINED) == [{"step": 169, "at": None}, {"step": 171, "at": None}]
    times = se.step_times("antigravity", AGY_TRAJECTORY)
    b = se.blocks("antigravity", AGY_JOINED, times)
    assert [x["step"] for x in b] == [169, 171] and b[1]["at"] - b[0]["at"] == 186.0, b
    assert se.blocks("antigravity", AGY_BLOCK_THEN_OK) == [{"step": 5, "at": None}]
    assert se.blocks("antigravity", AGY_OK) == [] and se.blocks("antigravity", AGY_QUOTES) == []
    assert se.times_command("/logs/agent/t.jsonl").startswith("grep -F 'This request was blocked' /logs/agent/t.jsonl")

    class A:
        STEP_TIMES = ("/logs/agent/antigravity-cli.trajectory.jsonl", "antigravity")
    assert se.times_of(A()) == A.STEP_TIMES and se.times_of(object()) is None


ZCODE_OK = "\n".join([
    '{"type":"turn.started","payload":{"turnNumber":0},"sessionId":"sess_4ba3"}',
    '{"type":"model.streaming","payload":{},"sessionId":"sess_4ba3"}',
    '{"type":"turn.completed","payload":{"response":"ready"},"sessionId":"sess_4ba3"}',
    '{"type":"result","sessionId":"sess_4ba3","response":"ready"}'])
# ZCode 3.17.2 on the self-hosted GLM before the proxy's enabled_no_budget repair (11-06 smoke): exit 1
ZCODE_FAIL = "\n".join([
    '{"type":"turn.started","payload":{"turnNumber":0},"sessionId":"sess_c949"}',
    '{"type":"turn.failed","payload":{"error":{"type":"unknown_error","code":"invalid_model_request",'
    '"message":"Provider rejected the model request."}},"sessionId":"sess_c949"}'])


def test_zcode_ends():
    assert se.classify("zcode", ZCODE_OK) is None
    assert se.classify("zcode", ZCODE_FAIL) == ("zcode turn.failed: invalid_model_request Provider rejected the model "
                                                "request.")
    assert se.classify("zcode", ZCODE_FAIL + "\n" + ZCODE_OK) is None          # a later turn completed (resume)
    assert se.classify("zcode", '{"type":"turn.started"}') is None             # cut off: the exit decides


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


def test_the_status_view_tells_whether_this_seat_started():
    rt = {"phase": "prepare", "done": False, "ready": {"A": False, "B": True}, "deadlines": {"prepare_left_s": 900}}
    assert ss.status_view(json.dumps(rt), "A")["started"] is False
    assert ss.status_view(json.dumps(rt), "B")["started"] is True
    assert ss.status_view(json.dumps(rt))["started"] is None              # the seat not known: not told
    tb = {"state": {"seat": "A", "phase": "prepare", "turn": "start", "done": False}, "deadlines": {}}
    assert ss.status_view(json.dumps(tb))["started"] is False
    tb["state"]["turn"] = "waiting for the opponent to start"
    assert ss.status_view(json.dumps(tb), "A")["started"] is True
    assert ss.status_view(json.dumps(tb), "B")["started"] is None         # another seat's reply


def test_the_prompt_is_one_text_for_every_harness_and_reason():
    p = wk.prep_prompt(1312.0, False)
    assert p == wk.prep_prompt(1312.0, False) and "Your session ended during the preparation" in p
    assert "About 21 minutes of preparation remain" in p and "game time" in p and "Continue" in p
    assert "has not sent `game start` yet" in p and "deploy your program" in p and "no-show" in p
    assert "already sent `game start`" in wk.prep_prompt(1312.0, True)
    assert "If your seat has not sent `game start`" in wk.prep_prompt(1312.0, None)
    assert "About 1 minute of" in wk.prep_prompt(61) and "Less than a minute" in wk.prep_prompt(30)
    assert "game time" in wk.prep_prompt(None)
    for q in (p, wk.prep_prompt(1312.0, True), wk.prep_prompt(None)):
        low = q.lower()
        for reason_word in ("gemini", "filter", "error", "crash", "api", "block", "unexpected", "safety"):
            assert reason_word not in low, reason_word                    # neutral: no reason, no vendor
        for hint in ("train", "policy", "reward", "walk", "kick", "simulat", "strategy", "gpu", "faster", "natural"):
            assert hint not in low, hint                                  # never how to play


def test_settings():
    class A:
        _wake = None
    s = wk.prep_settings(A())
    assert s["prep_wakes"] == 8 and s["prep_min_gap_s"] == 60.0 and s["prep_min_left_s"] == 60.0, s   # on by default
    A._wake = {"on": []}                                                  # a turn-based task: no review wakes
    assert wk.prep_settings(A())["prep_wakes"] == 8 and wk.settings(A()) is None
    A._wake = {"prep_wakes": 0.0}                                         # wake_prep_wakes=0 (a seat kwarg)
    assert wk.prep_settings(A()) is None
    A._wake = {"prep_min_gap_s": "x", "prep_min_left_s": -5}
    assert wk.prep_settings(A())["prep_min_gap_s"] == 60.0 and wk.prep_settings(A())["prep_min_left_s"] == 0.0
    A._wake = False
    assert wk.prep_settings(A()) is None
    kw = {"wake_prep_wakes": "2", "wake_prep_min_gap_s": "30", "x": 1}
    assert wk.pop_kwargs(kw) == {"prep_wakes": 2.0, "prep_min_gap_s": 30.0} and kw == {"x": 1}


# ------------------------------------------------------------------ the lifecycle on a fake seat
class Result:
    def __init__(self, stdout):
        self.stdout = stdout


class PrepSeat:
    """A fake seat "A": `game status` answers the scripted phase (prepare until `kick_at` s after the start, then
    running; over at `over_at`), with deadlines and the seat's start (`started`: a bool, or a callable of the
    elapsed time); SEAT_COMMAND names the seat (`seat`; None: unknown); the adapter's stream file is `stream` (a str,
    read with cat / tail), its STEP_TIMES file `trajectory`; records and exit notes are collected; wake_watch reports
    the match over at once. Default limits for the tests: no gap, 10 s minimum left."""

    END_STREAM = None
    STEP_TIMES = None

    def __init__(self, kick_at=5.0, over_at=6.0, prep_left=1500.0, wake=None, stream=None, started=False, seat="A"):
        self.t0 = time.monotonic()
        self.kick_at, self.over_at, self.prep_left = kick_at, over_at, prep_left
        self._wake = {"check_s": 0.02, "prep_min_gap_s": 0, "prep_min_left_s": 10, **(wake or {})}
        self.stream = stream or ""
        self.trajectory = ""
        self.started, self.seat = started, seat
        self.cmds, self.records, self.exits = [], [], []

    def phase(self):
        t = time.monotonic() - self.t0
        return "over" if t >= self.over_at else ("running" if t >= self.kick_at else "prepare")

    async def exec_as_agent(self, environment, command, timeout_sec=None):
        self.cmds.append(command)
        if command == ss.STATUS_COMMAND:
            ph = self.phase()
            left = max(0.0, self.prep_left - (time.monotonic() - self.t0)) if ph == "prepare" else None
            st = self.started(time.monotonic() - self.t0) if callable(self.started) else self.started
            return Result(json.dumps({"phase": ph, "done": ph == "over", "ready": {"A": bool(st), "B": False},
                                      "deadlines": {"prepare_left_s": left, "match_left_s": None}}))
        if command == ss.SEAT_COMMAND:
            return Result(json.dumps({"seat": self.seat}) + "\n" if self.seat else "")
        if command.startswith("grep -F"):
            return Result(self.trajectory)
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

    def preps(self):
        return [x for x in self.records if x["why"] == "prepare"]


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
        prompts.append((time.monotonic(), prompt))
        await ends(rerun_s, rerun_fail, seat, rerun_append)
    err = None
    try:
        asyncio.run(asyncio.wait_for(ss.run_seat(seat, env, first, rerun=rerun), timeout))
    except Exception as exc:  # noqa: BLE001
        err = exc
    seat.wake_times = [t for t, _ in prompts]
    return [p for _, p in prompts], err


class Holding:
    holds_seat = True


def test_a_normal_end_before_the_start_is_woken():
    """The rehearsal's failure: the session ended normally (exit 0, the model ended its turn) with no `game start`
    sent and most of the preparation left: woken, on both lifecycles, until the seat starts."""
    for env in (None, Holding()):
        s = PrepSeat(kick_at=0.6, over_at=0.9, stream=CLAUDE_OK, started=lambda t: t > 0.2)
        s.END_STREAM = ("/logs/agent/claude-code.txt", "claude-code", False)
        prompts, err = _run(s, ends(0.05), rerun_s=0.25, env=env)
        assert err is None and len(prompts) == 1, (prompts, err)
        assert "has not sent `game start` yet" in prompts[0] and "About 24 minutes" in prompts[0], prompts[0]
        r = s.preps()
        assert len(r) == 1 and r[0]["reason"] == ss.NORMAL_BEFORE_START and r[0]["started"] is False, r
        assert r[0]["exit"] == "normal" and "_base" not in r[0], r
        assert s.exits[0] == {**s.exits[0], "end": "normal", "woken": "prepare", "phase": "prepare",
                              "started": False}, s.exits
        assert "woken" not in s.exits[1] and s.exits[1]["started"] is True, s.exits   # started meanwhile: no more


def test_a_normal_end_after_the_start_is_not_woken():
    for env in (None, Holding()):
        s = PrepSeat(kick_at=0.4, over_at=0.6, stream=CLAUDE_OK, started=True)
        s.END_STREAM = ("/logs/agent/claude-code.txt", "claude-code", False)
        prompts, err = _run(s, ends(0.05), env=env)
        assert prompts == [] and err is None and not s.preps(), (prompts, s.records)
        assert s.exits[0]["end"] == "normal" and s.exits[0]["reason"] is None and s.exits[0]["started"] is True, \
            s.exits


def test_a_normal_end_with_the_seat_unknown_is_woken_with_the_if_form():
    s = PrepSeat(kick_at=0.4, over_at=0.6, started=True, seat=None)        # status' `ready` cannot be read
    prompts, _ = _run(s, ends(0.05), rerun_s=1.0)
    assert len(prompts) == 1 and "If your seat has not sent `game start`" in prompts[0], prompts


def test_an_abnormal_exit_in_the_preparation_is_woken_started_or_not():
    for env in (None, Holding()):
        for started in (False, True):
            s = PrepSeat(kick_at=0.6, over_at=0.9, started=started, wake={"prep_wakes": 1})
            prompts, err = _run(s, ends(0.05, NonZeroAgentExitCodeError("exit 1")), env=env)
            assert len(prompts) == 1 and "Your session ended during the preparation" in prompts[0], prompts
            assert isinstance(err, NonZeroAgentExitCodeError), err       # the first error is kept (as for wakes)
            r = s.preps()
            assert len(r) == 1 and r[0]["n"] == 1 and r[0]["reason"] == "exit:NonZeroAgentExitCodeError", s.records
            assert r[0]["prepare_left_s"] > 1400 and r[0]["end"] >= r[0]["start"], r
            assert r[0]["calls"] == 0 and r[0]["started"] is started, r
            assert s.exits[0]["end"] == "abnormal" and s.exits[0]["woken"] == "prepare", s.exits


def test_a_provider_block_with_exit_0_is_woken_and_recorded():
    """agy, exit code 0, the real form (the notice the last of the joined answers): a retryable block -> woken; the
    exit note carries the block notices with their times (agy's trajectory); an appended stream is read from this
    run's start."""
    s = PrepSeat(kick_at=0.6, over_at=0.9, stream=AGY_OK)                # an earlier run's normal end in the file
    s.END_STREAM = ("/logs/agent/antigravity.jsonl", "antigravity", True)
    s.STEP_TIMES = ("/logs/agent/antigravity-cli.trajectory.jsonl", "antigravity")
    s.started = True                                                      # abnormal: woken even after the start
    s.trajectory = AGY_TRAJECTORY
    prompts, err = _run(s, ends(0.05, None, s, AGY_JOINED), rerun_append=AGY_OK)
    assert err is None and len(prompts) == 1, (prompts, err)
    r = s.preps()[0]
    assert r["reason"].startswith("antigravity provider block") and r["exit"] == "normal", r
    assert [e["end"] for e in s.exits] == ["abnormal", "normal"], s.exits
    b = s.exits[0]["provider_blocks"]
    assert [x["step"] for x in b] == [169, 171] and all(isinstance(x["at"], float) for x in b), b
    assert "provider_blocks" not in s.exits[1], s.exits                   # the woken session had none


def test_a_block_inside_a_session_that_went_on_is_recorded_without_a_wake():
    s = PrepSeat(kick_at=0.4, over_at=0.6, stream="", started=True)
    s.END_STREAM = ("/logs/agent/antigravity.jsonl", "antigravity", True)
    prompts, _ = _run(s, ends(0.05, None, s, AGY_BLOCK_THEN_OK))
    assert prompts == [] and s.exits[0]["end"] == "normal", (prompts, s.exits)
    assert s.exits[0]["provider_blocks"] == [{"step": 5, "at": None}], s.exits


def test_an_end_after_the_kick_off_is_not_woken_for_the_preparation():
    for fail in (None, NonZeroAgentExitCodeError("exit 1")):
        s = PrepSeat(kick_at=0.0, over_at=0.5, stream=CODEX_FAIL)
        s.END_STREAM = ("/logs/agent/codex.txt", "codex", False)
        prompts, err = _run(s, ends(0.1, fail))
        assert prompts == [] and not s.preps(), (prompts, s.records)
        assert s.exits[0]["end"] == "abnormal" and "woken" not in s.exits[0], s.exits
        assert s.exits[0]["phase"] == "running", s.exits


def test_at_most_prep_wakes_per_match():
    """Every woken session ends again (normally, never started; abnormally): woken until the cap, then not."""
    for env in (None, Holding()):
        s = PrepSeat(kick_at=1.2, over_at=1.4, wake={"prep_wakes": 3})
        prompts, _ = _run(s, ends(0.05), rerun_s=0.05, env=env)
        assert len(prompts) == 3 and [r["n"] for r in s.preps()] == [1, 2, 3], s.records
        assert [("woken" in e) for e in s.exits] == [True, True, True, False], s.exits
    s = PrepSeat(kick_at=0.8, over_at=1.0, stream="")
    s.END_STREAM = ("/logs/agent/dsh.jsonl", "dsh", True)
    s._wake["prep_wakes"] = 1
    prompts, err = _run(s, ends(0.05, None, s, DSH_FAIL), rerun_append=DSH_FAIL)
    assert len(prompts) == 1, prompts
    r = s.preps()
    assert len(r) == 1 and r[0]["exit"].startswith("dsh turn_end error"), r
    assert [e["end"] for e in s.exits] == ["abnormal", "abnormal"] and "woken" not in s.exits[1], s.exits


def test_the_minimum_gap_between_sessions():
    """A session that ends at once waits for the rest of the gap (from its own start) before it is woken."""
    for env in (None, Holding()):
        s = PrepSeat(kick_at=1.5, over_at=1.7, wake={"prep_wakes": 3, "prep_min_gap_s": 0.4})
        t0 = time.monotonic()
        prompts, _ = _run(s, ends(0.02), rerun_s=0.02, env=env)
        ts = [t0] + s.wake_times
        assert len(prompts) == 3, prompts
        assert all(b - a >= 0.38 for a, b in zip(ts, ts[1:])), [round(b - a, 3) for a, b in zip(ts, ts[1:])]
    s = PrepSeat(kick_at=0.3, over_at=0.5, wake={"prep_min_gap_s": 5})   # the match ends inside the gap: no wake
    t = time.monotonic()
    prompts, _ = _run(s, ends(0.02))
    assert prompts == [] and time.monotonic() - t < 4, prompts


def test_never_in_the_last_minutes_or_with_waking_off():
    s = PrepSeat(kick_at=0.4, over_at=0.6, prep_left=30.0, wake={"prep_min_left_s": 60})
    prompts, _ = _run(s, ends(0.05, NonZeroAgentExitCodeError("x")))
    assert prompts == [], prompts
    s = PrepSeat(kick_at=0.4, over_at=0.6, prep_left=30.0)
    s._wake = {"check_s": 0.02, "prep_min_gap_s": 0}                     # the default: 60 s
    prompts, _ = _run(s, ends(0.05))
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
    r = s.preps()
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
                                   codex_openrouter, dsh_think, stub_wake, zcode_think)
    want = {claude_think.ClaudeThink: ("claude-code", False), codex_chatgpt_think.CodexChatGPTThink: ("codex", False),
            codex_openrouter.CodexOpenRouter: ("codex", False), codex_azure_think.CodexAzureThink: ("codex", False),
            antigravity_think.AntigravityThink: ("antigravity", True), dsh_think.DshThink: ("dsh", True),
            stub_wake.StubWake: ("antigravity", True), zcode_think.ZCodeThink: ("zcode", True)}
    for cls, (kind, appended) in want.items():
        st = se.stream_of(cls)
        assert st is not None and st[1:] == (kind, appended) and st[0].startswith("/logs/agent/"), (cls, st)
    assert dsh_think.DshThink.END_STREAM[0] == dsh_think.OUTPUT
    assert se.times_of(antigravity_think.AntigravityThink) == ("/logs/agent/antigravity-cli.trajectory.jsonl",
                                                               "antigravity")
    # every resumable harness goes through the shared lifecycle with a rerun (the preparation wake is not per vendor)
    from players.harnesses import kimi_think, native_think  # noqa: PLC0415
    assert issubclass(kimi_think.KimiThink, native_think.SeatThink)
    for f in ("claude_think.py", "codex_chatgpt_think.py", "codex_openrouter.py", "codex_azure_think.py",
              "native_think.py"):
        assert "rerun=lambda prompt" in (HERE / f).read_text(), f
    # appended streams are appended by the adapters' own commands (`tee -a`): this run's part starts at the offset
    assert "tee -a /logs/agent/antigravity.jsonl" in (HERE / "antigravity_think.py").read_text()
    assert "| tee -a {OUTPUT}" in (HERE / "dsh_think.py").read_text()
    assert "| tee -a {OUTPUT}" in (HERE / "zcode_think.py").read_text()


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
