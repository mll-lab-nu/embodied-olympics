#!/usr/bin/env python3
"""minish: a minimal shell agent (FWTEST2 test harness; fw_pattern_1020.md §4, generality acceptance 2).

The whole harness is one loop: send the conversation to the model -> run each `bash` call the model makes, one shell
command at a time, in the seat -> append the command's output -> ask again. It stops when the model answers without a
tool call (or a step / wall-clock budget runs out). Programs it started in the background keep running after it exits:
the seat stays in the match (players/harnesses/seat_session.py), as for every other harness.

Model access: the OpenAI Responses API, streamed, at MINISH_URL (the seat's metering proxy, through the model guard):
no credential in the seat, only a placeholder bearer. The conversation is sent whole every time (store=false; the
reasoning items come back encrypted and are passed back as they are).

Process name: the adapter starts this file through a symlink to python3 named `minish`, so `minish` is argv[0] of this
process (/proc/<pid>/cmdline) and the commands it runs (`bash -lc CMD` children) end their process walk at the
agent's shell (core/client.py, shell marker "minish" in players/adapters.toml).

Configuration (environment; the adapter sets the first four):
  MINISH_URL            Responses API base, e.g. http://127.0.0.1:18081/v1 (POST <URL>/responses)
  MINISH_MODEL          the model name sent on the wire (the seat's model lock admits it)
  MINISH_KEY            the bearer sent (a placeholder: the proxy holds the real credential)
  MINISH_EFFORT         reasoning effort ("" = none sent; default medium)
  MINISH_LOG            the JSONL transcript (default /logs/agent/minish.txt)
  MINISH_SESSION        the session file (the whole conversation, rewritten after every step; "" = none). With
                        --resume the agent continues the conversation it holds: the earlier instruction and steps
                        (their encrypted reasoning items left out), then this match's instruction as a new user
                        message (the persistent format's resume policy `last`)
  MINISH_CWD            where the commands run (default /app/output)
  MINISH_MAX_STEPS      model calls at most (default 100000)
  MINISH_WALL_S         wall-clock budget in seconds (default 0: none)
  MINISH_CMD_TIMEOUT    default timeout of one command in s (default 600; the model may ask for up to 3600)
  MINISH_MAX_OUTPUT     characters of one command's output kept, head and tail (default 10000)
  MINISH_CONTEXT_CHARS  older steps are dropped from the request above this size (default 1500000)
  MINISH_RETRIES        retries of one model call after a transient failure (default 8; waits MINISH_BACKOFF_S,
                        default 5 s, doubling up to 300 s)
  MINISH_READ_TIMEOUT_S socket timeout while a response streams (default 900)

Standard library only (python >= 3.8).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

VERSION = "1"
SYSTEM = ("You work inside a Linux container through one tool, `bash`, which runs one shell command (working directory "
          "{cwd}) and returns its exit code and output. Call it as often as you need, one command per call. Programs you "
          "start in the background keep running. When you answer without a tool call, your session ends; anything you "
          "started keeps running.")
BASH_TOOL = {
    "type": "function", "name": "bash",
    "description": "Run one shell command with bash in the container and return its exit code and combined output.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["command"],
                   "properties": {"command": {"type": "string", "description": "The command (bash syntax)."},
                                  "timeout": {"type": "integer",
                                              "description": "Seconds before the command is killed (default 600, "
                                                             "at most 3600)."}}},
}
TRANSIENT = (408, 409, 429, 500, 502, 503, 504)
CONTEXT_WORDS = ("context_length", "maximum context", "context window", "too many tokens", "input is too long")


def env_num(name, default):
    try:
        return type(default)(os.environ.get(name, "") or default)
    except ValueError:
        return default


class Log:
    """The JSONL transcript; every line carries a timestamp."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def __call__(self, event, **kw):
        rec = {"t": round(time.time(), 3), "event": event, **kw}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec


def truncate(text, limit):
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters omitted ...]\n{text[-half:]}"


def run_bash(command, timeout, cwd, limit):
    """(exit code or "timeout", output) of one command. Its output goes to a file, not a pipe, so a background job
    that keeps stdout open never blocks the agent; on a timeout the command's whole process group is killed."""
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen(["bash", "-lc", command], cwd=cwd, stdin=subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
            p.wait()
            code = "timeout"
        out.seek(0)
        text = out.read().decode("utf-8", errors="replace")
    return code, truncate(text, limit)


def list_lines(resp):
    """The response's lines as text, then an empty line (an event cut off by the end of the stream is still read)."""
    for raw in resp:
        yield raw.decode("utf-8", errors="replace")
    yield ""


def sse_event(chunk):
    """One SSE event's data: the completed response object, None to read on, or ModelError for a failed stream."""
    if chunk == "[DONE]":
        return None
    try:
        ev = json.loads(chunk)
    except ValueError:
        return None
    kind = ev.get("type", "") if isinstance(ev, dict) else ""
    if kind in ("response.completed", "response.done"):
        return ev.get("response") or {}
    if kind in ("response.failed", "response.incomplete", "error"):
        err = (ev.get("response") or {}).get("error") or ev.get("error") or ev
        text = json.dumps(err)[:1000]
        raise ModelError(f"{kind}: {text}", transient=True, context=any(w in text.lower() for w in CONTEXT_WORDS))
    return None


class ModelError(Exception):
    def __init__(self, msg, status=None, transient=False, context=False):
        super().__init__(msg)
        self.status, self.transient, self.context = status, transient, context


def call_model(url, key, payload, read_timeout):
    """POST <url>/responses (streamed); the completed response object, or ModelError."""
    req = urllib.request.Request(url.rstrip("/") + "/responses", data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                                          "Accept": "text/event-stream", "User-Agent": f"minish/{VERSION}"})
    try:
        resp = urllib.request.urlopen(req, timeout=read_timeout)
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")[:2000]
        low = body.lower()
        raise ModelError(f"HTTP {err.code}: {body}", err.code, transient=err.code in TRANSIENT,
                         context=err.code == 400 and any(w in low for w in CONTEXT_WORDS)) from None
    except (urllib.error.URLError, OSError) as err:          # connection refused / reset / timeout
        raise ModelError(f"connection: {err!r}", transient=True) from None
    data, done = [], None
    try:
        with resp:
            if "event-stream" not in (resp.headers.get("Content-Type") or ""):
                obj = json.loads(resp.read() or b"{}")         # a server that answered without streaming
                if obj.get("status") == "completed":
                    return obj
                raise ModelError(f"not completed: {json.dumps(obj)[:1000]}", transient=True)
            for raw in list_lines(resp):
                line = raw.rstrip("\r\n")
                if line.startswith("data:"):
                    data.append(line[5:].lstrip())
                    continue
                if line or not data:
                    continue
                chunk, data = "\n".join(data), []
                done = sse_event(chunk)
                if done is not None:
                    break
    except (OSError, ValueError) as err:                     # the stream broke off
        raise ModelError(f"stream: {err!r}", transient=True) from None
    if done is None:
        raise ModelError("stream closed before response.completed", transient=True)
    return done


class Conversation:
    """The input sent every time: the instruction, then one group of items per step (the model's output items and
    the outputs of its tool calls). Above the size budget the oldest groups are dropped, never a part of one."""

    def __init__(self, instruction, budget):
        self.head = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": instruction}]}]
        self.steps, self.dropped, self.budget = [], 0, budget

    def items(self):
        note = [] if not self.dropped else [{"type": "message", "role": "user", "content": [{
            "type": "input_text", "text": f"[minish: {self.dropped} earlier steps were dropped to stay within the "
                                          "context budget]"}]}]
        return self.head + note + [it for group in self.steps for it in group]

    def fit(self):
        while len(self.steps) > 1 and len(json.dumps(self.items())) > self.budget:
            self.steps.pop(0)
            self.dropped += 1

    def save(self, path):
        """The whole conversation to `path` (atomic): what --resume continues."""
        if not path:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"format": "minish-session/1", "head": self.head, "steps": self.steps, "dropped": self.dropped,
                       "saved_at": round(time.time(), 3)}, f, ensure_ascii=False, default=str)
        os.replace(tmp, path)

    def resume(self, path, instruction):
        """Continue the conversation saved at `path` with `instruction` as a new user message; False when there is
        none to continue (the conversation stays new)."""
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict) or not isinstance(data.get("head"), list):
            return False
        self.head = data["head"]
        self.steps = [[it for it in group if isinstance(it, dict) and it.get("type") != "reasoning"]
                      for group in data.get("steps") or [] if isinstance(group, list)]
        self.dropped = int(data.get("dropped") or 0)
        self.steps.append([{"type": "message", "role": "user", "content": [{"type": "input_text",
                                                                          "text": instruction}]}])
        return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="minish")
    ap.add_argument("--instruction-file")
    ap.add_argument("--resume", action="store_true", help="continue the conversation of MINISH_SESSION")
    ap.add_argument("--version", action="store_true")
    a = ap.parse_args(argv)
    if a.version:
        print(f"minish {VERSION}")
        return 0
    url, model = os.environ.get("MINISH_URL", ""), os.environ.get("MINISH_MODEL", "")
    if not url or not model or not a.instruction_file:
        print("minish: MINISH_URL, MINISH_MODEL and --instruction-file are required", file=sys.stderr)
        return 2
    key = os.environ.get("MINISH_KEY", "rcb-think-proxy-placeholder")
    effort = os.environ.get("MINISH_EFFORT", "medium")
    cwd = os.environ.get("MINISH_CWD", "/app/output")
    os.makedirs(cwd, exist_ok=True)
    log = Log(os.environ.get("MINISH_LOG", "/logs/agent/minish.txt"))
    max_steps, wall_s = env_num("MINISH_MAX_STEPS", 100000), env_num("MINISH_WALL_S", 0.0)
    cmd_timeout, max_out = env_num("MINISH_CMD_TIMEOUT", 600), env_num("MINISH_MAX_OUTPUT", 10000)
    retries, read_timeout = env_num("MINISH_RETRIES", 8), env_num("MINISH_READ_TIMEOUT_S", 900.0)
    backoff = env_num("MINISH_BACKOFF_S", 5.0)
    with open(a.instruction_file) as f:
        instruction = f.read()
    conv = Conversation(instruction, env_num("MINISH_CONTEXT_CHARS", 1500000))
    session = os.environ.get("MINISH_SESSION", "")
    resumed = bool(a.resume and session and conv.resume(session, instruction))
    signal.signal(signal.SIGTERM, lambda *_: (log("stop", reason="sigterm"), sys.exit(143)))
    log("start", version=VERSION, model=model, url=url, pid=os.getpid(), argv0=sys.argv[0], cwd=cwd,
        resumed=resumed, resumed_steps=len(conv.steps) - 1 if resumed else 0)
    t0, totals, reason, step = time.time(), {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}, None, 0
    while reason is None:
        if step >= max_steps:
            reason = "max_steps"
            break
        if wall_s and time.time() - t0 > wall_s:
            reason = "wall"
            break
        step += 1
        payload = {"model": model, "instructions": SYSTEM.format(cwd=cwd), "tools": [BASH_TOOL],
                   "tool_choice": "auto", "store": False, "stream": True, "include": ["reasoning.encrypted_content"]}
        if effort:
            payload["reasoning"] = {"effort": effort}
        response, wait = None, backoff
        for attempt in range(retries + 1):
            conv.fit()
            payload["input"] = conv.items()
            t_call = time.time()
            try:
                response = call_model(url, key, payload, read_timeout)
                break
            except ModelError as err:
                log("model_error", step=step, attempt=attempt, status=err.status, error=str(err)[:1000],
                    wall_s=round(time.time() - t_call, 1))
                if err.context and conv.steps:                # too long: drop more, at once
                    conv.budget = max(20000, int(len(json.dumps(conv.items())) * 0.6))
                    continue
                if not err.transient or attempt >= retries:
                    reason = f"model_error ({err.status or 'stream'})"
                    break
                time.sleep(wait)
                wait = min(300.0, wait * 2)
        if response is None:
            reason = reason or "model_error"
            break
        usage = response.get("usage") or {}
        totals["input_tokens"] += int(usage.get("input_tokens") or 0)
        totals["output_tokens"] += int(usage.get("output_tokens") or 0)
        totals["cached_tokens"] += int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        log("model_call", step=step, usage=usage, wall_s=round(time.time() - t_call, 1), id=response.get("id"))
        output = [it for it in response.get("output") or [] if isinstance(it, dict)]
        group, calls = list(output), [it for it in output if it.get("type") == "function_call"]
        for it in output:
            if it.get("type") == "message":
                text = "".join(c.get("text", "") for c in it.get("content") or [] if isinstance(c, dict))
                if text:
                    log("assistant", step=step, text=text)
        for call in calls:
            try:
                args = json.loads(call.get("arguments") or "{}")
            except ValueError as err:
                args, result = None, f"error: the arguments are not valid JSON ({err})"
            if call.get("name") != "bash":
                result = f"error: unknown tool {call.get('name')!r}; the only tool is bash"
            elif isinstance(args, dict) and isinstance(args.get("command"), str):
                try:
                    timeout = max(1, min(3600, int(args.get("timeout") or cmd_timeout)))
                except (TypeError, ValueError):
                    timeout = cmd_timeout
                log("tool_call", step=step, call_id=call.get("call_id"), command=args["command"], timeout=timeout)
                t_cmd = time.time()
                code, text = run_bash(args["command"], timeout, cwd, max_out)
                result = (f"timed out after {timeout} s (the command was killed)\n" if code == "timeout"
                          else f"exit code: {code}\n") + text
                log("tool_result", step=step, call_id=call.get("call_id"), exit=code,
                    wall_s=round(time.time() - t_cmd, 1), output=text)
            elif args is not None:
                result = "error: bash needs a string `command`"
            group.append({"type": "function_call_output", "call_id": call.get("call_id"), "output": result})
        conv.steps.append(group)
        conv.save(session)
        if not calls:
            reason = "no_tool_call"
    log("stop", reason=reason, steps=step, wall_s=round(time.time() - t0, 1), dropped_steps=conv.dropped, **totals)
    print(f"minish: {reason} after {step} model calls; input {totals['input_tokens']}, "
          f"output {totals['output_tokens']} tokens", flush=True)
    return 0 if reason in ("no_tool_call", "max_steps", "wall") else 1


if __name__ == "__main__":
    sys.exit(main())
