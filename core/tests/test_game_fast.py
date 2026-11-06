"""The seat's `game` command, fast (core 0.5.3, CLIFAST 10-30): one call was ~0.3 s on the official CPU tier (the
interpreter, then ro_client's imports and the TaskSpec reader, compiled again on every call), against a match request
of 1-2 ms. core/game.py now imports os and sys only, sends the match calls over a plain socket with the C parts of json,
and hands every request it does not finish itself to ro_client.Seat; tools/generate.py ships it as ro_game, compiled in
the image, behind a short launcher.

  - the same output, exit status and requests as before, per subcommand (golden text recorded with the `game` of
    core 0.5.0: fixture_game/golden.json; record again with --record OLD_CORE_DIR, a directory holding that core's
    game.py, client.py and taskspec.py);
  - core 0.5.14: `game time`, one line from one `status` request (the golden `usage` text carries its lines);
  - the JSON helpers equal json.loads / json.dumps; the seat settings equal taskspec.seat_settings;
  - the identity headers equal ro_client's, so the review rule holds: a review from the agent's shell is accepted, one
    from a program refused (core/sources.py);
  - a bare 429 and a dropped connection are retried with the same request_id; `say` is never sent twice;
  - timing: a call costs the interpreter's start plus a few ms; a bash loop of `game status` + `game act`.
Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_game_fast.py
"""
from __future__ import annotations

import json
import math
import os
import py_compile
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from core import client, deploys, sources, taskspec  # noqa: E402

GOLDEN = HERE / "fixture_game" / "golden.json"
COMMANDS = {"kick": ["kick", "entity", "power"]}


def launcher(seat_dir: Path) -> str:
    """tools/generate.py GAME_LAUNCHER (the seat's `game`), with this interpreter and the seat directory."""
    import ast
    for node in ast.parse((ROOT / "tools" / "generate.py").read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "GAME_LAUNCHER":
            return ast.literal_eval(node.value).replace("@PYTHON@", sys.executable).replace("@SITE@", str(seat_dir))
    raise AssertionError("tools/generate.py has no GAME_LAUNCHER")


def filled(src: str, views: str, seat_env: bool = True) -> str:
    """core/game.py as tools/generate.py fills it in (the views directory moved for the test)."""
    out = src.replace("@@COMMANDS@@", json.dumps(COMMANDS)).replace("@@SHORTCUTS@@", "  game kick ENTITY POWER")
    if seat_env:
        out = out.replace("@@SEAT_ENV@@", json.dumps(taskspec.seat_defaults(), sort_keys=True))
    return out.replace('VIEWS = "/app/output/views"', f"VIEWS = {views!r}")


def seat_new(views: str) -> tuple[Path, list]:
    """A seat's files as tools/generate.py writes them: the launcher, ro_game (compiled), ro_client, ro_taskspec."""
    d = Path(tempfile.mkdtemp(prefix="game-new-"))
    (d / "ro_game.py").write_text(filled((ROOT / "core" / "game.py").read_text(), views))
    shutil.copy(ROOT / "core" / "client.py", d / "ro_client.py")
    shutil.copy(ROOT / "core" / "taskspec.py", d / "ro_taskspec.py")
    for f in ("ro_game.py", "ro_client.py", "ro_taskspec.py"):
        py_compile.compile(str(d / f), doraise=True)
    (d / "game").write_text(launcher(d))
    (d / "game").chmod(0o755)
    return d, [str(d / "game")]


def seat_old(old: Path, views: str) -> tuple[Path, list]:
    """The `game` of an older core (record mode): one script, ro_client and ro_taskspec next to it."""
    d = Path(tempfile.mkdtemp(prefix="game-old-"))
    (d / "game").write_text(filled((old / "game.py").read_text(), views, seat_env=False))
    shutil.copy(old / "client.py", d / "ro_client.py")
    shutil.copy(old / "taskspec.py", d / "ro_taskspec.py")
    return d, [sys.executable, str(d / "game")]


# ------------------------------------------------------------------ a scripted match service
class Stub:
    """An HTTP service that answers each request with the next scripted reply ((status, body) with body a JSON value,
    bytes, None for a bare reply, or "drop": close without a reply) and records the requests, as core/http.py sends
    them (Content-Length, Connection: close)."""

    def __init__(self):
        self.script, self.seen, self.lock = [], [], threading.Lock()
        stub = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def handle_any(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else None
                with stub.lock:
                    stub.seen.append({"method": self.command, "path": self.path, "headers": dict(self.headers),
                                      "body": body})
                    status, reply = stub.script.pop(0) if stub.script else (500, {"error": "unscripted"})
                self.close_connection = True
                if reply == "drop":
                    return
                raw = b"" if reply is None else reply if isinstance(reply, bytes) else json.dumps(reply).encode()
                self.send_response(status)
                if reply is not None:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = handle_any

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def run(self, script):
        with self.lock:
            self.script, self.seen = [tuple(x) for x in script], []

    def close(self):
        self.srv.shutdown()


PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
POST_MATCH = {"text": "Write controller.toml with your final program (never scored).", "file": "controller.toml",
              "window_s": 300, "left_s": 212.5, "affects_result": False}
STATE = {"phase": "match", "world": "running", "step": 1204, "t": 24.08, "score": {"A": 1, "B": 0},
         "you": {"robots": {"e0": {"pos": [0.125, -3.5e-07, 1e16], "vel": [-0.0, 2.5, 1e-300]},
                            "e1": {"pos": [1.0, 2.0, 0.0], "label": "gardien é → 中"}}},  # public-clean: allow (Unicode round trip)
         "events": [], "team": [], "team_seq": 0, "big": 12345678901234567890, "nested": [[1, [2, {}]], {"x": []}]}
SPEC = {"protocol": "eai-standard-realtime/1", "your_robots": ["e0", "e1"], "timing": {"period_s": 0.02},
        "request_limits": {"rate_per_s": 198, "open_requests": 8}, "actions": {"move": {"v": [-1, 1]}}}
SPEC_TURN = {**SPEC, "protocol": "eai-standard-turn/1"}
REFUSE_REVIEW = {"error": sources.READY_SHELL_MSG.replace("think about the scoring unit", "think about the half"),
                 "code": "review_from_program"}
CASES = [   # name, argv, scripted replies
    ("spec", ["spec"], [(200, SPEC)]),
    ("status", ["status"], [(200, STATE)]),
    ("status_post_match", ["status"], [(200, {**STATE, "phase": "over", "post_match": POST_MATCH})]),
    ("status_disk", ["status"], [(200, {**STATE, "disk": {"cap_bytes": 1000, "warn_at": 0.8, "counts": {
        "include": ["@PROG@"], "exclude": ["@PROG@/secret"], "skip": []}}})]),
    ("start", ["start"], [(200, {"accepted": "start", "phase": "prepare"})]),
    ("wait_realtime", ["wait"], [(200, SPEC), (200, STATE)]),
    ("wait_seconds", ["wait", "0.5"], [(200, SPEC), (200, STATE)]),
    ("wait_turn", ["wait"], [(200, SPEC_TURN), (200, {"state": {"your_turn": False, "done": False}}),
                             (200, {"state": {"your_turn": True, "done": False, "board": [1.5, None, True]}})]),
    ("observe", ["observe"], [(200, {"now": STATE, "observation": {"image_png_b64": PNG, "frame_step": 1202},
                                     "top_image_b64": PNG, "side_image_b64": ""})]),
    ("observe_query", ["observe", '{"cameras": ["top"]}'], [(200, {"now": STATE, "observation": {"x": 1}})]),
    ("act", ["act", '{"type": "move", "v": 0.5, "entity": "e0"}'],
     [(200, {"accepted": True, "took_effect": {"step": 1206}, "observation": {"of": "act", "image_png_b64": PNG}})]),
    ("act_batch", ["act", '[{"entity": "e0", "v": 1}, {"entity": "e1", "v": -1e-7, "note": "ü"}]'],
     [(200, {"results": [{"accepted": True}, {"accepted": True}], "now": STATE})]),
    ("act_refused", ["act", '{"type": "move", "v": 2}'],
     [(409, {"error": "the world is frozen", "now": {**STATE, "post_match": POST_MATCH}})]),
    ("act_bad_json", ["act", "{bad"], []),
    ("ready_refused", ["ready", "I lost the ball", "press higher"], [(403, REFUSE_REVIEW)]),
    ("ready", ["ready", "why é", "plan"], [(200, {"accepted": "ready", "ready": {"A": True}})]),
    ("resign", ["resign"], [(200, {"accepted": "resign", "effect": "side_loses"})]),
    ("say", ["say", "go left"], [(200, {"accepted": True, "seq": 3})]),
    ("say_dropped", ["say", "go right"], [(0, "drop")]),
    ("team", ["team"], [(200, {"messages": [], "team_seq": 0})]),
    ("team_since", ["team", "3"], [(200, {"messages": [{"seq": 4, "text": "hi"}], "team_seq": 4})]),
    ("shortcut", ["kick", "e1", "0.75"], [(200, {"accepted": True})]),
    ("error_text", ["status"], [(502, b"Bad gateway")]),
    ("error_404", ["observe"], [(404, {"error": "unknown endpoint"})]),
    ("retry_429", ["status"], [(429, None), (200, STATE)]),
    ("retry_429_act", ["act", '{"v": 0.1}'], [(429, None), (429, None), (200, {"accepted": True})]),
    ("retry_drop_act", ["act", '{"v": 0.2}'], [(0, "drop"), (200, {"accepted": True})]),
    ("usage", ["bogus", "x"], []),
    ("rules", ["rules"], []),
    ("program_status", ["program", "status"], []),
]


def norm_out(text: str) -> str:
    text = re.sub(r"/[^\"\s]*/(\w+?)_[a-z0-9_]{8}\.png", r"VIEWS/\1_XXXXXXXX.png", text)
    return re.sub(r'"(pid|pgid|start|t)": [0-9.]+', r'"\1": N', text)


def norm_err(text: str) -> str:
    """A traceback's last line (paths and line numbers differ by design), else the text."""
    lines = text.strip().splitlines()
    return "Traceback ... " + lines[-1] if lines and lines[0].startswith("Traceback") else text


def norm_requests(seen: list, me: int) -> list:
    out, rid = [], None
    for r in seen:
        h = {k.lower(): v for k, v in r["headers"].items()}
        body = json.loads(r["body"]) if r["body"] else None
        if isinstance(body, dict) and "request_id" in body:
            assert re.fullmatch(r"[0-9a-f]{32}", body["request_id"]), body
            assert rid in (None, body["request_id"]), "a resent act keeps its request_id"
            rid, body = body["request_id"], {**body, "request_id": "RID"}
        row = {"method": r["method"], "path": r["path"], "content_type": h.get("content-type"), "body": body}
        if "x-ro-proc" in h:
            proc = json.loads(h["x-ro-proc"])
            assert proc.get("pid") == me, (proc, me)          # the caller of `game`: this test process
            row["proc"] = {**proc, "pid": "ME", "start": "S", "argv": "ARGV"}
            row["program"] = [h.get("x-ro-program-sha"), h.get("x-ro-program-files")]
        out.append(row)
    return out


def program_dir() -> Path:
    d = Path(tempfile.mkdtemp(prefix="game-prog-"))
    (d / "bot.py").write_text("print('the seat program')\n")
    (d / "lib").mkdir()
    (d / "lib" / "ctl.toml").write_text("gain = 2\n")
    (d / "views").mkdir()
    (d / "views" / "x.py").write_text("ignored\n")
    (d / "log.txt").write_text("not a program\n" * 40)
    (d / "secret").write_text("x" * 500)
    return d


def run_cases(cmd: list, views: str, cases: list | None = None) -> dict:
    stub, prog = Stub(), program_dir()
    rules = prog / "RULES.md"
    rules.write_text("# Rules\n\n- first to 5 goals — or 20 minutes\n")
    env = {**os.environ, "SIM_URL": stub.url, "SEAT": "A", "RO_PROGRAM_DIR": str(prog), "RO_RULES": str(rules),
           "PYTHONIOENCODING": "utf-8"}
    for k in ("http_proxy", "HTTP_PROXY", "RO_AGENT_SHELLS", "RO_PROGRAM_NAME", "RO_PROGRAM_LAUNCH", "PYTHONPATH"):
        env.pop(k, None)
    out = {}
    try:
        for name, argv, script in (CASES if cases is None else cases):
            stub.run([(s, json.loads(json.dumps(r).replace("@PROG@", str(prog))) if isinstance(r, dict) else r)
                      for s, r in script])
            p = subprocess.run(cmd + argv, capture_output=True, text=True, timeout=120, env=env, cwd=prog)
            out[name] = {"code": p.returncode, "stdout": norm_out(p.stdout), "stderr": norm_err(p.stderr),
                         "requests": norm_requests(stub.seen, os.getpid())}
    finally:
        stub.close()
        shutil.rmtree(views, ignore_errors=True)
    return out


# ------------------------------------------------------------------ tests
def test_json_helpers_equal_the_json_package():
    d, _ = seat_new(tempfile.mkdtemp())
    g = {"__name__": "ro_game"}
    exec(compile((d / "ro_game.py").read_text(), "ro_game", "exec"), g)
    rng = random.Random(7)
    atoms = [0, -1, 2 ** 70, 1.5, -0.0, 1e-7, 1e16, 1e300, 0.1 + 0.2, float("nan"), float("inf"), float("-inf"), True,
             False, None, "", "a\"b\\c\n\t\x01", "é→中\U0001f600", "\ud800"]  # public-clean: allow (Unicode round trip)

    def value(depth):
        if depth == 0 or rng.random() < 0.3:
            return rng.choice(atoms)
        if rng.random() < 0.5:
            return [value(depth - 1) for _ in range(rng.randint(0, 4))]
        return {rng.choice(["k", "é", "x y", "", "\"q\""]) + str(i): value(depth - 1)
                for i in range(rng.randint(0, 4))}
    for _ in range(400):
        v = value(5)
        for kw in ({}, {"indent": 1}, {"separators": (",", ":")}, {"indent": 2}):
            assert g["dumps"](v, **kw) == json.dumps(v, **kw), (v, kw)
        text = json.dumps(v)
        got, want = g["loads"](text), json.loads(text)
        assert json.dumps(got) == json.dumps(want) == json.dumps(g["loads"](text.encode())), text
    for other in ({1: 2}, {"a": (1, 2)}, [1, {2.5: None}]):                # non-str keys: through json itself
        assert g["dumps"](other, indent=1) == json.dumps(other, indent=1)
    for bad in ("{bad", "", "[1] x", "﻿[1]", b"\xef\xbb\xbf[1]", "NaN", " 1 "):
        try:
            want = ("ok", json.loads(bad))
        except ValueError as e:
            want = ("err", type(e).__name__, str(e))
        try:
            got = ("ok", g["loads"](bad))
        except ValueError as e:
            got = ("err", type(e).__name__, str(e))
        assert json.dumps(got) == json.dumps(want), (bad, got, want)


class env:
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kw}
        for k, v in self.kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        taskspec.reset()

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        taskspec.reset()


def load_game():
    d, _ = seat_new(tempfile.mkdtemp())
    g = {"__name__": "ro_game"}
    exec(compile((d / "ro_game.py").read_text(), "ro_game", "exec"), g)
    return g


def test_seat_settings_equal_the_taskspec_reader():
    g = load_game()
    keys = ("sim_url", "seat", "practice_url", "agent_shells", "program_dir", "program_launch", "rules_file")
    names = ("SIM_URL", "SEAT", "PRACTICE_URL", "RO_AGENT_SHELLS", "RO_PROGRAM_DIR", "RO_PROGRAM_NAME",
             "RO_PROGRAM_LAUNCH", "RO_RULES")
    for case in ({}, {n: "" for n in names},
                 {"SIM_URL": "http://10.0.0.5:9000", "SEAT": "B2", "RO_AGENT_SHELLS": " harn-x , y ,,",
                  "RO_PROGRAM_DIR": "/w/p", "RO_PROGRAM_NAME": "ctl", "RO_PROGRAM_LAUNCH": "7", "RO_RULES": "/r.md"},
                 {"RO_PROGRAM_NAME": "n" * 60, "RO_PROGRAM_LAUNCH": "x"}, {"RO_PROGRAM_NAME": "a"}):
        with env(**{n: case.get(n) for n in names}):
            want = {k: taskspec.seat_settings()[k] for k in keys}
            got = g["_settings"]()
        assert got == want, (case, got, want)
    assert set(taskspec.seat_defaults()) >= set(names)


def test_identity_headers_equal_the_client_module():
    """The same program sha, process record and launch as ro_client.Ident("game", <caller>), so the deploy record and
    the review rule see the same; also with a launch (`game program`) and the harness's shell markers."""
    g = load_game()
    prog = program_dir()
    for extra in ({}, {"RO_PROGRAM_NAME": "ctl", "RO_PROGRAM_LAUNCH": "3"},
                  {"RO_AGENT_SHELLS": "python,bash,sh,docker,init,containerd"}):
        with env(**{"RO_PROGRAM_DIR": str(prog), "RO_PROGRAM_NAME": None, "RO_PROGRAM_LAUNCH": None,
                    "RO_AGENT_SHELLS": None, **extra}):
            g["_CF"].clear()
            g["_CF"].update(g["_settings"]())
            client.SHELL_MARKERS = taskspec.seat_settings()["agent_shells"]
            c1, c2 = {}, {}
            want = client.Ident("game", os.getppid(), cache=c1).headers()
            got = g["ident_headers"](c2)
        assert got == want and c1 == c2, (extra, got, want)
    client.SHELL_MARKERS = taskspec.seat_settings()["agent_shells"]


def test_review_rule_agent_shell_accepted_program_refused():
    """`game ready` from the agent's shell (its parent is a harness process: RO_AGENT_SHELLS) is tagged "agent" and
    accepted under review.source = shell; the same command run by a program is tagged "program" and refused."""
    stub = Stub()
    d, cmd = seat_new(tempfile.mkdtemp())
    prog = program_dir()
    try:
        base = {**os.environ, "SIM_URL": stub.url, "SEAT": "A", "RO_PROGRAM_DIR": str(prog),
                "RO_AGENT_SHELLS": "fakeharness"}
        runner = ("import subprocess, sys; sys.exit(subprocess.run(sys.argv[1:]).returncode)")
        tags = {}
        for who, argv0 in (("agent", "fakeharness"), ("program", "python3")):
            stub.run([(200, {"accepted": "ready"})])
            p = subprocess.run(["bash", "-c", 'exec -a "$0" "$@"', argv0, sys.executable, "-c", runner, *cmd,
                                "ready", "w", "p"], env=base, capture_output=True, text=True, timeout=60, cwd=prog)
            assert p.returncode == 0, p.stderr
            ident = deploys.from_headers(stub.seen[0]["headers"])
            tags[who] = sources.tag(ident)
            assert sources.review_allowed("shell", "model", tags[who]) is (who == "agent"), (who, ident)
        assert tags == {"agent": "agent", "program": "program"}, tags
    finally:
        stub.close()


def test_outputs_equal_the_golden_text_of_core_050():
    views = tempfile.mkdtemp(prefix="game-views-")
    _, cmd = seat_new(views)
    got = run_cases(cmd, views)
    want = json.loads(GOLDEN.read_text())
    bad = [n for n in want if got.get(n) != want[n]]
    for n in bad:
        print(f"--- {n}\n want {json.dumps(want[n])[:1500]}\n got  {json.dumps(got.get(n))[:1500]}")
    assert not bad and set(got) == set(want), bad


def test_ready_unit_flag():
    """core 0.5.32 (REVIEWUNIT): `game ready --unit N WHY PLAN` (also --unit=N, or after the texts) sends unit N with
    the texts; a refusal (409 review_wrong_unit) is shown; a unit that is not a number is refused by the
    command itself, before any request. (A refusal prints the reply with its http_status, as every refused call.)"""
    views = tempfile.mkdtemp(prefix="game-views-")
    _, cmd = seat_new(views)
    wrong = {"error": "the review window of point 15 has closed", "code": "review_wrong_unit", "review_unit": 16}
    ok = (200, {"accepted": "ready"})
    got = run_cases(cmd, views, [
        ("unit_first", ["ready", "--unit", "15", "why", "plan"], [ok]),
        ("unit_eq", ["ready", "--unit=7", "why", "plan"], [ok]),
        ("unit_last", ["ready", "why", "plan", "--unit", "3"], [ok]),
        ("no_unit", ["ready", "why", "plan"], [ok]),
        ("refused", ["ready", "--unit", "15", "late", "text"], [(409, wrong)]),
        ("not_a_number", ["ready", "--unit", "x", "why", "plan"], []),
        ("three_texts", ["ready", "--unit", "1", "a", "b", "c"], []),
    ])
    bodies = {n: [r["body"] for r in g["requests"]] for n, g in got.items()}
    assert bodies["unit_first"] == [{"why": "why", "plan": "plan", "unit": 15}], bodies
    assert bodies["unit_eq"] == [{"why": "why", "plan": "plan", "unit": 7}], bodies
    assert bodies["unit_last"] == [{"why": "why", "plan": "plan", "unit": 3}], bodies
    assert bodies["no_unit"] == [{"why": "why", "plan": "plan"}], bodies
    assert all(got[n]["code"] == 0 for n in ("unit_first", "unit_eq", "unit_last", "no_unit")), got
    out = json.loads(got["refused"]["stdout"])
    assert out["code"] == "review_wrong_unit" and out["http_status"] == 409, got["refused"]
    assert got["not_a_number"]["code"] == 1 and bodies["not_a_number"] == [], got["not_a_number"]
    assert "--unit takes the unit's number" in got["not_a_number"]["stderr"], got["not_a_number"]
    assert got["three_texts"]["code"] == 1 and bodies["three_texts"] == [], got["three_texts"]


def test_bare_429_and_drops_resend_the_same_act():
    views = tempfile.mkdtemp(prefix="game-views-")
    _, cmd = seat_new(views)
    got = run_cases(cmd, views)
    r = got["retry_429_act"]["requests"]
    assert len(r) == 3 and all(x["body"] == {"v": 0.1, "request_id": "RID"} for x in r), r
    assert len(got["retry_drop_act"]["requests"]) == 2 and json.loads(got["retry_drop_act"]["stdout"]) == \
        {"accepted": True}
    assert len(got["say_dropped"]["requests"]) == 1 and json.loads(got["say_dropped"]["stdout"])["http_status"] == -1


def pct(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def realtime_match():
    from core.http import make_server
    import test_core as tc
    svc, post = tc.service(["A", "B"], fmt="duel")
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    srv = make_server(svc, ("A", "B"), {}, port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for s in "AB":
        post["start"](s, {})
    t = time.time()
    while svc.phase != "running" and time.time() - t < 10:
        time.sleep(0.01)
    return svc, srv, f"http://127.0.0.1:{port}"


def test_timing_per_call_and_a_shell_loop():
    """A call costs the interpreter's start plus a few ms (core 0.5.0: + ~0.1-0.3 s of imports); a bash loop of `game
    status` + `game act` makes many calls per second. Numbers are printed (the bounds leave room for a loaded host)."""
    import test_core as tc
    svc, srv, url = realtime_match()
    d, cmd = seat_new(tempfile.mkdtemp())
    e = {**os.environ, "SIM_URL": url, "SEAT": "A", "RO_PROGRAM_DIR": str(program_dir())}
    try:
        bare, calls = [], {"status": [], "act": []}
        for _ in range(15):
            t = time.perf_counter()
            subprocess.run([sys.executable, "-c", "pass"], check=True)
            bare.append(time.perf_counter() - t)
            for name, argv in (("status", ["status"]), ("act", ["act", '{"v": 0.1, "entity": "e0"}'])):
                t = time.perf_counter()
                subprocess.run(cmd + argv, env=e, stdout=subprocess.DEVNULL, check=True)
                calls[name].append(time.perf_counter() - t)
        b = pct(bare, 50)
        loop = ('end=$((SECONDS+3)); n=0; while [ $SECONDS -lt $end ]; do game status >/dev/null; '
                'game act \'{"v": 0.1, "entity": "e0"}\' >/dev/null; n=$((n+2)); done; echo $n')
        t = time.perf_counter()
        n = int(subprocess.run(["bash", "-c", loop], env={**e, "PATH": f"{d}:{e['PATH']}"},
                               capture_output=True, text=True, check=True).stdout)
        rate = n / (time.perf_counter() - t)
        print(f"     python start p50 {b * 1e3:.1f} ms; game status p50 {pct(calls['status'], 50) * 1e3:.1f} / "
              f"p90 {pct(calls['status'], 90) * 1e3:.1f} ms; game act p50 {pct(calls['act'], 50) * 1e3:.1f} / "
              f"p90 {pct(calls['act'], 90) * 1e3:.1f} ms; bash loop {rate:.1f} calls/s", flush=True)
        for name, xs in calls.items():
            assert pct(xs, 50) < b + 0.04, (name, xs, b)              # 0.5.0: b + 0.1-0.3 s
        assert rate > 0.5 / (b + 0.04), rate
    finally:
        svc.end("collected")
        tc.finish(svc)
        srv.shutdown()


# ------------------------------------------------------------------ `game time` (core 0.5.14)
RT = {"phase": "prepare", "world": "frozen", "step": 0, "done": False, "ready": {"A": False, "B": False}}
DL = {"prepare_left_s": 1442.7, "review_left_s": None, "match_left_s": None, "wall_cap_left_s": 29180.2}
TB = {"seat": "A", "phase": "play", "turn": "you", "your_turn": True, "awaiting_review": False, "done": False,
      "clock_left_s": 812.4, "opponent_clock_left_s": 790.0}
TIME_CASES = [   # name, the status reply (code, body), exit code, the line (stdout) or a piece of stderr
    ("rt_prepare", (200, {**RT, "deadlines": DL}), 0, "phase=prepare left=1442s wall_cap_left=29180s"),
    ("rt_prepare_given_back", (200, {**RT, "deadlines": {**DL, "prepare_left_s": 1593.2,     # core 0.5.34
                                                       "prepare_given_back_s": 150.5}}), 0,
     "phase=prepare left=1593s given_back=150s wall_cap_left=29180s"),
    ("rt_prepare_unopened", (200, {**RT, "deadlines": {**DL, "prepare_left_s": None}}), 0,
     "phase=prepare left=not_started wall_cap_left=29180s"),
    ("rt_running", (200, {**RT, "phase": "running", "world": "running",
                          "deadlines": {**DL, "prepare_left_s": None, "wall_cap_left_s": 27311.9}}), 0,
     "phase=running left=none wall_cap_left=27311s"),
    ("rt_running_limit", (200, {**RT, "phase": "running", "deadlines": {**DL, "prepare_left_s": None,
                                                                         "match_left_s": 1630.4}}), 0,
     "phase=running left=1630s wall_cap_left=29180s"),
    ("rt_review", (200, {**RT, "phase": "review", "deadlines": {**DL, "prepare_left_s": None, "review_left_s": 41.9,
                                                                 "match_left_s": 1630.4, "wall_cap_left_s": 27210.0}}),
     0, "phase=review left=41s match_left=1630s wall_cap_left=27210s"),
    ("rt_over", (200, {**RT, "phase": "over", "done": True, "reason": "score_limit", "post_match": POST_MATCH,
                       "deadlines": {k: None for k in DL}}), 0, "phase=over reason=score_limit"),
    ("tb_prepare", (200, {"state": {**TB, "phase": "prepare", "turn": "start", "your_turn": False},
                          "deadlines": {**DL, "prepare_left_s": 290.0}}), 0,
     "phase=prepare left=290s wall_cap_left=29180s"),
    ("tb_prepare_given_back", (200, {"state": {**TB, "phase": "prepare", "turn": "start", "your_turn": False},
                                     "deadlines": {**DL, "prepare_left_s": 290.0, "prepare_given_back_s": 61.0}}), 0,
     "phase=prepare left=290s given_back=61s wall_cap_left=29180s"),
    ("tb_your_turn", (200, {"state": TB, "deadlines": {**DL, "prepare_left_s": None}}), 0,
     "phase=play left=none turn=you clock_left=812s opponent_clock_left=790s wall_cap_left=29180s"),
    ("tb_review", (200, {"state": {**TB, "turn": "review", "awaiting_review": True},
                         "deadlines": {**DL, "prepare_left_s": None, "review_left_s": 118.0}}), 0,
     "phase=play left=none turn=review review_left=118s clock_left=812s opponent_clock_left=790s "
     "wall_cap_left=29180s"),
    ("tb_opponent", (200, {"state": {**TB, "turn": "opponent", "your_turn": False},
                           "deadlines": {**DL, "prepare_left_s": None, "review_left_s": 30.0}}), 0,
     "phase=play left=none turn=opponent clock_left=812s opponent_clock_left=790s wall_cap_left=29180s"),
    ("old_service", (200, {**RT, "phase": "running"}), 1, "gives no time left"),
    ("error", (502, b"Bad gateway"), 1, "did not answer"),
]


def test_game_time_one_line_for_both_protocols():
    """`game time`: one GET status, one line (the current phase, the time left in it, the other clocks), for the
    real-time reply ({now keys, deadlines}) and the turn-based one ({state, deadlines}); exit 1 with a message when the
    service gives no deadlines (an older core) or does not answer; the post-match step on stderr as `game status`."""
    stub, prog = Stub(), program_dir()
    _, cmd = seat_new(tempfile.mkdtemp(prefix="game-views-"))
    env_ = {**os.environ, "SIM_URL": stub.url, "SEAT": "A", "RO_PROGRAM_DIR": str(prog)}
    for k in ("http_proxy", "HTTP_PROXY", "PYTHONPATH"):
        env_.pop(k, None)
    try:
        for name, reply, code, want in TIME_CASES:
            stub.run([reply])
            p = subprocess.run(cmd + ["time"], capture_output=True, text=True, timeout=60, env=env_, cwd=prog)
            assert p.returncode == code, (name, p.returncode, p.stdout, p.stderr)
            if code == 0:
                assert p.stdout == want + "\n", (name, p.stdout, want)
            else:
                assert want in p.stderr and p.stderr.startswith("game time: ") and not p.stdout, (name, p.stderr)
            assert [(r["method"], r["path"]) for r in stub.seen] == [("GET", "/A/status")], (name, stub.seen)
            assert ("POST-MATCH STEP" in p.stderr) == (name == "rt_over"), (name, p.stderr)
    finally:
        stub.close()


def game_time_live(url):
    d, cmd = seat_new(tempfile.mkdtemp(prefix="game-views-"))
    e = {**os.environ, "SIM_URL": url, "SEAT": "A", "RO_PROGRAM_DIR": str(program_dir())}
    p = subprocess.run(cmd + ["time"], capture_output=True, text=True, timeout=60, env=e)
    assert p.returncode == 0 and p.stdout.count("\n") == 1, (p.returncode, p.stdout, p.stderr)
    return dict(kv.split("=", 1) for kv in p.stdout.split())


def test_game_time_against_the_real_services():
    """The live services (core/realtime.py, core/turn.py behind core/http.py): preparation left counts down from the
    preparation window, the review left from the review window, the chess clock is the seat's; `over` at the end."""
    from core.http import make_server
    import test_core as tc
    for proto in ("realtime", "turn"):
        svc, post = tc.service(["A", "B"], fmt="duel") if proto == "realtime" else tc.turn_service(["A", "B"])
        srv = make_server(svc, ("A", "B"), {}, 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            prep = svc.prep_window()
            t = game_time_live(url)
            assert t["phase"] == "prepare" and 0 <= int(t["left"][:-1]) <= prep, (t, prep)
            post["start"]("A", {})
            post["start"]("B", {})
            if proto == "realtime":
                end = time.time() + 30
                while svc.phase not in ("review", "over") and time.time() < end:
                    time.sleep(0.01)
                assert svc.phase == "review", svc.phase
                t = game_time_live(url)
                assert t["phase"] == "review" and 0 <= int(t["left"][:-1]) <= svc.review_window(), t
                post["resign"]("A", {"confirm": True})
            else:
                t = game_time_live(url)
                assert t["phase"] == "play" and t["left"] == "none" and t["turn"] == "you", t
                assert abs(int(t["clock_left"][:-1]) - svc.seats["A"].clock_left()) <= 2, t
                post["act"]("A", {"v": 0.5})
                t = game_time_live(url)
                assert t["turn"] == "review" and 0 <= int(t["review_left"][:-1]) <= svc.review_window(), t
                post["resign"]("A", {"confirm": True})
            end = time.time() + 30
            while svc.phase != "over" and time.time() < end:
                time.sleep(0.01)
            t = game_time_live(url)
            assert t["phase"] == "over" and "left" not in t and "wall_cap_left" not in t, t
        finally:
            if svc.phase != "over":
                svc.end("collected")
            tc.finish(svc)
            srv.shutdown()


def record(old: Path):
    views = tempfile.mkdtemp(prefix="game-views-")
    _, cmd = seat_old(old, views)
    got = run_cases(cmd, views)
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"recorded {len(got)} cases -> {GOLDEN}")


def main():
    if sys.argv[1:2] == ["--record"]:
        record(Path(sys.argv[2]))
        return 0
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    bad = 0
    for name, f in tests:
        if only and not any(o in name for o in only):
            continue
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed" if not only else f"{bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
