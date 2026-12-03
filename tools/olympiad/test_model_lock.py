#!/usr/bin/env python3
"""Every model seat a run script starts carries its model lock THINK_MODEL_<seat> (user decision 2026-10-08, P21 point
2: the runners set the lock explicitly; the metering proxy's first-model lock is only the safety net).

  1. players.py: the python 3.10 reader of players.toml (and adapters.toml) gives what tomllib gives (the run scripts'
     hosts have 3.10).
  2. run_solo.sh / run_duel.sh / run_race.sh / run_team.sh, run with a FAKE Harbor (the pinned fork's, so it passes
     harbor_guard; test_harbor_guard.py) in a scratch copy of the scripts:
     every seat that runs a model (`--seat X=<agent>@<model>`) has a non-empty THINK_MODEL_X equal to players.toml's
     lock for that player, and the lock admits the model the seat actually runs (as the proxy compares them); every
     built-in seat (oracle, nop) has an empty one. An unknown player stops the run before Harbor starts. fw-v1: the
     seat arguments are players.py seat-args (every Claude Code seat disables WebSearch, WebFetch, ScheduleWakeup,
     Cron*, RemoteTrigger: run_team.sh / run_race.sh did not), and RO_AGENT_SHELLS_<seat> is the seat's harness shell
     markers (players/adapters.toml; empty for a built-in seat).
  3. The metering proxy with a runner's lock (fake upstream, no model API is called): the seat's model is forwarded,
     any other model is refused (403) and never reaches the upstream.

    python3 tools/olympiad/test_model_lock.py      (python >= 3.11 for check 1; standard library only)
"""
from __future__ import annotations

import fnmatch
import importlib.util
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_harbor_guard import fake_harbor     # noqa: E402  the pinned fork's fake (harbor_guard in v02_run.sh)

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = ("run_solo.sh", "run_duel.sh", "run_race.sh", "run_team.sh", "v02_run.sh")
SUB_PLAYERS = ("astra-sub", "astra62-sub", "pinned-sub")                # ChatGPT subscription (account_scope seat)
MODEL_PLAYERS = ("opus", "fable52-cc322") + SUB_PLAYERS
DUEL_PLAYERS = MODEL_PLAYERS + ("oracle",)
SINGLE_PLAYERS = ("opus", "fable52-cc322", "oracle", "nop") + SUB_PLAYERS
RACE_TEAM_PLAYERS = ("opus", "fable52-cc322", "astra-sub", "astra62-sub")
# A test row on top of players.toml (written into the scratch repo's copy only): a subscription seat whose backend
# model is pinned by `deployment` (no released row uses one; the runners must still pass the pin to its seat only).
FIXTURE_ROWS = """
[[player]]
id = "pinned-sub"
model = "openai/gpt-test"
deployment = "gpt-test-deploy"
harness = "codex"
harness_version = "0.166.0"
agent_import_path = "players.harnesses.codex_chatgpt_think:CodexChatGPTThink"
play = ["program"]
agent_kwargs = { version = "0.166.0", reasoning_effort = "high", web_search = "disabled" }
disabled_tools = ["web_search"]
account_env = ["CODEX_ACCESS_TOKEN", "CODEX_ACCOUNT_ID"]
account_scope = "seat"
route = "chatgpt"
config_version = "1"
"""

def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PLAYERS = load_module("ro_players", ROOT / "players" / "players.py")


def lock_admits(lock: str, model: str) -> bool:
    """think_proxy.model_allowed with THINK_MODEL = lock (names or fnmatch patterns, provider prefixes ignored)."""
    pats = [PLAYERS.bare_model(p) for p in lock.split(",") if p.strip()]
    return bool(pats) and any(fnmatch.fnmatchcase(PLAYERS.bare_model(model), p) for p in pats)


def packages() -> list[Path]:
    """The written task packages (task.toml) the run scripts use: the committed Tasks' (tasks/) and the Athlete
    Tasks' (build/tasks/: not committed, written by tools/generate.py on demand)."""
    return list(ROOT.glob("tasks/*/task.toml")) + list(ROOT.glob("build/tasks/*-athlete-*/task.toml"))


def scratch_repo(tmp: Path) -> Path:
    """The run scripts, players/ and the task directories with only their task.toml (run_race.sh reads the seats), so
    a runner finds everything and writes only here."""
    repo = tmp / "repo"
    (repo / "tools" / "olympiad").mkdir(parents=True)
    for f in RUNNERS:
        shutil.copy2(ROOT / "tools" / "olympiad" / f, repo / "tools" / "olympiad" / f)
    (repo / "players").mkdir()
    for f in ("players.py", "players.toml", "adapters.toml"):
        shutil.copy2(ROOT / "players" / f, repo / "players" / f)
    with open(repo / "players" / "players.toml", "a") as fh:      # the test rows (FIXTURE_ROWS)
        fh.write(FIXTURE_ROWS)
    for f in ("matchrun.py", "plan.py"):           # the MatchRun record (legacy runner), the default seed
        shutil.copy2(ROOT / "tools" / "olympiad" / f, repo / "tools" / "olympiad" / f)
    shutil.copy2(ROOT / "tools" / "pool_alloc.py", repo / "tools" / "pool_alloc.py")
    # IMPL-RUN: the scripts are wrappers of the framework Runner, which reads the task's slots and seeds
    shutil.copytree(ROOT / "framework", repo / "framework", ignore=shutil.ignore_patterns("__pycache__", "tests"))
    for t in packages():
        d = repo / t.parent.relative_to(ROOT)
        d.mkdir(parents=True)
        for rel in ("task.toml", "instruction.md", "environment/sim/taskspec.json", "environment/docker-compose.yaml",
                    "tests/contract.json"):
            if (t.parent / rel).is_file():
                (d / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(t.parent / rel, d / rel)
    # the copies keep the checkout's modes: a checkout without read access for other users (a restrictive umask or a
    # directory ACL) would fail the pre-start check build_context.readable, so the scratch tasks are made readable
    for dirpath, dirnames, filenames in os.walk(repo / "tasks"):
        os.chmod(dirpath, os.stat(dirpath).st_mode | 0o555)
        for n in filenames:
            q = os.path.join(dirpath, n)
            os.chmod(q, os.stat(q).st_mode | 0o444)
    (tmp / "fake_harbor").symlink_to(fake_harbor(tmp / "harbor_venv"))     # passes harbor_guard; records each trial
    sol_env = tmp / "sol.env"                     # placeholder values: nothing is called
    sol_env.write_text("AZURE_SOL_ENDPOINT=http://127.0.0.1:9\nAZURE_SOL_API_KEY=placeholder\n")
    (tmp / "codex.env").write_text("CODEX_ACCESS_TOKEN=placeholder-token\nCODEX_ACCOUNT_ID=placeholder-account\n")
    # a service guarantee is part of the backend's certification (an official Run requires it, a dev Run
    # waives it; the Run is then unofficial): this scratch host declares a passing full-load
    # result for every sport, slowdown and seat count of the tasks (framework/backends/base.py
    # declared_service_guarantees), so the Runner reaches the fake Harbor without a waiver
    rows = []
    sys.path.insert(0, str(ROOT))
    from framework.run import tasks as run_tasks  # noqa: PLC0415
    for t in sorted(packages()):
        try:
            sg = run_tasks.view(t.parent).requirements(False)["service_guarantee"]
        except Exception:  # noqa: BLE001  (a task the Runner cannot read is not run here)
            continue
        rows.append({"backend": "*", **sg, "result": "pass", "report": "test_model_lock scratch host"})
    (tmp / "service_guarantees.json").write_text(json.dumps(rows))
    return repo


def run(tmp: Path, repo: Path, script: str, *args: str, extra_env: dict | None = None) -> tuple[int, list[dict]]:
    out = tmp / "harbor_calls.jsonl"
    out.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("THINK_", "PLAYER_MODE_", "RCB_", "OPUS_ACCOUNT", "FABLE_ACCOUNT"))}
    env.update(EO_SERVICE_GUARANTEES=str(tmp / "service_guarantees.json"))
    env.update(HARBOR=str(tmp / "fake_harbor"), FAKE_HARBOR_OUT=str(out), SOL_ENV_FILE=str(tmp / "sol.env"),
               CODEX_ENV_FILE=str(tmp / "codex.env"))
    # the Runner under a fake Harbor: one Run (no rerun of the empty trial), no core reservation, no load admission,
    # the judge without docker, the Run records in the scratch directory, no snapshot watcher
    env.update(EO_MAX_RUNS="1", EO_POOL="off", EO_MAX_LOAD="1000000", EO_JUDGE_LOCAL="1", EO_REFUSED_WAIT_S="0",
               EO_MAX_REFUSALS="0", EO_RUNS_DIR=str(tmp / "runs"), RO_SNAPSHOTS="0")
    # the fake Harbor creates no docker network: the pre-start "networks" row must not depend on how many networks the
    # host's daemon has free (a shared host may have only docker's 31 default pools, most of them held by other users' networks)
    env.update(EO_DOCKER_NETWORK_POOL="1000000")
    env.update(extra_env or {})
    # an inherited lock must not leak into a seat: the runner sets every seat itself
    env.update(THINK_MODEL_A="stale-model", THINK_MODEL_B="stale-model",
               CODEX_ACCESS_TOKEN_A="stale-token", CODEX_ACCESS_TOKEN_B="stale-token",
               THINK_CHATGPT_MODEL_A="stale-model", THINK_CHATGPT_MODEL_B="stale-model")
    p = subprocess.run(["bash", str(repo / "tools" / "olympiad" / script), *args], cwd=repo, env=env,
                       capture_output=True, text=True, timeout=120)
    calls = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    return p.returncode, calls


ORACLE_SEAT = "players.harnesses.oracle_seat:OracleSeat"   # framework/backends/harbor.py


def seats_of(argv: list[str]) -> dict[str, str]:
    """{seat: agent spec} from the harbor arguments (`--seat A=module:Class@model` or `--seat A=oracle`)."""
    return {v.split("=", 1)[0]: v.split("=", 1)[1] for k, v in zip(argv, argv[1:]) if k == "--seat"}


def check_call(call: dict, players_by_seat: dict[str, str], toml: dict[str, dict]) -> None:
    seats = seats_of(call["argv"])
    assert set(players_by_seat) <= set(seats), (players_by_seat, seats)
    for seat, spec in seats.items():
        lock = call["env"].get(f"THINK_MODEL_{seat}")
        who = players_by_seat.get(seat, "nop")
        # fw-v1: the seat's arguments are players.toml's (players.py seat-args), the tool bans included
        argv = call["argv"]
        mine = [x for k, x in zip(argv, argv[1:]) if k in ("--seat", "--seat-kwarg") and x.startswith(f"{seat}=")
                or k == "--seat-kwarg" and x.startswith(f"{seat}:")]
        want = PLAYERS.seat_args(toml[who], seat)
        if want[1::2] == [f"{seat}=oracle"]:            # the Runner plays the reference player through its seat
            assert mine[:1] == [f"{seat}={ORACLE_SEAT}"] and len(mine) == 2 and \
                mine[1].startswith(f"{seat}:solution_dir=") and mine[1].endswith("/solution"), (seat, mine)
        else:                                           # adapter (rule 3: the seat lives until match end + grace)
            assert mine == want[1::2], (seat, who, mine, want)
        if toml[who].get("harness") == "claude-code":
            banned = next(x for x in mine if x.startswith(f"{seat}:disallowed_tools=")).split("=", 1)[1].split(",")
            assert set(PLAYERS.REQUIRED_DISABLED["claude-code"]) <= set(banned), (seat, who, banned)
        shells = call["env"].get(f"RO_AGENT_SHELLS_{seat}")
        want_shells = ",".join(PLAYERS.shell_markers(toml[who]["harness"])) if toml[who]["harness"] != "builtin" else ""
        assert shells == want_shells, (seat, who, shells, want_shells)
        if "@" in spec:                                   # a model seat
            model = spec.rsplit("@", 1)[1]
            assert lock, f"seat {seat} ({who}, {model}) starts without THINK_MODEL_{seat}"
            assert lock == PLAYERS.think_model(toml[who]), (seat, who, lock)
            assert lock_admits(lock, model), f"seat {seat}: lock {lock!r} refuses its own model {model!r}"
            others = [p for p in MODEL_PLAYERS
                      if PLAYERS.bare_model(toml[p]["model"]) != PLAYERS.bare_model(toml[who]["model"])]
            for o in others:                              # and refuses every other player's model
                assert not lock_admits(lock, toml[o]["model"]), (seat, lock, toml[o]["model"])
        else:                                             # a built-in seat: no model, no lock
            assert spec in ("oracle", "nop", ORACLE_SEAT) and lock == "", (seat, spec, lock)
        # the ChatGPT subscription (account_scope = "seat") reaches the *-sub seats only, never unsuffixed, with the
        # seat's pinned backend model (pinned-sub: gpt-test-deploy)
        token = call["env"].get(f"CODEX_ACCESS_TOKEN_{seat}")
        pin = call["env"].get(f"THINK_CHATGPT_MODEL_{seat}")
        if who in SUB_PLAYERS:
            assert token == "placeholder-token" and call["env"].get(f"CODEX_ACCOUNT_ID_{seat}") == "placeholder-account"
            assert spec == "players.harnesses.codex_chatgpt_think:CodexChatGPTThink@" + toml[who]["model"], spec
            assert pin == PLAYERS.chatgpt_model(toml[who]) and (pin == "gpt-test-deploy") == (who == "pinned-sub"), (who, pin)
            assert not pin or lock_admits(lock, pin), (who, lock, pin)          # the pinned model is the seat's own
            # the ChatGPT backend only (no OpenRouter fallback), at the API players' reasoning effort
            assert call["env"].get(f"THINK_OPENAI_ROUTE_{seat}") == "chatgpt", (seat, who, call["env"])
            assert f"{seat}:reasoning_effort=high" in call["argv"], (seat, who, call["argv"])
        else:                                             # every runner clears the other seats' copies
            assert not token and not pin, (seat, who, "has a CODEX_ACCESS_TOKEN or THINK_CHATGPT_MODEL")
            assert call["env"].get(f"THINK_OPENAI_ROUTE_{seat}") != "chatgpt", (seat, who)
    assert "CODEX_ACCESS_TOKEN" not in call["env"] and "CODEX_ACCOUNT_ID" not in call["env"], "unsuffixed CODEX_*"


def main() -> int:
    bad = 0
    tmp = Path(tempfile.mkdtemp(prefix="model-lock-test-"))
    toml = {p["id"]: p for p in PLAYERS.load()}
    toml.update((p["id"], p) for p in PLAYERS.tomllib.loads(FIXTURE_ROWS)["player"])

    def check(name, fn):
        nonlocal bad
        try:
            n = fn()
            print(f"ok   {name}" + (f" ({n} runs)" if n else ""))
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")

    def simple_reader_matches_tomllib():
        if PLAYERS.tomllib is None:
            raise RuntimeError("needs python >= 3.11 (tomllib) to compare against")
        full = PLAYERS.load()
        simple = PLAYERS.load_simple()
        assert full == simple, simple                     # every field (seat-args and entry read them on 3.10)
        text = (ROOT / "players" / "adapters.toml").read_text()
        assert PLAYERS.tomllib.loads(text) == PLAYERS.simple_toml(text), PLAYERS.simple_toml(text)
        assert [PLAYERS.think_model(p) for p in full if p["model"] != "*"] == \
               [PLAYERS.think_model(p) for p in simple if p["model"] != "*"]
        for pid in MODEL_PLAYERS:
            assert PLAYERS.think_model(toml[pid]), pid

    def think_model_cli_on_every_player():
        for pid, p in ((x["id"], x) for x in PLAYERS.load()):       # players.toml's rows (not the test rows)
            r = subprocess.run([sys.executable, str(ROOT / "players" / "players.py"), "think-model", pid],
                               capture_output=True, text=True)
            if p["model"] == "*":
                assert r.returncode == 1, (pid, r.stdout)
            else:
                assert r.returncode == 0 and r.stdout.strip() == PLAYERS.think_model(p), (pid, r.stdout, r.stderr)
        r = subprocess.run([sys.executable, str(ROOT / "players" / "players.py"), "think-model", "nobody"],
                           capture_output=True, text=True)
        assert r.returncode == 1

    repo = scratch_repo(tmp)

    def run_single_sets_the_lock():
        n = 0
        cases = [("badminton_g1-match-athlete-standard", {}), ("javelin-solo-engineer-standard", {})]
        for (task, extra), agent in itertools.product(cases, SINGLE_PLAYERS):
            rc, calls = run(tmp, repo, "run_solo.sh", "--task", task, "--agent", agent, "--level", "1",
                            "--seed", "1", extra_env=extra)
            assert rc == 0 and len(calls) == 1, (task, extra, agent, rc, calls)
            check_call(calls[0], {"A": agent}, toml)
            n += 1
        return n

    def run_duel_sets_the_lock():
        n = 0
        for task in ("badminton_g1-duel-athlete-standard", "curling_g1-duel-engineer-standard"):
            for a, b in itertools.product(DUEL_PLAYERS, DUEL_PLAYERS):
                rc, calls = run(tmp, repo, "run_duel.sh", "--task", task, "--a", a, "--b", b)
                assert rc == 0 and len(calls) == 1, (task, a, b, rc, calls)
                check_call(calls[0], {"A": a, "B": b}, toml)
                n += 1
        return n

    def run_race_sets_the_lock():
        n = 0
        for players in (["opus", "astra-sub", "astra62-sub", "fable52-cc322"], ["fable52-cc322", "opus", "pinned-sub",
                        "oracle"], ["astra62-sub", "astra62-sub", "astra-sub", "oracle"]):   # the race task's seats: A-D
            rc, calls = run(tmp, repo, "run_race.sh", "--players", ",".join(players))
            assert rc == 0 and len(calls) == 1, (players, rc, calls)
            check_call(calls[0], dict(zip("ABCD", players)), toml)
            n += 1
        for players in (["opus", "astra-sub", "astra62-sub"], ["opus", "astra-sub", "astra62-sub", "fable52-cc322", "oracle"]):
            rc, calls = run(tmp, repo, "run_race.sh", "--players", ",".join(players))
            assert rc != 0 and not calls, (players, rc, calls)    # one player per seat, or no race
        return n

    def run_team_sets_the_lock():
        n, seats = 0, []
        for a, b in itertools.product(RACE_TEAM_PLAYERS + ("oracle",), repeat=2):
            rc, calls = run(tmp, repo, "run_team.sh", "--a", a, "--b", b)
            assert rc == 0 and len(calls) == 1, (a, b, rc, calls)
            seats = list(seats_of(calls[0]["argv"]))                 # the default team task's seats (A1.. vs B1..)
            check_call(calls[0], {s: a if s[0] == "A" else b for s in seats}, toml)
            n += 1
        mixed = dict(zip(seats, (RACE_TEAM_PLAYERS + ("oracle",) * len(seats))[:len(seats)]))   # --players: a mixed team
        rc, calls = run(tmp, repo, "run_team.sh", "--players", ",".join(f"{s}={p}" for s, p in mixed.items()))
        assert rc == 0 and len(calls) == 1, (mixed, rc, calls)
        check_call(calls[0], mixed, toml)
        return n + 1

    def unknown_player_stops_before_harbor():
        for script, args in (("run_duel.sh", ["--a", "opus", "--b", "gpt-unknown"]),
                             ("run_solo.sh", ["--agent", "gpt-unknown", "--level", "1", "--seed", "1"]),
                             ("run_team.sh", ["--a", "gpt-unknown", "--b", "opus"]),
                             ("run_race.sh", ["--players", "opus,astra-sub,astra62-sub,gpt-unknown"])):
            rc, calls = run(tmp, repo, script, *args)
            assert rc != 0 and not calls, (script, rc, calls)

    def proxy_refuses_another_model_with_a_runner_lock():
        tp = load_module("ro_test_think_proxy", ROOT / "players" / "metering" / "test_think_proxy.py")
        up = ThreadingHTTPServer(("127.0.0.1", 0), tp.Upstream)
        threading.Thread(target=up.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{up.server_address[1]}"
        procs = []
        try:
            cases = {"opus": ("/v1/messages", "claude-opus-5-5", ["claude-fable-5-1", "claude-sonnet-5", "claude-haiku-5"]),
                     "astra62-sub": ("/v1/responses", "openai/gpt-6.2-astra", ["openai/gpt-6-astra", "gpt-7"]),
                     "astra-sub": ("/v1/responses", "openai/gpt-6-astra", ["openai/gpt-6.2-astra",
                                                                           "anthropic/claude-opus-5-5"]),
                     "pinned-sub": ("/v1/responses", "gpt-test-deploy", ["openai/gpt-6-astra", "gpt-7"])}
            for pid, (path, own, others) in cases.items():
                p, port = tp.start_proxy(tmp, base, THINK_MODEL=PLAYERS.think_model(toml[pid]))
                procs.append(p)
                hdr = {"anthropic-version": "2023-06-01"}
                body = (lambda m: {"model": m, "max_tokens": 5, "messages": []}) if path == "/v1/messages" else \
                       (lambda m: {"model": m, "input": "x"})
                for m in others:                          # first: a different model never becomes the lock
                    tp.SEEN.clear()
                    code, out = tp.call(port, "POST", path, body(m), hdr)
                    assert code == 403 and "model" in out["error"]["message"] and not tp.SEEN, (pid, m, code, out)
                tp.SEEN.clear()
                code, out = tp.call(port, "POST", path, body(own), hdr)
                assert code == 200 and len(tp.SEEN) == 1, (pid, own, code, out)
                blocked = [r for r in tp.calls(tmp, port) if r.get("blocked")]
                assert len(blocked) == len(others), blocked
        finally:
            for p in procs:
                p.terminate()
                p.wait(timeout=5)
            up.shutdown()

    tests = (simple_reader_matches_tomllib, think_model_cli_on_every_player, run_single_sets_the_lock,
             run_duel_sets_the_lock, run_race_sets_the_lock, run_team_sets_the_lock, unknown_player_stops_before_harbor,
             proxy_refuses_another_model_with_a_runner_lock)
    for f in tests:
        check(f.__name__, f)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
