#!/usr/bin/env python3
"""Unit tests of model entries on ComposeBackend (no docker; the credential loader runs bash): the Harbor environment
over a seat container, run_seat when the backend holds the seat, the seat driver's protocol, credentials by file
(the values never reach this process), the pre-start check for adapter seats, the adapter kwargs, the record scrub,
and the seat lifecycle at match end + grace (a harness exit is an event; a harness still running is reclaimed).

    python3 framework/backends/tests/test_compose_model.py
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import base, compose, docker as dk, model_seats as ms, seat_driver  # noqa: E402
from framework.backends.seat_env import SeatEnvironment, tar_dir_contents, tar_file  # noqa: E402
from framework.run import entries, tasks  # noqa: E402
from framework.run.tests import shapes  # noqa: E402

sys.path.insert(0, str(REPO / "players" / "harnesses"))
import seat_session  # noqa: E402

SECRET = "sk-test-0000-not-a-real-credential-9f3c"     # a fake value (public-clean: allow): never reaches this process


# Test rows for the API routes no released row uses (players/players.toml keeps the board entrants only); the proxy
# still serves these routes, so the credential plumbing is tested on them. Built as Entries, never written anywhere.
ROUTE_ROWS = {
    "router": {"model": "openrouter/openai/gpt-test", "route": "openrouter", "account_env": ["OPENROUTER_API_KEY"]},
    "azure": {"model": "openrouter/openai/gpt-test", "route": "azure",
              "account_env": ["AZURE_AI_ENDPOINT", "AZURE_AI_API_KEY", "AZURE_DEPLOYMENTS"]},
    "azure_sol": {"model": "openrouter/openai/gpt-test", "deployment": "gpt-test-deploy", "route": "azure_sol",
                  "account_env": ["AZURE_SOL_ENDPOINT", "AZURE_SOL_API_KEY", "AZURE_SOL_DEPLOYMENTS"]}}


def route_entry(route: str):
    """An Entry of a test row on an API route (ROUTE_ROWS): the Codex adapter, the route's credential names."""
    row = {"id": f"test-{route.replace('_', '-')}", "harness": "codex", "harness_version": "1",
           "agent_import_path": "players.harnesses.codex_chatgpt_think:CodexChatGPTThink", "play": ["program"],
           "agent_kwargs": {"version": "1", "reasoning_effort": "high"}, "disabled_tools": ["web_search"],
           "config_version": "1", **ROUTE_ROWS[route]}
    return entries.from_record(entries.record_of(row), row)


def view(name):
    d = tasks.locate(name)
    if (d / "manifest.lock.json").is_file() and not (d / "task.toml").is_file():
        tasks.ensure_package(d)
    return tasks.view(name)


class SeatEnv(unittest.TestCase):
    def test_exec_is_harbors_docker_exec(self):
        env = SeatEnvironment("cid123", "seat_a", default_user="player")
        self.assertEqual(env.exec_argv("echo hi"),
                         ["docker", "exec", "-u", "player", "cid123", "bash", "-c", "echo hi"])
        self.assertEqual(env.exec_argv("x", cwd="/app", env={"A": "1"}, user="root"),
                         ["docker", "exec", "-w", "/app", "-e", "A=1", "-u", "root", "cid123", "bash", "-c", "x"])
        self.assertEqual(SeatEnvironment("c").exec_argv("x"), ["docker", "exec", "c", "bash", "-c", "x"])  # image USER
        self.assertTrue(env.holds_seat)

    def test_scoped_env(self):
        env = SeatEnvironment("c")
        with env.scoped_exec_env({"K": "v"}):
            self.assertEqual(env._merge_env({"A": "1"}), {"A": "1", "K": "v"})
        self.assertIsNone(env._merge_env(None))

    def test_uploads_are_owned_by_root(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "s").mkdir()
            (Path(d) / "s" / "x.sh").write_text("echo")
            (Path(d) / "a.txt").write_text("a")
            for data, names in ((tar_file(Path(d) / "a.txt", "b.txt"), ["b.txt"]),
                                (tar_dir_contents(d), ["a.txt", "s", "s/x.sh"])):
                with tarfile.open(fileobj=io.BytesIO(data)) as t:
                    ms_ = t.getmembers()
                    self.assertEqual(sorted(m.name for m in ms_), names)
                    self.assertTrue(all(m.uid == 0 and m.gid == 0 and not m.uname for m in ms_))
            os.chmod(Path(d) / "a.txt", 0o644)                # a credential-class upload: owner-only in the tar
            os.chmod(Path(d) / "s" / "x.sh", 0o755)
            for data in (tar_file(Path(d) / "a.txt", "b.txt", private=True), tar_dir_contents(d, private=True)):
                with tarfile.open(fileobj=io.BytesIO(data)) as t:
                    modes = {m.name: m.mode & 0o7777 for m in t.getmembers()}
                    self.assertTrue(all(v & 0o077 == 0 for v in modes.values()), modes)
                    self.assertIn(modes.get("s", 0o700), (0o700,))
                    self.assertIn(modes.get("s/x.sh", 0o700), (0o700,))
            self.assertEqual(SeatEnvironment("c").exec_argv("x")[:2], ["docker", "exec"])

    def test_a_timeout_raises_like_harbor(self):
        env = SeatEnvironment("c", docker="sleep")      # `sleep exec ...` fails fast; use a real slow argv below

        async def slow():
            return await env._run(["sleep", "5"], timeout_sec=0.3)
        with self.assertRaises(RuntimeError) as e:
            asyncio.run(slow())
        self.assertIn("timed out", str(e.exception))


class FakeAgent:
    def __init__(self):
        self.cmds = []

    async def exec_as_agent(self, environment, command, timeout_sec=None, **kw):
        self.cmds.append(command)
        return types.SimpleNamespace(stdout="", return_code=0)


class RunSeatHook(unittest.TestCase):
    def test_the_backend_holds_the_seat(self):
        """On a SeatEnvironment run_seat only runs the harness: no `game status` polling, no grace wait; the exit
        is noted (harness_exit.json) and the adapter returns at once."""
        agent, done = FakeAgent(), []

        async def harness():
            done.append(1)
        asyncio.run(asyncio.wait_for(seat_session.run_seat(agent, SeatEnvironment("c"), harness()), 5))
        self.assertEqual(done, [1])
        self.assertFalse(any("game status" in c for c in agent.cmds))
        self.assertTrue(any("harness_exit.json" in c and "ok" in c for c in agent.cmds))

    def test_a_failing_harness_is_reraised_and_noted(self):
        agent = FakeAgent()

        async def harness():
            raise ValueError("exit 3")
        with self.assertRaises(ValueError):
            asyncio.run(seat_session.run_seat(agent, SeatEnvironment("c"), harness()))
        self.assertTrue(any("harness_exit.json" in c and "ValueError" in c for c in agent.cmds))

    def test_harbor_environments_keep_the_old_lifecycle(self):
        self.assertFalse(getattr(types.SimpleNamespace(), "holds_seat", False))


class Driver(unittest.TestCase):
    def spec(self, d: Path, **kw) -> dict:
        (d / "instr.md").write_text("play well")
        return {"seat": "A", "container": "cid", "service": "seat_a", "user": "player",
                "import_path": "framework.backends.tests.standin_adapter:StandIn", "model_name": "m/x",
                "kwargs": kw, "instruction_file": str(d / "instr.md"), "logs_dir": str(d / "host"),
                "status_dir": str(d / "st"), "setup_timeout_s": 2, "session_id": "p__seat_A"}

    def test_setup_then_run(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rc = asyncio.run(seat_driver.drive(self.spec(d, think_proxy_url="http://sim:18090/v1"),
                                               stdin=io.StringIO("run\n")))
            self.assertEqual(rc, 0)
            st = json.loads((d / "st" / "setup.json").read_text())
            self.assertTrue(st["ok"])
            self.assertEqual(st["agent"]["name"], "stand-in")
            seen = json.loads((d / "host" / "setup.json").read_text())
            self.assertEqual((seen["container"], seen["user"], seen["holds_seat"]), ("cid", "player", True))
            self.assertEqual(seen["kw"], {"think_proxy_url": "http://sim:18090/v1"})
            self.assertEqual((d / "host" / "run.txt").read_text(), "play well")
            ex = json.loads((d / "st" / "exit.json").read_text())
            self.assertTrue(ex["ok"] and ex["ran"] and ex["finished_t"])

    def test_the_agents_own_env_reaches_its_execs(self):
        """As Harbor's trial: setup and run inside scoped_exec_env(agent.extra_env)."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(asyncio.run(seat_driver.drive(self.spec(d, with_env=True), stdin=io.StringIO("run\n"))), 0)
            self.assertEqual(json.loads((d / "host" / "setup.json").read_text())["env"], {"STANDIN_FLAG": "1"})

    def test_not_told_to_run(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(asyncio.run(seat_driver.drive(self.spec(d), stdin=io.StringIO(""))), 3)
            self.assertFalse(json.loads((d / "st" / "exit.json").read_text())["ran"])
            self.assertFalse((d / "host" / "run.txt").exists())

    def test_failures(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(asyncio.run(seat_driver.drive(self.spec(d, fail_setup=True), stdin=io.StringIO("run\n"))),
                             2)
            st = json.loads((d / "st" / "setup.json").read_text())
            self.assertEqual((st["ok"], st["error"]["type"]), (False, "RuntimeError"))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(asyncio.run(seat_driver.drive(self.spec(d, setup_s=5), stdin=io.StringIO("run\n"))), 2)
            self.assertIn("timed out", json.loads((d / "st" / "setup.json").read_text())["error"]["message"])
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(asyncio.run(seat_driver.drive(self.spec(d, fail_run=True), stdin=io.StringIO("run\n"))), 1)
            ex = json.loads((d / "st" / "exit.json").read_text())
            self.assertEqual((ex["ok"], ex["exception"]["type"]), (False, "RuntimeError"))

    def test_the_process_protocol(self):
        """The real child process: setup record, then the word on stdin, then the exit record."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            spec = self.spec(d)
            drv = ms.spawn(sys.executable, spec, Path(spec["status_dir"]))
            ms.await_setup({"A": drv}, 30, poll_s=0.1)
            ms.tell_run(drv)
            self.assertEqual(drv.proc.wait(30), 0)
            self.assertTrue(ms.exit_record(drv)["ok"])
            ms.stop(drv)
            (d / "b").mkdir()
            spec2 = self.spec(d / "b", fail_setup=True)
            drv2 = ms.spawn(sys.executable, spec2, Path(spec2["status_dir"]))
            with self.assertRaises(base.BackendError) as e:
                ms.await_setup({"A": drv2}, 30, poll_s=0.1)
            self.assertIn("harness install failed", str(e.exception))
            ms.stop(drv2)


class Credentials(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.f = Path(self.tmp.name) / "creds.env"
        self.f.write_text(f"OPENROUTER_API_KEY={SECRET}\nOTHER_TOKEN='{SECRET}-2'\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_sources(self):
        router = route_entry("router")
        self.assertEqual(ms.credential_sources("A", router, str(self.f), []),
                         [{"var": "OPENROUTER_API_KEY", "to": "OPENROUTER_API_KEY_A", "file": str(self.f),
                           "from": "OPENROUTER_API_KEY"}])
        self.assertEqual(ms.credential_sources("A", router, None, []), [])
        opus = entries.resolve("opus")
        rows = ms.credential_sources("B", opus, None, [{"seat": "B", "var": "CLAUDE_CODE_OAUTH_TOKEN", "file": "/x",
                                                         "from": "CLAUDE_TOKEN_SECOND_ACCOUNT"}])
        self.assertEqual([(r["to"], r["from"]) for r in rows], [("CLAUDE_CODE_OAUTH_TOKEN_B", "CLAUDE_TOKEN_SECOND_ACCOUNT")])

    def test_values_stay_in_the_child(self):
        """The loader exports the value to the command it runs; this process sees only names."""
        secrets = [(str(self.f), "OPENROUTER_API_KEY", "OPENROUTER_API_KEY_A"), (str(self.f), "NOPE", "NOPE_A"),
                   (str(self.f), "OTHER_TOKEN", "OTHER_TOKEN_A")]
        argv, env = dk.with_secrets(["sh", "-c", f'[ "$OPENROUTER_API_KEY_A" = "{SECRET}" ] && '
                                     f'[ "$OTHER_TOKEN_A" = "{SECRET}-2" ] && [ -z "$NOPE_A" ] && '
                                     '[ -z "$EO_CRED_0_FILE" ] && echo child-ok'], dk.minimal_env(), secrets)
        self.assertNotIn(SECRET, json.dumps(env))
        r = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(r.stdout.strip(), "child-ok", r.stderr)
        self.assertNotIn(SECRET, r.stdout + r.stderr)
        self.assertEqual(dk.found_secrets(r.stderr), {"OPENROUTER_API_KEY_A": True, "NOPE_A": False,
                                                      "OTHER_TOKEN_A": True})
        self.assertEqual(dk.probe_secrets(secrets), {"OPENROUTER_API_KEY_A": True, "NOPE_A": False,
                                                     "OTHER_TOKEN_A": True})
        self.assertNotIn(SECRET, os.environ.get("OPENROUTER_API_KEY_A", ""))

    def test_check_row(self):
        router = route_entry("router")
        slot = 'X: "${OPENROUTER_API_KEY_A:-}"'
        rows = ms.credential_sources("A", router, str(self.f), [])
        ok = ms.credential_row("A", router, slot, rows)
        self.assertTrue(ok["ok"], ok)
        self.assertNotIn(SECRET, json.dumps(ok))
        self.assertFalse(ms.credential_row("A", router, slot, [])["ok"])                      # no file given
        self.assertFalse(ms.credential_row("A", router, "", rows)["ok"])                      # no per-seat slot
        gone = [dict(r, file=str(self.f) + ".missing") for r in rows]
        self.assertFalse(ms.credential_row("A", router, slot, gone)["ok"])                    # unreadable
        absent = [dict(r, **{"from": "NOT_THERE"}) for r in rows]
        self.assertFalse(ms.credential_row("A", router, slot, absent)["ok"])                  # not in the file
        self.assertTrue(ms.credential_row("A", entries.resolve("oracle"), "", [])["ok"])    # none declared

    def test_required_variables_follow_the_gateway(self):
        """The variables the pre-start check requires are the ones players/metering/think_proxy.py reads per route;
        the other declared ones (a second account, the Azure pool) are optional."""
        proxy = (REPO / "players" / "metering" / "think_proxy.py").read_text()
        for route, names in entries.pl().GATEWAY_CREDENTIALS.items():
            for v in names:
                self.assertIn(f'"{v}"', proxy, (route, v))
        req = {p: ms.required_credentials(entries.resolve(p)) for p in
               ("opus", "fable52-cc322", "astra-sub", "oracle", "stub-wake")}
        req.update((r, ms.required_credentials(route_entry(r))) for r in ROUTE_ROWS)
        self.assertEqual(req, {"opus": ["CLAUDE_CODE_OAUTH_TOKEN"], "fable52-cc322": ["CLAUDE_CODE_OAUTH_TOKEN"],
                               "azure": ["AZURE_AI_ENDPOINT", "AZURE_AI_API_KEY"],
                               "azure_sol": ["AZURE_SOL_ENDPOINT", "AZURE_SOL_API_KEY"],
                               "astra-sub": ["CODEX_ACCESS_TOKEN", "CODEX_ACCOUNT_ID"],
                               "router": ["OPENROUTER_API_KEY"],
                               "oracle": [], "stub-wake": []})
        for p in entries.legal_ids():                    # every model player's required variables are declared
            ev = entries.resolve(p)
            refs = (ev.record.get("credentials") or {}).get("refs") or []
            self.assertTrue(set(ms.required_credentials(ev)) <= set(refs), p)

    def test_a_mistyped_source_is_refused_naming_seat_and_variable(self):
        """--credential A:CLAUDE_CODE_OAUTH_TOKEN=FILE:<a variable the file lacks>, while the optional
        second account came from the env file: the old check (any one declared variable found) let the match start."""
        f = Path(self.tmp.name) / "accounts.env"
        f.write_text(f"CLAUDE_TOKEN_REAL={SECRET}\nCLAUDE_CODE_OAUTH_TOKEN_2={SECRET}-2\nCLAUDE_TOKEN_EMPTY=\n")
        opus = entries.resolve("opus")
        slot = 'X: "${CLAUDE_CODE_OAUTH_TOKEN_A:-}"\nY: "${CLAUDE_CODE_OAUTH_TOKEN_2_A:-}"'

        def row(src, env_file=str(f)):
            rows = ms.credential_sources("A", opus, env_file, [{"seat": "A", "var": "CLAUDE_CODE_OAUTH_TOKEN",
                                                                 "file": str(f), "from": src}])
            return ms.credential_row("A", opus, slot, rows)
        bad = row("CLAUDE_TOKEN_TYPO")
        self.assertFalse(bad["ok"], bad)
        self.assertTrue(bad["offer"].startswith("seat A: credential not set: CLAUDE_CODE_OAUTH_TOKEN "
                                                "(CLAUDE_TOKEN_TYPO in "), bad["offer"])
        self.assertNotIn(SECRET, json.dumps(bad))
        self.assertNotIn(str(len(SECRET)), bad["offer"])                   # no length either
        self.assertFalse(row("CLAUDE_TOKEN_EMPTY")["ok"])                   # set but empty: the gateway lacks it too
        self.assertTrue(row("CLAUDE_TOKEN_REAL")["ok"])
        self.assertTrue(row("CLAUDE_TOKEN_REAL", env_file=None)["ok"])     # the second account is optional

    def test_every_required_variable_of_a_route(self):
        f = Path(self.tmp.name) / "azure.env"
        f.write_text(f"AZURE_AI_ENDPOINT=https://example.invalid\nAZURE_DEPLOYMENTS=a,b\n")
        astra = route_entry("azure")
        rows = ms.credential_sources("B", astra, str(f), [])
        slot = "".join("${%s_B" % v for v in ("AZURE_AI_ENDPOINT", "AZURE_AI_API_KEY", "AZURE_DEPLOYMENTS"))
        r = ms.credential_row("B", astra, slot, rows)
        self.assertFalse(r["ok"])
        self.assertIn("seat B: credential not set: AZURE_AI_API_KEY", r["offer"])
        f.write_text(f"AZURE_AI_ENDPOINT=https://example.invalid\nAZURE_AI_API_KEY={SECRET}\n")
        r = ms.credential_row("B", astra, slot, rows)
        self.assertTrue(r["ok"], r)                                        # the pool (AZURE_DEPLOYMENTS) is optional
        self.assertNotIn(SECRET, json.dumps(r))

    def test_after_loading_a_missing_variable_stops_the_start(self):
        """The backends' second look, once the values were loaded (compose `up`, the apptainer world's env file, the
        node's report): BackendError naming the seat and the variable."""
        opus, router = entries.resolve("opus"), route_entry("router")
        src = {"A": ms.credential_sources("A", opus, "/f", []), "B": ms.credential_sources("B", router, "/f", [])}
        ents = {"A": opus, "B": router}
        ms.check_found(src, {"CLAUDE_CODE_OAUTH_TOKEN_A": True, "OPENROUTER_API_KEY_B": True}, ents)
        with self.assertRaises(base.BackendError) as e:
            ms.check_found(src, {"CLAUDE_CODE_OAUTH_TOKEN_2_A": True, "OPENROUTER_API_KEY_B": True}, ents)
        self.assertIn("seat A: credential not set: CLAUDE_CODE_OAUTH_TOKEN", str(e.exception))
        self.assertNotIn("seat B", str(e.exception))

    def test_apptainer_row_probes_local_and_remote_files(self):
        """The apptainer backend's pre-start row (local and slurm schedulers alike): a local file is probed here, a
        `remote:` one on the submit side by a shell that answers found / none only."""
        from framework.backends import apptainer

        class Tr:                                         # the submit side is this host here
            def exists(self, p):
                return Path(p).exists()

            def run(self, cmd, **kw):
                assert SECRET not in cmd
                return subprocess.run(["bash", "-c", cmd], capture_output=True, timeout=30)
        router = route_entry("router")
        slot = "${OPENROUTER_API_KEY_A"
        os.chmod(self.f, 0o600)
        for prefix in ("", "remote:"):
            rows = ms.credential_sources("A", router, None, [{"seat": "A", "var": "OPENROUTER_API_KEY",
                                                             "file": prefix + str(self.f), "from": "OTHER_TOKEN"}])
            r = apptainer._credential_row("A", router, slot, rows, Tr())
            self.assertTrue(r["ok"], (prefix, r))
            rows[0]["from"] = "OPENROUTER_KEY_TYPO"
            r = apptainer._credential_row("A", router, slot, rows, Tr())
            self.assertFalse(r["ok"], (prefix, r))
            self.assertIn("seat A: credential not set: OPENROUTER_API_KEY (OPENROUTER_KEY_TYPO in", r["offer"])
            self.assertNotIn(SECRET, json.dumps(r))

    def test_a_remote_credentials_file_others_can_read_is_refused_on_the_submit_side(self):
        from framework.backends import apptainer

        class Tr:                                         # the submit side is this host here
            def exists(self, p):
                return Path(p).exists()

            def run(self, cmd, **kw):
                return subprocess.run(["bash", "-c", cmd], capture_output=True, timeout=30)
        router = route_entry("router")
        rows = ms.credential_sources("A", router, None, [{"seat": "A", "var": "OPENROUTER_API_KEY",
                                                         "file": "remote:" + str(self.f), "from": "OTHER_TOKEN"}])
        os.chmod(self.f, 0o644)
        r = apptainer._credential_row("A", router, "${OPENROUTER_API_KEY_A", rows, Tr())
        self.assertFalse(r["ok"], r)
        self.assertIn("mode 644", r["offer"])
        self.assertNotIn(SECRET, json.dumps(r))
        os.chmod(self.f, 0o600)
        self.assertTrue(apptainer._credential_row("A", router, "${OPENROUTER_API_KEY_A", rows, Tr())["ok"])

    def test_a_remote_credentials_file_inside_the_checkout_or_workdir_is_refused(self):
        """`remote:PATH` inside the repository (a submit side that is this machine) gets the same one line as a local
        file there; inside the site's work directory (shared with the nodes) it is refused too; a path that cannot be
        resolved is refused. A file outside both passes."""
        import shutil  # noqa: PLC0415
        from framework.backends import apptainer
        from framework.run import credperm

        class Tr:
            remote = False

            def __init__(self, workdir=""):
                self.site = types.SimpleNamespace(workdir=workdir)

            def exists(self, p):
                return Path(p).exists()

            def run(self, cmd, **kw):
                return subprocess.run(["bash", "-c", cmd], capture_output=True, timeout=30)
        router = route_entry("router")
        inside = Path(tempfile.mkdtemp(prefix=".eo-test-creds-", dir=REPO / "build" if (REPO / "build").is_dir()
                                       else REPO))
        try:
            f = inside / "creds.env"
            f.write_text(self.f.read_text())
            os.chmod(f, 0o600)
            os.chmod(self.f, 0o600)

            def row(path, tr):
                rows = ms.credential_sources("A", router, None, [{"seat": "A", "var": "OPENROUTER_API_KEY",
                                                                 "file": "remote:" + str(path), "from": "OTHER_TOKEN"}])
                return apptainer._credential_row("A", router, "${OPENROUTER_API_KEY_A", rows, tr)
            r = row(f, Tr())
            self.assertFalse(r["ok"], r)
            self.assertEqual(r["offer"], credperm.inside_message(f"remote:{f}"))
            self.assertIsNotNone(credperm.check_secret_file(f))                  # the local rule, the same line
            r = row(self.f, Tr(workdir=str(self.f.parent)))
            self.assertFalse(r["ok"], r)
            self.assertIn("inside the site's work directory", r["offer"])
            self.assertTrue(row(self.f, Tr())["ok"])
            remote = Tr()
            remote.remote = True                                                # another machine: no checkout here
            self.assertTrue(row(f, remote)["ok"])

            class NoResolve(Tr):
                def run(self, cmd, **kw):
                    if cmd.startswith("readlink"):
                        return subprocess.CompletedProcess(cmd, 1, b"", b"")
                    return super().run(cmd, **kw)
            self.assertIn("could not be resolved", row(self.f, NoResolve())["offer"])
            self.assertNotIn(SECRET, json.dumps(r))
        finally:
            shutil.rmtree(inside, ignore_errors=True)

    def test_record_has_names_only(self):
        rows = {"A": ms.credential_sources("A", route_entry("router"), str(self.f), [])}
        rec = ms.credentials_record(rows, {"OPENROUTER_API_KEY_A": True})
        self.assertEqual(rec["seats"]["A"][0]["found"], True)
        self.assertNotIn(SECRET, json.dumps(rec))

    def test_scrub(self):
        env = {"RO_SEED": "7", "RO_SEAT_ENV_OPENROUTER_API_KEY_A": SECRET, "OPENROUTER_API_KEY": SECRET,
               "CLAUDE_CODE_OAUTH_TOKEN": SECRET, "AZURE_AI_ENDPOINT": "https://x", "OMP_NUM_THREADS": "1",
               "MY_SECRET_THING": SECRET, "CUSTOM_CRED": SECRET}
        out = compose.scrub_env(env, {"CUSTOM_CRED"})
        self.assertEqual(out, {"OMP_NUM_THREADS": "1"})


class CommandLine(unittest.TestCase):
    def test_credential_and_seat_env_flags(self):
        from framework import cli  # noqa: PLC0415
        self.assertEqual(cli._credentials(["A:CLAUDE_CODE_OAUTH_TOKEN=/s/tokens.env:CLAUDE_TOKEN_X",
                                           "B:OPENROUTER_API_KEY=/r/.env"]),
                         [{"seat": "A", "var": "CLAUDE_CODE_OAUTH_TOKEN", "file": "/s/tokens.env",
                           "from": "CLAUDE_TOKEN_X"},
                          {"seat": "B", "var": "OPENROUTER_API_KEY", "file": "/r/.env", "from": "OPENROUTER_API_KEY"}])
        for bad in ("A=OPENROUTER_API_KEY", "A:1BAD=/f", "A:VAR="):
            with self.assertRaises(SystemExit):
                cli._credentials([bad])
        a = cli.build_parser().parse_args(["run", "--task", "t", "--entry", "e", "--seat-env",
                                           "A:AZURE_DEPLOYMENTS=x,y", "--credential", "A:V=/f", "--env-file", "/g"])
        self.assertEqual((a.seat_env, a.credential, a.env_file), (["A:AZURE_DEPLOYMENTS=x,y"], ["A:V=/f"], "/g"))
        from framework.run.legacy import seat_env_of  # noqa: PLC0415
        self.assertEqual(seat_env_of(a.seat_env), {"A": {"AZURE_DEPLOYMENTS_A": "x,y"}})


class Adapters(unittest.TestCase):
    def test_launchable(self):
        be = compose.ComposeBackend(log=lambda *a: None)
        for pid in ("opus", "astra-sub", "kimi", "gemini", "deepseek-flash-sh", "glm-flash-sh", "oracle", "nop"):
            self.assertIsNone(be.launchable(entries.resolve(pid)), pid)
        for r in ROUTE_ROWS:
            self.assertIsNone(be.launchable(route_entry(r)), r)
        rec = dict(entries.resolve("oracle").record)
        rec.pop("entry_digest")
        rec["harness"] = dict(rec["harness"], adapter={"ref": "elsewhere.agents:Foreign",
                                                        "digest": "sha256:" + "0" * 64})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.json"
            p.write_text(json.dumps(rec))
            self.assertIsNotNone(be.launchable(entries.resolve(str(p))))
        self.assertTrue(ms.is_adapter(entries.resolve("opus")))
        self.assertFalse(ms.is_adapter(entries.resolve("oracle")))

    def test_an_entry_from_the_store_launches_like_players_toml(self):
        """`eo run` keeps its entries in runs/_entries and the Runner resolves the fixture's EntryRef from there: the
        launch must still get the adapter's provider-qualified model name (an adapter may refuse a bare one)."""
        with tempfile.TemporaryDirectory() as d:
            for pid in ("astra-sub", "opus", "glm-flash-sh"):
                ev = entries.resolve(pid)
                entries.keep(ev, Path(d))
                back = entries.resolve(ev.ref, Path(d))
                self.assertEqual((back.player.get("model"), back.digest), (ev.player.get("model"), ev.digest), pid)
            rec = dict(entries.resolve("astra-sub").record)   # a frozen record players.toml no longer matches
            rec.pop("entry_digest")
            rec["version"] = 99
            rec["entry_id"] = "astra-sub@v99"
            p = Path(d) / "old.json"
            p.write_text(json.dumps(rec))
            old = entries.resolve(str(p))
            self.assertEqual(old.player.get("model"), "gpt-6-astra")         # its own fields (row_of)

    def test_kwargs_like_harbor(self):
        router = route_entry("router")
        kw = ms.adapter_kwargs(router, {"agent_kwargs": {"think_proxy_url": "http://sim:18091/v1", "version": "0"}},
                               Path("/t"), {"reasoning_effort": "low"})
        self.assertEqual(kw, {"think_proxy_url": "http://sim:18091/v1", "version": "1", "reasoning_effort": "low"})
        rec = dict(entries.resolve("oracle").record)
        rec.pop("entry_digest")
        rec["harness"] = dict(rec["harness"], adapter={"ref": ms.ORACLE_SEAT, "digest": "sha256:" + "0" * 64})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.json"
            p.write_text(json.dumps(rec))
            seat = entries.resolve(str(p))
        self.assertTrue(ms.is_adapter(seat))
        self.assertEqual(ms.adapter_kwargs(seat, {}, Path("/t"), {"detach": "1"}),
                         {"solution_dir": "/t/solution", "detach": "1"})

    def test_stub_load_gets_the_seat_memory(self):
        """The full-load seat (stub-load) is told the seat's declared memory (apptainer hides the cgroup limit)."""
        stub = entries.resolve("stub-load")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "taskspec.json").write_text(json.dumps({"schema": "eo-taskspec/1",
                                                               "seat_resources": {"memory": "32GiB"}}))
            self.assertEqual(ms.seat_memory_mb(Path(d)), 32768)
            self.assertEqual(ms.adapter_kwargs(stub, {}, Path(d)).get("seat_memory_mb"), 32768)
            self.assertEqual(ms.seat_memory_mb(Path(d) / "none"), 0)

    def test_task_seats_and_instruction(self):
        tv = view(shapes.duel())
        seats = ms.task_seats(tv.path)
        self.assertEqual(sorted(seats), ["A", "B"])
        self.assertTrue(all(seats[s]["agent_kwargs"].get("think_proxy_url") for s in seats))
        self.assertTrue(all(seats[s]["setup_networks"] for s in seats))
        self.assertTrue(ms.instruction(tv.path, seats["A"]).strip())
        self.assertEqual(ms.strip_canary("<!-- canary GUID x -->\n\nhello\n"), "hello\n")


class PreStart(unittest.TestCase):
    def setUp(self):
        shapes.images_on_host(self)          # a CI host without the sport images (GitHub-hosted)
        os.environ["EO_POOL"] = "off"
        self.tmp = tempfile.TemporaryDirectory()
        self.f = Path(self.tmp.name) / "creds.env"
        self.f.write_text(f"OPENROUTER_API_KEY={SECRET}\n")
        tv = view(shapes.duel())      # a host with a passing full-load test for the duel (never waived, 10-21)
        g = Path(self.tmp.name) / "service_guarantees.json"
        g.write_text(json.dumps([{"sport": tv.sport, "slowdown": tv.slowdown, "seats": len(tv.seats),
                                  "result": "pass", "report": "test"}]))
        os.environ["EO_SERVICE_GUARANTEES"] = str(g)

    def tearDown(self):
        os.environ.pop("EO_POOL", None)
        os.environ.pop("EO_SERVICE_GUARANTEES", None)
        self.tmp.cleanup()

    def be(self, **kw):
        b = compose.ComposeBackend(log=lambda *a: None, **kw)
        b.free_networks = lambda: 100
        return b

    def check(self, be, ents):
        tv = view(shapes.duel())
        ok_rt = {"name": "seat_adapters", "need": "pinned", "offer": "py", "ok": True}
        with mock.patch.object(ms, "runtime_row", lambda: ok_rt):
            return be.check("ADHOC-x/run-1", tv.requirements(), ents, task=tv, mode="dev")

    def test_model_seat_with_its_credentials_is_accepted(self):
        ents = {"A": route_entry("router"), "B": entries.resolve("oracle")}
        pre = self.check(self.be(env_file=str(self.f)), ents)
        self.assertEqual(pre["result"], "accept", [c for c in pre["checks"] if not (c["ok"] or c.get("waived"))])
        names = {c["name"]: c for c in pre["checks"]}
        self.assertTrue(names["credentials.A"]["ok"] and names["launch.A"]["ok"] and names["seat_spec.A"]["ok"])
        self.assertNotIn("credentials.B", names)
        self.assertNotIn(SECRET, json.dumps(pre))

    def test_without_credentials_it_is_refused_even_in_dev_mode(self):
        ents = {"A": route_entry("router"), "B": entries.resolve("oracle")}
        pre = self.check(self.be(), ents)
        self.assertEqual(pre["result"], "refuse")
        bad = [c["name"] for c in pre["checks"] if not (c["ok"] or c.get("waived"))]
        self.assertEqual(bad, ["credentials.A"])

    def test_a_required_variable_missing_is_refused_even_in_dev_mode(self):
        """The compose backend's pre-start check: opus on seat A with its token from a variable the file lacks (the
        optional second account present) is refused, naming the seat and the variable; nothing starts."""
        f = Path(self.tmp.name) / "accounts.env"
        f.write_text(f"CLAUDE_CODE_OAUTH_TOKEN_2={SECRET}\nCLAUDE_TOKEN_REAL={SECRET}\n")
        ents = {"A": entries.resolve("opus"), "B": entries.resolve("oracle")}
        typo = [{"seat": "A", "var": "CLAUDE_CODE_OAUTH_TOKEN", "file": str(f), "from": "CLAUDE_TOKEN_TYPO"}]
        pre = self.check(self.be(env_file=str(f), credentials=typo), ents)
        self.assertEqual(pre["result"], "refuse")
        self.assertIsNone(pre["reservation"])
        bad = [c for c in pre["checks"] if not (c["ok"] or c.get("waived"))]
        self.assertEqual([c["name"] for c in bad], ["credentials.A"])
        self.assertIn("seat A: credential not set: CLAUDE_CODE_OAUTH_TOKEN", bad[0]["offer"])
        self.assertNotIn(SECRET, json.dumps(pre))
        good = [dict(typo[0], **{"from": "CLAUDE_TOKEN_REAL"})]
        pre = self.check(self.be(env_file=str(f), credentials=good), ents)
        self.assertEqual(pre["result"], "accept", [c for c in pre["checks"] if not (c["ok"] or c.get("waived"))])

    def test_without_the_pinned_fork_it_is_refused(self):
        tv = view(shapes.duel())
        ents = {"A": route_entry("router"), "B": entries.resolve("oracle")}
        no = {"name": "seat_adapters", "need": "pinned", "offer": "not the fork", "ok": False}
        with mock.patch.object(ms, "runtime_row", lambda: no):
            pre = self.be(env_file=str(self.f)).check("ADHOC-x/run-1", tv.requirements(), ents, task=tv, mode="dev")
        self.assertEqual(pre["result"], "refuse")
        self.assertIsNone(pre["reservation"])

    def test_network_capacity_is_not_waived_for_adapter_seats(self):
        ents = {"A": route_entry("router"), "B": entries.resolve("oracle")}
        be = self.be(env_file=str(self.f))
        be.free_networks = lambda: 2                    # the duel needs 2n+1 = 5
        pre = self.check(be, ents)
        self.assertEqual(pre["result"], "refuse")
        row = next(c for c in pre["checks"] if c["name"] == "networks")
        self.assertFalse(row["ok"] or row.get("waived"))
        ents = {s: entries.resolve("oracle") for s in ents}
        tv = view(shapes.duel())        # built-in entries: as before (lean: a network per seat, per practice NPC)
        be.free_networks = lambda: be.networks_needed(tv.requirements(), ents, task=tv)
        self.assertEqual(self.check(be, ents)["result"], "accept")

    def test_built_in_entries_need_neither(self):
        tv = view(shapes.duel())
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        pre = self.be().check("ADHOC-x/run-1", tv.requirements(), ents, task=tv, mode="dev")
        self.assertEqual(pre["result"], "accept")
        self.assertFalse([c for c in pre["checks"] if c["name"] in ("seat_adapters",) or c["name"].startswith(
            "credentials.")])


class Provision(unittest.TestCase):
    def test_an_operator_stop_during_the_install_releases_the_stack(self):
        """SIGINT / SIGTERM (KeyboardInterrupt) while the harnesses install: provision releases what it started
        (the Runner has no handle to release yet)."""
        tv = view(shapes.duel())
        released = []

        class FakeProject:
            def __init__(self, project, *a, **kw):
                self.project, self.built, self.services = project, {}, {}

            def prepare(self, extra=None):
                pass

            def up(self, **kw):
                return {}

            def exec(self, *a, **kw):
                return None

        be = compose.ComposeBackend(log=lambda *a: None)
        with tempfile.TemporaryDirectory() as d:
            plan = base.Plan(run_id="ADHOC-x/run-1", run_dir=Path(d), task=tv, fixture={},
                             entries={s: route_entry("router") for s in tv.seats})
            stop = KeyboardInterrupt("operator stop")
            with mock.patch.object(compose.dk, "ComposeProject", FakeProject), \
                    mock.patch.object(compose.dk, "inspect", lambda ids: []), \
                    mock.patch.object(compose.dk, "project_containers", lambda p: []), \
                    mock.patch.multiple(compose.ComposeBackend, _check_lock=lambda *a: None,
                                        _watch_events=lambda *a: None, _credentials_found=lambda *a: None,
                                        _home=lambda *a: "/home/player", _world_probe=lambda *a: {},
                                        _gpu_check=lambda *a: {},
                                        _install=mock.Mock(side_effect=stop),
                                        release=lambda self, h: released.append(h)):
                with self.assertRaises(KeyboardInterrupt):
                    be.provision(plan)
            self.assertEqual(len(released), 1)


class Lifecycle(unittest.TestCase):
    """At match end + grace every seat is reclaimed: an exited harness was an event (harness_exit, its own time);
    one still running is reclaimed (harness_reclaimed, after the match: no fault) and its driver stopped; the seats'
    containers stop."""

    def handle(self, d: Path, drivers: dict):
        tv = view(shapes.duel())
        calls = []
        proj = types.SimpleNamespace(project="eo-x-r1", dc=lambda *a, **kw: calls.append(a),
                                     read=lambda svc, path: None, exec=lambda *a, **kw: None)
        plan = types.SimpleNamespace(task=tv, entries={s: route_entry("router") for s in tv.seats},
                                     grace_s=5.0, run_dir=d)
        h = compose.ComposeHandle.__new__(compose.ComposeHandle)
        h.plan, h.p, h.events = plan, proj, base.EventLog(d / "events.jsonl")
        h.seat_svc, h.harness_done, h.drivers, h.reclaimed = dict(tv.services), {}, drivers, False
        return h, calls

    def driver(self, d: Path, seat: str, argv, exit_rec=None):
        sd = d / seat
        sd.mkdir(parents=True)
        if exit_rec:
            (sd / "exit.json").write_text(json.dumps(exit_rec))
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, start_new_session=True)
        drv = ms.Driver(seat=seat, service=f"seat_{seat.lower()}", import_path="x:Y", dir=sd, proc=p,
                        log=open(sd / "driver.log", "ab"))
        drv.told = 0.0
        return drv

    def test_both_ways(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            early = self.driver(d, "A", ["true"], {"ran": True, "ok": True, "finished_t": 1000.0})
            linger = self.driver(d, "B", ["sleep", "600"])
            early.proc.wait(10)
            h, calls = self.handle(d, {"A": early, "B": linger})
            for s in ("A", "B"):
                h.events.add("harness_start", seat=s)
            be = compose.ComposeBackend(log=lambda *a: None)
            with mock.patch.object(compose.ComposeBackend, "_session_event", staticmethod(lambda *a: None)):
                be._poll_harness(h)
                h.events.add("match_end", reason="match_over")
                be._reclaim(h)
            ev = h.events.rows
            ex = [e for e in ev if e["ev"] == "harness_exit"]
            self.assertEqual([(e["seat"], e["t"], e["code"]) for e in ex], [("A", 1000.0, 0)])
            rc = [e for e in ev if e["ev"] == "harness_reclaimed"]
            self.assertEqual([(e["seat"], e["during_match"], e["by"]) for e in rc], [("B", False, "backend")])
            self.assertIsNotNone(linger.proc.poll())                     # its driver was stopped
            self.assertEqual(sorted(e["seat"] for e in ev if e["ev"] == "seat_reclaimed"), ["A", "B"])
            self.assertTrue(calls and calls[0][0] == "stop")              # the seats' containers stopped
            be._note_reclaims(h)                                         # collect: nothing more (no exit for B)
            self.assertEqual(len([e for e in h.events.rows if e["ev"] in ("harness_exit", "harness_reclaimed")]), 2)

    def test_release_cleans_up_when_the_container_count_fails(self):
        """release(): the containers' count is a diagnostic; when docker cannot answer it, the stack still goes down
        and the Run's core reservation is still released (both used to be skipped)."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            h, _ = self.handle(d, {})
            downs, freed = [], []
            h.p.down = lambda: downs.append(1) or []
            h.released, h.watch, h.inspected = False, None, {"sim": {}}
            h.plan.reservation = {"key": "k1"}

            def boom(project):
                raise RuntimeError("docker ps: the daemon does not answer")
            be = compose.ComposeBackend(log=lambda *a: None)
            with mock.patch.object(compose.dk, "project_containers", boom), \
                    mock.patch.object(compose.alloc, "release", freed.append), \
                    mock.patch.multiple(compose.ComposeBackend, _ckpt_end=lambda *a: None,
                                        _delivered=lambda self, h, cs: {"world": {}, "seats": {}}):
                out = be.release(h)
            self.assertEqual((downs, freed), ([1], ["k1"]))
            self.assertEqual((out["removed"]["count"], out["removed"]["leftover"]), (None, None))
            self.assertIn("container count", out["error"])
            self.assertTrue((d / "platform" / "delivered.json").is_file())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        os.environ.setdefault("RCB_POOL_LEDGER", str(Path(d) / "ledger.json"))
        unittest.main(verbosity=1)


class CompetitionRules(unittest.TestCase):
    def test_every_seat_gets_part_a_and_b(self):
        """The unified instruction of 10-30: a competition's fixture writes Part A + Part B over each seat's
        /opt/rules/RULES.md; an ad-hoc run leaves the image's file alone."""
        comp = {"competition_id": "c", "title": "the Open Arena", "continuity": {"mode": "fresh"},
                "schedule": {"strategy": "round_robin@1"}, "aggregate": {"rule": "pairwise_matrix+bradley_terry@1"}}
        repo = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp) / "task"
            (t / "environment" / "seat").mkdir(parents=True)
            src = repo / "tasks" / "badminton_g1-duel-engineer-standard"
            (t / "taskspec.json").write_text((src / "taskspec.json").read_text())
            (t / "instruction.md").write_text((src / "instruction.md").read_text())
            (t / "environment" / "seat" / "RULES.md").write_text("# Part A: the match rules\n\nx\n")
            calls = []
            proj = types.SimpleNamespace(cp_in=lambda f, svc, dst: calls.append(("cp", Path(f).read_text(), svc, dst)),
                                         exec=lambda svc, cmd, **k: calls.append(("exec", svc, cmd)))
            events = []
            seen = {}
            for options, n in (({"competition": comp}, 4), ({}, 0)):
                calls.clear()
                plan = types.SimpleNamespace(task=types.SimpleNamespace(path=t), options=options,
                                             entries={"A": None, "B": None}, run_dir=Path(tmp) / "run")
                h = types.SimpleNamespace(plan=plan, p=proj, seat_svc={"A": "seat_a", "B": "seat_b"},
                                          events=types.SimpleNamespace(add=lambda *a, **k: events.append(a)))
                compose.ComposeBackend._competition_rules(None, h)
                self.assertEqual(len(calls), n)
                seen[bool(options)] = list(calls)
            cps = [c for c in seen[True] if c[0] == "cp"]
            self.assertEqual(sorted(c[2] for c in cps), ["seat_a", "seat_b"])
            self.assertTrue(all(c[3] == "/opt/rules/RULES.md" and "# Part B: the competition rules" in c[1]
                                for c in cps))


class ComposeGpuCheck(unittest.TestCase):
    """A GPU seat of the compose backend runs the GPU probe inside its container before anything of
    the entrant; a seat that can compute on more devices than its device_ids gave it fails the Run."""

    def test_foreign_device_refused(self):
        d = Path(tempfile.mkdtemp(prefix="eo-cgpu-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(d, True))
        events = []
        h = types.SimpleNamespace(plan=types.SimpleNamespace(entries={"A": None, "B": None}, run_dir=d),
                                  seat_svc={"A": "player_a", "B": "player_b"},
                                  p=types.SimpleNamespace(cid=lambda svc: "c-" + svc),
                                  events=types.SimpleNamespace(add=lambda kind, **kw: events.append((kind, kw))))
        gpu = {"c-player_a": "MIG-aaaa", "c-player_b": None}            # B: a CPU seat, never probed
        usable = {"value": ["aaaa"]}
        probed = []

        def inspect(ids):
            dev = gpu[ids[0]]
            return [{"HostConfig": {"DeviceRequests": [{"Driver": "nvidia", "DeviceIDs": [dev],
                                                        "Capabilities": [["gpu"]]}] if dev else []}}]

        def sh(cmd, timeout=None, input=None, **kw):
            probed.append(cmd[3])
            self.assertIn("def usable", input)                          # the probe file itself, piped in
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"usable": usable["value"]}) + "\n", "")
        be = compose.ComposeBackend(log=lambda *a: None)
        with mock.patch.object(dk, "inspect", inspect), mock.patch.object(dk, "sh", sh):
            out = be._gpu_check(h)
            self.assertEqual(out["A"]["isolation"], {"mode": "docker", "reserved": "MIG-aaaa", "usable": ["aaaa"]})
            self.assertEqual(probed, ["c-player_a"])
            usable["value"] = ["aaaa", "bbbb"]
            with self.assertRaises(base.BackendError):
                be._gpu_check(h)
        self.assertFalse(events[-1][1]["ok"])
        self.assertTrue((d / "platform" / "gpu.json").is_file())
