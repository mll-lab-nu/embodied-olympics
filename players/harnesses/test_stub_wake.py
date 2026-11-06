"""Offline test of the re-wake's platform test seat (stub_agent.py, the in-seat half of stub_wake.py) and of the wake
loop driving it, with a fake `game` command (a JSON-file world) instead of a match service. No cluster, no container,
no model. Standard library only:
    python3 players/harnesses/test_stub_wake.py

  * start: the stub deploys the reference program (solve.sh in a session of its own) and exits at the kick-off;
  * wake: each wake continues the same stub session (the state file's turns) and sends a review from the seat;
    the post-match wake writes controller.toml; STUB_SLOW_WAKE makes one wake hang;
  * stay: the stub answers every review window itself in session;
  * the wake loop (seat_session.run_seat + wake.after_exit) on a local "seat": one wake per review window, the review
    inside the window, the hung wake stopped by its wall budget, the cap on wakes, every wake recorded;
  * the preparation wake: STUB_PREP_END=crash|blocked ends the first session abnormally in the
    preparation, idle normally before its start; run_seat wakes it and the woken stub deploys.
"""
import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
STUB = HERE / "stub_agent.py"

FAKE_GAME = r'''#!/usr/bin/env python3
"""A JSON-file world: status / ready / wait / spec for one seat A."""
import json, os, sys, time
W = os.environ["FAKE_WORLD"]
def load():
    return json.load(open(W))
def save(d):
    json.dump(d, open(W + ".tmp", "w")); os.replace(W + ".tmp", W)
d = load()
a = sys.argv[1:]
if a[:1] == ["status"]:
    print(json.dumps(d["now"]))
elif a[:1] == ["ready"]:
    if d["now"]["phase"] != "review":
        print(json.dumps({"error": "not awaiting ready"})); sys.exit(0)
    d["now"]["ready"]["A"] = True
    d.setdefault("reviews", []).append({"step": d["now"]["step"], "why": a[1], "plan": a[2], "t": time.time()})
    save(d)
    print(json.dumps({"ok": True}))
else:
    print(json.dumps(d["now"]))
'''


class Seat:
    """A temp directory as the seat: PATH has the fake `game`, the stub's paths point into it."""

    def __init__(self):
        self.root = Path(tempfile.mkdtemp(prefix="eo-stub-"))
        (self.root / "bin").mkdir()
        (self.root / "out").mkdir()
        (self.root / "sol").mkdir()
        (self.root / "sol" / "solve.sh").write_text("")
        (self.root / "sol" / "oracle_play.py").write_text("import os\nopen(os.environ['STUB_OUTPUT'] + '/played', 'w')\n")
        g = self.root / "bin" / "game"
        g.write_text(FAKE_GAME)
        g.chmod(0o755)
        self.world = self.root / "world.json"
        self.set(phase="running", step=10)
        self.env = {**os.environ, "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "FAKE_WORLD": str(self.world),
                    "STUB_OUTPUT": str(self.root / "out"), "STUB_SOLUTION": str(self.root / "sol")}
        self.state = str(self.root / "stub_session.json")

    def set(self, **now):
        d = json.loads(self.world.read_text()) if self.world.exists() else {"now": {"ready": {"A": False}}}
        d["now"].update(now)
        self.world.write_text(json.dumps(d))

    def data(self):
        return json.loads(self.world.read_text())

    def stub(self, *args, extra_env=None, timeout=30):
        return subprocess.run([sys.executable, str(STUB), "--eo-stub-harness", *args], env={**self.env,
                              **(extra_env or {})}, capture_output=True, text=True, timeout=timeout)


def test_start_deploys_and_exits_at_the_kick_off():
    s = Seat()
    r = s.stub("start", s.state)
    assert r.returncode == 0, r.stderr
    time.sleep(0.5)
    assert (s.root / "out" / "played").exists()                       # the reference program ran (detached)
    st = json.load(open(s.state))
    assert st["turns"][0]["mode"] == "start" and st["turns"][0]["phase"] == "running", st


def test_wakes_continue_one_session_review_then_post_match():
    s = Seat()
    s.stub("start", s.state)
    s.set(phase="review", step=500, ready={"A": False})
    p = s.root / "p1.txt"
    p.write_text("Your session had ended; the platform woke you because a review is due from your seat.")
    assert s.stub("wake", s.state, str(p)).returncode == 0
    assert s.data()["reviews"][0]["step"] == 500 and "stub review 1" in s.data()["reviews"][0]["why"]
    s.set(phase="over", done=True, step=900)
    p2 = s.root / "p2.txt"
    p2.write_text("The match is over ... write `/app/output/controller.toml` for the program you fielded last.")
    assert s.stub("wake", s.state, str(p2)).returncode == 0
    toml = (s.root / "out" / "controller.toml").read_text()
    assert f'entry = "bash {s.root}/out/ref/run.sh"' in toml and "ref/oracle_play.py" in toml, toml
    st = json.load(open(s.state))
    assert [t["mode"] for t in st["turns"]] == ["start", "wake", "wake"] and st["wakes"] == 2, st   # one session


def test_a_slow_wake_hangs_until_stopped():
    s = Seat()
    s.set(phase="review", step=500)
    p = s.root / "p.txt"
    p.write_text("a review is due")
    try:
        s.stub("wake", s.state, str(p), extra_env={"STUB_SLOW_WAKE": "1"}, timeout=2)
        raise AssertionError("the slow wake returned")
    except subprocess.TimeoutExpired:
        pass


def test_stay_answers_every_review_in_session():
    s = Seat()

    def world():
        time.sleep(0.5)
        s.set(phase="review", step=100, ready={"A": False})
        time.sleep(2.5)
        s.set(phase="running", step=150)
        time.sleep(0.5)
        s.set(phase="over", done=True, step=200, post_match={"text": "controller.toml please", "left_s": 60})
    import threading
    t = threading.Thread(target=world)
    t.start()
    r = s.stub("start", s.state, extra_env={"STUB_STAY": "1"}, timeout=30)
    t.join()
    assert r.returncode == 0, r.stderr
    st = json.load(open(s.state))
    assert st["in_session_reviews"] and s.data()["reviews"][0]["step"] == 100, st
    assert (s.root / "out" / "controller.toml").exists()


class LocalSeat:
    """run_seat's agent + environment on the local Seat: commands run in bash with the Seat's PATH; the seat's
    watch (wake_watch.py) is replaced by a scripted one that follows the fake world's phases."""

    def __init__(self, seat: Seat, script):
        self.seat, self.script, self.cmds, self.records = seat, list(script), [], []
        self._wake = {"check_s": 0.1, "after_window_s": 0.5, "max_wakes": 2}

    async def exec_as_agent(self, environment, command, timeout_sec=None):
        self.cmds.append(command)
        if "wake_watch.py" in command:
            await asyncio.sleep(0.05)
            ev = self.script.pop(0) if self.script else {"why": "over", "seat": "A"}
            if ev["why"] == "review":
                self.seat.set(phase="review", step=ev["step"], ready={"A": False})
            elif ev["why"] == "over":
                self.seat.set(phase="over", done=True)
            return type("R", (), {"stdout": json.dumps(ev) + "\n"})()
        if "harness_wakes.jsonl" in command:
            import shlex
            self.records.append(json.loads(shlex.split(command.split("printf '%s\\n' ", 1)[1].split(" >> ")[0])[0]))
            return type("R", (), {"stdout": ""})()
        if command.startswith("python3 -c 'import json, ro_client"):   # the seat's name (seat_session.SEAT_COMMAND)
            return type("R", (), {"stdout": json.dumps({"seat": "A"}) + "\n"})()
        if command.startswith(("game status", "stat -c", "cat ", "tail -c")):   # (+ the adapter's END_STREAM)
            out = subprocess.run(["bash", "-c", command], env=self.seat.env, capture_output=True, text=True).stdout
            return type("R", (), {"stdout": out})()
        if "SIGTERM" in command:                          # the wake's stop: the stub's own processes
            for p in list(PROCS):
                p.kill()
            return type("R", (), {"stdout": ""})()
        return type("R", (), {"stdout": ""})()


PROCS: list = []


def test_the_wake_loop_drives_the_stub_end_to_end():
    os.environ.update(RO_SEAT_GRACE_S="0.1", RO_SEAT_POLL_S="0.1")
    spec = importlib.util.spec_from_file_location("ro_seat_session", HERE / "seat_session.py")
    ss = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ss)
    s = Seat()
    script = [{"why": "review", "seat": "A", "step": 100, "review_left_s": 5.0, "events": [], "events_total": 0},
              {"why": "review", "seat": "A", "step": 200, "review_left_s": 0.2, "events": [], "events_total": 0},
              {"why": "review", "seat": "A", "step": 300, "review_left_s": 5.0, "events": [], "events_total": 0},
              {"why": "over", "seat": "A", "post_match": {"text": "write controller.toml", "left_s": 5}}]
    a = LocalSeat(s, script)
    n = [0]

    async def rerun(prompt):
        n[0] += 1
        p = s.root / f"prompt{n[0]}.txt"
        p.write_text(prompt)
        env = {**s.env, "STUB_SLOW_WAKE": "2"}            # the 2nd wake hangs: its wall budget must stop it
        proc = await asyncio.create_subprocess_exec(sys.executable, str(STUB), "--eo-stub-harness", "wake", s.state,
                                                    str(p), env=env)
        PROCS.append(proc)
        await proc.wait()
        PROCS.remove(proc)

    async def harness():
        r = subprocess.run([sys.executable, str(STUB), "--eo-stub-harness", "start", s.state], env=s.env)
        assert r.returncode == 0

    asyncio.run(asyncio.wait_for(ss.run_seat(a, None, harness(), rerun=rerun), 60))
    whys = [r["why"] for r in a.records]
    assert whys == ["review", "review", "full_time"], a.records        # the cap (2) let the 3rd window pass
    assert a.records[0]["review_sent"] is True and a.records[1]["stopped"] == "wall", a.records
    reviews = s.data().get("reviews") or []
    assert [r["step"] for r in reviews] == [100], reviews                # the hung wake sent none
    assert (s.root / "out" / "controller.toml").exists()
    st = json.load(open(s.state))
    assert [t["mode"] for t in st["turns"]][:2] == ["start", "wake"], st


def test_the_preparation_wake_drives_the_stub_end_to_end():
    """the stub's first session ends in the preparation before it deploys (crash: exit code 3; blocked: exit code
    0 and a provider-block `result` in its stream; idle: a normal end, no `game start` sent), run_seat wakes it once on
    its session with the preparation prompt, the woken stub deploys and the match kicks off; recorded as a "prepare"
    wake."""
    import threading  # noqa: PLC0415
    os.environ.update(RO_SEAT_GRACE_S="0.1", RO_SEAT_POLL_S="0.1")
    spec = importlib.util.spec_from_file_location("ro_seat_session", HERE / "seat_session.py")
    ss = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ss)
    for end in ("crash", "blocked", "idle"):
        s = Seat()
        s.set(phase="prepare", step=0, deadlines={"prepare_left_s": 1800.0})
        stream = s.root / "stub_stream.jsonl"
        s.env.update(STUB_PREP_END=end, STUB_STREAM=str(stream))
        a = LocalSeat(s, [{"why": "over", "seat": "A"}])
        a._wake["prep_min_gap_s"] = 0
        a.END_STREAM = (str(stream), "antigravity", True)
        stop = threading.Event()

        def world():                                   # the reference program's start kicks the match off
            while not stop.is_set() and not (s.root / "out" / "played").exists():
                time.sleep(0.05)
            s.set(phase="running", step=1)
        t = threading.Thread(target=world)
        t.start()
        prompts = []

        async def rerun(prompt):
            prompts.append(prompt)
            p = s.root / "prep_prompt.txt"
            p.write_text(prompt)
            proc = await asyncio.create_subprocess_exec(sys.executable, str(STUB), "--eo-stub-harness", "wake", s.state,
                                                        str(p), env=s.env)
            await proc.wait()

        async def harness():
            proc = await asyncio.create_subprocess_exec(sys.executable, str(STUB), "--eo-stub-harness", "start",
                                                        s.state, env=s.env)
            if await proc.wait() != 0:
                raise RuntimeError("stub harness exit 3")
        try:
            asyncio.run(asyncio.wait_for(ss.run_seat(a, None, harness(), rerun=rerun), 60))
            assert end in ("blocked", "idle"), "the crash's error was swallowed"
        except RuntimeError as e:
            assert end == "crash" and "exit 3" in str(e), e
        finally:
            stop.set()
            t.join()
        assert len(prompts) == 1 and "Your session ended during the preparation" in prompts[0], prompts
        assert "has not sent `game start` yet" in prompts[0] and "About 30 minutes" in prompts[0], prompts
        assert [r["why"] for r in a.records] == ["prepare"], a.records
        want = {"crash": "exit:RuntimeError", "blocked": "antigravity provider block",
                "idle": ss.NORMAL_BEFORE_START}[end]
        assert str(a.records[0]["reason"]).startswith(want), a.records
        st = json.load(open(s.state))
        assert [t["mode"] for t in st["turns"]] == ["start", "wake"], st
        assert ("before its start" if end == "idle" else "abnormally") in st["turns"][0]["did"], st
        assert st["turns"][1]["did"].startswith("prep wake: deployed"), st
        assert (s.root / "out" / "played").exists()


def test_load_burners_report_their_cpu_time():
    """STUB_LOAD (the full-load test seat): one burner per usable CPU, each reporting its CPU time."""
    import signal  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        os.environ["STUB_LOAD_DIR"] = d
        os.environ["STUB_LOAD_MEM_FRACTION"] = "0"
        try:
            spec = importlib.util.spec_from_file_location("stub_agent_load", STUB)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            plan = mod.start_load()
            try:
                assert plan["cpus"] == len(os.sched_getaffinity(0)) and len(plan["pids"]) >= plan["cpus"], plan
                t_end = time.time() + 30
                while time.time() < t_end and not (Path(d) / "cpu0.json").exists():
                    time.sleep(0.5)
                rep = json.load(open(Path(d) / "cpu0.json"))
                assert rep["i"] == 0 and rep["mem_mb"] == 0 and rep["rss_mb"] > 0, rep
                assert "mem_error" not in plan, plan                 # fraction 0: no memory asked for
                assert json.load(open(Path(d) / "plan.json"))["cpus"] == plan["cpus"]
            finally:
                for pid in plan["pids"]:                 # our own burners only, by PID; gone before the directory is
                    try:                                 # removed: a report written during the removal is OSError 39
                        os.kill(pid, signal.SIGKILL)
                        os.waitpid(pid, 0)
                    except (ProcessLookupError, ChildProcessError):
                        pass
                for pid in plan["pids"]:                 # gone before the directory is removed (a burner still
                    try:                                 # writing its report made the cleanup fail: errno 39)
                        os.waitpid(pid, 0)
                    except ChildProcessError:            # already reaped or not our child: wait until it is gone
                        t_gone = time.time() + 10
                        while time.time() < t_gone:
                            try:
                                os.kill(pid, 0)
                            except ProcessLookupError:
                                break
                            time.sleep(0.05)
        finally:
            os.environ.pop("STUB_LOAD_DIR", None)
            os.environ.pop("STUB_LOAD_MEM_FRACTION", None)


def test_load_memory_budget_from_declared_and_cgroup_path():
    """The full-load seat's memory budget: the declared seat memory (STUB_LOAD_MEMORY_MB) and the tightest limit on the
    process's own cgroup path (apptainer: the root shows none), the smaller wins; neither: an error, not 0 MB."""
    spec = importlib.util.spec_from_file_location("stub_agent_mem", STUB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "cg"
        scope = root / "user.slice" / "app.slice" / "eo-seat_A.scope"
        scope.mkdir(parents=True)
        (root / "user.slice" / "memory.max").write_text("max\n")
        (scope / "memory.max").write_text(str(32 << 30) + "\n")
        proc = Path(d) / "cgroup"
        proc.write_text("0::/user.slice/app.slice/eo-seat_A.scope\n")
        dirs = mod.own_cgroup_dirs(str(proc), str(root))
        assert dirs[0] == str(scope) and dirs[-1] == str(root), dirs
        assert mod.cgroup_memory_limit(dirs) == (32768, str(scope))
        assert mod.cgroup_memory_limit([str(root)]) == (0, "")
        real = mod.cgroup_memory_limit
        try:
            mod.cgroup_memory_limit = lambda dirs=None: (32768, str(scope))
            os.environ["STUB_LOAD_MEMORY_MB"] = "16384"
            b = mod.memory_budget()
            assert (b["mb"], b["source"]) == (16384, "declared+cgroup"), b
            mod.cgroup_memory_limit = lambda dirs=None: (0, "")
            os.environ.pop("STUB_LOAD_MEMORY_MB")
            b = mod.memory_budget()
            assert b["mb"] == 0 and "no memory budget" in b["error"], b
        finally:
            mod.cgroup_memory_limit = real
            os.environ.pop("STUB_LOAD_MEMORY_MB", None)


def test_practice_loop_records_worlds_and_refusals():
    """STUB_PRACTICE: the stub plays practice worlds against the named opponent with no acts of its own and records
    every world, its wall and game time and the practice player's reply; a refused /new (409) is recorded too."""
    spec = importlib.util.spec_from_file_location("stub_agent_practice", STUB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls = []

    def fake(*a, timeout=120):
        calls.append(a)
        if a[:2] == ("practice", "new"):
            body = json.loads(a[2])
            if body["opponent"] == "missing":
                return {"error": "the practice player missing could not begin", "http_status": 409}
            return {"id": f"w{body['seed']}"}
        if a[:2] == ("practice", "step"):
            k = sum(1 for c in calls if c[:2] == ("practice", "step"))
            return {"now": {"t_sim": 0.5 * k, "ref": {"score": {"us": 0, "them": k // 3}}},
                    "practice_player": {"name": "champion", "acts": k}, "done": k == 4,
                    **({"result": {"winner": "B"}} if k == 4 else {})}
        return {}
    mod.state = lambda: {"phase": "prepare"}
    with tempfile.TemporaryDirectory() as d:
        rec = mod.practice_loop("champion", 0.3, 50, out_dir=d, call=fake)
        assert rec["worlds"][0]["id"] == "w1" and rec["worlds"][0]["steps"] == 4, rec
        assert rec["worlds"][0]["result"] == {"winner": "B"} and rec["worlds"][0]["game_s"] == 1.5, rec
        assert rec["worlds"][0]["practice_player"]["name"] == "champion" and not rec["errors"], rec
        assert ("practice", "close", "w1") in calls and ("practice", "step", "w1", "[]", "50") in calls, calls
        assert json.load(open(Path(d) / "practice.json"))["opponent"] == "champion"
    with tempfile.TemporaryDirectory() as d:
        mod.time.sleep, sleep = (lambda s: None), mod.time.sleep
        try:
            rec = mod.practice_loop("missing", 30, 50, out_dir=d, call=fake)
        finally:
            mod.time.sleep = sleep
        assert len(rec["errors"]) == 5 and rec["errors"][0]["http_status"] == 409 and rec["steps"] == 0, rec


def test_gpu_detection():
    """The load seat finds its GPU by CUDA_VISIBLE_DEVICES (apptainer) or NVIDIA_VISIBLE_DEVICES (docker)."""
    spec = importlib.util.spec_from_file_location("stub_agent_gpu", STUB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keep = {k: os.environ.pop(k, None) for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")}
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "MIG-1234"
        assert mod.has_gpu("/usr/bin/nvidia-smi") and not mod.has_gpu(None)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        assert not mod.has_gpu("/usr/bin/nvidia-smi")
        del os.environ["CUDA_VISIBLE_DEVICES"]
        os.environ["NVIDIA_VISIBLE_DEVICES"] = "void"
        assert not mod.has_gpu("/usr/bin/nvidia-smi")
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(exc))
    n = sum(1 for k in globals() if k.startswith("test_"))
    print(f"{n - fails}/{n} passed")
    sys.exit(1 if fails else 0)
