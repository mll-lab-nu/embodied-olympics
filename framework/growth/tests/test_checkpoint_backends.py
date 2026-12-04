#!/usr/bin/env python3
"""framework/growth: Checkpoint Evaluation's adaptation of the apptainer backend (runjob.adapt) and its queue.

  - the held-DONE scheduler wrapper keeps Scheduler.state's own arguments: the backend's start wait asks
    state(jid, fail_unknown=True) (a TypeError on every apptainer checkpoint job before);
  - the SIF verification cache fills the store's `expected` digests on a hit too ([site] verify = job: the node
    checks each SIF against them; a hit used to leave them empty, a null digest the node refuses);
  - a result counts only for the job it records: a changed plan in a reused work directory is refused (status,
    collect, run), never relabelled;
  - a runjob.py that writes no result is a failed try (bounded); the queue exits 1 when jobs failed.

adapt() patches the backend modules process-wide, so its tests run in a child process (--child NAME).

    python3 framework/growth/tests/test_checkpoint_backends.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.growth import cli, collect, queue as Q  # noqa: E402


def _adapted(d: Path):
    from framework.growth import runjob  # noqa: PLC0415
    a = SimpleNamespace(entries_dir=str(d / "work" / "x" / "entries"), seat_gpus=0, seat_mem_gb=None, seat_cpus=8,
                        scheduler="slurm", node_cores="", platform_cpus=None, world_cpus=None, docker_map="",
                        keep_root="", ledger="", dry=False)
    Path(a.entries_dir).mkdir(parents=True)
    runjob.adapt(a, {}, {})
    return runjob, a


def child_state(d: Path):
    runjob, _ = _adapted(d)
    from framework.backends import apptainer as ab, apptainer_site as asite  # noqa: PLC0415
    s = object.__new__(asite.Scheduler)
    s.kind, s._unknown_since, s._state = "slurm", {}, (lambda jid: "RUNNING")
    b = object.__new__(ab.ApptainerBackend)
    b.site, b.log, b.sched = SimpleNamespace(scheduler="slurm", slurm={"queue_wait_s": 60}), (lambda *x: None), s
    b.tr = SimpleNamespace(exists=lambda path: False)
    ev = []
    b._await_start(SimpleNamespace(jid="11", rdir="/w/r", events=SimpleNamespace(add=lambda k, **kw: ev.append(k))))
    assert ev == ["job_start"], ev
    s._state = lambda jid: "UNKNOWN"                      # fail_unknown reaches Scheduler.state through the wrapper
    s._unknown_since["12"] = time.time() - 10 ** 6
    os.environ["EO_SLURM_UNKNOWN_S"] = "1"
    try:
        s.state("12", fail_unknown=True)
        raise AssertionError("fail_unknown was dropped")
    except asite.SiteError:
        pass
    assert s.state("12") == "UNKNOWN"
    s.kind, seq = "local", iter(["DONE", "RUNNING"])      # the wrapper's own rule stays: a local DONE is asked again
    s._state = lambda jid: next(seq)
    with mock.patch.object(runjob.time, "sleep", lambda x: None):
        assert s.state("13", fail_unknown=True) == "RUNNING"


def child_verify(d: Path):
    _adapted(d)
    from framework.backends import apptainer_images as aimg  # noqa: PLC0415
    site = SimpleNamespace(name="s", verify="job", images_dir=lambda: "/img")
    tr = SimpleNamespace(site=site, exists=lambda p: True,
                         read_json=lambda p: {"docker_id": "sha256:ab", "sif_sha256": "sha256:cd"})
    first = aimg.SifStore(tr)
    assert first.verify("sha256:ab")["ok"]
    assert first.expected == {"/img/ab.sif": "sha256:cd"}, first.expected
    later = aimg.SifStore(tr)                             # a later job of the queue: the cache answers
    assert later.verify("sha256:ab")["ok"]
    assert later.expected == {"/img/ab.sif": "sha256:cd"}, later.expected


def _in_child(name: str):
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, __file__, "--child", name, d], capture_output=True, text=True,
                           timeout=300, env={k: v for k, v in os.environ.items() if k != "EO_SLURM_UNKNOWN_S"})
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]


def test_state_wrapper_keeps_fail_unknown():
    _in_child("child_state")


def test_verify_cache_hit_fills_expected():
    _in_child("child_verify")


JOB = {"id": "toy.L.final_1.middle.9101", "sport": "toy", "task": "toy-duel", "tree": "/tree", "kind": "replay",
       "line": "L", "seat": "A", "run": "/runs/a/run-1", "cp": "final:1", "seed": 9101, "seat_cpus": 8,
       "opponent": "middle", "tier": "middle", "plays_as": "A", "state": "fresh"}


def _plan(d: Path, *jobs) -> Path:
    jf = d / "jobs" / "jobs.jsonl"
    jf.parent.mkdir(parents=True, exist_ok=True)
    jf.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    return jf


def test_results_of_another_plan_are_refused():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        work = d / "work"
        (work / "res").mkdir(parents=True)
        Q.write_res(work / "res" / f"{JOB['id']}.json", {"job": JOB, "valid": True, "program_acted": True, "tries": 1})
        jf = _plan(d, JOB)
        Q.check_plan(work, Q.jobs_of([jf]))               # the same plan: the result is reused
        assert Q.status(work, JOB)[0] == "done"
        jf = _plan(d, dict(JOB, run="/runs/b/run-1", seat_cpus=4))   # re-planned into the same work dir
        assert Q.other_plan(work, Q.jobs_of([jf])) == [(JOB["id"], ["run", "seat_cpus"])]
        try:
            collect.rows_of(Q.jobs_of([jf]), work, {"sport": "toy"})
            raise AssertionError("collect relabelled another plan's result")
        except Q.OtherPlan as e:
            assert "new --work directory" in str(e) and JOB["id"] in str(e), e
            assert "jobs file these results were run from" in str(e) and "remove" not in str(e), e
        a = SimpleNamespace(jobs=[str(jf)], work=str(work))
        assert cli.cmd_status(a) == 2
        sites = d / "sites.json"
        sites.write_text(json.dumps({"s": {"site": "x.toml", "max": 1}}))
        logs = []
        assert Q.run([jf], work, sites, poll_s=0, start_gap_s=0, log=logs.append) == 2
        assert logs and logs[0].startswith("refused:") and not list((work / "logs").glob("*.pid")), logs


def test_the_same_plan_from_a_moved_tree_or_archive_is_reused():
    """The same measurement re-planned after the code tree or the runs archive moved (another machine, a published
    copy) keeps its results: the tree is not compared, a run directory by its run id; a field the recorded job lacks
    (written before the field existed) is not recorded. A really different plan (another seed) is still refused."""
    team = dict(JOB, id="toy.team.FX-M1.run-1.final.9101", kind="team", run="/runs/FX-M1/run-1",
                sides={"A": {"line": "LA", "seats": {"A1": {"run": "/runs/FX-M1/run-1", "seat": "A1", "which": "x"}}},
                       "B": {"line": None, "seats": {"B1": {"entry": "oracle"}}}})
    old = {k: v for k, v in JOB.items() if k != "seat_gpus"}
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        work = d / "work"
        (work / "res").mkdir(parents=True)
        for j in (old, team):
            Q.write_res(work / "res" / f"{j['id']}.json", {"job": j, "valid": True, "program_acted": True})
        moved = [dict(JOB, tree="/elsewhere/tree", run="/archive/2026/runs/a/run-1", seat_gpus=0),
                 dict(team, tree="/elsewhere/tree", run="/archive/FX-M1/run-1",
                      sides={"A": {"line": "LA", "seats": {"A1": {"run": "/archive/FX-M1/run-1", "seat": "A1",
                                                                  "which": "x"}}},
                             "B": {"line": None, "seats": {"B1": {"entry": "oracle"}}}})]
        jf = _plan(d, *moved)
        assert Q.other_plan(work, Q.jobs_of([jf])) == []
        Q.check_plan(work, Q.jobs_of([jf]))
        assert cli.cmd_status(SimpleNamespace(jobs=[str(jf)], work=str(work))) == 0
        jf = _plan(d, dict(moved[0], seed=9102), moved[1])
        assert Q.other_plan(work, Q.jobs_of([jf])) == [(JOB["id"], ["seed"])]
        other_side = dict(moved[1], sides={"A": {"line": "LA", "seats": {"A1": {"run": "/archive/FX-M2/run-1",
                                                                               "seat": "A1", "which": "x"}}},
                                           "B": moved[1]["sides"]["B"]})
        jf = _plan(d, moved[0], other_side)
        assert Q.other_plan(work, Q.jobs_of([jf])) == [(team["id"], ["sides"])]


FAKE_RUNJOB = """import json, sys
from pathlib import Path
a = sys.argv
n = Path(a[a.index("--out") + 1]).parent.parent / "launches"
k = int(n.read_text()) + 1 if n.is_file() else 1
n.write_text(str(k))
if k >= 6:    # never reached with a bounded queue (a guard: the queue used to relaunch for ever)
    Path(a[a.index("--out") + 1]).write_text(json.dumps({"valid": True, "program_acted": True}))
sys.exit(3)
"""


def test_a_job_without_result_is_a_bounded_failure():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        fake = d / "fake" / "runjob.py"
        fake.parent.mkdir()
        fake.write_text(FAKE_RUNJOB)
        jf = _plan(d, JOB)
        sites = d / "sites.json"
        sites.write_text(json.dumps({"s": {"site": "x.toml", "max": 1}}))
        work, logs = d / "work", []
        with mock.patch.object(Q, "RUNJOB", fake):
            rc = Q.run([jf], work, sites, python=sys.executable, poll_s=0.05, start_gap_s=0, log=logs.append)
        assert int((work / "launches").read_text()) == Q.MAX_TRIES, logs
        assert rc == 1, logs
        r = json.loads((work / "res" / f"{JOB['id']}.json").read_text())
        assert "wrote no result" in r["error"] and r["tries"] == Q.MAX_TRIES and r["job"] == JOB, r
        assert Q.status(work, JOB)[0] == "failed"
        assert "1 failed" in logs[-1], logs[-1]
        # collect after a partly failed queue still collects what succeeded; the failed job is left out (invalid)
        ok_job = dict(JOB, id="toy.L.final_1.middle.9102", seed=9102)
        Q.write_res(work / "res" / f"{ok_job['id']}.json", {"job": ok_job, "valid": True, "program_acted": True,
                                                              "wscores": {"A": 3, "B": 1}, "tries": 1})
        rows, excluded = collect.rows_of([JOB, ok_job], work, {"sport": "toy"})
        assert excluded == {"invalid": [JOB["id"]]}, excluded
        assert [(r["id"], r["valid"], r["value"]) for r in rows if r["valid"]] == [(ok_job["id"], True, 0.75)], rows


def test_figs_without_matplotlib_says_what_to_install():
    import io  # noqa: PLC0415
    err = io.StringIO()
    with mock.patch.dict(sys.modules, {"matplotlib": None}), mock.patch.object(sys, "stderr", err):
        rc = cli.cmd_figs(SimpleNamespace(res="/nonexistent/res.json", out_dir="/nonexistent", config=None,
                                          langs="en"))
    assert rc == 2 and "pip install matplotlib" in err.getvalue(), err.getvalue()


FAKE_GAME = """#!/usr/bin/env python3
# a fake `game`: refuses `start` with the world's 409 before t0 (and exits 0, as core/game.py does) the first REFUSE
# times; `status` says over once OVER exists (written when a start is taken, or after LIMIT starts)
import json, os, sys
d = os.environ["FAKE_GAME_DIR"]
n_f = os.path.join(d, "starts")
s_f = os.path.join(d, "statuses")
if sys.argv[1:] == ["start"]:
    n = (int(open(n_f).read()) if os.path.exists(n_f) else 0) + 1
    open(n_f, "w").write(str(n))
    if n > int(os.environ["REFUSE"]) and os.environ.get("LOST"):     # the accepted start's reply was lost: the next
        print(json.dumps({"error": os.environ["LOST"], "http_status": 409}))   # try meets the world under way
        sys.exit(0)
    if n <= int(os.environ["REFUSE"]):
        print(json.dumps({"error": "the match opens when every seat's session has started", "phase": "init",
                          "waiting_for": ["B"], "http_status": 409}))
        if n >= int(os.environ["LIMIT"]):
            open(os.path.join(d, "OVER"), "w").write("")
    else:
        print(json.dumps({"ok": True, "phase": "play"}))
        open(os.path.join(d, "OVER"), "w").write("")
    sys.exit(0)
if sys.argv[1:] == ["status"]:
    k = (int(open(s_f).read()) if os.path.exists(s_f) else 0) + 1
    open(s_f, "w").write(str(k))
    if os.environ.get("PLAY_STATUS") and k <= 2:
        print(os.environ["PLAY_STATUS"])
    else:
        print(json.dumps({"phase": "over" if os.path.exists(os.path.join(d, "OVER")) or os.environ.get("PLAY_STATUS")
                          else "init"}))
    sys.exit(0)
print("{}")
"""


def _launch(d: Path, refuse: int, tries: int, **env_extra) -> list:
    """The frozen launcher with ckptfix start_retry (tries, 0.01 s apart) against the fake `game`; its log rows."""
    import stat  # noqa: PLC0415
    from framework.ckpt import replay  # noqa: PLC0415
    from framework.growth import runjob  # noqa: PLC0415
    sol, bin_, logs = d / "solution", d / "bin", d / "logs"
    for x in (sol, bin_, logs):
        x.mkdir()
    (sol / "launch.py").write_text(runjob.start_retry_launcher(replay.LAUNCH_PY, tries, 0.01))
    (sol / "launch.json").write_text(json.dumps({"procs": []}))
    (sol / "ro_client.py").write_text("import sys\nif __name__ == '__main__':\n    sys.exit(0)\n")
    (bin_ / "game").write_text(FAKE_GAME)
    (bin_ / "game").chmod(0o755 | stat.S_IXUSR)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ.get('PATH', '/usr/bin:/bin')}", "FAKE_GAME_DIR": str(d),
           "REFUSE": str(refuse), "LIMIT": str(tries), "EO_REPLAY_LOGS": str(logs), "EO_REPLAY_POLL_S": "0.01",
           "SEAT": "A", **env_extra}
    r = subprocess.run([sys.executable, str(sol / "launch.py")], cwd=sol, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return [json.loads(x) for x in (logs / "launch.jsonl").read_text().splitlines() if x.strip()]


def test_start_retry_reads_the_reply_not_the_exit_code():
    """`game start` refused 3 times with the world's 409 (exit 0 each time): the start is taken at try 4; the refusal
    is logged once."""
    with tempfile.TemporaryDirectory() as d:
        rows = _launch(Path(d), refuse=3, tries=240)
        assert int((Path(d) / "starts").read_text()) == 4
        assert [r["tries"] for r in rows if r["ev"] == "start_taken"] == [4], rows
        refused = [r for r in rows if r["ev"] == "start_refused"]
        assert len(refused) == 1 and "every seat's session has started" in refused[0]["reason"], refused
        assert not [r for r in rows if r["ev"] == "start_failed"]


def test_a_start_whose_reply_was_lost():
    """The accepted start's reply is lost; the next try meets the world under way. Turn-based "already started": taken.
    Real-time "not awaiting ready": taken when status shows this seat in (play under way, no side retired), a
    refusal when it does not (a side retired: this seat may be the one that never started)."""
    running = json.dumps({"phase": "running", "ready": {"A": False, "B": False}})
    retired = json.dumps({"phase": "running", "ready": {"A": False}, "retired": ["A"]})
    for lost, status, taken in (("already started", running, True), ("not awaiting ready", running, True),
                                ("not awaiting ready", retired, False)):
        with tempfile.TemporaryDirectory() as d:
            rows = _launch(Path(d), refuse=1, tries=4, LOST=lost, PLAY_STATUS=status)
            got = [r["tries"] for r in rows if r["ev"] == "start_taken"]
            assert got == ([2] if taken else []), (lost, status, rows)
            assert bool([r for r in rows if r["ev"] == "start_failed"]) is not taken, (lost, status, rows)


def test_a_start_never_taken_is_bounded_and_fails_the_job():
    """Every start refused: at most `tries` starts, start_failed logged; runjob reads it as one sentence (the job's
    error), and a game nobody played (0 world steps, a replayed seat never joined) is no checkpoint result."""
    from framework.growth import collect, queue as Q, runjob  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        rows = _launch(Path(d), refuse=10 ** 6, tries=5)
        assert int((Path(d) / "starts").read_text()) == 5
        failed = [r for r in rows if r["ev"] == "start_failed"]
        assert len(failed) == 1 and failed[0]["tries"] == 5, rows
        rd = Path(d) / "run"
        (rd / "seats" / "A" / "agent").mkdir(parents=True)
        (rd / "seats" / "A" / "agent" / "launch.jsonl").write_text((Path(d) / "logs" / "launch.jsonl").read_text())
        sf = runjob.start_failures(rd, ["A"])
        assert sf == {"A": {"tries": 5, "reason": "the match opens when every seat's session has started"}}, sf
    job = dict(JOB)
    rec = {"state": "judged", "steps": 0, "seats": {"A": {"from": "x", "joined": None}}}
    assert runjob.no_play(rec, job) == "the world ran 0 steps"
    rec = {"state": "judged", "steps": 812, "seats": {"A": {"from": "x", "joined": False}, "B": {"joined": False}}}
    assert runjob.no_play(rec, job) == "replayed seat(s) A never joined"
    assert runjob.no_play(dict(rec, seats={"A": {"from": "x", "joined": 3.0}}), job) is None
    assert runjob.no_play(rec, dict(job, kind="drill")) is None
    res = {"job": JOB, "valid": True, "program_acted": True, "wscores": {"A": 0, "B": 0}, "no_play": "the world ran 0 steps"}
    assert not Q.ok(res) and Q.ok({k: v for k, v in res.items() if k != "no_play"})
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        (work / "res").mkdir()
        Q.write_res(work / "res" / f"{JOB['id']}.json", res)
        rows, excluded = collect.rows_of([JOB], work, {"sport": "toy"})
        assert excluded == {"no_play": [JOB["id"]]} and not rows[0]["valid"], (excluded, rows)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        globals()[sys.argv[2]](Path(sys.argv[3]))
        sys.exit(0)
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
