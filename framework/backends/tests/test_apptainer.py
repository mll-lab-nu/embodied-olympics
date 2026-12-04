#!/usr/bin/env python3
"""Unit tests of ApptainerBackend (framework/backends/apptainer*.py, apptainer_node/): no apptainer, no docker, no
cluster. The site file and its defaults; the job plan made from a task's compose file (steps, the relay topology:
each seat reaches only the world, its own gateway and its own practice; the seed only in the world's env); the relays
(the caller's source address, the egress allowlist); the exec channel of a model seat; the job controller under a
mocked `srun` / `squeue` / `scancel` (Slurm) and under the local scheduler (taskset).

    python3 framework/backends/tests/test_apptainer.py
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import apptainer as ab, apptainer_plan as ap, apptainer_site as site_mod, base  # noqa: E402
from framework.backends import apptainer_images as img_mod  # noqa: E402
from framework.backends.seat_env import ExecChannelEnvironment  # noqa: E402
from framework.run import entries, tasks  # noqa: E402
from framework.run.tests import shapes  # noqa: E402

NODE = REPO / "framework" / "backends" / "apptainer_node"
TT = shapes.duel()
# the mocked squeue below answers per call; the consolidated scheduler cache has its own tests (SlurmPollCache)
os.environ.setdefault("EO_SLURM_POLL_S", "0")
os.environ.setdefault("EO_SLURM_CACHE_DIR", tempfile.mkdtemp(prefix="eo-slurm-cache-"))


def tt_view():
    d = tasks.locate(TT)
    if (d / "manifest.lock.json").is_file() and not (d / "task.toml").is_file():
        tasks.ensure_package(d)
    return tasks.view(TT)


def pid_alive(pid: int) -> bool:
    """A live process (a zombie counts as gone)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            st = f.read()
    except OSError:
        return False
    return st[st.rindex(")") + 2:].split()[0] != "Z"


def user_scopes() -> bool:
    try:
        return subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "--collect", "true"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def wait_for(fn, timeout=20.0, every=0.1):
    t = time.time() + timeout
    while time.time() < t:
        v = fn()
        if v:
            return v
        time.sleep(every)
    return None


class RuntimeTmpDirs(unittest.TestCase):
    """The backend sets the container runtime's temporary and cache directories in both variable families wherever
    it sets one: Singularity 3.x reads SINGULARITY_CACHEDIR only, and a build on such a cluster wrote its cache into
    the user's HOME when only APPTAINER_CACHEDIR was exported."""

    def test_prelude_and_local_build_export_both_families(self):
        site = site_mod.Site(name="t", scheduler="slurm", workdir="/w/eo", build_tmp="/scratch/eo tmp")
        pre = site.prelude()
        for k, v in (("APPTAINER_TMPDIR", "'/scratch/eo tmp'"), ("SINGULARITY_TMPDIR", "'/scratch/eo tmp'"),
                     ("APPTAINER_CACHEDIR", "'/scratch/eo tmp/cache'"), ("SINGULARITY_CACHEDIR", "'/scratch/eo tmp/cache'")):
            self.assertIn(f"{k}={v}", pre)
        r = subprocess.run(["bash", "-c", pre + '\necho "$SINGULARITY_CACHEDIR|$APPTAINER_CACHEDIR"'],
                           capture_output=True, text=True, env={"PATH": os.environ["PATH"], "HOME": "/nonexistent"})
        self.assertIn("/scratch/eo tmp/cache|/scratch/eo tmp/cache", r.stdout)
        env = site_mod.container_tmp_env("/t")
        self.assertEqual(env, {"APPTAINER_TMPDIR": "/t", "APPTAINER_CACHEDIR": "/t/cache", "SINGULARITY_TMPDIR": "/t",
                               "SINGULARITY_CACHEDIR": "/t/cache"})
        src = (NODE.parent / "apptainer_images.py").read_text()
        self.assertIn("container_tmp_env(tmp)", src)                     # the local build sets both too


class SlurmPollCache(unittest.TestCase):
    """Scheduler state comes from ONE `squeue -u $USER` per site per poll_s, however many jobs / drivers ask."""

    class Tr:
        def __init__(self, out="", rc=0, link=False):
            self.calls, self.out, self.rc, self.link = [], out, rc, link

        def run(self, cmd, timeout=120, login=False, **kw):
            self.calls.append(cmd)
            if self.link:
                raise site_mod.LinkError("down")
            return subprocess.CompletedProcess(cmd, self.rc, self.out.encode(), b"")

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"EO_SLURM_POLL_S": "", "EO_SLURM_CACHE_DIR": self.tmp})
        self.env.start()
        site_mod.Scheduler._SNAP.clear()
        self.site = site_mod.Site(name="t", scheduler="slurm", workdir=self.tmp, slurm={"poll_s": 300})

    def tearDown(self):
        self.env.stop()
        site_mod.Scheduler._SNAP.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_many_jobs_and_schedulers_one_query(self):
        tr = self.Tr("11 RUNNING\n12 PENDING\n")
        a, b = site_mod.Scheduler(self.site, tr), site_mod.Scheduler(self.site, tr)
        for _ in range(50):
            self.assertEqual(a.state("11"), "RUNNING")
            self.assertEqual(b.state("12"), "PENDING")
            self.assertEqual(a.state("13"), "DONE")          # not listed, not submitted after the snapshot
        self.assertEqual(len(tr.calls), 1)
        self.assertNotIn("-j", tr.calls[0])
        site_mod.Scheduler._SNAP.clear()                       # another process on the host: reads the cache file
        c = site_mod.Scheduler(self.site, tr)
        self.assertEqual(c.state("11"), "RUNNING")
        self.assertEqual(len(tr.calls), 1)

    def test_new_job_pending_until_seen_and_cancel_is_done(self):
        tr = self.Tr("11 RUNNING\n")
        s = site_mod.Scheduler(self.site, tr)
        self.assertEqual(s.state("11"), "RUNNING")
        s._submitted["20"] = time.time() + 1                 # submitted after the snapshot
        self.assertEqual(s.state("20"), "PENDING")
        s.cancel("11")
        self.assertEqual(s.state("11"), "DONE")
        self.assertEqual([c for c in tr.calls if "squeue" in c], tr.calls[:1])

    def test_poll_interval_floor_and_override(self):
        s = site_mod.Scheduler(site_mod.Site(name="t", scheduler="slurm", workdir=self.tmp, slurm={"poll_s": 5}),
                               self.Tr())
        self.assertEqual(s.poll_s(), site_mod.MIN_POLL_S)                 # a site file cannot ask more often
        self.assertEqual(site_mod.Scheduler(self.site, self.Tr()).poll_s(), 300)
        with mock.patch.dict(os.environ, {"EO_SLURM_POLL_S": "1200"}):
            self.assertEqual(s.poll_s(), 1200)

    def test_cached_snapshot_ages_out_after_poll_s(self):
        tr = self.Tr("11 RUNNING\n")
        s = site_mod.Scheduler(self.site, tr)
        self.assertEqual(s.state("11"), "RUNNING")
        with mock.patch.object(site_mod.time, "time", return_value=time.time() + 301):
            tr.out = ""
            self.assertEqual(s.state("11"), "DONE")                      # gone after the next query
        self.assertEqual(len(tr.calls), 2)

    def test_two_drivers_a_job_submitted_during_the_query_is_pending(self):
        """Driver A's squeue is in flight (2 s) when driver B's sbatch returns: B's job is not in A's listing, and
        the snapshot is older than B's submission, so B sees PENDING (never DONE: a void Run, an orphaned job)."""
        import threading  # noqa: PLC0415

        class Slow(self.Tr):
            def run(self_, cmd, timeout=120, login=False, **kw):
                listing = self_.out                       # the listing as of the start of the query
                time.sleep(1.0)
                self_.calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, listing.encode(), b"")
        a = site_mod.Scheduler(self.site, Slow("100 RUNNING\n"))
        b = site_mod.Scheduler(self.site, Slow("100 RUNNING\n"))
        seen = {}
        th = threading.Thread(target=lambda: seen.setdefault("a", a.state("100")))
        th.start()
        time.sleep(0.4)
        b._submitted["101"] = time.time()                    # B's sbatch returns while A's query runs
        th.join()
        self.assertEqual(seen["a"], "RUNNING")
        self.assertEqual(b.state("101"), "PENDING")          # from the shared cache A just wrote

    def test_job_state_prefers_the_jobs_own_files(self):
        files = set()
        tr = self.Tr("")
        tr.exists = lambda p: p in files
        be = ab.ApptainerBackend.__new__(ab.ApptainerBackend)
        be.tr = tr
        be.sched = mock.Mock()
        h = mock.Mock(rdir="/w/runs/r", jid="7")
        be.sched.state.return_value = "PENDING"                 # the poll is minutes old
        self.assertEqual(be._job_state(h), "PENDING")
        files.add("/w/runs/r/status/job.out")                   # Slurm started it meanwhile
        self.assertEqual(be._job_state(h), "RUNNING")
        files.add("/w/runs/r/status/done.json")                 # its controller finished
        be.sched.state.return_value = "RUNNING"
        self.assertEqual(be._job_state(h), "DONE")

    def test_unreachable_is_unknown_and_not_retried_before_poll_s(self):
        tr = self.Tr(link=True)
        s = site_mod.Scheduler(self.site, tr)
        for _ in range(20):
            self.assertEqual(s.state("11"), "UNKNOWN")
        self.assertEqual(len(tr.calls), 1)
        tr2 = self.Tr(rc=1)
        site_mod.Scheduler._SNAP.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)
        s2 = site_mod.Scheduler(self.site, tr2)
        for _ in range(20):
            self.assertEqual(s2.state("11"), "UNKNOWN")
        self.assertEqual(len(tr2.calls), 1)


    def test_a_malformed_answer_is_unknown_never_done(self):
        """`11\n12 RUNNING\n` (a row without its state): job 11's absence proves nothing; it stays UNKNOWN until a
        readable answer, and within poll_s the stale rows are not used to call any job DONE."""
        tr = self.Tr("11\n12 RUNNING\n")
        s = site_mod.Scheduler(self.site, tr)
        for _ in range(5):
            self.assertEqual(s.state("11"), "UNKNOWN")
            self.assertEqual(s.state("13"), "UNKNOWN")
        self.assertEqual(len(tr.calls), 1)
        self.assertEqual(site_mod.parse_squeue(b"11\n12 RUNNING\n"), ({"11": "UNKNOWN", "12": "RUNNING"}, False))
        self.assertEqual(site_mod.parse_squeue(b"11 RUNNING\n\n12 PENDING\n"),
                         ({"11": "RUNNING", "12": "PENDING"}, True))

    def test_only_the_exact_columns_and_slurms_own_states(self):
        """A row is a job's state only when it is exactly "<decimal id> <Slurm state>"; any other row makes its job
        UNKNOWN (bounded) and the answer incomplete, so no absent job reads DONE from it ("12 ???" once let job 11
        read DONE); ids compare as integers ("011" is job 11); two disagreeing rows of one job make it UNKNOWN. A
        complete answer keeps the old rule: an absent job is DONE unless submitted after the answer was taken."""
        P = site_mod.parse_squeue
        for out, jobs in ((b"11 RUNNING extra\n", {"11": "UNKNOWN"}), (b"11 RUNNING 0:01\n", {"11": "UNKNOWN"}),
                          (b"squeue: error: slurm_load_jobs\n", {}), (b"JOBID STATE\n11 RUNNING\n", {"11": "RUNNING"}),
                          (b"11\n", {"11": "UNKNOWN"}), (b"11_3 RUNNING\n", {}), (b"12 ???\n", {"12": "UNKNOWN"}),
                          (b"11 RUNNING\n11 FAILED\n", {"11": "UNKNOWN"}), (b"12 running\n", {"12": "UNKNOWN"})):
            self.assertEqual(P(out), (jobs, False), out)
        self.assertEqual(P(b"011 RUNNING\n12 TIMEOUT\n11 RUNNING\n"), ({"11": "RUNNING", "12": "TIMEOUT"}, True))
        self.assertEqual(P(b""), ({}, True))
        for out, want11 in (("12 ???\n", "UNKNOWN"), ("011 RUNNING\n", "RUNNING"), ("12 PENDING\n", "DONE"),
                            ("12 PENDING\n13_1 RUNNING\n", "UNKNOWN"), ("11 RUNNING\n11 PENDING\n", "UNKNOWN")):
            site_mod.Scheduler._SNAP.clear()
            shutil.rmtree(self.tmp, ignore_errors=True)
            self.assertEqual(site_mod.Scheduler(self.site, self.Tr(out)).state("11"), want11, out)
        site_mod.Scheduler._SNAP.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)
        s = site_mod.Scheduler(self.site, self.Tr("12 PENDING\n"))
        s._submitted["11"] = time.time() + 5                     # submitted after the answer: PENDING, never DONE
        self.assertEqual(s.state("11"), "PENDING")
        site_mod.Scheduler._SNAP.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)
        tr = self.Tr("11 RUNNING\n12 FROBNICATED\n13 FAILED\n14 COMPLETING\n15 CONFIGURING\n16 SUSPENDED\n"
                     "17 REQUEUED\n18 OUT_OF_MEMORY\n")
        s = site_mod.Scheduler(self.site, tr)
        self.assertEqual({j: s.state(j) for j in "11 12 13 14 15 16 17 18 19".split()},
                         {"11": "RUNNING", "12": "UNKNOWN", "13": "DONE", "14": "RUNNING", "15": "PENDING",
                          "16": "SUSPENDED", "17": "PENDING", "18": "DONE", "19": "UNKNOWN"})
        with mock.patch.dict(os.environ, {"EO_SLURM_UNKNOWN_S": "0.2"}):
            self.assertEqual(s.state("12", fail_unknown=True), "UNKNOWN")
            time.sleep(0.3)
            with self.assertRaisesRegex(site_mod.SiteError, "unknown for"):     # bounded, like an unreachable side
                s.state("12", fail_unknown=True)

    def test_the_start_wait_reads_the_jobs_own_output_before_failing_unknown(self):
        """The scheduler's answer stays unreadable past the unknown limit, but Slurm already wrote the job's output
        file: the job runs (job_start), no failure; without that file the wait fails loudly."""
        b = object.__new__(ab.ApptainerBackend)
        b.site = SimpleNamespace(scheduler="slurm", slurm={"queue_wait_s": 60})
        b.log = lambda *a: None

        class Sched:
            def state(self, jid, fail_unknown=False):
                raise site_mod.SiteError("job 11: the scheduler's state of this job has been unknown for 2000 s")
        b.sched = Sched()

        class Pending:
            def state(self, jid, fail_unknown=False):
                return "PENDING"
        b.site.slurm = {"queue_wait_s": 0.001}                 # at the queue deadline the job's output decides too
        b.sched = Pending()
        ev = []
        looks = []                                              # absent at the regular look, there at the deadline
        b.tr = SimpleNamespace(exists=lambda path: bool(looks.append(path)) or len(looks) > 1)
        with mock.patch.object(ab.time, "sleep", lambda s: None):
            b._await_start(SimpleNamespace(jid="11", rdir="/w/r",
                                           events=SimpleNamespace(add=lambda k, **kw: ev.append(k))))
        self.assertEqual(ev[-1], "job_start")
        b.site.slurm, b.sched = {"queue_wait_s": 60}, Sched()
        for has_out in (True, False):
            b.tr = SimpleNamespace(exists=lambda path, v=has_out: v and path.endswith("status/job.out"))
            ev = []
            h = SimpleNamespace(jid="11", rdir="/w/r", events=SimpleNamespace(add=lambda k, **kw: ev.append(k)))
            if has_out:
                b._await_start(h)
                self.assertEqual(ev, ["job_start"])
            else:
                with self.assertRaisesRegex(site_mod.SiteError, "unknown for"):
                    b._await_start(h)

    def test_a_local_timeout_is_unknown(self):
        class Slow(self.Tr):
            def run(self, cmd, timeout=120, login=False, **kw):
                self.calls.append(cmd)
                raise site_mod.SiteError("local: timed out after 60 s: squeue")
        s = site_mod.Scheduler(self.site, Slow())
        self.assertEqual(s.state("11"), "UNKNOWN")

    def test_unknown_for_too_long_fails_loudly(self):
        tr = self.Tr(link=True)
        s = site_mod.Scheduler(self.site, tr)
        with mock.patch.dict(os.environ, {"EO_SLURM_UNKNOWN_S": "0.5", "EO_SLURM_POLL_S": "0"}):
            self.assertEqual(s.state("11", fail_unknown=True), "UNKNOWN")   # the first unknown starts the clock
            time.sleep(0.6)
            self.assertEqual(s.state("11"), "UNKNOWN")                 # teardown asks without: never raises
            with self.assertRaisesRegex(site_mod.SiteError, "unknown for"):
                s.state("11", fail_unknown=True)

    def test_the_cache_is_read_again_under_the_lock(self):
        """Two drivers between their cache read and the lock: the second finds the first one's fresh answer in the
        cache file and asks the scheduler no second time in one poll_s."""
        tr = self.Tr("11 RUNNING\n")
        a = site_mod.Scheduler(self.site, tr)
        stale = {"t": time.time() - 1000, "tried": time.time() - 1000, "jobs": {}}
        site_mod.Scheduler._SNAP[a._snap_key()] = stale              # what both read before the lock
        self.assertEqual(a.state("11"), "RUNNING")                   # the first asks
        site_mod.Scheduler._SNAP[a._snap_key()] = stale              # the second still holds the old read
        real = json.loads
        calls = {"n": 0}

        def loads_old_then_real(text, *k, **kw):                     # its first (pre-lock) cache read was old too
            calls["n"] += 1
            return stale if calls["n"] == 1 else real(text, *k, **kw)
        b = site_mod.Scheduler(self.site, tr)
        with mock.patch.object(site_mod.json, "loads", loads_old_then_real):
            self.assertEqual(b.state("11"), "RUNNING")
        self.assertEqual(len(tr.calls), 1)


class SiteFile(unittest.TestCase):
    def test_defaults_and_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "mysite.toml"
            f.write_text('[site]\nscheduler = "slurm"\nssh = "login.example"\nworkdir = "/shared/eo"\n'
                         'setup = ["module load apptainer"]\n[slurm]\naccount = "acct"\npartition = "cpu"\n'
                         'memory = false\n[egress.allow]\nazure = ["my.endpoint.example:443"]\n')
            s = site_mod.Site.load(str(f))
            self.assertEqual((s.name, s.scheduler, s.ssh), ("mysite", "slurm", "login.example"))
            self.assertEqual(s.allow("anthropic"), ["api.anthropic.com:443"])
            self.assertEqual(s.allow("chatgpt"), ["chatgpt.com:443"])
            self.assertEqual(s.allow("azure"), ["my.endpoint.example:443"])
            self.assertEqual(s.allow("nowhere"), [])
            self.assertEqual(s.allow("selfhost_glm"), [])                 # no endpoint configured: no route
            fake = "selfhost_glm=http://203.0.113.10:8080, selfhost_deepseek=https://203.0.113.11"
            with mock.patch.dict(os.environ, {"EO_SELFHOST_ROUTES": fake}):
                self.assertEqual(s.allow("selfhost_glm"), ["203.0.113.10:8080"])
                self.assertEqual(s.allow("selfhost_deepseek"), ["203.0.113.11:443"])
            self.assertEqual(site_mod.selfhost_routes(""), {})
            with self.assertRaises(ValueError):
                site_mod.selfhost_routes("selfhost_glm")
            self.assertNotIn("acct", json.dumps(s.describe()))          # the Run records no account name
            self.assertFalse(s.slurm_memory())
            self.assertEqual(site_mod.Site.load(str(f), scheduler="local").scheduler, "local")
            sched = site_mod.Scheduler(s, site_mod.Transport(s))
            script = sched.batch_script("/shared/eo/runs/x", "eo-x", 19, 45056, 7200)
            self.assertIn("#SBATCH -A acct", script)
            self.assertIn("#SBATCH -p cpu", script)
            self.assertIn("#SBATCH -t 02:00:00", script)
            self.assertNotIn("--mem", script)                          # the site's nodes declare no memory
            self.assertIn("module load apptainer", script)
            f.write_text('[site]\nscheduler = "slurm"\n')
            with self.assertRaises(site_mod.SiteError):                 # a Slurm site needs a shared workdir
                site_mod.Site.load(str(f))

    def test_where_the_match_runs(self):
        """The Runner's admission checks this machine's load only when the match runs here (framework/run/admission.py):
        the local scheduler on this machine; not a Slurm job, not a site reached over ssh."""
        here = ab.ApptainerBackend(site=site_mod.Site(scheduler="local"), log=lambda *a: None)
        job = ab.ApptainerBackend(site=site_mod.Site(scheduler="slurm", workdir="/shared/eo"), log=lambda *a: None)
        remote = ab.ApptainerBackend(site=site_mod.Site(scheduler="local", ssh="box.example"), log=lambda *a: None)
        self.assertEqual([b.executes_here() for b in (here, job, remote)], [True, False, False])
        self.assertTrue(base.Backend.executes_here(here))

    def test_ssh_control_tag(self):
        """$EO_SSH_CONTROL_TAG: opt-in; with ssh_multiplex a run with it has a connection of its own, without it every
        run shares one; on a site without ssh_multiplex (the operator's own connection) it changes nothing, with a
        warning."""
        def path_of(tr):
            return [o for o in tr.ssh_opts() if o.startswith("ControlPath=")]
        mux = site_mod.Site(name="keyed", ssh="login.example", ssh_multiplex=True)
        own = site_mod.Site(name="twofa", ssh="login.example")
        old = os.environ.pop("EO_SSH_CONTROL_TAG", None)
        try:
            self.assertEqual(path_of(site_mod.Transport(mux)), ["ControlPath=~/.ssh/eo-cm-%C"])
            os.environ["EO_SSH_CONTROL_TAG"] = "pilot/7 x;y"
            self.assertEqual(path_of(site_mod.Transport(mux)), ["ControlPath=~/.ssh/eo-cm-pilot7xy-%C"])
            said = []
            tr = site_mod.Transport(own, said.append)
            self.assertEqual(path_of(tr), [])                          # the ssh config's own master, untouched
            self.assertEqual(len(said), 1)
            self.assertIn("ignored", said[0])
            said.clear()
            site_mod.Transport(mux, said.append)
            site_mod.Transport(site_mod.Site(), said.append)            # this machine: no ssh at all
            self.assertEqual(said, [])
        finally:
            os.environ.pop("EO_SSH_CONTROL_TAG", None)
            if old is not None:
                os.environ["EO_SSH_CONTROL_TAG"] = old

    def test_times(self):
        self.assertEqual(site_mod.parse_time("2-00:00:00"), 172800)
        self.assertEqual(site_mod.parse_time("04:00:00"), 14400)
        self.assertEqual(site_mod.parse_time("30"), 1800)
        self.assertEqual(site_mod.fmt_time(8700), "02:25:00")
        self.assertEqual(site_mod.fmt_time(90000), "1-01:00:00")
        self.assertEqual(site_mod.size_mb("8g"), 8192)
        self.assertEqual(site_mod.size_mb("512M"), 512)

    def test_new_check_rows_have_categories(self):
        self.assertEqual(base.category_of("site_reachable"), "topology")
        self.assertEqual(base.category_of("job_time_limit"), "resource_shape")
        self.assertEqual(base.category_of("egress.A"), "harness")
        self.assertEqual(base.category_of("seat_cpuset"), "resource_shape")   # affinity-only sites: dev waives


class JobPlan(unittest.TestCase):
    def make(self, kinds=None, adapters=None, egress=None, options=None):
        tv = tt_view()
        ents = {s: entries.resolve("oracle") for s in tv.seats}
        kinds = kinds or {s: "oracle" for s in tv.seats}
        plan = SimpleNamespace(world_env={"DUEL_SEED": "4242", "RCB_SEED": "4242", "RO_SEAT_CODES": "A=x,B=y",
                                          "FIRST_PLAYER": "A"},
                               seat_env={s: entries.seat_env(ents[s], s) for s in tv.seats}, entries=ents,
                               reservation={}, run_dir=Path("/tmp/x/run-1"), run_id="X/run-1",
                               options=dict(options or {}))
        s = site_mod.Site(name="t", scheduler="slurm", workdir="/shared")
        sifs = {"world": "/i/w.sif", "seat": "/i/s.sif", "driver": "/i/d.sif",
                **{f"seat:{x}": "/i/s.sif" for x in tv.seats}}
        return tv, ap.build(tv, plan, sifs=sifs, entry_kinds=kinds, egress=egress or {}, site=s, adapters=adapters)

    def test_steps_and_isolation(self):
        tv, b = self.make()
        names = [st["name"] for st in b.steps]
        self.assertEqual(names[0], "world")
        self.assertIn("seat_A", names)
        self.assertIn("seat_B", names)
        seat_a = next(st for st in b.steps if st["name"] == "seat_A")
        self.assertIn(tv.services["A"], seat_a["members"])
        self.assertIn("practice_a", seat_a["members"])                 # the practice sidecar shares the seat's pool
        self.assertEqual(seat_a["cpus"], int(float(tv.per_seat["cpus"])))
        # each seat reaches the world's match port and its own gateway only
        sa, sb = tv.services["A"], tv.services["B"]
        self.assertEqual(sorted(b.clients[("sim", sa)]), [8000, 18090])
        self.assertEqual(sorted(b.clients[("sim", sb)]), [8000, 18091])
        self.assertNotIn(("practice_b", sa), b.clients)
        script = b.files[f"steps/seat_A.sh"]
        self.assertNotIn("seat_b", script.replace(sa, ""))             # nothing of seat B is mounted into seat A
        self.assertNotIn("practice_b", script)
        self.assertIn("--net --network none", script)
        # the world knows each caller by its own address; the caller's relays dial from it
        hosts = b.files["ctl/hosts/sim"]
        src = b.containers[sa].src
        self.assertIn(f"{src} {sa}", hosts)
        self.assertIn(f"@{src}", b.files["ctl/relays/sim.txt"])
        # a seat's program finds the match at $SIM_URL (11-02), the name its own hosts file resolves to its relay
        for s, svc in ((x, tv.services[x]) for x in tv.seats):
            self.assertIn("SIM_URL='http://sim:8000'", b.files[f"env/{svc}.env"].splitlines(), s)
            self.assertTrue(any(x.split()[:1] == ["127.0.0.1"] and "sim" in x.split()[1:]
                                for x in b.files[f"ctl/hosts/{svc}"].splitlines()), s)
        # the seed only in the world's env (0600, node-local), never in the files
        self.assertIn("4242", b.world_env)
        self.assertFalse(any("4242" in t for t in b.files.values()))
        self.assertEqual(b.probes["A"]["other_ports"], [18091])
        self.assertIn(sb, b.probes["A"]["others"])
        self.assertEqual(b.job["egress"], [])                          # oracle seats: no egress at all
        self.assertNotIn("HTTPS_PROXY", b.world_env)

    def test_competition_rules_in_every_seat(self):
        """A competition's fixture (the Runner's option `competition`, the unified instruction of 10-30): every seat's
        `game rules` file is the Task's RULES.md (Part A) + the competition's Part B, bound read-only over the image's."""
        comp = {"competition_id": "c", "title": "the Open Arena", "continuity": {"mode": "fresh"},
                "schedule": {"strategy": "round_robin@1"}, "aggregate": {"rule": "pairwise_matrix+bradley_terry@1"}}
        tv, b = self.make(options={"competition": comp})
        for seat in tv.seats:
            text = b.files[f"seats/{seat}/rules/RULES.md"]
            self.assertLess(text.index("# Part A: the match rules"), text.index("# Part B: the competition rules"))
            self.assertIn("/opt/rules/RULES.md", b.files[f"steps/seat_{seat}.sh"])
        _, b = self.make()
        self.assertFalse(any(k.endswith("rules/RULES.md") for k in b.files))     # ad hoc: the image's file

    def test_steps_wait_only_for_earlier_servers(self):
        _, b = self.make()
        started = set()
        for st in b.steps:
            for n in st["needs"]:
                server = n.split("/")[1].split("--")[0]
                self.assertIn(server, started, (st["name"], n))
            started |= set(st["members"])

    def test_model_seat_egress_and_driver(self):
        tv = tt_view()
        kinds = {tv.seats[0]: "adapter", tv.seats[1]: "oracle"}
        spec = {"seat": tv.seats[0], "container": "unix:/eo/x/exec.sock"}
        _, b = self.make(kinds=kinds, adapters={tv.seats[0]: (spec, "play well\n")},
                         egress={tv.seats[0]: ["api.anthropic.com:443"]})
        s0 = tv.seats[0]
        self.assertEqual([e["allow"] for e in b.job["egress"]], [["api.anthropic.com:443"]])
        self.assertIn(f"RO_SEAT_ENV_HTTPS_PROXY_{s0}='http://127.0.0.1:3128'", b.world_env)
        self.assertNotIn(f"RO_SEAT_ENV_HTTPS_PROXY_{tv.seats[1]}", b.world_env)
        drv = next(st for st in b.steps if st["name"] == f"driver_{s0}")
        self.assertEqual(drv["needs"], [f"x/{s0.lower()}/exec.sock"])
        self.assertEqual(json.loads(b.files[f"seats/{s0}/driver/spec.json"])["container"], "unix:/eo/x/exec.sock")
        self.assertEqual(b.files[f"seats/{s0}/driver/instruction.md"], "play well\n")
        self.assertEqual(b.job["harness"][s0]["kind"], "adapter")

    def test_subst(self):
        env = {"A": "1", "E": ""}
        self.assertEqual(ap.subst("${A:-x}", env), "1")
        self.assertEqual(ap.subst("${E:-x}", env), "x")
        self.assertEqual(ap.subst("${E-x}", env), "")
        self.assertEqual(ap.subst("${N:-${A:-z}}", env), "1")
        self.assertEqual(ap.subst("${N}", env), "")


GPU_COMPOSE = """
services:
  main:
    depends_on: [sim]
  sim:
    image: sha256:aaaa
    command: python3 /srv/core/launch.py
    cpus: 4
    mem_limit: 8g
    networks: [default, play]
    environment:
      RO_SEATS: "A"
      RO_SEED: "${DUEL_SEED:-1}"
  player:
    build:
      context: .
    command: ["sh", "-c", "sleep infinity"]
    cpus: 6
    cpuset: "${RCB_POOL_CPUS_A:-4-9}"
    mem_limit: 12g
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["${RCB_POOL_GPU_A:-0}"]
              capabilities: [gpu]
    volumes: [agent_output:/app/output]
    networks: [play, egress]
    environment:
      SEAT: A
  practice:
    image: sha256:aaaa
    command: ["python3", "-m", "core.practice"]
    cpus: 6
    cpuset: "${RCB_POOL_CPUS_A:-4-9}"
    mem_limit: 4g
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["${RCB_POOL_GPU_A:-0}"]
              capabilities: [gpu]
    networks:
      play:
        aliases: [practice]
      pp: {}
  practice_player:
    image: sha256:aaaa
    command: ["python3", "/srv/practice_player_server.py", "serve"]
    cpus: 1
    mem_limit: 1g
    networks:
      pp:
        aliases: [practice-player]
networks:
  play: {internal: true}
  pp: {internal: true}
  egress: {}
volumes:
  agent_output: {}
"""


PLATFORM_COMPOSE = """
services:
  sim:
    image: sha256:aaaa
    command: python3 /srv/core/launch.py
    cpus: 12
    cpuset: "${RCB_SIM_CPUS:-1-6,25-30,16,40}"
    mem_limit: 8g
    networks: [default, play]
    environment:
      RO_SEATS: "A"
      RO_PLATFORM_CPUS: "${RCB_PLATFORM_CPUS:-16,40}"
  player:
    build:
      context: .
    command: ["sh", "-c", "sleep infinity"]
    cpus: 8
    cpuset: "${RCB_POOL_CPUS_A:-8-15}"
    mem_limit: 12g
    networks: [play]
    environment:
      SEAT: A
networks:
  play: {internal: true}
"""


class PlatformSeatCpus(unittest.TestCase):
    """A match-format task (a platform seat in the world): the world's RO_PLATFORM_CPUS is the reservation's
    RCB_PLATFORM_CPUS (before, the apptainer backend took the compose default, CPUs of the reference machine
    outside the slot, and the match refused to start); without a reservation the world's last N CPUs ("last:N"),
    never the default; the reservation sizes the platform group from the compose when the TaskSpec does not."""

    def build(self, reservation=None):
        d = Path(tempfile.mkdtemp(prefix="eo-plat-plan-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "environment").mkdir()
        (d / "environment" / "docker-compose.yaml").write_text(PLATFORM_COMPOSE)
        (d / "task.toml").write_text('[agent]\nuser = "player"\n')
        try:
            import yaml  # noqa: F401,PLC0415
        except ImportError:
            if not shutil.which("docker"):
                self.skipTest("needs PyYAML or docker compose to read a compose file")
        task = SimpleNamespace(path=d, services={"A": "player"}, seats=["A"], per_seat={"cpus": 8}, taskspec={})
        ent = entries.resolve("oracle")
        plan = SimpleNamespace(world_env={"DUEL_SEED": "7"}, seat_env={"A": entries.seat_env(ent, "A")},
                               entries={"A": ent}, reservation=reservation or {}, run_dir=Path("/tmp/x/run-1"),
                               run_id="X/run-1", options={})
        site = site_mod.Site(name="t", scheduler="local", workdir="/shared")
        b = ap.build(task, plan, sifs={"world": "/i/w.sif", "seat": "/i/s.sif", "seat:A": "/i/s.sif"},
                     entry_kinds={"A": "oracle"}, egress={}, site=site)
        return task, b.containers["sim"].env

    def test_reserved_and_unreserved(self):
        from framework.backends import base  # noqa: PLC0415
        task, env = self.build({"env": {"RCB_SIM_CPUS": "24-35,60-61", "RCB_PLATFORM_CPUS": "60-61",
                                        "RCB_POOL_CPUS_A": "36-43"}})
        self.assertEqual(env["RO_PLATFORM_CPUS"], "60-61")
        _, env = self.build()
        self.assertEqual(env["RO_PLATFORM_CPUS"], "last:2")
        self.assertEqual(base.compose_platform_vcpu(task), 2)
        self.assertEqual(base.platform_env(task, {"RCB_PLATFORM_CPUS": "5"}), {})
        (Path(task.path) / "environment" / "docker-compose.yaml").write_text(PLATFORM_COMPOSE.replace(
            '"${RCB_PLATFORM_CPUS:-16,40}"', '"${RCB_PLATFORM_CPUS:?4 vCPU: no default cpuset fits}"'))
        self.assertEqual(base.compose_platform_vcpu(task), 4)
        self.assertEqual(base.platform_env(SimpleNamespace(path="/nonexistent", taskspec={}), {}), {})


class HostEnv(unittest.TestCase):
    """The run host's operator settings (base.HOST_ENV: EO_SELFHOST_ROUTES) reach the world although it runs with a
    clean environment: the generated compose declares ${VAR:-} and both backends fill it from the run host's
    environment (rehearsal 11-06: self-hosted seats exited at start, the variable never reached the sim container).
    Fake documentation addresses only (RFC 5737)."""
    FAKE = "selfhost_glm=http://203.0.113.10:8080,selfhost_deepseek=http://203.0.113.10:8082"

    def test_apptainer_world_gets_it(self):
        compose = PLATFORM_COMPOSE.replace('      RO_SEATS: "A"\n',
                                           '      RO_SEATS: "A"\n      EO_SELFHOST_ROUTES: "${EO_SELFHOST_ROUTES:-}"\n')
        t = PlatformSeatCpus("test_reserved_and_unreserved")
        t.addCleanup = self.addCleanup
        t.skipTest = self.skipTest
        with mock.patch.object(sys.modules[__name__], "PLATFORM_COMPOSE", compose):
            with mock.patch.dict(os.environ, {"EO_SELFHOST_ROUTES": self.FAKE}):
                _, env = t.build()
            self.assertEqual(env.get("EO_SELFHOST_ROUTES"), self.FAKE)
            env_unset = dict(os.environ)
            env_unset.pop("EO_SELFHOST_ROUTES", None)
            with mock.patch.dict(os.environ, env_unset, clear=True):
                _, env = t.build()
            self.assertEqual(env.get("EO_SELFHOST_ROUTES", ""), "")

    def test_compose_backend_env_and_generated_sim_env(self):
        from framework.backends import base, compose  # noqa: PLC0415
        self.assertEqual(base.host_env({"EO_SELFHOST_ROUTES": self.FAKE, "OTHER": "x"}),
                         {"EO_SELFHOST_ROUTES": self.FAKE})
        self.assertEqual(base.host_env({"EO_SELFHOST_ROUTES": ""}), {})
        plan = SimpleNamespace(world_env={}, seat_env={}, reservation={}, task=SimpleNamespace(path="/nonexistent",
                                                                                               taskspec={}))
        be = compose.ComposeBackend.__new__(compose.ComposeBackend)
        be.video = False
        with mock.patch.dict(os.environ, {"EO_SELFHOST_ROUTES": self.FAKE}):
            self.assertEqual(be._env(plan)["EO_SELFHOST_ROUTES"], self.FAKE)
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
        import generate  # noqa: PLC0415
        src = Path(generate.__file__).read_text()
        for var in base.HOST_ENV:                     # every host setting is declared in the generated sim service
            self.assertIn(f'"{var}": "${{{var}:-}}"', src)


class GpuPlan(unittest.TestCase):
    """A GPU seat (the compose file reserves a GPU for the seat and its practice): its step asks the scheduler
    for one GPU, the seat and its practice run with --nv, the world and the practice player get none."""

    def build(self, scheduler="slurm", reservation=None, gres=None):
        d = Path(tempfile.mkdtemp(prefix="eo-gpu-plan-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "environment").mkdir()
        (d / "environment" / "docker-compose.yaml").write_text(GPU_COMPOSE)
        (d / "task.toml").write_text('[agent]\nuser = "player"\n')
        try:
            import yaml  # noqa: F401,PLC0415
        except ImportError:
            if not shutil.which("docker"):
                self.skipTest("needs PyYAML or docker compose to read a compose file")
        task = SimpleNamespace(path=d, services={"A": "player"}, seats=["A"], per_seat={"cpus": 6})
        ent = entries.resolve("oracle")
        plan = SimpleNamespace(world_env={"DUEL_SEED": "7"}, seat_env={"A": entries.seat_env(ent, "A")},
                               entries={"A": ent}, reservation=reservation or {}, run_dir=Path("/tmp/x/run-1"),
                               run_id="X/run-1", options={})
        site = site_mod.Site(name="t", scheduler=scheduler, workdir="/shared", gpu={"gres": gres} if gres else {})
        sifs = {"world": "/i/w.sif", "seat": "/i/s.sif", "seat:A": "/i/s.sif"}
        return ap.build(task, plan, sifs=sifs, entry_kinds={"A": "oracle"}, egress={}, site=site)

    def test_gpu_steps(self):
        b = self.build(gres="gpu:a100:{n}")
        steps = {st["name"]: st for st in b.steps}
        self.assertEqual((steps["seat_A"]["gpus"], steps["seat_A"]["gres"]), (1, "gpu:a100:1"))
        self.assertEqual(sorted(steps["seat_A"]["members"]), ["player", "practice"])
        self.assertEqual((steps["world"]["gpus"], steps["world"]["gres"]), (0, ""))
        self.assertEqual(steps["practice_player"]["gpus"], 0)
        seat = b.files["steps/seat_A.sh"]
        self.assertEqual(seat.count("--nv"), 2)                      # the seat and its practice
        self.assertIn("APPTAINERENV_CUDA_VISIBLE_DEVICES", seat)
        self.assertIn("seat_entry.sh player oracle gpu", seat)
        self.assertNotIn("--nv", b.files["steps/world.sh"])
        self.assertNotIn("--nv", b.files["steps/practice_player.sh"])
        self.assertNotIn("agent_output", seat)                       # /app/output is the backend's own

    def test_practice_player_own_image(self):
        """A sidecar whose compose image is not the world's (sport.toml [devworld.practice_player] image, e.g. an
        internal image with a third-party program) runs its own SIF; without one it runs the world's (before:
        the champion practice player got 409 in every seat because its container ran the official image)."""
        try:
            import yaml  # noqa: F401,PLC0415
        except ImportError:
            if not shutil.which("docker"):
                self.skipTest("needs PyYAML or docker compose to read a compose file")
        d = Path(tempfile.mkdtemp(prefix="eo-own-plan-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "environment").mkdir()
        (d / "task.toml").write_text('[agent]\nuser = "player"\n')
        t = SimpleNamespace(path=d, services={"A": "player"}, seats=["A"], per_seat={"cpus": 6})
        (d / "environment" / "docker-compose.yaml").write_text(GPU_COMPOSE)
        self.assertEqual(ap.own_images(t), [])
        own = GPU_COMPOSE.replace("  practice_player:\n    image: sha256:aaaa", "  practice_player:\n    image: sha256:bbbb")
        (d / "environment" / "docker-compose.yaml").write_text(own)
        self.assertEqual(ap.own_images(t), ["sha256:bbbb"])
        ent = entries.resolve("oracle")
        plan = SimpleNamespace(world_env={}, seat_env={"A": entries.seat_env(ent, "A")}, entries={"A": ent},
                               reservation={}, run_dir=Path("/tmp/x/run-1"), run_id="X/run-1", options={})
        site = site_mod.Site(name="t", scheduler="local", workdir="/shared")
        sifs = {"world": "/i/w.sif", "seat": "/i/s.sif", "seat:A": "/i/s.sif"}
        with self.assertRaises(KeyError):                            # its SIF is required, never the world's
            ap.build(t, plan, sifs=sifs, entry_kinds={"A": "oracle"}, egress={}, site=site)
        b = ap.build(t, plan, sifs={**sifs, ap.OWN_IMAGE + "sha256:bbbb": "/i/pp.sif"}, entry_kinds={"A": "oracle"},
                     egress={}, site=site)
        self.assertEqual(b.containers["practice_player"].image, "image:sha256:bbbb")
        self.assertIn("/i/pp.sif", b.files["steps/practice_player.sh"])
        self.assertNotIn("/i/w.sif", b.files["steps/practice_player.sh"])
        self.assertIn("/i/w.sif", b.files["steps/world.sh"])

    def test_local_gpu_device(self):
        b = self.build(scheduler="local", reservation={"env": {"RCB_POOL_GPU_A": "1", "RCB_POOL_CPUS_A": "4-9"}})
        st = next(x for x in b.steps if x["name"] == "seat_A")
        self.assertEqual((st["gpu_devices"], st["gres"]), ("1", "gpu:1"))

    def test_site_gpu(self):
        s = site_mod.Site(gpu={"per_node": 4, "model": "NVIDIA A100-SXM4-40GB", "gres": "gpu:{n}"})
        self.assertEqual((s.gres(2), s.gpus_per_node(), s.min_driver()), ("gpu:2", 4, 580))
        sched = site_mod.Scheduler(s, site_mod.Transport(s))
        self.assertIn("#SBATCH --gres=gpu:1", sched.batch_script("/r", "x", 12, 1000, 3600, gpus=1))
        self.assertNotIn("--gres", sched.batch_script("/r", "x", 12, 1000, 3600))
        self.assertEqual(ab._major("535.104.05"), 535)
        self.assertEqual(ab._gpu_text({"devices": [{"name": "A100", "uuid": "GPU-1"}]}), "A100 GPU-1")
        self.assertEqual(base.category_of("gpu_driver"), "resource_shape")

    def test_local_gpu_isolation(self):
        """On a local site a GPU container gets only its own GPU / MIG instance (apptainer --nvccli
        with NVIDIA_VISIBLE_DEVICES = the step's reserved device), never --nv's every device of the machine; the world
        and the practice player get no GPU at all."""
        b = self.build(scheduler="local", reservation={"env": {"RCB_POOL_GPU_A": "MIG-x", "RCB_POOL_CPUS_A": "4-9"}})
        seat = b.files["steps/seat_A.sh"]
        self.assertEqual(seat.count("--nvccli"), 2)                  # the seat and its practice
        self.assertNotIn("'--nv'", seat)
        self.assertNotIn(" --nv ", seat)
        self.assertIn(ap.GPU_ENV_NVCCLI, seat)
        for other in ("steps/world.sh", "steps/practice_player.sh"):
            self.assertNotIn("--nv", b.files[other])
            self.assertNotIn("NVIDIA_VISIBLE_DEVICES", b.files[other])
        st = next(x for x in b.steps if x["name"] == "seat_A")
        self.assertEqual(st["gpu_devices"], "MIG-x")

    def test_gpu_env_nvccli(self):
        """The step's devices into NVIDIA_VISIBLE_DEVICES (apptainer reads it from its own environment); inside, a
        UUID stays and indices are renumbered from 0; no reservation = every GPU (a dev run)."""
        if not shutil.which("bash") or not shutil.which("awk"):
            self.skipTest("needs bash and awk")
        show = ('; echo "$NVIDIA_VISIBLE_DEVICES|${APPTAINERENV_CUDA_VISIBLE_DEVICES:-}|'
                '$NVIDIA_DRIVER_CAPABILITIES"')
        for cvd, want in (("MIG-a", "MIG-a|MIG-a"), ("1", "1|0"), ("2,3", "2,3|0,1"), ("", "all|")):
            env = {k: v for k, v in os.environ.items() if k not in ("APPTAINERENV_CUDA_VISIBLE_DEVICES",
                                                                       "NVIDIA_VISIBLE_DEVICES")}
            env["CUDA_VISIBLE_DEVICES"] = cvd
            out = subprocess.run(["bash", "-c", ap.GPU_ENV_NVCCLI + show], env=env, capture_output=True,
                                 text=True, check=False).stdout.strip()
            self.assertEqual(out, want + "|compute,utility,graphics", cvd)

    def test_site_gpu_isolation(self):
        self.assertEqual(site_mod.Site(scheduler="local").gpu_isolation(), "nvccli")
        self.assertEqual(site_mod.Site(scheduler="slurm").gpu_isolation(), "nv")
        self.assertEqual(site_mod.Site(scheduler="local", gpu={"isolation": "nv"}).gpu_isolation(), "nv")
        with self.assertRaises(site_mod.SiteError):
            site_mod.Site(gpu={"isolation": "cgroup"}).gpu_isolation()

    def test_gpu_check_foreign_device(self):
        """A seat whose probe could compute on a device it was not given (another seat's MIG half) fails the Run's
        GPU check; its own device only passes; both are recorded (platform/gpu.json, the gpu_probe event)."""
        d = Path(tempfile.mkdtemp(prefix="eo-gpu-check-"))
        self.addCleanup(shutil.rmtree, d, True)
        probe = {"nvidia_smi": {"ok": True}, "devices": [{"name": "G", "driver": "580.1"}], "driver": "580.1",
                 "writable": {}, "torch": [], "usable": ["aaaa"]}
        be = ab.ApptainerBackend(site=site_mod.Site(name="t", scheduler="local"), log=lambda *a: None)
        be.tr = SimpleNamespace(read_json=lambda path: dict(probe))
        events = []
        h = SimpleNamespace(bundle=SimpleNamespace(steps=[{"kind": "seat", "seat": "A", "gpus": 1,
                                                           "gpu_devices": "MIG-aaaa"}]),
                            plan=SimpleNamespace(task=SimpleNamespace(services={"A": "player"}), run_dir=d),
                            rdir="/r", events=SimpleNamespace(add=lambda kind, **kw: events.append((kind, kw))))
        out = be._gpu_check(h)
        self.assertEqual(out["A"]["isolation"], {"mode": "nvccli", "reserved": "MIG-aaaa", "usable": ["aaaa"]})
        self.assertEqual(events[-1][1]["seats"]["A"]["usable"], ["aaaa"])
        probe["usable"] = ["aaaa", "bbbb"]                           # the other half in reach
        with self.assertRaises(ab.BackendError) as e:
            be._gpu_check(h)
        self.assertIn("can use 2 GPU device(s), 1 reserved", str(e.exception))
        self.assertFalse(json.loads((d / "platform" / "gpu.json").read_text())["A"]["ok"])
        h.bundle.steps[0]["gpu_devices"] = ""                        # a local dev run without a reservation:
        be._gpu_check(h)                                             # recorded, not refused


class GpuIsolationReal(unittest.TestCase):
    """GPU isolation on a machine with apptainer, nvidia-container-cli and at least two GPU devices (GPUs or MIG
    instances): a seat container started as the backend starts it, given one device, can compute on that device
    only, whatever it sets CUDA_VISIBLE_DEVICES to (gpu_probe.py's `usable`). EO_TEST_GPU_SIF = an image with
    python3 (e.g. a seat image's SIF); skipped elsewhere."""

    def test_seat_sees_only_its_device(self):
        sif = os.environ.get("EO_TEST_GPU_SIF")
        app = shutil.which(os.environ.get("EO_APPTAINER") or "apptainer")
        if not (sif and Path(sif).is_file() and app and shutil.which("nvidia-smi")):
            self.skipTest("needs EO_TEST_GPU_SIF, apptainer and nvidia-smi")
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
        mig = [x.split("(UUID: ")[1].rstrip(")").strip() for x in listed.splitlines() if "MIG " in x and "UUID" in x]
        whole = [x.split("(UUID: ")[1].rstrip(")").strip() for x in listed.splitlines() if x.startswith("GPU ")]
        devs = mig or whole
        if len(devs) < 2:
            self.skipTest("needs two GPU devices (GPUs or MIG instances)")
        site = site_mod.Site(name="t", scheduler="local", apptainer=app)
        if site.gpu_isolation() == "nvccli" and not shutil.which("nvidia-container-cli"):
            self.skipTest("needs nvidia-container-cli")
        R = Path(tempfile.mkdtemp(prefix="eo-gpuiso-"))
        self.addCleanup(shutil.rmtree, R, True)
        c = ap.Container(name="player", role="seat", seat="A", image="seat", env={}, command=[], workdir="/",
                         volumes=[], networks={}, cpus=1, mem_mb=1024, pids=256, gpus=1)
        for sub in ("ctl/hosts", "logs/player", "env", "work/player"):
            (R / sub).mkdir(parents=True, exist_ok=True)
        (R / "ctl" / "hosts" / "player").write_text("127.0.0.1 localhost\n")
        (R / "env" / "player.env").write_text("")
        shutil.copy2(Path(ap.__file__).parent / "apptainer_node" / "gpu_probe.py", R / "ctl" / "gpu_probe.py")
        argv = ap._apptainer(site, c, [], sif)
        script = "\n".join(["set -u", 'R=$EO_R; NT=$EO_NT', ap.gpu_env(site),
                            " ".join(ap._q(x) for x in argv) + " python3 /eo/ctl/gpu_probe.py"])
        for mine in devs[:2]:
            env = dict(os.environ, EO_R=str(R), EO_NT=str(R), CUDA_VISIBLE_DEVICES=mine)
            p = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=900,
                               check=False)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            r = json.loads(p.stdout.strip().splitlines()[-1])
            self.assertEqual(r["usable"], [mine.split("-", 1)[1]], json.dumps(r.get("tried"))[:2000])
            others = [x for x in devs if x != mine]
            self.assertFalse([x for x in others if x in "\n".join(r["listed"])], r["listed"])


SEAT_COMPOSE = """
services:
  sim:
    image: sha256:aaaa
    command: python3 /srv/core/launch.py
    networks: [default, play]
    environment:
      RO_SEATS: "A"
  player:
    build:
      context: {context}
    command: ["sh", "-c", "sleep infinity"]
    cpus: 6
    mem_limit: 12g
    volumes: [agent_output:/app/output]
    networks: [play, egress]
networks:
  play: {{internal: true}}
  egress: {{}}
volumes:
  agent_output: {{}}
"""


class SeatImage(unittest.TestCase):
    """The seat image's build context and the seat's volumes come from the compose file, whatever its layout (the
    generator writes the context as environment/seat or as the environment directory itself)."""

    def task(self, context: str):
        d = Path(tempfile.mkdtemp(prefix="eo-seat-ctx-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "environment" / "seat").mkdir(parents=True)
        (d / "environment" / "docker-compose.yaml").write_text(SEAT_COMPOSE.format(context=context))
        (d / "task.toml").write_text('[agent]\nuser = "player"\n')
        try:
            import yaml  # noqa: F401,PLC0415
        except ImportError:
            if not shutil.which("docker"):
                self.skipTest("needs PyYAML or docker compose to read a compose file")
        return SimpleNamespace(path=d, services={"A": "player"}, seats=["A"], per_seat={"cpus": 6})

    def test_context_from_the_compose_file(self):
        for context, want in ((".", "environment"), ("./seat", "seat")):
            t = self.task(context)
            ctx, dockerfile = ab._seat_context(t)
            self.assertEqual((ctx, dockerfile), ((t.path / "environment" / ("seat" if want == "seat" else "")).resolve(),
                                                 "Dockerfile"), context)

    def test_no_build_is_an_error(self):
        t = self.task(".")
        (t.path / "environment" / "docker-compose.yaml").write_text(
            SEAT_COMPOSE.format(context=".").replace("    build:\n      context: .\n", "    image: x\n"))
        with self.assertRaises(ab.BackendError):
            ab._seat_context(t)

    def test_the_seats_output_volume_is_the_backends(self):
        t = self.task(".")
        ent = entries.resolve("oracle")
        plan = SimpleNamespace(world_env={}, seat_env={"A": entries.seat_env(ent, "A")}, entries={"A": ent},
                               reservation={}, run_dir=Path("/tmp/x/run-1"), run_id="X/run-1", options={})
        b = ap.build(t, plan, sifs={"world": "/w.sif", "seat": "/s.sif", "seat:A": "/s.sif"},
                     entry_kinds={"A": "oracle"}, egress={}, site=site_mod.Site(scheduler="slurm", workdir="/shared"))
        seat = b.files["steps/seat_A.sh"]
        self.assertNotIn("agent_output", seat)              # not bound over the backend's writable /app
        self.assertIn('"$R/seats/A/fs/app:/app"', seat)


class Relays(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="eo-relay-")
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        shutil.rmtree(self.d, ignore_errors=True)

    def relay(self, *specs):
        p = subprocess.Popen([sys.executable, str(NODE / "relay.py"), *specs], stderr=subprocess.DEVNULL)
        self.procs.append(p)
        return p

    @staticmethod
    def peer_server():
        """A TCP server on 127.0.0.1 answering each connection with the caller's address."""
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(8)

        def loop():
            while True:
                c, addr = srv.accept()
                c.sendall(addr[0].encode())
                c.close()
        threading.Thread(target=loop, daemon=True).start()
        return srv.getsockname()[1]

    def test_unix_to_tcp_with_source_address(self):
        port = self.peer_server()
        sock = os.path.join(self.d, "w.sock")
        self.relay(f"unix:{sock}=tcp:127.0.0.1:{port}@127.0.0.12")
        self.assertTrue(wait_for(lambda: os.path.exists(sock)))
        self.assertEqual(stat.S_IMODE(os.stat(sock).st_mode), 0o600)
        s = socket.socket(socket.AF_UNIX)
        s.connect(sock)
        self.assertEqual(s.recv(64), b"127.0.0.12")              # the world sees the caller's own address
        s.close()
        # the caller's side: TCP on its loopback -> the unix socket
        free = socket.socket()
        free.bind(("127.0.0.1", 0))
        lport = free.getsockname()[1]
        free.close()
        self.relay(f"tcp:127.0.0.1:{lport}=unix:{sock}")
        got = wait_for(lambda: _try_recv(lport))
        self.assertEqual(got, b"127.0.0.12")

    def test_connect_proxy_allowlist(self):
        port = self.peer_server()
        sock = os.path.join(self.d, "eg.sock")
        self.relay(f"connect:{sock}=127.0.0.1:{port}")
        self.assertTrue(wait_for(lambda: os.path.exists(sock)))
        for target, want in ((f"127.0.0.1:{port}", b"200"), ("example.com:443", b"403")):
            s = socket.socket(socket.AF_UNIX)
            s.connect(sock)
            s.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
            head = s.recv(200)
            self.assertIn(want, head.split(b"\r\n")[0], target)
            s.close()


def _try_recv(port):
    try:
        s = socket.create_connection(("127.0.0.1", port), 1)
        data = s.recv(64)
        s.close()
        return data or None
    except OSError:
        return None


class ExecChannel(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="eo-exec-"))
        self.sock = str(self.d / "exec.sock")
        self.p = subprocess.Popen([sys.executable, str(NODE / "exec_agent.py"), self.sock], stderr=subprocess.DEVNULL,
                                  cwd=self.d)
        self.assertTrue(wait_for(lambda: os.path.exists(self.sock)))
        self.env = ExecChannelEnvironment("unix:" + self.sock, "seat_a", default_user="player")

    def tearDown(self):
        self.p.kill()
        self.p.wait()
        shutil.rmtree(self.d, ignore_errors=True)

    def run_(self, coro):
        return asyncio.run(coro)

    def test_exec(self):
        r = self.run_(self.env.exec("echo out; echo err >&2; echo $FOO; pwd; exit 3", cwd=str(self.d),
                                    env={"FOO": "bar"}, user="root"))
        self.assertEqual(r.return_code, 3)
        self.assertEqual(r.stdout.split(), ["out", "err", "bar", str(self.d)])
        with self.env.scoped_exec_env({"BAZ": "1"}):
            self.assertEqual(self.run_(self.env.exec("echo $BAZ")).stdout.strip(), "1")
        t = time.time()                                    # a background child keeps the pipe: no wait for it
        r = self.run_(self.env.exec("sleep 30 & echo started"))
        self.assertLess(time.time() - t, 10)
        self.assertEqual(r.stdout.strip(), "started")
        with self.assertRaises(RuntimeError):
            self.run_(self.env.exec("sleep 10", timeout_sec=1))

    def test_files(self):
        src = self.d / "src"
        (src / "sub").mkdir(parents=True)
        (src / "a.txt").write_text("A")
        (src / "sub" / "b.txt").write_text("B")
        dst = self.d / "in"
        self.run_(self.env.upload_dir(src, str(dst)))
        self.assertEqual((dst / "sub" / "b.txt").read_text(), "B")
        self.run_(self.env.upload_file(src / "a.txt", str(dst / "c.txt")))
        self.assertEqual((dst / "c.txt").read_text(), "A")
        self.assertTrue(self.run_(self.env.is_dir(str(dst))))
        self.assertTrue(self.run_(self.env.is_file(str(dst / "c.txt"))))
        out = self.d / "out"
        self.run_(self.env.download_dir(str(dst), out))
        self.assertEqual((out / "sub" / "b.txt").read_text(), "B")
        self.run_(self.env.download_file(str(dst / "a.txt"), out / "x.txt"))
        self.assertEqual((out / "x.txt").read_text(), "A")


class SeatLoginModes(unittest.TestCase):
    """A subscription login placed in the seat (native_think.install_login over the exec channel, a real exec agent
    as the seat) is owner-only inside the seat for every credential class (each vendor's login files,
    players/credentials.py) under the host umasks 022 and 077, and stays so from its creation (the private upload);
    an ordinary upload stays readable by all; a failing restrict step refuses the seat."""

    def agent(self, umask: int):
        d = Path(tempfile.mkdtemp(prefix="eo-login-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "home").mkdir()
        sock = str(d / "exec.sock")
        p = subprocess.Popen([sys.executable, str(NODE / "exec_agent.py"), sock], stderr=subprocess.DEVNULL, cwd=d,
                             env={**os.environ, "HOME": str(d / "home")}, preexec_fn=lambda: os.umask(umask))
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertTrue(wait_for(lambda: os.path.exists(sock)))
        return d, ExecChannelEnvironment("unix:" + sock, "seat_a")

    def seat(self, files, login):
        from players.harnesses import native_think
        a = object.__new__(native_think.SeatThink)
        a._auth_mode, a._login_dir, a._login_files = "subscription", str(login), list(files)

        async def as_agent(environment, command, **kw):
            return await environment.exec(command=command)
        a.exec_as_agent = as_agent
        return a

    def test_each_credential_class_is_owner_only_in_the_seat(self):
        from players import credentials
        classes = {v: spec["subscription"]["files"] for v, spec in credentials.VENDORS.items()
                   if spec.get("subscription", {}).get("at") == "seat"}
        self.assertGreaterEqual(len(classes), 2, classes)
        for umask in (0o022, 0o077):
            for vendor, files in classes.items():
                with self.subTest(umask=oct(umask), vendor=vendor):
                    d, env = self.agent(umask)
                    login = d / "login"
                    for f in files:
                        (login / f).parent.mkdir(parents=True, exist_ok=True)
                        (login / f).write_text("fake-login-for-test")
                        os.chmod(login / f, 0o644)            # a carelessly readable login on the host
                    real, open_seen = env.exec, []

                    async def exec_(command, **kw):          # before each seat command: no login file anywhere
                        for x in (d / "home").rglob("*"):    # in the seat may be readable by others (the old path
                            if x.is_file() and stat.S_IMODE(x.stat().st_mode) & 0o077:   # uploaded 0644, then
                                open_seen.append((x.name, oct(x.stat().st_mode)))       # chmod'ed it)
                        return await real(command, **kw)
                    env.exec = exec_
                    done = asyncio.run(self.seat(files, login).install_login(env))
                    env.exec = real
                    self.assertEqual(open_seen, [], vendor)
                    self.assertEqual(len(done), len(files))
                    for f in files:
                        st = os.stat(d / "home" / f)
                        self.assertEqual(stat.S_IMODE(st.st_mode) & 0o077, 0, (vendor, f, oct(st.st_mode)))
                        self.assertEqual((d / "home" / f).read_text(), "fake-login-for-test")
                    self.assertFalse(any(".eo-login-" in x.name or ".eo-put-" in x.name
                                         for x in (d / "home").rglob("*")))   # no staging left behind
                    src = d / "plain.txt"                    # an ordinary upload: readable by the seat's user
                    src.write_text("x")
                    os.chmod(src, 0o600)
                    asyncio.run(env.upload_file(src, str(d / "home" / "plain.txt")))
                    self.assertEqual(stat.S_IMODE(os.stat(d / "home" / "plain.txt").st_mode) & 0o044, 0o044)

    def _login(self, d, rel=".kimi-code/credentials", text="fake-login-for-test"):
        login = d / "login"
        (login / rel).parent.mkdir(parents=True, exist_ok=True)
        (login / rel).write_text(text)
        return login

    def _failing(self, env, word, shell_fn):
        real = env.exec

        async def exec_(command, **kw):
            return await real((shell_fn + command) if word in command else command, **kw)
        env.exec = exec_

    def test_a_failed_move_keeps_the_old_login(self):
        """The new login cannot be moved into place: the seat keeps its old login (it used to be removed first)."""
        d, env = self.agent(0o022)
        old = d / "home" / ".kimi-code" / "credentials"
        old.parent.mkdir(parents=True)
        old.write_text("old-login")
        os.chmod(old, 0o600)
        self._failing(env, "chmod -R go-rwx", "mv() { return 1; }; ")
        with self.assertRaisesRegex(RuntimeError, "restrict and place"):
            asyncio.run(self.seat([".kimi-code/credentials"], self._login(d)).install_login(env))
        self.assertEqual(old.read_text(), "old-login")

    def test_an_error_of_the_mode_check_fails(self):
        """`find` itself failing is no "nothing open": the seat is refused."""
        d, env = self.agent(0o022)
        self._failing(env, "-perm /077", "find() { return 2; }; ")
        with self.assertRaisesRegex(RuntimeError, "owner-only mode on"):
            asyncio.run(self.seat([".kimi-code/credentials"], self._login(d)).install_login(env))

    def test_a_255_byte_name_uploads(self):
        """A legal 255-byte file name goes through the exec agent (its temporary name is short), as a login and as
        an ordinary upload."""
        d, env = self.agent(0o022)
        name = "c" * 255
        login = self._login(d, rel=f".kimi-code/{name}")
        done = asyncio.run(self.seat([f".kimi-code/{name}"], login).install_login(env))
        self.assertEqual(len(done), 1)
        self.assertEqual((d / "home" / ".kimi-code" / name).read_text(), "fake-login-for-test")
        asyncio.run(env.upload_file(login / ".kimi-code" / name, str(d / "home" / name)))
        self.assertTrue((d / "home" / name).is_file())

    def test_private_upload_is_never_wider(self):
        """The exec agent creates every file owner-only first: a private upload is 0600 at every moment (watched by
        a thread polling the target directory during the upload)."""
        d, env = self.agent(0o022)
        src = d / "big"
        src.write_bytes(b"x" * (8 << 20))
        seen, stop = set(), threading.Event()

        def watch():
            while not stop.is_set():
                for x in (d / "home").glob("*"):
                    try:
                        seen.add(stat.S_IMODE(os.stat(x).st_mode))
                    except OSError:
                        pass
        t = threading.Thread(target=watch)
        t.start()
        try:
            asyncio.run(env.upload_file(src, str(d / "home" / "big"), private=True))
        finally:
            stop.set()
            t.join()
        self.assertTrue(seen)
        self.assertEqual({m & 0o077 for m in seen}, {0}, sorted(map(oct, seen)))

    def test_a_failed_restrict_step_refuses_the_seat(self):
        d, env = self.agent(0o022)
        login = d / "login"
        (login / ".kimi-code").mkdir(parents=True)
        (login / ".kimi-code" / "credentials").write_text("fake-login-for-test")
        real = env.exec

        async def exec_(command, **kw):
            if "chmod -R go-rwx" in command:
                return await real("exit 1", **kw)
            return await real(command, **kw)
        env.exec = exec_
        with self.assertRaises(RuntimeError) as e:
            asyncio.run(self.seat([".kimi-code/credentials"], login).install_login(env))
        self.assertIn("restrict and place", str(e.exception))
        self.assertFalse((d / "home" / ".kimi-code" / "credentials").exists())


class NodeCredentials(unittest.TestCase):
    """jobctl.node_credentials on the node: a `remote:` file whose mode cannot be read (stat fails) is refused and
    never read; an owner-only one is read; an open one is refused."""

    def test_a_failed_stat_refuses(self):
        import importlib.util  # noqa: PLC0415
        d = Path(tempfile.mkdtemp(prefix="eo-nodecred-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "ctl").mkdir()
        shutil.copy(NODE / "relay.py", d / "ctl" / "relay.py")
        (d / "status").mkdir()
        (d / "job.json").write_text(json.dumps({"slug": "t", "node_tmp": str(d / "nt")}))
        (d / "nt" / "eo-t").mkdir(parents=True)
        cred = d / "c.env"
        cred.write_text("TOKEN=fake-for-test\n")
        os.chmod(cred, 0o600)
        (d / "credentials.json").write_text(json.dumps([{"seat": "A", "var": "V", "file": str(cred), "from": "TOKEN",
                                                         "to": "RO_SEAT_ENV_V_A"}]))
        spec = importlib.util.spec_from_file_location("jobctl_under_test", NODE / "jobctl.py")
        jc = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, "argv", ["jobctl.py", str(d)]):
            spec.loader.exec_module(jc)
        env = d / "nt" / "eo-t" / "world.env"
        real_stat = os.stat

        def stat(p, *a, **k):
            if str(p) == str(cred):
                raise PermissionError(13, "Permission denied")
            return real_stat(p, *a, **k)
        with mock.patch.object(jc.os, "stat", stat):
            jc.node_credentials()
        evs = [json.loads(x) for x in (d / "status" / "events.jsonl").read_text().splitlines()]
        self.assertEqual((evs[-1]["found"], "could not be read" in evs[-1].get("refused", "")), (False, True), evs)
        self.assertNotIn("fake-for-test", env.read_text() if env.exists() else "")
        jc.node_credentials()                                    # readable, owner-only: read
        self.assertIn("RO_SEAT_ENV_V_A='fake-for-test'", env.read_text())
        os.chmod(cred, 0o640)
        env.unlink()
        jc.node_credentials()
        self.assertIn("mode 640", json.loads((d / "status" / "events.jsonl").read_text().splitlines()[-1])["refused"])


FAKE_SRUN = r"""#!/bin/bash
# a stand-in for srun: record the options, run the step's command (the words after the options)
echo "$@" >> "$FAKE_LOG"
while [ $# -gt 0 ]; do
  case "$1" in
    -c|-J|-N|-n) shift 2;;
    --*|-N1|-n1) shift;;
    *) break;;
  esac
done
exec "$@"
"""


class Controller(unittest.TestCase):
    """jobctl.py with stand-in steps (shell scripts, no containers)."""

    def setup_run(self, scheduler: str, srun_mem: bool = True, cpuset: str = "", gpu: bool = False,
                  world_loop: str = 'exec sleep 300\n', seat_body: str = 'exec sleep 300\n',
                  local_limits: str = "none", slug: str = "t", sif_verify=None):
        self.d = Path(tempfile.mkdtemp(prefix="eo-jobctl-"))
        r = self.d / "R"
        (r / "ctl").mkdir(parents=True)
        for f in NODE.iterdir():
            if f.suffix in (".py", ".sh"):
                shutil.copy2(f, r / "ctl" / f.name)
        (r / "steps").mkdir()
        (r / "logs" / "seat").mkdir(parents=True)
        (r / "world_data").mkdir()
        py = sys.executable
        (r / "steps" / "world.sh").write_text(
            f'#!/bin/bash\n{py} "$EO_R/ctl/stepinfo.py" > "$EO_R/status/res_world.json"\n'
            'touch "$EO_NT/k/w.sock"\necho \'{"phase": "running"}\' > "$EO_R/world_data/final.json"\n' + world_loop)
        (r / "steps" / "seat_A.sh").write_text(
            f'#!/bin/bash\n{py} "$EO_R/ctl/stepinfo.py" > "$EO_R/status/res_seat_A.json"\n'
            'touch "$EO_R/logs/seat/ready"\n' + seat_body)
        (r / "world.env").write_text("SECRET='1'\n")
        job = {"schema": "eo-apptainer-job/1", "slug": slug, "scheduler": scheduler, "local_limits": local_limits,
               "node_tmp": str(self.d / "nt"), "apptainer": "true", "nt_dirs": ["k", "eg"], "egress": [],
               "prepare": ["echo prepared > $EO_R/prepared.txt"], "srun_mem": srun_mem, "cpu_bind": "cores",
               "steps": [{"name": "world", "kind": "world", "seat": None, "members": ["sim"], "cpus": 2,
                          "mem_mb": 1024, "pids": 64, "cpuset": cpuset, "script": "steps/world.sh", "needs": []},
                         {"name": "seat_A", "kind": "seat", "seat": "A", "members": ["seat_a"], "cpus": 2,
                          "mem_mb": 2048, "pids": 64, "cpuset": cpuset, "script": "steps/seat_A.sh",
                          "needs": ["k/w.sock"]}],
               "harness": {"A": {"kind": "builtin", "exit_file": "seats/A/harness_exit.code"}},
               "seat_ready": {"A": "logs/seat/ready"}, "world_final": "world_data/final.json",
               "world_step": "world", "srun_extra": [], "ready_timeout_s": 30, "job_gpus": 1 if gpu else 0}
        if gpu:
            job["steps"][1].update(gpus=1, gres="gpu:1", gpu_devices="0")
        if sif_verify is not None:
            job["sif_verify"] = sif_verify
        (r / "job.json").write_text(json.dumps(job))
        bin_ = self.d / "bin"
        bin_.mkdir()
        for name, text in (("srun", FAKE_SRUN), ("squeue", "#!/bin/bash\nexit 0\n"),
                           ("scancel", "#!/bin/bash\necho \"$@\" >> \"$FAKE_LOG\"\n")):
            (bin_ / name).write_text(text)
            (bin_ / name).chmod(0o755)
        env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", FAKE_LOG=str(self.d / "srun.log"),
                   SLURM_JOB_ID="4242" if scheduler == "slurm" else "")
        self.r = r
        self.p = subprocess.Popen([sys.executable, str(r / "ctl" / "jobctl.py"), str(r)], env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def tearDown(self):
        if self.p.poll() is None:
            os.killpg(self.p.pid, 9)
        self.p.wait()
        subprocess.run([sys.executable, str(NODE / "reap.py"), str(self.r)], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=120)       # a failed test's steps (reap.py's own case)
        shutil.rmtree(self.d, ignore_errors=True)

    def summary(self):
        try:
            return json.loads((self.r / "status" / "summary.json").read_text())
        except (OSError, ValueError):
            return {}

    def events(self):
        p = self.r / "status" / "events.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []

    def cmd(self, c):
        (self.r / "ctlq" / f"{time.time():.6f}").write_text(c + "\n")

    def test_slurm_steps_commands_and_end(self):
        self.setup_run("slurm")
        self.assertTrue(wait_for(lambda: self.summary().get("seats_ready", {}).get("A")))
        self.assertFalse((self.r / "world.env").exists())               # moved to the node, deleted here
        node = json.loads((self.r / "status" / "node.json").read_text())
        self.assertIsInstance(node["load_1m"], float)                   # the node's load at the start (admission)
        self.assertTrue((self.d / "nt" / "eo-t" / "world.env").is_file())
        self.assertEqual((self.r / "prepared.txt").read_text().strip(), "prepared")
        log = (self.d / "srun.log").read_text()
        self.assertIn("--exact -N1 -n1 -c 2 -J eo-world --kill-on-bad-exit=0 --mem=1024M --cpu-bind=cores", log)
        self.assertIn("-c 2 -J eo-seat_A", log)
        self.cmd("kill_world")
        self.assertTrue(wait_for(lambda: any(e["ev"] == "step_exit" and e["step"] == "world" for e in self.events())))
        self.cmd("reclaim")
        self.assertTrue(wait_for(lambda: any(e["ev"] == "seat_reclaimed" for e in self.events())))
        self.cmd("stop")
        self.assertTrue(wait_for(lambda: (self.r / "status" / "done.json").is_file(), 60))
        self.assertFalse((self.d / "nt" / "eo-t").exists())              # the node's scratch removed
        self.assertTrue(wait_for(lambda: self.p.poll() is not None, 30))

    def test_slurm_gpu_step(self):
        self.setup_run("slurm", gpu=True)
        self.assertTrue(wait_for(lambda: self.summary().get("seats_ready", {}).get("A")))
        log = (self.d / "srun.log").read_text()
        self.assertIn("-J eo-world --kill-on-bad-exit=0 --mem=1024M --cpu-bind=cores --gres=none", log)
        self.assertIn("-J eo-seat_A --kill-on-bad-exit=0 --mem=2048M --cpu-bind=cores --gres=gpu:1", log)
        self.cmd("stop")
        self.assertTrue(wait_for(lambda: (self.r / "status" / "done.json").is_file(), 60))

    def test_slurm_without_memory(self):
        self.setup_run("slurm", srun_mem=False)
        self.assertTrue(wait_for(lambda: self.summary().get("seats_ready", {}).get("A")))
        self.assertNotIn("--mem", (self.d / "srun.log").read_text())
        self.cmd("stop")
        self.assertTrue(wait_for(lambda: (self.r / "status" / "done.json").is_file(), 60))

    def test_local_pins_cpus(self):
        self.setup_run("local", cpuset="0")
        self.assertTrue(wait_for(lambda: self.summary().get("seats_ready", {}).get("A")))
        res = json.loads((self.r / "status" / "res_seat_A.json").read_text())
        self.assertEqual(res["cpus_allowed"], "0")
        self.assertFalse((self.d / "srun.log").exists())                 # no srun locally
        self.cmd("stop")
        self.assertTrue(wait_for(lambda: (self.r / "status" / "done.json").is_file(), 60))

    # a seat step whose script starts a member in the background that ignores SIGTERM (as a seat's practice
    # container did, MIGLOAD 11-05), then execs its own process: stopping the step must end the member too
    BG_IGNORING_TERM = ('( trap "" TERM; exec sleep 300 ) &\necho $! > "$EO_R/bg.pid"\n'
                        'exec sleep 300\n')

    def _bg_pid(self):
        self.assertTrue(wait_for(lambda: (self.r / "bg.pid").is_file() and (self.r / "bg.pid").read_text().strip()))
        return int((self.r / "bg.pid").read_text())

    def _check_background_member_ends(self, local_limits, slug):
        self.setup_run("local", seat_body=self.BG_IGNORING_TERM, local_limits=local_limits, slug=slug)
        self.assertTrue(wait_for(lambda: self.summary().get("seats_ready", {}).get("A")))
        bg = self._bg_pid()
        try:
            self.assertTrue(pid_alive(bg))
            self.cmd("reclaim")                       # the seats stopped: the step's own process and its member
            self.assertTrue(wait_for(lambda: any(e["ev"] == "seat_reclaimed" for e in self.events()), 90))
            self.assertTrue(wait_for(lambda: not pid_alive(bg), 30))
            ev = [e for e in self.events() if e["ev"] in ("step_lingering", "step_reaped")]
            self.assertEqual([e["ev"] for e in ev], ["step_lingering", "step_reaped"])
            self.assertEqual(ev[1]["step"], "seat_A")
            self.assertFalse(ev[1]["left"])
            self.cmd("stop")
            self.assertTrue(wait_for(lambda: (self.r / "status" / "done.json").is_file(), 90))
            self.assertFalse(self.summary()["steps"]["seat_A"]["lingering"])
            if local_limits == "systemd":
                rc = subprocess.run(["systemctl", "--user", "is-active", f"eo-{slug}-seat_A.scope"],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
                self.assertNotEqual(rc.stdout.strip(), "active")
        finally:
            if pid_alive(bg):
                os.kill(bg, 9)

    def test_local_stop_ends_background_members(self):
        self._check_background_member_ends("none", "t")

    @unittest.skipUnless(user_scopes(), "no systemd user scopes on this machine")
    def test_local_systemd_scope_ends_with_the_step(self):
        self._check_background_member_ends("systemd", f"t{os.getpid()}")

    def test_bad_sif_fails_the_job_before_any_step(self):
        d = Path(tempfile.mkdtemp(prefix="eo-sifv-"))
        f = d / "w.sif"
        f.write_bytes(b"world")
        self.setup_run("local", sif_verify=[{"sif": str(f), "sha256": "sha256:" + "0" * 64}])
        self.p.wait(timeout=60)
        ev = self.events()
        self.assertTrue(any(e.get("ev") == "job_failed" and e.get("why") == "sif_verify" for e in ev))
        self.assertFalse(any(e.get("ev") == "step_start" for e in ev))
        self.assertFalse(json.loads((self.r / "status" / "sif_verify.json").read_text())["ok"])
        shutil.rmtree(d, ignore_errors=True)

    def test_good_sif_lets_the_match_start(self):
        import hashlib  # noqa: PLC0415
        d = Path(tempfile.mkdtemp(prefix="eo-sifv-"))
        f = d / "w.sif"
        f.write_bytes(b"world")
        self.setup_run("local", sif_verify=[{"sif": str(f), "sha256": "sha256:" + hashlib.sha256(b"world").hexdigest()}])
        self.assertIsNotNone(wait_for(lambda: (self.r / "status" / "sif_verify.json").is_file() or None))
        self.assertIsNotNone(wait_for(lambda: any(e.get("ev") == "sif_verify" and e.get("ok") for e in self.events())
                                      or None))
        self.assertIsNotNone(wait_for(lambda: (self.r / "prepared.txt").is_file() or None))
        shutil.rmtree(d, ignore_errors=True)


class JobSideImages(unittest.TestCase):
    """[site] build = job and verify = job: nothing heavy on the submit side (no apptainer build, no sha256sum there);
    the build runs as a short job (here: the local scheduler, a stand-in apptainer), the node checks the SIFs."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="eo-sifjob-"))
        app = self.d / "fake-apptainer"
        app.write_text('#!/bin/bash\nif [ "$1" = --version ]; then echo "apptainer version 9.9"; exit 0; fi\n'
                       '# build --force OUT docker-archive://TAR\ncp "${4#docker-archive://}" "$3"\n')
        app.chmod(0o755)
        self.site = site_mod.Site(name="t", scheduler="local", workdir=str(self.d / "w"), build="job",
                                  verify="job", apptainer=str(app), python=sys.executable)
        self.cmds = []
        self.tr = site_mod.Transport(self.site, lambda *a: None)
        real_run = self.tr.run

        def run(cmd, *a, **k):
            self.cmds.append(cmd)
            return real_run(cmd, *a, **k)
        self.tr.run = run

        def pipe_in(producer, remote_cmd, timeout=3600, login=False):   # docker save -> the archive on the site
            self.cmds.append(" ".join(producer) + " | " + remote_cmd)
            subprocess.run(["bash", "-c", remote_cmd], input=b"ARCHIVE OF " + producer[-1].encode(), check=True)
        self.tr.pipe_in = pipe_in
        self.patches = [mock.patch.object(img_mod, "BUILD_JOB_POLL_S", 0.2),
                        mock.patch.object(img_mod.dk, "image_identity",
                                          lambda ref: {"id": "sha256:" + "ab" * 32, "ref": ref, "repo_digests": []})]
        for x in self.patches:
            x.start()

    def tearDown(self):
        for x in self.patches:
            x.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def test_build_job_then_deferred_verify(self):
        store = img_mod.SifStore(self.tr, lambda *a: None, site_mod.Scheduler(self.site, self.tr))
        got = store.ensure("example/image:1")
        sif = Path(got["sif"])
        self.assertTrue(sif.is_file())
        rec = json.loads(Path(str(sif) + ".json").read_text())
        import hashlib  # noqa: PLC0415
        self.assertEqual(rec["sif_sha256"], "sha256:" + hashlib.sha256(sif.read_bytes()).hexdigest())
        self.assertEqual((rec["docker_id"], rec["ref"], rec["size"]), ("sha256:" + "ab" * 32, "example/image:1",
                                                                       sif.stat().st_size))
        self.assertIn("built in a job", rec["apptainer"])
        self.assertEqual(got["sif_sha256"], rec["sif_sha256"])
        self.assertEqual(store.expected, {str(sif): rec["sif_sha256"]})
        self.assertFalse(list(sif.parent.glob(".*.tar*")))                 # archive, script and output removed
        joined = "\n".join(self.cmds)
        self.assertNotIn("sha256sum", joined)                               # nothing hashed on the submit side
        self.assertNotIn(" build --force", joined)                          # nor built there
        store2 = img_mod.SifStore(self.tr, lambda *a: None)
        self.assertTrue(store2.verify("sha256:" + "ab" * 32)["deferred"])   # a later run: existence + provenance

    def test_build_job_failure_is_reported(self):
        Path(self.site.apptainer).write_text("#!/bin/bash\nexit 1\n")
        store = img_mod.SifStore(self.tr, lambda *a: None, site_mod.Scheduler(self.site, self.tr))
        with self.assertRaises(site_mod.SiteError) as e:
            store.ensure("example/image:1")
        self.assertIn("apptainer build failed", str(e.exception))

    def test_site_file_values(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s.toml"
            f.write_text('[site]\nworkdir = "/x"\nbuild = "job"\nverify = "job"\n')
            s = site_mod.Site.load(str(f))
            self.assertEqual((s.build, s.verify), ("job", "job"))
            f.write_text('[site]\nworkdir = "/x"\nverify = "node"\n')
            with self.assertRaises(site_mod.SiteError):
                site_mod.Site.load(str(f))

    def test_node_check(self):
        sys.path.insert(0, str(NODE))
        import sif_check  # noqa: PLC0415
        f = self.d / "a.sif"
        f.write_bytes(b"x" * 3000)
        good = sif_check.sha256_of(str(f))
        self.assertTrue(sif_check.check([{"sif": str(f), "sha256": good}])["ok"])
        self.assertFalse(sif_check.check([{"sif": str(f), "sha256": "sha256:" + "0" * 64}])["ok"])
        self.assertFalse(sif_check.check([{"sif": str(self.d / "missing.sif"), "sha256": good}])["ok"])
        self.assertFalse(sif_check.check([{"sif": str(f), "sha256": None}])["ok"])


class Reaper(unittest.TestCase):
    """apptainer_node/reap.py: the backstop for a controller that never reached its end (SIGKILL)."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="eo-reap-"))
        self.r = self.d / "R"
        (self.r / "status").mkdir(parents=True)
        (self.r / "job.json").write_text(json.dumps({"slug": "rp", "local_limits": "none",
                                                     "steps": [{"name": "seat_A"}, {"name": "seat_B"}]}))
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                os.killpg(p.pid, 9)
            p.wait()
        shutil.rmtree(self.d, ignore_errors=True)

    def group(self, env_r):
        """A step's process group as jobctl starts it (its own session) with a member that ignores SIGTERM."""
        p = subprocess.Popen(["bash", "-c", 'trap "" TERM; sleep 300 & wait'], start_new_session=True,
                             env=dict(os.environ, EO_R=env_r), stdout=subprocess.DEVNULL)
        self.procs.append(p)
        return p

    def test_reaps_its_own_groups_only(self):
        mine = self.group(str(self.r))
        other = self.group(str(self.d / "someone-else"))
        with (self.r / "status" / "events.jsonl").open("w") as f:
            f.write(json.dumps({"ev": "step_start", "step": "seat_A", "pid": mine.pid}) + "\n")
            f.write(json.dumps({"ev": "step_start", "step": "seat_B", "pid": other.pid}) + "\n")
        time.sleep(0.3)
        out = subprocess.run([sys.executable, str(NODE / "reap.py"), str(self.r)], stdout=subprocess.PIPE,
                             universal_newlines=True, timeout=120)
        res = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(res, {"reaped": ["seat_A"], "left": []})
        self.assertTrue(wait_for(lambda: mine.poll() is not None, 10))
        self.assertIsNone(other.poll())              # not this run's: untouched

    @unittest.skipUnless(user_scopes(), "no systemd user scopes on this machine")
    def test_reaps_a_scope_left_by_a_killed_controller(self):
        slug = f"rp{os.getpid()}"
        (self.r / "job.json").write_text(json.dumps({"slug": slug, "local_limits": "systemd",
                                                     "steps": [{"name": "seat_A"}]}))
        p = subprocess.Popen(["systemd-run", "--user", "--scope", "--quiet", "--collect", "--unit",
                              f"eo-{slug}-seat_A", "--", "bash", "-c", 'trap "" TERM; sleep 300 & wait'],
                             start_new_session=True, stdout=subprocess.DEVNULL)
        self.procs.append(p)
        active = lambda: subprocess.run(["systemctl", "--user", "is-active", f"eo-{slug}-seat_A.scope"],  # noqa: E731
                                        stdout=subprocess.PIPE, universal_newlines=True).stdout.strip() == "active"
        self.assertTrue(wait_for(active, 10))
        (self.r / "status" / "events.jsonl").write_text("")             # no pid recorded: the scope alone
        out = subprocess.run([sys.executable, str(NODE / "reap.py"), str(self.r)], stdout=subprocess.PIPE,
                             universal_newlines=True, timeout=120)
        self.assertEqual(json.loads(out.stdout.strip().splitlines()[-1]), {"reaped": ["seat_A"], "left": []})
        self.assertFalse(active())

    def test_release_runs_it_on_the_node(self):
        """ApptainerBackend._reap: the local scheduler runs reap.py in the run's directory; what it reaped is an
        event, what it could not end stays a leftover; Slurm never runs it."""
        be = ab.ApptainerBackend(site=site_mod.Site(name="t", scheduler="local", workdir=str(self.d / "site")),
                                 log=lambda *_: None)
        h = SimpleNamespace(rdir=str(self.r), events=base.EventLog(self.d / "events.jsonl"))
        seen = []

        def text(cmd, **kw):
            seen.append(cmd)
            return 'noise\n{"left": ["seat_B"], "reaped": ["seat_A"]}\n'
        with mock.patch.object(be.tr, "text", text):
            self.assertEqual(be._reap(h, ["job 7", "world"]), ["job 7", "seat_B"])
        self.assertIn("ctl/reap.py", seen[0])
        self.assertEqual([r["steps"] for r in h.events.rows if r["ev"] == "steps_reaped"], [["seat_A"]])
        be = ab.ApptainerBackend(site=site_mod.Site(name="t", scheduler="slurm", workdir=str(self.d / "site")),
                                 log=lambda *_: None)
        with mock.patch.object(be.tr, "text", text):
            self.assertEqual(be._reap(h, ["world"]), ["world"])
        self.assertEqual(len(seen), 1)


# a world that runs: its Host rewrites final.json five times a second (elapsed_s and the step count grow)
BEATING_WORLD = r"""i=0
while [ $i -lt 600 ]; do
  i=$((i+1))
  printf '{"phase": "running", "elapsed_s": %s, "steps": %s, "t0": {"epoch": 1.0, "arrivals": {"A": 1}}}' "$i" "$i" \
    > "$EO_R/world_data/final.tmp" && mv -f "$EO_R/world_data/final.tmp" "$EO_R/world_data/final.json"
  sleep 0.2
done
"""

# a stand-in for ssh: while $FAKE_SSH_DOWN exists it fails like an sshd that resets new connections; otherwise it runs
# the command here (`-O exit`, closing a master connection, does nothing)
FAKE_SSH = r"""#!/bin/bash
for a in "$@"; do [ "$a" = "-O" ] && exit 0; done
if [ -e "$FAKE_SSH_DOWN" ]; then
  echo "kex_exchange_identification: Connection reset by peer" >&2; exit 255
fi
while [ $# -gt 0 ]; do
  case "$1" in -o) shift 2;; --) shift; break;; *) shift;; esac
done
exec bash -c "$1"
"""


class RemoteLink(unittest.TestCase):
    """The submit side reached over ssh loses its link to the match (the login node's sshd resets connections) while
    the world runs on: the job controller judges the Host's beat on the node (summary heartbeat), the backend's
    live_metrics raises TransportFault and records the outage, the monitor never takes it for a stalled world; a world
    that does stall while the link is down is still caught, from the node's own record, once the link is back."""

    def setUp(self):
        from unittest import mock
        from framework.run import monitor
        self.setup_run("local", world_loop=BEATING_WORLD)
        b = self.d / "bin"
        (b / "ssh").write_text(FAKE_SSH)
        (b / "ssh").chmod(0o755)
        self.down = self.d / "ssh_down"
        self.patches = [mock.patch.dict(os.environ, {"PATH": f"{b}:{os.environ['PATH']}",
                                                     "FAKE_SSH_DOWN": str(self.down)}),
                        mock.patch.object(site_mod, "time", SimpleNamespace(time=time.time, sleep=lambda s: None)),
                        #                                       (Transport's retry back-off: none here)
                        mock.patch.object(monitor, "LINK_BACKOFF_MAX_S", 0.2),
                        mock.patch.object(monitor, "FORCE_END_S", 0.5)]
        for x in self.patches:
            x.start()
        self.be = ab.ApptainerBackend(site=site_mod.Site(name="t", scheduler="local", ssh="submit-host",
                                                         workdir=str(self.d)), log=lambda *a: None)
        self.h = ab.ApptainerHandle(SimpleNamespace(entries={}), base.EventLog(self.d / "events.jsonl"),
                                    str(self.r))
        self.assertTrue(wait_for(lambda: ((self.summary().get("heartbeat") or {}).get("host_s") is not None)))

    setup_run, summary, events, cmd = Controller.setup_run, Controller.summary, Controller.events, Controller.cmd

    def tearDown(self):
        for x in reversed(self.patches):
            x.stop()
        self.cmd("stop")                          # the controller stops its steps (each in its own session)
        wait_for(lambda: (self.r / "status" / "done.json").is_file(), 60)
        Controller.tearDown(self)

    def monitor(self, limit):
        from framework.run import monitor
        return monitor.Monitor(self.be, self.h, {"protocol": "realtime", "integrity": {"abort": "at_breach"},
                                                 "timing": {"heartbeat": {"max_stall_s": limit}}},
                               lambda *a: None, poll_s=0.1).start()

    def evs(self):
        return [e["ev"] for e in self.h.events.rows]

    def test_live_metrics_and_the_lost_link(self):
        got = self.be.live_metrics(self.h)
        node = got["heartbeat"]["node"]
        self.assertLess(node["host_s"], 3.0)
        self.assertIsInstance(node["t"], float)
        self.down.touch()
        time.sleep(1.1)                           # past the summary's 1 s cache
        with self.assertRaises(base.TransportFault):
            self.be.live_metrics(self.h)
        self.assertEqual(self.evs().count("platform_link_lost"), 1)
        self.assertEqual(self.be.sched.state("1"), "UNKNOWN")   # the job's state unknown, not DONE
        self.down.unlink()
        self.assertIn("heartbeat", self.be.live_metrics(self.h))
        self.assertIn("platform_link_restored", self.evs())

    def test_a_long_outage_while_the_world_runs_is_no_stall(self):
        mon = self.monitor(1.5)
        time.sleep(0.6)
        self.down.touch()
        time.sleep(4.0)                           # no reading for more than twice max_stall_s
        self.assertIsNone(mon.fired)
        self.down.unlink()
        time.sleep(1.5)
        mon.stop()
        self.assertIsNone(mon.fired)
        self.assertGreater(mon.link["failures"], 2)
        self.assertEqual(mon.link["outages"], 1)
        self.assertNotIn("integrity_breach", self.evs())

    def test_a_world_stalled_during_the_outage_is_caught_from_the_node(self):
        mon = self.monitor(1.5)
        time.sleep(0.6)
        self.down.touch()
        self.cmd("stall_world:3")                 # SIGSTOP to the world's step for 3 s, then SIGCONT
        self.assertTrue(wait_for(lambda: any(e["ev"] == "world_resumed" for e in self.events()), 15))
        self.assertIsNone(mon.fired)               # the monitor saw nothing (no reading)
        self.down.unlink()
        self.assertTrue(wait_for(lambda: mon.fired, 10))
        mon.stop()
        self.assertEqual((mon.fired["where"], mon.fired["judged"]), ("world_stall", "node"))
        self.assertGreaterEqual(mon.fired["value"], 2.0)
        self.assertIn("integrity_breach", self.evs())



class RsyncRetry(unittest.TestCase):
    """rsync to / from a remote site is retried when the link drops, before or in the middle of a transfer (a carry-out
    lost to one dropped connection loses a Persistent line's state); any other failure is raised at once."""

    def run_with(self, codes):
        from unittest import mock
        calls = []

        def fake_run(argv, capture_output=True, timeout=None):
            code, err = codes[min(len(calls), len(codes) - 1)]
            calls.append(argv)
            return subprocess.CompletedProcess(argv, code, b"", err.encode())
        t = site_mod.Transport(site_mod.Site(name="t", scheduler="slurm", ssh="submit-host", workdir="/w"))
        with mock.patch.object(site_mod.subprocess, "run", fake_run), \
                mock.patch.object(site_mod, "time", SimpleNamespace(time=time.time, sleep=lambda s: None)):
            try:
                t.get("/w/runs/x/carry_out/A", tempfile.mkdtemp())
                return len(calls), None
            except site_mod.SiteError as e:
                return len(calls), e

    def test_dropped_mid_transfer_is_retried(self):
        n, err = self.run_with([(12, "rsync: connection unexpectedly closed (0 bytes received so far)"),
                                (255, "rsync: connection unexpectedly closed"), (0, "")])
        self.assertEqual((n, err), (3, None))

    def test_other_failures_raise_at_once(self):
        n, err = self.run_with([(23, "rsync: change_dir failed: No such file or directory (2)")])
        self.assertEqual(n, 1)
        self.assertIsNotNone(err)

    def test_gives_up_after_the_tries(self):
        n, err = self.run_with([(30, "timeout in data send/receive")])
        self.assertEqual(n, site_mod.RSYNC_TRIES)
        self.assertIsNotNone(err)

    def test_classification(self):
        self.assertTrue(site_mod.rsync_link_dropped(12, ""))
        self.assertTrue(site_mod.rsync_link_dropped(255, "Connection reset by peer"))
        self.assertTrue(site_mod.rsync_link_dropped(255, "rsync: connection unexpectedly closed"))
        self.assertFalse(site_mod.rsync_link_dropped(255, "Permission denied (publickey)."))
        self.assertFalse(site_mod.rsync_link_dropped(23, "partial transfer"))


class KeptRemote(unittest.TestCase):
    """A transfer of the collect that fails even after the retries (here: the carry-out copy of seat A breaks) keeps
    the remote run directory: release() leaves it, records it (remote_kept.json, the Run's remote_kept, an event)
    and says how to retry; retry_collect (`eo collect RUN`) takes the carry-out later, the snapshot becomes the same
    one the match would have stored, and only then is the remote directory removed. A path the match never wrote is
    only missing (no keep); a clean collect removes the directory as before."""

    HOME = "/home/player"

    def setUp(self):
        from unittest import mock
        sys.path.insert(0, str(NODE))
        import carry_node
        from framework.run import carry
        self.d = Path(tempfile.mkdtemp(prefix="eo-kept-"))
        self.logs = []
        self.run_dir = self.d / "runs" / "FX" / "run-1"
        self.rdir = self.d / "site" / "runs" / "fx-run-1"
        self.store = carry.SnapshotStore(self.d / "runs" / "_snapshots")
        for s in ("A", "B"):                          # each seat's state, packed on the "node" as carry_node does
            seat = self.d / "seat" / s
            (seat / "app" / "output").mkdir(parents=True)
            (seat / "app" / "output" / "HANDOFF.md").write_text(f"seat {s}: next aim left\n")
            (seat / "home" / ".notes").mkdir(parents=True)
            (seat / "home" / ".notes" / "memory.md").write_text(f"{s} remembers\n")
            spec = {"include": ["/app/output", self.HOME], "exclude": [], "skip": [],
                    "mounts": [["/app", str(seat / "app")], [self.HOME, str(seat / "home")]]}
            carry_node.pack(carry_node.Seat(spec, lambda q: q), str(self.rdir / "carry_out" / s))
        (self.rdir / "seats" / "A" / "fs" / "app" / "output").mkdir(parents=True)
        (self.rdir / "seats" / "A" / "fs" / "app" / "output" / "play.py").write_text("print(1)\n")
        (self.rdir / "status").mkdir(parents=True)
        (self.rdir / "status" / "done.json").write_text("{}")
        self.be = ab.ApptainerBackend(site=site_mod.Site(name="t", scheduler="local", workdir=str(self.d / "site")),
                                      log=self.logs.append)
        self.be.sched = SimpleNamespace(state=lambda j: "DONE", cancel=lambda j: None)
        plan = SimpleNamespace(run_id="FX/run-1", run_dir=self.run_dir, entries={"A": None, "B": None},
                               carry_out=True, snapshot_cap=None, snapshot_store=self.store, reservation={},
                               snapshot_paths={s: {"include": ["/app/output", "$HOME"], "exclude": []}
                                               for s in ("A", "B")}, controllers=None)
        self.h = ab.ApptainerHandle(plan, base.EventLog(self.run_dir / "platform" / "events.jsonl"), str(self.rdir))
        self.h.jid, self.h.reclaimed = "1", True
        self.broken: set = set()
        real_get = self.be.tr.get

        def get(remote, local, *a, **kw):
            if any(remote.rstrip("/").endswith(b) for b in self.broken):
                raise site_mod.SiteError(f"rsync {remote}: rsync: connection unexpectedly closed (tries used up)")
            return real_get(remote, local, *a, **kw)
        self.patches = [mock.patch.object(self.be.tr, "get", get),
                        mock.patch.object(self.be, "_seat_paths",
                                          lambda h, s: (self.HOME, ["/app/output", self.HOME], [], [], []))]
        for x in self.patches:
            x.start()

    def tearDown(self):
        for x in reversed(self.patches):
            x.stop()
        shutil.rmtree(self.d, ignore_errors=True)

    def test_failed_carry_out_keeps_the_remote_dir_and_eo_collect_takes_it(self):
        self.broken = {"carry_out/A"}
        out = self.be._carry_out(self.h, self.run_dir)
        self.assertEqual(sorted(out), ["B"])                   # B is collected, A is not lost: it is recorded
        self.assertIn("connection unexpectedly closed", self.h.carry_failed["A"])
        self.assertEqual([r["what"] for r in self.h.failed], ["carry_out.A"])
        delivered = self.be.release(self.h)
        self.assertTrue(self.rdir.is_dir())                    # kept
        kept = json.loads((self.run_dir / ab.KEPT_FILE).read_text())
        self.assertEqual((kept["dir"], kept["backend"], kept["run_id"]), (str(self.rdir), "apptainer", "FX/run-1"))
        self.assertEqual(delivered["remote_kept"]["retry"], f"eo collect {self.run_dir}")
        self.assertEqual([f["what"] for f in delivered["remote_kept"]["failures"]], ["carry_out.A"])
        self.assertIn("remote_kept", [e["ev"] for e in self.h.events.rows])
        self.assertTrue(any("eo collect" in str(m) for m in self.logs))
        self.assertFalse((self.rdir / "world.env").exists())
        # the link is back: eo collect
        self.broken = set()
        got = self.be.retry_collect(self.run_dir)
        self.assertEqual((got["collected"], got["failed"], got["removed"]), (["carry_out.A"], [], True))
        a = got["carry_out"]["A"]
        self.assertTrue(self.store.tar(a["digest"]).is_file())
        self.assertEqual(a["store"], str(self.store.root))
        self.assertFalse(self.rdir.exists())                   # removed only now
        self.assertTrue((self.run_dir / "carry" / "A.out.json").is_file())
        self.assertEqual(got["remote_kept"]["failures"], [])
        self.assertTrue(got["remote_kept"]["removed"])
        self.assertTrue(self.be.retry_collect(self.run_dir).get("already"))

    def test_a_retry_that_fails_again_keeps_it(self):
        self.broken = {"carry_out/A"}
        self.be._carry_out(self.h, self.run_dir)
        self.be.release(self.h)
        got = self.be.retry_collect(self.run_dir)
        self.assertEqual(([r["what"] for r in got["failed"]], got["removed"]), (["carry_out.A"], False))
        self.assertTrue(self.rdir.is_dir())
        kept = json.loads((self.run_dir / ab.KEPT_FILE).read_text())
        self.assertNotIn("done_at", kept)
        self.assertEqual(len(kept["retries"]), 1)

    def test_a_copy_fails_only_when_its_source_is_there(self):
        crashes = ab.crash_files.Ledger(self.run_dir)
        with self.assertRaises(site_mod.SiteError):          # never written by the match: missing, as before
            self.be._copy(self.h, self.run_dir, crashes, "world", f"{self.rdir}/world_data", "world")
        self.assertEqual(self.h.failed, [])
        self.broken = {"fs/app/output"}
        with self.assertRaises(site_mod.SiteError):          # there, the copy broke: kept for eo collect
            self.be._copy(self.h, self.run_dir, crashes, "output.A", f"{self.rdir}/seats/A/fs/app/output",
                          "seats/A/output", seat="A")
        self.assertEqual([(r["kind"], r["what"], r["local"]) for r in self.h.failed],
                         [("copy", "output.A", "seats/A/output")])
        self.be.release(self.h)
        self.assertTrue(self.rdir.is_dir())
        self.broken = set()
        got = self.be.retry_collect(self.run_dir)
        self.assertEqual(got["collected"], ["output.A"])
        self.assertTrue((self.run_dir / "late" / "seats" / "A" / "output" / "play.py").is_file())   # beside the
        self.assertFalse((self.run_dir / "seats" / "A" / "output").exists())      # sealed evidence, never in it
        self.assertFalse(self.rdir.exists())

    def teardown_with(self, cancel, state, finished=False, touch_fails=True):
        """release() of a job (its controller finished or not), the gate touch failing with a transport error."""
        from unittest import mock
        if not finished:
            (self.rdir / "status" / "done.json").unlink()
        cancelled = []
        self.be.sched = SimpleNamespace(state=lambda j: state(cancelled), cancel=lambda j: cancel(cancelled, j))
        real_run = self.be.tr.run

        def run(cmd, *a, **kw):
            if cmd.startswith("touch ") and touch_fails:
                raise site_mod.SiteError("ssh: connection reset by peer")
            return real_run(cmd, *a, **kw)
        with mock.patch.object(self.be.tr, "run", run), mock.patch.object(ab, "base_poll", lambda f, *a, **k: f()), \
                mock.patch.object(self.be, "_poll", lambda h, **k: {}), \
                mock.patch.object(self.be, "_delivered", lambda h: {"seats": {}}):
            return self.be.release(self.h), cancelled

    def test_a_transport_error_in_the_stop_still_cancels_the_job(self):
        """The gate touch fails (transport): the job is still cancelled, and its run dir goes once it has ended."""
        delivered, cancelled = self.teardown_with(lambda c, j: c.append(j),
                                                  lambda c: "DONE" if c else "RUNNING")
        self.assertEqual(cancelled, ["1"])
        self.assertIn("connection reset", delivered["error"])
        self.assertNotIn("job 1", delivered["leftovers"])
        self.assertFalse(self.rdir.exists())

    def test_a_job_that_may_still_run_keeps_its_run_dir(self):
        """The cancel fails too and the scheduler cannot say the job ended: the run dir (the job's control files)
        stays, and the job is reported as outstanding."""
        def cancel(c, j):
            raise site_mod.SiteError("scancel: the submit side does not answer")
        delivered, _ = self.teardown_with(cancel, lambda c: "UNKNOWN")
        self.assertTrue(self.rdir.is_dir())
        self.assertIn("job 1", delivered["leftovers"])
        self.assertEqual(delivered["job_outstanding"], {"job": "1", "dir": str(self.rdir)})
        self.assertIn("cancel: scancel", delivered["error"])
        self.assertTrue(any("may still be running" in str(m) for m in self.logs))

    def test_a_finished_job_with_a_stale_scheduler_answer_is_cleaned_up(self):
        """The ordinary end of a Slurm match: the controller wrote status/done.json, the scheduler's cached answer
        (up to poll_s old) still says RUNNING. The job's own file decides: no cancel, the run dir goes, no
        outstanding job, no cleanup_failed event, no leftover."""
        delivered, cancelled = self.teardown_with(lambda c, j: c.append(j), lambda c: "RUNNING", finished=True,
                                                  touch_fails=False)
        self.assertEqual(cancelled, [])
        self.assertFalse(self.rdir.exists())
        self.assertNotIn("job_outstanding", delivered)
        self.assertNotIn("job 1", delivered["leftovers"])
        self.assertNotIn("cleanup_failed", [e["ev"] for e in self.h.events.rows])
        self.assertFalse(any("may still be running" in str(m) for m in self.logs))

    def test_a_clean_collect_removes_the_remote_dir(self):
        out = self.be._carry_out(self.h, self.run_dir)
        self.assertEqual(sorted(out), ["A", "B"])
        delivered = self.be.release(self.h)
        self.assertNotIn("remote_kept", delivered)
        self.assertFalse(self.rdir.exists())
        self.assertFalse((self.run_dir / ab.KEPT_FILE).exists())
        with self.assertRaises(base.BackendError):
            self.be.retry_collect(self.run_dir)


class Helpers(unittest.TestCase):
    def test_whole_cores(self):
        sib = {"0": "0,16", "16": "0,16", "1": "1,17", "17": "1,17", "2": "2,18", "18": "2,18"}
        self.assertEqual(ab._whole_cores("0-1,16-17", sib), 2)
        self.assertEqual(ab._whole_cores("0-2,16", sib), 1)
        self.assertEqual(ab._whole_cores("0-5", {}), 6)                   # no topology: every CPU

    def test_routes(self):
        ev = SimpleNamespace(player={"route": "chatgpt"}, record={})
        self.assertEqual(ab._route(ev), "chatgpt")
        ev = SimpleNamespace(player={}, record={"model": {"provider": "anthropic",
                                                          "route": {"gateway_route": "default"}}})
        self.assertEqual(ab._route(ev), "anthropic")
        ev = SimpleNamespace(player={}, record={"model": {"provider": "none", "route": {"gateway_route": "none"}}})
        self.assertEqual(ab._route(ev), "none")


if __name__ == "__main__":
    unittest.main(verbosity=1)
