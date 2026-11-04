#!/usr/bin/env python3
"""The world's vCPUs lent to the practice services in the preparation (X1RT 11-03, task 44; core/lend.py).

python3 core/tests/test_lend.py (needs >= 2 CPUs in this process's affinity for the re-pinning tests)"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(READY_TIMEOUT_S="1.5", START_TIMEOUT_S="30", BARRIER_LEAD_S="0.05", RCB_ACT_RULE="program")

from core import lend  # noqa: E402
from core import practice  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

FIXTURE = str(ROOT / "core" / "tests" / "fixture" / "plugin.py")
TASKS = "task" + "s"   # the reply's field: tools/ci/testmap.py reads the bare string as the tasks/ tree (every sport)
CPUS = sorted(os.sched_getaffinity(0))


def test_cpu_lists():
    assert lend.cpu_set("8-11,32-35") == {8, 9, 10, 11, 32, 33, 34, 35}
    assert lend.cpu_str({8, 9, 10, 11, 32, 33, 34, 35}) == "8-11,32-35"
    assert lend.cpu_set("") == set() and lend.cpu_set(None) == set() and lend.cpu_set("x-1") == set()
    assert lend.cpu_str([5]) == "5" and lend.practice_urls("A=http://practice_a:8100/, B=http://b:8100") == \
        {"A": "http://practice_a:8100", "B": "http://b:8100"}


GIVE_BACK = r"""
import json, os, subprocess, sys, threading, time
sys.path.insert(0, sys.argv[1])
from core import lend
own = sys.argv[2]
outsider = int(sys.argv[3])
stop = threading.Event()
t = threading.Thread(target=stop.wait, daemon=True); t.start()          # a thread of the service
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])   # a practice world's process
time.sleep(0.2)
lender = lend.Lender(own)
rep = lender.give_back()
print(json.dumps({"rep": rep, "lent": lender.lent,
                  "thread": sorted(os.sched_getaffinity(t.native_id)), "child": sorted(os.sched_getaffinity(child.pid)),
                  "main": sorted(os.sched_getaffinity(0)), "outsider": sorted(os.sched_getaffinity(outsider)),
                  "again": lender.give_back()["returned"]}))
child.kill(); stop.set()
"""


def test_give_back_pins_its_own_tree_only():
    """Every task of the service's process tree (its threads, a practice world's child process) ends on the seat's own
    vCPUs and is checked; a process outside the tree keeps its CPUs; a second call is the same."""
    if len(CPUS) < 2:
        print("  (skipped: one CPU)")
        return
    own = lend.cpu_str(CPUS[: len(CPUS) // 2])
    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        r = subprocess.run([sys.executable, "-c", GIVE_BACK, str(ROOT), own, str(outsider.pid)], capture_output=True,
                           text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        out = json.loads(r.stdout.strip().splitlines()[-1])
    finally:
        outsider.kill()
    want = sorted(lend.cpu_set(own))
    rep = out["rep"]
    assert out["lent"] and rep["returned"] and rep["lent"] and rep["wrong"] == [] and rep["cpus"] == own, rep
    assert rep[TASKS] >= 3, rep                               # main + its thread + the child (at least)
    assert out["thread"] == out["child"] == out["main"] == want, out
    assert out["outsider"] == CPUS, out                         # not of the tree: untouched
    assert out["again"] is True


def test_nothing_lent_without_own_cpus():
    """No PRACTICE_OWN_CPUS (or one that is the whole affinity): nothing lent, nothing re-pinned."""
    for own in (None, "", lend.cpu_str(CPUS)):
        lender = lend.Lender(own)
        rep = lender.give_back()
        assert not lender.lent and rep["returned"] and not rep["lent"] and rep[TASKS] == 0, (own, rep)
        assert lend.cpu_set(rep["cpus"]) == set(CPUS)
    assert sorted(os.sched_getaffinity(0)) == CPUS


class _Fake:
    """A practice service's /lend/return: `reply` (a dict) after `delay` s."""

    def __init__(self, reply, delay=0.0):
        self.reply, self.delay, self.calls = reply, delay, 0
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                fake.calls += 1
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                time.sleep(fake.delay)
                raw = json.dumps(fake.reply).encode()
                self.send_response(200 if self.path == "/lend/return" else 404)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except BrokenPipeError:              # the asker's timeout ran out first
                    pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()


def _back(cpus):
    return dict(returned=True, lent=True, cpus=cpus, tasks=3, wrong=[], ms=0.1)


def test_ask_back_checks_every_seat():
    """ok only when every seat's reply says returned and names none of the world's vCPUs; an unreachable service or one
    that does not answer within the timeout is not ok."""
    a, b = _Fake(_back("8-11")), _Fake(_back("12-15,36-39"))
    bad = _Fake(_back("4-11"))                       # still on two of the world's
    slow = _Fake(_back("8-11"), delay=3.0)
    nocpu = _Fake({"returned": True})
    try:
        world = {0, 1, 2, 3, 4, 5, 24, 25}
        r = lend.ask_back({"A": a.url, "B": b.url}, world)
        assert r["ok"] and r["seats"]["A"]["ok"] and r["seats"]["B"]["ok"] and r["wait_s"] < 2, r
        r = lend.ask_back({"A": a.url, "B": bad.url}, world)
        assert not r["ok"] and r["seats"]["A"]["ok"] and r["seats"]["B"]["on_world"] == "4-5", r
        r = lend.ask_back({"A": a.url, "B": "http://127.0.0.1:9"}, world, timeout=1.0)
        assert not r["ok"] and "error" in r["seats"]["B"], r
        r = lend.ask_back({"A": slow.url}, world, timeout=0.5)
        assert not r["ok"] and r["wait_s"] < 2.5, r
        r = lend.ask_back({"A": nocpu.url}, world)            # a reply that names no vCPUs: not checked, not ok
        assert not r["ok"], r
    finally:
        for f in (a, b, bad, slow, nocpu):
            f.close()


def _service(urls: str, tag: str):
    from core.episode import load_plugin
    cfg = MatchConfig(sport="fixture", format="single", seats=("A",), seed=7, slowdown=1.0, action_level="low")
    os.environ["PLAYER_MODE_A"] = "oracle"
    os.environ["RO_LEND_PRACTICE"] = urls
    try:
        data = Path(tempfile.mkdtemp(prefix=f"lend-{tag}-"))
        return practice._RTService.make(load_plugin(FIXTURE), FIXTURE, cfg, data, images=False), data
    finally:
        os.environ.pop("RO_LEND_PRACTICE", None)


def test_the_world_waits_for_the_lent_cpus():
    """The world's first step only after the practice service's reply (asked once, when the start is set); the replies
    in final.json integrity.lend; no error."""
    fake = _Fake(_back("4000-4001"), delay=0.4)       # vCPUs no container has
    try:
        svc, data = _service(f"A={fake.url}", "ok")
        threading.Thread(target=svc.loop, daemon=True).start()
        t0 = time.monotonic()
        svc.routes(True)["start"]("A", {})
        time.sleep(0.25)
        assert svc.run_steps == 0 and svc.match_t0 is None and fake.calls == 1, (svc.run_steps, fake.calls)
        while svc.run_steps < 10 and time.monotonic() - t0 < 30:
            time.sleep(0.02)
        assert svc.run_steps >= 10 and svc.match_t0 - t0 >= 0.4, svc.match_t0 - t0
        lag = max(svc.costs.mx["lag"], 0.0)
        svc.end("collected")
        svc.write_final()
        fin = json.loads((data / "final.json").read_text())
        assert fake.calls == 1 and lag < 0.1, (fake.calls, lag)
        rep = fin["integrity"]["lend"]
        assert rep["ok"] and rep["seats"]["A"]["cpus"] == "4000-4001" and rep["wait_s"] >= 0.4, rep
        assert not [e for e in svc.errors if e.get("where") == "lend_return"], svc.errors
    finally:
        fake.close()


def test_cpus_not_given_back_are_a_technical_failure():
    """A reply that names one of the world's vCPUs: the match runs, with a lend_return error (a technical failure)."""
    world = lend.cpu_str(sorted(os.sched_getaffinity(0)))
    fake = _Fake(_back(world))
    try:
        svc, _ = _service(f"A={fake.url}", "bad")
        threading.Thread(target=svc.loop, daemon=True).start()
        t0 = time.monotonic()
        svc.routes(True)["start"]("A", {})
        while svc.run_steps < 5 and time.monotonic() - t0 < 30:
            time.sleep(0.02)
        svc.end("collected")
        assert svc.run_steps >= 5 and not svc.lend["ok"], svc.lend
        assert [e for e in svc.errors if e.get("where") == "lend_return"], svc.errors
    finally:
        fake.close()


def test_no_lend_no_ask():
    """No RO_LEND_PRACTICE: nothing asked, no integrity.lend."""
    svc, data = _service("", "none")
    threading.Thread(target=svc.loop, daemon=True).start()
    t0 = time.monotonic()
    svc.routes(True)["start"]("A", {})
    while svc.run_steps < 5 and time.monotonic() - t0 < 30:
        time.sleep(0.02)
    svc.end("collected")
    svc.write_final()
    fin = json.loads((data / "final.json").read_text())
    assert svc.lend is None and "lend" not in fin["integrity"], fin["integrity"].keys()


def test_practice_server_endpoint():
    """POST /lend/return on the practice service: the Lender's reply (here nothing lent)."""
    import urllib.request
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=7, slowdown=1.0, action_level="low")
    decl = {"devworld": {"opponents": ["none"], "max_worlds": 1}}
    worlds = practice.Worlds(FIXTURE, cfg, "A", decl)
    srv = practice.make_server(worlds, practice.help_text(decl, worlds), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/lend/return", data=b"{}")
        with urllib.request.urlopen(req, timeout=30) as r:
            rep = json.loads(r.read())
        assert r.status == 200 and rep["returned"] and rep["lent"] is False, rep
    finally:
        srv.shutdown()


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        try:
            fn()
            print("ok  ", name, flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print("FAIL", name, flush=True)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} lend tests passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
