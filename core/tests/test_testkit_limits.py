"""core 0.5.8 (TKHANG 11-01): the generic tests' time limits and seed spread (core/testkit.py).

  - test_seeds / rotated_seeds / no_draw_configs: a realtime sport plays one seed per no_draw combination (format x
    action level x first side), a turn sport every seed of the pool, sport.toml [check] test_seeds overrides; the
    combinations' seeds go round the pool;
  - limited: a test past its limit fails with the traceback taken at the limit (faulthandler) and the run goes on; a
    test's own `except Exception` does not swallow the timeout;
  - tests(): the run's budget ($RO_TESTKIT_BUDGET_S) spent, the remaining tests fail unrun; res.json is written after
    every test;
  - main(): a test stuck where SIGALRM cannot reach it is ended by faulthandler.dump_traceback_later (exit status 1,
    traceback on stderr) and res.json names it failed.
Run in the sim image:
    docker run --rm --pids-limit 256 --memory 2g -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 \
        python3 core/tests/test_testkit_limits.py
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core import testkit  # noqa: E402

PLUGIN_TURN = str(Path(__file__).resolve().parent / "fixture_turn" / "plugin.py")
REALTIME = SimpleNamespace(name="rt", protocol="realtime")
TURN = SimpleNamespace(name="tn", protocol="turn")
DECL = {"modes": {"action_levels": ["high", "low"]},
        "formats": {"single": {"seats": ["A"]}, "duel": {"seats": ["A", "B"], "first": ["A", "B"]}}}


def test_seed_spread():
    assert testkit.test_seeds(DECL, REALTIME) == 1
    assert testkit.test_seeds(DECL, TURN) == 4
    assert testkit.test_seeds(dict(DECL, check={"test_seeds": 2}), REALTIME) == 2
    assert testkit.test_seeds(dict(DECL, check={"test_seeds": 9}), REALTIME) == 4
    rt = list(testkit.no_draw_configs(DECL, REALTIME))
    assert len(rt) == 6, rt                                    # single 2 levels + duel 2 levels x 2 firsts
    assert sorted({c.seed for c in rt}) == [1, 2, 3, 4], [c.seed for c in rt]
    assert len({(c.format, c.action_level, c.first) for c in rt}) == 6
    tn = list(testkit.no_draw_configs(DECL, TURN))             # the old cross product: every combination x 4 seeds
    assert len(tn) == 24 and all(sorted(c.seed for c in tn if (c.format, c.action_level, c.first) == k) == [1, 2, 3, 4]
                                 for k in {(c.format, c.action_level, c.first) for c in tn})


def _spin(s):
    end = time.monotonic() + s
    while time.monotonic() < end:
        sum(range(1000))


def test_limited_times_out_with_a_traceback_and_restores():
    old = signal.getsignal(signal.SIGALRM)
    t = time.monotonic()
    rows = testkit.limited("spin", lambda: _spin(30), 0.5)
    assert time.monotonic() - t < 5
    assert len(rows) == 1 and rows[0]["name"] == "spin" and not rows[0]["ok"], rows
    assert "timed out" in rows[0]["detail"] and "_spin" in rows[0]["detail"], rows[0]["detail"]
    assert signal.getsignal(signal.SIGALRM) is old and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)

    def swallows():                                            # a test's own except Exception does not hide it
        try:
            _spin(30)
        except Exception:  # noqa: BLE001
            return [testkit.row("swallowed", True)]
    rows = testkit.limited("swallows", swallows, 0.5)
    assert rows[0]["name"] == "swallows" and not rows[0]["ok"], rows
    assert testkit.limited("fast", lambda: [testkit.row("fast", True)], 5) == [testkit.row("fast", True)]


def test_tests_budget_and_saves():
    saved = []

    def t_slow(sport, plugin, decl):
        _spin(30)

    def t_quick(sport, plugin, decl):
        return [testkit.row("quick", True)]

    def t_late(sport, plugin, decl):
        return [testkit.row("late", True)]
    old, env = testkit.TESTS, dict(os.environ)
    try:
        testkit.TESTS = (t_quick, t_slow, t_quick, t_slow, t_late)
        os.environ[testkit.TEST_TIMEOUT_ENV] = "0.6"
        os.environ[testkit.BUDGET_ENV] = "1.0"
        rows = testkit.tests(PLUGIN_TURN, lambda r: saved.append([x["name"] for x in r]))
    finally:
        testkit.TESTS = old
        os.environ.clear()
        os.environ.update(env)
    names = [(r["name"], r["ok"]) for r in rows]
    assert names[:3] == [("quick", True), ("slow", False), ("quick", True)], names
    assert ("late", False) in names and "not run" in rows[-1]["detail"], rows[-1]
    assert saved[0] == ["quick"] and saved[1] == ["quick"], saved      # before the first test (pending) and after it
    assert saved[-1] == [r["name"] for r in rows[:4]], saved


def test_main_hard_limit_ends_a_stuck_test():
    code = f"""
import signal, sys, time
sys.path.insert(0, {str(ROOT)!r})
from core import testkit
testkit.HARD_GRACE_S = 1.0
def t_ok(sport, plugin, decl):
    return [testkit.row("ok", True)]
def t_stuck(sport, plugin, decl):          # SIGALRM blocked: as in C code that never returns to the interpreter
    signal.pthread_sigmask(signal.SIG_BLOCK, {{signal.SIGALRM}})
    time.sleep(60)
testkit.TESTS = (t_ok, t_stuck, t_ok)
sys.exit(testkit.main(["tests", {PLUGIN_TURN!r}, "--json", sys.argv[1]]))
"""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "res.json"
        t = time.monotonic()
        p = subprocess.run([sys.executable, "-c", code, str(out)], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, **{testkit.TEST_TIMEOUT_ENV: "1"}))
        assert time.monotonic() - t < 30
        assert p.returncode == 1, (p.returncode, p.stderr[-2000:])
        assert "t_stuck" in p.stderr, p.stderr[-2000:]
        rows = json.loads(out.read_text())
        assert [(r["name"], r["ok"]) for r in rows] == [("ok", True), ("stuck", False)], rows
        assert "hard limit" in rows[-1]["detail"]


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception:  # noqa: BLE001
                fails += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if fails else 0)
