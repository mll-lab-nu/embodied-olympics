#!/usr/bin/env python3
"""Run one sport test file's tests, each once, and report every failure (a file's own __main__ stops at the first):
its module-level test_* functions in definition order, then its unittest.TestCase tests (Class.test_method).
tools/ci/runner/sport_tests.sh runs it in the sport's simulator image.

    python3 tools/ci/sport_test_runner.py tests/test_x.py [--skip name,name]

--skip: tests left out (a function name or Class.method), each printed as skipped (sport_tests.sh names them with
the reason). setUpModule / tearDownModule run once around the file's tests (a failing setUpModule fails them
all). Exit 1 if a test fails, a skipped name is not in the file (a stale skip list), or the file has no test
to run (a mapped file that collects 0 tests checks nothing: two baseball files ran 0 tests in CI until 12-03)."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
import traceback
import unittest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--skip", default="")
    a = ap.parse_args()
    path = os.path.abspath(a.file)
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tests = [(n, f) for n, f in vars(mod).items() if n.startswith("test_") and callable(f)
             and not isinstance(f, type)]

    def cases(suite):
        for x in suite:
            if isinstance(x, unittest.TestSuite):
                yield from cases(x)
            else:
                yield x
    for case in cases(unittest.defaultTestLoader.loadTestsFromModule(mod)):
        name = f"{type(case).__name__}.{getattr(case, '_testMethodName', case.id())}"   # a class the loader could
        # not load is a test that fails (unittest's _FailedTest)
        tests.append((name, lambda c=case: _run_case(c)))
    skip = {s for s in a.skip.split(",") if s}
    failed = [s for s in sorted(skip - {n for n, _ in tests})]
    for s in failed:
        print(f"FAIL {s}: in the skip list but not in {a.file}", flush=True)
    t_all = time.time()
    setup = getattr(mod, "setUpModule", None)            # the module's fixtures, once around all of its tests (the
    if callable(setup):                                  # module is not in sys.modules: unittest would skip them)
        try:
            setup()
        except Exception:                                # a failed setUpModule fails every test of the file
            traceback.print_exc()
            gone = [n for n, _ in tests if n not in skip]
            for n in gone:
                print(f"FAIL {n} (setUpModule failed)", flush=True)
            print(f"{a.file}: setUpModule failed: {len(gone)} test(s) not run, all counted as failed", flush=True)
            return 1
    for n, f in tests:
        if n in skip:
            print(f"skip {n}", flush=True)
            continue
        t = time.time()
        try:
            f()
        except Exception:                               # report it and go on with the next test
            traceback.print_exc()
            print(f"FAIL {n} ({time.time() - t:.1f} s)", flush=True)
            failed.append(n)
            continue
        print(f"ok   {n} ({time.time() - t:.1f} s)", flush=True)
    teardown = getattr(mod, "tearDownModule", None)
    if callable(teardown):
        try:
            teardown()
        except Exception:
            traceback.print_exc()
            print("FAIL tearDownModule", flush=True)
            failed.append("tearDownModule")
    run = len(tests) - len(skip & {n for n, _ in tests})
    print(f"{a.file}: {run} run, {len(skip)} skipped, {len(failed)} failed ({time.time() - t_all:.0f} s)", flush=True)
    if not tests:
        print(f"FAIL {a.file}: no test collected (no module-level test_* function, no unittest.TestCase test)",
              flush=True)
        return 1
    return 1 if failed else 0


def _run_case(case) -> None:
    """One unittest test with its fixtures (setUpClass / setUp / tearDown / tearDownClass); a failure or an error
    raises; a skip is no failure."""
    r = unittest.TestResult()
    unittest.TestSuite([case]).run(r)
    for t, tb in r.errors + r.failures + [(t, "unexpected success") for t in r.unexpectedSuccesses]:
        print(tb, flush=True)
    if r.errors or r.failures or r.unexpectedSuccesses:
        raise AssertionError(f"{case.id()}: failed")
    for t, why in r.skipped:
        print(f"  (skipped by the test: {why})", flush=True)


if __name__ == "__main__":
    sys.exit(main())
