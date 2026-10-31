#!/usr/bin/env python3
"""Run one sport test file's module-level test_* functions in definition order, each once, and report every failure
(a file's own __main__ stops at the first). tools/ci/runner/sport_tests.sh runs it in the sport's simulator image.

    python3 tools/ci/sport_test_runner.py tests/test_x.py [--skip name,name]

--skip: tests left out, each printed as skipped (sport_tests.sh names them with the reason). Exit 1 if a test fails or
a skipped name is not in the file (a stale skip list)."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
import traceback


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
    tests = [(n, f) for n, f in vars(mod).items() if n.startswith("test_") and callable(f)]
    skip = {s for s in a.skip.split(",") if s}
    failed = [s for s in sorted(skip - {n for n, _ in tests})]
    for s in failed:
        print(f"FAIL {s}: in the skip list but not in {a.file}", flush=True)
    t_all = time.time()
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
    run = len(tests) - len(skip & {n for n, _ in tests})
    print(f"{a.file}: {run} run, {len(skip)} skipped, {len(failed)} failed ({time.time() - t_all:.0f} s)", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
