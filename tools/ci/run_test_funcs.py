#!/usr/bin/env python3
"""Run some of the test functions of a test file written as module-level test_* functions plus a main() that runs them
all (core/tests/test_core.py and most core tests): the same loop and output as their main(), for a given set of names.
fw-ci's core job splits its longest files into parallel parts and runs the wall-clock-sensitive tests alone
(tools/ci/runner/core_tests.sh, tools/ci/runner/tiers.py core-units).

    python3 tools/ci/run_test_funcs.py FILE --names a,b,c      run these test functions (in file order)
    python3 tools/ci/run_test_funcs.py FILE --list             print every test function name, in file order

The file is imported as a module (not __main__: its own main() does not run); a name that is not in the file fails.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import traceback
from pathlib import Path


def load(path: str):
    p = Path(path).resolve()
    sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location(f"ci_tests_{p.stem}", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def tests(mod) -> list[tuple[str, object]]:
    """What the files' own main() runs: every callable global named test_*, in definition order."""
    return [(n, f) for n, f in vars(mod).items() if n.startswith("test_") and callable(f)]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("file")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--names")
    g.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    sys.argv = [a.file]
    mod = load(a.file)
    ts = tests(mod)
    if a.list:
        print("\n".join(n for n, _ in ts))
        return 0
    want = [n for n in a.names.split(",") if n]
    missing = sorted(set(want) - {n for n, _ in ts})
    if missing:
        print(f"FAIL no such test function in {a.file}: {', '.join(missing)}")
        return 1
    bad = 0
    for name, f in ts:
        if name not in want:
            continue
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(want) - bad}/{len(want)} passed ({a.file}, a part)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
