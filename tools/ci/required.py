#!/usr/bin/env python3
"""fw-ci's `required` check (.github/workflows/fw-ci-jobs.yml): one summary of every job, the one check branch
protection requires. It passes when every job passed or was skipped by the scope, and fails:
  - for a pull request from a fork (no job runs on the self-hosted runners: a maintainer pushes its branch here);
  - when the scope job did not succeed (the sport shards could not run), or a job failed or was cancelled;
  - when the scope planned sport shards and they did not succeed;
  - for a pull request that is not a draft when none of unit-tests, static, core and sports ran (every one skipped):
    a check that passes on nothing is no check (a draft gets a warning only; for a pull request static always runs).
The jobs' results come from the environment (EVENT, DRAFT, FORK, SCOPE, TIER, TESTED, ANY, UNIT_TESTS, STATIC, CORE,
SPORTS), as the workflow sets them. Exit 0 passed, 1 failed.

    python3 tools/ci/required.py
"""
from __future__ import annotations

import os
import sys

JOBS = ("UNIT_TESTS", "STATIC", "CORE", "SPORTS")


def decide(env: dict) -> tuple[int, list[str]]:
    """(exit code, lines to print) for the jobs' results in `env`."""
    g = lambda k: str(env.get(k) or "")  # noqa: E731
    pr = g("EVENT") == "pull_request"
    if g("FORK") == "true":
        return 1, ["::error::a pull request from a fork runs no job on the self-hosted runners: a maintainer pushes "
                   "its branch to this repository"]
    out = [f"event={g('EVENT') or '?'}{' (draft)' if g('DRAFT') == 'true' else ''} scope={g('SCOPE')} "
           f"tier={g('TIER') or '?'} (already tested: {g('TESTED') or 'false'}) unit-tests={g('UNIT_TESTS')} "
           f"static={g('STATIC')} core={g('CORE')} sports={g('SPORTS')} (shards: {g('ANY') or '?'})"]
    rc = 0
    if any(g(k) not in ("success", "skipped") for k in JOBS):
        rc = 1
    if g("SCOPE") != "success":
        out.append("::error::the scope job did not succeed: the sport shards could not run")
        rc = 1
    elif g("ANY") == "true" and g("SPORTS") != "success":
        rc = 1
    ran = [k for k in JOBS if g(k) not in ("skipped", "")]         # the scope alone tests nothing
    if pr and not ran:
        if g("DRAFT") == "true":
            out.append("::warning::no job ran for this draft pull request")
        else:
            out.append("::error::no job ran for this pull request (every one skipped): nothing was tested")
            rc = 1
    out.append("required: passed" if rc == 0 else "::error::required: a job failed, was cancelled or did not run")
    return rc, out


def main() -> int:
    rc, lines = decide(dict(os.environ))
    print("\n".join(lines))
    return rc


if __name__ == "__main__":
    sys.exit(main())
