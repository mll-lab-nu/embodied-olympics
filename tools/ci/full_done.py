#!/usr/bin/env python3
"""Did this commit already pass a full fw CI run? (fw-ci-jobs.yml, job `scope`, for the nightly run and a release tag)

    python3 tools/ci/full_done.py SHA      prints {"done": bool, "why": ..., "run": id or null}

Yes when fw-full.yml has a completed run with head_sha SHA and conclusion success whose jobs `full / unit` and
`full / golden` succeeded (GitHub API, the job's GITHUB_TOKEN with actions: read). Then the nightly run of an unchanged
main, or the tag of a commit whose full run passed before it was tagged, runs nothing again. Any doubt (no answer
from the API): not done, the full run runs. Exit 0 always; GITHUB_REPOSITORY and GITHUB_TOKEN from the environment.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from already_tested import api  # noqa: E402

WORKFLOW = "fw-full.yml"
REQUIRED_JOBS = ("full / unit", "full / golden")


def done(sha: str, repo: str, token: str, get=api) -> dict:
    if not repo or not token:
        return {"done": False, "why": "no GITHUB_REPOSITORY / GITHUB_TOKEN", "run": None}
    q = urllib.parse.urlencode({"head_sha": sha, "status": "success", "per_page": 20})
    try:
        runs = get(f"/repos/{repo}/actions/workflows/{WORKFLOW}/runs?{q}", token).get("workflow_runs", [])
    except Exception as e:  # noqa: BLE001  (no answer: run)
        return {"done": False, "why": f"GitHub API: {e}", "run": None}
    for run in runs:
        if run.get("head_sha") != sha or run.get("conclusion") != "success":
            continue
        try:
            jobs = get(f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100", token).get("jobs", [])
        except Exception as e:  # noqa: BLE001
            return {"done": False, "why": f"GitHub API (jobs of run {run['id']}): {e}", "run": None}
        res = {j.get("name"): j.get("conclusion") for j in jobs}
        if all(res.get(n) == "success" for n in REQUIRED_JOBS):
            return {"done": True, "why": f"full run {run['id']} already passed on {sha[:9]}", "run": run["id"]}
    return {"done": False, "why": f"no successful full run of {sha[:9]}", "run": None}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    print(json.dumps(done(argv[0], os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GITHUB_TOKEN", ""))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
