#!/usr/bin/env python3
"""Was this push's tree already tested by fw-ci as a pull request head? (fw-ci job `scope`, push events)

    python3 tools/ci/already_tested.py BEFORE AFTER     prints {"tested": bool, "why": ..., "pr_head", "run"}

A merge into main (the merge-commit flow) pushes M = merge(main, PR head). The PR's last fw-ci run tested the PR head
merged into the base of that time; when the head already contained main (main's old tip is an ancestor of it), that
tree is the head's own tree, and M's tree is the same tree. Then the push run has nothing new to test. All of these
must hold, else the push runs as before (any doubt: run):
  1. AFTER is a merge commit with exactly two parents, its first parent is BEFORE (the push added this one merge);
  2. BEFORE is an ancestor of the second parent H (the PR head contained main);
  3. AFTER's tree is H's tree (git rev-parse AFTER^{tree} == H^{tree});
  4. fw-ci has a completed pull_request run with head_sha H and conclusion success, whose job
     `ci / required` (fw-ci.yml's job `ci` calls fw-ci-jobs.yml; every job passed or was skipped) succeeded (GitHub API, the job's GITHUB_TOKEN
     with actions: read).
Exit 0 always (the answer is in the JSON); GITHUB_REPOSITORY and GITHUB_TOKEN come from the environment.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = "fw-ci.yml"
REQUIRED_JOBS = ("ci / required",)       # the summary of fw-ci-jobs.yml, called as job `ci`


def git(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)


def api(path: str, token: str) -> dict:
    req = urllib.request.Request(f"https://api.github.com{path}", headers={
        "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def tree_check(before: str, after: str) -> tuple[str | None, str]:
    """(the PR head whose tree AFTER has, or None; why)."""
    r = git("rev-list", "--parents", "-n", "1", after)
    if r.returncode != 0:
        return None, f"{after} is not in this clone"
    parents = r.stdout.split()[1:]
    if len(parents) != 2:
        return None, f"{after[:9]} has {len(parents)} parent(s), not a merge of one pull request"
    p1, head = parents
    if not before or set(before) == {"0"} or git("rev-parse", before).stdout.strip() != p1:
        return None, f"the push is not one merge onto {before[:9] or '(no base)'} (first parent {p1[:9]})"
    if git("merge-base", "--is-ancestor", p1, head).returncode != 0:
        return None, f"the PR head {head[:9]} did not contain main {p1[:9]} (its run tested another tree)"
    t_after = git("rev-parse", f"{after}^{{tree}}").stdout.strip()
    t_head = git("rev-parse", f"{head}^{{tree}}").stdout.strip()
    if not t_after or t_after != t_head:
        return None, f"the tree of {after[:9]} differs from the PR head {head[:9]}'s"
    return head, f"tree of {after[:9]} = tree of the PR head {head[:9]}"


def passed_run(head: str, repo: str, token: str, get=api) -> tuple[int | None, str]:
    """(the id of a successful fw-ci pull_request run of `head`, or None; why)."""
    q = urllib.parse.urlencode({"head_sha": head, "event": "pull_request", "status": "success", "per_page": 20})
    try:
        runs = get(f"/repos/{repo}/actions/workflows/{WORKFLOW}/runs?{q}", token).get("workflow_runs", [])
    except Exception as e:  # noqa: BLE001  (no answer: run)
        return None, f"GitHub API: {e}"
    for run in runs:
        if run.get("head_sha") != head or run.get("event") != "pull_request" or run.get("conclusion") != "success":
            continue
        try:
            jobs = get(f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100", token).get("jobs", [])
        except Exception as e:  # noqa: BLE001
            return None, f"GitHub API (jobs of run {run['id']}): {e}"
        res = {j.get("name"): j.get("conclusion") for j in jobs}
        if all(res.get(n) == "success" for n in REQUIRED_JOBS):
            return run["id"], f"fw-ci run {run['id']} passed on it ({', '.join(REQUIRED_JOBS)}: success)"
    return None, f"no successful fw-ci pull_request run of {head[:9]} with {' and '.join(REQUIRED_JOBS)} passed"


def check(before: str, after: str, repo: str, token: str, get=api) -> dict:
    head, why = tree_check(before, after)
    if head is None:
        return {"tested": False, "why": why}
    if not repo or not token:
        return {"tested": False, "why": "no GITHUB_REPOSITORY / GITHUB_TOKEN", "pr_head": head}
    run, why2 = passed_run(head, repo, token, get)
    return {"tested": run is not None, "why": f"{why}; {why2}", "pr_head": head, "run": run}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    res = check(argv[0], argv[1], os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GITHUB_TOKEN", ""))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
