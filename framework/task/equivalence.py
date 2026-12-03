"""Equivalence certificates between two releases of one Task (decided 10-20: results of two
releases are merged only when the new release replays every golden case bit-identically and passes the conformance
tests; otherwise it is a new evaluation version and the boards are kept apart).

    python3 -m framework.task.equivalence certify OLD_TASK_DIR NEW_TASK_DIR [--conformance RESULT.json]
                                                  [--out CERT.json] [--jobs N]
    python3 -m framework.task.equivalence golden OLD_TASKS NEW_TASKS [--sports a,b] [--jobs N] [--out DIR]
        every sport's golden cases through one task of each sport (the first task directory of the sport present in
        both roots; the simulator directory is the sport's, whichever task): a table, and one certificate per sport

Both directories are generated packages (the old one e.g. from a worktree at the old release's commit). Every golden
case of the sport (sports/<sport>/golden/<case>/: episode.jsonl[.gz] + expected.json) is replayed in a fresh process
through each package's own simulator directory, in that package's pinned official image (its lock), without network
and with bounded resources; the replays must agree field by field with each other (replay_check.json: state_sha,
commands_sha, scores, winner, k, steps, ...) and with the recorded result (expected.json). The conformance result
is a file the conformance run wrote ({"suite": "...", "result": "pass" | "fail"}); without it the certificate is
"incomplete". The certificate (schema eo-task-equivalence/1) is what `python3 -m framework.task.release freeze
NEW_TASK_DIR --equivalence CERT.json` records in the new release's equivalence.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .release import task_release

SCHEMA = "eo-task-equivalence/1"
REPO = Path(__file__).resolve().parents[2]
EXPECT_KEYS = ("state_sha", "scores", "winner", "k")
COMPARE_SKIP = ("wall_s", "elapsed_s", "duration_s")   # wall-clock timing, never behaviour


def golden_cases(sport: str) -> list[Path]:
    root = REPO / "sports" / sport / "golden"
    return sorted(p for p in root.glob("*/") if (p / "expected.json").is_file()) if root.is_dir() else []


def _docker_limits(sport: str) -> list[str]:
    sys.path.insert(0, str(REPO / "tools"))
    import docker_limits  # noqa: E402
    return docker_limits.args(sport)


def replay(sport: str, sim: Path, image: str, case: Path, work: Path, tag: str) -> dict:
    """Replay one golden case through `sim` in `image`; -> replay_check.json (or {"error"})."""
    ep = work / f"{tag}-{case.name}"
    ep.mkdir(parents=True, exist_ok=True)
    src = case / "episode.jsonl"
    if src.exists():
        shutil.copy2(src, ep / "episode.jsonl")
    else:
        with gzip.open(case / "episode.jsonl.gz", "rb") as f:
            (ep / "episode.jsonl").write_bytes(f.read())
    name = f"eo-equiv-{sport}-{tag}-{case.name}-{os.getpid()}"[:120]
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", *_docker_limits(sport), "--cpus", "2",
           "-v", f"{sim}:/srv:ro", "-v", f"{ep}:/ep", "-w", "/srv", "-e", "MUJOCO_GL=osmesa",
           "-e", "PYOPENGL_PLATFORM=osmesa", "--user", f"{os.getuid()}:{os.getgid()}", image,
           "sh", "-c", "python3 -m core.episode /srv/sport/plugin.py /ep"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=float(os.environ.get("RO_CHECK_TIMEOUT_S", 3600)))
    rc = ep / "replay_check.json"
    if r.returncode != 0 or not rc.is_file():
        return {"error": (r.stderr or r.stdout)[-800:] or f"exit {r.returncode}"}
    return json.loads(rc.read_text())


def _behaviour(rc: dict) -> dict:
    return {k: v for k, v in rc.items() if k not in COMPARE_SKIP}


def identity(pkg: Path, image_of_new: str) -> tuple[dict, str]:
    """(release identity, official image) of a package; a package from before gen-2 (no lock) is "legacy": its
    identity is its simulator directory's digest and it replays in the new release's image."""
    from . import canon
    if (pkg / "manifest.lock.json").is_file():
        lock = json.loads((pkg / "manifest.lock.json").read_text())
        return task_release(pkg), lock["artifacts"]["official_runtime"]["digest"]
    return ({"task_key": None, "release": "legacy:" + canon.digest_tree(pkg / "environment" / "sim")},
            image_of_new)


def certify(old: Path, new: Path, conformance: dict | None = None, jobs: int = 4) -> dict:
    old, new = Path(old), Path(new)
    b = task_release(new)
    new_img = json.loads((new / "manifest.lock.json").read_text())["artifacts"]["official_runtime"]["digest"]
    a, old_img = identity(old, new_img)
    if a["task_key"] not in (None, b["task_key"]):
        raise ValueError(f"two different tasks: {a['task_key']} and {b['task_key']}")
    ts = json.loads((new / "taskspec.json").read_text())
    sport = ts["sport"]
    img = {old: old_img, new: new_img}
    cases = golden_cases(sport)
    rows = []
    with tempfile.TemporaryDirectory(prefix="eo-equiv-") as tmp, cf.ThreadPoolExecutor(jobs) as pool:
        futs = {(c.name, tag): pool.submit(replay, sport, (p / "environment" / "sim").resolve(), img[p], c,
                                           Path(tmp), tag)
                for c in cases for tag, p in (("old", old), ("new", new))}
        for c in cases:
            ro, rn = futs[(c.name, "old")].result(), futs[(c.name, "new")].result()
            want = json.loads((c / "expected.json").read_text())["expect"]
            diff = {}
            if "error" in ro or "error" in rn:
                diff["error"] = {"old": ro.get("error"), "new": rn.get("error")}
            else:
                bo, bn = _behaviour(ro), _behaviour(rn)
                diff.update({k: {"old": bo.get(k), "new": bn.get(k)} for k in sorted(set(bo) | set(bn))
                             if bo.get(k) != bn.get(k)})
                diff.update({f"expected.{k}": {"want": want[k], "new": rn.get(k)} for k in want
                             if k in EXPECT_KEYS and rn.get(k) != want[k]})
            rows.append({"case": c.name, "identical": not diff, "diff": diff,
                         "state_sha": (rn.get("state_sha") or "")[:16]})
    golden = {"cases": len(rows), "identical": sum(r["identical"] for r in rows)}
    conf = None
    if conformance is not None:
        conf = {"suite": str(conformance.get("suite", "?")), "result": conformance.get("result", "fail")}
    if golden["cases"] == 0 or a["release"].startswith("legacy:"):
        verdict = ("incomplete" if golden["cases"] == 0 or golden["identical"] == golden["cases"]
                   else "not_equivalent")             # a legacy package has no release to certify against
    elif golden["identical"] != golden["cases"] or (conf is not None and conf["result"] != "pass"):
        verdict = "not_equivalent"
    elif conf is None:
        verdict = "incomplete"
    else:
        verdict = "equivalent"
    return {"schema": SCHEMA, "task_key": b["task_key"], "old": a["release"], "new": b["release"], "sport": sport,
            "images": {"old": img[old], "new": img[new]}, "golden": golden, "conformance": conf, "verdict": verdict,
            "cases": rows}


def golden_all(old_root: Path, new_root: Path, sports=None, jobs: int = 4, out: Path | None = None) -> list[dict]:
    """certify for one task of every sport (paired by directory name)."""
    rows = []
    for new in sorted(p for p in Path(new_root).glob("*/") if (p / "taskspec.json").is_file()
                      and not p.name.startswith(".")):
        sport = json.loads((new / "taskspec.json").read_text())["sport"]
        old = Path(old_root) / new.name
        if any(r["sport"] == sport for r in rows) or (sports and sport not in sports) or not old.is_dir():
            continue
        if not golden_cases(sport):
            continue
        cert = certify(old, new, None, jobs)
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{sport}.json").write_text(json.dumps(cert, indent=1, sort_keys=True) + "\n")
        rows.append({"sport": sport, "task": new.name, **cert["golden"], "old": cert["old"], "new": cert["new"],
                     "failed": [r["case"] for r in cert["cases"] if not r["identical"]]})
        print(f"{sport:16s} {cert['golden']['identical']}/{cert['golden']['cases']} identical"
              + (f"  FAILED {rows[-1]['failed']}" if rows[-1]["failed"] else ""), flush=True)
    return rows


def main(argv) -> int:
    if argv[:1] == ["golden"] and len(argv) >= 3:
        rest = argv[3:]
        opt = (lambda name, default=None: rest[rest.index(name) + 1] if name in rest else default)
        sports = set(opt("--sports").split(",")) if opt("--sports") else None
        rows = golden_all(Path(argv[1]), Path(argv[2]), sports, int(opt("--jobs", 4)),
                          Path(opt("--out")) if opt("--out") else None)
        n, ok = sum(r["cases"] for r in rows), sum(r["identical"] for r in rows)
        print(f"golden: {ok}/{n} cases bit-identical over {len(rows)} sport(s)")
        return 0 if ok == n else 1
    if not argv or argv[0] in ("-h", "--help") or argv[0] != "certify" or len(argv) < 3:
        print(__doc__)
        return 0 if argv[:1] in (["-h"], ["--help"]) else 2
    rest = argv[3:]

    def opt(name, default=None):
        return rest[rest.index(name) + 1] if name in rest else default
    conf = opt("--conformance")
    cert = certify(Path(argv[1]), Path(argv[2]), json.loads(Path(conf).read_text()) if conf else None,
                   int(opt("--jobs", 4)))
    text = json.dumps(cert, indent=1, sort_keys=True) + "\n"
    if opt("--out"):
        Path(opt("--out")).write_text(text)
    print(f"{cert['task_key']}: golden {cert['golden']['identical']}/{cert['golden']['cases']} identical, conformance "
          f"{(cert['conformance'] or {}).get('result', 'not given')} -> {cert['verdict']}")
    for r in cert["cases"]:
        if not r["identical"]:
            print(f"  {r['case']}: {json.dumps(r['diff'])[:400]}")
    return 0 if cert["verdict"] == "equivalent" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
