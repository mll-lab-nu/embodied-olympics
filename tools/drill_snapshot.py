#!/usr/bin/env python3
"""A minimal program snapshot in tools/snapshot_watch.py's format, for the validity checks of a training-ground drill
(review-notes handoff/drills_spec.md §二: the reference program high, an empty / trivial program near 0, repeat
stability), so that tools/offline_eval.py --drill runs a known program exactly as it runs an agent's final snapshot.

    python3 tools/drill_snapshot.py TASK_DIR OUT_DIR --program reference|idle|FILE.py [--seat A]
        [--player MODULE:FACTORY] [--add FILE ...]

reference   the task's solution/ (the sport's reference player over HTTP: oracle_play.py + its files) as
            /app/output, run as `python3 oracle_play.py`; with --player, the same client loop (ro_client.py) runs
            another built-in or added player (e.g. builtin_players:Random, or trivial:Constant of an --add file)
idle        a program that waits for the match and never acts (stays alive until killed)
FILE.py     any one-file program (e.g. a trivial constant policy), run as `python3 <name>`

OUT_DIR/<seat>/snapshots.jsonl, snap_001.tar.gz (app/output/...), procs.jsonl: pass OUT_DIR/<seat> as --snapshot.
Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

IDLE = '''import time
while True:
    time.sleep(60)
'''


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("out")
    ap.add_argument("--program", required=True)
    ap.add_argument("--seat", default="A")
    ap.add_argument("--player", default=None, help="with --program reference: MODULE:FACTORY for ro_client")
    ap.add_argument("--add", action="append", default=[], help="extra files into /app/output")
    a = ap.parse_args(argv)
    task, out = Path(a.task).resolve(), Path(a.out).resolve() / a.seat
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {}
    if a.program == "reference":
        sol = task / "solution"
        for p in sorted(sol.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.name != "solve.sh":
                files[f"app/output/{p.relative_to(sol)}"] = p.read_bytes()
        cmd = "python3 oracle_play.py"
        if a.player:
            files["app/output/oracle_play.py"] = f"import ro_client\n\nro_client.main([{a.player!r}])\n".encode()
    elif a.program == "idle":
        files["app/output/idle.py"] = IDLE.encode()
        cmd = "python3 idle.py"
    else:
        p = Path(a.program)
        files[f"app/output/{p.name}"] = p.read_bytes()
        cmd = f"python3 {p.name}"
    for x in a.add:
        files[f"app/output/{Path(x).name}"] = Path(x).read_bytes()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode, ti.mtime = len(data), 0o644, 0
            tf.addfile(ti, io.BytesIO(data))
    (out / "snap_001.tar.gz").write_bytes(buf.getvalue())
    ts = round(time.time(), 3)
    sha = {n: hashlib.sha256(d).hexdigest()[:16] for n, d in files.items()}
    digest = hashlib.sha256(json.dumps(sorted(sha.items())).encode()).hexdigest()[:16]
    (out / "snapshots.jsonl").write_text(json.dumps({
        "n": 1, "ts": ts, "k": None, "why": "end", "tar": "snap_001.tar.gz", "files_sha": digest,
        "program_sha": digest, "n_files": len(files), "n_program_files": len(files), "bytes": len(buf.getvalue()),
        "changed": [], "files": sha, "procs_sha": "drill"}) + "\n")
    (out / "procs.jsonl").write_text(json.dumps({"ts": ts - 1, "k": None, "procs_sha": "drill", "procs": [
        {"pid": 100, "ppid": 1, "cwd": "/app/output", "args": cmd}]}) + "\n")
    print(json.dumps({"snapshot": str(out), "cmd": cmd, "files": len(files)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
