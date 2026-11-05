#!/usr/bin/env python3
"""Tests of the two controller snapshots (core 0.2.38): tools/snapshot_watch.py freezes a seat's files at the match
start and the match end (frozen.json, with the deploys[] history and the link to the deployed version through
output_sha = core/client.py program_sha), and tools/offline_eval.py --at match_start | match_end | both (seed guard,
compare.json arithmetic). No docker: the watcher's container reads are replaced by a fake. python >= 3.11:
    python3 tools/tests/test_evalunit_tools.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import snapshot_watch as sw  # noqa: E402
from core import client  # noqa: E402


def files_of(root: Path, prefix="app/output/") -> dict:
    """{tar path: sha256[:16]} as snapshot_watch records a container's /app/output."""
    return {prefix + str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in root.rglob("*") if p.is_file()}


def test_client_sha_matches_the_client():
    d = Path(tempfile.mkdtemp(prefix="eu-out-"))
    (d / "zz.py").write_text("a\n")
    (d / "b").mkdir()
    (d / "b" / "a.py").write_text("b\n")
    (d / "b" / "c").mkdir()
    (d / "b" / "c" / "k.toml").write_text("k=1\n")
    (d / "a_last.sh").write_text("echo\n")
    (d / "Makefile").write_text("all:\n")
    (d / "views").mkdir()
    (d / "views" / "v.py").write_text("skipped\n")
    (d / "log.txt").write_text("not a program\n")
    (d / "w.npz").write_bytes(b"x")
    want, _ = client.program_sha(str(d), {})
    got = sw.client_sha({**files_of(d), "tmp/other.py": "ffff"})
    assert got == want, (got, want)
    (d / "b" / "a.py").write_text("changed\n")
    assert sw.client_sha(files_of(d)) == client.program_sha(str(d), {})[0] != want


class FakeSeat(sw.Seat):
    """snapshot_watch.Seat whose container is a dict of files that the test changes."""

    def __init__(self, out, files):
        super().__init__("A", "fake", out, ["/app"], 2000, ["A"])
        self.fs = files

    def check(self, k, why=None) -> bool:
        files = dict(self.fs)
        prog = {p: h for p, h in files.items() if self.is_prog(p)}
        sha = sw.digest(files)
        if sw.digest(prog) == self.saved_prog and why is None:
            return True
        self.n += 1
        tar = None
        if sha != self.saved_sha:
            tar = f"snap_{self.n:03d}.tar.gz"
            (self.out / tar).write_text(json.dumps(files))
            self.saved_sha, self.last_tar = sha, tar
        self.saved_prog = sw.digest(prog)
        self.last_row = {"n": self.n, "ts": round(time.time(), 3), "k": k, "why": why or "files", "tar": tar,
                         "program_sha": sw.digest(prog), "output_sha": sw.client_sha(files)}
        self.rows.write(json.dumps(self.last_row) + "\n")
        self.rows.flush()
        return True


def test_watch_freezes_match_start_and_end():
    out = Path(tempfile.mkdtemp(prefix="eu-watch-"))
    ep_file = out / "sim" / "episode.jsonl"
    ep_file.parent.mkdir()
    v1 = {"app/output/play.py": "1111", "app/output/notes.md": "aaaa"}
    v2 = {"app/output/play.py": "2222", "app/output/notes.md": "aaaa"}
    seat = FakeSeat(out / "A", dict(v1))
    sha1, sha2 = sw.client_sha(v1), sw.client_sha(v2)
    now = time.time()
    lines = [{"ev": "header"}, {"ev": "ready", "seat": "A", "k": 0, "ts": now},
             {"ev": "deploy", "seat": "A", "n": 1, "program_sha": sha1, "actor": "program", "first_k": 3, "ts": now},
             {"ev": "match_start", "k": 0, "ts": now}, {"ev": "run", "k": 0, "ts": now}]
    ep_file.write_text("".join(json.dumps(x) + "\n" for x in lines))
    ep = sw.Episode(path=str(ep_file))
    rows = ep.poll()
    assert [r["ev"] for r in rows] == ["ready", "deploy", "match_start"], rows      # one start, not the run row
    for r in rows:
        if r["ev"] == "deploy":
            seat.deploy(r)
        if r["ev"] == "match_start":
            seat.freeze("match_start", r["k"], r["ts"])
    seat.fs.update(v2)                                     # the agent edits during the match
    with ep_file.open("a") as f:
        for x in ({"ev": "run", "k": 30, "ts": now}, {"ev": "deploy", "seat": "A", "n": 2, "program_sha": sha2,
                                                     "actor": "agent", "first_k": 40, "ts": now},
                  {"ev": "end", "k": 90, "ts": now + 5}):
            f.write(json.dumps(x) + "\n")
    rows = ep.poll()
    assert [r["ev"] for r in rows] == ["deploy", "end"], rows
    seat.deploy(rows[0])
    seat.freeze("match_end", 90, now + 5)
    seat.freeze("match_end", 99, None)                     # idempotent
    fz = json.loads((out / "A" / "frozen.json").read_text())
    assert fz["match_start"]["output_sha"] == sha1 and fz["match_start"]["deploy_n"] == 1, fz
    assert fz["match_end"]["output_sha"] == sha2 and fz["match_end"]["deploy_n"] == 2 and fz["match_end"]["k"] == 90
    assert fz["match_start"]["tar"] != fz["match_end"]["tar"]
    assert json.loads((out / "A" / fz["match_start"]["tar"]).read_text()) == v1
    assert json.loads((out / "A" / fz["match_end"]["tar"]).read_text()) == v2
    (ep_file.parent / "final.json").write_text(json.dumps({"phase": "over", "deploys": [
        {"seat": "A", "n": 1, "program_sha": sha1, "effect_k": 4, "acts": 7},
        {"seat": "B", "n": 1, "program_sha": "x"}]}))
    seat.final_deploys(ep.final()["deploys"])
    fz = json.loads((out / "A" / "frozen.json").read_text())
    assert fz["deploys_from"] == "final.json" and [d["seat"] for d in fz["deploys"]] == ["A"]


def test_unchanged_files_point_to_the_last_tar():
    out = Path(tempfile.mkdtemp(prefix="eu-same-"))
    seat = FakeSeat(out / "A", {"app/output/p.py": "1"})
    seat.check(0, "start")
    seat.freeze("match_start", 0, time.time())
    seat.freeze("match_end", 50, time.time())
    fz = json.loads((out / "A" / "frozen.json").read_text())
    assert fz["match_start"]["tar"] == fz["match_end"]["tar"] == "snap_001.tar.gz", fz


def test_offline_eval_at_guards_and_compare():
    import offline_eval as oe
    d = Path(tempfile.mkdtemp(prefix="eu-oe-"))
    for argv, msg in ((["--task", str(d), "--snapshot", str(d), "--seeds", "5,1000003", "--at", "both",
                        "--out", str(d / "o")], "practice-world seeds"),
                      (["--task", str(d), "--snapshot", str(d), "--seeds", "5", "--at", "match_end",
                        "--out", str(d / "o")], "no frozen.json")):
        try:
            oe.main(argv)
        except SystemExit as exc:
            assert msg in str(exc), exc
        else:
            raise AssertionError(argv)
    (d / "frozen.json").write_text(json.dumps({"match_start": {"tar": None}, "match_end": None, "deploys": []}))
    try:
        oe.main(["--task", str(d), "--snapshot", str(d), "--seeds", "5", "--at", "match_start", "--out", str(d / "o")])
    except SystemExit as exc:
        assert "no match_start snapshot" in str(exc)
    assert oe.strip_arg(["--at", "both", "--seeds", "1", "--out=x", "--out", "y"], "--out") == ["--at", "both",
                                                                                              "--seeds", "1"]
    got = oe.compare_pooled({"win_rate": 0.25, "valid": 4, "mean_share": None, "drill": {"all": {"hit_rate": 0.5}}},
                            {"win_rate": 0.75, "valid": 4, "mean_share": 0.6, "drill": {"all": {"hit_rate": 0.4}}})
    assert got == {"win_rate": 0.5, "valid": 0, "drill": {"all": {"hit_rate": -0.1}}}, got


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for name, f in tests:
        try:
            f()
            print(f"ok   {name}")
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
