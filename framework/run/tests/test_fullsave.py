#!/usr/bin/env python3
"""Tests of "save everything" (Chi 11-05; framework/run/fscapture.py, framework/run/fullsave.py) on FAKE seats (no docker,
no model): the seat filesystem capture from a directory tree (the apptainer node) and from a `docker cp` tar stream (the
docker backends) leaves every credential path out and records it, flags credential-looking names and key patterns,
writes the tarball, listing and manifest (sha256 of the tarball); over the cap it skips the reproducible caches only;
a gzip capture is recompressed to zstd; the Runner's finalize recompresses a gzip raw log (a cut last member too) and
checks the practice journal's chain; the settings follow the fixture kind and the options; the compose backend's
collect step captures each seat and copies its practice journal; the apptainer job maps each root to the node.

    python3 framework/run/tests/test_fullsave.py        (python >= 3.10; standard library + the zstd binary)
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.run import evidence, fscapture, fullsave  # noqa: E402

HOME = "/home/player"
CREDS = [f"{HOME}/.codex/auth.json", f"{HOME}/.claude/.credentials.json", f"{HOME}/.claude.json", f"{HOME}/.env",
         f"{HOME}/work/deploy.env", f"{HOME}/.gemini/oauth_creds.json", f"{HOME}/.ssh/id_ed25519",
         f"{HOME}/.kimi-code/credentials", f"{HOME}/.gemini/antigravity-cli/antigravity-oauth-token",
         "/tmp/codex-home/auth.json", f"{HOME}/.config/eo/credentials.toml", f"{HOME}/adapter/secret-login.txt"]
KEEP = [f"{HOME}/notes.md", f"{HOME}/work/train.py", f"{HOME}/.claude/projects/p/s.jsonl", "/tmp/run/log.txt",
        "/tmp/codex-home/sessions/r.jsonl", f"{HOME}/my_token_notes.txt", f"{HOME}/leaky.py"]
CACHE = [f"{HOME}/.cache/pip/wheels/big.whl", f"{HOME}/.npm/_cacache/x.bin"]
FAKE_KEY = "sk-ant-api03-" + "Ab3dE5gH7jK9mN1pQ3sT5vX7zA9bC1dE3fG5hJ7kL9"


def build_tree(root: Path) -> None:
    """A fake seat filesystem under root (root/tmp, root/home/player)."""
    for p in CREDS + KEEP:
        f = root / p.lstrip("/")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("content of " + p + "\n")
    (root / f"{HOME}/leaky.py".lstrip("/")).write_text(f'KEY = "{FAKE_KEY}"\n')
    for p in CACHE:
        f = root / p.lstrip("/")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(os.urandom(300_000))           # incompressible: pushes the capture over a small cap
    (root / "home/player/link_to_notes").symlink_to("notes.md")
    os.link(root / "home/player/notes.md", root / "home/player/notes_hard.md")
    os.mkfifo(root / "tmp/a_fifo")


def members(tarball: str) -> dict:
    if tarball.endswith(".zst"):
        data = subprocess.run(["zstd", "-dc", tarball], capture_output=True, check=True).stdout
        tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:")
    else:
        tf = tarfile.open(tarball, mode="r:gz")
    out = {}
    with tf:
        for m in tf:
            out["/" + m.name] = tf.extractfile(m).read() if m.isfile() else m.type
    return out


def docker_stream(root: Path, seat_root: str) -> bytes:
    """What `docker cp <cid>:<seat_root> -` gives: a tar whose members are named after the root's last component."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        tf.add(root / seat_root.lstrip("/"), arcname=os.path.basename(seat_root.rstrip("/")))
    return buf.getvalue()


class Capture(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.mkdtemp()
        self.root = Path(self.td) / "seat"
        build_tree(self.root)
        self.out = Path(self.td) / "out"

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)

    def spec(self, **kw):
        exc, skip = fullsave.adapter_paths()          # as the Runner builds it: every adapter's login files
        self.assertIn("$HOME/.claude.json", exc)
        return fscapture.rules(HOME, exclude=["$HOME/adapter/secret-login.txt"] + exc, skip=["$HOME/.npm"] + skip, **kw)

    def check_capture(self, man, out):
        tb = str(out / man["tarball"])
        self.assertTrue(man["tarball"].startswith("fs.tar."))
        self.assertEqual(man["sha256"], hashlib.sha256(Path(tb).read_bytes()).hexdigest())
        got = members(tb)
        listing = (out / "listing.tsv").read_text()
        for p in CREDS:
            self.assertNotIn(p, got, p)
            self.assertNotIn(p + "\t", listing, p)
            self.assertTrue(any(p == x[0] or p.startswith(x[0] + "/") for x in man["excluded"]["paths"]), p)
        for p in KEEP:
            self.assertIn(p, got, p)
            self.assertIn(p + "\t", listing)
        self.assertNotIn(b"content of " + CREDS[0].encode(), b"".join(v for v in got.values() if isinstance(v, bytes)))
        self.assertIn(f"{HOME}/my_token_notes.txt", man["suspect_names"])
        self.assertIn({"path": f"{HOME}/leaky.py", "pattern": "anthropic_key", "count": 1}, man["secret_findings"])
        self.assertIn(f"{HOME}/link_to_notes", got)
        return got

    def test_dir_source(self):
        spec = self.spec()
        srcs = [(r, "dir", str(self.root / r.lstrip("/"))) for r in spec["roots"]]
        man = fscapture.capture(srcs, str(self.out), spec, seat="A")
        got = self.check_capture(man, self.out)
        self.assertEqual(man["roots_found"], ["/tmp", HOME])          # /var/log/ro_practice: absent
        self.assertIn(["/tmp/a_fifo", "special file"], man["special"])
        self.assertEqual(got[f"{HOME}/notes_hard.md"], tarfile.LNKTYPE)
        self.assertFalse(man["over_cap"])
        self.assertIsNone(man["skipped"])
        self.assertTrue(all(p in got for p in CACHE))                  # under the cap: the caches stay

    def test_docker_stream(self):
        spec = self.spec()
        streams = {r: docker_stream(self.root, r) for r in ("/tmp", HOME)}
        srcs = [(r, "tar", (lambda b=streams.get(r): io.BytesIO(b) if b else None)) for r in spec["roots"]]
        man = fscapture.capture(srcs, str(self.out), spec, seat="B")
        self.check_capture(man, self.out)
        self.assertEqual(man["roots_found"], ["/tmp", HOME])

    def test_cap_skips_caches_only(self):
        spec = self.spec(cap=200_000)
        srcs = [(r, "dir", str(self.root / r.lstrip("/"))) for r in spec["roots"]]
        man = fscapture.capture(srcs, str(self.out), spec, seat="A")
        got = self.check_capture(man, self.out)
        self.assertTrue(all(p not in got for p in CACHE))
        self.assertEqual(man["skipped"]["files"], 2)
        self.assertEqual(sorted(man["skipped"]["paths"]), sorted(CACHE))
        self.assertIn(f"{HOME}/.npm", man["skipped"]["patterns"])
        self.assertFalse(man["over_cap"])
        man = fscapture.capture(srcs, str(self.out), self.spec(cap=10), seat="A")   # still over: kept whole
        self.assertTrue(man["over_cap"])
        self.check_capture(man, self.out)

    def test_gzip_then_zstd(self):
        spec = self.spec()
        srcs = [(r, "dir", str(self.root / r.lstrip("/"))) for r in spec["roots"]]
        man = fscapture.capture(srcs, str(self.out), spec, seat="A", kind="gzip")
        self.assertEqual(man["tarball"], "fs.tar.gz")
        before = members(str(self.out / "fs.tar.gz"))
        man2 = fscapture.finalize_capture(str(self.out))
        self.assertEqual(man2["tarball"], "fs.tar.zst")
        self.assertFalse((self.out / "fs.tar.gz").exists())
        self.assertEqual(json.loads((self.out / "manifest.json").read_text())["sha256"],
                         hashlib.sha256((self.out / "fs.tar.zst").read_bytes()).hexdigest())
        self.assertEqual(members(str(self.out / "fs.tar.zst")), before)

    def test_node_cli(self):
        spec = self.spec()
        sp = Path(self.td) / "spec.json"
        sp.write_text(json.dumps(spec))
        r = subprocess.run([sys.executable, str(REPO / "framework/run/fscapture.py"), str(sp), str(self.out), "A",
                            f"/tmp={self.root / 'tmp'}", f"{HOME}={self.root / 'home/player'}"],
                           capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(r.stdout.splitlines()[-1])["over_cap"], False)
        self.check_capture(json.loads((self.out / "manifest.json").read_text()), self.out)


class Finalize(unittest.TestCase):
    def test_raw_and_practice(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "world").mkdir()
            lines = [json.dumps({"seq": i, "request": {"body": {"x": "y" * 1000}}}).encode() + b"\n" for i in range(5)]
            raw = b"".join(gzip.compress(x, 1) for x in lines)
            (run / "world" / "think_raw_A.jsonl.gz").write_bytes(raw + gzip.compress(b"cut", 1)[:-6])   # a cut tail
            sys.path.insert(0, str(REPO))
            import importlib.util
            spec = importlib.util.spec_from_file_location("plog", REPO / "core" / "practicelog.py")
            plog = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(plog)
            jp = run / "world" / "practice_A.jsonl"
            j = plog.Journal(str(jp), "A")
            j.start(opponents=["none"])
            j.new({"seed": 3, "opponent": "none"}, 200, {"id": "w1", "seats": ["A"]})
            j.end("w1", "close")
            rep = fullsave.finalize(run, None, {"think_raw": True})
            zst = run / "world" / "think_raw_A.jsonl.zst"
            self.assertTrue(zst.is_file())
            self.assertFalse((run / "world" / "think_raw_A.jsonl.gz").exists())
            self.assertTrue((run / "world" / "think_raw_A.jsonl.gz.cut").exists())   # the cut tail kept apart
            out = subprocess.run(["zstd", "-dc", "--long=27", str(zst)], capture_output=True, check=True).stdout
            self.assertEqual(out, b"".join(lines))
            self.assertTrue(rep["think_raw"]["A"]["truncated_tail"])
            self.assertTrue(rep["practice"]["A"]["chain"]["ok"])
            self.assertTrue((run / "platform" / "fullsave.json").is_file())
            ev = {i["name"]: i for i in evidence.collect_items(run)}
            self.assertIn("gateway.A.raw", ev)
            self.assertIn("practice.A", ev)

    def test_settings(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EO_SAVE_EVERYTHING", None)
            s = fullsave.settings({"kind": "official"}, {})
            self.assertTrue(s["fs_capture"] and s["think_raw"] and s["practice_log"])
            self.assertEqual(s["fs_cap"], 5 * 10 ** 9)
            s = fullsave.settings({"kind": "dev"}, {})
            self.assertFalse(s["fs_capture"] or s["think_raw"])
            self.assertTrue(s["practice_log"])
            s = fullsave.settings({"kind": "dev"}, {"save_everything": True, "think_raw": False,
                                                    "fs_capture_cap": "1GB"})
            self.assertTrue(s["fs_capture"])
            self.assertFalse(s["think_raw"])
            self.assertEqual(s["fs_cap"], 1 << 30)
            os.environ["EO_SAVE_EVERYTHING"] = "0"
            self.assertFalse(fullsave.settings({"kind": "official"}, {})["fs_capture"])
            os.environ.pop("EO_SAVE_EVERYTHING")

    def test_evidence_names(self):
        self.assertEqual(evidence.classify("world/think_raw_B.jsonl.zst")[0], "gateway.B.raw")
        self.assertEqual(evidence.classify("world/practice_B.jsonl")[0], "practice.B")
        self.assertEqual(evidence.classify("seats/B/fs_capture/fs.tar.zst")[0], "seat.B.fs_capture:fs.tar.zst")


class Backends(unittest.TestCase):
    def test_compose_collect_step(self):
        from framework.backends.base import EventLog
        from framework.backends.compose import ComposeBackend
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "seat"
            build_tree(root)
            run = Path(td) / "run"
            streams = {r: docker_stream(root, r) for r in ("/tmp", HOME)}

            class Proj:
                copied = []

                def cid(self, svc):
                    return "cid-" + svc

                def cp_out(self, svc, src, dst):
                    self.copied.append((svc, src))
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(json.dumps({"op": "start"}) + "\n")
                    return True
            plan = SimpleNamespace(entries={"A": object()}, save=fullsave.settings({"kind": "official"}, {}),
                                   snapshot_paths={"A": {"exclude": ["$HOME/adapter/secret-login.txt"]}},
                                   task=SimpleNamespace(services={"A": "seat_a"}, seats=["A"], path=Path(td)))
            h = SimpleNamespace(plan=plan, p=Proj(), seat_svc={"A": "seat_a"}, homes={"A": HOME}, inspected={},
                                events=EventLog(run / "platform" / "events.jsonl"))
            with mock.patch("framework.backends.compose._seat_group", return_value=["seat_a", "practice_a"]), \
                    mock.patch.object(fscapture, "tar_stream",
                                      lambda cid, r: (lambda: io.BytesIO(streams[r]) if r in streams else None)):
                ComposeBackend._fullsave(ComposeBackend.__new__(ComposeBackend), h, run)
            self.assertEqual(Proj.copied, [("practice_a", fullsave.PRACTICE_JOURNAL)])
            self.assertTrue((run / "world" / "practice_A.jsonl").is_file())
            man = json.loads((run / "seats/A/fs_capture/manifest.json").read_text())
            got = members(str(run / "seats/A/fs_capture" / man["tarball"]))
            self.assertTrue(all(p not in got for p in CREDS) and all(p in got for p in KEEP))
            self.assertIn("fs_capture", [e["ev"] for e in h.events.rows])

    def test_apptainer_job_maps_roots(self):
        from framework.backends.apptainer import ApptainerBackend
        plan = SimpleNamespace(entries={"A": object()}, save=fullsave.settings({"kind": "official"}, {}),
                               snapshot_paths={}, task=SimpleNamespace(services={"A": "seat_a"}))
        cont = {"sim": SimpleNamespace(name="sim", role="world", seat=None),
                "seat_a": SimpleNamespace(name="seat_a", role="seat", seat="A", home=("x", HOME)),
                "practice_a": SimpleNamespace(name="practice_a", role="sidecar", seat="A"),
                "practice_player_a": SimpleNamespace(name="practice_player_a", role="sidecar", seat="A")}
        h = SimpleNamespace(plan=plan, bundle=SimpleNamespace(job={}, containers=cont))
        be = ApptainerBackend.__new__(ApptainerBackend)
        be._fullsave_job(h)
        row = h.bundle.job["fullsave"]["seats"]["A"]
        self.assertEqual(dict(row["roots"]), {"/tmp": "$NT/work/seat_a/tmp", HOME: "$R/seats/A/home",
                                              "/var/log/ro_practice": "$R/seats/A/fs/var/log/ro_practice"})
        self.assertEqual(row["practice"], "$NT/work/practice_a/tmp/eo_practice/journal.jsonl")
        self.assertIn(f"{HOME}/.codex/auth.json", row["spec"]["deny_paths"])

    def test_apptainer_node_step(self):
        """jobctl.py's fullsave step on a fake node: the capture from the seat's bind directories and the practice
        journal from its practice service's scratch, status/fullsave.json at the end."""
        node = REPO / "framework" / "backends" / "apptainer_node"
        with tempfile.TemporaryDirectory() as td:
            R, NT = Path(td) / "R", Path(td) / "nt"
            build_tree(Path(td) / "seat")
            (R / "ctl").mkdir(parents=True)
            (R / "status").mkdir()
            for f in ("jobctl.py", "relay.py"):
                shutil.copy2(node / f, R / "ctl" / f)
            shutil.copy2(REPO / "framework" / "run" / "fscapture.py", R / "ctl" / "fscapture.py")
            nt = NT / "eo-x"
            (nt / "work" / "seat_a").mkdir(parents=True)
            (R / "seats" / "A").mkdir(parents=True)
            shutil.move(str(Path(td) / "seat" / "tmp"), str(nt / "work" / "seat_a" / "tmp"))      # the bind dirs
            shutil.move(str(Path(td) / "seat" / "home" / "player"), str(R / "seats" / "A" / "home"))
            (nt / "work" / "practice_a" / "tmp" / "eo_practice").mkdir(parents=True)
            (nt / "work" / "practice_a" / "tmp" / "eo_practice" / "journal.jsonl").write_text('{"op": "start"}\n')
            spec = fullsave.seat_spec(SimpleNamespace(save=fullsave.settings({"kind": "official"}, {}),
                                                      snapshot_paths={}), "A", HOME)
            job = {"slug": "x", "node_tmp": str(NT), "steps": [], "fullsave": {"seats": {"A": {
                "spec": spec, "roots": [["/tmp", "$NT/work/seat_a/tmp"], [HOME, "$R/seats/A/home"]],
                "practice": "$NT/work/practice_a/tmp/eo_practice/journal.jsonl"}}}}
            (R / "job.json").write_text(json.dumps(job))
            r = subprocess.run([sys.executable, "-c", "import sys; sys.argv = ['jobctl.py', sys.argv[1]]; "
                                "sys.path.insert(0, sys.argv[1] + '/ctl'); import jobctl; jobctl.fullsave(wait=True)",
                                str(R)], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            st = json.loads((R / "status" / "fullsave.json").read_text())
            self.assertIn("fs_capture", st["seats"]["A"])
            self.assertTrue((R / "fullsave" / "practice" / "practice_A.jsonl").is_file())
            man = json.loads((R / "fullsave" / "fs" / "A" / "manifest.json").read_text())
            got = members(str(R / "fullsave" / "fs" / "A" / man["tarball"]))
            self.assertEqual([p for p in CREDS if p in got], [f"{HOME}/adapter/secret-login.txt"])   # no Entry here
            self.assertEqual([p for p in KEEP if p not in got], [])


if __name__ == "__main__":
    if not shutil.which("zstd"):
        sys.exit("needs the zstd binary")
    unittest.main(verbosity=1)
