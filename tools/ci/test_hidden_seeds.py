"""check-hidden-seeds.sh catches a private seed set of any schema version (found in review: the check looked for
"ro-hidden-seeds-private/1" while core/seeds.py writes "/2", so a committed private set passed). Every set here is made
up (fake seed numbers, fake salts) in a temporary git work tree; no real seed is read or written.
    python3 tools/ci/test_hidden_seeds.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHECK = REPO / "tools/ci/check-hidden-seeds.sh"
sys.path.insert(0, str(REPO))
from core.seeds import PRIVATE  # noqa: E402

FAKE = {"sport": "fakesport", "created": "2000-01-01",
        "cells": {"duel": [{"seed": 123456, "salt": "0" * 32}, {"seed": 654321, "salt": "f" * 32}]}}


def run(files: dict) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["git", "init", "-q", d], check=True)
        for name, obj in files.items():
            p = Path(d) / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(obj))
        return subprocess.run(["bash", str(CHECK), d], capture_output=True, text=True)


def main():
    family = PRIVATE.rsplit("/", 1)[0]
    for version in sorted({"1", "2", "3", PRIVATE.rsplit("/", 1)[1]}):
        schema = f"{family}/{version}"
        r = run({"somewhere/deep/fakesport.json": {"schema": schema, **FAKE}})
        assert r.returncode == 1, (schema, r.stdout, r.stderr)
        assert "FAIL [hidden seeds] somewhere/deep/fakesport.json" in r.stdout, (schema, r.stdout)
        assert "123456" not in r.stdout + r.stderr, "the check must not print seeds"
        print(f"ok: a private set of schema {schema} fails the check")
    r = run({"public.json": {"schema": PRIVATE.replace("private", "public"), "sport": "fakesport"},
             "other.json": {"schema": "ro-hidden-seeds/1"}, "list.json": [1, 2, 3]})
    assert r.returncode == 0, (r.stdout, r.stderr)
    print("ok: public commitments and other JSON pass")
    import importlib.util  # noqa: PLC0415
    spec = importlib.util.spec_from_file_location("tools_seeds", REPO / "tools/seeds.py")
    tools_seeds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tools_seeds)
    for bad in ({"duel": [1, 2, 3]}, {"duel": [123456], "solo/L1": [9101]}, {"duel": [1000002]}):
        why = tools_seeds.given_problem(bad)
        assert why and "hidden seeds are in" in why, (bad, why)
        assert not any(str(x) in why for v in bad.values() for x in v if x > 99), "never echo a seed"
    assert "public seeds" in (tools_seeds.given_problem({"duel": [123456, 234567]}, [234567]) or "")
    assert tools_seeds.given_problem({"duel": [123456, 234567]}, [1, 2, 3]) is None
    print("ok: tools/seeds.py new --from refuses dev, diagnostic, practice and public seeds")
    calibration_pool(tools_seeds)
    add_cell(tools_seeds)
    resolve_on_a_fresh_clone(tools_seeds)
    replay_check_of_the_docs()
    print("hidden seeds check tests passed")


def resolve_on_a_fresh_clone(ts):
    """`tools/seeds.py resolve tasks/<task> INDEX` on a fresh clone (no generated package, so no tests/contract.json):
    the cell comes from the committed taskspec.json, the same one the package's contract gives."""
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    task = "soccer_ssl-duel-engineer-standard"
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / task
        t.mkdir()
        shutil.copy(REPO / "tasks" / task / "taskspec.json", t)
        sport, cell = ts.task_cell(t, None)
        assert sport == "soccer_ssl" and cell, (sport, cell)
        spec = json.loads((t / "taskspec.json").read_text())
        (t / "tests").mkdir()
        (t / "tests" / "contract.json").write_text(json.dumps({"sport": spec["sport"], "format": spec["format"]}))
        assert ts.task_cell(t, None) == (sport, cell)
        (t / "tests" / "contract.json").unlink()
        r = subprocess.run([sys.executable, str(REPO / "tools/seeds.py"), "resolve", str(t), "0"], capture_output=True,
                           text=True, env={**os.environ, "RO_SEEDS_DIR": str(Path(d) / "none")})
        assert r.returncode == 1 and "needs --cell" not in r.stderr and "not on this host" in r.stderr, r.stderr
    print("ok: tools/seeds.py resolve takes a task directory of a fresh clone (taskspec.json)")


def replay_check_of_the_docs():
    """docs/SEEDS.md section 4 step 3, as written: the comparison reads only the replay's own replay_check.json (the
    published one is not copied into the work directory), fails when the replay wrote none, exits 1 on DIFFERENT."""
    import re  # noqa: PLC0415
    import shlex  # noqa: PLC0415
    text = (REPO / "docs" / "SEEDS.md").read_text()
    block = re.search(r"\*\*3\. Replay the match.*?```bash\n(.*?)```", text, re.S).group(1)
    cp = next(x for x in block.splitlines() if x.startswith("cp -r RUN_DIR/world ep"))
    cmp_ = next(x for x in block.splitlines() if x.startswith("python3 -c 'import json, sys;"))
    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "run"
        (run / "world").mkdir(parents=True)
        (run / "world" / "episode.jsonl").write_text("{}\n")
        (run / "world" / "replay_check.json").write_text(json.dumps({"state_sha": "aaa"}))

        def sh(cmd):
            return subprocess.run(["bash", "-c", cmd.replace("RUN_DIR", shlex.quote(str(run)))], cwd=d,
                                  capture_output=True, text=True)
        assert sh(cp).returncode == 0
        r = sh(cmp_)                                        # the replay failed: no fresh replay_check.json
        assert r.returncode != 0 and "same match" not in r.stdout, (r.stdout, r.stderr)
        for sha, rc, word in (("bbb", 1, "DIFFERENT"), ("aaa", 0, "same match")):
            (Path(d) / "ep" / "replay_check.json").write_text(json.dumps({"state_sha": sha}))
            r = sh(cmp_)
            assert (r.returncode, r.stdout.strip()) == (rc, word), (sha, r.returncode, r.stdout, r.stderr)
    print("ok: docs/SEEDS.md replay check: a failed replay or a different state_sha fails")


TOML = """[sport]
name = "fakesport"

[official]
seeds = [1, 2, 3]
levels = [1, 2]

[formats.match]
seats = ["A"]
opponent = true
levels = [1, 2, 3]

[formats.duel]
seats = ["A", "B"]
"""


def add_cell(ts):
    """tools/seeds.py add: a format added after the set was registered gets its own cell; every other cell keeps its
    seeds, salts and commitments; a cell the set has is refused; the new set goes to --out (the registered file stays
    until the new registration lands); the seeds are never printed. Made-up sport, temporary repo and seeds dir."""
    import contextlib  # noqa: PLC0415
    import io  # noqa: PLC0415
    import os  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        repo, sdir = Path(d) / "repo", Path(d) / "seeds"
        (repo / "sports" / "fakesport").mkdir(parents=True)
        toml = repo / "sports" / "fakesport" / "sport.toml"
        toml.write_text(TOML)
        old_repo, old_env = ts.REPO, os.environ.get("RO_SEEDS_DIR")
        ts.REPO, os.environ["RO_SEEDS_DIR"] = repo, str(sdir)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                assert ts.main(["new", "fakesport", "--count", "4"]) == 0
            before = ts.load_private("fakesport")
            pub0 = json.loads((repo / "sports/fakesport/seed_commitments.json").read_text())
            toml.write_text(toml.read_text() + '\n[formats.heat]\nseats = ["A", "B", "C"]\n')
            pending = Path(d) / "pending" / "fakesport.hidden_seeds.json"
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                assert ts.main(["add", "fakesport", "--counts", "heat=5", "--out", str(pending)]) == 0
                assert ts.main(["check", "fakesport"]) == 1           # the registered file is the old set
                assert ts.main(["check", "fakesport", "--private", str(pending)]) == 0
            assert ts.load_private("fakesport") == before, "the registered file is untouched with --out"
            new = ts.load_private("fakesport", str(pending))
            assert oct(pending.stat().st_mode & 0o777) == "0o600"
            assert {c: new["cells"][c] for c in before["cells"]} == before["cells"]
            assert len(new["cells"]["heat"]) == 5
            pub = json.loads((repo / "sports/fakesport/seed_commitments.json").read_text())
            assert all(pub["cells"][c] == v for c, v in pub0["cells"].items()), "old commitments kept"
            assert pub["counts"]["heat"] == 5 and pub["sha256"] != pub0["sha256"]
            assert '"heat" = 5' in toml.read_text() and pub["sha256"] in toml.read_text()
            flat = [e["seed"] for v in new["cells"].values() for e in v]
            assert len(set(flat)) == len(flat) and not set(flat) & {1, 2, 3}
            assert not any(str(x) in out.getvalue() for x in flat), "never echo a seed"
            try:
                ts.add_cells(new, {"heat": 2})
                raise AssertionError("an existing cell was replaced")
            except ValueError:
                pass
        finally:
            ts.REPO = old_repo
            if old_env is None:
                os.environ.pop("RO_SEEDS_DIR", None)
            else:
                os.environ["RO_SEEDS_DIR"] = old_env
    print("ok: tools/seeds.py add adds a cell and keeps the others")


def calibration_pool(ts):
    """tools/seeds.py --pool calibration in a temporary repository and seeds directory (made-up sport): its own
    private file and commitments, disjoint from the official set, refused where the official set is expected, read
    by tools/check only as world seeds; check-hidden-seeds.sh verifies its registration."""
    import contextlib  # noqa: PLC0415
    import io  # noqa: PLC0415
    import os  # noqa: PLC0415
    from core import seeds as core_seeds  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        repo, sdir = Path(d) / "repo", Path(d) / "seeds"
        (repo / "sports" / "fakesport").mkdir(parents=True)
        (repo / "sports" / "fakesport" / "sport.toml").write_text(TOML)
        old_repo, old_env = ts.REPO, os.environ.get("RO_SEEDS_DIR")
        ts.REPO, os.environ["RO_SEEDS_DIR"] = repo, str(sdir)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                assert ts.main(["new", "fakesport", "--count", "6"]) == 0
                assert ts.calibration_registration("fakesport") is None
                assert ts.main(["new", "fakesport", "--count", "20", "--pool", "calibration"]) == 0
                assert ts.main(["check", "fakesport", "--pool", "calibration"]) == 0
                assert ts.main(["check", "fakesport"]) == 0
            off = ts.load_private("fakesport")
            cal = ts.load_private("fakesport", pool="calibration")
            assert ts.private_path("fakesport", "calibration").name == "fakesport.calibration_seeds.json"
            assert oct(ts.private_path("fakesport", "calibration").stat().st_mode & 0o777) == "0o600"
            assert sorted(cal["cells"]) == ["duel", "match/L1", "match/L2"] and cal["pool"] == "calibration"
            off_seeds = {e["seed"] for v in off["cells"].values() for e in v}
            cal_seeds = {e["seed"] for v in cal["cells"].values() for e in v}
            lo, hi = core_seeds.SEED_RANGE
            assert not off_seeds & cal_seeds, "pools never share a seed"
            assert all(lo <= x <= hi for x in cal_seeds) and not cal_seeds & {1, 2, 3}
            assert not any(str(x) in out.getvalue() for x in off_seeds | cal_seeds), "never echo a seed"
            pub = json.loads((repo / "sports/fakesport" / ts.CALIBRATION_COMMITMENTS).read_text())
            assert pub["pool"] == "calibration" and pub["counts"]["match/L1"] == 20
            assert "calibration" not in (repo / "sports/fakesport/sport.toml").read_text(), "sport.toml unchanged"
            for pool in ("official", "calibration"):          # a set read as the other pool is refused
                other = "calibration" if pool == "official" else "official"
                try:
                    ts.load_private("fakesport", str(ts.private_path("fakesport", other)), pool)
                    raise AssertionError(f"a {other} set read as {pool}")
                except ValueError:
                    pass
            worlds = ts.calibration_worlds("fakesport", "match/L1", 5)
            assert [lab for lab, _ in worlds] == [f"match/L1#{i}" for i in range(5)]
            entries = cal["cells"]["match/L1"][:5]
            assert [w for _, w in worlds] == [core_seeds.world_seed("fakesport", e["seed"], e["salt"]) for e in entries]
            assert all(w >= 1 << 62 for _, w in worlds) and not {w for _, w in worlds} & cal_seeds
            try:                                              # an official resolve never reaches the calibration set
                core_seeds.resolve(cal, "match/L1", 0, ts.registration("fakesport"))
                raise AssertionError("the calibration set resolved as the official one")
            except ValueError:
                pass
            given = Path(d) / "given.json"                   # --from: an official seed in the calibration set
            given.write_text(json.dumps({"duel": [sorted(off_seeds)[0]]}))
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    ts.main(["new", "fakesport", "--pool", "calibration", "--from", str(given), "--force"])
                raise AssertionError("an official seed entered the calibration set")
            except SystemExit as e:
                assert "another seed pool" in str(e) and str(sorted(off_seeds)[0]) not in str(e), e
            for f in ("tools/seeds.py", "core/seeds.py"):        # the check runs the tree's own tools/seeds.py
                (repo / f).parent.mkdir(parents=True, exist_ok=True)
                (repo / f).write_text((REPO / f).read_text())
            (repo / "core" / "__init__.py").write_text("")
            r = subprocess.run(["bash", str(CHECK), str(repo)], capture_output=True, text=True,
                               env={**os.environ, "RO_SEEDS_DIR": str(sdir)})
            assert "1 with a calibration set" in r.stdout, r.stdout
            assert "calibration_commitments.json" not in "".join(l for l in r.stdout.splitlines()
                                                                 if l.startswith("FAIL")), r.stdout
            pub["cells"]["duel"][0] = "0" * 64              # a tampered registration fails
            (repo / "sports/fakesport" / ts.CALIBRATION_COMMITMENTS).write_text(json.dumps(pub))
            try:
                ts.calibration_registration("fakesport")
                raise AssertionError("a tampered calibration registration verified")
            except ValueError:
                pass
        finally:
            ts.REPO = old_repo
            if old_env is None:
                os.environ.pop("RO_SEEDS_DIR", None)
            else:
                os.environ["RO_SEEDS_DIR"] = old_env
    print("ok: tools/seeds.py --pool calibration: own private file and commitments, disjoint, world seeds only")


if __name__ == "__main__":
    main()
