"""Tests of the practice package (fw-v1, R2): the public module manifest and its import boundary (tools/gen_package.py:
load_manifest, check_boundary, build_sandbox and MANIFEST.json, the transitional cut), the five pilot sports' manifests,
the practice sandbox library on the fixture (core/sandbox.py), the numeric consistency helpers (core/practice.py
numbers_of, numeric_compare, numeric_run) and the package-1 tools' readers (tools/pkg1_audit.py harness markers from
players/adapters.toml, tools/pkg1_leakcheck.py's probe configuration from MANIFEST.json). Run in the sim image:
    docker run --rm --cpus 2 --memory 4g --pids-limit 256 -v $PWD:/w -w /w -e MUJOCO_GL=osmesa \\
        -e PYOPENGL_PLATFORM=osmesa ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_package.py
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import time
import tomllib
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import gen_package as gp  # noqa: E402

from core.sport import MatchConfig, Refused  # noqa: E402

FIXTURE = str(ROOT / "core" / "tests" / "fixture" / "plugin.py")
SPORTS = ROOT / "sports"


@contextlib.contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    os.environ.update({k: str(v) for k, v in kw.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def write(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


PACKAGE = """
[sport]
name = "toy"
[package]
shared_physics = ["plugin.py", "sport.toml", "world.py", "sim/*.py"]
public_practice = ["seat"]
private_official = ["scripted.py", "grade.py", "data/hidden.json"]
lazy_private = ["plugin.py:scripted"]
transitional_cut = ["sim/opponent.py"]
"""
TOY = {
    "sport.toml": PACKAGE,
    "plugin.py": "import world\n\ndef opponent():\n    import scripted\n    return scripted.Team()\n",
    "world.py": "import json\nfrom sim import opponent\n",
    "sim/__init__.py": "",
    "sim/opponent.py": ("import math\n# >>> sandbox-cut: the levels\n# sandbox: LEVELS = {}\nimport scripted\n"
                        "LEVELS = {1: dict(sigma_p=0.0123456789)}\n# <<< sandbox-cut\nclass Body:\n    pass\n"),
    "seat/lib.py": "import math\n",
    "scripted.py": "import world\nclass Team:\n    secret_gain = 0.987654321\n",
    "grade.py": "x = 1\n",
    "data/hidden.json": '{"seeds": [7202]}\n',
    "tests/test_toy.py": "import scripted\n",          # exempt: tests/, golden/, screen/, diag*, README.md
    "golden/case/expected.json": "{}\n",
    "diagnose.py": "import scripted\n",
    "README.md": "toy\n",
}


def toy(tmp: Path, **over) -> tuple[Path, dict]:
    d = write(Path(tmp) / "toy", {**TOY, **over})
    return d, tomllib.loads((d / "sport.toml").read_text())


# ---------------------------------------------------------------------------------------------- the manifest
def test_manifest_groups_and_exempt_files():
    with tempfile.TemporaryDirectory() as tmp:
        d, decl = toy(tmp)
        m = gp.load_manifest(d, decl)
        assert m["groups"] == {"plugin.py": "shared_physics", "sport.toml": "shared_physics", "world.py": "shared_physics",
                               "sim/__init__.py": "shared_physics", "sim/opponent.py": "shared_physics",
                               "seat/lib.py": "public_practice", "scripted.py": "private_official",
                               "grade.py": "private_official", "data/hidden.json": "private_official"}, m["groups"]
        assert m["cut"] == ["sim/opponent.py"] and m["lazy"] == {("plugin.py", "scripted")} and m["unused"] == []
        assert m["warnings"] and "transitional" in m["warnings"][0]
        assert gp.package_sha256(decl) and gp.package_sha256({}) is None


def test_manifest_errors_fail_the_generation():
    with tempfile.TemporaryDirectory() as tmp:
        d, decl = toy(tmp, **{"extra.py": "x = 2\n"})
        try:
            gp.load_manifest(d, decl)
            raise AssertionError("a file in no group passed")
        except gp.ManifestError as e:
            assert "extra.py is in no [package] group" in str(e)
        decl2 = json.loads(json.dumps(decl))
        decl2["package"]["public_practice"].append("grade.py")
        (d / "extra.py").unlink()
        try:
            gp.load_manifest(d, decl2)
            raise AssertionError("a file in two groups passed")
        except gp.ManifestError as e:
            assert "grade.py is in several [package] groups" in str(e)
        decl3 = json.loads(json.dumps(decl))
        decl3["package"]["transitional_cut"] = ["grade.py"]
        try:
            gp.load_manifest(d, decl3)
            raise AssertionError("a private file in transitional_cut passed")
        except gp.ManifestError as e:
            assert "only a public file can be cut" in str(e)
        for bad in ({"package": {"shared_physics": "plugin.py"}}, {"package": {"publik": []}}, {}):
            try:
                gp.load_manifest(d, {"sport": {"name": "toy"}, **bad})
                raise AssertionError(f"accepted {bad}")
            except gp.ManifestError:
                pass


def test_glob_patterns():
    rx = gp._glob_rx
    assert rx("sim/*.py").match("sim/a.py") and not rx("sim/*.py").match("sim/x/a.py")
    assert rx("seat/**").match("seat/lib/a.py") and rx("**/*.json").match("a/b/c.json") and rx("**/*.json").match("c.json")
    assert rx("lowlevel/reference").match("lowlevel/reference/hit.py") and rx("rl").match("rl/v2/actor.npz")
    assert not rx("rl").match("rl_joint.py") and rx("drill*").match("drill_feeds.json")


# ---------------------------------------------------------------------------------------------- the import boundary
def test_boundary_module_and_function_level():
    with tempfile.TemporaryDirectory() as tmp:
        d, decl = toy(tmp)
        assert gp.check_boundary(d, decl) == []        # the cut region's import of scripted is gone; lazy one declared
        decl2 = json.loads(json.dumps(decl))
        decl2["package"]["lazy_private"] = []
        v = gp.check_boundary(d, decl2)
        assert len(v) == 1 and v[0].startswith("plugin.py:4: imports the private module scripted.py inside a function"), v
        d, decl = toy(tmp, **{"world.py": "import json\nimport scripted as S\nclass W:\n    from scripted import Team\n"
                              "def f():\n    import importlib\n    return importlib.import_module('grade')\n"})
        v = gp.check_boundary(d, decl)
        assert any(x.startswith("world.py:2: imports the private module scripted.py at module level") for x in v), v
        assert any(x.startswith("world.py:4: imports the private module scripted.py at module level") for x in v), v
        assert any(x.startswith("world.py:7: imports the private module grade.py inside a function") for x in v), v


def test_boundary_cut_markers():
    with tempfile.TemporaryDirectory() as tmp:
        d, decl = toy(tmp, **{"world.py": "x = 1\n# >>> sandbox-cut: y\ny = 2\n# <<< sandbox-cut\n"})
        assert any("world.py: has `# >>> sandbox-cut` markers but is not in transitional_cut" in x
                   for x in gp.check_boundary(d, decl))
        d, decl = toy(tmp, **{"sim/opponent.py": "import math\n"})
        assert any("sim/opponent.py: in transitional_cut without any" in x for x in gp.check_boundary(d, decl))
        d, decl = toy(tmp, **{"sim/opponent.py": "import scripted\n"})
        assert any("sim/opponent.py:1: imports the private module scripted.py at module level" in x
                   for x in gp.check_boundary(d, decl))


def test_sandbox_cut():
    src = "a = 1\n# >>> sandbox-cut: x\n# sandbox: b = 2\nsecret = 3\n    # <<< sandbox-cut\nc = 4\n"
    assert gp.sandbox_cut(src) == "a = 1\nb = 2\nc = 4\n"
    assert gp.cut_lines(src) == ["secret = 3"]
    for bad in ("# >>> sandbox-cut\nx = 1\n", "# <<< sandbox-cut\n", "# >>> sandbox-cut\n# >>> sandbox-cut\n"):
        try:
            gp.sandbox_cut(bad)
            raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass
    n = 0
    for sport_dir, decl in packaged():                 # every transitional cut of the repository's sports
        for f in gp.load_manifest(sport_dir, decl)["cut"]:
            text = (sport_dir / f).read_text()
            out = gp.sandbox_cut(text)
            compile(out, f, "exec")                   # still a module: the cut leaves stand-ins
            kept = {x.strip() for x in out.splitlines()}
            gone = [x for x in gp.cut_lines(text) if len(x) >= 16 and x not in kept]
            assert gone and len(gone) > len(gp.cut_lines(text)) // 2, (f, len(gone))
            n += 1
    assert n >= 1


# ---------------------------------------------------------------------------------------------- the sandbox tree
def test_build_sandbox_and_manifest_json():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        d, decl = toy(tmp)
        sim = tmp / "sim"
        write(sim, {"core/sport.py": "x = 1\n", "core/tests/test_core.py": "L1 = 0.020\n", "metering/think_proxy.py": "",
                    "spectator/broadcast_log.py": "", "skilleval/contract.py": "", "skilleval/tests/fixture.py": "",
                    "renderers/base.py": "", "sport/presentation/presentation.toml": "[presentation]\n"})
        for f in ("plugin.py", "sport.toml", "world.py", "sim/__init__.py", "sim/opponent.py", "seat/lib.py",
                  "scripted.py", "grade.py", "data/hidden.json"):
            write(sim / "sport", {f: (d / f).read_text()})
        out = tmp / "sandbox"
        man = gp.build_sandbox(sim, decl, out)
        files = set(man["files"])
        assert files == {"core/sport.py", "skilleval/contract.py", "renderers/base.py", "sport/presentation/presentation.toml",
                         "sport/plugin.py", "sport/sport.toml", "sport/world.py", "sport/sim/__init__.py",
                         "sport/sim/opponent.py", "sport/seat/lib.py"}, files
        assert man["withheld"] == ["sport/data/hidden.json", "sport/grade.py", "sport/scripted.py"], man["withheld"]
        assert man["transitional_cut"] == ["sport/sim/opponent.py"] and man["files"]["sport/sim/opponent.py"]["cut"]
        assert man["files"]["core/sport.py"]["group"] == "platform"
        assert man["files"]["sport/seat/lib.py"]["group"] == "public_practice"
        opp = (out / "sport/sim/opponent.py").read_text()
        assert "LEVELS = {}" in opp and "sigma_p" not in opp and "import scripted" not in opp
        disk = json.loads((out / "MANIFEST.json").read_text())
        assert disk == man and disk["schema"] == gp.SCHEMA and disk["package_sha256"] == gp.package_sha256(decl)
        import hashlib
        for rel, row in disk["files"].items():
            assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == row["sha256"], rel
        for gone in ("metering", "spectator", "core/tests", "skilleval/tests", "sport/scripted.py", "sport/grade.py"):
            assert not (out / gone).exists(), gone
        assert gp.read_manifest(out / "MANIFEST.json")["withheld"] == man["withheld"]
        (tmp / "pilot.json").write_text(json.dumps({"core/sport.py": "ab"}))
        assert gp.read_manifest(tmp / "pilot.json")["files"]["core/sport.py"] == {"sha256": "ab", "group": "unknown"}
        write(sim / "sport", {"stray.py": "x = 1\n"})            # a sim file in no group: the build fails
        try:
            gp.build_sandbox(sim, decl, out)
            raise AssertionError("a stray file was packed")
        except gp.ManifestError as e:
            assert "stray.py" in str(e)


# ---------------------------------------------------------------------------------------------- the sports' manifests
def packaged():
    """(sport directory, declaration) of every sport of the repository with a [package] manifest."""
    out = []
    for p in sorted(SPORTS.glob("*/sport.toml")):
        d = tomllib.loads(p.read_text())
        if gp.package_decl(d) is not None:
            out.append((p.parent, d))
    return out


def test_sports_manifests():
    """Every sport with a [package]: each of its files in one group, no stale path, the reference players and the
    grader private, no [devworld.sandbox] left; a sport whose default practice package is open has no import
    violation (only its transitional cuts, as warnings); one whose default is api may list violations."""
    sports = packaged()
    assert len(sports) >= 5, [s.name for s, _ in sports]
    opened = 0
    for s, d in sports:
        assert "sandbox" not in (d.get("devworld") or {}), f"{s.name}: [devworld.sandbox] is replaced by [package]"
        m = gp.load_manifest(s, d)
        assert m["unused"] == [], (s.name, m["unused"])
        for f in ("builtin_players.py", "grade.py"):
            assert m["groups"].get(f, "private_official") == "private_official", (s.name, f)
        v = gp.check_boundary(s, d)
        w = gp.warnings(s, d)
        assert len(w) == len(m["cut"]), (s.name, w)
        if gp.practice_package_default(d) == "open":
            opened += 1
            assert v == [], (s.name, v)
    assert opened >= 4


# ---------------------------------------------------------------------------------------------- the sandbox library
def test_sandbox_library_on_the_fixture():
    log = Path(tempfile.mkdtemp()) / "rp.jsonl"
    with env(RO_PRACTICE_HOME=str(ROOT), RO_PLUGIN_REL="core/tests/fixture/plugin.py", RO_SPORT="fixture",
             RO_FORMAT="duel", RO_SEATS="A,B", RCB_ACTION_LEVEL="low", RO_SLOWDOWN="1", SEAT="A",
             RO_SANDBOX_OPPONENTS="none", RO_PRACTICE_LOG=str(log)):
        from core import sandbox
        sandbox.LOG = str(log)
        w = sandbox.new(4)
        r = w.step([], n=3, truth=True)
        assert r["truth"]["k"] >= 3 and w.match is w.w.m
        try:
            sandbox.new(1, opponent="L1")
        except Refused as exc:
            assert "not available in practice" in str(exc)   # decided 10-21: practice shows public content only
        else:
            raise AssertionError("L1 built in the sandbox")
        w.close()
        ops = [json.loads(x)["op"] for x in log.read_text().splitlines()]
        assert [x for x in ops if x != "import"][:3] == ["new", "step", "close"], ops   # (+ its import, if it was new)


# ---------------------------------------------------------------------------------------------- numeric consistency
def test_numbers_and_compare():
    from core import practice
    assert practice.numbers_of({"b": [1, 2.5, None, "x"], "a": True, "c": {"z": 3}}) == [1.0, 1.0, 2.5, 3.0]
    a = {"digests": ["d1", "d2"], "numbers": [[1.0, 2.0], [3.0, 4.0]]}
    same = practice.numeric_compare(a, a)
    assert same["within_tol"] and same["digests_equal"] and same["max_abs_diff"] == 0.0
    b = {"digests": ["d1", "x"], "numbers": [[1.0, 2.0], [3.0, 4.0 + 5e-10]]}
    c = practice.numeric_compare(a, b)
    assert c["within_tol"] and not c["digests_equal"] and c["first_digest_diff"] == 1 and c["max_abs_diff"] > 0
    c = practice.numeric_compare(a, {"digests": ["d1"], "numbers": [[1.0, 2.0 + 1e-6]]})
    assert not c["within_tol"] and not c["same_shape"] and c["first_call_over_tol"] == 0
    assert c["first_digest_diff"] == 1


def test_numeric_run_on_the_fixture():
    from core import practice
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=3, slowdown=1.0, action_level="low")
    probe = {"seed": 3, "calls": [{"op": "step", "body": {"n": 10, "acts": [{"type": "move", "entity": "e0", "v": 0.5}]}},
                                  {"op": "step", "body": {"n": 50}, "repeat": 3}]}
    for s in cfg.seats:
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    r1 = practice.numeric_run(FIXTURE, cfg, "A", probe)
    r2 = practice.numeric_run(FIXTURE, cfg, "A", probe)
    assert r1["calls"] == ["step"] * 4 and len(r1["digests"]) == 4 and r1["k"] > 10, r1
    assert r1["numbers"][0] and r1["digests"] == r2["digests"], (r1["digests"], r2["digests"])
    cmp = practice.numeric_compare(r1, r2)
    assert cmp["within_tol"] and cmp["digests_equal"] and cmp["max_abs_diff"] == 0.0
    try:
        practice.numeric_run(FIXTURE, cfg, "A", {"calls": [{"op": "observe"}]})
        raise AssertionError("an observe call in a numeric probe")
    except ValueError:
        pass


def test_numeric_probes_declared():
    """Every sport whose default practice package is open declares the numeric tests' probe ([devworld.numeric])."""
    for s, d in packaged():
        if gp.practice_package_default(d) != "open":
            continue
        probe = (d.get("devworld") or {}).get("numeric")
        assert probe and isinstance(probe["seed"], int) and probe["calls"], s.name
        assert all(c["op"] in ("set", "step") for c in probe["calls"]), s.name


# ---------------------------------------------------------------------------------------------- package-1 tools
def test_audit_harness_markers_from_adapters():
    import pkg1_audit
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "adapters.toml"
        p.write_text('[alpha-cli]\nshell_markers = ["alpha", "node"]\n[beta]\nshell_markers = ["beta"]\n')
        assert pkg1_audit.harness_markers(p) == ("alpha", "beta", "node")
        p.write_text("[x]\nshell_markers = []\n")
        try:
            pkg1_audit.harness_markers(p)
            raise AssertionError("no markers accepted")
        except SystemExit:
            pass
    pkg1_audit._HARNESS[:] = [("alpha", "beta", "node")]
    try:
        assert pkg1_audit.classify({"pid": 3, "argv": ["/usr/bin/beta-x86_64-unknown-linux-musl"], "peers": []},
                                   set()) == "harness"
        assert pkg1_audit.classify({"pid": 4, "argv": ["python3", "train.py"], "peers": []}, set()) == "program"
        assert pkg1_audit.classify({"pid": 5, "argv": ["python3", "bot.py"], "peers": ["sim"]}, set()) == "controller"
    finally:
        pkg1_audit._HARNESS.clear()
    assert "practice/MANIFEST.json" in pkg1_audit.COPY_PROBE and '"files"' in pkg1_audit.COPY_PROBE


def test_leakcheck_config_from_the_manifest():
    import pkg1_leakcheck as lk
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        d, decl = toy(tmp)
        task = tmp / "task"
        sim = task / "environment" / "sim"
        write(sim, {"core/sport.py": "x = 1\n", "core/tests/t.py": "secret_gain = 0.987654321  # in a test\n"})
        for f in ("plugin.py", "sport.toml", "world.py", "sim/__init__.py", "sim/opponent.py", "seat/lib.py",
                  "scripted.py", "grade.py", "data/hidden.json"):
            write(sim / "sport", {f: (d / f).read_text()})
        gp.build_sandbox(sim, decl, task / "environment" / "practice_sandbox")
        cfg = lk.probe_config(task)
        assert cfg["withheld"] == ["sport/data/hidden.json", "sport/grade.py", "sport/scripted.py"], cfg["withheld"]
        assert len(cfg["private_sha"]) == 3 and [m[1] for m in cfg["modules"]] == ["grade", "scripted"]
        h = lk._line_hash
        assert h("LEVELS = {1: dict(sigma_p=0.0123456789)}") in cfg["line_hashes"]       # the cut region's line
        assert h("secret_gain = 0.987654321") in cfg["line_hashes"]                       # a private file's line
        assert h("import math") not in cfg["line_hashes"]                                 # short and public
    ok = {"env_seed_names": [], "mounts_visible": {"/data": False}, "srv_entries": [], "other_seat_status": 403,
          "sim_root": 403, "sim_internal_paths": {"final": 404}, "spec_has_seed": False, "status_has_seed": False,
          "sandbox_leaks": {}, "private_importable": {}, "practice_root_internal_names": []}
    assert lk.problems(ok) == []
    bad = dict(ok, sandbox_leaks={"withheld_present": ["sport/grade.py"]}, private_importable={"grade": "/opt/x"},
               other_seat_status=200, srv_entries=["sport"])
    assert len(lk.problems(bad)) == 4, lk.problems(bad)


def test_v5_pilot_taskspec():
    """The joint-level pilot's make_v5_tasks.py: a tier task's TaskSpec = the generated base's, with the task's id, the
    tier's GPU and the timing of the compose it wrote; tests/ holds the same file; task.toml records its sha256."""
    import hashlib
    sys.path.insert(0, str(next(ROOT.glob("tools/pilots/*/make_v5_tasks.py")).parent))
    import make_v5_tasks as v5
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "x-joint-v5-match-cpu"
        write(out, {
            "environment/docker-compose.yaml": ('services:\n  sim:\n    image: x\n    environment:\n'
                                                '      PREPARE_TIMEOUT_S: "7200"\n      MATCH_TIMEOUT_S: "25200"\n'
                                                '      READY_TIMEOUT_S: "1800"\n  player:\n    image: y\n'
                                                '    environment:\n      READY_TIMEOUT_S: "1"\n'),
            "environment/sim/taskspec.json": json.dumps({
                "schema": "ro-taskspec/1", "id": "x-match-wallclock-program-lowlevel-standard", "generator": "gen-1",
                "resource": {"cpus": 6, "memory": "16g", "gpus": 1}, "options": {"practice.package": "api"},
                "timing": {"prepare_s": 1800, "review_s": 600, "match_s": 5400, "clock_s": None}}),
            "task.toml": ('[metadata.taskspec]\nid = "x-match-wallclock-program-lowlevel-standard"\nsha256 = "x"\n'
                          '[agent]\ntimeout_sec = 1.0\n')})
        ts = v5.write_taskspec(out, "cpu")
        assert ts["id"] == out.name and ts["resource"]["gpus"] == 0 and ts["generator"] == "gen-1+make_v5_tasks"
        assert ts["timing"] == {"prepare_s": 7200, "review_s": 1800, "match_s": 25200, "clock_s": None}, ts["timing"]
        raw = (out / "environment" / "sim" / "taskspec.json").read_bytes()
        assert (out / "tests" / "taskspec.json").read_bytes() == raw
        meta = tomllib.loads((out / "task.toml").read_text())
        assert meta["metadata"]["taskspec"] == {"id": out.name, "sha256": hashlib.sha256(raw).hexdigest()}
        assert meta["agent"]["timeout_sec"] == 1.0


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for name, f in tests:
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f}s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
