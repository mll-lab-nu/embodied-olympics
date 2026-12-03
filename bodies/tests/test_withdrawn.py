"""The robots this release does not ship (bodies/withdrawn.py) against the registry (bodies/__init__.py): each
withdrawn name has no directory and no sport declares it; every other registry name has its directory, and every
shipped robot with a model loads.

    python3 bodies/tests/test_withdrawn.py
"""
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import bodies  # noqa: E402
from bodies.withdrawn import WITHDRAWN, leftover_files, shipped  # noqa: E402


def test_withdrawn_are_registry_names_without_files():
    for r in WITHDRAWN:
        assert r in bodies.ROBOTS, r
        left = leftover_files(r, ROOT)            # a leftover __pycache__ of an upgraded checkout is no file of it
        assert not left, f"bodies/{r} is withdrawn but still in the tree: {left[:3]}"


def test_a_leftover_cache_is_not_the_robot():
    import tempfile  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as d:
        c = Path(d) / "bodies" / "gone" / "__pycache__"
        c.mkdir(parents=True)
        (c / "body.cpython-312.pyc").write_bytes(b"x")
        assert leftover_files("gone", d) == []
        (c.parent / "body.toml").write_text("")
        assert [p.name for p in leftover_files("gone", d)] == ["body.toml"]


def test_every_shipped_name_has_its_files():
    for r in shipped(bodies.ROBOTS):
        assert (ROOT / "bodies" / r / "body.toml").is_file(), r


def test_no_sport_declares_a_withdrawn_robot():
    names = re.compile("|".join(re.escape(r) for r in WITHDRAWN))
    for st in sorted((ROOT / "sports").glob("*/sport.toml")):
        d = tomllib.loads(st.read_text())
        used = [str(d.get(k, {}).get("body", "")) for k in ("body", "arm", "legs")]
        used += [str(x) for x in (d.get("models") or {}).get("bodies", [])]
        assert not any(names.fullmatch(u) for u in used if u), st


def test_every_shipped_body_loads():
    try:
        import mujoco  # noqa: F401
    except ImportError:
        print("  (skipped: no mujoco)")
        return
    for r in shipped(bodies.BODIES + bodies.PLANAR + bodies.MODELS):
        B = bodies.load_body(r)
        assert B is not None, r


def test_registry_tools_skip_withdrawn():
    sys.path.insert(0, str(ROOT / "tools"))
    import check  # noqa: PLC0415
    reg = check.body_registry(ROOT / "bodies" / "__init__.py")
    assert reg and not set(reg) & set(WITHDRAWN), reg


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for k, f in tests:
        f()
        print("ok", k)
    print(f"{len(tests)} passed")
