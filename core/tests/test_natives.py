"""core/natives.py (core 0.5.41): the native modules load only when built from this tree's source, a switch turns each
off, and what loaded is reported. With EO_NATIVES_REQUIRED=1 (the CI, in the native sim image) every module must load.
    python3 core/tests/test_natives.py"""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import natives  # noqa: E402


def fresh(name, mod):
    natives._MODS.pop(name, None)
    natives.STATUS.pop(name, None)
    sys.modules[name] = mod


def test_source_check_and_switch():
    name = "_ro_traj"
    keep_mod, keep_status = natives._MODS.pop(name, None), natives.STATUS.pop(name, None)
    real = sys.modules.get(name)
    try:
        want = natives.source_sha(name)
        assert want and len(want) == 64
        stale = types.SimpleNamespace(ABI=1, SRC="0" * 64)
        fresh(name, stale)
        assert natives.load(name) is None and "another source" in natives.STATUS[name]
        good = types.SimpleNamespace(ABI=1, SRC=want)
        fresh(name, good)
        assert natives.load(name) is good and natives.report()["traj"] == "native"
        fresh(name, types.SimpleNamespace(ABI=2, SRC=want))
        assert natives.load(name) is None and "ABI" in natives.STATUS[name]
        fresh(name, good)
        os.environ["EO_NATIVE_TRAJ"] = "0"
        assert natives.load(name) is None and natives.why()["traj"] == "python (EO_NATIVE_TRAJ=0)"
    finally:
        os.environ.pop("EO_NATIVE_TRAJ", None)
        if real is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = real
        natives._MODS.pop(name, None)
        natives.STATUS.pop(name, None)
        if keep_mod is not None or keep_status is not None:
            natives._MODS[name], natives.STATUS[name] = keep_mod, keep_status


def test_all_loaded_when_required():
    """The native sim image (tools/images/native/): every module loads as the world loads it."""
    if (os.environ.get("EO_NATIVES_REQUIRED") or "").strip() != "1":
        print("skipped: EO_NATIVES_REQUIRED is not 1")
        return
    from bodies.ssl_robot import trajectory, body  # noqa: F401  (the world's users load them)
    from bodies.ssl_robot import rows as ROWS
    from core import client, fastenc
    assert fastenc.NATIVE and client.NATIVE_DECODE, natives.why()
    assert trajectory._native_sync_T is not None and body.NATIVE_GROUP and ROWS.NATIVE_ROWS, natives.why()
    assert set(natives.report().values()) == {"native"}, natives.why()


if __name__ == "__main__":
    test_source_check_and_switch()
    test_all_loaded_when_required()
    print("ok", natives.report())
