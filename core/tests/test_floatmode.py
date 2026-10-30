"""Tests of core 0.5.1 (core/floatmode.py, REPLAYDIV 10-29): the episode header records the world's float mode, the
replay refuses another one, and `python -m core.episode` restarts itself under the recorded settings, so an offline
replay of a portable match on an AVX-512 host no longer diverges (a humanoid team match had: step 2, the scripted team's
joint targets, 1 ulp; its robots fell at ~1100 and the replay stopped at a goal the match never had). The fixture
world has no floats that differ; what is tested is that the settings reach the replaying process. Standard library
only (no simulator):
    python3 core/tests/test_floatmode.py
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import floatmode, local  # noqa: E402
from core.episode import load_plugin, replay  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(ROOT / "core" / "tests" / "fixture" / "plugin.py")
PORTABLE = floatmode.of_mode("portable")
NATIVE = floatmode.of_mode("native")


def _other():
    """The float mode this process does not run in (the tests work in either)."""
    return NATIVE if floatmode.current()["float_mode"] == "portable" else PORTABLE


def _rows(numeric=None, k_end=5):
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0)
    head = {"ev": "header", "cfg": cfg.to_json(), "sport": "fixture", "protocol": "realtime"}
    if numeric is not None:
        head["numeric"] = {k: numeric[k] for k in ("float_mode", "env")}
    return [head, {"ev": "cmd", "k": 0, "seat": "A", "cmd": {"entity": "e0", "v": 0.5}},
            {"ev": "end", "k": k_end, "reason": "match_over"}]


def _write(d: Path, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / "episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _cli(d: Path, env_mode: dict, *extra):
    """python -m core.episode on `d` from a parent process in float mode `env_mode` -> (replay_check.json, stderr)."""
    env = {k: v for k, v in os.environ.items() if k not in floatmode.KEYS and k != "RO_FLOAT_REEXEC"}
    env.update(env_mode["env"])
    p = subprocess.run([sys.executable, "-m", "core.episode", PLUGIN, str(d), *extra], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads((d / "replay_check.json").read_text()), p.stderr


def test_modes():
    assert floatmode.of(floatmode.PORTABLE_ENV)["float_mode"] == "portable"
    assert floatmode.of({})["float_mode"] == "native" and floatmode.of({})["env"] == {}
    part = {"OPENBLAS_CORETYPE": "Haswell"}           # two of three (or one) is native, as the framework counts it
    assert floatmode.of(part) == {"float_mode": "native", "env": part}
    assert floatmode.mismatch(PORTABLE, PORTABLE) is None and floatmode.mismatch(None, NATIVE) is None
    why = floatmode.mismatch(PORTABLE, NATIVE)
    assert "portable" in why and "NPY_DISABLE_CPU_FEATURES=" in why, why


def test_same_settings_as_the_framework():
    """core/floatmode.py and framework/run/fingerprint.py (the Runner's float_env) name the same three settings."""
    tree = ast.parse((ROOT / "framework" / "run" / "fingerprint.py").read_text())
    fw = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "PORTABLE_ENV" for t in n.targets))
    assert fw == floatmode.PORTABLE_ENV, (fw, floatmode.PORTABLE_ENV)


def test_header_records_the_float_mode():
    rows = []

    class Ep:
        def write(self, ev, **kw):
            rows.append({"ev": ev, **kw})
    sport = load_plugin(PLUGIN)
    local._header(Ep(), sport, MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1))
    assert rows[0]["numeric"] == floatmode.current(), rows[0]
    src = (ROOT / "core" / "service.py").read_text()
    assert "numeric=floatmode.current()" in src            # the match service's header records it too


def test_replay_refuses_another_float_mode():
    sport = load_plugin(PLUGIN)
    ok = replay(sport, _rows(floatmode.current()))
    assert ok["k"] == 5
    try:
        replay(sport, _rows(_other()))
    except ValueError as exc:
        assert "float mode" in str(exc), exc
    else:
        raise AssertionError("a replay in another float mode was not refused")
    assert replay(sport, _rows(_other()), float_check=False)["state_sha"] == ok["state_sha"]
    assert replay(sport, _rows(None))["state_sha"] == ok["state_sha"]      # an earlier core's header: no record


def test_cli_restarts_under_the_recorded_mode():
    """The regression: a portable episode replayed by `python -m core.episode` from a native shell (and the other
    way round) runs in the recorded mode, with no flags."""
    with tempfile.TemporaryDirectory() as tmp:
        for rec, parent in ((PORTABLE, NATIVE), (NATIVE, PORTABLE), (PORTABLE, PORTABLE)):
            d = Path(tmp) / f"{rec['float_mode']}-from-{parent['float_mode']}"
            _write(d, _rows(rec))
            out, err = _cli(d, parent)
            assert out["numeric"]["float_mode"] == rec["float_mode"], (out["numeric"], err)
            assert out["numeric"]["env"] == rec["env"] and out["numeric"]["recorded"] == "header", out["numeric"]
            assert ("restarting" in err) == (rec != parent), err
            assert out["k"] == 5


def test_cli_earlier_core_uses_the_runs_fingerprint():
    """An episode without `numeric` (core < 0.5.1) in a Run's layout: run-N/fingerprint.json numeric.env decides."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run-1"
        _write(run / "world", _rows(None))
        (run / "fingerprint.json").write_text(json.dumps({"numeric": {"float_mode": "portable",
                                                                      "env": dict(floatmode.PORTABLE_ENV)}}))
        out, err = _cli(run / "world", NATIVE)
        assert out["numeric"]["float_mode"] == "portable", (out["numeric"], err)
        assert out["numeric"]["recorded"].endswith("fingerprint.json"), out["numeric"]
        (run / "fingerprint.json").unlink()                # no record at all: a warning, this process's mode
        out, err = _cli(run / "world", NATIVE)
        assert out["numeric"]["float_mode"] == "native" and "records no float mode" in err, err


def test_cli_forced_mode():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "w"
        _write(d, _rows(PORTABLE))
        out, _ = _cli(d, PORTABLE, "--float-mode", "native")
        assert out["numeric"]["float_mode"] == "native" and out["numeric"]["recorded"] == "--float-mode"
        out, _ = _cli(d, NATIVE, "--float-mode", "ignore")
        assert out["numeric"]["float_mode"] == "native" and out["numeric"]["recorded"] is None


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    bad = 0
    for name, f in tests:
        if only and not any(o in name for o in only):
            continue
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed" if not only else f"{bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
