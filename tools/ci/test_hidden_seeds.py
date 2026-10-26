"""check-hidden-seeds.sh catches a private seed set of any schema version (reported by Changhe: the check looked for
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
    for bad in ({"duel": [1, 2, 3]}, {"duel": [123456], "single/L1": [9101]}, {"duel": [1000002]}):
        why = tools_seeds.given_problem(bad)
        assert why and "hidden seeds are in" in why, (bad, why)
        assert not any(str(x) in why for v in bad.values() for x in v if x > 99), "never echo a seed"
    assert "public seeds" in (tools_seeds.given_problem({"duel": [123456, 234567]}, [234567]) or "")
    assert tools_seeds.given_problem({"duel": [123456, 234567]}, [1, 2, 3]) is None
    print("ok: tools/seeds.py new --from refuses dev, diagnostic, practice and public seeds")
    print("hidden seeds check tests passed")


if __name__ == "__main__":
    main()
