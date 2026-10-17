"""check-hidden-seeds.sh catches a private seed set of any schema version (reported by Changhe: the check looked for
"ro-hidden-seeds-private/1" while core/seeds.py writes "/2", so a committed private set passed). Every set here is made
up (fake seed numbers, fake salts) in a temporary git work tree; no real seed is read or written.
    python3 ci_checks/test_hidden_seeds.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHECK = REPO / "ci_checks/check-hidden-seeds.sh"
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
    print("hidden seeds check tests passed")


if __name__ == "__main__":
    main()
