#!/usr/bin/env python3
"""Core rule (core 0.4.0, fw_pattern 3.5: "configuration is parsed, checked and frozen once"): core/taskspec.py is the
ONE place the core touches the process environment. No other module under core/ (tests excluded) may read or write it:
os.environ, os.getenv, os.putenv, os.unsetenv, `from os import environ` / `getenv`. Every name the core reads through
taskspec.setting(...) must be declared in taskspec.ENV / ENV_PATTERNS (a static check of the literal names).

ALLOWED lists the exceptions, each with its reason (to be removed by the package that owns the file).
Usage: python3 tools/ci/check-core-env.py [REPO_ROOT]; exit status 1 on a finding."""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ALLOWED = {
    "core/taskspec.py": "the loader itself",
    "core/practice_player_server.py": "the practice player container's standalone server (environment/practice_player, no core/ next to "
                          "it): PRACTICE_PLAYER_CLASS, PRACTICE_PLAYER_PORT",
    "core/game.py": "the seat's `game` command (core 0.5.3): one call is one short process, so it reads the seat's "
                    "settings (SIM_URL, SEAT, PRACTICE_URL, RO_AGENT_SHELLS, RO_PROGRAM_*, RO_RULES) with "
                    "taskspec.seat_settings' rule and the defaults tools/generate.py takes from taskspec.ENV "
                    "(seat_defaults) instead of importing the TaskSpec reader (~50 ms); core/tests/test_game_fast.py "
                    "checks that both agree",
    "core/client.py": "the seat's client (ro_client.py in the seat image, no core/ next to it, core 0.5.41): "
                      "EO_FASTDEC, EO_KEEPALIVE, EO_WIRE, read once at import",
    "core/native/build.py": "a build tool of the native modules (the images, a working tree), never run by the core",
    "core/grading.py": "the verifier's standalone copy (tests/grade.py, no core/ next to it): RCB_DATA, RCB_LOG; "
                       "owned by IMPL-JUDGE (framework/judge), to move onto ro_taskspec or arguments",
}
ENV_CALLS = {("os", "getenv"), ("os", "putenv"), ("os", "unsetenv")}


def findings(root: Path) -> list[str]:
    bad = []
    for p in sorted((root / "core").rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if rel in ALLOWED or "/tests/" in f"/{rel}" or "__pycache__" in p.parts:
            continue
        tree = ast.parse(p.read_text(), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "os" and \
                    node.attr in ("environ", "environb"):
                bad.append(f"{rel}:{node.lineno}: os.{node.attr}")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and \
                    (node.value.id, node.attr) in ENV_CALLS:
                bad.append(f"{rel}:{node.lineno}: {node.value.id}.{node.attr}")
            elif isinstance(node, ast.ImportFrom) and node.module == "os" and \
                    any(a.name in ("environ", "environb", "getenv", "putenv", "unsetenv") for a in node.names):
                bad.append(f"{rel}:{node.lineno}: from os import {', '.join(a.name for a in node.names)}")
    return bad


def undeclared(root: Path) -> list[str]:
    """setting("NAME") / setting_float / setting_int calls with a literal NAME that taskspec does not declare."""
    sys.path.insert(0, str(root))
    from core import taskspec
    out = []
    pat = re.compile(r"setting(?:_float|_int)?\(\s*\"([A-Z][A-Z0-9_]*)\"")
    for p in sorted((root / "core").rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if "/tests/" in f"/{rel}":
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for m in pat.finditer(line):
                try:
                    taskspec.declared(m.group(1))
                except KeyError:
                    out.append(f"{rel}:{i}: {m.group(1)} is not declared in core/taskspec.py ENV")
    return out


def main(argv) -> int:
    root = Path(argv[0]) if argv else Path(__file__).resolve().parents[2]
    bad = findings(root) + undeclared(root)
    for b in bad:
        print(f"FAIL [core env] {b}")
    print(f"core env: {len(bad)} finding(s) (core/taskspec.py is the one reader; allowed: {sorted(ALLOWED)})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
