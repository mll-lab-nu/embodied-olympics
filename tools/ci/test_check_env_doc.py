#!/usr/bin/env python3
"""tools/ci/check-env-doc.py on a small throw-away repository: names, patterns, the ignore list, missing and stale."""
import importlib.util
import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("check_env_doc", HERE / "check-env-doc.py")
ced = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ced)

CODE = {
    "core/a.py": 'import os\nX = os.environ.get("RO_ALPHA", "1")\nY = os.environ.get(f"RO_SEAT_ENV_{v}_{s}")\n'
                 'EO_FACTS = "marker"\n',
    "tools/b.sh": '#!/bin/sh\necho "${EO_BETA:-2}" "${RCB_POOL_CPUS_A:-0-3}"\n',
    "tasks/t/c.py": 'RO_GENERATED = 1\n',                  # generated copies: not scanned
    "sports/soccer/d.py": 'RO_LEAVING = 1\n',              # a sport that leaves the repository: not scanned
    "sports/soccer_hsl/e.py": 'RCB_KEPT = 1\n',            # soccer_hsl stays
    "docs/notes.md": 'RO_ONLY_IN_DOCS\n',                  # documentation is not code
}
DOC = """# env
| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `RO_ALPHA` | `1` | a | core/a.py |
| `EO_BETA` | `2` | b | tools/b.sh |
| `RCB_KEPT` | unset | c | sports/soccer_hsl/e.py |
| `RO_SEAT_ENV_<VAR>_<SEAT>` | empty | d | core/a.py |
| `RCB_POOL_CPUS_<SEAT>` | empty | e | tools/b.sh |
"""


def repo(code: dict, doc: str) -> Path:
    d = Path(tempfile.mkdtemp())
    for f, text in {**code, "docs/ENV.md": doc}.items():
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text(text)
    subprocess.run(["git", "init", "-q"], cwd=d, check=True)
    subprocess.run(["git", "add", "-A"], cwd=d, check=True)
    return d


def run(d: Path) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out):
        rc = ced.main(["--root", str(d)])
    return rc, out.getvalue()


class CheckEnvDoc(unittest.TestCase):
    def test_clean(self):
        rc, out = run(repo(CODE, DOC))
        self.assertEqual(rc, 0, out)
        self.assertIn("0 missing, 0 stale", out)

    def test_missing(self):
        rc, out = run(repo({**CODE, "core/f.py": 'os.getenv("EO_NEW_THING")\n'}, DOC))
        self.assertEqual(rc, 1)
        self.assertIn("EO_NEW_THING (core/f.py:1) is not in docs/ENV.md", out)

    def test_stale_name_and_pattern(self):
        doc = DOC + "| `RO_GONE` | unset | g | core/a.py |\n| `EO_GONE_<N>_FILE` | unset | h | core/a.py |\n"
        rc, out = run(repo(CODE, doc))
        self.assertEqual(rc, 1)
        self.assertIn("RO_GONE is in no scanned file", out)
        self.assertIn("EO_GONE_<N>_FILE is in no scanned file", out)

    def test_pattern_kept_alive_by_fragment(self):
        """RO_SEAT_ENV_<VAR>_<SEAT> has no full name in the code, only the f-string's literal part."""
        names, frags = ced.code_names(repo(CODE, DOC), sorted(CODE))
        self.assertIn("RO_SEAT_ENV_", frags)
        self.assertNotIn("RO_SEAT_ENV_", names)
        self.assertEqual(ced.findings(names, frags, ced.doc_names(DOC)), ([], []))

    def test_pattern_placeholders(self):
        rx = ced.pattern_re("RO_<KIND>_<SEAT>_CPUS")
        self.assertTrue(rx.match("RO_PLAN_B1_CPUS"))
        self.assertFalse(rx.match("RO_OFFLINE_PLAYER_CPUS"))     # PLAYER is not a seat id

    def test_scope(self):
        names, _ = ced.code_names(repo(CODE, DOC), sorted(CODE))
        self.assertNotIn("RO_GENERATED", names)
        self.assertNotIn("RO_LEAVING", names)
        self.assertNotIn("RO_ONLY_IN_DOCS", names)
        self.assertIn("RCB_KEPT", names)
        self.assertIn("EO_FACTS", names)                          # found, but on the ignore list
        self.assertIn("EO_FACTS", ced.IGNORE)


if __name__ == "__main__":
    unittest.main()
