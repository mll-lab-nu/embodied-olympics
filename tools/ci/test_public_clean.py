"""check-public-clean.py: the allow marker and the verbatim-attribution allowlist (tools/ci/public_allowlist.txt).
Every file here is made up, in a temporary git work tree.
    python3 tools/ci/test_public_clean.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHECK = REPO / "tools/ci/check-public-clean.py"
NAME = "Ch" + "i"                          # the denylist's person rule (spelled apart: this file is scanned too)


def run(files: dict, allow: str) -> tuple[int, dict]:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        (root / "allow.txt").write_text(allow)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        out = root / "out.json"
        p = subprocess.run([sys.executable, str(CHECK), "--root", str(root), "--allowlist", str(root / "allow.txt"),
                            "--json", str(out), "--category", "denylist"], capture_output=True, text=True)
        return p.returncode, json.loads(out.read_text())


def test_allowlist_matches_file_category_and_line():
    files = {"LICENSE": f"MIT\nCopyright (c) 2026 {NAME} Example\n",
             "sub/LICENSE": f"Copyright (c) 2026 {NAME} Example\nedited by {NAME}\n",
             "code.py": f"x = 1   # decided by {NAME}\ny = 2   # by {NAME}; public-clean: allow (test)\n"}
    rc, out = run(files, f"LICENSE denylist ^Copyright \\(c\\) 2026 {NAME} Example$\n"
                         f"*/LICENSE denylist ^Copyright \\(c\\) 2026 {NAME} Example$\n")
    left = sorted((f["file"], f["line"]) for f in out["findings"])
    assert left == [("code.py", 1), ("sub/LICENSE", 2)], left           # only the copyright lines are allowed
    assert sorted((f["file"], f["line"]) for f in out["allowed"]) == [("LICENSE", 2), ("sub/LICENSE", 1)]
    assert rc == 1                                                       # strict: what is left fails


def test_no_allowlist_rule_no_exception():
    rc, out = run({"LICENSE": f"Copyright (c) 2026 {NAME} Example\n"}, "# nothing\n")
    assert rc == 1 and len(out["findings"]) == 1 and out["allowed"] == []


def test_clean_tree_passes():
    rc, out = run({"README.md": "Embodied Olympics\n"}, "")
    assert rc == 0 and out["findings"] == []


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
