#!/usr/bin/env python3
"""The seat instruction's generality check (the unified instruction of 10-30): every published task's instruction and
`game rules`, ad hoc and under every competition kind that fits it (a persistent Championship round robin, a fresh
Arena, a fixed-opponent or solo board; tools/prompt_matrix.py), pass the lint (framework/task/prompt_lint.py), and the
committed instruction.md of every task is the template's current rendering.

    python3.11+ tools/test_prompt_matrix.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as g  # noqa: E402
import prompt_matrix as pm  # noqa: E402
import sportlib  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def published() -> list[str]:
    return [s for s in sportlib.names() if sportlib.decl(s)["sport"].get("publish")]


class Matrix(unittest.TestCase):
    def test_every_rendering_lints_clean(self):
        rows = pm.render_all(published(), None)
        self.assertTrue(rows)
        bad = [f"{r['task']} {r['variant']}: {r['lint']}" for r in rows if r["lint"] or not r["generated"]]
        self.assertEqual(bad, [], "\n".join(bad))
        kinds = {r["variant"] for r in rows if r["generated"]}
        self.assertTrue({"adhoc", "championship", "arena", "board"} <= kinds, kinds)

    def test_committed_instructions_are_current(self):
        stale = g.stale_ids(REPO / "tasks" / "STALE") if hasattr(g, "stale_ids") else set()
        for sport in published():
            for tid, _t in g.tasks_of(sport):
                f = REPO / "tasks" / tid / "instruction.md"
                if tid in stale or not f.is_file():
                    continue
                with self.subTest(task=tid):
                    self.assertEqual(f.read_text(), pm.build(sport, tid)["text"])


if __name__ == "__main__":
    unittest.main()
