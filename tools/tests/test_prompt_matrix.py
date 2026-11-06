#!/usr/bin/env python3
"""The seat instruction's generality check (the unified instruction of 10-30): every published task's instruction and
`game rules`, ad hoc and under every competition kind that fits it (a persistent Championship round robin, a fresh
Arena, a fixed-opponent or solo board; tools/prompt_matrix.py), pass the lint (framework/task/prompt_lint.py), and the
committed instruction.md of every task is the template's current rendering.

    python3.11+ tools/tests/test_prompt_matrix.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as g  # noqa: E402
import prompt_matrix as pm  # noqa: E402
import sportlib  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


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

    def test_train_kit_folds_into_chapter_5(self):
        """A sport's [seat.<level>.train_kit] (tools/generate.py kit_facts) renders as chapter 5's "GPU training kit"
        subsection, CPU and GPU tier, and lints clean (no task opts in on every tree: a fixture declaration)."""
        import copy  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415
        from framework.task import instruction, prompt_lint, rules, spec  # noqa: PLC0415
        eng = [(s, tid, t) for s in published() for tid, t in g.tasks_of(s)
               if t.get("action_level") == "low" and not g.legacy(sportlib.decl(s), t)]
        self.assertTrue(eng)
        sport, tid, t0 = eng[0]
        for gpus in (0, 1):
            d = copy.deepcopy(sportlib.decl(sport))
            lv = d.setdefault("seat", {}).setdefault("low", {})
            lv.setdefault("files", {}).update({"/opt/robot/x_robot_only.xml": "seat/x.xml",
                                               "/opt/robot/x_chain.json": "seat/x_chain.json"})
            lv["train_kit"] = {"twins": [{"name": "the robot", "model": "/opt/robot/x_robot_only.xml",
                                          "chain": "/opt/robot/x_chain.json"}], "notes": ["A sport's own note."]}
            if gpus:
                d.setdefault("pool", {})["gpus"] = gpus
            t = dict(t0)
            with mock.patch.object(sportlib, "decl", lambda s, _d=d, _o=sportlib.decl: _d if s == sport else _o(s)):
                ctx = g.task_context(d, t, tid)
                ts, _ = spec.build(ctx)
                text = instruction.render(ts, d, t, ctx)
                with self.subTest(task=tid, gpus=gpus):
                    self.assertEqual(prompt_lint.lint(text, ts, d, t, ctx, rules.rules_md(d, t, ts)), [])
                    ch5 = text.split(instruction.CHAPTERS[4])[1].split(instruction.CHAPTERS[5])[0]
                    self.assertIn("### GPU training kit", ch5)
                    self.assertIn("`/opt/train/bin/python` runs PyTorch", ch5)
                    self.assertIn("- A sport's own note.", ch5)
                    self.assertEqual("Without a GPU the kit runs on the CPU" in ch5, not ts["seat_resources"]["gpus"])
                    self.assertNotIn("Read first", text)


if __name__ == "__main__":
    unittest.main()
