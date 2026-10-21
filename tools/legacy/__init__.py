"""The legacy framework (fw-v1, review-notes/handoff/fw_code_design_zh.md, principle 6): what only the old-form tasks
use, kept so that they can still be generated and screened. The new generation path never calls it.

  skill_gen.py     the skill-contract low tasks ([modes.low] official = "skill"; task.toml legacy = true): the
                   engineering section of the instruction, the skill in the loop (one skill container per seat) and
                   the oracle's reference skill (called by tools/generate.py for such a task only)
  stage6_skill.py  tools/check stage 6 for those tasks: the post-match skill evaluation (tools/skill_eval.py) on our
                   implementation, the reference skill and the boundary baseline, and the isolation probe

ci_checks/check-legacy-isolation.sh keeps the new tasks free of them (every task outside tasks/STALE without
legacy = true).
"""
