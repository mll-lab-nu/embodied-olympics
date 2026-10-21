"""javelin's hooks for the post-match evaluator of the low level (framework/skilleval/evaluate.py; sport.toml [modes.low]
evaluator): the throwing events' evaluation (sports/_kit/throwing/lowlevel.py) for this sport.

  python3 sports/javelin/lowlevel/evaluator.py make-reference  (after a new search) rewrite lowlevel/reference/data.json
  python3 sports/javelin/lowlevel/evaluator.py make-cases      (sport image, repo root) rebuild lowlevel/cases/
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, *(q for q in (HERE.parents[1], HERE.parents[2]) if (q / "core").is_dir())):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from kit.throwing.lowlevel import COMPETITION_SEEDS, Evaluation  # noqa: E402, F401

E = Evaluation(HERE.parent)
CONTRACTS = E.contracts
skill_spec = E.skill_spec                 # the hooks of framework/skilleval/evaluate.py
platform = E.platform
api_case = E.api_case
competition_match = E.competition_match

if __name__ == "__main__":
    E.main(sys.argv[1:])
