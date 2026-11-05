"""billiards_g1's feasibility gate (B9, feasibility A: every turn has at least one playable stroke): the record of
screen/b9.py (tests/b9_record.json) passes 90 %, and its sample turns replay to the recorded verdicts (in the sport's
image: pooltool)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
for _p in (str(SPORT / "screen"), str(SPORT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

B9_RECORD = HERE / "b9_record.json"            # screen/b9.py's record (screen/ is not in a task's simulator)


def test_b9_feasibility_record():
    """>= 90 % of the recorded turns (>= 100 racks) give the robot a playable stroke with a legal first contact."""
    rec = json.loads(B9_RECORD.read_text())
    assert rec["racks"] >= 100 and rec["turns"] >= 1000, rec
    assert rec["feasible"] / rec["turns"] >= 0.90, (rec["share"], rec["ci95"])
    assert sum(b["turns"] for b in rec["by_situation"].values()) == rec["turns"]


def test_b9_replay():
    """The record's sample turns (a direct hit, another kind, ball in hand, an infeasible one) give their recorded
    verdicts again (where screen/ is shipped)."""
    if not (SPORT / "screen" / "b9.py").exists():
        return
    import b9
    rec = json.loads(B9_RECORD.read_text())
    b9.setup()
    assert rec["replay"]
    for row in rec["replay"]:
        assert b9.replay(row), (row["seed"], row["k"], row["how"])
