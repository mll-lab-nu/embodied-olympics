#!/usr/bin/env python3
"""D1 (pilot-1018): the generator check of the practice service's changes. Every committed task regenerated with the
current generator must be the same, except the core's own files (environment/sim/core/**, the seat's `game` = core/
game.py): those change in every task with any core change and are refreshed when the integrator regenerates. A task
whose sport declares [devworld] is listed (its compose and instruction gain the practice service).

    python3.12 tools/practice_gencheck.py [SPORT ...]
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402


def core_file(p: str) -> bool:
    return "/environment/sim/core/" in p or p.endswith("/environment/game") or p.endswith("/environment/seat/game")


def main(argv):
    bad, dev = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        for s in generate.generated_sports(argv):
            root = generate.out_root(s)
            if root.name == "tasks" and root.parent.name == "build":
                continue
            d = generate.sportlib.decl(s)
            for tid, t in generate.tasks_of(s):
                if generate.devworld(d, t) is not None:
                    dev.append(tid)
                    continue
                new = generate.write_task(s, tid, t, Path(tmp))
                diff = [x for x in generate.same_tree(root / tid, new) if not core_file(x)] if (root / tid).is_dir() \
                    else ["missing"]
                if diff:
                    bad = 1
                    print(f"DIFF {tid}: {diff[:5]}")
    print(f"tasks with [devworld] (changed on purpose): {dev}")
    print("practice gencheck: tasks match (outside the core's own files)" if not bad else "practice gencheck: DIFF")
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
