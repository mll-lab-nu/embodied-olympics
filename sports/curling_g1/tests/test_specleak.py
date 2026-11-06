"""Spec leak check (core 0.5.15): nothing seat A reads during play gives the stones' true positions, which the
observation contract withholds (the player finds them in its images: capability C5). /spec gives two cameras, both
fixed: the house camera (straight down on the far house) and the head camera where the robot stands ready in the
hack (render.head_camera; every observation is taken there), so core's spec_cameras keeps their poses and they never
change. Some turns of the random player in the low-level duel (the reference reads the stones from rendered
images, which testkit.seat_reads does not draw); every number of A's /spec and of its whitelisted observation is
compared with the shot stone's and the nearest stone's true position."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT_DIR))
for d in (ROOT, os.path.join(ROOT, "framework"), SPORT_DIR):   # framework/: skilleval (the toolkit's contracts)
    if d not in sys.path:
        sys.path.insert(0, d)

import curling as C  # noqa: E402
from core import testkit  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = os.path.join(SPORT_DIR, "plugin.py")
SPORT = load_plugin(PLUGIN)
GRANTED = ("observe.your_last_delivery.",)        # the own robot's record of its own delivery (sensors, fault)


def truth(m):
    """The stone nearest the tee (the shot stone) and the stone nearest the hack, (0, 0) while the sheet is empty."""
    st = m.g.sheet.stones
    shot = min(st, key=lambda s: (s["x"] ** 2 + (s["y"] - C.TEE_Y) ** 2), default={"x": 0.0, "y": 0.0})
    near = min(st, key=lambda s: s["y"], default={"x": 0.0, "y": 0.0})
    return {"shot.x": shot["x"], "shot.y": shot["y"], "near.x": near["x"], "near.y": near["y"]}


def test_no_true_stone_position_duel():
    cfg = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    reads, truths = testkit.seat_reads(SPORT, cfg, truth, plugin=PLUGIN, names={"A": "random", "B": "random"},
                                       steps=24, every=1)
    assert len(reads) >= 5 and {"shot.y", "near.y"} & set(testkit.moved(truths, 0.5)), testkit.moved(truths, 0.1)
    leaks = testkit.following(reads, truths, tol=0.05, min_range=0.5, skip=GRANTED)
    assert not leaks, leaks
    cams = {p: {r[p] for r in reads} for p in reads[0] if p.startswith("spec.cameras")}
    assert cams and all(len(v) == 1 for v in cams.values()), {p: v for p, v in cams.items() if len(v) > 1}


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
