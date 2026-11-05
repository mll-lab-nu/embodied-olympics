"""SPECLEAK (11-02, core 0.5.15): nothing a seat reads during play gives the true position of the ball or of the other
team's robots beyond what SSL grants (`vision`: SSL-Vision's noisy detections, `tracked`: the tracker's output; the own
robots' `robots` state is their radio feedback, S14). soccer_ssl has no cameras, so /spec had no camera pose to leak; this test
keeps it so. A few hundred steps of the reference in the duel; every number of seat A's /spec and of its whitelisted
observation outside vision / tracked / robots is compared with team B's robots and the ball (world and team frame,
metres and millimetres)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT_DIR))
for d in (ROOT, os.path.join(ROOT, "framework"), SPORT_DIR):   # framework/: skilleval (the plan workers)
    if d not in sys.path:
        sys.path.insert(0, d)

from core import testkit  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = os.path.join(SPORT_DIR, "plugin.py")
SPORT = load_plugin(PLUGIN)

GRANTED = ("observe.vision.", "observe.tracked.", "observe.robots.")


def truth(m):
    """Team B's (yellow) robots and the ball, world frame (following() also tries the mirrored team frame)."""
    w, mine = m.w, m.team_of_seat("A")
    out = {}
    for rid in w.ids:
        if rid[0] != mine:
            p, _ = w.robot_pose(rid)
            out[f"{rid[0]}{rid[1]}.x"], out[f"{rid[0]}{rid[1]}.y"] = p[0], p[1]
    b = w.ball.pos
    out["ball.x"], out["ball.y"] = float(b[0]), float(b[1])
    return out


def test_no_true_state_beyond_vision_duel():
    cfg = MatchConfig(sport="soccer_ssl", format="duel", seats=("A", "B"), seed=3, first="A", action_level="high")
    reads, truths = testkit.seat_reads(SPORT, cfg, truth, plugin=PLUGIN, names={"A": "reference", "B": "reference"},
                                       steps=600, every=10)
    assert len(reads) >= 5 and testkit.moved(truths, 0.5), (len(reads), testkit.moved(truths, 0.2))
    leaks = testkit.following(reads, truths, tol=0.2, min_range=0.5, skip=GRANTED, scales=(1.0, 1000.0))   # m, mm
    assert not leaks, leaks
    assert not any(p.startswith("spec.cameras") for p in reads[-1])


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
