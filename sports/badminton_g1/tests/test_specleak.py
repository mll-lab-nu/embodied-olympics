"""SPECLEAK (11-02, core 0.5.15): nothing seat A reads during play gives the shuttle's true position or the other G1's
beyond what the observation grants (its own robot's pose and racket). badminton_g1 draws its own images (camera_job:
the head cameras' poses in the image metadata are the own robot's, from its granted pose), so the core's camera path
never served a pose in /spec; this test keeps it so. A few hundred steps of the reference in the duel; every number of
A's /spec and of its whitelisted observation is compared with the shuttle and robot B (both frames: mirrored too)."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _d in (str(_ROOT), str(_ROOT / "framework")):   # framework/: skilleval (the skill contracts the plugin imports)
    if _d not in sys.path:
        sys.path.insert(0, _d)

from core import testkit
from core.episode import load_plugin
from core.sport import MatchConfig

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
GRANTED = ("observe.robot.", "observe.racket_", "observe.command.")   # the own robot, racket and stroke plan


def truth(m):
    g = m.g
    st = g.worlds[1].robot_state(0)                       # robot B (in its own frame; following() tries the mirror)
    out = {"B.x": st["x"], "B.y": st["y"]}
    for i, v in enumerate(g.sh.p):
        out[f"shuttle[{i}]"] = v
    return out


def test_no_true_state_beyond_own_robot_duel():
    cfg = MatchConfig(sport="badminton_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
    reads, truths = testkit.seat_reads(SPORT, cfg, truth, plugin=PLUGIN, names={"A": "reference", "B": "reference"},
                                       steps=600, every=5)
    assert len(reads) >= 5 and {"B.x", "shuttle[2]"} & set(testkit.moved(truths, 0.5)), (testkit.moved(truths, 0.1))
    leaks = testkit.following(reads, truths, tol=0.1, min_range=0.5, skip=GRANTED)
    assert not leaks, leaks
    assert not any(".pos[" in p and p.startswith("spec.cameras") for p in reads[-1])


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
