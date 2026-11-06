"""SPECLEAK (11-02, core 0.5.15): nothing a seat reads during play tells it the ball's true position or the other
side's robots' beyond what the observation grants (its own robots' state). The ball and the opponents are seen only
through the head cameras. GET /spec gave each head camera's true world pose (Sport.spec read Match.cameras() at every
request): the own robot's pose, which the observation grants anyway, but the core now drops a camera's world pose and
the head cameras carry their `mount`. A few hundred steps of the reference in the duel; every number of A's /spec and
of its whitelisted observation is compared with the ball and side B's robots (world frame, and mirrored for B's)."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _d in (str(_ROOT), str(_ROOT / "framework")):   # framework/: skilleval (the skill contracts the plugin imports)
    if _d not in sys.path:
        sys.path.insert(0, _d)

from core import local, testkit  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
GRANTED = ("observe.robots.",)      # the own robots' state
DUEL = MatchConfig(sport="beachvolleyball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")


def truth(m):
    W, out = m.W, {}
    for i in m.robots_of("B"):
        st = W.robot_state(i)
        out[f"B{i}.x"], out[f"B{i}.y"] = float(st["x"]), float(st["y"])
    for k, v in zip("xyz", W.ball.p):
        out[f"ball.{k}"] = float(v)
    return out


def test_no_true_state_beyond_own_robots_duel():
    reads, truths = testkit.seat_reads(SPORT, DUEL, truth, plugin=PLUGIN, names={"A": "reference", "B": "reference"},
                                       steps=600, every=5)
    assert len(reads) >= 5 and {"ball.x", "ball.z"} & set(testkit.moved(truths, 0.5)), testkit.moved(truths, 0.1)
    leaks = testkit.following(reads, truths, tol=0.1, min_range=0.5, skip=GRANTED)
    assert not leaks, leaks
    for r in reads:
        assert not any(p.startswith("spec.cameras") and (".pos[" in p or ".lookat[" in p or ".up[" in p) for p in r)


def test_spec_head_cameras_are_mounts():
    m = SPORT.build(DUEL)
    cams = local.seat_spec(SPORT, DUEL, "A", m, plugin=PLUGIN)["cameras"]
    assert [c["name"] for c in cams] == ["head1", "head2"], cams
    for c in cams:
        assert not any(k in c for k in ("pos", "lookat", "up")) and c["mount"]["body"], c
        assert len(c["mount"]["position_m"]) == 3 and c["focal_px"] > 0 and c["width"] > 0


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
