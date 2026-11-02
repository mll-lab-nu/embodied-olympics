"""SPECLEAK (11-02, core 0.5.15): nothing seat A reads during play gives a true pose the observation withholds. The
javelin seat is granted its own robot's sensors while it is on turn (observe.body: joint encoders, the pelvis IMU, no
position) and the head camera's frames; the robot's position on the runway and the javelin's in flight are not given.
/spec `cameras` gives the head camera's mount on torso_link and its intrinsics (kit.throwing.sport.robot_camera_spec,
which replaces the core's camera list), never a world pose; this test keeps it so. The reference plays the final
until seat A's first trial is over; every number of A's /spec and of its whitelisted observation is compared with the
thrower's root position and the javelin's."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _d in (str(_ROOT), str(_ROOT / "framework")):   # framework/: skilleval (the skill contracts the plugin imports)
    if _d not in sys.path:
        sys.path.insert(0, _d)

from core import testkit  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
GRANTED = ("observe.body.",)          # the own robot's sensors (joint encoders, the pelvis IMU) while on turn
CAMERA_POSE = ("pos[", "lookat[", "up[")


def truth(m):
    W, d = m.W, m.W.data
    out = {"robot.x": d.qpos[W.root], "robot.y": d.qpos[W.root + 1]}
    for i, v in enumerate(d.xpos[W.body]):
        out[f"javelin[{i}]"] = v
    return out


def test_no_true_pose_in_spec_or_observation_single():
    cfg = MatchConfig(sport="javelin", format="single", seats=("A",), seed=1, first="A", action_level="low", level=1)
    reads, truths = testkit.seat_reads(SPORT, cfg, truth, plugin=PLUGIN, names={"A": "reference"}, steps=4000,
                                       every=10)
    assert len(reads) >= 5 and {"javelin[0]", "robot.x"} & set(testkit.moved(truths, 1.0)), testkit.moved(truths, 0.1)
    leaks = testkit.following(reads, truths, tol=0.1, min_range=0.5, skip=GRANTED)
    assert not leaks, leaks
    cams = [p for p in reads[-1] if p.startswith("spec.cameras")]
    assert cams and any(".mount." in p for p in cams), cams
    assert not [p for p in cams if any(k in p for k in CAMERA_POSE) and ".mount." not in p], cams


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
