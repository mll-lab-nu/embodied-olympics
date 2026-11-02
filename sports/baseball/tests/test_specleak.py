"""SPECLEAK (11-02, core 0.5.15): nothing a seat reads during play (/spec, its whitelisted observation) gives the ball's
true position or the other side's robots' beyond what the observation grants (its own robots' state). A few hundred
steps of the check player against the official opponent (single) and against itself (duel); every number of the
seat's /spec and observation is compared with the ball and the other side's robots (both frames: mirrored too). The
head cameras in /spec are mounts (body and position on it), never a pose in the world; only the broadcast's two fixed
cameras keep theirs (core/tests/test_spec_cameras.py)."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _d in (str(_ROOT), str(_ROOT / "framework"), str(Path(__file__).resolve().parents[1])):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from core import local, testkit  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
GRANTED = ("observe.robots.",)          # the own robots' state (pose, joints, what they hold)


def truth(m):
    seat_side = m.side_of_seat(m.cfg.seats[0])
    out = {}
    for e, i in m.on_field(m.other(seat_side)).items():
        st = m.W.team.state(i)
        out[f"{e}.x"], out[f"{e}.y"] = float(st["x"]), float(st["y"])
    for j, v in enumerate(m.W.ball_pos()):
        out[f"ball[{j}]"] = float(v)
    return out


def check(fmt, seats):
    cfg = MatchConfig(sport="baseball", format=fmt, seats=seats, seed=1, first="A", action_level="high")
    reads, truths = testkit.seat_reads(SPORT, cfg, truth, plugin=PLUGIN, steps=600, every=5)
    assert len(reads) >= 5 and testkit.moved(truths, 0.5), (len(reads), testkit.moved(truths, 0.1))
    leaks = testkit.following(reads, truths, tol=0.1, min_range=0.5, skip=GRANTED)
    assert not leaks, leaks
    poses = {p for r in reads for p in r if p.startswith("spec.cameras") and (".pos[" in p or ".lookat[" in p)}
    moving = [p for p in poses if len({r.get(p) for r in reads}) > 1]
    assert not moving, moving                         # a world pose only for the broadcast's fixed cameras


def test_no_true_state_beyond_own_robots_single():
    check("single", ("A",))


def test_no_true_state_beyond_own_robots_duel():
    check("duel", ("A", "B"))


def test_spec_head_cameras_are_mounts():
    cfg = MatchConfig(sport="baseball", format="single", seats=("A",), seed=1, first="A", action_level="high")
    m = SPORT.build(cfg)
    cams = local.seat_spec(SPORT, cfg, "A", m, plugin=PLUGIN)["cameras"]
    heads = [c for c in cams if "mount" in c]
    assert heads, [c.get("name") for c in cams]
    for c in heads:
        assert not any(k in c for k in ("pos", "lookat", "up")) and c["mount"]["body"], c
        assert len(c["mount"]["position_m"]) == 3 and c["width"] > 0, c
    fixed = {c["name"]: c for c in cams if "mount" not in c}
    assert set(fixed) == {"broadcast", "centrefield"}, fixed      # the broadcast's two cameras keep their world pose
    assert all(len(c["pos"]) == 3 and len(c["lookat"]) == 3 and len(c["up"]) == 3 for c in fixed.values()), fixed


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
