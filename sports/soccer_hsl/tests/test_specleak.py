"""SPECLEAK (11-02, soccer-rc-12, core 0.5.14): nothing a seat reads during play tells it a robot's true pose beyond
what the observation grants (its own robots' pose: exact in the coach formats, leg odometry in team / team_match) or
the ball's. GET /spec read Match.cameras() at every request and returned each own head camera's true world pose, i.e.
the robot's exact pose, also in the formats without exact self-localization. Now every head camera carries its
`mount` and the core drops the pose. A few hundred steps of the built-in players; every number of the seat's /spec and
of its whitelisted observation (what /observe and /status give) is compared with every robot's true position and the
ball's (world frame, and mirrored for team B's frame)."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _d in (str(_ROOT), str(_ROOT / "framework")):   # framework/: skilleval (the skill contracts the plugin imports)
    if _d not in sys.path:
        sys.path.insert(0, _d)

HERE = Path(__file__).resolve().parents[1]
from core import local, testkit  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
import plugin as P  # noqa: E402  (the plugin's directory is on sys.path now)

GRANTED = ("observe.robots.",)      # the own robots' state: exact pose (coach formats) or leg odometry (team formats)


def truth(m):
    w = m.w
    out = {}
    for name, r in w.rob.items():
        xy = r.xy(w.d)
        out[f"{name}.x"], out[f"{name}.y"] = float(xy[0]), float(xy[1])
    bx, by = w.ball_xy()[:2]
    out["ball.x"], out["ball.y"] = float(bx), float(by)
    return out


class Walker:
    """Walks its robots in turn (one walk command per act): forward with a slow turn, so every robot moves."""

    def __init__(self, robots, k):
        self.robots, self.n, self.k = robots, 0, k

    def act(self, view):
        r = self.robots[self.n % len(self.robots)]
        self.n += 1
        return {"type": "walk", "v": [0.9, 0.3 * self.k, 0.25], "entity": r}


def check(fmt, seat=None, steps=600):
    cfg = MatchConfig(sport="soccer_hsl", format=fmt, seats=P.FORMAT_SEATS[fmt], seed=1, first="A",
                      action_level="high", sides=P.FORMAT_SIDES[fmt])
    players = {s: Walker([r[1] for r in P.robots_of(s)], i) for i, s in enumerate(cfg.seats)}
    reads, truths = testkit.seat_reads(SPORT, cfg, truth, plugin=PLUGIN, steps=steps, every=5, seat=seat,
                                       players=players)
    assert len(reads) >= 5 and len(testkit.moved(truths, 1.0)) >= 2, (len(reads), testkit.moved(truths, 0.3))
    leaks = testkit.following(reads, truths, tol=0.3, min_range=1.0, skip=GRANTED)
    assert not leaks, leaks
    for r in reads:
        assert not any(p.startswith("spec.cameras") and (".pos[" in p or ".lookat[" in p) for p in r)


def test_spec_has_no_true_pose_team():
    check("team", seat="A1")


def test_spec_has_no_true_pose_duel():
    check("duel")


def test_spec_head_camera_is_the_mount():
    fmt = "team"
    cfg = MatchConfig(sport="soccer_hsl", format=fmt, seats=P.FORMAT_SEATS[fmt], seed=1, first="A",
                      action_level="high", sides=P.FORMAT_SIDES[fmt])
    m = SPORT.build(cfg)
    cams = local.seat_spec(SPORT, cfg, "A1", m, plugin=PLUGIN)["cameras"]
    assert [c["name"] for c in cams] == ["robot1"], cams
    c = cams[0]
    assert not any(k in c for k in ("pos", "lookat", "up")) and c["mount"]["body"] and len(c["mount"]["position_m"]) == 3
    assert c["focal_px"] > 0 and c["width"] > 0


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
