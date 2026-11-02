"""SPECLEAK (11-02, revision 17, core 0.5.14): nothing a seat reads while it flies tells it the drone's true position.
Revision 14 took position and velocity out of the telemetry, but GET /spec read Match.cameras() at every request and
returned the FPV camera's true world pose 30 ms old (EXPLOIT-DRONE 11-02). Now the camera entry carries its `mount`
and the core drops the pose. A few hundred steps of the built-in players; every number of the seat's /spec and of its
whitelisted observation (what /observe and /status give) is compared with the true position of every drone."""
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


def truth(m):
    out = {}
    for s, r in m.ev.heat.races.items():
        for i, v in enumerate(r.truth()["position"]):
            out[f"{s}.pos[{i}]"] = v
    return out


def check(fmt, seats, level="low"):
    cfg = MatchConfig(sport="drone", format=fmt, seats=seats, seed=1, first="A", action_level=level, level=2)
    reads, truths = testkit.seat_reads(SPORT, cfg, truth, plugin=PLUGIN, steps=400, every=5)
    assert len(reads) >= 5 and testkit.moved(truths, 0.5), (len(reads), truths[:1], truths[-1:])
    leaks = testkit.following(reads, truths, tol=0.3, min_range=0.5)
    assert not leaks, leaks
    for r in reads[1:]:
        assert not any(p.startswith("spec.cameras") and (".pos[" in p or ".lookat[" in p) for p in r), sorted(r)[:5]


def test_spec_has_no_true_position_racing():
    check("racing", ("A",))


def test_spec_has_no_true_position_duel():
    check("duel", ("A", "B"))


def test_spec_camera_is_the_mount():
    from core import local
    cfg = MatchConfig(sport="drone", format="racing", seats=("A",), seed=1, action_level="low", level=1)
    m = SPORT.build(cfg)
    sp = local.seat_spec(SPORT, cfg, "A", m, plugin=PLUGIN)
    cam = sp["cameras"][0]
    assert cam["name"] == "fpv" and "pos" not in cam and "lookat" not in cam and "up" not in cam, cam
    assert cam["mount"]["position_m"] == [0.07, 0.0, 0.02] and cam["focal_px"] > 0
    assert "world_definition" not in sp["camera"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
