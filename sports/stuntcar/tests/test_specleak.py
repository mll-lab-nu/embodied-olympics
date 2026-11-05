"""SPECLEAK (11-02, stuntcar-11, core 0.5.15): GET /spec gives the camera's mount, never a live world pose (stuntcar-16:
the driver's camera, mounted on the body). Before,
every /spec read called Match.cameras(), whose pose follows the INS estimate (which the state gives anyway: `ins`).
A few hundred steps of the reference; every number of the seat's /spec and of its whitelisted observation other than
`ins` (what /observe and /status give) is compared with the car's true position."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _d in (str(_ROOT), str(_ROOT / "framework")):   # framework/: skilleval (the skill contracts the plugin imports)
    if _d not in sys.path:
        sys.path.insert(0, _d)

from core import local, testkit
from core.episode import load_plugin
from core.sport import MatchConfig

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)

GRANTED = ("observe.ins.",)          # the car computer's INS estimate (sport.toml [observation])


def truth(m):
    r = m.ev.run
    return {f"car.pos[{i}]": float(v) for i, v in enumerate(r.d.xpos[r.bid])}


def check(fmt, level):
    cfg = MatchConfig(sport="stuntcar", format=fmt, seats=("A",), seed=1, first="A", action_level=level, level=1)
    reads, truths = testkit.seat_reads(SPORT, cfg, truth, plugin=PLUGIN, names={"A": "reference"}, steps=600,
                                       every=5)
    assert len(reads) >= 5 and testkit.moved(truths, 1.0), (len(reads), truths[:1], truths[-1:])
    leaks = testkit.following(reads, truths, tol=0.3, min_range=1.0, skip=GRANTED)
    assert not leaks, leaks
    for r in reads:
        assert not any(p.startswith("spec.cameras") and (".pos[" in p or ".lookat[" in p) for p in r)


def test_spec_has_no_true_position_trickopen():
    check("trickopen", "low")


def test_spec_camera_is_the_mount():
    cfg = MatchConfig(sport="stuntcar", format="trickopen", seats=("A",), seed=1, action_level="low", level=1)
    cam = local.seat_spec(SPORT, cfg, "A", SPORT.build(cfg), plugin=PLUGIN)["cameras"][0]
    assert cam["name"] == "driver" and not any(k in cam for k in ("pos", "lookat", "up")), cam
    assert len(cam["mount"]["position_in_body_m"]) == 3 and cam["focal_px"] > 0


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
