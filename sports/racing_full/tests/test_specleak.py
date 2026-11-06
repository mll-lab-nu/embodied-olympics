"""Spec leak check (core 0.5.15, racing-full-4): nothing a seat reads in play (GET /spec, the whitelisted observation)
follows a true pose the observation contract withholds. The front camera sits on the car, so its world pose is the car's
true pose; the observation gives that pose only as a noisy GNSS/INS fix (`own.ins`). Before core 0.5.15 every /spec read
called Match.cameras() and gave that pose (the car's true position and heading). The camera now declares its `mount`
(plugin.mount_of) and /spec gives the mount only. In format passing the defender's position is withheld too (D8).
A few hundred steps of the reference; every number of the seat's /spec and observation other than `own.ins` is
compared with the true positions of both cars.
Run: python3 sports/racing_full/tests/test_specleak.py"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _d in (str(_ROOT), str(_ROOT / "framework")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from core import local, testkit  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)

GRANTED = ("observe.own.ins.",)          # the car's own GNSS/INS fix (sport.toml [observation], with white noise)


def truth(m):
    w = m.w
    out = {}
    for s, c in w.cars.items():
        for i, v in enumerate(w.data.xpos[c.bid][:2]):
            out[f"car_{s}.pos[{i}]"] = float(v)
    return out


def check(fmt, level=1):
    cfg = MatchConfig(sport="racing_full", format=fmt, seats=("A",), seed=1, first="A", action_level="low", level=level)
    reads, truths = testkit.seat_reads(SPORT, cfg, truth, plugin=PLUGIN, names={"A": "reference"}, steps=800, every=10)
    assert len(reads) >= 5 and testkit.moved(truths, 1.0), (len(reads), truths[:1], truths[-1:])
    leaks = testkit.following(reads, truths, tol=0.3, min_range=1.0, skip=GRANTED)
    assert not leaks, leaks
    for r in reads:
        assert not any(p.startswith("spec.cameras") and (".pos[" in p or ".lookat[" in p) for p in r), \
            [p for p in r if p.startswith("spec.cameras")]


def test_spec_has_no_true_position_time_trial():
    check("time_trial")


def test_spec_has_no_true_position_passing():
    check("passing", level=1)


def test_spec_camera_is_the_mount():
    cfg = MatchConfig(sport="racing_full", format="time_trial", seats=("A",), seed=1, action_level="low", level=1)
    cam = local.seat_spec(SPORT, cfg, "A", SPORT.build(cfg), plugin=PLUGIN)["cameras"][0]
    assert cam["name"] == "front" and not any(k in cam for k in ("pos", "lookat", "up")), cam
    assert cam["mount"]["body"] == "your car" and len(cam["mount"]["position_m"]) == 3 and cam["focal_px"] > 0, cam


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
