"""/spec never carries live world state (core 0.5.15, SPECLEAK 11-02): core/service.public_spec gives each camera's
intrinsics, and a world pose only for a camera that stays where the core first saw it; a camera with a `mount` (the
sport's declaration: it moves with a body) never shows one. Before, every /spec read called Match.cameras() and handed
a robot-mounted camera's true pose to the seat (an FPV camera's pose 30 ms old, found by the 11-02 exploit hunt).
Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_spec_cameras.py
"""
from __future__ import annotations

import math
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from core import local  # noqa: E402
from core.service import CAMERA_POSE, public_spec, spec_cameras  # noqa: E402
from core.sport import MatchBase, MatchConfig  # noqa: E402


def flat(x, p="", out=None):
    """Every number of a JSON-like value by its path."""
    out = {} if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            flat(v, f"{p}.{k}" if p else str(k), out)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            flat(v, f"{p}[{i}]", out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out[p] = float(x)
    return out


class Rig(MatchBase):
    """A robot that drives along x; a fixed camera, a camera on the robot without a declaration (`chase`), one with a
    `mount` (`onboard`), and a fixed camera the seat gets only from step 5 on (`late`, as a turn-based sport's)."""
    dt = 0.01

    def __init__(self):
        self.k, self.x = 0, 0.0

    def step(self):
        self.k += 1
        self.x += 0.05

    def cameras(self, seat, query=None):
        out = [{"name": "fixed", "pos": [0.0, -5.0, 2.0], "lookat": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
                "fovy_deg": 45.0, "width": 320, "height": 240},
               {"name": "chase", "pos": [self.x - 2.0, 0.0, 1.0], "lookat": [self.x, 0.0, 0.5], "up": [0.0, 0.0, 1.0],
                "fovy_deg": 60.0, "width": 320, "height": 240},
               {"name": "onboard", "pos": [self.x + 0.1, 0.0, 0.3], "lookat": [self.x + 1.1, 0.0, 0.3],
                "up": [0.0, 0.0, 1.0], "fovy_deg": 90.0, "width": 160, "height": 120,
                "mount": {"body": "robot", "position_m": [0.1, 0.0, 0.3]}}]
        if self.k >= 5:
            out.append({"name": "late", "pos": [3.0, 3.0, 3.0], "lookat": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
                        "fovy_deg": 30.0, "width": 64, "height": 48})
        return out


class Layer:
    def schema(self, m, seat):
        return {"noop": {}}


def by_name(cams):
    return {c["name"]: c for c in cams}


def test_mounted_camera_never_has_a_world_pose():
    m = Rig()
    for k in range(4):
        cams = by_name(spec_cameras(m, "A"))
        assert not any(key in cams["onboard"] for key in CAMERA_POSE), cams["onboard"]
        assert cams["onboard"]["mount"]["body"] == "robot"
        assert cams["onboard"]["focal_px"] > 0 and cams["onboard"]["width"] == 160
        m.step()


def test_fixed_camera_keeps_its_pose():
    m = Rig()
    for _ in range(50):
        cams = by_name(spec_cameras(m, "A"))
        assert cams["fixed"]["pos"] == [0.0, -5.0, 2.0] and cams["fixed"]["lookat"] == [0.0, 0.0, 0.0]
        m.step()


def test_undeclared_moving_camera_loses_its_pose_once_it_moves():
    m = Rig()
    first = by_name(spec_cameras(m, "A"))["chase"]
    assert first["pos"] == [-2.0, 0.0, 1.0]                 # step 0: the start pose (no live state yet)
    m.step()
    for _ in range(30):
        c = by_name(spec_cameras(m, "A"))["chase"]
        assert not any(key in c for key in CAMERA_POSE), c
        assert c["focal_px"] > 0
        m.step()
    m.x = 0.0                                              # back at the start pose: still moving, still no pose
    assert "pos" not in by_name(spec_cameras(m, "A"))["chase"]


def test_late_fixed_camera_has_its_pose():
    m = Rig()
    spec_cameras(m, "A")
    for _ in range(5):
        m.step()
    for _ in range(5):
        c = by_name(spec_cameras(m, "A"))["late"]
        assert c["pos"] == [3.0, 3.0, 3.0], c
        m.step()


def test_public_spec_has_no_number_that_follows_the_robot():
    """The property itself: over 300 steps no number of /spec tracks the robot's true x (within 0.5 m and moving)."""
    m = Rig()
    cfg = MatchConfig(sport="rig", format="single", seats=("A",), seed=1)
    reads, xs = [], []
    for k in range(300):
        if k % 10 == 0:
            reads.append(flat(public_spec(None, cfg, "A", m, Layer(), {})))
            xs.append(m.x)
        m.step()
    paths = set.intersection(*(set(r) for r in reads))
    for p in paths:
        v = [r[p] for r in reads]
        assert max(v) - min(v) < 1e-9 or max(abs(a - b) for a, b in zip(v, xs)) > 0.5, (p, v[:5])
    assert any(r.get("cameras[0].pos[1]") == -5.0 for r in reads)


def test_seat_spec_through_local():
    """core/local.seat_spec (the checks, the task facts, the practice player) goes through the same rule."""
    m = Rig()

    class S:
        name, protocol, revision = "rig", "realtime", "rig-1"

        @staticmethod
        def action_layer(level):
            return Layer()

        @staticmethod
        def build(cfg):
            return m

    cfg = MatchConfig(sport="rig", format="single", seats=("A",), seed=1)
    sp0 = local.seat_spec(S, cfg, "A", m)
    assert by_name(sp0["cameras"])["chase"]["pos"] == [-2.0, 0.0, 1.0]
    for _ in range(10):
        m.step()
    sp = local.seat_spec(S, cfg, "A", m)
    cams = by_name(sp["cameras"])
    assert "pos" not in cams["chase"] and "pos" not in cams["onboard"] and cams["fixed"]["pos"] == [0.0, -5.0, 2.0]
    assert math.isclose(cams["chase"]["focal_px"], 120 / math.tan(math.radians(30)), rel_tol=1e-9)


def test_service_reads_the_cameras_at_step_0():
    """Service.__init__ reads every seat's cameras when it builds the match (step 0), and a turn-based sport's fixed
    camera that a seat gets only on its turn has its pose in that seat's /spec (core/tests/fixture_images)."""
    import os
    import threading
    from core.episode import load_plugin
    from core.turn import TurnService
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    plugin = str(HERE / "fixture_images" / "plugin.py")
    sport = load_plugin(plugin)
    cfg = MatchConfig(sport="fixture_images", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    svc = TurnService(sport, plugin, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    st = svc.m.__dict__.get("_ro_spec_cameras")
    assert st is not None and set(st[("first", "A")]) == {"top"} and st[("first", "B")] == {}, st
    threading.Thread(target=svc.loop, daemon=True).start()
    post = svc.routes(True)
    post["start"]("A", {})
    post["start"]("B", {})
    assert by_name(svc.spec("A")[1]["cameras"])["top"]["pos"] == [0.5, 0.5, 4]
    code, out = post["act"]("A", {"v": 0.7})
    assert code == 200, out
    post["ready"]("A", {"why": "w", "plan": "p"})
    t = time.time()
    while svc.m.to_move() != "B" or svc.m.awaiting_review not in (None, "B"):
        assert time.time() - t < 10
        time.sleep(0.01)
    assert by_name(svc.spec("B")[1]["cameras"])["top"]["pos"] == [0.5, 0.5, 4]


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    bad = 0
    for name, f in tests:
        if only and not any(o in name for o in only):
            continue
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - bad}/{len(tests)} passed" if not only else f"{bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
