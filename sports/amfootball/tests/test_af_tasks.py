"""amfootball's tasks, practice world and spectator scene (WS5): the release rows are the Engineer coach duel (fresh and
persistent) and the coach match against the scripted levels, each with the GPU, 2 h of preparation and no learned
policy; the world enforces the half-time review the TaskSpec promises (#692, core 0.5.29); the practice world offers
none / practice_player / self and never an official level; the broadcast camera frames the whole 1/3-scale field; the
StateLog header carries the spectator scene so that a render host draws a match without its seed (#688, core 0.5.28).

Run: python3 sports/amfootball/tests/test_af_tasks.py (Python >= 3.11 with numpy for the task tests; the sport's
image with MuJoCo for the scene and practice tests, each skips otherwise)."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
for p in (str(REPO), str(REPO / "tools"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import tomllib
except ModuleNotFoundError:                     # python 3.10
    import tomli as tomllib

DECL = tomllib.loads((HERE / "sport.toml").read_text())


def task_dir(t: dict) -> str:
    """A [[tasks]] entry's directory name, as tools/generate.py writes it: <sport>-<format>-<track>[-persistent]-
    standard."""
    return "-".join(["amfootball", t["format"], t["track"]] + (["persistent"] if t.get("continuity") == "persistent"
                                                                else []) + ["standard"])


RELEASE = ("amfootball-duel-engineer-standard",
           "amfootball-duel-engineer-persistent-standard",
           "amfootball-match-engineer-standard")


def _mujoco():
    try:
        import mujoco  # noqa: F401
    except ImportError:
        return False
    try:
        import kit  # noqa: F401  (the assembled simulator's shared kit)
    except ImportError:                          # a repository checkout: sports/_kit is the kit
        import importlib
        sys.path.insert(0, str(REPO / "sports"))
        sys.modules["kit"] = importlib.import_module("_kit")
    return True


def _generator():
    try:
        import numpy  # noqa: F401
        import generate as g
        import sportlib
        return g, sportlib
    except ImportError:
        return None, None


class Tasks(unittest.TestCase):
    def test_release_rows_are_engineer_only(self):
        """11-03: the release is the Engineer track only; the duel (fresh and persistent) and the match vs the
        scripted levels, each with the seat's GPU half and 2 h of preparation (a humanoid Engineer seat, STANDARDS C1)."""
        tasks = DECL["tasks"]
        self.assertEqual(tuple(task_dir(t) for t in tasks), RELEASE)
        for t in tasks:
            self.assertEqual((t["track"], t["action_level"]), ("engineer", "low"), task_dir(t))
            self.assertEqual(t["pool"]["gpus"], 1, task_dir(t))
            self.assertEqual(t["timing"]["start_timeout_s"], 7200, task_dir(t))
        self.assertEqual([t.get("continuity") for t in tasks], [None, "persistent", None])
        self.assertEqual(DECL["seat"]["low"]["policies"], [])
        self.assertEqual(DECL["formats"]["match"]["levels"], [1, 2, 3])

    def test_world_enforces_the_taskspec_review_windows(self):
        """#692 (core 0.5.29): the runtime TaskSpec carries review.windows_s, so the world's review window at half
        time is the 600 s the instruction promises, every other unit (a score with its try, a field goal) 120 s."""
        g, sportlib = _generator()
        if g is None:
            self.skipTest("no numpy / generator")
        from types import SimpleNamespace
        from core.realtime import RealtimeService
        T = g.core_taskspec()
        n = 0
        with tempfile.TemporaryDirectory() as tmp:
            for tid, t in g.tasks_of("amfootball"):
                d = g.task_decl(sportlib.decl("amfootball"), t)
                rv = g.task_v1(d, t, tid)["ts"]["review"]
                self.assertEqual(rv["windows_s"], {"half_time": 600.0}, tid)
                self.assertEqual(rv["window_s"], 120.0, tid)
                path = Path(tmp) / f"{tid}.json"
                path.write_text(json.dumps(g.taskspec(d, t, tid)))
                T.reset()
                world = SimpleNamespace(ts=T.load({"RO_TASKSPEC": str(path)}))
                self.assertEqual(RealtimeService.review_window(world, "half_time"), 600.0, tid)
                for reason in (None, "touchdown", "field_goal", "unit"):
                    self.assertEqual(RealtimeService.review_window(world, reason), 120.0, (tid, reason))
                n += 1
        T.reset()
        self.assertEqual(n, len(RELEASE))

    def test_no_foreign_hidden_seed_registration(self):
        """A registration copied from another sport would commit to that sport's private seeds: the set is this
        sport's own (tools/seeds.py new amfootball, handoff ws5.md) or none yet."""
        reg = (DECL.get("official") or {}).get("hidden_seeds")
        pub = HERE / "seed_commitments.json"
        if reg is None:
            self.assertFalse(pub.exists(), "commitments without a registration")
            return
        d = json.loads(pub.read_text())
        self.assertEqual((d["sport"], d["sha256"]), ("amfootball", reg["sha256"]))
        self.assertNotEqual(reg["sha256"], "c84fa6662d8d3601b971b9767bf9c5aeec89652b73d8b3121b7908d11fb4b451",
                            "flagfootball's registration")
        self.assertEqual(set(reg["counts"]), {"duel", "match/L2", "match/L3"})


class Broadcast(unittest.TestCase):
    def test_broadcast_camera_frames_the_whole_field(self):
        """The [broadcast] camera (the spectator video and the live channel) sees both end lines and both side lines
        with a margin: every corner of the field with its 1 m border projects inside the 640 x 360 image."""
        cam = DECL["broadcast"]["camera"]
        pos, look = [float(v) for v in cam["pos"]], [float(v) for v in cam["lookat"]]
        f = [look[i] - pos[i] for i in range(3)]
        nf = math.sqrt(sum(v * v for v in f))
        f = [v / nf for v in f]
        r = [f[1], -f[0], 0.0]                                   # right = f x up(z)
        nr = math.hypot(r[0], r[1])
        r = [v / nr for v in r]
        u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]
        th = math.tan(math.radians(cam["fovy_deg"]) / 2)
        tw = th * cam["width"] / cam["height"]
        import afconst as C
        X, Y = C.END_X + getattr(C, "BORDER", 1.0), C.HALF_W + getattr(C, "BORDER", 1.0)
        for x in (-X, X):
            for y in (-Y, Y):
                d = [x - pos[0], y - pos[1], 0.0 - pos[2]]
                z = sum(d[i] * f[i] for i in range(3))
                px = sum(d[i] * r[i] for i in range(3)) / z / tw
                py = sum(d[i] * u[i] for i in range(3)) / z / th
                self.assertTrue(z > 0 and abs(px) <= 0.98 and abs(py) <= 0.98, (x, y, round(px, 3), round(py, 3)))

    def test_header_scene_rebuilds_without_the_seed(self):
        """#688 (core 0.5.28): the StateLog header's scene is the spectator scene, the same for every seed (a render
        host has no seed), and scene_from_header gives it back from a checkout of this code."""
        if not _mujoco():
            self.skipTest("no MuJoCo (run in the sport's image)")
        from core import spectator
        from core.episode import load_plugin
        from core.sport import MatchConfig
        plugin = str(HERE / "plugin.py")
        sport = load_plugin(plugin)
        heads = []
        for seed in (1, 22):
            cfg = MatchConfig(sport="amfootball", format="duel", seats=("A", "B"), seed=seed, first="A",
                              action_level="low")
            heads.append(spectator.header_scene(sport, plugin, cfg, sport.build(cfg), DECL, environ={}))
        a, b = heads
        self.assertIn("scene", a)
        self.assertEqual(a["scene"], b["scene"])
        self.assertEqual(a["camera"]["name"], "broadcast")
        got = spectator.scene_from_header(a, REPO)
        self.assertIsNotNone(got)
        want, what = spectator.spectator_scene(sport, plugin, cfg)
        self.assertEqual((got[0].xml, dict(got[0].assets), got[1]), (want.xml, dict(want.assets), what))


class Practice(unittest.TestCase):
    def test_practice_opponents_and_no_official_level(self):
        """C3: the practice world offers none / practice_player / self (the duel's world with the practice player on
        team B at the high level), never an official level; seeds are offset from the match's."""
        self.assertEqual(DECL["devworld"]["opponents"], ["none", "practice_player", "self"])
        pp = DECL["devworld"]["practice_player"]
        self.assertEqual((pp["official"], pp["truth_state"], pp["level"]), (False, True, "high"))
        self.assertEqual(pp["platform_levels"], [21])
        if not _mujoco():
            self.skipTest("no MuJoCo (run in the sport's image)")
        from core.sport import Refused
        from core.episode import load_plugin
        from core.sport import MatchConfig
        sport = load_plugin(str(HERE / "plugin.py"))
        cfg = MatchConfig(sport="amfootball", format="duel", seats=("A", "B"), seed=7, first="A", action_level="low")
        for opp, fmt, seats in (("none", "match", ("A",)), ("practice_player", "duel", ("A", "B")),
                                ("self", "duel", ("A", "B"))):
            c = sport.practice_config(cfg, "B", opp, 3, None)
            self.assertEqual((c.format, tuple(c.seats), c.seed, c.level), (fmt, seats, 1_000_003, None), opp)
        for bad in ("L3", "3", "official"):
            with self.assertRaises(Refused):
                sport.practice_config(cfg, "A", bad, 3, None)

    def test_practice_set_places_a_live_loose_ball(self):
        """[devworld] set: {"ball": {"loose": [x, y]}} puts a live loose ball on the turf (a fumble to practise
        recoveries); {"xy"} a dead ball at its spot; one form at a time."""
        if not _mujoco():
            self.skipTest("no MuJoCo (run in the sport's image)")
        from core.episode import load_plugin
        from core.sport import MatchConfig, Refused
        sport = load_plugin(str(HERE / "plugin.py"))
        cfg = MatchConfig(sport="amfootball", format="duel", seats=("A", "B"), seed=7, first="A", action_level="low")
        m = sport.build(sport.practice_config(cfg, "A", "self", 4, None))
        out = sport.practice_set(m, "A", {"robots": {"3": {"xy": [1.0, 2.0], "yaw": 0.0}}, "ball": {"loose": [2.0, 0.5]}})
        self.assertEqual(out["placed"], ["robots.3", "ball"])
        self.assertEqual((m.w.ball_state, m.w.state, m.w.holder), ("loose", "play", None))
        self.assertAlmostEqual(float(m.w.ball_pos()[0]), 2.0, places=6)
        sport.practice_set(m, "A", {"ball": {"xy": [0.0, 0.0]}})
        self.assertNotEqual(m.w.ball_state, "loose")
        with self.assertRaises(Refused):
            sport.practice_set(m, "A", {"ball": {"xy": [0.0, 0.0], "loose": [1.0, 0.0]}})


if __name__ == "__main__":
    unittest.main()
