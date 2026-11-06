"""Tests of the practice service (core/practice.py, D1): the practice world's `now` and observation have the match's
shape (compare_shapes against a headless match service of the same task), the seed offset, the realtime step (acts at
the boundary, n steps, a stoppage resumed at once, the planning budget L), the turn step, refusals, and the HTTP service
(a process per world, max worlds, close). The realtime fixture (core/tests/fixture) and the turn fixture with camera and
reply images (core/tests/fixture_images). Standard library + numpy + MuJoCo; run in the sim image:
    docker run --rm --cpus 2 --memory 4g --pids-limit 256 -v $PWD:/w -w /w -e MUJOCO_GL=osmesa \\
        -e PYOPENGL_PLATFORM=osmesa ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_practice.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(READY_TIMEOUT_S="1.5", START_TIMEOUT_S="30", BARRIER_LEAD_S="0.05", RCB_ACT_RULE="program")

from core import practice  # noqa: E402
from core import spec as spec_mod  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from core.turn import TurnService  # noqa: E402

FIXTURE = str(ROOT / "core" / "tests" / "fixture" / "plugin.py")
IMAGES = str(ROOT / "core" / "tests" / "fixture_images" / "plugin.py")


def rt_cfg(seats=("A", "B"), sides=None, fmt="team"):
    return MatchConfig(sport="fixture", format=fmt, seats=tuple(seats), seed=7, slowdown=1.0, sides=sides,
                       action_level="low")


def img_cfg():
    return MatchConfig(sport="fixture_images", format="duel", seats=("A", "B"), seed=3, first="A", action_level="low")


def match_service(cls, plugin, cfg):
    for s in cfg.seats:
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    from core.episode import load_plugin
    return cls(load_plugin(plugin), plugin, cfg, Path(tempfile.mkdtemp(prefix="practice-test-")))


def test_realtime_now_shape():
    cfg = rt_cfg(("A", "B", "C"), {"A": "x", "B": "x", "C": "y"})
    svc = match_service(RealtimeService, FIXTURE, cfg)
    w = practice.PracticeWorld(FIXTURE, cfg, "A", "none", 5)
    code, st = svc.status("A", {})
    assert code == 200
    pn = w.now()
    assert practice.compare_shapes({"now": st}, {"now": pn}, spec_mod.whitelist(w.decl)) == [], \
        practice.compare_shapes({"now": st}, {"now": pn})
    assert "team_messages" in pn and "team_seq" in pn             # the team channel's keys, as in the match
    assert w.cfg.seed == practice.SEED_BASE + 5 and w.m.cfg.seed == practice.SEED_BASE + 5
    assert w.mine == ("A",)


def test_realtime_step():
    cfg = rt_cfg(("A", "B"))
    w = practice.PracticeWorld(FIXTURE, cfg, "B", "none", 0)
    assert w.mine == ("B",)
    r = w.step({"acts": [{"type": "move", "v": 0.5, "entity": "e0"}, {"type": "nope"}], "n": 10})
    assert r["results"][0]["took_effect"]["step"] == 0, r
    assert "error" in r["results"][1]
    assert r["now"]["step"] == 10 and r["now"]["pos"]["e0"] == 5.0 and r["now"]["phase"] == "running", r["now"]
    r = w.step({"acts": [], "n": 50})                  # the unit ends at step 30: resumed at once, returned early
    assert r["now"]["step"] == 30 and len(r["stoppages"]) == 1 and r["stoppages"][0]["unit"] == 0 and r["now"]["unit"] == 1, r
    assert r["now"]["world"] == "running" and not r["done"]
    while not r["done"]:
        r = w.step({"n": 50})
    assert r["result"]["reason"] == "match_over" and r["now"]["done"] and r["now"]["phase"] == "over"
    try:
        w.step({"n": 1})
        raise AssertionError("a finished world must refuse /step")
    except practice.Refused as exc:
        assert exc.code == 409


def test_realtime_world_speed_and_cameras_are_the_programs_choice():
    """core 0.5.4: /new {"realtime": true, "slowdown": S, "cameras": false} (practice.rt_speed): S in [1, 50] (default
    the match's), cameras true / false; anything else is the player's 400."""
    cfg = rt_cfg(("A",), fmt="solo")
    assert practice.rt_speed({}, cfg) == {"slowdown": float(cfg.slowdown), "cameras": True}
    assert practice.rt_speed({"slowdown": 1, "cameras": False}, cfg) == {"slowdown": 1.0, "cameras": False}
    for bad in ({"slowdown": 0.5}, {"slowdown": 51}, {"slowdown": True}, {"slowdown": "1"}, {"cameras": 1}):
        try:
            practice.rt_speed(bad, cfg)
        except practice.Refused as exc:
            assert exc.code == 400, exc
        else:
            raise AssertionError(bad)
    from core.realtime import RealtimeService
    assert RealtimeService.draw_images is True
    sub = practice._RTService.make.__code__.co_varnames
    assert "images" in sub


def test_realtime_planning_budget():
    """core 0.5.0: an act takes effect at r + L, as in the match (no reaction delay D)."""
    cfg = rt_cfg(("A",), fmt="solo")
    w = practice.PracticeWorld(FIXTURE, cfg, "A", "none", 0)
    assert not hasattr(w, "react")
    w.plan = 3                                         # as a sport's [timing] layer_delay_steps
    w.now()                                            # the seat has seen step 0
    r = w.step({"acts": [{"type": "move", "v": 1, "entity": "e1"}], "n": 2})
    assert r["results"][0].get("pending") and r["results"][0]["effect_step"] == 3, r
    r = w.step({"n": 5})                               # r + L = 0 + 3
    assert r["earlier"][0]["took_effect"]["step"] == 3 and r["now"]["pos"]["e1"] == 4.0, r


def test_realtime_delayed_effect_and_unit_drop():
    """The synchronous world's boundary step is the match's (core/acts.py Scheduler): a layer's delayed effect is
    lowered at the boundary and applied delay steps later; an act still held when the unit ends is dropped."""
    cfg = rt_cfg(("A",), fmt="solo")
    w = practice.PracticeWorld(FIXTURE, cfg, "A", "none", 0)
    w.sched.delay = 2                                  # as a layer's delay_steps
    w.now()
    r = w.step({"acts": [{"type": "move", "v": 1, "entity": "e1"}], "n": 1})
    assert r["results"][0]["took_effect"]["step"] == 0 and r["now"]["pos"]["e1"] == 0.0, r
    r = w.step({"n": 3})                               # applied at the boundary of step 2: moves in steps 2 and 3
    assert r["now"]["pos"]["e1"] == 2.0, r
    w.plan = 50                                        # the next act is held past the unit's end (step 30)
    w.now()
    r = w.step({"acts": [{"type": "move", "v": -1, "entity": "e0"}], "n": 50})
    assert r["stoppages"] and r["results"][0].get("dropped") == "unit_over", r
    assert not w.sched.pending and not w.sched.scheduled
    w.close()


def test_realtime_practice_world_writes_its_last_final_json_with_the_whole_timing():
    """X1RT 11-03: a realtime practice world's finalize writes one last final.json (not graded): phase over, its timing
    (integrity, sim_lag) over the whole match, never the reporter's percentiles of step 0."""
    from core.episode import load_plugin
    cfg = rt_cfg(("A",), fmt="solo")
    os.environ["PLAYER_MODE_A"] = "oracle"
    data = Path(tempfile.mkdtemp(prefix="practice-final-"))
    svc = practice._RTService.make(load_plugin(FIXTURE), FIXTURE, cfg, data, images=False)
    threading.Thread(target=svc.loop, daemon=True).start()
    svc.routes(True)["start"]("A", {})
    t0 = time.monotonic()
    while svc.run_steps < 60 and time.monotonic() - t0 < 30:
        time.sleep(0.02)
    svc.end("collected")
    fin = {}
    while not fin.get("finalized") and time.monotonic() - t0 < 30:
        time.sleep(0.02)
        try:
            fin = json.loads((data / "final.json").read_text())
        except (OSError, ValueError):
            pass
    assert fin["phase"] == "over" and fin["finalized"] and svc.finalized, fin.get("phase")
    assert "as_of_step" not in fin["integrity"] and "as_of_step" not in fin["sim_lag"]     # the whole match's
    assert fin["integrity"]["costs"]["step"]["n"] == svc.run_steps >= 60


def test_a_slow_gate_write_at_the_start_is_no_lag():
    """X1RT 11-03: the run's first step is due a period after the development-world gate's write (a slow write of
    that file, 70 ms once on a g4, was counted as the world's lag and caught up step after step)."""
    from core.episode import load_plugin
    cfg = rt_cfg(("A",), fmt="solo")
    os.environ["PLAYER_MODE_A"] = "oracle"
    data = Path(tempfile.mkdtemp(prefix="practice-gate-"))
    svc = practice._RTService.make(load_plugin(FIXTURE), FIXTURE, cfg, data, images=False)
    gate = svc.devgate
    svc.devgate = lambda state, **kw: (time.sleep(0.15) if state == "running" else None, gate(state, **kw))
    threading.Thread(target=svc.loop, daemon=True).start()
    svc.routes(True)["start"]("A", {})
    t0 = time.monotonic()
    while svc.run_steps < 30 and time.monotonic() - t0 < 30:
        time.sleep(0.02)
    lag = max(svc.costs.mx["lag"], 0.0)
    svc.end("collected")
    assert svc.run_steps >= 30 and lag < 0.1, lag


def test_the_first_phase_over_final_json_has_the_last_steps_timing():
    """X1RT 11-03: the reporter's first final.json after the end (phase over; a reader may take that one) has the
    percentiles of the last step, not the mid-match ones of up to HEAVY_EVERY_S before (step 0's in a short match)."""
    from core.episode import load_plugin
    cfg = rt_cfg(("A",), fmt="solo")
    os.environ["PLAYER_MODE_A"] = "oracle"
    data = Path(tempfile.mkdtemp(prefix="practice-over-"))
    svc = practice._RTService.make(load_plugin(FIXTURE), FIXTURE, cfg, data, images=False)
    svc.finalize = lambda: None                        # only the reporter's writes
    threading.Thread(target=svc.loop, daemon=True).start()
    svc.routes(True)["start"]("A", {})
    t0 = time.monotonic()
    while svc.heavy["integrity"] is None and time.monotonic() - t0 < 30:
        time.sleep(0.01)
    while svc.run_steps < 60 and time.monotonic() - t0 < 30:
        time.sleep(0.02)
    assert svc.heavy["integrity"]["as_of_step"] < 60, svc.heavy["integrity"]["as_of_step"]
    svc.end("collected")
    svc.write_final()
    fin = json.loads((data / "final.json").read_text())
    assert fin["phase"] == "over" and fin["integrity"]["as_of_step"] == svc.run_steps >= 60, fin["integrity"]["as_of_step"]
    assert fin["sim_lag"]["as_of_step"] == svc.run_steps and fin["integrity"]["costs"]["step"]["n"] >= 60


def test_self_opponent():
    cfg = rt_cfg(("A", "B"), fmt="duel")
    w = practice.PracticeWorld(FIXTURE, cfg, "A", "self", 0)
    assert w.mine == ("A", "B")
    r = w.step({"acts": {"A": [{"type": "move", "v": 1}], "B": [{"type": "move", "v": -1}]}, "n": 1})
    assert all("took_effect" in x for x in r["results"]), r
    assert w.m.scores() == {"A": 1.0, "B": -1.0}
    nb = r["now_by_seat"]                              # every controlled seat's `now`, without images
    assert set(nb) == {"A", "B"} and nb["B"]["pos"]["e0"] == -1.0 and nb["A"] == r["now"], r
    w1 = practice.PracticeWorld(FIXTURE, cfg, "A", "none", 0)
    assert "now_by_seat" not in w1.step({"n": 1})


class _Mirror:
    """A practice player for the fixture: it moves its entity against the seat's last observed position."""

    def __init__(self, spec, seat, seed):
        self.seat, self.n = seat, 0

    def act(self, view):
        self.n += 1
        return {"type": "move", "v": -1}


def _pp_fixture(tmp: Path, extra: str = "") -> str:
    """The realtime fixture with a declared practice player (sport.toml [devworld.practice_player])."""
    import shutil
    d = tmp / "fixture"
    shutil.copytree(ROOT / "core" / "tests" / "fixture", d)
    toml = (d / "sport.toml").read_text()
    if "[devworld]" not in toml:
        toml += '\n[devworld]\nopponents = ["none", "practice_player", "self"]\n'
    toml += '\n[devworld.practice_player]\nname = "practice_player"\nofficial = false\nplayer = "test_practice:_Mirror"\nevery = 2\n' + extra
    (d / "sport.toml").write_text(toml)
    return str(d / "plugin.py")


def test_practice_player_opponent():
    """The black-box practice player (core/practice_player.py): it drives the seats that are not yours, every `every` steps, from the
    observation of its seat, through the same action layer; without a practice player connection the opponent is refused."""
    from core import practice_player as pp_mod
    with tempfile.TemporaryDirectory() as tmp:
        plugin = _pp_fixture(Path(tmp))
        cfg = rt_cfg(("A", "B"), fmt="duel")
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        from core import taskspec
        taskspec.reset()
        try:
            practice.PracticeWorld(plugin, cfg, "A", "practice_player", 0)
            raise AssertionError("a practice player world without a practice player connection must be refused")
        except practice.Refused as exc:
            assert exc.code == 409
        os.environ["PRACTICE_PLAYER_LOCAL"] = "test_practice:_Mirror"
        taskspec.reset()
        try:
            w = practice.PracticeWorld(plugin, cfg, "A", "practice_player", 0)
            assert w.mine == ("A",) and w.pp_seats == ("B",) and isinstance(w.pp, pp_mod.Local)
            r = w.step({"acts": [{"type": "move", "v": 1}], "n": 4})
            assert r["practice_player"]["acts"] == 2 and r["practice_player"]["faults"] == 0, r       # it observed at steps 0 and 2
            assert w.m.scores()["B"] < 0, w.m.scores()
            view = w.pp_view("B")
            assert view["state"]["seat"] == "B" and "step" in view["state"], view
            w.close()
        finally:
            os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
            taskspec.reset()


def test_practice_player_images_every():
    """X1RT 11-03: [devworld.practice_player] images_every: the practice player's observations carry the images (are
    drawn) only at steps that are its multiples (default: every observation; 0: never); between them the state only."""
    from core import taskspec
    for extra, drawn_at in (("", [0, 2, 4, 6]), ("images_every = 4\n", [0, 4]), ("images_every = 0\n", [])):
        with tempfile.TemporaryDirectory() as tmp:
            plugin = _pp_fixture(Path(tmp), extra)
            os.environ["PRACTICE_PLAYER_LOCAL"] = "test_practice:_Mirror"
            taskspec.reset()
            try:
                w = practice.PracticeWorld(plugin, rt_cfg(("A", "B"), fmt="duel"), "A", "practice_player", 0)
                seen, observe = [], w.observe_seat
                w.observe_seat = lambda seat, body: (seen.append(int(w.m.k)), observe(seat, body))[1]
                r = w.step({"acts": [], "n": 8})
                assert r["practice_player"]["acts"] == 4, r
                assert seen == drawn_at, (extra, seen)
                assert w.pp_view("B", False)["observation"] == {}
                w.close()
            finally:
                os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
                taskspec.reset()


class _PairPP:
    """A practice player for the fixture that drives both of its entities with one batch {"acts": [...]} at every call."""
    second = {"type": "move", "v": -0.5, "entity": "e1"}

    def __init__(self, spec, seat, seed):
        pass

    def act(self, view):
        return {"acts": [{"type": "move", "v": -1, "entity": "e0"}, dict(self.second)]}


class _PairOutOfRangePP(_PairPP):
    second = {"type": "move", "v": 5, "entity": "e1"}          # the layer refuses this act alone


class _PairTwicePP(_PairPP):
    second = {"type": "move", "v": -0.5, "entity": "e0"}       # e0 twice: the whole batch is refused


def test_practice_player_batch_in_a_stepped_world():
    """core 0.5.40: in a stepped (/step) world the practice player may answer with a batch {"acts": [...]} (one act per
    entity), taken as in-process play and the match take it (core/local.py receive): its acts queued together, an
    act the layer refuses refused alone, a malformed batch refused whole. Counts are per act. Before, pp_step parsed
    the body as one act and refused every batch."""
    from core import taskspec
    # every = 2: it decides at steps 0 and 2; n = 4 steps of e0 at -1 and e1 at -0.5 from step 0
    for cls, acts, refused, b in (("_PairPP", 4, 0, -6.0), ("_PairOutOfRangePP", 2, 2, -4.0),
                                  ("_PairTwicePP", 0, 2, 0.0)):
        with tempfile.TemporaryDirectory() as tmp:
            plugin = _pp_fixture(Path(tmp))
            os.environ["PRACTICE_PLAYER_LOCAL"] = f"test_practice:{cls}"
            taskspec.reset()
            try:
                w = practice.PracticeWorld(plugin, rt_cfg(("A", "B"), fmt="duel"), "A", "practice_player", 0)
                got = w.step({"acts": [], "n": 4})["practice_player"]
                assert (got["acts"], got["refused"], got["faults"]) == (acts, refused, 0), (cls, got)
                assert w.m.scores()["B"] == b, (cls, w.m.scores())
                w.close()
            finally:
                os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
                taskspec.reset()


def test_practice_player_images_follow_realtime_images():
    """core 0.5.39 (PRACFIX 11-06): a stepped world honours realtime_images / realtime_images_scene as a realtime world
    does: a practice player that reads no images gets none (images_every defaults to 0); a mode that reads them (the
    scene names it) gets them at every observation; an explicit images_every still decides."""
    from core import taskspec
    assert practice.pp_realtime_images({"realtime_images": False, "realtime_images_scene": {"practice_player": ["l1"]}},
                                       {"practice_player": "l1"})
    assert not practice.pp_realtime_images({"realtime_images": False, "realtime_images_scene": {"practice_player": ["l1"]}},
                                           {"practice_player": "strong"})
    for extra, drawn_at in (("realtime_images = false\n", []), ("realtime_images = true\n", [0, 2, 4, 6]),
                            ("realtime_images = false\nimages_every = 4\n", [0, 4])):
        with tempfile.TemporaryDirectory() as tmp:
            plugin = _pp_fixture(Path(tmp), extra)
            os.environ["PRACTICE_PLAYER_LOCAL"] = "test_practice:_Mirror"
            taskspec.reset()
            try:
                w = practice.PracticeWorld(plugin, rt_cfg(("A", "B"), fmt="duel"), "A", "practice_player", 0)
                seen, observe = [], w.observe_seat
                w.observe_seat = lambda seat, body: (seen.append(int(w.m.k)), observe(seat, body))[1]
                r = w.step({"acts": [], "n": 8})
                assert r["practice_player"]["acts"] == 4, r
                assert seen == drawn_at, (extra, seen)
                w.close()
            finally:
                os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
                taskspec.reset()




def test_practice_player_seats_answered_in_one_call():
    """core 0.5.39 (PRACFIX 11-06): the practice player's seats due at one boundary are asked in one call (act_many),
    in seat order, each from its own view; the world plays exactly as with one call a seat; a seat whose answer fails
    is a fault of that seat only; the container's server answers /act_many the same way."""
    from core import practice_player as pp_mod, practice_player_server as srv, taskspec
    calls = []

    class Spy(pp_mod.Local):
        def act(self, world, seat, view):
            calls.append(("act", seat))
            return super().act(world, seat, view)

        def act_many(self, world, seat_views):
            calls.append(("act_many", tuple(s for s, _ in seat_views)))
            return {"acts": [pp_mod.Local.act(self, world, s, v) for s, v in seat_views]}

    def play(pp):
        with tempfile.TemporaryDirectory() as tmp:
            plugin = _pp_fixture(Path(tmp))
            os.environ["PRACTICE_PLAYER_LOCAL"] = "test_practice:_Mirror"
            taskspec.reset()
            try:
                w = practice.PracticeWorld(plugin, rt_cfg(("A", "B", "C"), sides={"A": "A", "B": "B", "C": "B"}),
                                           "A", "practice_player", 0)
                assert w.pp_seats == ("B", "C"), w.pp_seats
                if pp is not None:
                    w.pp = pp
                    for s in w.pp_seats:
                        pp.begin(w.pp_world, s, 0, {})
                r = w.step({"acts": [], "n": 8})
                out = (r["practice_player"]["acts"], r["practice_player"]["faults"], dict(w.m.pos), w.m.scores())
                w.close()
                return out
            finally:
                os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
                taskspec.reset()

    spy = Spy(_Mirror)
    batched = play(spy)
    assert calls and all(c == ("act_many", ("B", "C")) for c in calls), calls     # one call a boundary, both seats
    assert batched[:2] == (8, 0), batched

    class OneByOne(pp_mod.Local):                   # the former path: one /act a seat
        def act_many(self, world, seat_views):
            raise AttributeError
    one = play(OneByOne(_Mirror))
    assert one[0] == 0 and one[1] == 8                # (a failed call faults every seat of it)
    assert play(None)[2:] == batched[2:]              # PRACTICE_PLAYER_LOCAL: the same play as the spy's

    class Half(pp_mod.Local):                       # seat C fails: only its answers are faults
        def act(self, world, seat, view):
            if seat == "C":
                raise RuntimeError("down")
            return super().act(world, seat, view)
    assert play(Half(_Mirror))[:2] == (4, 4)

    loc = srv.Local(_Mirror)                        # the container's server: /act_many in order, a failing seat apart
    loc.begin("w", "B", 0, {})
    out = loc.act_many("w", [{"seat": "B", "view": {}}, {"seat": "X", "view": {}}])["acts"]
    assert out[0] == {"act": {"type": "move", "v": -1}} and out[1] == {"act": None}, out
    out = loc.act_many("w", [{"seat": "B"}])["acts"]
    assert "error" in out[0], out


_CAM_PLUGIN = '''

class CamWorld(World):
    camera_model = "request"                     # the practice world sets "stream" (as the match service)

    def camera_job(self, seat):
        return {"k": int(self.k), "frames": 1 if self.camera_model == "stream" else 2}, {"own_tag": int(self.k)}


class CamFixture(Fixture):
    def build(self, cfg):
        return CamWorld(cfg)

    def worker_call(self, obj, kind, job):
        from core.observe import png
        import numpy as np
        return {"png": png(np.full((4, 4 * job["frames"], 3), job["k"] % 256, np.uint8))}


SPORT = CamFixture()
'''


def _cam_fixture(tmp: Path, latency: int, extra: str = "") -> str:
    """The realtime fixture with its own every-step camera (camera_model "stream", latency L) and, optionally, the
    practice player (_pp_fixture)."""
    plugin = Path(_pp_fixture(tmp, extra))
    plugin.write_text(plugin.read_text() + _CAM_PLUGIN)
    toml = plugin.parent / "sport.toml"
    toml.write_text(toml.read_text().replace('[observation]\n', f'[observation]\ncamera_model = "stream"\n'
                                                                f'latency_steps = {latency}\n', 1))
    return str(plugin)


def test_a_realtime_practice_world_streams_the_practising_seat_only():
    """X1RT 11-03: a realtime practice world draws the every-step frames of the practising seat only (the other side,
    which nobody drives, drew every step for nobody); the other seat's observation is drawn on request; a match (no
    stream_seats) streams every seat."""
    from core import taskspec
    from core.episode import load_plugin
    with tempfile.TemporaryDirectory() as tmp:
        plugin = _cam_fixture(Path(tmp), 2)
        taskspec.reset()
        for s in ("A", "B"):
            os.environ[f"PLAYER_MODE_{s}"] = "oracle"
        cfg = rt_cfg(("A", "B"), fmt="duel")
        both = practice._RTService.make(load_plugin(plugin), plugin, cfg, Path(tempfile.mkdtemp(prefix="pst-")))
        assert set(both.streams) == {"A", "B"}, set(both.streams)
        both.end("collected")
        svc = practice._RTService.make(load_plugin(plugin), plugin, cfg, Path(tempfile.mkdtemp(prefix="pst-")),
                                       stream_seats=["A"])
        assert set(svc.streams) == {"A"}, set(svc.streams)
        threading.Thread(target=svc.loop, daemon=True).start()
        r = svc.routes(True)
        r["start"]("A", {})
        r["start"]("B", {})
        t0 = time.monotonic()
        while svc.run_steps < 20 and time.monotonic() - t0 < 30:
            time.sleep(0.02)
        code_b, rep_b = svc.observe("B", {})
        code_a, rep_a = svc.observe("A", {})
        svc.end("collected")
        assert svc.run_steps >= 20 and code_a == 200 and code_b == 200, (code_a, code_b, rep_b)
        taskspec.reset()


def test_stepped_world_gives_the_match_frame_timing():
    """core 0.5.21 (PCAM 11-03): a stepped practice world of a stream-camera task whose sport draws its own images sets
    the stream camera model and gives an observation at step k the camera job of step k - L (in the world's first L
    steps the oldest kept), stamped as the match stamps it (step k - L, available at k: core 0.5.23); the practice
    player sees the frame of k - L as well."""
    from core import taskspec
    L = 3
    with tempfile.TemporaryDirectory() as tmp:
        plugin = _cam_fixture(Path(tmp), L)
        os.environ["PRACTICE_PLAYER_LOCAL"] = "test_practice:_Mirror"
        taskspec.reset()
        try:
            w = practice.PracticeWorld(plugin, rt_cfg(("A", "B"), fmt="duel"), "A", "none", 0)
            assert set(w.stream_jobs) == {"A"} and w.m.camera_model == "stream"
            k0 = int(w.m.k)
            assert w.observe({})["observation"]["own_tag"] == k0
            w.step({"acts": [], "n": 2})                        # 2 < L steps: the oldest kept
            assert w.observe({})["observation"]["own_tag"] == k0
            for n in (10, 1, 7):
                w.step({"acts": [], "n": n})
                ob = w.observe({})["observation"]
                k = int(w.m.k)
                assert ob["own_tag"] == k - L and ob["image_png_b64"] and ob["latency_steps"] == L, ob
                assert [(f["step"], f["available_step"]) for f in ob["frames"]] == [(k - L, k)], ob   # 0.5.23
            w.close()
            plugin = _cam_fixture(Path(tmp) / "pp", L)
            taskspec.reset()
            w = practice.PracticeWorld(plugin, rt_cfg(("A", "B"), fmt="duel"), "A", "practice_player", 0)
            assert set(w.stream_jobs) == {"A", "B"}
            seen, act = [], w.pp.act
            w.pp.act = lambda world, seat, view: (seen.append((int(w.m.k), view["observation"].get("own_tag"))),
                                                  act(world, seat, view))[1]
            k0 = int(w.m.k)
            w.step({"acts": [], "n": 10})
            assert seen == [(k, max(k0, k - L)) for k in range(k0, k0 + 10) if k % 2 == 0], seen
            w.close()
        finally:
            os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
            taskspec.reset()


class _Still:
    """A second practice player for the variant test: it never moves; close() is recorded."""

    closed = 0

    def __init__(self, spec, seat, seed):
        self.seat = seat

    def act(self, view):
        return {"type": "move", "v": 0}

    def close(self):
        _Still.closed += 1


class _Broken:
    def __init__(self, spec, seat, seed):
        raise RuntimeError("not installed here")


def test_practice_player_variants():
    """core 0.5.17: [devworld.practice_player.variants.<name>] are practice opponents of their own, served by the same
    container (Local with {name: class}); their keys over the practice player's; /end closes a player with close(); a
    /begin that fails refuses the world (409, its reason)."""
    from core import practice_player as pp_mod
    from core import spec as spec_mod
    from core import taskspec
    with tempfile.TemporaryDirectory() as tmp:
        plugin = _pp_fixture(Path(tmp))
        toml = Path(plugin).with_name("sport.toml")
        txt = toml.read_text().replace('opponents = ["none", "practice_player", "self"]',
                                       'opponents = ["none", "practice_player", "still", "broken", "self"]')
        txt += ('\n[devworld.practice_player.variants.still]\nplayer = "test_practice:_Still"\nevery = 1\n'
                '\n[devworld.practice_player.variants.broken]\nplayer = "test_practice:_Broken"\n')
        toml.write_text(txt)
        decl = spec_mod.load(plugin)
        assert practice.practice_player_names(decl) == ["practice_player", "still", "broken"]
        assert practice.practice_player_decl(decl, "still")["every"] == 1
        assert practice.practice_player_decl(decl)["every"] == 2 and practice.practice_player_decl(decl, "nope") is None
        cfg = rt_cfg(("A", "B"), fmt="duel")
        os.environ["PRACTICE_PLAYER_LOCAL"] = json.dumps({"practice_player": "test_practice:_Mirror",
                                                          "still": "test_practice:_Still",
                                                          "broken": "test_practice:_Broken"})
        taskspec.reset()
        try:
            w = practice.PracticeWorld(plugin, cfg, "A", "still", 0)
            still = w.pp.players[(w.pp_world, "B")]       # (the class as the loader imported it: module test_practice)
            assert isinstance(w.pp, pp_mod.Local) and type(still).__name__ == "_Still"
            r = w.step({"acts": [], "n": 4})
            assert r["practice_player"]["name"] == "still" and r["practice_player"]["acts"] == 4, r   # every = 1
            w.close()
            assert type(still).closed == 1
            try:
                practice.PracticeWorld(plugin, cfg, "A", "broken", 0)
                raise AssertionError("a practice player that cannot begin must refuse the world")
            except practice.Refused as exc:
                assert exc.code == 409 and "not installed here" in str(exc), exc
        finally:
            os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
            taskspec.reset()


class _Looker:
    """A turn practice player for the image fixture: it asks for `views` head-camera views, then moves v = 0.4
    (`fail`: it raises instead)."""
    views, fail, seen = 2, False, []

    def __init__(self, spec, seat, seed):
        self.seat = seat

    def act(self, view):
        if _Looker.fail:
            raise RuntimeError("down")
        if "observations" not in view:
            return {"observe": [{"look": i} for i in range(_Looker.views)]}
        _Looker.seen.append([bool(o.get("image_png_b64")) for o in view["observations"]])
        return {"v": 0.4}


def test_practice_player_turns():
    """Turn sports: the practice player plays its seat's turns in your /new and /step (one act a turn, after asking for
    several head-camera views at once); a fault leaves its turn open until your next /step; at most `looks` views a
    turn; the call deadline comes from [devworld.practice_player] timeout_s."""
    import importlib
    import shutil
    from core import practice_player as pp_mod
    L = importlib.import_module("test_practice")._Looker      # the class the practice player loads
    from core import taskspec
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "fixture_images"
        shutil.copytree(ROOT / "core" / "tests" / "fixture_images", d)
        with open(d / "sport.toml", "a") as f:
            f.write('\n[devworld]\nopponents = ["none", "practice_player", "self"]\n[devworld.practice_player]\n'
                    'official = false\nplayer = "test_practice:_Looker"\nlooks = 3\ntimeout_s = 2.5\n')
        plugin = str(d / "plugin.py")
        os.environ["PRACTICE_PLAYER_LOCAL"] = "test_practice:_Looker"
        taskspec.reset()
        try:
            L.views, L.fail, L.seen = 2, False, []
            w = practice.PracticeWorld(plugin, img_cfg(), "A", "practice_player", 0)       # A moves first
            assert w.mine == ("A",) and w.pp_seats == ("B",) and w.pp_info["acts"] == 0
            r = w.step({"acts": [{"v": 0.5}]})
            assert r["practice_player"] == {"name": "practice_player", "seats": ["B"], "acts": 1, "refused": 0,
                                            "faults": 0}, r
            assert L.seen == [[True, True]] and w.m.scores() == {"A": 0.5, "B": 0.4}, (L.seen, w.m.scores())
            assert r["now"]["turn"] == "you" and "waiting_for" not in r, r["now"]
            assert "opponent_clock_left_s" in w.now()                                     # the match is a duel
            w.match_solo = True                                                             # a one-seat match: none
            assert "opponent_clock_left_s" not in w.now()
            w.match_solo = False
            r = w.step({"acts": [{"v": 0.5}]})                                              # B's last turn ends it
            assert r["done"] and r["result"]["winner"] == "A" and r["practice_player"]["acts"] == 2, r
            w.close()
            w = practice.PracticeWorld(plugin, img_cfg(), "A", "practice_player", 0, first="opponent")
            assert w.pp_info["acts"] == 1 and w.on_turn == "A"                              # it moved in /new
            L.fail = True
            r = w.step({"acts": [{"v": 0.2}]})
            assert r["waiting_for"] == "B" and r["practice_player"]["faults"] == 1, r
            r = w.step({"acts": [{"v": 0.2}]})                                              # still down: not your turn
            assert r["results"][0]["error"] == "it is not your turn" and r["practice_player"]["faults"] == 2, r
            L.fail, L.views = False, 4                                          # 4 views > looks = 3
            r = w.step({"acts": [{"v": 0.2}]})
            assert r["practice_player"]["refused"] == 1 and w.m.scores()["B"] == 0.4, r
            L.views = 3
            r = w.step({"acts": [{"v": 0.2}]})                                              # retried, then yours
            assert r["done"] and r["practice_player"]["acts"] == 2, r
            w.close()
            assert pp_mod.connect(url="http://pp:8200", timeout=2.5).timeout == 2.5
        finally:
            os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
            taskspec.reset()


def test_render_worker_starts_lazily():
    import core.episode as episode
    load = episode.load_plugin

    def loaded(path):
        sport = load(path)
        sport.workers = ("render",)                    # the cameras drawn in the seat's (camera) worker process
        return sport
    episode.load_plugin = loaded
    try:
        w = practice.PracticeWorld(IMAGES, img_cfg(), "A", "self", 0)
    finally:
        episode.load_plugin = load
    assert ("render", "A") not in w.workers and ("render", "A") in w.lazy
    w.step({"acts": {"A": [{"v": 0.5}]}})               # reply images: the worker starts now
    assert ("render", "A") in w.workers and ("render", "B") not in w.workers
    o = w.observe({"seat": "B"})
    assert practice.png_size(o["observation"]["image_png_b64"]) == (80, 60) and ("render", "B") in w.workers
    w.close()


def test_turn_now_and_observe_shape():
    cfg = img_cfg()
    svc = match_service(TurnService, IMAGES, cfg)
    post, get = svc.routes(True), svc.routes(False)
    post["start"]("A", {})
    post["start"]("B", {})
    code, st = get["status"]("A", {})
    code, ob = post["observe"]("A", {})
    assert code == 200 and ob["observation"].get("image_png_b64"), ob
    w = practice.PracticeWorld(IMAGES, cfg, "A", "self", 11)
    assert w.mine == ("A", "B") and w.cfg.seed == practice.SEED_BASE + 11
    pn = w.now()
    assert practice.compare_shapes(st, {"now": pn}, spec_mod.whitelist(w.decl)) == []
    po = w.observe({})
    diff = practice.compare_shapes(ob, po)
    assert diff == [], diff
    assert practice.png_size(po["observation"]["image_png_b64"]) == (80, 60)
    # an act: the match's reply (with its reply images) vs the practice step's result
    code, ra = post["act"]("A", {"v": 0.5})
    assert code == 200, ra
    r = w.step({"acts": {"A": [{"v": 0.5}]}})
    res = r["results"][0]
    assert set(res) == set(ra) - {"state"}, (sorted(res), sorted(ra))
    assert practice.png_size(res["observation"]["image_png_b64"]) == practice.png_size(
        ra["observation"]["image_png_b64"]) == (160, 60)
    assert r["now"]["turn"] == "opponent" and not r["done"]       # B (also yours under "self") moves next
    r = w.step({"acts": {"A": [{"v": 0.1}]}})
    assert r["results"][0]["error"] == "it is not your turn", r
    r = w.step({"acts": {"B": [{"v": 2}]}})
    assert "error" in r["results"][0]
    for seat in ("B", "A", "B"):
        r = w.step({"acts": {seat: [{"v": 0.2}]}})
    assert r["done"] and r["result"]["winner"] == "A" and r["now"]["phase"] == "over", r
    svc.end("collected")


def test_turn_practice_seats():
    cfg = img_cfg()
    w = practice.PracticeWorld(IMAGES, cfg, "B", "none", 0)
    assert w.mine == ("B",)
    r = w.step({"acts": [{"v": 0.3}]})                    # A moves first and nobody drives it here
    assert r["results"][0]["error"] == "it is not your turn", r


def test_compare_shapes_reports():
    a = {"now": {"x": 1, "phase": "running"}, "observation": {"image_png_b64": None, "tiles": []}}
    b = {"now": {"x": 1, "y": 2, "phase": "running"}}
    d = practice.compare_shapes(a, b, {"x"})
    assert any("only in practice ['y']" in x for x in d) and any("outside the whitelist" in x for x in d)
    assert any("observation" in x for x in d)


def test_http_service():
    cfg = rt_cfg(("A", "B"), fmt="duel")
    decl = {"devworld": {"opponents": ["none", "self"], "max_worlds": 2}}
    worlds = practice.Worlds(FIXTURE, cfg, "A", decl)
    srv = practice.make_server(worlds, practice.help_text(decl, worlds), 0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(ep, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/{ep}",
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw[:1] == b"{" else raw.decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    assert "POST /new" in call("")[1]
    c, w1 = call("new", {"seed": 1})
    assert c == 200 and w1["seats"] == ["A"], w1
    assert call("new", {"seed": 1, "opponent": "L9"})[0] == 400
    assert call("new", {"seed": -1})[0] == 400
    c, w2 = call("new", {"seed": 2, "opponent": "self"})
    assert c == 200 and w2["seats"] == ["A", "B"]
    assert call("new", {"seed": 3})[0] == 429                    # max_worlds = 2
    c, r = call("step", {"id": w1["id"], "acts": [{"type": "move", "v": 1, "entity": "e0"}], "n": 3})
    assert c == 200 and r["now"]["step"] == 3 and r["now"]["pos"]["e0"] == 3.0, r
    assert call("step", {"id": w1["id"], "n": 99})[0] == 400
    c, o = call("observe", {"id": w1["id"]})
    assert c == 200 and o["call"] == "observe" and "observation" in o
    assert call("set", {"id": w1["id"], "x": 1})[0] == 400       # the fixture has no practice_set
    c, ls = call("worlds")
    assert set(ls["worlds"]) == {w1["id"], w2["id"]}
    assert call("close", {"id": w1["id"]}) == (200, {"closed": w1["id"]})
    assert call("step", {"id": w1["id"]})[0] == 404
    assert call("close", {"id": w2["id"]})[0] == 200
    # core 0.5.24 (LEAKAUDIT): no replay worlds: a seat-written recording is never built into a world
    assert "/replay" not in call("")[1]
    for ep in ("replay/new", "replay/info", "replay/truth", "replay/close"):
        assert call(ep, {"id": w1["id"]})[0] in (400, 404), ep
    from core import sandbox
    assert not hasattr(sandbox, "replay") and not hasattr(sandbox, "Replay")
    game_src = (Path(practice.__file__).parent / "game.py").read_text()   # (a template: the generator fills it)
    assert "def replay(" not in game_src and '["replay"]' not in game_src and "/replay/" not in game_src
    assert not (Path(practice.__file__).parent / "replayworld.py").exists()
    srv.shutdown()


def test_first_to_the_hook():
    cfg = rt_cfg(("A",), fmt="solo")
    try:
        practice.PracticeWorld(FIXTURE, cfg, "A", "none", 0, first="opponent")
        raise AssertionError("without a hook taking first=, only a side is accepted")
    except practice.Refused:
        pass
    assert practice.PracticeWorld(FIXTURE, cfg, "A", "none", 0, first="A").cfg.first == "A"
    import core.episode as episode
    seen, load = {}, episode.load_plugin

    def hook(c, seat, opponent, seed, scene, first=None):
        seen["first"] = first
        return c

    def loaded(path):
        sport = load(path)
        sport.practice_config = hook
        return sport
    episode.load_plugin = loaded
    try:
        w2 = practice.PracticeWorld(FIXTURE, cfg, "A", "none", 3, first="opponent")
    finally:
        episode.load_plugin = load
    assert seen["first"] == "opponent" and w2.cfg.first == cfg.first and w2.cfg.seed == practice.SEED_BASE + 3


def test_idle_worlds_close():
    cfg = rt_cfg(("A",), fmt="solo")
    worlds = practice.Worlds(FIXTURE, cfg, "A", {})
    assert worlds.opponents == ["none"] and worlds.max == 4
    code, w = worlds.new({"seed": 0})
    assert code == 200
    proc = worlds.w[w["id"]]["proc"]
    worlds.idle = 0.2
    time.sleep(0.5)
    worlds.reap()
    assert worlds.w == {} and not proc.is_alive()
    assert worlds.call("step", {"id": w["id"]})[0] == 404


def test_practice_seats_hook_gets_the_opponent():
    """A sport's practice_seats hook that takes opponent= is told the opponent (a "self" world: every seat yours); an
    older two-argument hook is called as before."""
    from types import SimpleNamespace
    cfg = SimpleNamespace(seats=("A", "B"))
    new = lambda c, seat, opponent=None: tuple(c.seats) if opponent == "self" else (seat,)   # noqa: E731
    old = lambda c, seat: (seat,)   # noqa: E731
    assert practice.seats_of(new, cfg, "A", "self") == ("A", "B")
    assert practice.seats_of(new, cfg, "A", "none") == ("A",)
    assert practice.seats_of(old, cfg, "B", "self") == ("B",)
    assert practice.seats_of(None, cfg, "A", "self") == ("A", "B")


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        try:
            fn()
            print("ok  ", name, flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print("FAIL", name, flush=True)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} practice tests passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
