"""Tests of the realtime practice worlds against the practice player and `self` (core 0.5.23, RTCORE 11-04): the realtime
service's per-seat action levels (lanes: each seat parses, plans, lowers and ticks at its own level, with its own L and
K; none given = the match's path), the practice player in a realtime world (its container's acts through the world's
seat routes on the wall clock: its cadence `every`, its own latency, its level's timing, its seat closed to you), and
the realtime `self` world (every seat yours; the all-seats calls act / start / status). The realtime fixture
(core/tests/fixture) with a second action level added in a temporary copy. Standard library + numpy; run on the host or
in the sim image:
    docker run --rm --cpus 2 --memory 4g --pids-limit 256 -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 \\
        python3 core/tests/test_practice_rt.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.update(READY_TIMEOUT_S="1.5", START_TIMEOUT_S="30", BARRIER_LEAD_S="0.05", RCB_ACT_RULE="program")

from core import practice  # noqa: E402
from core import taskspec  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

FIXTURE = str(ROOT / "core" / "tests" / "fixture" / "plugin.py")

HIGH = '''

# ---- added by core/tests/test_practice_rt.py: a second action level ("high": go d -> move v = d / 2, a tick counter)
from core.sport import check_command as _check


class HighLayer(SchemaLayer):
    level = "high"
    TICKS: dict = {}

    def schema(self, match, seat):
        return {"go": {"d": {"type": "integer", "min": -2, "max": 2}}}

    def parse(self, seat, body, match, ctx):
        cmd = _check(self.schema(match, seat), body)
        cmd["entity"] = body.get("entity", ENTITIES[0])
        if cmd["entity"] not in ENTITIES:
            raise Refused("entity must be e0 or e1")
        return cmd

    def lower(self, seat, cmd, prepared, match):
        return {"type": "move", "entity": cmd["entity"], "v": cmd["d"] / 2}, {"lowered": "high"}

    def tick(self, seat, match):
        HighLayer.TICKS[seat] = HighLayer.TICKS.get(seat, 0) + 1
        return None


_low_layer = Fixture.action_layer


def _action_layer(self, level):
    return HighLayer() if level == "high" else _low_layer(self, level)


Fixture.action_layer = _action_layer
'''


def two_level_fixture(tmp: Path, pp: str | None = None, level="high", every=2) -> str:
    """A copy of the realtime fixture with a high level (L = 2) and, with `pp`, a declared practice player."""
    d = tmp / "fixture2"
    shutil.copytree(ROOT / "core" / "tests" / "fixture", d)
    (d / "plugin.py").write_text((d / "plugin.py").read_text() + HIGH)
    toml = (d / "sport.toml").read_text() + '\n[timing]\nlayer_delay_steps = { high = 2, low = 0 }\n'
    toml += '\n[devworld]\nopponents = ["none", "practice_player", "self"]\n'
    if pp:
        toml += (f'\n[devworld.practice_player]\nofficial = false\nplayer = "{pp}"\nlevel = "{level}"\n'
                 f'every = {every}\n')
    (d / "sport.toml").write_text(toml)
    return str(d / "plugin.py")


def cfg_of(seats=("A", "B"), fmt="duel", level="low"):
    return MatchConfig(sport="fixture", format=fmt, seats=tuple(seats), seed=7, slowdown=1.0, action_level=level)


def service(plugin, cfg, **kw):
    for s in cfg.seats:
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    svc = practice._RTService.make(load_plugin(plugin), plugin, cfg, Path(tempfile.mkdtemp(prefix="rtpractice-test-")),
                                   **kw)                  # (no fresh-process replay at the end)
    assert isinstance(svc, RealtimeService)
    return svc


def until(fn, timeout=10.0):
    t = time.time()
    while not fn():
        if time.time() - t > timeout:
            raise AssertionError("timed out")
        time.sleep(0.01)


def http(method, url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            return r.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read()
        return e.code, json.loads(raw) if raw else {}


# ---------------------------------------------------------------------------------------------- the practice players
class Pusher:
    """A fake practice player: every decision, its robot e0 moves backwards (low level: move v = -1)."""

    def __init__(self, spec, seat, seed):
        self.spec, self.seat = spec, seat

    def act(self, view):
        assert view["state"]["seat"] == self.seat and "step" in view["state"], view
        return {"type": "move", "v": -1, "entity": "e0"}


class GoBack:
    """A fake practice player at the high level: go d = -2 (lowered to move v = -1)."""

    def __init__(self, spec, seat, seed):
        assert spec["action_level"] == "high" and spec["action"]["layer_delay_steps"] == 2, spec
        assert "go" in spec["actions"], spec

    def act(self, view):
        return {"type": "go", "d": -2, "entity": "e0"}


class Slow:
    """A fake practice player that thinks 50 ms (5 control steps at x1) per decision."""

    def __init__(self, spec, seat, seed):
        pass

    def act(self, view):
        time.sleep(0.05)
        return {"type": "move", "v": -1, "entity": "e1"}


# ---------------------------------------------------------------------------------------------- lanes
def test_no_seat_levels_is_the_match_path():
    """Without seat_levels (every match, a realtime world against none) the service has no lanes: one queue ticks
    every seat, each seat's layer, L and K are the task's; a seat_levels entry at the task's level makes none either."""
    cfg = cfg_of()
    for kw in ({}, {"seat_levels": None}, {"seat_levels": {"B": "low"}}, {"seat_levels": {"B": "joint"}}):
        svc = service(FIXTURE, cfg, **kw)
        assert svc.lanes == {} and svc.lane_list() == [], kw
        assert svc.tick_seats() == ["A", "B"]
        assert all(svc.layer_of(s) is svc.layer and svc.sched_of(s) is svc.sched for s in cfg.seats)
        assert svc.plan_of("B") == svc.plan and svc.kcap_of("B") == svc.k_cap
        assert svc.sched.platform is True
        svc.end("collected")


def test_lane_per_seat_action_level():
    """A seat at another level (seat_levels): its own layer, L (sport.toml [timing] by level), K, limits and /spec;
    its acts are parsed and lowered by its layer and take effect at r + its L; the task's queue no longer ticks it."""
    with tempfile.TemporaryDirectory() as tmp:
        plugin = two_level_fixture(Path(tmp))
        cfg = cfg_of()
        svc = service(plugin, cfg, seat_levels={"B": "high"})
        try:
            lane = svc.lanes["B"]
            assert lane.level == "high" and lane.plan == 2 and lane.k_cap == 3 and svc.plan == 0, (lane.plan, svc.plan)
            assert svc.tick_seats() == ["A"] and lane.sched.platform is False
            assert svc.limits["B"]["in_flight_per_robot"] == 3 and svc.limits["A"]["in_flight_per_robot"] == 1
            spb, spa = svc.spec("B")[1], svc.spec("A")[1]
            assert spb["action_level"] == "high" and spb["action"]["layer_delay_steps"] == 2, spb["action"]
            assert "go" in spb["actions"] and "move" in spa["actions"] and spa["action"]["layer_delay_steps"] == 0
            threading.Thread(target=svc.loop, daemon=True).start()
            post = svc.routes(True)
            post["start"]("A", {})
            post["start"]("B", {})
            until(lambda: svc.phase == "running")
            code, ra = post["act"]("A", {"type": "move", "v": 1, "entity": "e0"})
            assert code == 200 and ra["effect_step"] == ra["received_step"], ra
            code, rb = post["act"]("B", {"type": "go", "d": -2, "entity": "e0"})
            assert code == 200 and rb["effect_step"] == rb["received_step"] + 2, rb
            assert rb["took_effect"]["lowered"] == "high" and rb["took_effect"]["step"] == rb["effect_step"], rb
            for seat, body in (("A", {"type": "go", "d": 1}), ("B", {"type": "move", "v": 1})):
                try:
                    post["act"](seat, body)
                    raise AssertionError(f"{seat} {body} must be refused by its own layer")
                except practice.Refused as exc:
                    assert exc.code == 400, exc
            ticks = type(lane.layer).TICKS               # the lane's tick runs for its seat only
            assert ticks.get("B", 0) > 0 and "A" not in ticks, ticks
        finally:
            svc.end("collected")


def test_practice_player_without_images():
    """[devworld.practice_player] realtime_images = false: its seat is drawn for by nobody (state-only observe, no
    reply images, no render worker / frame stream), unless the /new scene names a mode in realtime_images_scene."""
    nd = {"realtime_images": False, "realtime_images_scene": {"practice_player": ["camera"]}}
    assert practice.pp_realtime_images({}, None) and practice.pp_realtime_images({"realtime_images": True}, {})
    assert not practice.pp_realtime_images(nd, None) and not practice.pp_realtime_images(nd, {"practice_player": "x"})
    assert practice.pp_realtime_images(nd, {"practice_player": "camera"})
    svc = service(FIXTURE, cfg_of(), no_image_seats=("B",))
    try:
        assert svc.no_image_seats == {"B"} and "B" not in svc.streams
        code, o = svc.observe("B", {})
        assert code == 200 and o["observation"]["frames"] == [] and "state only" in o["observation"]["note"], o
        assert "pos" in o["now"], o
        svc.replies = True                            # even a sport with reply images: none for that seat
        assert svc.reply_job("B", {}, {}) is None
    finally:
        svc.end("collected")
    svc = service(FIXTURE, cfg_of())
    assert svc.no_image_seats == frozenset()
    svc.end("collected")


# ---------------------------------------------------------------------------------------------- realtime worlds (HTTP)
def serve_worlds(plugin, cfg, opponents):
    decl = {"devworld": {"opponents": opponents, "max_worlds": 2}}
    w = practice.Worlds(plugin, cfg, "A", practice.spec_mod.load(plugin) | decl)
    srv = practice.make_server(w, practice.help_text(decl, w), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return w, srv, f"http://127.0.0.1:{srv.server_address[1]}"


def with_pp(ref):
    os.environ["PRACTICE_PLAYER_LOCAL"] = ref
    taskspec.reset()


def no_pp():
    os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
    taskspec.reset()


def run_pp_world(plugin, ref, seconds=0.25):
    """A realtime world against the practice player: start your seat, act nothing, let it run -> (new reply, the
    world's /worlds entry, your status, the practice player seat's status code)."""
    cfg = cfg_of()
    with_pp(ref)
    w, srv, base = serve_worlds(plugin, cfg, ["none", "practice_player", "self"])
    try:
        code, new = http("POST", base + "/new", {"seed": 1, "opponent": "practice_player", "realtime": True,
                                                 "slowdown": 1})
        assert code == 200 and new["seats"] == ["A"] and new["practice_player"]["seats"] == ["B"], new
        rt = f"{base}/rt/{new['id']}"
        b_code = http("GET", rt + "/B/status")[0]
        assert http("POST", rt + "/A/start", {})[0] == 200
        until(lambda: http("GET", rt + "/A/status")[1]["phase"] in ("running", "review", "over"))
        time.sleep(seconds)
        info = http("GET", base + "/worlds")[1]["worlds"][new["id"]]
        st = http("GET", rt + "/A/status")[1]
        http("POST", base + "/close", {"id": new["id"]})
        return new, info, st, b_code
    finally:
        srv.shutdown()
        no_pp()


def test_realtime_against_the_practice_player():
    """The practice player plays its seat in a realtime world: it decides every `every` steps through the world's
    seat routes (its acts took effect: its robot moved back), no faults; its seat's API is not yours (403)."""
    with tempfile.TemporaryDirectory() as tmp:
        plugin = two_level_fixture(Path(tmp), pp="test_practice_rt:Pusher", level="low", every=2)
        new, info, st, b_code = run_pp_world(plugin, "test_practice_rt:Pusher")
        pp = info["practice_player"]
        assert b_code == 403, b_code
        assert pp["acts"] >= 5 and pp["faults"] == 0 and pp["refused"] == 0, pp
        assert pp["decisions"] >= pp["acts"], pp


def test_realtime_practice_player_at_its_own_level():
    """A practice player declared at another level than the task's (mixed levels): its acts are its level's (go),
    lowered by its layer, at its L (2); the seat stays at the task's level."""
    with tempfile.TemporaryDirectory() as tmp:
        plugin = two_level_fixture(Path(tmp), pp="test_practice_rt:GoBack", level="high", every=5)
        new, info, st, _ = run_pp_world(plugin, "test_practice_rt:GoBack")
        pp = info["practice_player"]
        assert pp["acts"] >= 3 and pp["faults"] == 0 and pp["refused"] == 0, pp


def test_realtime_practice_player_pays_its_latency():
    """Its container's time is world time: a practice player that thinks 50 ms (5 steps at x1) with every = 1 decides
    about once per 6 steps, and its decisions come after their step (late_decisions)."""
    with tempfile.TemporaryDirectory() as tmp:
        plugin = two_level_fixture(Path(tmp), pp="test_practice_rt:Slow", level="low", every=1)
        new, info, st, _ = run_pp_world(plugin, "test_practice_rt:Slow", seconds=0.5)
        pp = info["practice_player"]
        steps = int(st["step"])
        assert 3 <= pp["acts"] <= steps / 4, (pp, steps)
        assert pp["late_decisions"] >= pp["decisions"] - 2, pp


def test_realtime_practice_player_without_container():
    """No practice player connection in the task: /new is refused (409), as for a synchronous world."""
    with tempfile.TemporaryDirectory() as tmp:
        plugin = two_level_fixture(Path(tmp), pp="test_practice_rt:Pusher", level="low")
        no_pp()
        w, srv, base = serve_worlds(plugin, cfg_of(), ["none", "practice_player", "self"])
        try:
            code, out = http("POST", base + "/new", {"seed": 1, "opponent": "practice_player", "realtime": True})
            assert code == 409 and "no practice player" in out["error"], out
        finally:
            srv.shutdown()


def test_realtime_self():
    """A realtime `self` world: both seats yours, each seat's API, and the all-seats calls in the synchronous shape:
    start, act {"acts": {A: [...], B: [...]}} (each seat's act timed by its own rule), status (now_by_seat)."""
    cfg = cfg_of()
    w, srv, base = serve_worlds(FIXTURE, cfg, ["none", "self"])
    try:
        code, new = http("POST", base + "/new", {"seed": 1, "opponent": "self", "realtime": True, "slowdown": 1})
        assert code == 200 and new["seats"] == ["A", "B"] and set(new["now_by_seat"]) == {"A", "B"}, new
        wid = new["id"]
        assert new["seat_apis"] == {"A": f"/rt/{wid}/A/", "B": f"/rt/{wid}/B/"}, new
        rt = f"{base}/rt/{wid}"
        code, r = http("POST", rt + "/start", {})
        assert code == 200 and all(r["by_seat"][s]["status"] == 200 for s in "AB"), r
        until(lambda: http("GET", rt + "/A/status")[1]["phase"] == "running")
        code, r = http("POST", rt + "/act", {"acts": {"A": [{"type": "move", "v": 1, "entity": "e0"}],
                                                      "B": [{"type": "move", "v": -1, "entity": "e0"},
                                                            {"type": "move", "v": -1, "entity": "e1"}]}})
        assert code == 200, r
        a, b = r["by_seat"]["A"], r["by_seat"]["B"]
        assert a["status"] == 200 and a["effect_step"] == a["received_step"], a
        assert b["status"] == 200 and len(b["results"]) == 2 and all("took_effect" in x for x in b["results"]), b
        time.sleep(0.05)
        code, st = http("GET", rt + "/status")
        nb = st["now_by_seat"]
        assert code == 200 and nb["A"]["pos"]["e0"] > 0 and nb["B"]["pos"]["e0"] < 0, st
        assert http("POST", rt + "/act", {"acts": {"C": [{"type": "move", "v": 1}]}})[0] == 400
        assert http("POST", rt + "/act", {"acts": [{"type": "move", "v": 1}]})[0] == 400
        assert http("GET", rt + "/act")[0] == 405
        assert http("GET", rt + "/B/status")[0] == 200            # each seat's own API too
    finally:
        http("POST", base + "/close", {"id": new["id"]})
        srv.shutdown()


def test_realtime_none_unchanged():
    """A realtime world against none: one seat, no all-seats calls, no practice player, the other seat's API as before."""
    w, srv, base = serve_worlds(FIXTURE, cfg_of(), ["none", "self"])
    try:
        code, new = http("POST", base + "/new", {"seed": 1, "realtime": True})
        assert code == 200 and new["seats"] == ["A"] and "seat_apis" not in new and "practice_player" not in new, new
        assert "now_by_seat" not in new
        rt = f"{base}/rt/{new['id']}"
        assert http("GET", rt + "/B/status")[0] == 200
        assert http("POST", rt + "/act", {"acts": {"A": [{"type": "move", "v": 1}]}})[0] == 403   # as before
        assert "practice_player" not in http("GET", base + "/worlds")[1]["worlds"][new["id"]]
    finally:
        http("POST", base + "/close", {"id": new["id"]})
        srv.shutdown()


def test_help_text_states_the_capability():
    """GET /: realtime worlds take every opponent (the practice player and self too); no old limitation text."""
    decl = {"devworld": {"opponents": ["none", "practice_player", "self"],
                         "practice_player": {"official": False, "player": "x:Y"}}}
    w = practice.Worlds(FIXTURE, cfg_of(), "A", decl)
    text = practice.help_text(decl, w)
    assert "synchronous worlds only" not in text and "yet" not in text, text
    for good in ("/rt/<id>/act", "practice player", "self"):
        assert good in text, good


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        t = time.time()
        try:
            fn()
            print(f"ok   {name} ({time.time() - t:.1f}s)", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print("FAIL", name, flush=True)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} realtime practice tests passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
