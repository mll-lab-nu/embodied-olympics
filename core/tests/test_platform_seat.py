"""Platform seats and plan workers (core 0.5.6, Chi 10-31; core/platform_seat.py, core/workers.py):

  - a platform side declared by sport.toml [platform_seat] plays as a player seat: its program runs in a process of its
    own (not the world's), its commands are recorded as command rows of the side and replayed without the program;
    without a wall clock (core/local.py) each reply is received at its observation's step, so the match is the one
    the old in-world decision played (same digest) and a function of its inputs;
  - in real time its replies are received like a seat's acts: at the step the world is at when they arrive (a slow
    program's later), in effect at r + L, never a plan miss; final.json integrity.platform_seat reports it; the
    service's replay of the live match is identical;
  - the CPU layout: the platform seat's CPUs (RO_PLATFORM_CPUS "last:N"), each seat's plan CPUs (RO_PLAN_CPUS) below
    them, exclusive; every other worker and the world leave them; the generator adds them to the world's container.
Run in the sim image (or any Python 3.11+ with numpy):
    python3 core/tests/test_platform_seat.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import test_core as tc  # noqa: E402

from core import local, platform_seat, workers  # noqa: E402
from core.acts import ActionQueue  # noqa: E402
from core.episode import load_plugin, read_rows, replay  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(HERE / "fixture_seat" / "plugin.py")


def _sport():
    return load_plugin(PLUGIN)


def _player(seat):
    class P:
        n = 0

        def act(self, view):
            self.n += 1
            return {"type": "move", "v": round(0.1 * ((self.n % 5) - 2), 3), "entity": "e0"} if self.n % 3 else None

        def review(self, reply):
            return "w", "p"
    return P()


def _cfg(**kw):
    return MatchConfig(sport="fixture_seat", format="match", seats=("A",), seed=3, level=1, **kw)


def test_local_process_seat_is_the_inline_match_and_replays():
    data = Path(tempfile.mkdtemp(prefix="pseat-local-"))
    r = local.play(_sport(), _cfg(), {"A": _player("A")}, data=data, render=False, plugin=PLUGIN)
    rows = read_rows(data / "episode.jsonl")
    head = rows[0]
    assert head["cfg"]["platform_seat"] == {"cpus": platform_seat.TRACK_CPUS["athlete"], "mode": "process"}, \
        head["cfg"]                                                   # the Athlete seat size by default
    plat = [x for x in rows if x["ev"] == "cmd" and x["seat"] == "P"]
    assert plat and all(x["k"] % 4 == 0 for x in plat), [x["k"] for x in plat][:10]   # received at its own step
    assert {x["cmd"]["pid"] for x in plat} != {os.getpid()}                              # its own process
    rep = r["platform_seat"]["P"]
    assert rep["mode"] == "process" and rep["replies"] == rep["observations"] > 0, rep
    assert rep["receipt_steps"]["max"] == 0 and rep["dropped_replies"] == 0, rep
    seen = []
    rp = replay(_sport(), rows, observer=lambda mm: seen.append(mm))
    assert rp["state_sha"] == r["digest"] and rp["k"] == r["k"], (rp["state_sha"], r["digest"])
    assert seen[-1].platform_seats() == ["P"] and seen[-1].inline is None    # the replay decides nothing itself
    again = local.play(_sport(), _cfg(), {"A": _player("A")}, data=None, render=False, plugin=PLUGIN)
    assert again["digest"] == r["digest"]                                       # deterministic
    old = local.play(_sport(), _cfg(platform_seat={}), {"A": _player("A")}, data=None, render=False,
                     plugin=PLUGIN)                                            # {}: falsy, the old in-world decision
    assert "platform_seat" not in old and old["digest"] == r["digest"], (old["digest"], r["digest"])
    os.environ["RO_PLATFORM_SEAT"] = "inline"
    try:
        inl = local.play(_sport(), _cfg(), {"A": _player("A")}, data=None, render=False, plugin=PLUGIN)
    finally:
        os.environ.pop("RO_PLATFORM_SEAT")
    assert inl["platform_seat"]["P"]["mode"] == "inline" and inl["digest"] == r["digest"]


def test_duel_has_no_platform_seat():
    cfg = MatchConfig(sport="fixture_seat", format="duel", seats=("A", "B"), seed=1)
    r = local.play(_sport(), cfg, {s: _player(s) for s in cfg.seats}, data=None, render=False, plugin=PLUGIN)
    assert "platform_seat" not in r


def test_queue_receives_platform_seat_commands_like_acts():
    applied = []

    class M:
        k, dt = 10, 0.01

        def unit(self):
            return 0

    class Lay:
        delay_steps = 0

        def tick(self, seat, m):
            return None

    q = ActionQueue(Lay(), apply=lambda s, low, item, when: applied.append((M.k, s, low["v"], when)) or {},
                    seats=lambda: [], plan=2, platform_wait=False)
    q.platform_receive("P", [{"v": 1}, {"v": 2}], decided=7, received=10)       # effect r + L = 12
    for k in (10, 11):
        M.k = k
        q.apply_due(M())
    assert applied == []
    M.k = 12
    q.apply_due(M())
    assert applied == [(12, "P", 1, "platform"), (12, "P", 2, "platform")], applied
    rep = q.parity_report()["P"]
    assert rep["commands"] == 2 and rep["action_delay_steps"]["max"] == 5, rep    # its program latency: 12 - 7


def test_realtime_slow_program_is_received_later_and_replays():
    os.environ["FIXTURE_SEAT_SLEEP"] = "0.03"           # 30 ms per observation: the control step at x5 is 50 ms
    os.environ["PLAYER_MODE_A"] = "oracle"
    try:
        cfg = _cfg(slowdown=2.0)
        data = Path(tempfile.mkdtemp(prefix="pseat-rt-"))
        svc = RealtimeService(_sport(), PLUGIN, cfg, data)
        threading.Thread(target=svc.loop, daemon=True).start()
        fin = tc.run_all(svc, svc.routes(True), ["A"])
    finally:
        os.environ.pop("FIXTURE_SEAT_SLEEP")
    i = fin["integrity"]
    ps = i["platform_seat"]["P"]
    assert ps["mode"] == "process" and ps["replies"] > 0 and not ps["failed"], ps
    assert ps["receipt_steps"]["max"] >= 1, ps                 # the 30 ms program misses some boundaries: later
    assert i["plan_miss_fraction"] == 0 and i["platform_commands"] > 0, i
    rc = json.loads((data / "replay_check.json").read_text())       # the service's fresh-process replay
    rows = read_rows(data / "episode.jsonl")
    assert rows[0]["cfg"]["platform_seat"]["mode"] == "process"
    rp = replay(_sport(), rows)
    assert rp["state_sha"] == rc.get("state_sha", rp["state_sha"]) and not svc.errors, (rc, svc.errors)
    assert [x for x in rows if x["ev"] == "cmd" and x["seat"] == "P"], "no platform rows"


def test_cpu_layout_is_exclusive():
    env = {"RO_CPUS_ALL": "0-15", "RO_PLATFORM_CPUS": "last:4", "RO_PLAN_CPUS": "2", "RO_SEATS": "A,B"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        assert workers.platform_cpus() == {12, 13, 14, 15}
        assert workers.plan_cpus() == {"A": {8, 9}, "B": {10, 11}}
        os.environ["RO_PLAN_CPUS"] = "7"                           # 14 > 12 - 2: refused (the world needs 2)
        assert workers.plan_cpus() == {}
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    d = {"formats": {"match": {"seats": ["A"], "opponent": True}, "duel": {"seats": ["A", "B"]}},
         "platform_seat": {}}
    assert platform_seat.cpus_for(d, "match", "engineer") == platform_seat.TRACK_CPUS["engineer"] == 10   # local (task 31): seats 10
    assert platform_seat.cpus_for(d, "match", "athlete") == platform_seat.TRACK_CPUS["athlete"] == 10   # local (task 31): seats 10
    assert platform_seat.cpus_for(d, "duel", "athlete") is None
    d["platform_seat"] = {"formats": ["match"], "cpus": 6}
    assert platform_seat.cpus_for(d, "match", "athlete") == 6


def test_level_cpus_size_the_task_and_the_run():
    """core 0.5.13 (PLATCPU, Chi 11-02): [platform_seat] level_cpus gives a level its own measured size. The task is
    sized for the largest of its format's levels; a match at another level (a held-out opponent) gets its own size in
    MatchConfig.platform_seat; a real-time seat pinned to fewer CPUs than that refuses to start unless
    RO_PLATFORM_UNDERSIZE=allow (recorded); an unpinned seat (a test, a tool) is never refused."""
    d = {"formats": {"match": {"seats": ["A"], "opponent": True, "levels": [1, 2, 3]}, "duel": {"seats": ["A", "B"]}},
         "platform_seat": {"cpus": 2, "level_cpus": {"4": 8}}}
    assert platform_seat.cpus_for(d, "match", "athlete") == 2                 # the task: L1-L3
    assert platform_seat.cpus_for(d, "match", "athlete", 4) == 8              # a level-4 run
    assert platform_seat.cpus_for(d, "match", "athlete", "2") == 2
    assert platform_seat.cpus_for(d, "duel", "athlete", 4) is None
    d4 = {**d, "formats": {**d["formats"], "match": {**d["formats"]["match"], "levels": [1, 4]}}}
    assert platform_seat.cpus_for(d4, "match", "athlete") == 8                # a task that names level 4
    cfg = MatchConfig(sport="x", format="match", seats=("A",), seed=1, level=4)
    c8 = platform_seat.config(cfg, d, environ={})
    assert c8.platform_seat == {"cpus": 8, "mode": "process"}                # recorded in the episode header
    assert platform_seat.config(MatchConfig(sport="x", format="match", seats=("A",), seed=1, level=2), d,
                                environ={}).platform_seat["cpus"] == 2

    class _M:
        def platform_seats(self):
            return ["opponent"]
    keys = ("RO_CPUS_ALL", "RO_PLATFORM_CPUS", "RO_PLATFORM_UNDERSIZE")
    old = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["RO_CPUS_ALL"] = "0-15"
        os.environ.pop("RO_PLATFORM_UNDERSIZE", None)
        os.environ.pop("RO_PLATFORM_CPUS", None)
        assert platform_seat.admit_size(c8) is None                            # not pinned: never refused
        os.environ["RO_PLATFORM_CPUS"] = "8-15"
        assert platform_seat.admit_size(c8) is None                            # 8 pinned: enough
        os.environ["RO_PLATFORM_CPUS"] = "14,15"                               # the task's 2: a starved level 4
        try:
            platform_seat.admit_size(c8)
            raise AssertionError("a level-4 seat on 2 CPUs started")
        except ValueError as e:
            assert "needs 8 CPUs" in str(e) and "--platform 8" in str(e), e
        try:
            platform_seat.PlatformSeats(None, PLUGIN, c8, _M(), receive=lambda *a: None, live=True)
            raise AssertionError("PlatformSeats started a level-4 seat on 2 CPUs")
        except ValueError:
            pass
        os.environ["RO_PLATFORM_UNDERSIZE"] = "allow"                          # a measurement: recorded
        assert platform_seat.admit_size(c8) == {"need": 8, "have": 2}
        assert platform_seat.admit_size(platform_seat.config(
            MatchConfig(sport="x", format="match", seats=("A",), seed=1, level=2), d, environ={})) is None
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("ok  ", name)
            except Exception:  # noqa: BLE001
                bad += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
