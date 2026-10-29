"""Planning off the world thread (core 0.4.1, impl/sports-rt): the world thread never waits for planning.

  - a platform side's commands (Match.platform_commands): applied at the boundary right after the layer's ticks and
    before the acts, recorded as command rows of the side, replayed without planning; waited for where there is no
    wall clock (core/local.py: the match is a function of its inputs), never in real time (a slow plan takes effect
    when it is handed over: core 0.5.0, its planner's time is its program latency, never a plan miss);
  - the planning budget L from the sport (sport.toml [timing] layer_delay_steps, by action layer) when the TaskSpec
    declares none; K = L + 1; the layer's lead_steps = L (a snapshot plans for its effect step; core 0.5.0: no D).
Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_platform_rt.py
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_core as tc  # noqa: E402

from core import local, spec as spec_mod, taskspec  # noqa: E402
from core.acts import ActionQueue  # noqa: E402
from core.episode import load_plugin, read_rows, replay  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(HERE / "fixture_platform" / "plugin.py")


def _sport():
    return load_plugin(PLUGIN)


class _Rec:
    """A match stand-in that records what the queue asks of it."""
    k, dt = 5, 0.01

    def __init__(self):
        self.calls, self.applied = [], []

    def unit(self):
        return 0

    def platform_commands(self, k, wait=True):
        self.calls.append((k, wait))
        return [("P", {"type": "plan", "v": 1})]


class _Layer:
    lead_steps = 0
    delay_steps = 0

    def tick(self, seat, m):
        return {"type": "tick"}

    def lower(self, seat, cmd, prepared, match):
        return cmd, {}

    def reply(self, seat, cmd, info, match):
        return {}


def test_queue_order_wait_and_lead():
    m, lay = _Rec(), _Layer()
    order, plat = [], []
    q = ActionQueue(lay, delay=0, apply=lambda s, low, item, when: order.append((s, low["type"], when)) or {},
                    seats=lambda: ["A", "B"], plan=3, platform_wait=False,
                    on_platform=lambda side, low, info: plat.append(side))
    assert lay.lead_steps == 3 == q.lead()                       # L, set on a layer that plans ahead
    q.submit([{"seat": "A", "cmd": {"type": "act"}, "prepared": None, "unit": 0, "arrived": time.monotonic(),
               "received": 2}])
    q.apply_due(m)
    assert m.calls == [(5, False)] and plat == ["P"]
    assert order == [("A", "tick", "tick"), ("B", "tick", "tick"), ("P", "plan", "platform"), ("A", "act", "now")], order
    q.apply_due(m, tick=False, delayed=False)                    # the acts only: no ticks, no platform commands
    assert m.calls == [(5, False)]
    lay2 = type("L", (), {})()                                  # a layer without lead_steps: nothing is set on it
    ActionQueue(lay2, apply=lambda *a: {}, seats=lambda: [], plan=2)
    assert not hasattr(lay2, "lead_steps")
    m2 = _Rec()
    ActionQueue(_Layer(), apply=lambda *a: {}, seats=lambda: []).apply_due(m2)
    try:                                                        # core 0.5.0: the old positional react is refused
        ActionQueue(_Layer(), 2, 0, apply=lambda *a: {}, seats=lambda: [])
        raise AssertionError("ActionQueue took a positional reaction delay")
    except TypeError:
        pass
    assert m2.calls == [(5, True)]                              # default: waited for (no wall clock)


def test_local_records_platform_rows_and_the_replay_never_plans():
    os.environ["FIXTURE_PLAN_SLEEP"] = "0.003"
    S = _sport()
    cfg = MatchConfig(sport="fixture_platform", format="duel", seats=("A", "B"), seed=1)
    data = Path(tempfile.mkdtemp(prefix="plat-local-"))
    players = {s: tc_player(s) for s in cfg.seats}
    r = local.play(S, cfg, players, data=data, render=False, plugin=PLUGIN)
    rows = read_rows(data / "episode.jsonl")
    plat = [x for x in rows if x["ev"] == "cmd" and x["seat"] == "P"]
    assert plat and all("late_steps" not in x["cmd"] for x in plat), plat[:3]   # waited for: every one on time
    assert all(x["k"] % 7 == 3 for x in plat), [x["k"] for x in plat]           # decision step + BUDGET
    seen = []
    rep = replay(_sport(), rows, observer=lambda mm: seen.append(mm))
    assert rep["state_sha"] == r["digest"] and rep["k"] == r["k"], (rep["state_sha"], r["digest"])
    assert seen and seen[-1].submitted == 0 and not seen[-1].planning           # the replay planned nothing
    again = local.play(_sport(), cfg, {s: tc_player(s) for s in cfg.seats}, data=None, render=False, plugin=PLUGIN)
    assert again["digest"] == r["digest"]                                        # deterministic in-process


def tc_player(seat):
    class P:
        n = 0

        def act(self, view):
            self.n += 1
            return {"type": "move", "v": round(0.1 * ((self.n % 5) - 2), 3), "entity": "e0"} if self.n % 3 else None

        def review(self, reply):
            return "w", "p"
    return P()


def test_realtime_never_waits_for_a_late_platform_plan():
    os.environ["FIXTURE_PLAN_SLEEP"] = "0.6"                   # 0.6 s per plan; budget 3 steps x 10 ms x 5 = 0.15 s
    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture_platform", format="duel", seats=("A", "B"), seed=1, slowdown=5.0)
    svc = RealtimeService(_sport(), PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="plat-rt-")))
    threading.Thread(target=svc.loop, daemon=True).start()
    fin = tc.run_all(svc, svc.routes(True), ["A", "B"])
    os.environ["FIXTURE_PLAN_SLEEP"] = "0"
    i = fin["integrity"]
    assert i["platform_commands"] > 0 and "platform_late" not in i, i          # core 0.5.0: never a plan miss
    assert i["platform"]["P"] == {"commands": i["platform_commands"]} and i["plan_miss_fraction"] == 0, i
    assert fin["reaction"]["platform"]["P"]["commands"] == i["platform_commands"], fin["reaction"]
    assert i["world_lag_max_s"] < 0.3, i                       # a world that waited would lag >= 0.45 s
    rows = read_rows(svc.data / "episode.jsonl")
    late = [x for x in rows if x["ev"] == "cmd" and x["seat"] == "P" and x["cmd"].get("late_steps")]
    assert late and all(x["k"] > 0 for x in late)
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]          # the replay installs them alike


def _plugin_with(extra: str) -> str:
    d = Path(tempfile.mkdtemp(prefix="plat-decl-"))
    for f in ("plugin.py", "sport.toml"):
        shutil.copy(HERE / "fixture" / f, d / f)
    with open(d / "sport.toml", "a") as f:
        f.write("\n" + extra + "\n")
    return str(d / "plugin.py")


def test_layer_delay_from_the_sport():
    assert spec_mod.layer_delay({}, "high") is None
    assert spec_mod.layer_delay({"timing": {"layer_delay_steps": 4}}, "low") == 4
    decl = {"timing": {"layer_delay_steps": {"skill": 7, "joint": 0}}}
    assert spec_mod.layer_delay(decl, "high") == 7 and spec_mod.layer_delay(decl, "low") == 0
    assert spec_mod.layer_delay({"timing": {"layer_delay_steps": {"high": 3}}}, "high") == 3
    assert spec_mod.layer_delay({"timing": {"layer_delay_steps": {"skill": 2}}}, "low") is None
    for bad in (-1, 1.5, True, "3"):
        try:
            spec_mod.layer_delay({"timing": {"layer_delay_steps": bad}}, "high")
            raise AssertionError(f"layer_delay_steps {bad!r} accepted")
        except ValueError:
            pass
    plugin = _plugin_with("[timing]\nlayer_delay_steps = { skill = 4, joint = 0 }")
    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    env = {k: v for k, v in os.environ.items() if k != "RO_TASKSPEC"}
    ts = taskspec.load(env)
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0)
    svc = RealtimeService(load_plugin(plugin), plugin, cfg, Path(tempfile.mkdtemp(prefix="plat-l-")), ts=ts)
    assert svc.plan == 4 and svc.k_cap == 5 and svc.sched.lead() == 4, (svc.plan, svc.k_cap)
    assert svc.spec("A")[1]["action"]["layer_delay_steps"] == 4
    assert svc.header_extra()["timing"]["layer_delay_steps"] == 4
    low = RealtimeService(load_plugin(plugin), plugin, MatchConfig(sport="fixture", format="duel", seats=("A", "B"),
                                                                   seed=1, slowdown=1.0, action_level="low"),
                          Path(tempfile.mkdtemp(prefix="plat-l-")), ts=ts)
    assert low.plan == 0 and low.k_cap == 1
    # the TaskSpec's own declaration wins
    d = Path(tempfile.mkdtemp(prefix="plat-ts-"))
    (d / "taskspec.json").write_text(json.dumps({
        "schema": "eo-taskspec/1", "id": "t", "track": "athlete", "protocol": "eai-standard-realtime/1.0",
        "action": {"layer_delay_steps": 2}}))
    taskspec.reset()
    ts2 = taskspec.load({**env, "RO_TASKSPEC": str(d / "taskspec.json")})
    assert ts2.layer_delay(4) == 2 and ts2.in_flight_per_robot(ts2.layer_delay(4)) == 3
    assert ts.layer_delay(4) == 4 and ts.layer_delay() == 0 and ts.in_flight_per_robot(4) == 5
    taskspec.reset()


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
