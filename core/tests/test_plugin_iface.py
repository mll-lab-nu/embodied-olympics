"""The plugin interface (IMPL-CORE item 5, eo-world/1; core 0.4.0): MatchConfig carries the Task's slots (robots per
seat, platform sides, the track) with the plugin's entity names as the fallback; Match.result() (the compatibility
default from the older hooks) with the Host's decisions over it in final.json `result`; the referee events (unit_over,
match_over, side_retired; everything else is information); Match.failsafe on a side's exit; skill / joint read as the
plugins' high / low; parse_action: the player's errors are refusals, any other exception of the plugin's parse is a
fault of the plugin (recorded, never the player's). Run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 python3 core/tests/test_plugin_iface.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_core as tc  # noqa: E402

from core import taskspec  # noqa: E402
from core.episode import read_rows  # noqa: E402
from core.sport import (MatchConfig, PluginFault, Refused, SchemaLayer, layer_for, parse_action,  # noqa: E402
                        referee_events)


class _Boom(SchemaLayer):
    """A layer whose parse fails: `how` = attr (a plugin bug), value (bad input), refused (the plugin's refusal)."""

    def __init__(self, how):
        super().__init__()
        self.how = how

    def parse(self, seat, body, match, ctx):
        if body.get("v") == 0.25:
            if self.how == "attr":
                return None.missing                                  # noqa: B018  (AttributeError: a plugin bug)
            if self.how == "value":
                raise ValueError("bad value")
            raise Refused("no")
        return super().parse(seat, body, match, ctx)


# ----------------------------------------------------------------------------------------------- the action path
def test_parse_action_tells_the_players_errors_from_the_plugins_faults():
    m = tc.SPORT.build(MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1))
    body = {"type": "move", "v": 0.25, "entity": "e0"}
    for how, kind, code in (("attr", PluginFault, 500), ("value", Refused, 400), ("refused", Refused, 400)):
        try:
            parse_action(_Boom(how), "A", dict(body), m, {})
            raise AssertionError("no exception")
        except Refused as exc:
            assert type(exc) is kind and exc.code == code, (how, type(exc), exc.code)
            if kind is PluginFault:
                assert exc.where == "parse_action" and "AttributeError" in exc.cause
    try:                                                  # the core's own input checks stay the player's error
        parse_action(_Boom("attr"), "A", {"type": "move", "v": 9.0, "entity": "e0"}, m, {})
        raise AssertionError("no exception")
    except Refused as exc:
        assert type(exc) is Refused and exc.code == 400
    assert layer_for("skill") == "high" and layer_for("joint") == "low" and layer_for("low") == "low"


def test_a_plugin_fault_is_recorded_and_the_match_goes_on():
    svc, post = tc.service(["A", "B"], fmt="duel")
    svc.layer = _Boom("attr")
    svc.sched.layer = svc.layer
    for s in "AB":
        threading.Thread(target=post["start"], args=(s, {}), daemon=True).start()
    while svc.phase != "running":
        time.sleep(0.01)
    try:                                       # in-process the refusal is raised (core/http.py answers its code)
        post["act"]("A", {"type": "move", "v": 0.25, "entity": "e0"})
        raise AssertionError("not refused")
    except PluginFault as exc:
        assert exc.code == 500 and "fault of the task" in str(exc), exc
    code, _ = post["act"]("A", {"type": "move", "v": 0.5, "entity": "e0"})
    assert code == 200
    fin = tc.run_all(svc, post, ["A", "B"])
    assert fin["valid_trial"], fin["errors"]
    f = [x for x in fin["faults"] if x["code"] == "plugin_exception"]
    assert f and f[0]["class"] == "plugin" and f[0]["where"] == "parse_action" and f[0]["seat"] == "A", fin["faults"]
    assert fin["seats"]["A"]["plugin_faults"] == 1 and fin["seats"]["A"].get("refused_invalid", 0) == 0


# ----------------------------------------------------------------------------------------------- result()
def test_result_compat_and_the_hosts_decisions():
    svc, post = tc.service(["A", "B"], fmt="duel")
    fin = tc.run_all(svc, post, ["A", "B"], A={"act": lambda s, p: p["act"](s, {"type": "move", "v": 0.5,
                                                                                    "entity": "e0"})})
    r = fin["result"]
    assert r["final"] is True and set(r["sides"]) == {"A", "B"}, r
    assert r["sides"]["A"] == {"status": "finished", "score": fin["scores"]["A"], "rank": 1}, r
    assert r["sides"]["B"]["rank"] == 2 and r["sides"]["B"]["status"] == "finished"
    svc, post = tc.service(["A", "B"], fmt="duel")                  # a resignation: the side is retired, ranked last
    for s in "AB":
        threading.Thread(target=post["start"], args=(s, {}), daemon=True).start()
    while svc.phase != "running":
        time.sleep(0.01)
    assert post["resign"]("B", {"confirm": True})[0] == 200
    fin = tc.finish(svc)
    r = fin["result"]
    assert r["final"] is False and r["sides"]["B"]["status"] == "retired" and r["sides"]["B"]["rank"] == 2, r
    assert r["sides"]["A"]["rank"] == 1 and r["sides"]["A"]["status"] == "finished", r


def test_side_retired_event_and_the_failsafe():
    """A referee event side_retired takes the side out (result: retired; no Host exit); a side that resigns from a
    match that goes on gets Match.failsafe's command (a replayed cmd row); the match stays deterministic."""
    sides = {"A": "A", "B": "B", "C": "C", "D": "D"}
    svc, post = tc.service(list(sides), sides, fmt="multi")
    m = svc.m
    step0 = m.step

    def step():
        ev = step0()
        if m.k == 12:
            ev = list(ev) + [{"kind": "side_retired", "side": "C", "why": "dnf"}, {"kind": "lap", "n": 1}]
        return ev
    m.step = step
    m.failsafe = lambda seat, mode: {"type": "move", "v": 0.0, "entity": "e0"} if mode == "hold" else None
    th = [threading.Thread(target=tc.play, args=(svc, post, s), daemon=True) for s in sides]
    for t in th:
        t.start()
    while m.k < 15:
        time.sleep(0.01)
    assert "C" in svc.retired and svc.seats["C"].retired
    code, out = post["resign"]("B", {"confirm": True})
    assert code == 200 and out["effect"] == "side_retires", out
    fin = tc.finish(svc)
    rows = read_rows(svc.data / "episode.jsonl")
    assert any(r["ev"] == "referee_retired" and r["side"] == "C" for r in rows)
    assert any(r["ev"] == "failsafe" and r["seat"] == "B" for r in rows)
    k_fs = [r["k"] for r in rows if r["ev"] == "failsafe" and r["seat"] == "B"][0]
    assert any(r["ev"] == "cmd" and r["seat"] == "B" and r["k"] == k_fs and r["cmd"]["v"] == 0.0 for r in rows)
    st = fin["result"]["sides"]
    assert st["C"]["status"] == "retired" and st["B"]["status"] == "retired" and st["A"]["status"] == "finished", st
    assert st["D"]["status"] == "finished" and [st[x]["rank"] for x in "AD"] in ([1, 2], [2, 1]), st
    assert [x["kind"] for x in fin["exits"]] == ["resigned"], fin["exits"]       # the referee's is not a Host exit
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    assert [e["kind"] for e in referee_events([{"kind": "side_retired", "side": "C"}, {"kind": "lap"}, "x"])] == \
        ["side_retired", "info", "info"]


# ----------------------------------------------------------------------------------------------- slots
def test_match_config_carries_the_slots():
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1)
    assert not {"robots", "platform", "track"} & set(cfg.to_json())            # a gen-1 record is unchanged
    assert cfg.robots_of("A") == ()
    cfg = MatchConfig(sport="fixture", format="team", seats=("A1", "B1"), seed=1, robots={"A1": ("r1",)},
                      platform={"P": {"kind": "scripted", "level": "L2", "robots": ["r9"]}}, track="engineer")
    j = cfg.to_json()
    assert j["robots"] == {"A1": ["r1"]} and j["track"] == "engineer" and MatchConfig.from_json(j).robots_of("A1") == \
        ("r1",)
    sys.path.insert(0, str(HERE))
    import test_taskspec_env as te
    path = te.write_spec(te.EO)
    with te.env(RO_TASKSPEC=str(path)):
        ts = taskspec.load()
    cfg = taskspec.match_config(ts, {"seed": 3})
    assert cfg.robots == {"A1": ("r1",), "A2": ("r2",), "B1": ("r3", "r4")} and cfg.track == "engineer"
    assert cfg.platform is None and cfg.robots_of("B1") == ("r3", "r4")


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
