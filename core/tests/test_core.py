"""Unit tests of the core's stage-0 hooks on the synthetic realtime fixture (core/tests/fixture) and of the outcome
and grading rules. Standard library + numpy; run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/embodied-agent-interface-v2-internal/eai-olympiad:0.1.0 \\
        python3 core/tests/test_core.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(READY_TIMEOUT_S="1.5", START_TIMEOUT_S="5", BARRIER_LEAD_S="0.05")

from core.episode import load_plugin  # noqa: E402
from core.grading import grade, line_ok  # noqa: E402
from core.outcome import decide  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import FINISHED, PLAYING, MatchConfig, Phase, Refused  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parent / "fixture" / "plugin.py")
SPORT = load_plugin(PLUGIN)


def service(seats, sides=None, fmt="team"):
    for s in seats:
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format=fmt, seats=tuple(seats), seed=1, slowdown=1.0, sides=sides)
    svc = RealtimeService(SPORT, PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    threading.Thread(target=svc.loop, daemon=True).start()
    return svc, svc.routes(True)


def play(svc, post, seat, review=True, act=None):
    """One seat's loop: start, then act (act(seat, post) each round) and review at every unit end until the end."""
    post["start"](seat, {})
    while svc.phase != "over":
        if svc.phase == "review":
            if review and not svc.seats[seat].ready and seat in svc.due():
                post["ready"](seat, {"why": "w", "plan": "p"})
            time.sleep(0.01)
            continue
        if svc.phase == "running" and act:
            act(seat, post)
        time.sleep(0.01)


def finish(svc, timeout=60):
    t = time.time()
    while not svc.finalized and time.time() - t < timeout:
        time.sleep(0.1)
    return json.loads((svc.data / "final.json").read_text())


def run_all(svc, post, seats, **kw):
    th = [threading.Thread(target=play, args=(svc, post, s), kwargs=kw.get(s, {}), daemon=True) for s in seats]
    for t in th:
        t.start()
    return finish(svc)


def test_seats_sides_entities_and_team_channel():
    sides = {"A1": "home", "A2": "home", "B1": "away", "B2": "away"}
    svc, post = service(list(sides), sides)
    th = [threading.Thread(target=post["start"], args=(s, {}), daemon=True) for s in sides]
    for t in th:
        t.start()
    while svc.phase != "running":
        time.sleep(0.01)
    lock = svc.seats["A1"].act_lock("e0")
    lock.acquire()                                         # an act of A1's entity e0 is in flight
    try:
        assert post["act"]("A1", {"type": "move", "v": 0.5, "entity": "e0"})[0] == 429
        code, out = post["act"]("A1", {"type": "move", "v": 0.5, "entity": "e1"})   # another entity: accepted
        assert code == 200, out
    finally:
        lock.release()
    try:
        post["act"]("A1", {"type": "move", "v": 0.5, "entity": "e9"})
        raise AssertionError("unknown entity accepted")
    except Refused:
        pass
    assert post["say"]("A1", {"text": "x" * 41})[0] == 400        # longer than max_bytes
    assert post["say"]("A1", {"text": "press high"})[0] == 200
    assert post["say"]("A1", {"text": "again"})[0] == 429          # min_interval_s in game time
    time.sleep(0.05)
    a2 = svc.routes(False)["status"]("A2", {})[1]
    b1 = svc.routes(False)["status"]("B1", {})[1]
    assert [m["text"] for m in a2["team_messages"]] == ["press high"] and a2["team_messages"][0]["from"] == "A1"
    assert b1["team_messages"] == []                               # never shown to the other side
    th = [threading.Thread(target=play, args=(svc, post, s), daemon=True) for s in sides]
    for t in th:
        t.start()
    fin = finish(svc)
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    assert fin["match_winner"] == "home" and fin["sides"]["A2"] == "home" and fin["team_messages"] == 1
    rows = [json.loads(x) for x in (svc.data / "episode.jsonl").read_text().splitlines()]
    assert any(r["ev"] == "team" and r["text"] == "press high" for r in rows)
    cmds = [r for r in rows if r["ev"] == "cmd"]
    assert cmds and cmds[0]["cmd"]["entity"] == "e1"


def test_n_sides_ranking_and_retirement():
    svc, post = service(["A", "B", "C"], fmt="multi")

    def mover(v):
        return lambda seat, p: p["act"](seat, {"type": "move", "v": v, "entity": "e0"})
    fin = run_all(svc, post, ["A", "B", "C"], A={"act": mover(0.2)}, B={"act": mover(0.1)},
                  C={"act": mover(0.9), "review": False})      # C never reviews: it retires, A and B play on
    assert fin["retired"] == ["C"] and fin["reason"] == "match_over", fin
    assert fin["ranking"] == ["A", "B", "C"] and fin["match_winner"] == "A"
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    rows = [json.loads(x) for x in (svc.data / "episode.jsonl").read_text().splitlines()]
    assert any(r["ev"] == "retire" and r["side"] == "C" for r in rows)
    r = {"cfg": fin["cfg"], **fin}
    out = grade(r, json.loads((svc.data / "replay_check.json").read_text()), {}, lambda d: {})
    assert out["A_place"] == 1 and out["C_place"] == 3 and out["A_won"] == 1 and out["success"] == 1


def test_delayed_effect_is_logged_at_its_step():
    os.environ["FIXTURE_DELAY"] = "3"
    try:
        svc, post = service(["A", "B"], fmt="duel")
        got = []

        def act(seat, p):
            if seat == "A" and not got:
                got.append(p["act"](seat, {"type": "move", "v": 0.3, "entity": "e0"}))
        fin = run_all(svc, post, ["A", "B"], A={"act": act})
    finally:
        os.environ.pop("FIXTURE_DELAY")
    code, out = got[0]
    assert code == 200, out
    eff = out["took_effect"]
    assert eff["effect_step"] == eff["step"] + 3
    rows = [json.loads(x) for x in (svc.data / "episode.jsonl").read_text().splitlines()]
    cmd = next(r for r in rows if r["ev"] == "cmd" and r["seat"] == "A")
    assert cmd["k"] == eff["effect_step"]
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]


def test_observation_query_and_runtime_whitelist():
    svc, post = service(["A", "B"], fmt="duel")
    th = [threading.Thread(target=post["start"], args=(s, {}), daemon=True) for s in "AB"]
    for t in th:
        t.start()
    while svc.phase != "running":
        time.sleep(0.01)
    code, out = post["observe"]("A", {"query": {"view": "near"}})
    assert code == 200 and out["now"]["view"] == "near"
    for bad in ({"query": {"view": "sideways"}}, {"query": "near"}):
        try:
            post["observe"]("A", bad)
            raise AssertionError(f"query {bad} accepted")
        except Refused:
            pass
    code, out = post["observe"]("A", {"query": {"view": "far"}})     # the sport leaks a field: dropped + error
    assert code == 200 and "secret_state" not in out["now"]
    assert any(e["where"] == "observation" for e in svc.errors)
    svc.end("collected")
    fin = finish(svc)
    assert not fin["valid_trial"]


class Stub:
    def __init__(self, sc, finished=True, rules=None, rank=None):
        self.sc, self.fin, self.rules, self.rank = sc, finished, rules, rank

    def scores(self):
        return self.sc

    def phase(self):
        return Phase(FINISHED if self.fin else PLAYING)

    def tiebreaks(self):
        return self.rules if self.rules is not None else [("last", lambda m: "B")]

    def ranking(self):
        return self.rank


def test_outcome_rules():
    assert decide(Stub({"A": 30}, rules=[]), sides=["A"]).solo                     # solo: no winner
    assert decide(Stub({"A": 30}, rules=[]), sides=["A"]).winner is None
    assert decide(Stub({"A": 1, "B": 1}), sides=["A", "B"]).winner == "B"         # last tiebreak decides
    assert decide(Stub({"A": 1, "B": 1}), "A", "clock", ["A", "B"]).winner == "B"
    o = decide(Stub({"A": 1, "B": 3, "C": 2}, rank=["B", "C", "A"]), sides=["A", "B", "C"])
    assert o.winner == "B" and o.ranking == ["B", "C", "A"]
    try:
        decide(Stub({"A": 1, "B": 1}, rules=[("x", lambda m: None)]), sides=["A", "B"])
        raise AssertionError("a draw was accepted")
    except RuntimeError:
        pass
    assert decide(Stub({"A": 1, "B": 1}, finished=False), sides=["A", "B"]).winner is None


def test_grading_success_rules():
    assert line_ok(30, {"score_at_least": 30}) and not line_ok(29, {"score_at_least": 30})
    assert line_ok(3, {"score_at_most": 4})
    base = {"cfg": {"seats": ["A"]}, "sides": {"A": "A"}, "deterministic": True, "state_sha": "s", "scores": {"A": 31},
            "match_winner": None, "commands_sha": "c", "source_sha": "x", "steps": 5, "reason": "match_over",
            "valid_trial": True, "finalized": True, "errors": [], "meter_error": {}, "proxy_error": {}, "solo": True,
            "transient_api_errors": {}, "unrecovered_api_errors": {}, "player_modes": {"A": "oracle"},
            "format": "single", "play": "program"}
    rc = {"state_sha": "s", "scores": {"A": 31}, "winner": None, "commands_sha": "c", "source_sha": "x", "k": 5}
    contract = {"formats": {"single": {"success": {"score_at_least": 30}}}}
    assert grade(base, rc, contract, lambda d: {})["success"] == 1
    low = dict(base, scores={"A": 20})
    assert grade(low, dict(rc, scores={"A": 20}), contract, lambda d: {})["success"] == 0
    opp = dict(base, solo=False, match_winner="opponent")                            # single vs a scripted opponent
    assert grade(opp, dict(rc, winner="opponent"), contract, lambda d: {})["success"] == 0
    opp = dict(base, solo=False, match_winner="A")
    assert grade(opp, dict(rc, winner="A"), contract, lambda d: {})["success"] == 1


def test_launch_seat_env_second_account_and_route():
    from core.launch import PROXY, seat_env
    env = {"KEY_ACCOUNT": "t1", "KEY_ACCOUNT_2": "t2", "THINK_OPENAI_ROUTE": "openrouter",
           "RO_SEAT_SELECT_A": "KEY_ACCOUNT=KEY_ACCOUNT_2", "RO_SEAT_SELECT_B": "",
           "RO_SEAT_ENV_THINK_OPENAI_ROUTE_B": "azure", "RO_SEAT_ENV_THINK_OPENAI_ROUTE_A": ""}
    a, b = seat_env("A", env, ["A", "B"]), seat_env("B", env, ["A", "B"])
    assert a["KEY_ACCOUNT"] == "t2" and b["KEY_ACCOUNT"] == "t1"
    assert a["THINK_OPENAI_ROUTE"] == "openrouter" and b["THINK_OPENAI_ROUTE"] == "azure"
    assert a["THINK_USAGE_FILE"].endswith("think_usage_A.json") and a["THINK_CLIENT_HOST"] == "seat_a"
    assert PROXY.parts[-2:] == ("metering", "think_proxy.py")     # where tools/sportlib.py puts the proxy


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for name, f in tests:
        t = time.time()
        try:
            f()
            print(f"ok   {name} ({time.time() - t:.1f} s)")
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
