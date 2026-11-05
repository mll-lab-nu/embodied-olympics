"""Unit tests of the core's stage-0 hooks on the synthetic realtime fixture (core/tests/fixture), of the start window
(no-show rule, at the window and at a collect before the start, both protocols; turn fixture core/tests/fixture_turn) and of the outcome and grading rules. Standard library + numpy; run in the sim image:
    docker run --rm -v $PWD:/w -w /w ghcr.io/mll-lab-nu/eai-olympiad:0.1.0 \\
        python3 core/tests/test_core.py
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(READY_TIMEOUT_S="1.5", START_TIMEOUT_S="5", BARRIER_LEAD_S="0.05")

from core.episode import load_plugin, read_rows  # noqa: E402
from core.grading import grade, line_ok  # noqa: E402
from core.outcome import decide  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import FINISHED, PLAYING, MatchConfig, Phase, Refused  # noqa: E402
from core.turn import TurnService  # noqa: E402

PLUGIN = str(Path(__file__).resolve().parent / "fixture" / "plugin.py")
SPORT = load_plugin(PLUGIN)
PLUGIN_TURN = str(Path(__file__).resolve().parent / "fixture_turn" / "plugin.py")
SPORT_TURN = load_plugin(PLUGIN_TURN)


def service(seats, sides=None, fmt="team"):
    for s in seats:
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format=fmt, seats=tuple(seats), seed=1, slowdown=1.0, sides=sides)
    svc = RealtimeService(SPORT, PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    threading.Thread(target=svc.loop, daemon=True).start()
    return svc, svc.routes(True)


def turn_service(seats, sides=None, fmt="duel"):
    for s in seats:
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture_turn", format=fmt, seats=tuple(seats), seed=1, first=seats[0], sides=sides,
                      action_level="low")
    svc = TurnService(SPORT_TURN, PLUGIN_TURN, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    threading.Thread(target=svc.loop, daemon=True).start()
    return svc, svc.routes(True)


def play_turn(svc, post, seat, v=0.5):
    """One seat's turn loop: start, then on its turn act (v) and review, until the end."""
    post["start"](seat, {})
    while svc.phase != "over":
        st = post["wait"](seat, {"timeout_s": 1})[1]["state"]
        if st["done"] or not st["your_turn"]:
            continue
        if st["awaiting_review"]:
            post["ready"](seat, {"why": "w", "plan": "p"})
        else:
            post["act"](seat, {"v": v})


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
    with svc.cond:
        svc.flight["A1"]["e0"] = [10 ** 9]                 # an act of A1's entity e0 is in flight (K = 1)
    try:
        assert post["act"]("A1", {"type": "move", "v": 0.5, "entity": "e0"})[0] == 429
        code, out = post["act"]("A1", {"type": "move", "v": 0.5, "entity": "e1"})   # another entity: accepted
        assert code == 200, out
    finally:
        with svc.cond:
            svc.flight["A1"]["e0"] = []
    try:
        post["act"]("A1", {"type": "move", "v": 0.5, "entity": "e9"})
        raise AssertionError("unknown entity accepted")
    except Refused:
        pass
    assert post["say"]("A1", {"text": "x" * 41})[0] == 400        # longer than max_bytes
    assert post["say"]("A1", {"text": "press high"})[0] == 200
    assert post["say"]("A1", {"text": "again"})[0] == 429          # min_interval_s in game time
    time.sleep(0.05)
    get = svc.routes(False)
    a2 = get["status"]("A2", {})[1]
    b1 = get["status"]("B1", {})[1]
    assert [m["text"] for m in a2["team_messages"]] == ["press high"] and a2["team_messages"][0]["from"] == "A1"
    assert a2["team_messages"][0]["seq"] == 1 and a2["team_seq"] == 1
    assert b1["team_messages"] == [] and b1["team_seq"] == 0       # never shown to the other side
    # core 0.2.20: reading never consumes: a second client of the same seat (the agent's own status, a monitor)
    # sees the same message; a read mark gives only newer ones; the sender never gets its own message back
    again = get["status"]("A2", {})[1]
    assert [m["text"] for m in again["team_messages"]] == ["press high"]
    assert get["status"]("A2", {"team_since": 1})[1]["team_messages"] == []
    assert get["status"]("A1", {})[1]["team_messages"] == [] and get["status"]("A1", {})[1]["team_seq"] == 1
    assert post["team"]("A2", {"since": 0})[1]["messages"][0]["text"] == "press high"
    assert post["team"]("B1", {})[1]["messages"] == []
    for bad in (-1, 1.5, "x", [1], True):
        try:
            get["status"]("A2", {"team_since": bad})
            raise AssertionError(f"read mark {bad!r} accepted")
        except Refused:
            pass
    th = [threading.Thread(target=play, args=(svc, post, s), daemon=True) for s in sides]
    for t in th:
        t.start()
    fin = finish(svc)
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    assert fin["match_winner"] == "home" and fin["sides"]["A2"] == "home" and fin["team_messages"] == 1
    rows = read_rows(svc.data / "episode.jsonl")
    assert any(r["ev"] == "team" and r["text"] == "press high" for r in rows)
    cmds = [r for r in rows if r["ev"] == "cmd"]
    assert cmds and cmds[0]["cmd"]["entity"] == "e1"


def test_n_sides_ranking_and_retirement():
    """Three sides (core 0.4.0, one exit rule): C resigns in the second unit: it retires, A and B play on, the retired
    side is ranked last although it led on score; a missed review never retires anyone."""
    svc, post = service(["A", "B", "C"], fmt="multi")
    gone = []

    def mover(v):
        return lambda seat, p: p["act"](seat, {"type": "move", "v": v, "entity": "e0"})

    def c_act(seat, p):
        if svc.m.unit() >= 1 and not gone:
            gone.append(p["resign"](seat, {"confirm": True}))
        elif not gone:
            p["act"](seat, {"type": "move", "v": 0.9, "entity": "e0"})
    fin = run_all(svc, post, ["A", "B", "C"], A={"act": mover(0.2)}, B={"act": mover(0.1)},
                  C={"act": c_act})
    assert gone[0][0] == 200 and gone[0][1]["effect"] == "side_retires" and gone[0][1]["side"] == "C", gone
    assert fin["retired"] == ["C"] and fin["reason"] == "match_over", fin
    assert fin["ranking"] == ["A", "B", "C"] and fin["match_winner"] == "A"
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    assert [(x["side"], x["kind"]) for x in fin["exits"]] == [("C", "resigned")], fin["exits"]
    rows = read_rows(svc.data / "episode.jsonl")
    assert any(r["ev"] == "retire" and r["side"] == "C" and r["why"] == "resigned" for r in rows)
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
    rows = read_rows(svc.data / "episode.jsonl")
    cmd = next(r for r in rows if r["ev"] == "cmd" and r["seat"] == "A")
    assert cmd["k"] == eff["effect_step"]
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    rc = fin["reaction"]                                  # core 0.2.23: the layer's delay is part of the report
    assert rc["effect_delay_steps"] == 3 and rc["by_seat"]["A"]["acts"] == 1 and rc["replayed"] is True, rc
    assert rc["by_seat"]["A"]["program_latency_steps"]["max"] == cmd["k"] - cmd["seen"] >= 3, (rc, cmd)


def fixture_with_timing(**timing):
    """A copy of the realtime fixture whose sport.toml has a [timing] table with these keys (e.g. layer_delay_steps;
    the removed reaction_delay_steps, refused since core 0.5.0)."""
    import shutil
    d = Path(tempfile.mkdtemp(prefix="core-test-timing-")) / "fixture"
    shutil.copytree(Path(PLUGIN).parent, d, ignore=shutil.ignore_patterns("__pycache__"))
    (d / "sport.toml").write_text((d / "sport.toml").read_text() + "\n[timing]\n"
                                  + "".join(f"{k} = {v}\n" for k, v in timing.items()))
    return str(d / "plugin.py")


def test_reaction_delay_removed():
    """core 0.5.0 (decided 10-28): the declared reaction delay D is gone; a sport.toml that still names it is refused
    by the core (the realtime service and local play alike), with the reason."""
    from core import local, spec as spec_mod
    assert not hasattr(spec_mod, "reaction_delay")
    plugin = fixture_with_timing(reaction_delay_steps=2)
    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=5.0)
    for name, build in (("service", lambda: RealtimeService(load_plugin(plugin), plugin, cfg,
                                                            Path(tempfile.mkdtemp(prefix="core-test-")))),
                        ("local", lambda: local.play(SPORT, cfg, {}, render=False, plugin=plugin))):
        try:
            build()
            raise AssertionError(f"{name}: [timing] reaction_delay_steps was accepted")
        except ValueError as exc:
            assert "reaction_delay_steps" in str(exc) and "removed" in str(exc), (name, exc)


def test_effect_at_the_next_boundary_without_l():
    """L = 0: an act takes effect at the next control-step boundary after its receipt; /spec names no reaction delay
    and the reply no seen_step."""
    svc, post = service(["A", "B"], fmt="duel")
    sp = svc.spec("A")[1]
    assert "reaction_delay_steps" not in sp["timing"] and "reaction_delay_steps" not in sp["action"], sp
    assert sp["action"]["layer_delay_steps"] == 0 and sp["action"]["in_flight_per_robot"] == 1, sp["action"]
    got = []

    def act(seat, p):
        if not got and svc.phase == "running":
            code, ob = p["observe"](seat, {})
            code, out = p["act"](seat, {"type": "move", "v": 0.3, "entity": "e0"})
            if code == 200:
                got.append((ob["now"]["step"], out))
    fin = run_all(svc, post, ["A", "B"], A={"act": act})
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    seen, out = got[0]
    eff = out["took_effect"]
    assert "seen_step" not in eff and "reaction_delay_steps" not in eff and eff["step"] < seen + 4, got
    assert out["effect_step"] == out["received_step"] == eff["step"], out


def test_local_play_deterministic():
    """core/local.py: an act answers the observation at k and takes effect at k (no reaction delay, no wall clock);
    two runs give the same state digest and the episode replays to it in a fresh replay; a sport.toml
    layer_delay_steps changes nothing here (no wall clock: an act is planned synchronously)."""
    from core import local
    from core.episode import read_rows, replay

    class Mover:
        def __init__(self):
            self.n = 0

        def act(self, view):
            self.n += 1
            return {"type": "move", "entity": "e0", "v": round(0.1 * (self.n % 7) - 0.3, 3)}

    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0)
    out = {}
    for name, plugin in (("none", PLUGIN), ("none again", PLUGIN), ("L3", fixture_with_timing(layer_delay_steps=3))):
        d = Path(tempfile.mkdtemp(prefix="core-test-"))
        r = local.play(SPORT, cfg, {"A": Mover(), "B": Mover()}, data=d, render=False, plugin=plugin)
        rows = read_rows(d / "episode.jsonl")
        rep = replay(SPORT, rows)
        assert rep["state_sha"] == r["digest"] and rep["scores"] == r["scores"], (name, rep, r)
        out[name] = (r["digest"], [x["k"] for x in rows if x["ev"] == "cmd"])
    assert out["none"] == out["none again"] == out["L3"]
    assert out["none"][1] and all(k % 5 == 0 for k in out["none"][1]), out["none"][1][:10]


def reaction_match(plugin, slow_s=0.35, slowdown=5.0, n=8):
    """A duel on the fixture at 50 ms per step: seat A is a fast player (acts right after each observation), seat B a
    slow one (thinks slow_s wall seconds between its observation and its act). Returns final.json, replay_check.json,
    the episode rows and what each act's reply said."""
    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=slowdown)
    os.environ["READY_TIMEOUT_S"] = "5"                  # a loaded host: the slow seat still reviews in time
    try:                                                 # core 0.3.0: a service reads its timing once (TaskSpec)
        svc = RealtimeService(load_plugin(plugin), plugin, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    finally:
        os.environ["READY_TIMEOUT_S"] = "1.5"
    threading.Thread(target=svc.loop, daemon=True).start()
    post = svc.routes(True)
    got = {"A": [], "B": []}

    def player(think):
        def act(seat, p):
            if len(got[seat]) >= n or svc.phase != "running":
                return
            code, ob = p["observe"](seat, {})
            if code != 200 or ob["now"]["phase"] != "running":
                return
            time.sleep(think)
            code, out = p["act"](seat, {"type": "move", "v": 0.1, "entity": "e0"})
            if code == 200:
                got[seat].append((ob["now"]["step"], out["took_effect"]))
        return act
    fin = run_all(svc, post, ["A", "B"], A={"act": player(0.0)}, B={"act": player(slow_s)})
    assert fin["valid_trial"], {k: fin.get(k) for k in ("reason", "phase", "finalized", "deterministic", "errors")}
    rows = read_rows(svc.data / "episode.jsonl")
    return fin, json.loads((svc.data / "replay_check.json").read_text()), rows, got


def check_reaction_report(fin, rep, rows, L):
    """final.json `reaction` = the rows' numbers = the replay's, and grading never sees it."""
    from core.episode import reaction_report
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    r = fin["reaction"]
    assert r["policy"] == "report_only" and r["layer_delay_steps"] == L and r["replayed"] is True, r
    assert "reaction_delay_steps" not in r, r
    assert rep["reaction"]["by_seat"] == r["by_seat"], (rep["reaction"], r)
    head = next(x for x in rows if x["ev"] == "header")
    assert head["timing"] == {"effect_delay_steps": 0, "layer_delay_steps": L}, head
    assert reaction_report(rows, ("A", "B"), 0, L)["by_seat"] == r["by_seat"]
    for seat in ("A", "B"):
        acts = [x for x in rows if x["ev"] == "cmd" and x["seat"] == seat and "received_step" in x]
        lags = sorted(x["k"] - x["seen"] for x in acts if x.get("seen") is not None)
        b = r["by_seat"][seat]
        # core 0.5.0: an act is on time when it took effect at received + L
        assert b["acts"] == len(acts) > 0 and b["on_time"] == sum(x["k"] - x["received_step"] <= L for x in acts), \
            (seat, b)
        assert b["share"] == round(b["on_time"] / b["acts"], 6) and b["program_latency_steps"]["max"] == lags[-1], b
    out = grade({"cfg": fin["cfg"], **fin}, rep, {}, lambda d: {})
    assert not any("reaction" in k or "within" in k or "latency" in k for k in out), sorted(out)
    return r["by_seat"]


def test_reaction_report_with_a_planning_budget():
    """core 0.2.23 (report only), core 0.5.0 semantics: every act of either player takes effect exactly L steps after
    it was received (on time); what differs is the program latency from the state each answered (a diagnostic): the
    fast player's is about L, the slow player's (0.35 s of thinking = 7 steps at 50 ms) L + its thinking. final.json
    gives the counts, the share and that latency's median / p90 / max per seat, the fresh-process replay recomputes the
    same numbers, grading ignores them."""
    L = 2
    fin, rep, rows, got = reaction_match(fixture_with_timing(layer_delay_steps=L))
    by = check_reaction_report(fin, rep, rows, L)
    a, b = by["A"], by["B"]
    lat_a, lat_b = a["program_latency_steps"], b["program_latency_steps"]
    assert a["on_time"] == a["acts"] and lat_a["median"] <= L + 1, a                  # fast: about L
    assert b["on_time"] == b["acts"] and b["late"] == 0 and lat_b["median"] >= L + 3, b
    for seen, eff in got["B"]:                                       # the replies agree with the report
        assert "seen_step" not in eff and eff["step"] - seen > L, (seen, eff)


def test_reaction_report_without_a_planning_budget():
    """L = 0: an act takes effect at the boundary of the step it was received at (on time); the slow player's program
    latency from the state it answered is its thinking; the act replies carry no seen_step; the report is in
    final.json and the replay."""
    fin, rep, rows, got = reaction_match(PLUGIN)
    by = check_reaction_report(fin, rep, rows, 0)
    assert by["B"]["on_time"] == by["B"]["acts"] and by["B"]["program_latency_steps"]["median"] >= 4, by["B"]
    assert by["A"]["program_latency_steps"]["median"] <= 1, by["A"]
    assert all("seen_step" not in eff for _, eff in got["A"] + got["B"])


def test_reaction_report_rule_and_old_episodes():
    """reaction_report on rows: the layer's fixed effect delay counts in the due step; ticks (no `seen`) are not acts;
    an act whose seat had been sent no world state is `unseen`; an episode before 0.2.23 gives empty seats."""
    from core.episode import reaction_report
    rows = [{"ev": "cmd", "k": 10, "seat": "A", "cmd": {}, "seen": 7}, {"ev": "cmd", "k": 11, "seat": "A", "cmd": {}},
            {"ev": "cmd", "k": 20, "seat": "A", "cmd": {}, "seen": 14}, {"ev": "cmd", "k": 21, "seat": "B", "cmd": {},
                                                                          "seen": None}]
    r = reaction_report(rows, ("A", "B"), 3)["by_seat"]
    assert r["A"] == {"acts": 2, "on_time": 1, "share": 0.5,
                      "program_latency_steps": {"median": 4.5, "p90": 6, "max": 6},
                      "late": 0, "late_steps_max": 0, "unseen": 0}, r
    assert r["B"] == {"acts": 0, "on_time": 0, "share": None, "program_latency_steps": None, "late": 0,
                      "late_steps_max": 0, "unseen": 1}, r
    old = reaction_report([{"ev": "cmd", "k": 3, "seat": "A", "cmd": {}}], ("A",), 0)["by_seat"]
    assert old == {"A": {"acts": 0, "on_time": 0, "share": None, "program_latency_steps": None, "late": 0,
                         "late_steps_max": 0, "unseen": 0}}, old
    # core 0.4.0 rows (received_step): on time at received + L + the layer's delay, late by the difference
    new = [{"ev": "cmd", "k": 13, "seat": "A", "cmd": {}, "seen": 5, "received_step": 10},
           {"ev": "cmd", "k": 16, "seat": "A", "cmd": {}, "seen": None, "received_step": 11}]
    r = reaction_report(new, ("A",), 1, 2)["by_seat"]["A"]
    assert r["acts"] == 2 and r["on_time"] == 1 and r["late"] == 1 and r["late_steps_max"] == 2, r
    assert r["unseen"] == 1 and r["program_latency_steps"] == {"median": 8.0, "p90": 8, "max": 8}, r


def test_local_play_team_channel_of_builtin_players():
    """core 0.2.21: a built-in player's optional message(view) goes on the team channel in local play as POST /say
    would (the channel's limits; a refused message is dropped), reaches its teammates' views (team_messages) and never
    the other side, is a `team` row of the episode, and changes nothing the replay sees."""
    from core import local
    from core.episode import read_rows, replay

    class Talker:
        def __init__(self, seat):
            self.seat, self.heard, self.n = seat, [], 0

        def act(self, view):
            self.heard += [(m["from"], m["text"]) for m in view["state"].get("team_messages") or []]
            self.n += 1
            return {"type": "move", "entity": "e0", "v": 0.1}

        def message(self, view):
            return f"{self.seat} {self.n}" if self.seat.endswith("1") else None

    sides = {"A1": "home", "A2": "home", "B1": "away", "B2": "away"}
    cfg = MatchConfig(sport="fixture", format="team", seats=tuple(sides), seed=1, slowdown=1.0, sides=sides)
    d = Path(tempfile.mkdtemp(prefix="core-test-"))
    players = {s: Talker(s) for s in sides}
    r = local.play(SPORT, cfg, players, data=d, render=False, plugin=PLUGIN)
    rows = read_rows(d / "episode.jsonl")
    team = [x for x in rows if x["ev"] == "team"]
    assert team and {x["seat"] for x in team} == {"A1", "B1"}, team[:3]
    ks = [x["k"] for x in team if x["seat"] == "A1"]
    assert all(b - a >= 0.2 / SPORT.build(cfg).dt - 1e-9 for a, b in zip(ks, ks[1:])), ks[:5]   # min_interval_s
    assert players["A2"].heard and all(f == "A1" for f, _ in players["A2"].heard)
    assert players["B2"].heard and all(f == "B1" for f, _ in players["B2"].heard)
    assert not players["A1"].heard and not players["B1"].heard                    # never their own, never the others'
    rep = replay(SPORT, rows)
    assert rep["state_sha"] == r["digest"] and rep["scores"] == r["scores"]


def test_preview_format_is_never_official():
    """core 0.2.21: a format declared preview ([formats.<f>] preview = true, in the contract's formats) is never an
    official configuration, whatever its seed, level and first player; the same match in a non-preview format is."""
    from core.grading import official
    d = {"format": "tm", "seed": 202, "first": "A", "slowdown": 10.0, "play": "program",
         "cfg": {"seats": ["A1", "A2"], "level": 2}, "sides": {"A1": "A", "A2": "A"}}
    contract = {"official": {"seeds": [202], "levels": [2, 3], "first_any": True},
                "formats": {"tm": {"seats": ["A1", "A2"], "opponent": True, "preview": True}}}
    assert not official(d, contract)
    contract["formats"]["tm"].pop("preview")
    assert official(d, contract)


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


class start_window:
    """START_TIMEOUT_S for one test."""
    def __init__(self, s):
        self.s = s

    def __enter__(self):
        self.old, os.environ["START_TIMEOUT_S"] = os.environ.get("START_TIMEOUT_S"), str(self.s)

    def __exit__(self, *a):
        os.environ["START_TIMEOUT_S"] = self.old


def graded(svc, fin):
    return grade(fin, json.loads((svc.data / "replay_check.json").read_text()), {}, lambda d: {})


def check_no_show(svc, fin, absent="B", winner="A"):
    """The side that never started lost by forfeit, the trial is valid and replays; the grader agrees."""
    assert fin["reason"] == "no_show" and fin["forfeiting"] == absent, fin
    assert fin["match_winner"] == winner and fin["winner"] == winner and fin["decided_by"] == "forfeit:no_show"
    assert fin["valid_trial"] and fin["deterministic"] and not fin["technical_failure"], fin["errors"]
    assert fin["joined"][absent] is False and fin["steps"] == 0
    rows = read_rows(svc.data / "episode.jsonl")
    assert any(r["ev"] == "forfeit" and r["seat"] == absent and r["why"] == "no_show" for r in rows)
    out = graded(svc, fin)
    assert out["valid_trial"] == 1 and out["success"] == 1 and out["no_show"] == 1, out
    assert out[f"{winner}_won"] == 1 and out[f"{absent}_won"] == 0 and out[f"{absent}_no_show"] == 1
    assert out[f"{winner}_no_show"] == 0


def test_no_show_realtime_duel_present_side_wins():
    with start_window(1):
        svc, post = service(["A", "B"], fmt="duel")
        threading.Thread(target=post["start"], args=("A", {}), daemon=True).start()   # B never starts
        fin = finish(svc)
        assert svc.spec("A")[1]["start"]["window_s"] == 1.0
    check_no_show(svc, fin)


def test_no_show_turn_duel_present_side_wins():
    with start_window(1):
        svc, post = turn_service(["A", "B"])
        assert post["start"]("B", {})[0] == 200                                    # A never starts
        fin = finish(svc)
    check_no_show(svc, fin, absent="A", winner="B")
    assert "start" in svc.spec("B")[1]


def test_no_show_turn_duel_late_start_refused():
    with start_window(1):
        svc, post = turn_service(["A", "B"])
        post["start"]("A", {})
        fin = finish(svc)
        assert post["start"]("B", {})[0] == 409                                    # the window has closed
    check_no_show(svc, fin)


def test_no_show_nobody_started_is_invalid():
    """Nobody starts; the sessions end (the collect): core 0.4.0 records that only (harness_exit); when the start
    window closes the match does not count (incomplete)."""
    for make in (lambda: service(["A", "B"], fmt="duel"), lambda: turn_service(["A", "B"])):
        with start_window(1):
            svc, post = make()
        time.sleep(0.3)
        svc.collect()                                                              # the session ends, nobody started
        time.sleep(0.2)
        assert svc.phase == "prepare"                                              # an event, not an end
        fin = finish(svc)
        assert fin["reason"] == "incomplete" and fin["winner"] is None and fin["match_winner"] is None, fin
        assert not fin["valid_trial"] and fin["forfeiting"] is None and fin["termination"] == "not_started"
        assert fin["harness_exits"] == {"A": [0], "B": [0]}, fin["harness_exits"]
        out = graded(svc, fin)
        assert out["valid_trial"] == 0 and out["success"] == 0 and out["no_show"] == 0


def test_no_show_every_side_absent_after_the_window_is_invalid():
    sides = {"A1": "home", "A2": "home", "B1": "away", "B2": "away"}
    with start_window(1):                       # one home seat started: no side complete when the window closes
        svc, post = service(list(sides), sides)
        threading.Thread(target=post["start"], args=("A1", {}), daemon=True).start()
        fin = finish(svc)
    assert fin["reason"] == "incomplete" and fin["winner"] is None and not fin["valid_trial"], fin
    with start_window(1):
        svc, post = turn_service(list(sides), sides, fmt="team")
        post["start"]("B2", {})
        fin = finish(svc)
    assert fin["reason"] == "incomplete" and fin["winner"] is None and not fin["valid_trial"], fin


def test_no_show_team_side_with_a_missing_seat_loses():
    sides = {"A1": "home", "A2": "home", "B1": "away", "B2": "away"}
    with start_window(1):
        svc, post = turn_service(list(sides), sides, fmt="team")
        for s in ("A1", "B1", "B2"):                                               # A2 never starts
            post["start"](s, {})
        fin = finish(svc)
    assert fin["reason"] == "no_show" and fin["forfeiting"] == "A2" and fin["match_winner"] == "away", fin
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]


def check_single_no_show(svc, fin):
    """A single side that never started: a valid loss by forfeit (no_show), replayed; success 0."""
    assert fin["reason"] == "no_show" and fin["forfeiting"] == "A" and fin["winner"] is None, fin
    assert fin["valid_trial"] and fin["deterministic"] and fin["decided_by"] == "forfeit:no_show", fin["errors"]
    assert fin["joined"]["A"] is False and fin["steps"] == 0, fin
    out = graded(svc, fin)
    assert out["valid_trial"] == 1 and out["success"] == 0 and out["no_show"] == 1 and out["A_no_show"] == 1, out
    assert out["A_won"] == 0 and out["abandoned"] == 0, out


def test_no_show_single_player_valid_loss():
    """One side: the window opens at the service start; not started when it closes = a valid loss (no_show, success
    0). A session that ends before the window closes is the same valid loss, decided at the collect (core 0.2.7)."""
    for make in (lambda: service(["A"], fmt="solo"), lambda: turn_service(["A"], fmt="solo")):
        with start_window(1):
            svc, post = make()
            fin = finish(svc)
        check_single_no_show(svc, fin)
        assert fin["elapsed_s"] >= 0.9, fin["elapsed_s"]


# ---------------------------------------------- a session that ends before its side started (core 0.2.7, core rule 5)
def collect_rows(svc):
    return [r for r in read_rows(svc.data / "episode.jsonl") if r["ev"] == "collect_before_start"]


def test_prestart_single_collect_is_an_event_then_no_show():
    """The single side's session ends inside the start window without a start: core 0.4.0 records it
    only; the side is a no_show when the window closes (a valid loss), not at the collect (cores
    0.2.7-0.3.0 decided it at once)."""
    for make in (lambda: service(["A"], fmt="solo"), lambda: turn_service(["A"], fmt="solo")):
        with start_window(1.5):
            svc, post = make()
        time.sleep(0.3)
        svc.collect()
        time.sleep(0.3)
        assert svc.phase == "prepare", svc.phase
        fin = finish(svc)
        check_single_no_show(svc, fin)
        assert not collect_rows(svc) and fin["harness_exits"] == {"A": [0]}, fin["harness_exits"]


def test_prestart_duel_collected_before_the_window_absent_side_loses():
    """Two sides, one started, the other never; the sessions end inside the window: the absent side loses (no_show,
    valid), the present side wins, as when the window closes (core rule 5)."""
    with start_window(1.5):
        svc, post = service(["A", "B"], fmt="duel")
    threading.Thread(target=post["start"], args=("A", {}), daemon=True).start()   # B never starts
    t = time.time()
    while not svc.seats["A"].joined and time.time() - t < 5:
        time.sleep(0.01)
    svc.collect()                                     # core 0.4.0: an event; the window closes and B loses
    fin = finish(svc)
    check_no_show(svc, fin)
    with start_window(1.5):
        svc, post = turn_service(["A", "B"])
    assert post["start"]("B", {})[0] == 200                                        # A never starts
    svc.collect()
    fin = finish(svc)
    check_no_show(svc, fin, absent="A", winner="B")
    assert not collect_rows(svc) and sorted(fin["harness_exits"]) == ["A", "B"]


def test_prestart_no_show_check_accepts_a_forfeit_hook_that_ends_the_world():
    """core 0.2.12: the generic check prestart_no_show (core/testkit.py) asks for the forfeit's decision at step 0,
    not for an unfinished world. A sport whose forfeit hook ends its world (the game over, the winner set) is
    decided the same way (the forfeit comes first in core.outcome.decide); cores 0.2.7-0.2.11 failed it."""
    from core import testkit
    cfg = MatchConfig(sport="fixture_turn", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    game = type(SPORT_TURN.build(cfg))
    decl = {"formats": {"solo": {"seats": ["A"]}, "duel": {"seats": ["A", "B"], "first": ["A", "B"]}},
            "modes": {"action_levels": ["low"]}}
    plain = testkit.t_prestart_no_show(SPORT_TURN, PLUGIN_TURN, decl)
    phase = game.phase

    def forfeit(self, seat, why):
        self.ended = why
        return True
    game.forfeit = forfeit
    game.phase = lambda self: Phase(FINISHED, reason=self.ended) if getattr(self, "ended", None) else phase(self)
    try:
        ended = testkit.t_prestart_no_show(SPORT_TURN, PLUGIN_TURN, decl)
    finally:
        del game.forfeit
        game.phase = phase
    for rows, finished in ((plain, False), (ended, True)):
        assert [r["name"] for r in rows] == ["prestart_no_show:solo", "prestart_no_show:duel"], rows
        assert all(r["ok"] for r in rows), rows
        assert all(json.loads(r["detail"])["finished"] is finished for r in rows), rows


def test_prestart_team_side_with_a_missing_seat_loses_at_the_window():
    sides = {"A1": "home", "A2": "home", "B1": "away", "B2": "away"}
    with start_window(1.5):
        svc, post = turn_service(list(sides), sides, fmt="team")
    for s in ("A1", "B1", "B2"):                                                   # A2 never starts
        post["start"](s, {})
    svc.collect()
    fin = finish(svc)
    assert fin["reason"] == "no_show" and fin["forfeiting"] == "A2" and fin["match_winner"] == "away", fin
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    out = graded(svc, fin)
    assert out["A2_no_show"] == 1 and out["A1_no_show"] == 0 and out["B1_won"] == 1 and out["A1_won"] == 0, out


def test_prestart_no_side_present_at_the_collect_does_not_count():
    """No side complete (one home seat started): the collect is an event (core 0.4.0); when the window closes the
    match does not count (incomplete)."""
    sides = {"A1": "home", "A2": "home", "B1": "away", "B2": "away"}
    for make, reason in ((lambda: service(list(sides), sides), "incomplete"),
                         (lambda: turn_service(list(sides), sides, fmt="team"), "incomplete")):
        with start_window(1.5):
            svc, post = make()
        threading.Thread(target=post["start"], args=("A1", {}), daemon=True).start()
        t = time.time()
        while not svc.seats["A1"].joined and time.time() - t < 5:
            time.sleep(0.01)
        svc.collect()
        fin = finish(svc)
        assert fin["reason"] == reason and fin["forfeiting"] is None and fin["winner"] is None, fin
        assert not fin["valid_trial"] and graded(svc, fin)["no_show"] == 0 and not collect_rows(svc), fin


def test_prestart_n_sides_collect():
    """Three sides, the sessions end before the window closes (an event): at the window one absent side retires and
    the two others play on (the one exit rule); two absent: the first retires, the second forfeits and the present
    side wins."""
    with start_window(1.5):
        svc, post = turn_service(["A", "B", "C"], fmt="multi")
    for s in ("B", "C"):
        post["start"](s, {})
    svc.collect()
    until_retired = time.time()
    while "A" not in svc.retired and time.time() - until_retired < 10:
        time.sleep(0.05)
    assert svc.retired == ["A"] and svc.phase == "play", (svc.retired, svc.phase)
    th = [threading.Thread(target=play_turn, args=(svc, post, x), daemon=True) for x in ("B", "C")]
    for t in th:
        t.start()
    fin = finish(svc)
    assert fin["retired"] == ["A"] and fin["reason"] == "match_over" and fin["valid_trial"], fin
    assert fin["ranking"][-1] == "A" and [(x["side"], x["kind"]) for x in fin["exits"]] == [("A", "no_show")]
    with start_window(1.5):
        svc, post = turn_service(["A", "B", "C"], fmt="multi")
    post["start"]("C", {})
    svc.collect()
    fin = finish(svc)
    assert fin["reason"] == "no_show" and fin["match_winner"] == "C" and fin["retired"] == ["A"], fin
    assert fin["ranking"] == ["C", "B", "A"] and fin["valid_trial"], fin


def test_no_show_n_sides_absent_side_retires_others_play():
    with start_window(1):
        svc, post = service(["A", "B", "C"], fmt="multi")

        def mover(v):
            return lambda seat, p: p["act"](seat, {"type": "move", "v": v, "entity": "e0"})
        fin = run_all(svc, post, ["A", "B"], A={"act": mover(0.2)}, B={"act": mover(0.1)})   # C never starts
    assert fin["retired"] == ["C"] and fin["reason"] == "match_over", fin
    assert fin["ranking"] == ["A", "B", "C"] and fin["valid_trial"] and fin["deterministic"], \
        {k: fin[k] for k in ("ranking", "valid_trial", "deterministic", "finalized", "scores", "replay_scores", "steps")}
    with start_window(1):
        svc, post = turn_service(["A", "B", "C"], fmt="multi")
        th = [threading.Thread(target=play_turn, args=(svc, post, s, v), daemon=True) for s, v in (("B", .9), ("C", .1))]
        for t in th:
            t.start()
        fin = finish(svc)
    assert fin["retired"] == ["A"] and fin["reason"] == "match_over", fin
    assert fin["ranking"] == ["B", "C", "A"] and fin["match_winner"] == "B", fin
    assert fin["valid_trial"] and fin["deterministic"], {k: fin[k] for k in ("finalized", "scores", "replay_scores")}
    with start_window(1):                       # two of three absent: the first retires, the second forfeits
        svc, post = turn_service(["A", "B", "C"], fmt="multi")
        post["start"]("C", {})
        fin = finish(svc)
    assert fin["reason"] == "no_show" and fin["match_winner"] == "C" and fin["retired"] == ["A"], fin
    assert fin["ranking"] == ["C", "B", "A"] and fin["valid_trial"], fin


def test_turn_duel_plays_to_the_end():
    svc, post = turn_service(["A", "B"])
    th = [threading.Thread(target=play_turn, args=(svc, post, s, v), daemon=True) for s, v in (("A", .3), ("B", .6))]
    for t in th:
        t.start()
    fin = finish(svc)
    assert fin["reason"] == "match_over" and fin["match_winner"] == "B" and fin["valid_trial"], fin
    assert fin["deterministic"], fin["errors"]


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
            "format": "solo", "play": "program"}
    rc = {"state_sha": "s", "scores": {"A": 31}, "winner": None, "commands_sha": "c", "source_sha": "x", "k": 5}
    contract = {"formats": {"solo": {"success": {"score_at_least": 30}}}}
    assert grade(base, rc, contract, lambda d: {})["success"] == 1
    low = dict(base, scores={"A": 20})
    assert grade(low, dict(rc, scores={"A": 20}), contract, lambda d: {})["success"] == 0
    opp = dict(base, solo=False, match_winner="opponent")                            # single vs a scripted opponent
    assert grade(opp, dict(rc, winner="opponent"), contract, lambda d: {})["success"] == 0
    opp = dict(base, solo=False, match_winner="A")
    assert grade(opp, dict(rc, winner="A"), contract, lambda d: {})["success"] == 1


def _calls(pattern, gap=5.0, dur=4.0, wait_after_fail=0.5):
    """think_calls records: 'o' a completed call, 'x' a failed one (stream closed), 'r' a completed call after one
    in-proxy 429 retry (wait 2 s). A failed call is followed by its retry after `wait_after_fail` s."""
    t, out = 1000.0, []
    for i, c in enumerate(pattern):
        rec = dict(seq=i + 1, t0=t, t1=t + dur, model_call=True, status=200, completed=c != "x", stream_error=c == "x")
        if c == "r":
            rec["retries"] = [{"status": 429, "at": t + 0.1, "wait_s": 2.0}]
        out.append(rec)
        t += dur + (wait_after_fail if c == "x" else gap)
    return out


def test_api_errors_recovered_only_is_valid():
    """core 0.2.33: recovered transient errors are only recorded; 6 drops (the stunt-car Big Air L3, 10-17) and 50 are
    valid."""
    from core.metering.api_errors import MAX_TRANSIENT_API_ERRORS, classify_calls
    six = classify_calls(_calls("o" * 57 + "xoxoxoo" + "xoxoxo"))
    assert (six["transient_api_errors"], six["unrecovered_api_errors"], six["api_failure"]) == (6, 0, False), six
    assert six["api_failure_reason"] is None and six["api_wait_s"] == 6 * 4.5, six
    many = classify_calls(_calls("o" * 300 + "xo" * MAX_TRANSIENT_API_ERRORS))      # at the cap: still valid
    assert many["transient_api_errors"] == MAX_TRANSIENT_API_ERRORS and not many["api_failure"], many
    retried = classify_calls(_calls("oro"))                                        # in-proxy 429, call completed
    assert (retried["transient_api_errors"], retried["api_retries"], retried["api_failure"]) == (1, 1, False), retried
    assert retried["api_wait_s"] == 2.0, retried


def test_api_errors_unrecovered_is_invalid():
    """An error after which the seat got no answer (all retries failed) fails the trial, as before; so does a failure
    the proxy counted but did not log."""
    from core.metering.api_errors import classify_calls
    tail = classify_calls(_calls("ooxxx"))
    assert (tail["unrecovered_api_errors"], tail["api_failure"], tail["api_failure_reason"]) == (3, True, "unrecovered")
    one = classify_calls(_calls("oxo"), usage={"failed_model_calls": 2})
    assert (one["transient_api_errors"], one["unrecovered_api_errors"], one["api_failure"]) == (1, 1, True), one


def test_api_errors_sanity_cap_is_technical_failure():
    """Above the sanity cap recovered errors fail the trial: more than MAX_TRANSIENT_API_ERRORS, or more than
    MAX_API_WAIT_FRACTION of the session (and at least MIN_API_WAIT_S) lost to errors."""
    from core.metering.api_errors import MAX_API_WAIT_FRACTION, MAX_TRANSIENT_API_ERRORS, MIN_API_WAIT_S, classify_calls
    over = classify_calls(_calls("o" * 300 + "xo" * (MAX_TRANSIENT_API_ERRORS + 1)))
    assert over["api_failure"] and over["api_failure_reason"] == "transient_cap" and over["unrecovered_api_errors"] == 0
    # 5 failed calls, each 4 s plus a 20 s back-off before its retry: 120 s lost of ~300 s (40%)
    slow = classify_calls(_calls("oxoxoxoxoxo", wait_after_fail=20.0))
    assert slow["api_wait_s"] == 120.0 and slow["api_wait_s"] > MAX_API_WAIT_FRACTION * slow["api_session_s"], slow
    assert slow["api_failure"] and slow["api_failure_reason"] == "wait_cap", slow
    # the same share in a short session stays valid below the floor (one 20 s reconnect in ~60 s)
    short = classify_calls(_calls("oxoo", wait_after_fail=20.0))
    assert short["api_wait_s"] < MIN_API_WAIT_S and short["api_wait_s"] > MAX_API_WAIT_FRACTION * short["api_session_s"]
    assert not short["api_failure"], short


def test_api_errors_reach_the_grade():
    """The service's validity fields from a seat's think_calls file, through grade(): recovered errors keep the trial
    valid and are reported (<seat>_transient_api_errors, _api_retries, _api_wait_s); an unrecovered one voids it."""
    from core.metering.api_errors import seat_api_errors
    tmp = Path(tempfile.mkdtemp())
    try:
        base = {"cfg": {"seats": ["A"]}, "sides": {"A": "A"}, "deterministic": True, "state_sha": "s",
                "scores": {"A": 31}, "match_winner": None, "commands_sha": "c", "source_sha": "x", "steps": 5,
                "reason": "match_over", "valid_trial": True, "finalized": True, "errors": [], "meter_error": {},
                "solo": True, "player_modes": {"A": "model"}, "format": "solo", "play": "program"}
        rc = {"state_sha": "s", "scores": {"A": 31}, "winner": None, "commands_sha": "c", "source_sha": "x", "k": 5}
        contract = {"formats": {"solo": {"success": {"score_at_least": 30}}}}
        for name, pattern, valid in (("ok", "oxoxoroxoxoxoo", True), ("bad", "ooxoxx", False)):
            usage = tmp / name / "think_usage_A.json"
            usage.parent.mkdir()
            (tmp / name / "think_calls_A.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _calls(pattern)))
            a = seat_api_errors(str(usage), {})
            d = dict(base, proxy_error={"A": a["api_failure"]}, transient_api_errors={"A": a["transient_api_errors"]},
                     unrecovered_api_errors={"A": a["unrecovered_api_errors"]}, api_retries={"A": a["api_retries"]},
                     api_wait_s={"A": a["api_wait_s"]})
            out = grade(d, rc, contract, lambda d: {})
            assert out["valid_trial"] == int(valid) and out["technical_failure"] == int(not valid), (name, a, out)
            if valid:
                assert (out["A_transient_api_errors"], out["A_api_retries"]) == (6, 1), out
                assert out["A_api_wait_s"] == 5 * 4.5 + 2.0 and out["success"] == 1, out
        old = dict(base, proxy_error={"A": False}, transient_api_errors={"A": 0}, unrecovered_api_errors={"A": 0})
        assert grade(old, rc, contract, lambda d: {})["A_api_wait_s"] == 0.0     # a final.json of core < 0.2.33
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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


def test_launch_seat_env_holds_no_other_seats_variables():
    """After the mapping a proxy has no RO_SEAT_* and no other seat's per-seat variable; a seat on route chatgpt keeps
    only the credentials given to it alone (no task-wide key)."""
    from core.launch import seat_env
    env = {"SUB_TOKEN": "", "TASK_KEY": "task-key", "THINK_OPENAI_ROUTE": "azure", "SUB_TOKEN_A": "raw-a",
           "PLAYER_MODE_A": "model", "PLAYER_MODE_B": "model", "RO_SEAT_SELECT_A": "", "RO_SEAT_SELECT_B": ""}
    for s, tok, route in (("A", "secret-a", "chatgpt"), ("B", "secret-b", "chatgpt"), ("C", "", "azure")):
        env.update({f"RO_SEAT_ENV_SUB_TOKEN_{s}": tok, f"RO_SEAT_ENV_TASK_KEY_{s}": "",
                    f"RO_SEAT_ENV_THINK_OPENAI_ROUTE_{s}": route, f"RO_SEAT_ENV_THINK_MODEL_{s}": f"model-{s}"})
    a, b, c = (seat_env(s, env, ["A", "B", "C"]) for s in "ABC")
    for e, own, others in ((a, "secret-a", ("secret-b",)), (b, "secret-b", ("secret-a", "raw-a")),
                           (c, None, ("secret-a", "secret-b", "raw-a"))):
        assert not [k for k in e if k.startswith(("RO_SEAT_ENV_", "RO_SEAT_SELECT_"))], sorted(e)
        assert not [k for k, v in e.items() for x in others if x in v], sorted(e.items())
        assert e.get("SUB_TOKEN") == (own if own else "")
    assert "TASK_KEY" not in a and "TASK_KEY" not in b and c["TASK_KEY"] == "task-key"   # route chatgpt: no task key
    assert (a["THINK_MODEL"], b["THINK_MODEL"], c["THINK_MODEL"]) == ("model-A", "model-B", "model-C")
    assert "PLAYER_MODE_B" not in a and "PLAYER_MODE_A" not in b and "SUB_TOKEN_A" in a


# ------------------------------------------------------------------ the spectator scene (core 0.2.4, renderer rule 6)
_ARM = ('<mujoco><worldbody><light pos="0 0 3" dir="0 0 -1"/><body name="arm" pos="0 0 .2"><joint axis="0 0 1"/>'
        '<geom name="arm_c" type="box" size=".05 .05 .2" rgba=".8 .2 .2 1"/></body></worldbody></mujoco>')
_MODEL = ('<mujoco><asset><mesh name="m" file="tetra.obj"/></asset><worldbody>'
          '<body name="arm"><geom type="mesh" mesh="m" rgba=".1 .3 .9 1" contype="0" conaffinity="0" group="2"/>'
          '</body></worldbody></mujoco>')


def test_spectator_scene_is_the_presentation_scene_and_players_keep_the_match_scene():
    from core.observe import CameraWorker
    from core.spectator import spectator_scene
    from renderers.base import Scene

    class Sport:
        def scene(self, cfg):
            return Scene(xml=_ARM)

    cfg = MatchConfig(sport="x", format="solo", seats=("A",), seed=1)
    with tempfile.TemporaryDirectory() as tmp:
        plugin = Path(tmp) / "plugin.py"
        sc, what = spectator_scene(Sport(), str(plugin), cfg)          # no presentation/: the match scene
        assert what == "match" and not sc.is_presentation
        d = Path(tmp) / "presentation"
        d.mkdir()
        (d / "arm.xml").write_text(_MODEL)
        (d / "tetra.obj").write_text("v -.1 -.1 0\nv .1 -.1 0\nv 0 .1 0\nv 0 0 .4\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n")
        (d / "presentation.toml").write_text('[presentation]\nversion = 1\n[[presentation.robot]]\n'
                                             'model = "./arm.xml"\nbodies = "arm"\nbody = "arm"\n')
        sc, what = spectator_scene(Sport(), str(plugin), cfg)
        assert what == "presentation" and sc.is_presentation and "_vis:arm:0" in sc.xml
        os.environ["RO_VIDEO_SCENE"] = "match"
        try:
            sc2, what2 = spectator_scene(Sport(), str(plugin), cfg)
        finally:
            del os.environ["RO_VIDEO_SCENE"]
        assert what2 == "match" and not sc2.is_presentation
        (d / "presentation.toml").write_text('[presentation]\nversion = 1\n[[presentation.robot]]\n'
                                             'model = "not_in_the_manifest"\nbodies = "arm"\nbody = "arm"\n')
        sc3, what3 = spectator_scene(Sport(), str(plugin), cfg)         # a broken presentation: the match scene
        assert what3.startswith("match (presentation unavailable") and not sc3.is_presentation
    try:
        CameraWorker(sc, None)
        raise AssertionError("players' images must refuse a presentation scene")
    except ValueError:
        pass



def test_camera_worker_tile_pool_is_pixel_identical():
    """RO_CAMERA_PROCS > 1 (core/observe.TilePool): a job's tiles drawn in several processes are the same images,
    to the pixel, as drawn in one (every process sets all the job's cameras: the far plane follows all of them), for
    observations and reply frames alike."""
    from core.observe import CameraWorker
    from renderers.base import CameraDef, Scene
    cams = [CameraDef(f"c{i}", pos=p, lookat=(0, 0, 0.2), width=64, height=48).to_dict()
            for i, p in enumerate([(1.2, -1.2, 0.8), (0.0, 2.0, 1.0), (40.0, 30.0, 9.0), (-1.0, 0.5, 0.4)])]
    one = CameraWorker(Scene(xml=_ARM), None)
    many = CameraWorker(Scene(xml=_ARM), None, procs=3)
    try:
        assert many.pool is not None and len(many.pool.helpers) == 2
        for q in (0.3, -1.1, 2.0):
            a, b = one.draw({"qpos": [q]}, cams, 2), many.draw({"qpos": [q]}, cams, 2)
            assert a["png"] == b["png"] and a["tiles"] == b["tiles"]
        job = {"frames": [{"state": {"qpos": [0.1]}, "cams": cams[:3], "label": "k=1"},
                          {"state": {"qpos": [0.7]}, "cams": cams[1:], "label": "k=2"}], "order": "frame", "columns": 3}
        assert one.draw_job(job)["png"] == many.draw_job(job)["png"]
    finally:
        many.close()
    assert many.pool is None


def test_png_is_lossless_with_either_deflate():
    """core/observe.png: the IDAT inflates to the image's rows (filter 0) at every level, with ISA-L's deflate when the
    sim has it and with zlib's; both decode to the same bytes."""
    import struct as st
    import zlib
    import numpy as np
    from core import observe
    rng = np.random.default_rng(3)
    img = np.concatenate([rng.integers(0, 256, (40, 64, 3)), np.tile(np.arange(64), (20, 3, 1)).transpose(0, 2, 1)])
    img = img.astype(np.uint8)
    rows = b"".join(b"\x00" + img[y].tobytes() for y in range(img.shape[0]))

    def idat(data: bytes) -> bytes:
        i, out = 8, b""
        while i < len(data):
            (n,), tag = st.unpack(">I", data[i:i + 4]), data[i + 4:i + 8]
            if tag == b"IDAT":
                out += data[i + 8:i + 8 + n]
            i += 12 + n
        return zlib.decompress(out)

    for level in (0, 1, 3, 6, 9):
        assert idat(observe.png(img, level)) == rows
    keep = observe._deflate, observe.DEFLATE_MAX
    try:
        observe._deflate, observe.DEFLATE_MAX = zlib, 9
        assert idat(observe.png(img, 1)) == rows
    finally:
        observe._deflate, observe.DEFLATE_MAX = keep


def test_players_scene_is_the_presentation_scene_only_when_declared():
    """core 0.2.9, renderer rule 6: a presentation.toml with `players` = the players' images use it (CameraWorker
    accepts it, the same kinematics checked); without, the match scene."""
    from core.observe import CameraWorker, players_scene
    from core.spectator import spectator_scene
    from renderers.base import CameraDef, Scene
    from renderers.label import frame_label

    class Sport:
        def scene(self, cfg):
            return Scene(xml=_ARM)

    cfg = MatchConfig(sport="x", format="solo", seats=("A",), seed=1)
    cam = CameraDef("c", pos=(1.2, -1.2, 0.8), lookat=(0, 0, 0.2), width=64, height=48).to_dict()
    with tempfile.TemporaryDirectory() as tmp:
        plugin = Path(tmp) / "plugin.py"
        assert not players_scene(Sport(), str(plugin), cfg).is_presentation        # no presentation/
        d = Path(tmp) / "presentation"
        d.mkdir()
        (d / "arm.xml").write_text(_MODEL)
        (d / "tetra.obj").write_text("v -.1 -.1 0\nv .1 -.1 0\nv 0 .1 0\nv 0 0 .4\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n")
        decl = '[presentation]\nversion = 2\n[[presentation.robot]]\nmodel = "./arm.xml"\nbodies = "arm"\nbody = "arm"\n'
        (d / "presentation.toml").write_text(decl)
        sc = players_scene(Sport(), str(plugin), cfg)
        assert not sc.is_presentation                                             # spectators only
        (d / "presentation.toml").write_text(decl.replace("version = 2\n", 'version = 2\nplayers = "full"\n'))
        sc = players_scene(Sport(), str(plugin), cfg)
        assert sc.is_presentation and sc.players and "_vis:arm:0" in sc.xml
        w = CameraWorker(sc, None)
        fine = w.draw({"qpos": [0.3]}, [cam])
        plain = CameraWorker(Scene(xml=_ARM), None).draw({"qpos": [0.3]}, [cam])
        assert fine["png"] != plain["png"] and fine["renderer"] == "mujoco"
        assert frame_label(w.renderer, sc) is None                                # the competition picture: no tag
        sp, what = spectator_scene(Sport(), str(plugin), cfg)
        assert what == "presentation" and sp.is_presentation
        (d / "presentation.toml").write_text(decl.replace("version = 2\n", 'version = 2\nplayers = "fine"\n'))
        try:
            players_scene(Sport(), str(plugin), cfg)
            raise AssertionError("players must be full or a level of detail")
        except ValueError as e:
            assert "players" in str(e)


# ---- core 0.2.14: hidden official seeds (core/seeds.py) and the continuous score (core/score.py) ---------------
def test_hidden_seed_commitments():
    from core import seeds
    priv = seeds.new("fixture_turn", {"duel": 3, "solo/L1": 2, "solo/L2": 2}, avoid=[1, 2, 3])
    pub = seeds.public(priv)
    flat = [e["seed"] for v in priv["cells"].values() for e in v]
    assert pub["counts"] == {"duel": 3, "solo/L1": 2, "solo/L2": 2} and len(set(flat)) == 7   # no shared seeds
    assert all(seeds.SEED_RANGE[0] <= x <= seeds.SEED_RANGE[1] for x in flat)
    assert not any(str(x) in json.dumps(pub) for x in flat)                         # the public part names no seed
    for cell, entries in priv["cells"].items():
        fmt, _, lv = cell.partition("/L")
        for i, e in enumerate(entries):
            c = seeds.commitment("fixture_turn", e["seed"], e["salt"])
            assert seeds.index("fixture_turn", fmt, int(lv) if lv else None, c, pub) == i
            assert seeds.resolve(priv, cell, i, pub) == (e["seed"], e["salt"])
    e = priv["cells"]["solo/L1"][0]
    c = seeds.commitment("fixture_turn", e["seed"], e["salt"])
    assert seeds.index("fixture_turn", "solo", 2, c, pub) is None                 # another cell (level)
    assert seeds.index("fixture_turn", "duel", None, c, pub) is None                # another cell (format)
    assert seeds.index("fixture_turn", "solo", 1, seeds.commitment("fixture_turn", e["seed"], "0" * 32), pub) is None
    assert seeds.index("fixture_turn", "solo", 1, None, pub) is None              # no proof
    assert seeds.cell_of("duel", 2, pub["cells"]) == "duel"                          # a fixed level the sim reports
    forged = dict(pub, cells=dict(pub["cells"], duel=pub["cells"]["duel"][:-1] + ["ab" * 32]))
    assert seeds.index("fixture_turn", "duel", None, "ab" * 32, forged) is None      # not the registered list
    try:
        seeds.resolve(seeds.new("fixture_turn", {"duel": 3, "solo/L1": 2, "solo/L2": 2}), "duel", 0, pub)
        raise AssertionError("a different private set resolved against the registration")
    except ValueError:
        pass
    s = seeds.scrub({"seed": 5, "x": {"rng_seed": 7, "v": [123456, "123456", 2.5]}, "step": 123456,
                     "salt": "ab" * 16}, 123456, "ab" * 16)
    assert s == {"seed": -1, "x": {"rng_seed": -1, "v": [-1, "-1", 2.5]}, "step": 123456, "salt": "-1"}, s


def hidden_turn_duel(seed, salt, index=None):
    """A turn duel of the fixture played to the end at `seed`, with the runner's salt (and the seed itself, for the
    fresh-process replay) in the sim's environment."""
    env = {"RO_SEED_SALT": salt or "", "RO_SEED": str(seed), "RO_SEED_INDEX": "" if index is None else str(index)}
    os.environ.update(env)
    try:
        for s in ("A", "B"):
            os.environ[f"PLAYER_MODE_{s}"] = "oracle"
        cfg = MatchConfig(sport="fixture_turn", format="duel", seats=("A", "B"), seed=seed, first="A",
                          action_level="low")
        svc = TurnService(SPORT_TURN, PLUGIN_TURN, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
        threading.Thread(target=svc.loop, daemon=True).start()
        post = svc.routes(True)
        th = [threading.Thread(target=play_turn, args=(svc, post, s, v), daemon=True) for s, v in (("A", .3), ("B", .6))]
        for t in th:
            t.start()
        return svc, finish(svc)
    finally:
        for k in env:
            os.environ.pop(k, None)


def test_hidden_seed_official_only_when_registered():
    """The verifier counts a match as official only when its commitment is in the registered cell (core 0.2.14)."""
    from core import seeds
    priv = seeds.new("fixture_turn", {"duel": 3, "solo": 2})
    reg = seeds.public(priv)
    e = priv["cells"]["duel"][1]
    svc, fin = hidden_turn_duel(e["seed"], e["salt"], 1)
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    assert fin["seed_proof"] == {"commitment": seeds.commitment("fixture_turn", e["seed"], e["salt"]), "index": 1}
    rc = json.loads((svc.data / "replay_check.json").read_text())
    assert rc["seed_commitment"] == fin["seed_proof"]["commitment"]
    contract = {"sport": "fixture_turn", "official": {"hidden_seeds": reg, "seeds": [e["seed"]], "first_any": True}}
    out = grade(fin, rc, contract, lambda d: {})
    assert out["official_config"] == 1 and out["hidden_seed"] == 1 and out["hidden_seed_index"] == 1, out
    assert out["seed"] == -1
    bad = dict(fin, seed_proof={"commitment": seeds.commitment("fixture_turn", e["seed"], "0" * 32)})
    out = grade(bad, dict(rc, seed_commitment=bad["seed_proof"]["commitment"]), contract, lambda d: {})
    assert out["official_config"] == 0 and out["hidden_seed"] == 0 and out["hidden_seed_index"] == -1
    out = grade(dict(fin, format="solo"), rc, contract, lambda d: {})               # another cell
    assert out["hidden_seed"] == 0
    out = grade(dict(fin, seed_proof=None), rc, contract, lambda d: {})               # a public seed is not enough
    assert out["official_config"] == 0 and out["hidden_seed"] == 0
    other = seeds.public(seeds.new("fixture_turn", {"duel": 3, "solo": 2}))         # an unregistered set
    out = grade(fin, rc, dict(contract, official=dict(contract["official"], hidden_seeds=other)), lambda d: {})
    assert out["official_config"] == 0
    out = grade(fin, dict(rc, seed_commitment="ab" * 32), contract, lambda d: {})      # the replay must agree
    assert out["deterministic"] == 0 and out["official_config"] == 1 and out["valid_trial"] == 0
    svc2, fin2 = hidden_turn_duel(7, None)                                             # no salt: an ordinary seed
    assert fin2["seed_proof"] is None and fin2["seed"] == 7
    assert grade(fin2, json.loads((svc2.data / "replay_check.json").read_text()), contract,
                 lambda d: {})["official_config"] == 0


def test_hidden_seeds_override_the_sports_official_rule():
    """Core 0.2.19: with a registered hidden seed set the sport's own official_config (a legacy public-seed rule in
    tests/sport_grade.py) cannot make a match official: only a registered hidden seed of the match's cell counts, and
    the sport's rule can only lower it."""
    from core import seeds
    priv = seeds.new("fixture_turn", {"duel": 3, "solo": 2})
    reg = seeds.public(priv)
    e = priv["cells"]["duel"][0]
    svc, fin = hidden_turn_duel(e["seed"], e["salt"], 0)
    rc = json.loads((svc.data / "replay_check.json").read_text())
    contract = {"sport": "fixture_turn", "official": {"hidden_seeds": reg, "first_any": True}}
    legacy = lambda d: {"official_config": 1}                         # noqa: E731  a sport that always says 1
    defer = lambda d: {}                                               # noqa: E731  a sport that keeps the core's
    lower = lambda d: {"official_config": 0}                           # noqa: E731  e.g. its slowdown rule fails
    assert grade(fin, rc, contract, legacy)["official_config"] == 1    # hidden seed of the cell: official
    assert grade(fin, rc, contract, defer)["official_config"] == 1
    assert grade(fin, rc, contract, lower)["official_config"] == 0     # the sport can lower it
    svc2, pub = hidden_turn_duel(7, None)                              # a public seed: never official once frozen
    rc2 = json.loads((svc2.data / "replay_check.json").read_text())
    assert pub["seed_proof"] is None
    assert grade(pub, rc2, contract, legacy)["official_config"] == 0
    out = grade(dict(fin, format="solo"), rc, contract, legacy)     # a commitment of another cell
    assert out["official_config"] == 0 and out["hidden_seed"] == 0
    assert grade(pub, rc2, {"sport": "fixture_turn", "official": {}}, legacy)["official_config"] == 1   # not frozen


def test_hidden_seed_is_never_written():
    """A hidden seed and its salt appear in no record of the match (episode, final.json, replay check, broadcast log,
    reward) nor in a reply to a player; the fresh-process replay still reproduces the match (core 0.2.14)."""
    from core import seeds
    priv = seeds.new("fixture_turn", {"duel": 2})
    e = priv["cells"]["duel"][0]
    svc, fin = hidden_turn_duel(e["seed"], e["salt"], 0)
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    assert fin["sport_fields"]["seed"] == -1 and fin["sport_fields"]["draws"] == [-1, 1]
    assert fin["cfg"]["seed"] == -1 and fin["seed"] == -1
    out = grade(fin, json.loads((svc.data / "replay_check.json").read_text()),
                {"sport": "fixture_turn", "official": {"hidden_seeds": seeds.public(priv)}}, lambda d: {})
    assert out["hidden_seed"] == 1 and out["seed"] == -1
    texts = {f.name: f.read_text() for f in svc.data.iterdir() if f.is_file() and f.suffix in (".json", ".jsonl")}
    texts["reward"] = json.dumps(out)
    os.environ.update(RO_SEED_SALT=e["salt"])
    try:
        texts["spec"] = json.dumps(svc.public(svc.spec("A")[1]))
        texts["observe"] = json.dumps(svc.public(svc.routes(True)["observe"]("A", {})[1]))
    finally:
        os.environ.pop("RO_SEED_SALT", None)
    assert "episode.jsonl" in texts and "replay_check.json" in texts and "final.json" in texts
    for name, text in texts.items():
        assert str(e["seed"]) not in text and e["salt"] not in text, name
    head = read_rows(svc.data / "episode.jsonl")[0]
    assert head["cfg"]["seed"] == -1 and head["seed_hidden"]["commitment"] == fin["seed_proof"]["commitment"]
    from core.episode import header_cfg
    try:
        header_cfg(head)                                       # an offline replay needs the seed from the host
        raise AssertionError("a hidden-seed episode replayed without its seed")
    except ValueError:
        pass
    os.environ.update(RO_SEED=str(e["seed"] + 1), RO_SEED_SALT=e["salt"])
    try:
        header_cfg(head)
        raise AssertionError("a wrong seed was accepted for a hidden-seed episode")
    except ValueError:
        pass
    finally:
        os.environ.pop("RO_SEED", None), os.environ.pop("RO_SEED_SALT", None)


def test_hidden_seed_world_is_keyed():
    """A hidden-seed match's world plays the keyed world seed (core 0.4.4, seeds.world_seed): never the six-digit seed
    (the world's public code would invert it from what a seat sees early), unknown without the salt, never written; the
    fresh-process replay rebuilds it from the seed and salt; without a salt the world plays the seed itself."""
    from core import seeds
    from core.episode import header_cfg
    assert seeds.world_seed("x", 123456) == 123456 and seeds.world_seed("x", 2, "") == 2
    w = seeds.world_seed("x", 123456, "ab" * 16)
    assert 2 ** 62 <= w < 2 ** 63 and w == seeds.world_seed("x", 123456, "ab" * 16)
    assert len({w, seeds.world_seed("x", 123457, "ab" * 16), seeds.world_seed("x", 123456, "cd" * 16),
                seeds.world_seed("y", 123456, "ab" * 16)}) == 4
    priv = seeds.new("fixture_turn", {"duel": 1})
    e = priv["cells"]["duel"][0]
    world = seeds.world_seed("fixture_turn", e["seed"], e["salt"])
    svc, fin = hidden_turn_duel(e["seed"], e["salt"], 0)
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    assert svc.cfg.seed == world and svc.m.cfg.seed == world                  # the world's own config
    assert fin["sport_fields"]["draws"] == [-1, 1]                             # the world seed scrubbed too
    assert fin["seed_proof"]["commitment"] == seeds.commitment("fixture_turn", e["seed"], e["salt"])
    texts = [f.read_text() for f in svc.data.iterdir() if f.is_file() and f.suffix in (".json", ".jsonl")]
    os.environ.update(RO_SEED_SALT=e["salt"])
    try:
        texts += [json.dumps(svc.public(svc.spec("A")[1])),
                  json.dumps(svc.public(svc.routes(True)["observe"]("A", {})[1]))]
    finally:
        os.environ.pop("RO_SEED_SALT", None)
    assert all(str(world) not in t and str(e["seed"]) not in t for t in texts)
    head = read_rows(svc.data / "episode.jsonl")[0]
    assert head["seed_hidden"]["world"] == seeds.WORLD
    os.environ.update(RO_SEED=str(e["seed"]), RO_SEED_SALT=e["salt"])
    try:
        assert header_cfg(head).seed == world
        assert header_cfg({**head, "seed_hidden": {"commitment": head["seed_hidden"]["commitment"]}}).seed == e["seed"]
    finally:
        os.environ.pop("RO_SEED", None), os.environ.pop("RO_SEED_SALT", None)
    svc, fin = hidden_turn_duel(5, None)                                       # a development seed: unchanged
    assert svc.cfg.seed == 5 and fin["sport_fields"]["draws"] == [5, 1]


def test_continuous_score_in_final_reward_and_replay():
    svc, fin = hidden_turn_duel(5, None)
    c = fin["continuous"]
    assert c["name"] == "score_share" and c["higher_is_better"] is True and c["forfeited"] == []
    assert abs(c["by_side"]["A"] - .3 / .9) < 1e-6 and abs(c["by_side"]["B"] - .6 / .9) < 1e-6, c
    rc = json.loads((svc.data / "replay_check.json").read_text())
    assert rc["continuous"] == c["by_side"]
    out = grade(fin, rc, {"sport": "fixture_turn", "score": {"forfeit": 0.0}}, lambda d: {})
    assert out["A_continuous_score"] == c["by_side"]["A"] and out["B_continuous_score"] == c["by_side"]["B"]
    assert "continuous_score" not in out                                               # two sides: per seat only
    out = grade(dict(fin, continuous=dict(c, by_side={"A": 0.9, "B": 0.1})), rc, {}, lambda d: {})
    assert out["deterministic"] == 0 and out["valid_trial"] == 0                       # the replay must agree


def test_continuous_score_forfeit_value_on_no_show():
    with start_window(1):
        svc, post = turn_service(["A", "B"])
        assert post["start"]("A", {})[0] == 200                                    # B never starts
        fin = finish(svc)
    check_no_show(svc, fin)
    assert fin["continuous"]["by_side"] == {"A": 0.5, "B": 0.0} and fin["continuous"]["forfeited"] == ["B"]
    out = graded(svc, fin)
    assert out["A_continuous_score"] == 0.5 and out["B_continuous_score"] == 0.0


def test_continuous_score_rules():
    from core import score
    decl = {"score": {"name": "x", "text": "t", "from": "share", "forfeit": 0.0}, "formats": {"d": {"seats": ["A", "B"]}}}
    m = Stub({"A": 3, "opponent": 1})
    assert score.compute(m, decl, ["A"])["by_side"] == {"A": 0.75}                     # against a scripted opponent
    assert score.compute(Stub({"A": 0, "B": 0}), decl, ["A", "B"])["by_side"] == {"A": 0.5, "B": 0.5}
    assert score.compute(m, decl, ["A"], forfeited=["A"])["by_side"] == {"A": 0.0}
    d = {"score": dict(decl["score"], **{"from": "margin", "forfeit": -10})}
    assert score.compute(Stub({"A": 1, "B": 4, "C": 2}), d, ["A", "B"])["by_side"] == {"A": -3.0, "B": 2.0}
    d = {"score": dict(decl["score"], **{"from": "own"})}
    assert score.compute(Stub({"A": 31}), d, ["A"])["by_side"] == {"A": 31.0}
    assert score.compute(m, {}, ["A"]) is None                                         # not declared: nothing
    h = Stub({"A": 0})
    h.continuous_score = lambda: {"A": float("nan")}
    try:
        score.compute(h, {"score": dict(decl["score"], **{"from": "hook"})}, ["A"])
        raise AssertionError("a non-finite continuous score was accepted")
    except RuntimeError:
        pass
    assert score.problems(decl, False) == []
    assert score.problems({"score": {"name": "Bad name", "from": "hook", "forfeit": "x"}}, False)
    solo = {"score": dict(decl["score"]), "formats": {"s": {"seats": ["A"]}}}
    assert any("opponent" in p for p in score.problems(solo, False))


# ------------------------------------------------------------------ core 0.2.15: a layer's tick
def test_layer_tick_is_applied_logged_and_replayed():
    """An action layer's tick(seat, match) (the skill in the loop's step(), framework/skilleval/inloop.py) runs every control
    step before the actions: its command is applied, logged as a command row and the episode replays without the
    layer (core/local.py and core/realtime.py share the rule)."""
    from core import local
    from core.episode import read_rows, replay

    class Tick(SPORT.action_layer("low").__class__):
        def tick(self, seat, match):
            return {"type": "move", "entity": "e0", "v": 0.25 if (match.k // 10) % 2 else -0.5} \
                if match.k % 10 == 0 else None

    class WithTick:
        def __getattr__(self, k):
            return getattr(SPORT, k)

        def action_layer(self, level):
            return Tick(0)

    class Idle:
        def act(self, view):
            return None

    cfg = MatchConfig(sport="fixture", format="solo", seats=("A",), seed=1, slowdown=1.0)
    d = Path(tempfile.mkdtemp(prefix="core-test-"))
    r = local.play(WithTick(), cfg, {"A": Idle()}, data=d, render=False)
    rows = read_rows(d / "episode.jsonl")
    cmds = [x for x in rows if x["ev"] == "cmd"]
    assert len(cmds) == 9 and all(c["cmd"]["entity"] == "e0" for c in cmds), cmds[:3]
    assert r["scores"]["A"] != 0
    rep = replay(SPORT, rows)
    assert rep["state_sha"] == r["digest"] and rep["scores"] == r["scores"], (rep, r)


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



def test_local_play_refused_action_is_a_refusal():
    """core 0.2.3: a built-in player's invalid action is refused (as HTTP 400 in a real match), not a crash."""
    from core import local
    cfg = MatchConfig(sport="fixture_turn", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")

    class Flaky:
        def __init__(self):
            self.n = 0

        def act(self, view):
            self.n += 1
            return {"type": "add", "v": 5.0} if self.n == 1 else {"type": "add", "v": 0.5}   # first: out of range

    r = local.play(SPORT_TURN, cfg, {"A": Flaky(), "B": Flaky()}, render=False, plugin=PLUGIN_TURN)
    assert r["winner"] in ("A", "B"), r     # the match was played out despite the refused first actions



def test_team_channel_switch_off():
    """core 0.2.5: RO_TEAM_CHANNEL=off switches a declared team channel off (403), on by default."""
    from core.channel import TeamChannel
    cfg = MatchConfig(sport="fixture", format="team", seats=("A1", "A2", "B1", "B2"), seed=1,
                      sides={"A1": "A", "A2": "A", "B1": "B", "B2": "B"})
    conf = {"max_bytes": 64, "min_interval_s": 0.0, "max_messages": 5}
    os.environ.pop("RO_TEAM_CHANNEL", None)
    assert TeamChannel(cfg, conf).say("A1", "go left", 0, 0.01)[0] == 200
    os.environ["RO_TEAM_CHANNEL"] = "off"
    try:
        code, body = TeamChannel(cfg, conf).say("A1", "go left", 0, 0.01)
        assert code == 403 and "off" in body["error"], (code, body)
    finally:
        os.environ.pop("RO_TEAM_CHANNEL", None)
    assert TeamChannel(cfg, None).say("A1", "x", 0, 0.01)[0] == 404      # not declared: no channel at all



# ------------------------------------------------------------ a session that ends mid-match (core 0.2.6, core rule 6)
def test_solo_quit_realtime_single_mid_match_plays_on():
    """Core 0.4.0: a single side's session ending mid-match is only an event: the seat
    stays in the match, the world runs on (its reviews time out and play resumes) to the end by the rules; a valid
    match, never "abandoned"."""
    for when in ("running", "review"):
        svc, post = service(["A"], fmt="solo")
        threading.Thread(target=post["start"], args=("A", {}), daemon=True).start()   # never reviews
        t = time.time()
        while svc.phase != when and time.time() - t < 10:
            time.sleep(0.005)
        assert svc.phase == when, svc.phase
        svc.collect()                                                              # the session ends mid-match
        fin = finish(svc)
        assert fin["reason"] == "match_over" and fin["forfeiting"] is None and fin["valid_trial"], fin
        assert fin["steps"] == 90 and fin["harness_exits"]["A"] and fin["review_missing"], fin
        assert graded(svc, fin)["abandoned"] == 0


def test_solo_quit_turn_single_on_and_off_turn_plays_on():
    """Turn-based: the session end is only an event; a seat that stops playing loses on its own chess clock."""
    for case in ("on_turn", "awaiting_review"):
        old = os.environ.get("CLOCK_S")
        os.environ["CLOCK_S"] = "1"
        try:
            svc, post = turn_service(["A"], fmt="solo")
        finally:
            os.environ["CLOCK_S"] = old if old is not None else "3600"
        post["start"]("A", {})
        if case != "on_turn":
            assert post["act"]("A", {"v": 0.5})[0] == 200                         # one move, review pending
        svc.collect()
        time.sleep(0.2)
        assert svc.phase == "play"
        fin = finish(svc)
        assert fin["reason"] == "clock" and fin["forfeiting"] == "A" and fin["valid_trial"], fin
        assert fin["harness_exits"]["A"] == [0 if case == "on_turn" else 1], fin["harness_exits"]


def test_solo_quit_realtime_duel_plays_on():
    """Two sides: the sessions' end before the end of the match is only an event: the match runs to its end. A side
    that stops reviewing never loses for it (core 0.4.0): its reviews are recorded missing."""
    svc, post = service(["A", "B"], fmt="duel")
    for s in ("A", "B"):
        threading.Thread(target=post["start"], args=(s, {}), daemon=True).start()
    t = time.time()
    while svc.phase != "running" and time.time() - t < 10:
        time.sleep(0.005)
    svc.collect()
    fin = finish(svc)
    assert fin["reason"] == "match_over" and fin["forfeiting"] is None and fin["valid_trial"], fin
    assert graded(svc, fin)["abandoned"] == 0 and sorted(fin["harness_exits"]) == ["A", "B"]
    svc, post = service(["A", "B"], fmt="duel")
    threading.Thread(target=play, args=(svc, post, "A"), daemon=True).start()
    threading.Thread(target=post["start"], args=("B", {}), daemon=True).start()   # B starts, then never reviews
    fin = finish(svc)
    assert fin["reason"] == "match_over" and fin["forfeiting"] is None and fin["valid_trial"], fin
    assert {x["seat"] for x in fin["review_missing"]} == {"B"} and fin["deterministic"], fin["errors"]


PLUGIN_IMG = str(Path(__file__).resolve().parent / "fixture_images" / "plugin.py")
_TINY = ('<mujoco><visual><headlight ambient=".5 .5 .5"/></visual><worldbody><geom type="plane" size="5 5 .1" '
         'rgba=".3 .5 .3 1"/><body mocap="true" pos="0 0 .2"><geom type="box" size=".1 .1 .1" rgba="1 0 0 1"/>'
         '</body></worldbody></mujoco>')
_CAM = {"name": "top", "pos": [0, 0, 3], "lookat": [0, 0, 0], "up": [1, 0, 0], "fovy_deg": 60, "width": 64,
        "height": 48}


def _img_service():
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    sport = load_plugin(PLUGIN_IMG)
    cfg = MatchConfig(sport="fixture_images", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    svc = TurnService(sport, PLUGIN_IMG, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    threading.Thread(target=svc.loop, daemon=True).start()
    post = svc.routes(True)
    post["start"]("A", {})
    post["start"]("B", {})
    return svc, post


def test_reply_images_turn_attached_replayable_and_review_state():
    """core 0.2.8: Match.reply_views -> the act reply carries the result's images (observe's format, frames with
    labels), drawn off the lock by the task renderer; a replay draws the same PNG; the sport sees whose review is due
    (the other seat gets no images while the actor reviews, although the sport's to_move() already names it)."""
    import base64
    import struct
    from core.episode import read_rows, reply_image
    svc, post = _img_service()
    assert post["observe"]("A", {})[1]["observation"].get("image_png_b64")      # on turn: the camera image
    code, out = post["act"]("A", {"v": 0.7})
    assert code == 200, out
    ob = out["observation"]
    raw = base64.b64decode(ob["image_png_b64"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", raw[16:24]) == (160, 60)
    assert [(t["camera"], t["frame"], t["label"]) for t in ob["tiles"]] == [("top", 0, "before"), ("top", 1, "after")]
    assert ob["of"] and ob["note"] and "render_wall_s" in ob
    assert svc.m.awaiting_review == "A" and out["state"]["awaiting_review"] and svc.m.to_move() == "B"
    assert "image_png_b64" not in post["observe"]("B", {})[1]["observation"]     # the review-window leak is closed
    rows = read_rows(svc.data / "episode.jsonl")
    assert [(r["seat"], r["tiles"]) for r in rows if r["ev"] == "reply_images"] == [("A", 2)]   # information row
    img = reply_image(PLUGIN_IMG, rows, 1)
    assert img["png"] == raw and img["tiles"] == ob["tiles"]          # a pure function of the recorded match
    post["ready"]("A", {"why": "w", "plan": "p"})
    assert svc.m.awaiting_review is None
    assert post["observe"]("B", {})[1]["observation"].get("image_png_b64")      # B's turn now
    assert svc.camera is not None and not svc.camera.renderer.scene.is_presentation   # the match scene only
    svc.collect()
    finish(svc)


def test_reply_images_off_the_lock_and_off_the_clock():
    """Drawing the reply image neither blocks the other seat nor runs the actor's chess clock."""
    svc, post = _img_service()
    orig = svc.draw

    def slow(seat, job):
        time.sleep(1.5)
        return orig(seat, job)
    svc.draw = slow
    res = {}
    th = threading.Thread(target=lambda: res.update(r=post["act"]("A", {"v": 0.5})), daemon=True)
    t0 = time.time()
    th.start()
    time.sleep(0.5)
    t = time.time()
    code, st = svc.routes(False)["status"]("B", {})
    assert code == 200 and time.time() - t < 0.3, "the other seat was blocked by the drawing"
    assert svc.seats["A"].frozen == 1
    th.join()
    assert time.time() - t0 >= 1.5 and res["r"][0] == 200 and res["r"][1]["observation"].get("image_png_b64")
    used = svc.seats["A"].clock_used()
    assert used < 0.5, f"the drawing ran the actor's clock: {used:.2f} s"
    svc.collect()
    finish(svc)


def test_reply_images_realtime():
    """Realtime: an act that takes effect at once carries its result's images (frames, camera order, labels), drawn
    after the act's timing was taken; the match stays deterministic."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    from renderers.base import Scene
    World = type(SPORT.build(MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1)))

    class ImgWorld(World):
        def cameras(self, seat, query=None):
            return [_CAM]

        def render_state(self):
            return {"qpos": [], "mocap_pos": [[self.pos["A.e0"] * 0.01, 0.0, 0.2]], "mocap_quat": [[1, 0, 0, 0]]}

        def reply_views(self, seat, cmd, info):
            later = {"qpos": [], "mocap_pos": [[0.5, 0.0, 0.2]], "mocap_quat": [[1, 0, 0, 0]]}
            return {"frames": [{"cameras": [_CAM, dict(_CAM, name="top2")], "label": "now"},
                               {"cameras": [_CAM, dict(_CAM, name="top2")], "state": later, "label": "later"}],
                    "order": "camera", "columns": 2, "note": "two frames"}

    class ImgSport(type(SPORT)):
        def build(self, cfg):
            return ImgWorld(cfg)

        def scene(self, cfg):
            return Scene(xml=_TINY)

    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0)
    svc = RealtimeService(ImgSport(), PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    threading.Thread(target=svc.loop, daemon=True).start()
    post = svc.routes(True)
    for s in ("A", "B"):
        threading.Thread(target=post["start"], args=(s, {}), daemon=True).start()
    while svc.phase != "running":
        time.sleep(0.01)
    code, out = post["act"]("A", {"type": "move", "v": 0.5, "entity": "e0"})
    assert code == 200, out
    ob = out["observation"]
    assert [(t["camera"], t["frame"], t["label"]) for t in ob["tiles"]] == [
        ("top", 0, "now"), ("top", 1, "later"), ("top2", 0, "now"), ("top2", 1, "later")], ob["tiles"]
    assert ob["note"] == "two frames" and ob["image_png_b64"] and "wall_s_after_request" in out["took_effect"]
    fin = run_all(svc, post, ["A", "B"])
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]


# ------------------------------------------------------------------ core 0.2.11: malformed requests never void a match
HOSTILE_RAW = [b'{"type": "add", "v": 1' + b"0" * 400 + b"}", b'{"type": "add", "v": NaN}',
               b'{"type": "add", "v": Infinity}', b'{"type": "add", "v": 1e400}', b'{"type": []}', b'{"type": {}}',
               b'{"type": null}', b'{"type": "add", "v": [1, [2, [3]]]}', b'{"type": "add", "v": {"a": 1}}',
               b"[" * 5000 + b"]" * 5000, b'{"type": "' + b"x" * 20000 + b'"}', b"not json", b"\xff\xfe",
               b'{"type": "add", "v": "0.5"}', b"[1, 2]", b'"x"', b'{"type": "add", "v": 0.5, "x": ' +
               b"[" * 50 + b"]" * 50 + b"}"]


def _http(svc, seats):
    from core.http import make_server
    srv = make_server(svc, seats, {}, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def _post(port, path, raw, timeout=10):
    time.sleep(0.06)                          # under the 20 requests per second and seat (core/http.py)
    import urllib.error
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=raw, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_turn_malformed_actions_are_refusals_over_http():
    """core 0.2.11 (anti-cheat G3): a hostile act body (huge integer, NaN / inf, an unhashable type, nested junk,
    oversize strings, broken JSON) is the player's own 400; the match goes on and stays a valid trial."""
    svc, post = turn_service(["A", "B"])
    srv, port = _http(svc, ("A", "B"))
    try:
        for s in ("A", "B"):
            assert post["start"](s, {})[0] == 200
        assert svc.on_turn == "A"
        for raw in HOSTILE_RAW:
            code, out = _post(port, "/A/act", raw)
            assert 400 <= code < 500, (raw[:40], code, out)
            assert "detail" not in out and "Error" not in json.dumps(out), out
        for raw in (b'{"timeout_s": 1' + b"0" * 400 + b"}", b'{"timeout_s": [1]}', b'{"query": {"a": 1e999}}'):
            code, out = _post(port, "/A/wait", raw)
            assert 400 <= code < 500, (raw[:40], code, out)
        code, out = _post(port, "/A/observe", b'{"query": {"a": [1' + b"0" * 400 + b"]}}")
        assert code == 400, (code, out)
        assert svc.phase == "play" and not svc.errors, (svc.phase, svc.errors)
        assert svc.seats["A"].stats["refused_invalid"] >= 6, svc.seats["A"].stats
    finally:
        srv.shutdown()
        srv.server_close()
    th = [threading.Thread(target=play_turn, args=(svc, post, s, v), daemon=True) for s, v in (("A", .3), ("B", .6))]
    for t in th:
        t.start()
    fin = finish(svc)
    assert fin["reason"] == "match_over" and fin["valid_trial"] and fin["deterministic"], fin
    rows = read_rows(svc.data / "episode.jsonl")
    assert any(r["ev"] == "refused_invalid" for r in rows)


def test_parse_exceptions_are_refusals_and_world_errors_stay_failures():
    """An exception of the action layer's parse never shows its text to the player and never ends the match: a
    bad-input error is the player's refusal (400), any other exception a fault of the plugin (core 0.4.0, eo-world/1:
    500, recorded in final.json `faults`, class plugin); an exception of the world after the action was accepted is
    still a technical failure, and the 500 reply carries no detail."""
    from core.sport import parse_action
    svc, post = turn_service(["A", "B"])
    inner = svc.layer

    class Crashy:
        level, worker, delay_steps = "low", None, 0

        def schema(self, m, seat):
            return inner.schema(m, seat)

        def parse(self, seat, body, m, ctx):
            if body.get("v") == 0.25:
                raise ZeroDivisionError("secret internal detail")
            return inner.parse(seat, body, m, ctx)

        def __getattr__(self, k):
            return getattr(inner, k)

    svc.layer = Crashy()
    try:
        parse_action(svc.layer, "A", {"type": "add", "v": 0.25}, svc.m, {})
        raise AssertionError("not refused")
    except Refused as exc:
        assert "secret" not in str(exc) and "ZeroDivisionError" in exc.cause and exc.code == 500
    srv, port = _http(svc, ("A", "B"))
    try:
        for s in ("A", "B"):
            post["start"](s, {})
        code, out = _post(port, "/A/act", b'{"type": "add", "v": 0.25}')
        assert code == 500 and "secret" not in json.dumps(out) and "fault of the task" in out["error"], (code, out)
        assert svc.phase == "play" and not svc.errors
        assert [f["code"] for f in svc.faults] == ["plugin_exception"] and svc.faults[0]["class"] == "plugin"
        world_apply = svc.m.apply

        def boom(seat, cmd):
            raise RuntimeError("secret world detail")
        svc.m.apply = boom
        code, out = _post(port, "/A/act", b'{"type": "add", "v": 0.5}')
        assert code == 500 and out.get("error") == "technical failure" and "detail" not in out, (code, out)
        assert "secret" not in json.dumps(out)
        svc.m.apply = world_apply
        assert svc.reason == "technical_error" and svc.errors
    finally:
        srv.shutdown()
        srv.server_close()


def test_realtime_malformed_actions_are_refusals_over_http():
    """The realtime protocol: hostile act / wait / observe / ready / say bodies are 400s, the world runs on."""
    svc, post = service(["A", "B"], fmt="duel")
    srv, port = _http(svc, ("A", "B"))
    try:
        for s in ("A", "B"):                  # both seats start and review as usual; A also sends hostile bodies
            threading.Thread(target=play, args=(svc, post, s), daemon=True).start()
        t = time.time()
        while svc.phase != "running" and time.time() - t < 10:
            time.sleep(0.01)
        assert svc.phase == "running"
        for raw in [*HOSTILE_RAW, b'{"type": "move", "v": 0.5, "entity": "' + b"e" * 9000 + b'"}']:
            code, out = _post(port, "/A/act", raw)
            assert 400 <= code < 500, (raw[:40], code, out)
            assert "detail" not in out, out
        for ep, raw in (("wait", b'{"dt": 1' + b"0" * 400 + b"}"), ("wait", b'{"dt": [1]}'),
                        ("observe", b'{"query": {"q": 1e999}}'), ("observe", b'{"query": [1]}'),
                        ("say", b'{"text": ["x"]}'), ("ready", b'{"why": 1' + b"0" * 400 + b"}")):
            code, out = _post(port, f"/A/{ep}", raw)
            assert 400 <= code < 500, (ep, raw[:40], code, out)
        assert svc.reason != "technical_error" and not svc.errors, (svc.reason, svc.errors)
        assert svc.seats["A"].stats["refused_invalid"] >= 6 and svc.seats["A"].stats["refused"] >= 6
    finally:
        srv.shutdown()
        srv.server_close()
    fin = finish(svc)
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]


def test_check_body_and_check_action_limits():
    from core.sport import check_action, check_body
    for bad in (10 ** 400, 2 ** 70, float("nan"), float("inf"), 1e300, "x" * 9000, [0] * 5000,
                json.loads("[" * 20 + "]" * 20), {"k" * 9000: 1}):
        try:
            check_body({"v": bad})
            raise AssertionError(f"accepted {str(bad)[:20]}")
        except Refused:
            pass
    check_body({"type": "x", "q": [[0.1] * 8] * 600, "s": "ok", "n": None, "b": True, "i": -3})
    schema = {"go": {"v": {"type": "vector", "len": 3}, "r": {"type": "vector", "len": "1 or 2"},
                     "rows": {"type": "rows", "len": 2, "max_rows": 3}, "o": {"type": "object", "keys": ["a"]},
                     "e": {"type": "enum", "values": ["x"]}, "b": {"type": "boolean"}, "n": {"type": "number"}}}
    check_action(schema, {"type": "go", "v": [1, 2, 3], "r": [1], "rows": [[1, 2]], "o": {"a": 1}, "e": "x",
                          "b": False, "n": 2})
    check_action(schema, {"rods": {}})                    # an implicit type stays with the layer
    for body in ({"type": []}, {"type": 3}, {"type": "x" * 65}, {"type": "go", "v": [1, 2]},
                 {"type": "go", "v": [1, 2, "3"]}, {"type": "go", "r": [1, 2, 3]}, {"type": "go", "rows": [[1]]},
                 {"type": "go", "rows": [[1, 2]] * 4}, {"type": "go", "o": {"z": 1}}, {"type": "go", "e": ["x"]},
                 {"type": "go", "b": 1}, {"type": "go", "n": "1"}, {"type": "go", "n": True}, [1]):
        try:
            check_action(schema, body)
            raise AssertionError(f"accepted {body}")
        except Refused:
            pass


# ------------------------------------------------------------------ core 0.2.13
def test_game_shortcuts_send_entity_and_enum_values_as_text():
    """The `game` shortcuts send `entity` as written and a value that is not a number (an enum value, true / false) as
    such; the core checks the body. Cores <= 0.2.12 sent robot 1 as entity "1.0" (refused) and exited with the usage
    text on an enum value."""
    from core.sport import MatchBase, SchemaLayer, parse_action
    cli = {"kick": ["kick", "entity", "power", "foot", "chip"]}
    game = {"__name__": "game"}
    exec(compile((ROOT / "core" / "game.py").read_text().replace("@@COMMANDS@@", json.dumps(cli)), "game", "exec"), game)
    sent = []
    game.update(call=lambda ep, body=None: sent.append(body) or {}, show=lambda out: None)
    game["main"](["kick", "1", "0.5", "left", "true"])
    assert sent == [{"type": "kick", "entity": "1", "power": 0.5, "foot": "left", "chip": True}], sent

    class Robots(MatchBase):
        def schema(self, seat):
            return {"kick": {"power": {"type": "number", "min": 0, "max": 1},
                             "foot": {"type": "enum", "values": ["left", "right"]}, "chip": {"type": "boolean"}}}

        def entities(self, seat):
            return ("1", "2")
    assert parse_action(SchemaLayer(), "A", sent[0], Robots(), {}) == sent[0]


def test_fairness_plays_and_counts_the_sides_of_a_team_format():
    """The fairness check plays a team format with its sides and judges it against one over the number of sides. The
    turn fixture's built-in player always adds 0.5, so the first side wins every match by the last tiebreak: +50 pp
    for the first side, 0 for seat A1 (whose side starts half the matches). Cores <= 0.2.12 played one side per seat
    (A1 won every match) and judged against 1/4: -25 pp and +75 pp."""
    from core import testkit
    rows = testkit.fairness(PLUGIN_TURN, matches=2)
    assert [r["name"] for r in rows] == ["fairness:team"], rows
    got = json.loads(rows[0]["detail"])
    assert got["N"] == 4 and got["first_side"]["advantage_pp"] == 50 and got["seat_A1"]["advantage_pp"] == 0, got
    assert not rows[0]["ok"]


def test_replay_video_appears_only_when_complete():
    """The replay video is written to replay.part.mp4 and renamed once its writer has closed: a render that stops early
    (killed at RCB_VIDEO_TIMEOUT_S) leaves no replay.mp4 for the grader to count as rendered. Cores <= 0.2.12 wrote
    replay.mp4 in place."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    from core import episode, local, spectator
    sport = load_plugin(PLUGIN_IMG)
    cfg = MatchConfig(sport="fixture_images", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")

    class Mover:
        def act(self, view):
            return {"type": "add", "v": 0.5}
    data = Path(tempfile.mkdtemp(prefix="core-test-"))
    local.play(sport, cfg, {"A": Mover(), "B": Mover()}, data=data, render=False, plugin=PLUGIN_IMG)
    replay = episode.replay

    def stopped(sport, rows, observer):                  # the render stops after its first frame
        def first(match):
            observer(match)
            raise TimeoutError
        return replay(sport, rows, observer=first)
    episode.replay = stopped
    try:
        spectator.render_video(PLUGIN_IMG, data)
        raise AssertionError("the render went on")
    except TimeoutError:
        pass
    finally:
        episode.replay = replay
    assert not (data / "replay.mp4").exists()            # core 0.5.24: frames are drawn after the replay
    info = spectator.render_video(PLUGIN_IMG, data)
    assert info["video"] and (data / "replay.mp4").stat().st_size and not (data / "replay.part.mp4").exists(), info


def test_video_live_frames_parallel_and_budget():
    """core 0.5.24 (SERIESFEED): with the video on, StateLog records the video's frames during the match and
    render_video draws them without a replay (source live, the same frames as the replay path, the record removed once
    drawn); RO_VIDEO_PROCS spawned processes draw contiguous parts joined in order. Core 0.5.25 (always the
    whole match): every frame or no video; a bounded render out of budget, before or while drawing, leaves no
    replay.mp4 (never the start of a match, never every n-th frame); the kept file is checked (frame count, first and
    last step) and its sha256 recorded; RO_VIDEO_COMPLETE=1 has no budget of its own; a check that fails keeps
    nothing."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    import hashlib
    from core import local, spectator
    from core.episode import EpisodeRows, _first, header_cfg, replay
    sport = load_plugin(PLUGIN_IMG)
    cfg = MatchConfig(sport="fixture_images", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")

    class Mover:
        def act(self, view):
            return {"type": "add", "v": 0.5}
    data = Path(tempfile.mkdtemp(prefix="core-test-"))
    local.play(sport, cfg, {"A": Mover(), "B": Mover()}, data=data, render=False, plugin=PLUGIN_IMG)
    base = spectator.render_video(PLUGIN_IMG, data, environ={})
    assert base["video"] and base["complete"] and base["source"] == "replay", base
    assert base["k_last"] == base["k_end"] and base["file_frames"] == base["frames"], base
    assert base["sha256"] == "sha256:" + hashlib.sha256((data / "replay.mp4").read_bytes()).hexdigest()
    decl = __import__("core.spec", fromlist=["load"]).load(PLUGIN_IMG)
    env = {"RCB_RENDER_VIDEO": "1", "RCB_DATA": str(data)}
    rows = EpisodeRows(data / "episode.jsonl")
    hc = header_cfg(_first(rows, lambda r: r["ev"] == "header"))

    def record():
        log = []

        def live(match, *_):                             # the match loop calls Broadcast.frame() after each step
            if not log:
                log.append(spectator.StateLog(sport, hc, match, decl, environ=env))
            log[0].frame()
        replay(sport, EpisodeRows(data / "episode.jsonl"), observer=live)
        log[0].close()
    record()
    assert (data / spectator.STATES).exists()
    info = spectator.render_video(PLUGIN_IMG, data, environ={"RO_VIDEO_PROCS": "2"})
    assert info["video"] and info["complete"] and info["source"] == "live" and info["procs"] == 2, info
    assert info["frames"] == base["frames"] and "stride" not in info and "partial" not in info, (info, base)
    assert not (data / spectator.STATES).exists()        # drawn: the record goes
    import imageio.v2 as imageio
    assert sum(1 for _ in imageio.get_reader(str(data / "replay.mp4"))) == info["frames"]
    tight = spectator.render_video(PLUGIN_IMG, data, environ={"RCB_VIDEO_TIMEOUT_S": str(spectator.MARGIN_S - 1)})
    assert not tight["video"] and "ran out of its budget" in tight["why"] and not (data / "replay.mp4").exists(), tight
    whole = spectator.render_video(PLUGIN_IMG, data, environ={"RCB_VIDEO_TIMEOUT_S": str(spectator.MARGIN_S - 1),
                                                              "RO_VIDEO_COMPLETE": "1"})
    assert whole["video"] and whole["complete"] and whole["frames"] == base["frames"], whole    # no budget of its own
    # out of time while drawing: nothing is kept (never the start of the match)
    import time as time_mod
    real, draw, late = time_mod.monotonic, spectator._draw_segment, []
    seg = spectator.SEGMENT

    def slow(job):                                       # after the first segment the clock jumps past the budget
        out = draw(job)
        late.append(1)
        return out
    spectator._draw_segment, spectator.SEGMENT = slow, 5
    time_mod.monotonic = lambda: real() + (10 ** 6 if late else 0)
    try:
        part = spectator.render_video(PLUGIN_IMG, data, environ={"RO_VIDEO_PROCS": "1"})
    finally:
        time_mod.monotonic, spectator._draw_segment, spectator.SEGMENT = real, draw, seg
    assert not part["video"] and part["frames"] == 0 and "ran out of its budget" in part["why"], part
    assert not (data / "replay.mp4").exists()
    # the check: a file that lost a frame is never kept
    count = spectator.count_frames
    spectator.count_frames = lambda p: count(p) - 1
    try:
        bad = spectator.render_video(PLUGIN_IMG, data, environ={"RO_VIDEO_COMPLETE": "1"})
    finally:
        spectator.count_frames = count
    assert not bad["video"] and not bad["complete"] and "frames of the" in bad["why"], bad
    assert not (data / "replay.mp4").exists() and not list(data.glob("*.part.mp4"))
    chk = spectator.check_video
    assert chk(data / "none.mp4", 3, [2, 4, 6], 6, 2, True)["why"].startswith("the video's frames could not be counted")
    spectator.count_frames = lambda p: 3
    try:
        assert chk(data / "x.mp4", 3, [2, 4, 6], 6, 2, True)["why"] is None
        assert "ends at step 6" in chk(data / "x.mp4", 3, [2, 4, 6], 8, 2, True)["why"]
        assert "skips 4 steps" in chk(data / "x.mp4", 3, [2, 6, 8], 8, 2, True)["why"]
        assert "starts at step 4" in chk(data / "x.mp4", 3, [4, 6, 8], 8, 2, True)["why"]
        # core 0.5.26: the match's own last step; a recording without the forced end frame stops within one interval
        assert chk(data / "x.mp4", 3, [2, 4, 6], 7, 2, True)["why"] is None
        assert "ends at step 6" in chk(data / "x.mp4", 3, [2, 4, 6], 5, 2, True)["why"]
        assert "ends at step 4" in chk(data / "x.mp4", 3, [2, 3, 4], 5, 1, False)["why"]
    finally:
        spectator.count_frames = count


def test_video_default_fps_25_and_held_frames_drawn_once():
    """core 0.5.35 (Chi 11-05): the video's (and the StateLog's) default frame rate is 25 (RO_VIDEO_FPS, else
    sport.toml [broadcast] fps, else VIDEO_FPS); [broadcast] render passes only plane_grid and cull to the video's
    renderer; a held frame (a turn's same state again) is drawn once and written as many times as it is held."""
    import numpy as np
    from core import spectator
    assert spectator.VIDEO_FPS == 25 and spectator.video_fps({}, {}) == 25.0
    assert spectator.video_fps({"broadcast": {"fps": 12}}, {}) == 12.0
    assert spectator.video_fps({"broadcast": {"fps": 12}}, {"RO_VIDEO_FPS": "10"}) == 10.0
    assert spectator.video_render_opts({"broadcast": {"render": {"plane_grid": {"floor": 0.5}, "cull": True, "msaa": 0}}}) \
        == {"plane_grid": {"floor": 0.5}, "cull": True} and spectator.video_render_opts({}) == {}

    class R:
        n = 0

        def render(self, st, cams):
            R.n += 1
            return [np.full((16, 16, 3), 40 * st["q"], np.uint8)]
    a, b = {"q": 1}, {"q": 2}
    out = Path(tempfile.mkdtemp(prefix="core-test-held-")) / "seg.mp4"
    spectator._W.clear()
    spectator._W.update(R=R(), cd=None, tag=None, fps=25)
    try:
        spectator._draw_segment((0, [a] * 25 + [b] * 25 + [dict(a)], out))
    finally:
        spectator._W.clear()
    assert R.n == 3 and spectator.count_frames(out) == 51, R.n


def test_video_render_processes_fit_the_pids_limit():
    """core 0.5.26 (TEST1104): the render processes fit the world's pids limit: llvmpipe's threads per process =
    CPUs / processes, ffmpeg found once before they start (IMAGEIO_FFMPEG_EXE), the processes capped by pids.max -
    pids.current; render_video puts this process's variables back."""
    from core import spectator
    env = spectator.render_env(4)
    ncpu = len(os.sched_getaffinity(0))
    assert env["LP_NUM_THREADS"] == str(max(1, ncpu // 4)) and os.path.isfile(env["IMAGEIO_FFMPEG_EXE"]), env
    assert spectator.render_env(10 ** 6)["LP_NUM_THREADS"] == "1"
    cg = Path(tempfile.mkdtemp(prefix="core-test-cg-"))
    (cg / "pids.max").write_text("256\n")
    (cg / "pids.current").write_text("80\n")
    real = spectator._cgroup_dirs
    spectator._cgroup_dirs = lambda: [cg]
    try:
        assert spectator._pids_procs() == (256 - 80 - spectator.PIDS_KEEP) // spectator.PROC_PIDS
        (cg / "pids.max").write_text("max\n")
        assert spectator._pids_procs() == spectator.PROCS_MAX
    finally:
        spectator._cgroup_dirs = real
    before = {k: os.environ.get(k) for k in spectator.RENDER_ENV}
    real_inner = spectator._render_video

    def inner(*a, **k):
        os.environ.update(spectator.render_env(2))
        return {"video": False}
    spectator._render_video = inner
    try:
        spectator.render_video("x", Path("/nonexistent"))
    finally:
        spectator._render_video = real_inner
    assert {k: os.environ.get(k) for k in spectator.RENDER_ENV} == before


def test_state_log_records_the_services_forced_end():
    """core 0.5.26: a realtime match the service ends between two frames (a stop, a check's end) has its last step
    recorded (Broadcast.frame(force=True) at the end), so its video runs to its own end."""
    from core import spectator

    class Ph:
        state = "running"

    class M:
        k, dt = 0, 0.01

        def phase(self):
            return Ph()

        def render_state(self):
            return {"qpos": [float(self.k)]}

    class Sp:
        protocol = "realtime"
    data = Path(tempfile.mkdtemp(prefix="core-test-"))
    m = M()
    log = spectator.StateLog(Sp(), None, m, {"broadcast": {"fps": 10}},
                             environ={"RCB_RENDER_VIDEO": "1", "RCB_DATA": str(data)})
    assert log.every == 10
    for k in range(0, 384):
        m.k = k
        log.frame()
    log.frame(force=True)                                # the service's end at step 383
    log.close()
    head, rows = spectator.read_states(data / spectator.STATES)
    ks = [k for k, kind, _ in rows if kind == "frame"]
    assert ks[-1] == 383 and ks[-2] == 380, ks[-3:]


def test_state_log_header_carries_the_scene():
    """core 0.5.28 (LIVEPROD): the StateLog header carries the spectator scene, the broadcast camera at the video's
    size and the renderer, so a render host draws the frames without the seed (scene_from_header gives back the same
    scene; assets over the inline limit come back by content from a checkout, or nothing); RCB_RENDER_VIDEO=live
    records the StateLog without a video; a scene that cannot be made only drops its key."""
    from core import spectator
    from renderers.base import Scene
    sport = load_plugin(PLUGIN_IMG)
    decl = __import__("core.spec", fromlist=["load"]).load(PLUGIN_IMG)
    cfg = MatchConfig(sport="fixture_images", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    m = sport.build(cfg)
    want, what = spectator.spectator_scene(sport, PLUGIN_IMG, cfg)
    data = Path(tempfile.mkdtemp(prefix="core-test-"))
    env = {"RCB_RENDER_VIDEO": "live", "RCB_DATA": str(data), "RO_VIDEO_SIZE": "320x240"}
    log = spectator.StateLog(sport, cfg, m, decl, environ=env, plugin=PLUGIN_IMG)
    log.frame()
    log.close()
    head, rows = spectator.read_states(data / spectator.STATES)
    assert rows and head["camera"]["name"] == "broadcast" and (head["camera"]["width"], head["camera"]["height"]) == \
        (320, 240), head.get("camera")
    assert head["renderer"] and head["scene"]["what"] == what, head
    got, got_what = spectator.scene_from_header(head)
    assert (got.xml, got.assets, got.engine, got_what) == (want.xml, dict(want.assets), want.engine, what)
    assert spectator.scene_from_header({"schema": spectator.STATES_SCHEMA}) is None
    # assets over the inline limit: digests, found by content in a checkout (else no scene)
    sc = Scene(xml="<mujoco/>", assets={"meshes/a.stl": b"solid a", "b.png": b"png"},
               match=Scene(xml="<mujoco model='m'/>", assets={"b.png": b"png"}))
    rec = spectator.scene_record(sc, "presentation", inline_max=0)
    assert "assets" not in rec and rec["asset_digests"]["meshes/a.stl"].startswith("sha256:"), rec
    root = Path(tempfile.mkdtemp(prefix="core-test-root-"))
    assert spectator.scene_from_header({"scene": rec}, root) is None          # not in the checkout: no scene
    sport_dir = root / spectator.ASSET_DIRS[1] / "x" / "mesh"     # a sport's directory of the fake checkout (not
    sport_dir.mkdir(parents=True)                                  # named as a literal: tools/ci/testmap.py)
    (sport_dir / "a.stl").write_bytes(b"solid a")
    (root / "bodies").mkdir()
    (root / "bodies" / "b.png").write_bytes(b"png")
    back, w = spectator.scene_from_header({"scene": rec}, root)
    assert (back.assets, back.match.assets, back.match.xml, w) == (sc.assets, sc.match.assets, sc.match.xml,
                                                                    "presentation")
    assert spectator.scene_record(sc, "x")["assets"] == sc.assets                # small: inline
    # off: no StateLog; a scene that cannot be made: the StateLog without the key

    class Broken(type(sport)):
        def scene(self, cfg):
            raise RuntimeError("no scene")
    data2 = Path(tempfile.mkdtemp(prefix="core-test-"))
    assert spectator.StateLog(sport, cfg, m, decl, environ={"RCB_DATA": str(data2)}, plugin=PLUGIN_IMG).f is None
    log = spectator.StateLog(Broken(), cfg, m, decl, environ={**env, "RCB_DATA": str(data2)}, plugin=PLUGIN_IMG)
    log.close()
    head2, _ = spectator.read_states(data2 / spectator.STATES)
    assert "scene" not in head2 and head2["camera"]["name"] == "broadcast", head2


def test_video_needs_a_broadcast_camera():
    """core 0.5.24 (LEAKAUDIT H2): a sport without a [broadcast] camera has no video; never a seat's own camera, which
    a persistent feed would show the other seat."""
    from core import spectator
    assert spectator.video_camera(None, None, None, {"broadcast": {"camera": {"name": "b"}}}) == {"name": "b"}

    class M:
        def cameras(self, seat, q):
            return [{"name": "seat_cam"}]
    assert spectator.video_camera(None, MatchConfig(sport="x", format="duel", seats=("A", "B"), seed=1), M(), {}) is None


def test_realtime_resume_time_is_not_game_time():
    """The world's clock restarts when Match.resume() has returned: a resume that takes 0.5 s (a sport setting up the
    next unit) no longer makes the loop run the missed control steps back to back. Cores <= 0.2.12 anchored the clock
    before resume(): the unit's first steps ran at once to catch up, the first one 0.5 s late."""
    World = type(SPORT.build(MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1)))

    class SlowResume(World):
        def resume(self):
            time.sleep(0.5)
            super().resume()

    class SlowSport(type(SPORT)):
        def build(self, cfg):
            return SlowResume(cfg)

    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0)
    svc = RealtimeService(SlowSport(), PLUGIN, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    threading.Thread(target=svc.loop, daemon=True).start()
    fin = run_all(svc, svc.routes(True), ["A", "B"])
    assert fin["valid_trial"] and fin["deterministic"], fin["errors"]
    assert fin["sim_lag"]["late_max_s"] < 0.25, fin["sim_lag"]


def test_entity_refused_from_a_seat_without_entities():
    """An act may name an entity only if the seat has entities (Match.entities); otherwise the core refuses it (400),
    in both protocols and in local play (parse_action). Cores <= 0.2.12 passed it on, and in real time every new
    entity string was a new act slot: one act in flight per (seat, entity), one pending act per (seat, entity)."""
    from core.sport import SchemaLayer, parse_action
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1)
    world = SPORT.build(cfg)

    class OneBody(type(world)):                           # the realtime fixture's world without entities
        def entities(self, seat):
            return ()
    game = SPORT_TURN.build(MatchConfig(sport="fixture_turn", format="duel", seats=("A", "B"), seed=1, first="A"))
    assert parse_action(SchemaLayer(), "A", {"type": "move", "v": 0.5, "entity": "e1"}, world, {})["entity"] == "e1"
    for layer, m, body in ((SchemaLayer(), OneBody(cfg), {"type": "move", "v": 0.5}),
                           (SPORT_TURN.action_layer("low"), game, {"v": 0.5})):
        for entity in ("x1", "x2", 7):
            try:
                parse_action(layer, "A", {**body, "entity": entity}, m, {})
                raise AssertionError(f"{type(m).__name__} accepted entity {entity!r}")
            except Refused as e:
                assert e.code == 400 and "entit" in str(e), e
        assert "entity" not in parse_action(layer, "A", body, m, {})


# ------------------------------------------------------------------ core 0.2.16: the budget of the authenticated seat
class _Held:
    """A service whose `hold` stays open until the gate opens (open requests); `ping` answers at once."""

    def __init__(self):
        self.gate, self.entered = threading.Event(), threading.Semaphore(0)

    def routes(self, post):
        return {"hold": self.hold, "ping": lambda seat, body: (200, {"seat": seat})}

    def hold(self, seat, body):
        self.entered.release()
        self.gate.wait(30)
        return 200, {"seat": seat}

    def failure(self, ep, exc):
        pass


def _call(port, path, timeout=30):
    """One POST without retries: (status, raw body); a connection refused before its request was read (closed while
    the client still wrote it, which core/client.py retries like a bare 429) is (429, b"")."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except urllib.error.URLError as e:
        if isinstance(e.reason, (BrokenPipeError, ConnectionResetError)):
            return 429, b""
        raise


def _hold(port, svc, seats, n=4):
    """n held requests per seat, each in its own thread; returns (threads, results) once all reached the service."""
    results, threads = [], []
    for s in seats:
        for _ in range(n):
            t = threading.Thread(target=lambda s=s: results.append((s, _call(port, f"/{s}/hold"))), daemon=True)
            t.start()
            threads.append(t)
    for _ in range(n * len(seats)):
        assert svc.entered.acquire(timeout=15), f"held requests refused: {results}"
    return threads, results


def test_http_budget_belongs_to_the_authenticated_seat():
    """core 0.2.16: without SEAT_HOSTS every local seat may be any seat; each seat has its own 4 open requests and
    20 per second (cores <= 0.2.15 charged every local connection to the first seat: a team format's 8 local seats
    shared 4 slots and got 429s). The 429 of a full seat is bare (core/client.py retries it), other seats go on."""
    from core.http import make_server
    seats = ("A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4")
    svc = _Held()
    srv = make_server(svc, seats, {}, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        threads, results = _hold(port, svc, ["A1"])
        assert _call(port, "/A1/ping") == (429, b""), "a seat over its own 4 open requests"
        code, raw = _call(port, "/B1/ping")
        assert code == 200 and json.loads(raw) == {"seat": "B1"}, (code, raw)
        more, results2 = _hold(port, svc, seats[1:])          # every other seat: 4 open requests each, 32 in all
        svc.gate.set()
        for t in threads + more:
            t.join(15)
        got = results + results2
        assert len(got) == 32 and all(c == 200 and json.loads(raw)["seat"] == s for s, (c, raw) in got), got
        time.sleep(1.1)                                       # a new second for every seat
        codes = [_call(port, "/A2/ping")[0] for _ in range(30)]
        assert codes[:20] == [200] * 20 and 429 in codes, codes   # A2's 20 per second ...
        code, raw = _call(port, "/A3/ping")
        assert code == 200 and json.loads(raw) == {"seat": "A3"}, (code, raw)   # ... are not A3's
    finally:
        svc.gate.set()
        srv.shutdown()
        srv.server_close()


def test_http_seat_never_spends_another_seats_budget():
    """core 0.2.16: a request for a seat its address may not be (SEAT_HOSTS) is refused (403) before it spends any
    seat's budget, and before a request is read an address holds only the budget of the seats it may be."""
    from core.http import make_server
    svc = _Held()
    srv = make_server(svc, ("A", "B"), {"B": "192.0.2.1"}, port=0)   # B's container: never this host (TEST-NET-1)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        for _ in range(8):
            time.sleep(0.06)
            assert _call(port, "/B/ping")[0] == 403, "impersonating B"
        assert srv.arrivals["B"] == [] and srv.slots["B"].acquire(False), "B's budget spent by another address"
        srv.slots["B"].release()
        code, raw = _call(port, "/A/ping")
        assert code == 200 and json.loads(raw) == {"seat": "A"}, (code, raw)
        time.sleep(1.1)
        threads, results = _hold(port, svc, ["A"])
        assert _call(port, "/A/ping") == (429, b"")           # this address may be A only: A's 4 open requests
        assert _call(port, "/B/ping") == (429, b"")           # and no more, whatever seat the path names
        svc.gate.set()
        for t in threads:
            t.join(15)
        assert [c for _, (c, _) in results] == [200] * 4, results
    finally:
        svc.gate.set()
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------------------------ core 0.2.17: the testkit's replay limit
def test_testkit_replay_timeout_from_sport_toml():
    """core 0.2.17: the fresh-process replays of the generic tests (determinism, solo_quit) take sport.toml [timing]
    replay_timeout_s when it is above 1800 s (a 600 s match replays in more than 1800 s), never less than 1800 s;
    a replay over the limit is a failed row that names the limit, not a crash of the suite."""
    import subprocess
    from core import testkit
    assert testkit.replay_timeout({}) == 1800
    assert testkit.replay_timeout({"timing": {"slowdown": 20}}) == 1800
    assert testkit.replay_timeout({"timing": {"replay_timeout_s": 600}}) == 1800      # the task's default: no tighter
    assert testkit.replay_timeout({"timing": {"replay_timeout_s": 3600}}) == 3600
    decl = {"formats": {"duel": {"seats": ["A", "B"], "first": ["A"]}}, "modes": {"action_levels": ["low"]},
            "timing": {"replay_timeout_s": 4321}}
    seen, run = [], subprocess.run

    def spy(cmd, **kw):
        seen.append(kw.get("timeout"))
        return run(cmd, **kw)
    testkit.subprocess.run = spy
    try:
        rows = testkit.t_determinism(SPORT_TURN, PLUGIN_TURN, decl)
        assert seen == [4321] and all(r["ok"] for r in rows), (seen, rows)

        def slow(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        testkit.subprocess.run = slow
        rows = testkit.t_determinism(SPORT_TURN, PLUGIN_TURN, decl)
    finally:
        testkit.subprocess.run = run
    bad = {r["name"]: r for r in rows}["determinism:fresh_process_replay"]
    assert not bad["ok"] and "4321 s" in bad["detail"] and "replay_timeout_s" in bad["detail"], rows



def test_team_channel_reads_after_a_seq_never_consume():
    """core 0.2.20: every message has a per-side seq; reads with a read mark return each message after it once per
    read mark, any number of clients; without a read mark the recent window (recent_s game seconds, at most recent_max);
    POST /team pages through the log; the limits of say are unchanged."""
    from core.channel import TeamChannel
    cfg = MatchConfig(sport="fixture", format="team", seats=("A1", "A2", "B1", "B2"), seed=1,
                      sides={"A1": "A", "A2": "A", "B1": "B", "B2": "B"})
    ch = TeamChannel(cfg, {"max_bytes": 64, "min_interval_s": 0.2, "max_messages": 4, "recent_s": 1.0,
                           "recent_max": 2})
    dt = 0.02
    assert ch.say("A1", "a", 0, dt)[1]["sent"]["seq"] == 1
    assert ch.say("A1", "b", 5, dt)[0] == 429                       # 0.2 s between two messages of one seat
    assert ch.say("A2", "c", 5, dt)[1]["sent"]["seq"] == 2          # one seq per side
    assert ch.say("B1", "z", 5, dt)[1]["sent"]["seq"] == 1          # the other side counts its own
    assert ch.say("A1", "d", 10, dt)[1]["sent"]["seq"] == 3
    assert ch.say("A1", "e", 100, dt)[1]["sent"]["seq"] == 4
    for _ in range(3):                                              # never consumed
        msgs, top = ch.messages("A2", 100, dt, since=0)
        assert [m["text"] for m in msgs] == ["a", "d", "e"] and top == 4, (msgs, top)
    assert [m["seq"] for m in ch.messages("A2", 100, dt, since=3)[0]] == [4]
    assert ch.messages("A2", 100, dt, since=4)[0] == []
    assert [m["text"] for m in ch.messages("A2", 100, dt)[0]] == ["e"]         # recent: the last 1.0 s only
    assert [m["text"] for m in ch.messages("A2", 10, dt)[0]] == ["a", "d"]     # at step 10: both within 1 s, max 2
    assert [m["text"] for m in ch.messages("B2", 100, dt, since=0)[0]] == ["z"]
    assert ch.messages("A1", 100, dt, since=0)[0][0]["text"] == "c"            # A1 sees A2's only
    code, page = ch.page("A2", 100, 1)
    assert code == 200 and [m["seq"] for m in page["messages"]] == [3, 4] and page["team_seq"] == 4
    assert not page["more"]
    ch.page_max = 1
    assert ch.page("A2", 100, 0)[1]["more"] and len(ch.page("A2", 100, 0)[1]["messages"]) == 1
    assert ch.say("A1", "f", 200, dt)[0] == 200                     # A1's 4th message
    assert ch.say("A1", "g", 300, dt)[0] == 429                     # max_messages (4 per seat) unchanged
    off = TeamChannel(cfg, None)
    assert off.messages("A1", 0, dt) == ([], 0) and off.page("A1", 0, 0)[0] == 404


def test_team_channel_turn_protocol_and_http_since():
    """core 0.2.20: the turn protocol reads the channel the same way (status / wait / observe with team_since, POST
    /team), and an HTTP GET carries the read mark as ?team_since=N (anything but a small integer is a 400)."""
    from core.http import make_server
    sides = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
    svc, post = turn_service(list(sides), sides, fmt="team")
    if not svc.channel.enabled:                                     # the turn fixture declares no channel
        svc.channel.declared = svc.channel.enabled = True
    assert post["say"]("A1", {"text": "hi"})[0] == 200
    get = svc.routes(False)
    st = get["status"]("A2", {})[1]["state"]
    assert [m["text"] for m in st["team_messages"]] == ["hi"] and st["team_seq"] == 1
    assert get["status"]("A2", {"team_since": 1})[1]["state"]["team_messages"] == []
    assert get["team"]("A2", {"since": 0})[1]["messages"][0]["from"] == "A1"
    srv = make_server(svc, tuple(sides), {}, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    import urllib.error
    import urllib.request

    def fetch(path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)
    try:
        code, out = fetch("/A2/status?team_since=0")
        assert code == 200 and out["state"]["team_messages"][0]["text"] == "hi", out
        code, out = fetch("/A2/status?team_since=1")
        assert code == 200 and out["state"]["team_messages"] == [], out
        assert fetch("/A2/status?team_since=-3")[0] == 400
        assert fetch("/A2/status?team_since=abc")[0] == 400
        code, out = fetch("/A2/team?since=0")
        assert code == 200 and out["messages"][0]["text"] == "hi", out
    finally:
        srv.shutdown()
        srv.server_close()


def test_requests_after_the_end_never_void_a_finished_match():
    """core 0.2.26: once a match is over, observe / act answer 409 with the final state and draw nothing (realtime and
    turn); after finalization the render workers are closed, so a late draw returns no images and a late request's
    failure is only logged: a player that keeps observing after the end (713 broken pipes in a four-seat match)
    never voids the finished, replayed match."""
    svc, post = service(["A", "B"], fmt="duel")
    fin = run_all(svc, post, ["A", "B"])
    assert fin["valid_trial"] and svc.finalized, fin["errors"]

    class Closed:                                  # a render worker after finalize(): every call is a broken pipe
        lock = threading.Lock()

        def call(self, job, wait=True):
            raise BrokenPipeError(32, "Broken pipe")

        def close(self):
            pass
    svc.workers["render", "A"] = Closed()
    code, out = post["observe"]("A", {})
    assert code == 409 and out["error"] == "the match is over" and out["now"]["done"], (code, out)
    assert "observation" not in out
    code, out = post["act"]("A", {"type": "move", "v": 0.5})
    assert code == 409 and out["now"]["done"], (code, out)
    assert svc.draw("A", {"state": {}, "cams": []}) is None                  # finalized: nothing drawn
    svc.failure("observe", BrokenPipeError(32, "Broken pipe"))               # what core/http.py reports
    with svc.cond:
        svc.write_final()
    fin2 = json.loads((svc.data / "final.json").read_text())
    assert fin2["valid_trial"] and not fin2["technical_failure"] and fin2["errors"] == fin["errors"], fin2
    assert fin2["winner"] == fin["winner"] and svc.phase == "over"

    tsvc, tpost = turn_service(["A", "B"])
    th = [threading.Thread(target=play_turn, args=(tsvc, tpost, s), daemon=True) for s in ("A", "B")]
    for t in th:
        t.start()
    tfin = finish(tsvc)
    assert tfin["valid_trial"], tfin["errors"]
    for ep in ("observe", "act"):
        code, out = tpost[ep]("A", {"v": 0.5} if ep == "act" else {})[:2]
        assert code == 409 and out["error"] == "the match is over" and out["state"]["done"], (ep, code, out)


_SPECTATOR_PLUGIN = """import importlib.util, os
_spec = importlib.util.spec_from_file_location("fixture_images_base", os.environ["RO_TEST_FIXTURE_IMAGES"])
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
EXTRA = '<geom name="spectators_only" type="box" pos="0.5 0.5 0.2" size="0.2 0.2 0.2" rgba="1 1 0 1"/>'


class Game(_base.Game):
    def spectator_state(self):
        with open(os.environ["RO_TEST_SPECTATOR_LOG"], "a") as f:
            f.write("x\\n")
        return self.render_state()


class Fixture(_base.Fixture):
    def build(self, cfg):
        return Game(cfg)

    def spectator_scene(self, cfg):
        from renderers.base import Scene
        if os.environ.get("RO_TEST_SPECTATOR_FAIL"):
            raise RuntimeError("no spectator scene here")
        return Scene(xml=_base.XML.replace("</worldbody>", EXTRA + "</worldbody>"))


SPORT = Fixture()
"""


def test_sport_spectator_scene_and_state_draw_the_video_only():
    """core 0.2.28: a sport's own spectator scene (Sport.spectator_scene(cfg)) with Match.spectator_state() draws the
    replay video; RO_VIDEO_SCENE=match and a failing spectator_scene fall back to the match scene; the players' scene
    (Sport.scene) is untouched and the episode replays to the same digest."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    from core import local, spectator
    from core.episode import read_rows, replay
    tmp = Path(tempfile.mkdtemp(prefix="core-test-"))
    plugin = tmp / "plugin.py"
    plugin.write_text(_SPECTATOR_PLUGIN)
    shutil.copy2(Path(PLUGIN_IMG).parent / "sport.toml", tmp / "sport.toml")
    log = tmp / "spectator.log"
    os.environ["RO_TEST_FIXTURE_IMAGES"] = PLUGIN_IMG
    os.environ["RO_TEST_SPECTATOR_LOG"] = str(log)
    try:
        sport = load_plugin(str(plugin))
        cfg = MatchConfig(sport="fixture_images", format="duel", seats=("A", "B"), seed=1, first="A",
                          action_level="low")
        sc, what = spectator.spectator_scene(sport, str(plugin), cfg)
        assert what == "spectator" and "spectators_only" in sc.xml and "spectators_only" not in sport.scene(cfg).xml
        os.environ["RO_VIDEO_SCENE"] = "match"
        try:
            sc2, what2 = spectator.spectator_scene(sport, str(plugin), cfg)
        finally:
            del os.environ["RO_VIDEO_SCENE"]
        assert what2 == "match" and "spectators_only" not in sc2.xml
        os.environ["RO_TEST_SPECTATOR_FAIL"] = "1"
        try:
            sc3, what3 = spectator.spectator_scene(sport, str(plugin), cfg)
        finally:
            del os.environ["RO_TEST_SPECTATOR_FAIL"]
        assert what3.startswith("match (spectator scene unavailable") and "spectators_only" not in sc3.xml

        class Mover:
            def act(self, view):
                return {"type": "add", "v": 0.5}
        data = tmp / "run"
        r = local.play(sport, cfg, {"A": Mover(), "B": Mover()}, data=data, render=False, plugin=str(plugin))
        assert not log.exists()                          # the match itself never asks for the spectator state
        info = spectator.render_video(str(plugin), data)
        assert info["video"] and info["scene"] == "spectator" and info["label"] is None, info
        n = len(log.read_text().splitlines())         # one spectator state per drawn frame (held 1 s: turn protocol)
        assert n > 0 and info["frames"] == n * spectator.VIDEO_FPS, (info, n)     # core 0.5.35: 25 a second
        rep = replay(sport, read_rows(data / "episode.jsonl"))
        assert rep["state_sha"] == r["digest"], (rep, r)
    finally:
        for k in ("RO_TEST_FIXTURE_IMAGES", "RO_TEST_SPECTATOR_LOG"):
            os.environ.pop(k, None)


_EVENT_PLUGIN = """import importlib.util, os
_spec = importlib.util.spec_from_file_location("fixture_images_base", os.environ["RO_TEST_FIXTURE_IMAGES"])
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


class Game(_base.Game):
    _calls = 0

    def spectator_frames(self):
        self._calls += 1
        with open(os.environ["RO_TEST_SPECTATOR_LOG"], "a") as f:
            f.write("x\\n")
        return [self.render_state()] if self._calls % 2 == 0 else []


class Fixture(_base.Fixture):
    def build(self, cfg):
        return Game(cfg)


SPORT = Fixture()
"""


def test_video_fps_from_sport_toml_and_event_frames():
    """core 0.2.29: the replay video's frame rate is sport.toml [broadcast] fps; Match.spectator_frames() adds event
    frames before a step's regular frame (counted in video.json event_frames); the match never calls it and the
    episode replays to the same digest."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    from core import local, spectator
    from core.episode import read_rows, replay
    tmp = Path(tempfile.mkdtemp(prefix="core-test-"))
    plugin = tmp / "plugin.py"
    plugin.write_text(_EVENT_PLUGIN)
    (tmp / "sport.toml").write_text((Path(PLUGIN_IMG).parent / "sport.toml").read_text()
                                    .replace("[broadcast]", "[broadcast]\nfps = 12", 1))
    log = tmp / "spectator.log"
    os.environ["RO_TEST_FIXTURE_IMAGES"] = PLUGIN_IMG
    os.environ["RO_TEST_SPECTATOR_LOG"] = str(log)
    try:
        sport = load_plugin(str(plugin))
        cfg = MatchConfig(sport="fixture_images", format="duel", seats=("A", "B"), seed=1, first="A",
                          action_level="low")

        class Mover:
            def act(self, view):
                return {"type": "add", "v": 0.5}
        data = tmp / "run"
        r = local.play(sport, cfg, {"A": Mover(), "B": Mover()}, data=data, render=False, plugin=str(plugin))
        assert not log.exists()                          # the match itself never asks for event frames
        info = spectator.render_video(str(plugin), data)
        calls = len(log.read_text().splitlines())       # one call per drawn state (turn protocol: held 1 s = 12 frames)
        ev = calls // 2
        assert info["fps"] == 12 and info["event_frames"] == ev > 0, info
        assert info["frames"] == calls * 12 + ev, (info, calls)
        rep = replay(sport, read_rows(data / "episode.jsonl"))
        assert rep["state_sha"] == r["digest"], (rep, r)
    finally:
        for k in ("RO_TEST_FIXTURE_IMAGES", "RO_TEST_SPECTATOR_LOG"):
            os.environ.pop(k, None)



def test_client_realtime_loop_uses_the_players_declared_cadence():
    """core/client.py play_realtime waits the player's every_s after each decision (default 0.05 game s)."""
    from core import client

    class FakeSeat:
        seat = "A"

        def __init__(self):
            self.waits, self.n = [], 0

        def call(self, name, body):
            if name == "wait":
                self.waits.append(body["dt"])
            if name == "observe":
                self.n += 1
                return {"now": {"done": self.n > 3, "world": "running"}}
            return {}

    class Plain:
        def act(self, view):
            return None

    class Fast(Plain):
        every_s = 0.01

    for player, want in ((Plain(), 0.05), (Fast(), 0.01)):
        seat = FakeSeat()
        client.play_realtime(seat, player)
        assert seat.waits and all(abs(w - want) < 1e-12 for w in seat.waits), (type(player).__name__, seat.waits)



def test_client_retries_a_connection_dropped_before_the_reply():
    """core 0.2.35: a connection the service closes before its reply (http.client.RemoteDisconnected, raised while
    urllib reads the reply, so not wrapped in URLError) is retried like a reset connection (a realtime oracle seat
    ended on it in a four-seat match); core 0.3.0: an act is sent again with the same request_id; say is never sent
    twice (http_status -1)."""
    import socket
    from core import client
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    port = srv.getsockname()[1]
    seen, bodies = [], []

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            with conn:
                conn.settimeout(5)
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                head, _, rest = data.partition(b"\r\n\r\n")
                n = next((int(x.split(b":")[1]) for x in head.split(b"\r\n") if x.lower().startswith(b"content-length:")),
                         0)
                while len(rest) < n:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    rest += chunk
                path = data.split(b" ")[1].decode() if data.count(b" ") >= 2 else ""
                seen.append(path)
                bodies.append((path, rest))
                if len([p for p in seen if p == path]) <= 2:
                    continue                       # read the request, close without a reply
                body = b'{"ok": true}'
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                             + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)

    threading.Thread(target=serve, daemon=True).start()
    try:
        seat = client.Seat(f"http://127.0.0.1:{port}", "A", timeout=5)
        seat.MIN_GAP_S = 0.0
        assert seat.call("wait", {"dt": 0.05}) == {"ok": True}
        assert seen.count("/A/wait") == 3, seen         # two dropped, the third answered
        # core 0.3.0: an act carries a request_id and is sent again with the same id (the service applies it once)
        assert seat.call("act", {"type": "noop"}) == {"ok": True}
        sent = [json.loads(b) for p, b in bodies if p == "/A/act"]
        assert len(sent) == 3 and len({b["request_id"] for b in sent}) == 1 and sent[0]["type"] == "noop", sent
        out = seat.call("say", {"text": "hi"})          # say may have reached the match: never sent twice
        assert out["http_status"] == -1 and "dropped" in out["error"], out
        assert seen.count("/A/say") == 1, seen
        try:
            client.Seat(f"http://127.0.0.1:{port}", "A", timeout=5).call("observe", None, tries=2)
        except http.client.RemoteDisconnected:
            pass
        else:
            raise AssertionError("a drop on the last try is raised")
    finally:
        srv.close()


def test_one_failed_meter_read_is_no_lost_meter():
    """core 0.4.6: a meter file that cannot be read for a moment (a shared file system failing one read of the file the
    proxy is replacing; 2026-10-24 void) is read again; it counts only if it stays unreadable or invalid."""
    from core.metering import think_clock as tc
    d = Path(tempfile.mkdtemp(prefix="core-meter-"))
    usage = d / "think_usage_A.json"
    good = {"epoch": "e1", "requests": 3, "model_calls_completed": 2, "act_calls_completed": 0, "in_flight": 1}
    usage.write_text(json.dumps(good))
    clock = tc.ThinkClock(usage_file=str(usage), mode="model", act_rule="program", read_retry_s=1.0)
    assert clock.decided_by_model() and clock.last_call()["program"]
    for broken in (None, '{"epoch": "e1", "requ'):                  # gone for a moment, then half written
        if broken is None:
            usage.unlink()
        else:
            usage.write_text(broken)
        threading.Timer(0.15, lambda: usage.write_text(json.dumps(good))).start()
        t0 = time.monotonic()
        assert clock.decided_by_model()
        assert 0.1 < time.monotonic() - t0 < 0.9
    usage.write_text("{")                                             # stays unparsable: still a lost meter
    t0 = time.monotonic()
    try:
        clock.check_ready()
    except tc.MeterError as e:
        assert "unparsable" in str(e) and time.monotonic() - t0 >= 0.95, e
    else:
        raise AssertionError("a meter that stays unreadable is a lost meter")
    usage.unlink()
    quick = tc.ThinkClock(usage_file=str(usage), mode="model", act_rule="program", read_retry_s=0.0)
    try:
        quick.check_ready()
    except tc.MeterError as e:
        assert "FileNotFoundError" in str(e), e
    else:
        raise AssertionError("a missing meter is a lost meter")
    usage.write_text(json.dumps(dict(good, requests=0, model_calls_completed=0)))
    try:
        quick.check_ready()
    except tc.MeterError as e:
        assert "no model request yet" in str(e), e
    else:
        raise AssertionError("a meter without a model request is not ready")
    usage.write_text(json.dumps(dict(good, epoch="e2")))              # restarts are never retried away
    try:
        clock.check_ready()
    except tc.MeterError as e:
        assert "restarted" in str(e), e
    else:
        raise AssertionError("a restarted meter is an error")
    usage.unlink()
    threading.Timer(0.15, lambda: usage.write_text(json.dumps(good))).start()
    assert tc.read_usage(str(usage), retry_s=1.0) == good and tc.read_usage(str(d / "none.json")) == {}
    # the final record's read (no retry: the lock may be held) falls back to the last valid reading of the match
    from types import SimpleNamespace
    from core.seats import validity_fields
    usage.unlink()
    seats = {"A": SimpleNamespace(meter=clock, mode="model"),
             "B": SimpleNamespace(meter=tc.ThinkClock(usage_file=str(d / "never.json"), mode="model"), mode="model")}
    v = validity_fields(seats, lambda st: True)
    assert clock.last_good["requests"] == 3 and v["meter_error"] == {"A": False, "B": True}, v
    shutil.rmtree(d, ignore_errors=True)


def _scan_channel_reads(ch, seat, k, dt, since):
    """The team channel's reads by a scan of the whole log (the rule as written before core 0.5.20's indexes)."""
    side = ch.cfg.side_of(seat)
    log = [m for m in ch.log if m["side"] == side and m["k"] <= k]
    top = log[-1]["seq"] if log else 0
    mates = [m for m in log if m["seat"] != seat]
    if since is None:
        lo = k - (ch.recent_s / dt if dt else 0)
        out = [m for m in mates if m["k"] >= lo][-ch.recent_max:]
    else:
        out = [m for m in mates if m["seq"] > since][:ch.page_max]
    page = [m for m in mates if m["seq"] > (since or 0)]
    return ([ch._row(m) for m in out], top), {"messages": [ch._row(m) for m in page[:ch.page_max]],
                                              "team_seq": top, "more": len(page) > ch.page_max}


def test_team_channel_indexed_reads_equal_the_scan():
    """core 0.5.20 (TEAMFIX): the channel's reads come from per-side and per-reader indexes; on random 3v3 traffic
    (sends refused and accepted, reads at the current and earlier steps, with and without a read mark, small pages)
    every read equals the scan of the whole log, the limits of say are unchanged, and a read costs O(log n + the
    messages returned): with 24 000 messages in the log (each of six seats sent 4000) a read takes well under 0.1 ms."""
    import random
    from core.channel import TeamChannel
    seats = ("A1", "A2", "A3", "B1", "B2", "B3")
    cfg = MatchConfig(sport="fixture", format="team", seats=seats, seed=1, sides={s: s[0] for s in seats})
    rng = random.Random(7)
    for trial in range(60):
        ch = TeamChannel(cfg, {"max_bytes": 16, "min_interval_s": rng.choice([0.0, 0.02, 0.2]),
                               "max_messages": rng.choice([1, 5, 400]), "recent_s": rng.choice([0.0, 0.5, 2.0]),
                               "recent_max": rng.choice([0, 1, 20])}, switched_off=False)
        ch.page_max = rng.choice([500, 2, 0])
        dt, k, sent = rng.choice([0.02, 0.0]), 0, 0
        for _ in range(rng.randint(20, 300)):
            k += rng.choice([0, 1, 1, 3])
            for _ in range(rng.randint(0, 6)):
                s = rng.choice(seats)
                if rng.random() < 0.4:
                    code, out = ch.say(s, rng.choice(["go", "", "x" * 20]), k, dt)
                    sent += code == 200
                    continue
                kk, since = k - rng.choice([0, 0, 2, 40]), rng.choice([None, 0, rng.randint(0, 50)])
                want, want_page = _scan_channel_reads(ch, s, kk, dt, since)
                assert ch.messages(s, kk, dt, since) == want, (trial, s, kk, since)
                assert ch.page(s, kk, since) == (200, want_page), (trial, s, kk, since)
        assert len(ch.log) == sent and sum(ch.seq.values()) == sent
    ch = TeamChannel(cfg, {"max_bytes": 512, "min_interval_s": 0.2, "max_messages": 4000}, switched_off=False)
    for i in range(4000):
        for s in seats:
            assert ch.say(s, f"{s} {i}", 10 * i, 0.02)[0] == 200
    assert ch.say("A1", "one more", 50_000, 0.02)[0] == 429                     # 4000 per seat, as before
    t = time.perf_counter()
    for i in range(600):
        s = seats[i % 6]
        ch.messages(s, 40_000, 0.02)
        ch.messages(s, 40_000, 0.02, since=7990)
    per_read = (time.perf_counter() - t) / 1200
    assert per_read < 1e-4, f"{per_read * 1e3:.3f} ms per read with 24 000 messages in the log"


def _message_heavy_3v3_lag():
    """core 0.5.20 (TEAMFIX): a 3v3 at x1 whose six seats each observe about twice a step (half with a read mark,
    half without) and send a message every 0.2 game s, with a log that already holds 24 000 messages (each seat sent
    4000, as late in a 20-minute HSL match): the world's lag p99 and max (final.json integrity)."""
    plugin = fixture_with_timing()
    d = Path(plugin).parent
    (d / "plugin.py").write_text((d / "plugin.py").read_text().replace("UNIT, UNITS, ENTITIES = 30, 3,",
                                                                       "UNIT, UNITS, ENTITIES = 400, 1,"))
    (d / "sport.toml").write_text((d / "sport.toml").read_text().replace("max_messages = 50", "max_messages = 9000")
                                  .replace("max_bytes = 40", "max_bytes = 512"))
    seats = ("A1", "A2", "A3", "B1", "B2", "B3")
    sides = {s: s[0] for s in seats}
    for s in seats:
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format="team", seats=seats, seed=1, slowdown=1.0, sides=sides)
    svc = RealtimeService(load_plugin(plugin), plugin, cfg, Path(tempfile.mkdtemp(prefix="core-test-")))
    ch = svc.channel
    ch.declared = ch.enabled = True
    for i in range(4000):                               # the log of the match so far (steps before the start)
        for s in seats:
            assert ch.say(s, f"{s} pose 1.25 -0.50 ball 0.10 0.20 t {i}", -80_000 + 20 * i, svc.m.dt)[0] == 200
    threading.Thread(target=svc.loop, daemon=True).start()
    post = svc.routes(True)
    mark = dict.fromkeys(seats, 0)

    def talker(seat, p):
        for i in range(2):
            body = {"team_since": mark[seat]} if (i + seats.index(seat)) % 2 else {}
            code, ob = p["observe"](seat, body)
            if code == 200 and ob.get("team_seq"):
                mark[seat] = ob["team_seq"]
        p["say"](seat, {"text": f"{seat} pose 1.25 -0.50 ball 0.10 0.20"})
    th = [threading.Thread(target=play, args=(svc, post, s), kwargs={"act": talker}, daemon=True) for s in seats]
    for t in th:
        t.start()
    fin = finish(svc, timeout=120)
    assert fin["valid_trial"], {k: fin.get(k) for k in ("reason", "errors")}
    assert len(ch.log) > 24_000, len(ch.log)
    return {k: fin["integrity"].get(k) for k in ("world_lag_p99_s", "world_lag_max_s")}


def test_team_channel_message_heavy_3v3_keeps_x1():
    """core 0.5.20 (TEAMFIX): a 3v3 at x1 whose six seats each observe about twice a step (half with a read mark,
    half without) and send a message every 0.2 game s, with a log that already holds 24 000 messages (each seat sent
    4000, as late in a 20-minute HSL match), keeps the world on its schedule: lag p99 < 10 ms (3-8 ms measured; 39 ms
    before core 0.5.20, when every read scanned the whole log under the world lock: 0.9 ms at 24 000 messages, and a
    3v3 at x1 fell 230 s behind). A loaded host may push one run over (17 ms seen on a busy host): a second run decides."""
    runs = []
    for _ in range(2):
        runs.append(_message_heavy_3v3_lag())
        if runs[-1]["world_lag_p99_s"] < 0.010:
            return
    raise AssertionError(runs)


def test_team_channel_frozen_world_rule_and_side_budget():
    """core 0.5.30 (TEAMHSL): with freeze_min_interval_s declared, a frozen world's messages (preparation, a review)
    follow the wall-clock rule (one per interval, freeze_max_messages per seat and freeze), outside the match's
    budget; without it one per seat per freeze (game time); side_max_messages caps a side's messages in play."""
    from core.channel import TeamChannel
    seats = ("A1", "A2", "A3")
    cfg = MatchConfig(sport="fixture", format="team_match", seats=seats, seed=1, sides={s: "A" for s in seats})
    ch = TeamChannel(cfg, {"max_bytes": 64, "min_interval_s": 0.2, "max_messages": 3, "side_max_messages": 4,
                           "freeze_min_interval_s": 1.0, "freeze_max_messages": 3}, switched_off=False)
    assert ch.say("A1", "hi", 0, 0.02, frozen="prepare", now=10.0)[0] == 200
    assert ch.say("A1", "again", 0, 0.02, frozen="prepare", now=10.5)[0] == 429          # 1 s of wall time
    assert ch.say("A1", "again", 0, 0.02, frozen="prepare", now=11.0)[0] == 200
    assert ch.say("A1", "third", 0, 0.02, frozen="prepare", now=12.0)[0] == 200
    assert ch.say("A1", "fourth", 0, 0.02, frozen="prepare", now=13.0)[0] == 429         # 3 per freeze
    assert ch.say("A2", "me", 0, 0.02, frozen="prepare", now=13.0)[1]["sent"]["frozen"]
    msgs, top = ch.messages("A3", 0, 0.02)
    assert [m["text"] for m in msgs] == ["hi", "again", "third", "me"] and top == 4
    assert ch.budget("A1") == {"seat_left": 3, "side_left": 4}                            # outside the budget
    assert ch.say("A1", "play", 1, 0.02)[0] == 200                                        # play: game-time rule
    assert ch.say("A1", "play", 5, 0.02)[0] == 429
    assert ch.say("A1", "review", 5, 0.02, frozen="review@5", now=20.0)[0] == 200         # a new freeze
    for k, s in ((20, "A2"), (40, "A3"), (60, "A2")):
        assert ch.say(s, "x", k, 0.02)[0] == 200
    assert ch.say("A3", "x", 80, 0.02)[0] == 429                                          # 4 per side in play
    assert ch.budget("A3")["side_left"] == 0
    old = TeamChannel(cfg, {"max_bytes": 64, "min_interval_s": 0.2, "max_messages": 3}, switched_off=False)
    assert old.say("A1", "one", 0, 0.02, frozen="prepare", now=1.0)[0] == 200
    assert old.say("A1", "two", 0, 0.02, frozen="prepare", now=100.0)[0] == 429           # undeclared: as before


def test_team_space_syncs_until_the_kick_off_then_each_copy_is_its_own():
    """core 0.5.30 (TEAMHSL): core/teamspace.py syncs the seats' copies of a side (create, change, delete, folders,
    symlinks copied as links and never followed, the other side never), freezes at the kick-off (copies read-only,
    manifests in team_space.json, identical), and shares nothing after it."""
    from core import teamspace
    root = Path(tempfile.mkdtemp(prefix="core-test-ts-"))
    data = root / "data"
    data.mkdir()
    secret = root / "world_secret.txt"
    secret.write_text("never copied")
    sides = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2", "B3"]}
    ts = teamspace.TeamSpace(root / "ts", sides, data=data, period_s=0.05).prepare()
    a1, a2, a3, b1 = (root / "ts" / s for s in ("A1", "A2", "A3", "B1"))
    (a1 / "ctrl").mkdir()
    (a1 / "ctrl" / "gait.py").write_text("v1")
    (a2 / "notes.md").write_text("plan")
    os.symlink(str(secret), a3 / "link")                  # a link into the world's files: copied as a link only
    ts.sync_once()
    assert (a2 / "ctrl" / "gait.py").read_text() == "v1" and (a3 / "notes.md").read_text() == "plan"
    assert os.readlink(a1 / "link") == str(secret) and not (b1 / "notes.md").exists()
    time.sleep(0.02)
    (a3 / "ctrl" / "gait.py").write_text("v2-longer")
    (a2 / "notes.md").unlink()
    ts.sync_once()
    assert (a1 / "ctrl" / "gait.py").read_text() == "v2-longer" and not (a1 / "notes.md").exists()
    import shutil as _sh
    _sh.rmtree(a1 / "ctrl")
    ts.sync_once()
    assert not (a2 / "ctrl").exists() and not (a3 / "ctrl").exists()
    (a2 / "w.bin").write_bytes(os.urandom(3000))
    ts.sync_once()
    ts.thread = threading.Thread(target=ts._loop, daemon=True)
    ts.thread.start()
    ts.freeze()
    res = ts.wait(10)
    assert res["sides"]["A"]["identical"], res
    assert json.loads((data / "team_space.json").read_text())["sides"]["A"]["seats"]["A1"]["files"] == 2
    assert not os.access(a1, os.W_OK) or os.geteuid() == 0              # read-only (root ignores the bits)
    assert not (os.stat(a1 / "w.bin").st_mode & 0o222)
    os.chmod(a1, 0o755)                                                   # after the kick-off nothing is shared
    (a1 / "late.txt").write_text("x")
    ts.sync_once()
    assert not (a2 / "late.txt").exists()
    assert secret.read_text() == "never copied"
    ts.release()                                                          # after the match: removable again
    _sh.rmtree(root)
    assert not root.exists()



def _ts_until(pred, timeout=10.0):
    t = time.time()
    while time.time() - t < timeout:
        if pred():
            return True
        time.sleep(0.01)
    raise AssertionError("timed out")


def test_team_space_shared_again_in_review_windows_only():
    """core 0.5.33: the team workspace syncs in the preparation, stops at the kick-off (read-only; a change
    made in a copy anyway stays its own while the world runs), syncs again in a review window (the copies writable,
    the newer change wins), stops at the resume (read-only again, a manifest row); a window that closes in the middle
    of a copy leaves the old file and no temporary, and the next window brings the new one; team_space.json records
    every stop and window; the other side never."""
    from core import teamspace
    root = Path(tempfile.mkdtemp(prefix="core-test-tsw-"))
    data = root / "data"
    data.mkdir()
    sides = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2"]}
    ts = teamspace.TeamSpace(root / "ts", sides, data=data, period_s=0.05).prepare()
    a1, a2, a3, b1 = (root / "ts" / s for s in ("A1", "A2", "A3", "B1"))

    def phase(d):
        return json.loads((d / teamspace.STATUS_DIR / "status.json").read_text())["phase"]

    def read_only(d):
        return not (os.stat(d).st_mode & 0o222) and all(
            not (os.lstat(os.path.join(dp, n)).st_mode & 0o222) for dp, dn, fn in os.walk(d) for n in dn + fn
            if not os.path.islink(os.path.join(dp, n)))

    # preparation: shared
    (a1 / "plan.md").write_text("prep")
    ts.sync_once()
    assert (a2 / "plan.md").read_text() == "prep" == (a3 / "plan.md").read_text() and phase(a1) == "preparation"
    assert not ts.open_window("review@0")                  # before the kick-off there is no window (the sync runs)
    # kick-off: not shared, read-only
    ts.freeze()
    ts.sync_once()
    assert phase(a1) == "play" and read_only(a1) and read_only(a2), oct(os.stat(a1).st_mode)
    if os.geteuid() != 0:                                  # root ignores the bits (the world gives them to root)
        try:
            (a1 / "during_play.txt").write_text("x")
            raise AssertionError("a copy is writable while the world runs")
        except PermissionError:
            pass
    os.chmod(a1, 0o755)                                    # a change made anyway (the world's own user can)
    (a1 / "during_play.txt").write_text("own")
    ts.sync_once()
    assert not (a2 / "during_play.txt").exists() and not (a3 / "during_play.txt").exists()
    # a review window: shared again, writable
    assert ts.open_window("review@500")
    ts.sync_once()
    assert phase(a2) == "review" and os.access(a2, os.W_OK) and os.stat(a2 / "plan.md").st_mode & 0o200
    assert (a2 / "during_play.txt").read_text() == "own"   # whatever differs from the last pass is a change
    (a2 / "gait.py").write_text("from A2")
    (a3 / "gait.py").write_text("from A3, newer")
    os.utime(a2 / "gait.py", ns=(1_000_000_000, 1_000_000_000))
    os.utime(a3 / "gait.py", ns=(2_000_000_000, 2_000_000_000))
    (a2 / "plan.md").write_text("plan B")                  # an edit of a synced file
    ts.sync_once()
    assert all((d / "gait.py").read_text() == "from A3, newer" for d in (a1, a2, a3)), "the newer change wins"
    assert (a1 / "plan.md").read_text() == "plan B" == (a3 / "plan.md").read_text() and ts.stats["conflicts"] >= 1
    assert not (b1 / "gait.py").exists() and not (b1 / "plan.md").exists()       # the other side never
    old, new = os.urandom(96 * 1024), os.urandom(96 * 1024)
    (a1 / "policy.bin").write_bytes(old)
    ts.sync_once()
    assert (a2 / "policy.bin").read_bytes() == old
    time.sleep(0.01)
    (a1 / "policy.bin").write_bytes(new)
    # the window closes (the world resumes) in the middle of copying policy.bin
    chunk, check, copy, n = teamspace.CHUNK, ts._check, ts._copy, {"copying": False, "chunks": 0}

    def copying(*a, **k):
        n["copying"] = True
        return copy(*a, **k)

    def checked():
        if n["copying"]:
            n["chunks"] += 1
            if n["chunks"] == 4:
                ts.freeze()
        check()
    teamspace.CHUNK, ts._check, ts._copy = 4096, checked, copying
    try:
        ts.sync_once()
    finally:
        teamspace.CHUNK, ts._check, ts._copy = chunk, check, copy
    assert n["chunks"] == 4 and ts.frozen.is_set()
    assert (a2 / "policy.bin").read_bytes() == old == (a3 / "policy.bin").read_bytes(), "the old file stays"
    assert not [x for d in (a2, a3) for x in os.listdir(d) if x.startswith(teamspace.TMP_PREFIX)]
    ts.sync_once()                                         # the seal of the resume
    assert phase(a1) == "play" and read_only(a1) and read_only(a2) and read_only(a3)
    doc = json.loads((data / "team_space.json").read_text())
    assert [f["why"] for f in doc["freezes"]] == ["kick_off", "resume"], doc["freezes"]
    assert doc["freezes"][1]["after"] == "review@500" and not doc["freezes"][1]["identical"]["A"]
    w = doc["windows"]
    assert len(w) == 1 and w[0]["label"] == "review@500" and w[0]["closed_at"] and w[0]["copied"] >= 5, w
    assert w[0]["open_stats"]["copied"] == doc["freezes"][0]["stats"]["copied"]      # nothing copied in play
    # the next window brings the new file; the end seals for good
    assert ts.open_window("review@900")
    ts.sync_once()
    assert (a2 / "policy.bin").read_bytes() == new == (a3 / "policy.bin").read_bytes()
    ts.end()
    assert not ts.open_window("review@901")                # after the end: never again
    ts.sync_once()
    assert ts.done() and read_only(a2) and ts.result["sides"]["A"]["identical"], ts.result
    doc = json.loads((data / "team_space.json").read_text())
    assert [f["why"] for f in doc["freezes"]] == ["kick_off", "resume", "end"] and len(doc["windows"]) == 2
    assert doc["freezes"][2]["identical"] == {"A": True, "B": True}
    ts.release()
    shutil.rmtree(root)


def test_team_space_thread_follows_the_world_and_the_service_opens_windows_in_reviews():
    """core 0.5.33: the sync thread seals every stop and reopens the copies for every window (a change of state
    within a pass abandons it), and ends after the end; the realtime service opens a window in each review and
    stops the sync at the kick-off and at every resume (final.json team_space counts them)."""
    from core import taskspec, teamspace
    root = Path(tempfile.mkdtemp(prefix="core-test-tst-"))
    ts = teamspace.TeamSpace(root / "ts", {"A": ["A1", "A2"]}, period_s=0.05).start()
    a1, a2 = root / "ts" / "A1", root / "ts" / "A2"
    (a1 / "x.txt").write_text("1")
    _ts_until(lambda: (a2 / "x.txt").exists())
    ts.freeze()
    ts.wait(5)
    assert not (os.stat(a2 / "x.txt").st_mode & 0o222) and ts.result["sides"]["A"]["identical"]
    assert ts.open_window("review@1")
    _ts_until(lambda: os.stat(a2).st_mode & 0o200 and ts.unsealed == 1)
    (a2 / "y.txt").write_text("2")
    _ts_until(lambda: (a1 / "y.txt").exists())
    ts.freeze()                                            # a resume, then at once the next window: sealed in order
    assert ts.open_window("review@2")
    _ts_until(lambda: ts.sealed == 2 and ts.unsealed == 2)
    (a1 / "z.txt").write_text("3")
    _ts_until(lambda: (a2 / "z.txt").exists())
    ts.end()
    ts.thread.join(5)
    assert not ts.thread.is_alive() and ts.done() and not (os.stat(a1 / "z.txt").st_mode & 0o222)
    whys = [f["why"] for f in ts.freezes]               # the quick resume + window: sealed once or twice
    assert whys[0] == "kick_off" and whys[-1] == "end" and set(whys[1:-1]) == {"resume"}, ts.freezes
    shutil.rmtree(root, ignore_errors=True)
    # the service: one window per review, a stop at the kick-off and at every resume
    sides = {"A1": "home", "A2": "home", "B1": "away", "B2": "away"}
    space = Path(tempfile.mkdtemp(prefix="core-test-tss-"))
    os.environ["RO_TEAM_SPACE"] = str(space)
    taskspec.reset()
    try:
        svc, post = service(list(sides), sides)
    finally:
        os.environ.pop("RO_TEAM_SPACE", None)
        taskspec.reset()
    t = svc.teamspace
    assert t is not None and sorted(t.sides) == ["away", "home"]
    (space / "A1" / "prep.txt").write_text("p")
    _ts_until(lambda: (space / "A2" / "prep.txt").exists())
    for s in sides:
        post["start"](s, {})
    _ts_until(lambda: svc.phase == "review")
    assert t.closes == 1 and t.opens == 1 and not t.frozen.is_set() and t.windows[0]["label"].startswith("review@")
    _ts_until(lambda: t.unsealed == 1)
    (space / "B2" / "review.txt").write_text("r")
    _ts_until(lambda: (space / "B1" / "review.txt").exists())
    assert not (space / "A1" / "review.txt").exists()
    for s in sides:
        post["ready"](s, {"why": "w", "plan": "p"})
    _ts_until(lambda: svc.phase == "running")
    assert t.frozen.is_set() and t.closes == 2
    _ts_until(lambda: t.sealed == 2)
    assert not (os.stat(space / "B1" / "review.txt").st_mode & 0o222)
    stop = threading.Event()
    th = [threading.Thread(target=play, args=(svc, post, s), daemon=True) for s in sides]
    for x in th:
        x.start()
    fin = finish(svc)
    stop.set()
    tsf = fin["team_space"]
    assert tsf["frozen"] and tsf["windows"] == t.opens >= 1 and tsf["stops"] >= 2, tsf
    t.wait(5)
    assert t.done()
    shutil.rmtree(space, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
