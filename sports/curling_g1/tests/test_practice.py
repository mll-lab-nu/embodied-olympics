"""curling_g1's practice world and release declarations: one test per [[exploits]] entry E22-E24 (tools/check runs
them through core/testkit.py). Run alone: python3 -m pytest sports/curling_g1/tests/test_practice.py."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from pathlib import Path

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
DECL = tomllib.loads((HERE / "sport.toml").read_text())
L2 = MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=7212, first="A", action_level="high", level=2)
DUEL = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
DRAW = {"type": "throw", "speed": 2.13, "angle": 3.1, "spin": "ccw"}

import curling as C  # noqa: E402  (the plugin's directory is on sys.path now)


def throw(m, seat, body):
    layer = SPORT.action_layer("high" if body.get("type") == "throw" else "low")
    cmd = layer.parse(seat, body, m, {"clock_left_s": {s: 3600.0 for s in m.cfg.seats}})
    return m.apply(seat, layer.lower(seat, cmd, None, m)[0])


def practice(opponent, seed=5, scene=None, first=None, match=L2, seat="A"):
    cfg = SPORT.practice_config(match, seat, opponent, seed, scene, first=first)
    m = SPORT.build(cfg)
    if scene:
        SPORT.practice_scene(m, seat, scene)
    return cfg, m


def leaked(text, stones):
    """The forms in which a stone coordinate could appear in a reply."""
    return [x for s in stones for x in (s["x"], s["y"])
            if any(f in text for f in (repr(x), f"{x:.4f}", f"{x:.3f}", f"{x:.2f}"))]


def test_exploit_practice_world_public_only():
    """E22: the practice world offers public content only (decided 10-21): opponents none and self on the practice
    seed (its own ice); never a scripted level or the BOSS (refused; neither curling_opponent.py nor boss.py is
    imported by a practice world, and both are private in the package); the Engineer tasks only (10-22): the
    platform's throw skill (skill.py, calibration.json, slide_pose.json) is private, and a low practice world plays
    without it; /set replies {ok} only and no reply or observation holds a stone coordinate."""
    import re
    from core import spec as spec_mod
    from core.observe import filter_fields
    # the declaration: none, our practice player (a non-official black box: test_practice_player) and self, no scripted
    # level for any task (the framework's release check, framework/task/practice.py, and the package's import boundary,
    # tools/gen_package.py, run on the tasks)
    dw = DECL["devworld"]
    assert dw["opponents"] == ["none", "practice_player", "self"] and dw["practice_player"]["official"] is False
    assert dw["opponents_by_format"] == {"match": ["none", "practice_player"], "duel": ["practice_player", "self"]}
    assert not [x for x in dw["opponents"] if re.match(r"^L\d+$", x) or x in ("opponent", "boss", "reference")]
    assert dw["levels"] == ["low"] and {t["action_level"] for t in DECL["tasks"]} == {"low"}   # Engineer only
    pk = DECL["package"]
    for f in ("curling_opponent.py", "boss.py", "builtin_players.py", "lowlevel/cases/hidden.jsonl", "skill.py",
              "calibration.json", "slide_pose.json"):
        assert f in pk["private_official"] and f not in pk["shared_physics"] + pk["public_practice"], f
    # config: the practice seed, no level; scripted levels, the BOSS and anything else refused
    for opp, fmt, seats, mine in (("none", "match", ("A",), ("A",)), ("self", "duel", ("A", "B"), ("A", "B")),
                                  ("practice_player", "duel", ("A", "B"), ("A",))):
        cfg = SPORT.practice_config(L2, "A", opp, 7212, None)
        assert (cfg.format, cfg.seats, cfg.seed, cfg.level) == (fmt, seats, 1_007_212, None), cfg
        assert SPORT.practice_seats(cfg, "A", opponent=opp) == mine
        m = SPORT.build(cfg)
        assert m.g.opponent is None and m.g.kd != SPORT.build(L2).g.kd
    for bad in ((1, "L1"), (1, "L2"), (1, "L3"), (1, "L4"), (1, "boss"), (1, "opponent"), (1, "reference"),
                (-1, "none"), (1_000_000, "none"), (True, "none"), (3.0, "none")):
        try:
            SPORT.practice_config(L2, "A", bad[1], bad[0], None)
            raise AssertionError(f"accepted {bad}")
        except Refused:
            pass
    assert SPORT.practice_config(DUEL, "B", "none", 3, None).seats == ("B",)   # a duel seat: a one-seat world too
    # a practice world never imports the scripted team, the BOSS or the platform's skill, and plays without the
    # skill's files, as a practice tree has them (a fresh process: this one has imported them; `import skill` fails
    # there, and the delivery is built from the seat's toolkit, delivery.seat_pose, as without slide_pose.json)
    code = ("import sys; sys.path[:0] = %r\n"
            "sys.modules['skill'] = None\n"
            "import delivery as DV\nDV._SHARED.append(DV.Delivery(pose=DV.seat_pose()))\n"
            "from core.episode import load_plugin\nfrom core.sport import MatchConfig\n"
            "S = load_plugin(%r)\n"
            "c = MatchConfig(sport='curling_g1', format='match', seats=('A',), seed=7404, action_level='low', level=4)\n"
            "for opp in ('none', 'self', 'practice_player'):\n"
            "    m = S.build(S.practice_config(c, 'A', opp, 9, None))\n"
            "    lay = S.action_layer('low')\n"
            "    s = m.to_move()\n"
            "    info = m.apply(s, lay.lower(s, lay.parse(s, %r, m, {'clock_left_s': {}}), None, m)[0])\n"
            "    assert 'fault' in info['rec']['release'] and info['rec']['release']['fault'] is None, info\n"
            "print(sorted(x for x in sys.modules if x in ('curling_opponent', 'boss', 'builtin_players', 'skill')\n"
            "             and sys.modules[x] is not None))\n"
            % ([str(HERE.parents[1]), str(HERE)], PLUGIN, {"type": "deliver", "accel": [9.1] * 14 + [3.6], "angle": 1.0, "release_s": 3.3}))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "[]", (r.stdout[-500:], r.stderr[-2000:])
    # "none": only your own stones, the other team's turns pass; first: who throws the first stone of end 1
    for first, hammer in (("you", "opponent"), ("opponent", "you")):
        _, m = practice("none", first=first)
        assert m.observe("A")["hammer"] == hammer and m.to_move() == "A"
    _, m = practice("none", first="you")
    for i in range(2):
        info = throw(m, "A", {**DRAW, "angle": 2.0 + 0.5 * i})
        assert [("pass" in r) for r in info["opp"]] == [True]
    assert all(s["team"] == 0 for s in m.g.sheet.stones)
    # "self": a duel world, both seats yours, alternating; no placements there
    _, m = practice("self", first="B")
    assert m.to_move() == "B"
    for seat in ("B", "A"):
        assert m.to_move() == seat
        throw(m, seat, DRAW)
    try:
        SPORT.practice_set(m, "A", {"stones": []})
        raise AssertionError("placed stones in a duel world")
    except Refused:
        pass
    # /set: {ok} only; refusals change nothing
    pos = [{"team": "opponent", "x": 0.1234, "y": 38.3011}, {"team": "opponent", "x": -0.6123, "y": 36.0417},
           {"team": "you", "x": 0.7071, "y": 39.1009}]
    _, m = practice("none", first="opponent")
    assert SPORT.practice_set(m, "A", {"stones": pos}) == {"ok": True}
    assert m.to_move() == "A" and m.g.k == 3 and m.observe("A")["throw_in_end"] == 4
    assert [(s["x"], s["y"]) for s in m.g.sheet.stones] == [(p["x"], p["y"]) for p in pos]
    d0 = m.state_digest()
    for body in ({"stones": [{"team": "you", "x": 0.0, "y": 30.0}]}, {"stones": [{"team": "you", "x": 2.3, "y": 38.0}]},
                 {"stones": [{"team": "you", "x": 0.0, "y": 38.0}, {"team": "opponent", "x": 0.1, "y": 38.1}]},
                 {"stones": [{"team": "you", "x": float("nan"), "y": 38.0}]}, {"stones": [], "kd": 1.0},
                 {"stones": [], "throw_in_end": 3}, {"stones": [], "throw_in_end": 11}, {"stones": "all"}):
        try:
            SPORT.practice_set(m, "A", body)
            raise AssertionError(f"accepted {body}")
        except Refused as e:
            assert e.code == 400, body
    assert m.state_digest() == d0
    # the replies and observations: the match's keys, no coordinates (also through the core's practice world)
    from core.practice import PracticeWorld
    allowed = spec_mod.whitelist(spec_mod.load(PLUGIN))
    real = SPORT.build(L2)
    layer = SPORT.action_layer("high")
    _, m = practice("none", scene={"first": "you", "stones": pos[:2]})
    texts = []
    for i in range(3):
        now, bad = filter_fields(m.observe("A"), allowed)
        assert not bad and set(now) == set(filter_fields(real.observe("A"), allowed)[0])
        body = {"type": "throw", "speed": 2.3 + 0.05 * i, "angle": 2.5 - 0.5 * i, "spin": "ccw"}
        info = throw(m, "A", body)
        reply = {k: v for k, v in layer.reply("A", body, info, m).items() if k != "your_delivery"}   # the robot's own
        texts += [json.dumps(now, default=float), json.dumps(reply, default=float)]   # sensor log: joints, not stones
        stones = list(m.g.sheet.stones) + [dict(zip(("x", "y"), p[1:])) for e in m.g.ends for p in e["stones"]]
        assert not leaked("".join(texts), stones + pos), i
    w = PracticeWorld(PLUGIN, L2, "A", "self", 5)
    s0 = w.on_turn
    out = w.step({"acts": {s0: [DRAW]}})
    assert out["results"][0].get("your_throw") and "now_by_seat" in out and w.on_turn != s0, out["results"]
    truth = w.truth_of()
    assert truth["kd"] == w.m.g.kd and set(truth["last_release"]) == {"0" if s0 == "A" else "1"}, truth
    w.close()


def test_practice_player():
    """Opponent practice_player: the duel world, your seat against our practice player (practice_player/player.py, in
    process: PRACTICE_PLAYER_LOCAL), which plays its turns inside /new and /step at the low level, as a seat: a G1
    delivery with a handle turn (a spin, no delivery fault); framework/task/practice.py finds no problem (not official,
    no official module or file). Its mode (/new scene {"practice_player": MODE}): strong by default, its own seat's
    state carries its truth (the practice ice's kd, the stones in play, its own next draw), never yours; l1 gets the
    mode only; another mode, or the key with another opponent, is refused. A duel seat B gets seat A's practice player."""
    from core import practice as P, taskspec
    from framework.task import practice as task_practice
    assert task_practice.practice_player_problems("curling_g1", DECL) == []
    nd = DECL["devworld"]["practice_player"]
    assert (nd["player"], nd["level"], nd["toolkit"], nd["files"], nd["truth_state"]) == (
        "player:Player", "low", True, ["curling.py"], True)
    sys.path.insert(0, str(HERE / "practice_player"))
    os.environ["PRACTICE_PLAYER_LOCAL"] = nd["player"]
    taskspec.reset()
    try:
        low = MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=7212, first="A", action_level="low")
        w = P.PracticeWorld(PLUGIN, low, "A", "practice_player", 5, first="opponent")
        assert w.mine == ("A",) and w.pp_seats == ("B",) and w.pp_info["acts"] == 1 and w.on_turn == "A"
        deliver = {"type": "deliver", "accel": [9.1] * 14 + [3.6], "angle": 1.0, "release_s": 3.3}
        for i in range(2):
            r = w.step({"acts": [deliver]})
            assert "error" not in r["results"][0] and "waiting_for" not in r, r
            assert r["practice_player"] == {"name": "practice_player", "seats": ["B"], "acts": 2 + i, "refused": 0,
                                            "faults": 0}, r["practice_player"]
            theirs = [h for h in r["now"]["throws_since_your_last"] if h["by"] == "opponent"]
            assert len(theirs) == 1 and theirs[0]["spin"] in ("ccw", "cw"), theirs
            assert not any("delivery fault" in x for x in theirs[0]["removed_why"]), theirs
            assert "practice_player" not in r["now"] and "practice_player" not in w.pp_view("A")["state"]
            mine = w.pp_view("B")["state"]["practice_player"]
            truth = w.truth_of()
            assert mine["mode"] == "strong" and mine["truth"]["kd"] == truth["kd"], mine
            assert sorted((round(t["x"], 6), round(t["y"], 6)) for t in mine["truth"]["stones"]) == sorted(
                (round(t["x"], 6), round(t["y"], 6)) for t in truth["stones"])
            assert mine["truth"]["noise"] == [float(z) for z in w.m.g._noise(1)], mine    # its own next draw
        assert next(iter(w.pp.players.values())).mode == "strong"
        w.close()
        w = P.PracticeWorld(PLUGIN, low, "A", "practice_player", 5, first="opponent", scene={"practice_player": "l1"})
        r = w.step({"acts": [deliver]})
        assert r["practice_player"]["acts"] == 2 and r["practice_player"]["faults"] == 0, r["practice_player"]
        assert w.pp_view("B")["state"]["practice_player"] == {"mode": "l1"}
        assert next(iter(w.pp.players.values())).mode == "l1"
        w.close()
        for opp, scene in (("practice_player", {"practice_player": "boss"}), ("none", {"practice_player": "l1"})):
            try:
                P.PracticeWorld(PLUGIN, low, "A", opp, 5, scene=scene)
            except P.Refused:
                continue
            raise AssertionError(f"{opp} {scene} was not refused")
        duel = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
        w = P.PracticeWorld(PLUGIN, duel, "B", "practice_player", 6, first="you")
        assert w.mine == ("B",) and w.pp_seats == ("A",) and w.pp_info["acts"] == 0 and w.on_turn == "B"
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def test_practice_player_planner():
    """Mode strong's planner (practice_player/refplan.py) is the reference player's (builtin_players.py): the same
    shot on the same stones, ice and match state."""
    sys.path.insert(0, str(HERE / "practice_player"))
    import builtin_players as B
    import refplan
    stones = [(0.1, 38.2, "red"), (-0.5, 37.9, "yellow"), (0.3, 35.0, "red"), (0.9, 39.1, "yellow")]
    for kd, k in ((0.85, 4), (1.05, 9)):
        ctx = {"hammer": True, "k": k, "left_me": 5 - (k + 1) // 2, "left_opp": 5 - k // 2, "d": -1, "end": 2,
               "ends": 4, "tie": 0.5, "kd_sd": 0.0, "kd_fits": 99, "opp_noise": B.NOISE_ME}
        assert refplan.plan(stones, "yellow", False, kd, dict(ctx))[:3] == B.plan(stones, "yellow", False, kd,
                                                                                dict(ctx))[:3]


def test_termination_bound():
    """E23: at most 7 ends (4 + 3 extra) of 5 stones per team: a duel of blank ends stops after the third extra end
    (70 throws); the declared bounds give a finite worst case for every task; an act against the BOSS (its turn
    inside the act) takes a small share of the per-act budget max_platform_s / 35."""
    def bounds(fmt):                           # [termination], a [termination.<format>] table over it
        t = {k: v for k, v in DECL["termination"].items() if not isinstance(v, dict)}
        return {**t, **DECL["termination"].get(fmt, {})}
    for fmt in ("match", "duel"):
        b = bounds(fmt)
        assert b["max_units"] == C.N_ENDS + C.MAX_EXTRA_ENDS == 7 and b["max_platform_s"] > 0
        assert b["max_sim_s"] <= b["max_units"] * b["max_unit_sim_s"]
    # a long duel: every stone thrown away (no push: the stone never reaches the release line), every end blank
    m = SPORT.build(MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=2, first="A",
                                action_level="low"))
    t0, n = time.time(), 0
    while m.to_move() is not None:
        throw(m, m.to_move(), {"type": "deliver", "accel": [0.0], "angle": 0.0, "release_s": 1.0})
        n += 1
        assert n <= 2 * 5 * 7
    assert len(m.g.ends) == 7 and n == 70 and m.g.score == [0, 0] and m.g.done
    assert time.time() - t0 < bounds("duel")["max_platform_s"]
    # the BOSS's turn inside an act: well inside the per-act budget
    budget = bounds("match")["max_platform_s"] / 35
    m = SPORT.build(MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=7404, first="A",
                                action_level="high", level=4))
    for i in range(3):
        t = time.time()
        info = throw(m, "A", {**DRAW, "angle": 1.0 * (i - 1)})
        assert info["opp"] and time.time() - t < budget / 2, (time.time() - t, budget)


def test_exploit_silent_seat_loses_on_its_clock():
    """E24 ([timing] failure_rule): a seat that stops acting throws nothing, its chess clock runs on its turn, and when
    it runs out the seat loses at once: match format (the scripted team wins), duel (the other seat wins after its
    own throw); no stone is thrown after that."""
    from core.turn import TurnService
    os.environ["RCB_PLAYER_MODE"] = "oracle"
    old = os.environ.get("CLOCK_S")
    os.environ["CLOCK_S"] = "2"
    try:
        for cfg, silent in ((MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=7212, first="A",
                                         action_level="high", level=1), "A"), (DUEL, "B")):
            with tempfile.TemporaryDirectory() as tmp:
                svc = TurnService(SPORT, PLUGIN, cfg, Path(tmp))
                threading.Thread(target=svc.loop, daemon=True).start()
                post = svc.routes(True)
                for s in cfg.seats:
                    post["start"](s, {})
                if silent == "B":                                   # A throws and reviews, then B never acts
                    assert post["act"]("A", DRAW)[0] == 200
                    assert post["ready"]("A", {"why": "w", "plan": "p"})[0] == 200
                n0 = svc.m.g.n_throws
                t = time.time()
                while not svc.finalized and time.time() - t < 120:
                    time.sleep(0.1)
                fin = json.loads((Path(tmp) / "final.json").read_text())
                assert fin["reason"] == "clock" and fin["forfeiting"] == silent and fin["valid_trial"], fin["reason"]
                assert fin["decided_by"] == "forfeit:clock", fin["decided_by"]
                assert fin["continuous"]["by_side"][silent] == DECL["score"]["forfeit"] == 0.0, fin["continuous"]
                assert silent == "A" or fin["winner"] == "A", fin["winner"]     # match format: no side named, a loss
                assert svc.m.g.n_throws == n0 and svc.phase == "over"
                assert post["act"](silent, DRAW)[0] == 409             # nothing more is thrown
    finally:
        os.environ["CLOCK_S"] = old if old is not None else "3600"
