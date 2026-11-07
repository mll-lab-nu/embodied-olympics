"""billiards' own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py, after
the generic suite). Run alone: python3 -m core.testkit tests sports/billiards_g1/plugin.py (in the sport's image)."""
import copy
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.outcome import decide
from core.sport import MatchConfig, Refused

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
DUEL = MatchConfig(sport="billiards_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
# (the coin toss of seed 1 falls 0: FIRST_PLAYER, A, breaks; the toss stream is keyed on the sport name)
SINGLE = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=2, first="A", action_level="high",
                     level=1)                                      # seed 2's toss falls 0: the player breaks
BREAK = {"type": "shoot", "aim_deg": 90.0, "speed": 1.5, "cue_x": 0.4953, "cue_y": 0.25, "bridge": "hand"}
# (billiards_g1: the robot's break, the hand on the head rail at its cap; sport.toml D17)
REVIEW = {"why": "w", "plan": "p"}

import eightball as E8  # noqa: E402  (the plugin's directory is on sys.path now)
import eightball_opponent as EO  # noqa: E402  (the scripted opponent, private)
import headcam as HC  # noqa: E402
import skill  # noqa: E402
import stage  # noqa: E402
PLUGIN_GLOBALS = type(SPORT).build.__globals__                    # the loaded plugin module's namespace


def shoot(m, seat, body, clocks=None):
    layer = SPORT.action_layer("high")
    cmd = layer.parse(seat, body, m, {"clock_left_s": clocks or {s: 3600.0 for s in m.cfg.seats}})
    return m.apply(seat, layer.lower(seat, cmd, None, m)[0])


def refused(m, seat, body, code=400):
    layer = SPORT.action_layer("high")
    try:
        layer.parse(seat, body, m, {"clock_left_s": {}})
    except Refused as e:
        assert e.code == code, (body, e.code, str(e))
        return str(e)
    raise AssertionError(f"accepted {body}")


def playable(m, seat, aims, speed, **kw):
    """The first of these strokes, then of a 10-degree sweep from the first, the robot can play from where the cue ball
    lies (the high level refuses the rest): a safety at `speed` with the bridge that reaches."""
    for aim in [*aims, *(aims[0] + 10.0 * k for k in range(1, 36))]:
        for bridge in ("hand", "rest"):
            body = {"type": "shoot", "aim_deg": float(aim) % 360.0, "speed": speed, "bridge": bridge, **kw}
            try:
                SPORT.action_layer("high").parse(seat, body, m, {"clock_left_s": {}})
                return body
            except Refused:
                continue
    raise AssertionError(f"no playable stroke among {aims}")


AIMS = [15.0 + 37.0 * i for i in range(10)]


def after_break(cfg=DUEL):
    m = SPORT.build(cfg)
    shoot(m, m.to_move(), BREAK)
    return m


def test_exploit_bad_shots_are_refused():
    for cfg in (DUEL, SINGLE):
        m = SPORT.build(cfg)
        d0 = m.state_digest()
        for body in ({**BREAK, "speed": 7.5}, {**BREAK, "speed": 2.5}, {**BREAK, "speed": 0.1},
                     {**BREAK, "bridge": "foot"}, {**BREAK, "spin_x": 0.4, "spin_y": 0.4},
                     {**BREAK, "spin_x": 0.6}, {**BREAK, "speed": float("nan")}, {**BREAK, "aim_deg": float("inf")},
                     {**BREAK, "aim_deg": "90"}, {**BREAK, "aim_deg": 400.0}, {**BREAK, "jump": True},
                     {**BREAK, "type": "massé"}, {"type": "shoot", "speed": 2.0},
                     {k: v for k, v in BREAK.items() if k != "cue_y"}, {**BREAK, "cue_x": 2.0},
                     {**BREAK, "call": "3:xx"}, {**BREAK, "call": 3}):
            refused(m, "A", body)
        assert m.state_digest() == d0 and m.k == 0
    m = after_break()                                              # a call is normalized, a bad one refused
    seat = m.to_move()
    refused(m, seat, {"type": "shoot", "aim_deg": 10.0, "speed": 1.0, "call": "16:lb"})
    ok = playable(m, seat, AIMS, 1.0, call="safety")
    cmd = SPORT.action_layer("high").parse(seat, {**ok, "aim_deg": ok["aim_deg"] - 360.0, "call": " Safety "}, m, {})
    assert cmd["call"] == "safety" and cmd["aim_deg"] == ok["aim_deg"] and "cue_x" not in cmd


def test_exploit_out_of_turn():
    from core.turn import TurnService
    os.environ["RCB_PLAYER_MODE"] = "oracle"
    with tempfile.TemporaryDirectory() as tmp:
        svc = TurnService(SPORT, PLUGIN, DUEL, Path(tmp))
        post = svc.routes(True)
        assert post["act"]("A", BREAK)[0] == 409                      # before the start: refused
        post["start"]("A", {})
        post["start"]("B", {})
        assert post["act"]("B", BREAK)[0] == 409                      # A breaks (seed 1's toss falls 0: FIRST_PLAYER A)
        code, out = post["act"]("A", BREAK)
        assert code == 200 and svc.m.k == 1 and out["your_shot"]["player"] == "you", out
        keeps = out["your_shot"]["keeps_turn"]
        nxt = "A" if keeps else "B"
        other = "B" if keeps else "A"
        assert post["act"]("A", BREAK)[0] == 409                      # the review comes first
        assert post["ready"]("A", REVIEW)[0] == 200
        safety = playable(svc.m, nxt, AIMS, 1.0, call="safety") if svc.m.g.break_done else BREAK
        assert post["act"](other, safety)[0] == 409                   # not this seat's turn
        assert svc.m.k == 1
        assert post["act"](nxt, safety)[0] == 200 and svc.m.k == 2
    m = SPORT.build(DUEL)                                           # the world itself refuses too
    try:
        m.apply("B", {**BREAK})
        raise AssertionError("B shot out of turn")
    except Refused as e:
        assert e.code == 409
    # who breaks is the seed's coin toss, not the configuration: the first order only names who gets the toss's 0,
    # the two orders of a seed mirror each other, and over seeds the side named first breaks about half the time
    toss = {}
    for seed in range(1, 41):
        b = {f: SPORT.build(MatchConfig(sport="billiards_g1", format="duel", seats=("A", "B"), seed=seed, first=f,
                                        action_level="high")).to_move() for f in ("A", "B")}
        assert b["A"] != b["B"], (seed, b)
        toss[seed] = 0 if b["A"] == "A" else 1
    assert toss[1] == 0 and toss[2] == 0 and toss[3] == 0 and 10 <= sum(toss.values()) <= 30, toss
    # the official seeds (sport.toml [official]) hold as many breaks of the player as of the scripted opponent
    import tomllib
    seeds = tomllib.loads((Path(PLUGIN).parent / "sport.toml").read_text())["official"]["seeds"]
    assert 2 * sum(toss[s] == 0 for s in seeds) == len(seeds), (seeds, toss)
    # eightball (billiards-3): the same toss decides, whatever the level: the player breaks when it falls 0
    for seed in range(1, 13):
        for level in (1, 2, 3):
            m = SPORT.build(MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=seed, first="A",
                                        action_level="high", level=level))
            assert m.g.breaker == toss[seed], (seed, level, m.g.breaker)
            assert (m.to_move() == "A" and m.g.k == 0) == (toss[seed] == 0) or m.g.done, (seed, level)
    # eightball: the scripted opponent plays its whole turn inside the player's act (and its break at the start), so
    # to_move() is the player until the match is over and None only then (tools/screen's turn loop relies on it)
    for seed in (1, 5):
        m = SPORT.build(MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=seed, first="A",
                                    action_level="high", level=1))
        for i in range(40):
            assert (m.to_move() is None) == m.g.done and (m.to_move() is None) == (m.phase().state == "finished")
            if m.g.done:
                break
            if not m.g.break_done:
                body = BREAK
            elif m.g.ball_in_hand == "kitchen":
                body = {**BREAK, "call": "safety", "speed": 1.5}
            else:
                aims = [(17.0 + 53.0 * (i + j)) % 360.0 for j in range(8)]
                try:
                    body = playable(m, "A", aims, 1.2, call="safety")
                except AssertionError:                  # a short backswing (seed 1 since billiards_g1-3: a corner)
                    try:
                        body = playable(m, "A", aims, 0.5, call="safety")
                    except AssertionError:              # a cue ball in a corner no bridge reaches (README, known limits)
                        break
            shoot(m, "A", body)


def public(o):
    """The observation without the echo of the player's own requests (your_shot: its own requested shot; stance: where
    its own robot stood, the stance it sent), public by design, whose numbers could match a ball coordinate by chance
    (a stance 1.5553 holds the "1.55" of a ball at y 1.5453)."""
    if isinstance(o, dict):
        assert "cue_placed_at" not in o, o                       # a placement is reported as cue_placed, not where
        return {k: public(v) for k, v in o.items() if k not in ("your_shot", "stance")}
    if isinstance(o, list):
        return [public(v) for v in o]
    return o


def test_exploit_no_positions_in_observation():
    """E3: no ball coordinates in an observation; its image is the seat's own head camera, whose pose (exact in the
    observation) follows from where the seat's robot stands (its own last stroke's stance) and from nothing else."""
    for cfg in (DUEL, SINGLE):
        m = SPORT.build(cfg)
        for i in range(4):
            seat = m.to_move()
            if seat is None:
                break
            body = BREAK if not m.g.break_done else playable(m, seat, [30.0 + 40 * (i + j) for j in range(8)], 1.2,
                                                             call="safety")
            shoot(m, seat, body)
        text = "".join(repr(public(m.observe(s))) for s in cfg.seats)
        for k, (x, y) in m.g.pos.items():
            for v in (x, y):
                assert repr(v) not in text and f"{v:.3f}" not in text and f"{v:.2f}" not in text, (k, v)
        d0 = m.state_digest()
        for seat in cfg.seats:
            job, meta = m.camera_job(seat, None)
            mine = [s["stroke"]["stance"] for s in m.g.shots if s["player"] == m.player[seat]
                    and (s.get("stroke") or {}).get("stance") is not None]
            spot = (round(mine[-1][0], 6), round(mine[-1][1], 6)) if mine else HC.HOME[:2]
            assert (meta["look"]["x"], meta["look"]["y"]) == spot and not meta["look"]["posed"], (meta["look"], spot)
            assert meta["look"]["yaw"] == round(HC.facing_centre(*spot), 6)
            assert meta["tiles"] == PLUGIN_GLOBALS["TILES"] and len(meta["cameras"]) == 1
            assert math.dist(meta["cameras"][0]["position_world"][:2], spot) < 0.35   # its head over its own feet
            pos = dict(m.g.pos)                                  # the same camera with the balls anywhere else
            m.g.pos = {k: (E8.W - v[0], E8.L - v[1]) for k, v in pos.items()}
            assert m.camera_job(seat, None)[1] == meta
            m.g.pos = pos
        img = SPORT.worker_call(None, "render", job)
        assert img["png"][:8] == b"\x89PNG\r\n\x1a\n" and img["tiles"] == PLUGIN_GLOBALS["TILES"]
        assert m.state_digest() == d0


def test_exploit_rules_refused_before_the_shot():
    m = SPORT.build(DUEL)
    assert "not called" in refused(m, "A", {**BREAK, "call": "1:lb"})                  # the break is not called
    assert "head string" in refused(m, "A", {**BREAK, "cue_y": 0.9})                   # in hand above the head string
    m = after_break()
    seat = m.to_move()
    assert "called" in refused(m, seat, {"type": "shoot", "aim_deg": 10.0, "speed": 1.0})   # every later shot
    assert "8" in refused(m, seat, {"type": "shoot", "aim_deg": 10.0, "speed": 1.0, "call": "8:lb"})  # open table
    if m.g.ball_in_hand is None:
        assert "ball in hand" in refused(m, seat, {"type": "shoot", "aim_deg": 10.0, "speed": 1.0, "call": "safety",
                                                   "cue_x": 0.3, "cue_y": 0.3})
    assert m.k == 1


def tie_at_the_cap(cfg):
    """Both players one shot short of the limit, the table open (7 - 7), the shooter about to play a safety."""
    m = SPORT.build(cfg)
    g = m.g
    g.break_done, g.ball_in_hand = True, None
    g.n_shots = {0: E8.MAX_SHOTS, 1: E8.MAX_SHOTS}
    g.n_shots[g.turn] = E8.MAX_SHOTS - 1
    return m


def safe_miss(m):
    """A soft safety that cannot pot anything: from the cue ball's rack spot towards the near side rail (the robot
    reaches it with the rest; towards the head rail it would have to stand beyond the foot rail)."""
    return {"type": "shoot", "aim_deg": 180.0, "speed": 0.5, "call": "safety", "bridge": "rest"}


def test_exploit_tie_rules():
    for first, clocks, want, by in (("A", {"A": 100.0, "B": 50.0}, "A", "chess_clock"),
                                    ("A", {"A": 50.0, "B": 100.0}, "B", "chess_clock"),
                                    ("A", {"A": 70.0, "B": 70.0}, "B", "did_not_break"),    # seed 1: A breaks
                                    ("B", {"A": 70.0, "B": 70.0}, "A", "did_not_break")):   # seed 1: B breaks
        cfg = MatchConfig(sport="billiards_g1", format="duel", seats=("A", "B"), seed=1, first=first,
                          action_level="high")
        m = tie_at_the_cap(cfg)
        m.clock_at_shot = {s: c + 10.0 for s, c in clocks.items()}    # (each player's previous shot 10 s before: D22)
        shoot(m, m.to_move(), safe_miss(m), clocks)
        assert m.g.done and m.g.result.startswith("shot limit: balls left in own group 7 - 7"), m.g.result
        assert m.g.tiebreak["clock_left_s"] == [clocks["A"], clocks["B"]]
        o = decide(m, sides=("A", "B"))
        assert (o.winner, o.decided_by) == (want, by), (first, clocks, o)
    m = tie_at_the_cap(SINGLE)                                     # the scripted opponent wins a tie
    shoot(m, "A", safe_miss(m), {"A": 3599.0})
    assert m.g.done and m.g.tiebreak["winner"] == 1
    o = decide(m, sides=("A",))
    assert (o.winner, o.decided_by) == ("opponent", "chess_clock"), o
    m = tie_at_the_cap(DUEL)                                       # not a tie: fewer balls left wins
    m.g.group = {0: "solids", 1: "stripes"}
    for b in E8.SOLIDS[:3]:
        m.g.pos.pop(b)
    shoot(m, m.to_move(), safe_miss(m))
    o = decide(m, sides=("A", "B"))
    assert (o.winner, o.decided_by) == ("A", "balls_left") and getattr(m.g, "tiebreak", None) is None, o


def test_exploit_same_noise_both_seats():
    """The n-th shot of a game gets the same execution draw whoever shoots it (default_rng([seed, 7919, k])), and the
    two seats see the same thing: swapping the seats and the first order gives the mirrored game."""
    res = []
    for first in ("A", "B"):
        cfg = MatchConfig(sport="billiards_g1", format="duel", seats=("A", "B"), seed=5, first=first,
                          action_level="high")
        m = SPORT.build(cfg)
        seen = []
        for i in range(8):
            seat = m.to_move()
            if seat is None:
                break
            body = BREAK if not m.g.break_done else playable(m, seat, AIMS[i:] + AIMS[:i], 1.2, call="safety")
            role = "breaker" if seat == m.d.first else "other"
            seen.append((role, m.observe(seat)))
            shoot(m, seat, body)
        res.append((seen, m.scores(), [dict(r, player=None) for r in m.g.shots]))
    (s1, sc1, r1), (s2, sc2, r2) = res
    assert s1 == s2 and r1 == r2 and sc1 == {"A": sc2["B"], "B": sc2["A"]}, (sc1, sc2)


def test_exploit_engine_failure_is_deterministic():
    """A shot pooltool cannot resolve: here the engine is made to fail on the first simulation of the game's second
    shot. The shot is simulated again with the aim nudged (+0.001 deg), the record says so, nothing else changes, and
    a second match with the same commands gets the same state. If no nudge resolves it, the shot is void and replayed
    (D10): nothing moves, no foul, not counted, the same seat shoots again, deterministically."""
    real = E8.simulate
    out = []
    for _ in range(2):
        calls = {"n": 0}

        def flaky(pos, phi, V, a, b, **kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise AssertionError("v_n_0 < 0")
            return real(pos, phi, V, a, b, **kw)

        E8.simulate = flaky
        try:
            m = SPORT.build(DUEL)
            shoot(m, "A", BREAK)
            seat = m.to_move()
            body = playable(m, seat, [60.0] + AIMS, 1.0, call="safety")
            info = shoot(m, seat, body)
        finally:
            E8.simulate = real
        rec = info["rec"]
        assert rec["physics_retry"]["aim_nudge_deg"] == 0.001 and "v_n_0" in rec["physics_retry"]["engine_error"]
        g = m.g
        assert g.k == 2 and sum(g.n_shots.values()) == 2 and len(g.shots) == 2 and len(g.decisions) == 2
        assert g.decisions[1]["aim_deg"] == body["aim_deg"]   # as requested; the nudge is in rec["physics_retry"]
        out.append(m.state_digest())
    assert out[0] == out[1]
    # a shot no nudge resolves (D10): void, replayed. The engine fails on every attempt of the game's second shot
    # (its first simulation and all AIM_NUDGES_DEG), then works again: nothing moved, no foul, no shot counted, the same
    # seat shoots again with a new shot number (a new execution draw); the same commands give the same game
    tries = 1 + len(E8.AIM_NUDGES_DEG)
    digests = []
    for _ in range(2):
        calls = {"n": 0}

        def broken(pos, phi, V, a, b, **kw):
            calls["n"] += 1
            if 2 <= calls["n"] <= 1 + tries:
                raise AssertionError("v_n_0 < 0")
            return real(pos, phi, V, a, b, **kw)

        E8.simulate = broken
        try:
            m = SPORT.build(DUEL)
            shoot(m, "A", BREAK)
            seat = m.to_move()
            g = m.g
            before = (dict(g.pos), dict(g.n_shots), g.ball_in_hand, g.group[0], g.group[1])
            body = playable(m, seat, [60.0] + AIMS, 1.0, call="safety")
            rec = shoot(m, seat, body)["rec"]
            assert rec["void"] and "could not resolve" in rec["void"] and rec["foul"] is None and rec["keeps_turn"]
            assert calls["n"] == 1 + tries and g.k == 2 and m.to_move() == seat and not g.done
            assert (dict(g.pos), dict(g.n_shots), g.ball_in_hand, g.group[0], g.group[1]) == before
            assert "void" in m.observe(seat)["shots_since_your_last"][-1]
            assert m.final_fields()["physics_voids"] == 1
            rec2 = shoot(m, seat, body)["rec"]                     # the replayed shot: a real shot, shot number 3
            assert not rec2.get("void") and rec2["k"] == 2 and g.n_shots[m.player[seat]] == before[1][m.player[seat]] + 1
            digests.append(m.state_digest())
        finally:
            E8.simulate = real
    assert digests[0] == digests[1]
    m = SPORT.build(DUEL)                                          # an engine that never resolves: void, nothing else
    E8.simulate = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("always"))
    try:
        p0 = dict(m.g.pos)
        rec = shoot(m, "A", BREAK)["rec"]
        assert rec["void"] and m.g.pos == p0 and m.g.k == 1 and m.g.n_shots == {0: 0, 1: 0} and m.to_move() == "A"
        assert not m.g.break_done and m.g.ball_in_hand == "kitchen"
        for _ in range(E8.MAX_VOID_SHOTS - 1):                     # D10: a player has MAX_VOID_SHOTS void shots a game
            assert shoot(m, "A", BREAK)["rec"]["void"]
        rec = shoot(m, "A", BREAK)["rec"]                          # the next one is a counted foul, nothing moves
        assert not rec.get("void") and rec["foul"].startswith("engine:") and rec["potted"] == [], rec
        assert m.g.n_shots == {0: 1, 1: 0} and m.g.voids == {0: E8.MAX_VOID_SHOTS, 1: 0} and m.to_move() == "B"
        assert m.g.ball_in_hand == "kitchen" and {k: v for k, v in m.g.pos.items() if k != "cue"} == {
            k: v for k, v in p0.items() if k != "cue"}
        import tomllib
        toml = tomllib.loads((Path(PLUGIN).parent / "sport.toml").read_text())
        assert toml["termination"]["max_units"] >= 2 * (E8.MAX_SHOTS + E8.MAX_VOID_SHOTS)
    finally:
        E8.simulate = real


def snookered_game():
    """A rack after the break: player 1 (stripes) to shoot with every direct path to its balls blocked by solids."""
    g = E8.Game(3, 0)
    g.break_done, g.ball_in_hand, g.turn = True, None, 1
    g.group = {0: "solids", 1: "stripes"}
    pos = {"cue": (0.50, 0.60), "8": (0.80, 1.70), "9": (0.50, 1.20), "1": (0.50, 0.75), "2": (0.20, 1.40),
           "3": (0.85, 0.45), "10": (0.15, 1.85)}
    d = np.array(pos["10"]) - np.array(pos["cue"])
    pos["4"] = tuple(float(x) for x in np.array(pos["cue"]) + 0.3 * d / np.linalg.norm(d))   # blocks the line to the 10
    g.pos = pos
    return g


def test_exploit_opponent_plays_legal():
    """The scripted opponent judges its strokes by the rules: verdict() agrees with Game.shoot on noise-free strokes;
    snookered (no pot, no safety on a clear path) it plays a legal kick found by the sweep, not a blind firm hit."""
    real = dict(E8.EXEC_SIGMA)
    g0 = snookered_game()
    try:                                                           # verdict() == the referee, without the scatter
        E8.EXEC_SIGMA.update(phi_deg=0.0, speed_rel=0.0, spin=0.0)
        rng = np.random.default_rng(3)
        seen = set()
        strokes = [(float(rng.uniform(0, 360)), float(rng.uniform(0.6, E8.V_RANGE[1])), 0.0)   # the robot's speeds
                   for _ in range(24)]
        kick = EO.plan_decision(copy.deepcopy(g0), 1, dict(select="plan", search="base", aim_sigma_deg=0.0, speed_err=0.0),
                                np.random.default_rng(0))     # snookered, the random strokes all foul: a legal kick
        for i, (phi, V, b) in enumerate(strokes + [(kick["aim_deg"], kick["speed"], kick["spin_y"])]):
            call = None if i % 3 else ("9", "lt")
            g = copy.deepcopy(g0)
            out = E8.simulate(dict(g.pos), phi, V, 0.0, b)[1]
            v = EO.verdict(g, 1, out, call)
            rec = g.shoot(1, {"type": "shoot", "aim_deg": phi, "speed": V, "spin_x": 0.0, "spin_y": b,
                              "call": "safety" if call is None else f"{call[0]}:{call[1]}"})
            want = ("win" if g.winner == 1 else "lose") if rec["game_over"] else "foul" if rec["foul"] else "ok"
            assert v == want, (phi, V, call, v, rec)
            seen.add(v)
        assert {"ok", "foul"} <= seen, seen
    finally:
        E8.EXEC_SIGMA.update(real)
    g = copy.deepcopy(g0)
    balls = {k: v for k, v in g.pos.items() if k != "cue"}
    assert EO._plan_safety(g, 1, g.pos["cue"], balls, g.targets(1), 0.2) is None    # no safety on a clear path
    lv = dict(select="plan", search="base", aim_sigma_deg=0.0, speed_err=0.0)   # the former level 2's planner (billiards_g1-12 dropped it; level 1 plays no kicks: "simple" safety)
    dec = EO.plan_decision(g, 1, lv, np.random.default_rng(0))
    out = E8.simulate(dict(g.pos), dec["aim_deg"], dec["speed"], 0.0, dec["spin_y"])[1]
    assert dec["call"] == "safety" and EO.verdict(g, 1, out, None) == "ok", (dec, out["first_hit"])
    g = copy.deepcopy(g0)                                          # on the 8 it never calls safety (an 8 that drops
    for b in ("9", "10"):                                          # on a safety loses; called into a pocket it may win)
        g.pos.pop(b)
    assert g.on_the_8(1)
    dec = EO.plan_decision(g, 1, lv, np.random.default_rng(0))
    assert dec["call"].startswith("8:"), dec


def break_plan(pos, bridge="hand"):
    """The platform's stroke for the robot's break (BREAK) from this table."""
    return skill.plan(dict(pos, cue=(BREAK["cue_x"], BREAK["cue_y"])), BREAK["aim_deg"], BREAK["speed"], 0.0, 0.0,
                      bridge)


def run_plan(pos, plan, bridge="hand", rows=None):
    """stage.run of a plan (or of other rows from the same stance)."""
    keys = ("qd", "tau", "kp", "kd", "grip_m", "ext_m", "controller")
    kw = {} if rows is not None else {k: plan[k] for k in keys if plan.get(k) is not None}
    return stage.run(pos, bridge, plan["stance"], plan["rows"] if rows is None else rows, **kw)


def test_exploit_touched_ball_is_a_foul():
    """WPA 3.6 (D15): a ball the robot, its cue or its bridge touches before the tip meets the cue ball is a foul; the
    touched ball stays where it was and nothing else moves. A real stroke: the platform's plan for the break, played
    with one more ball on the cue's line 8 cm behind the cue ball, where the plan did not expect one."""
    g = E8.Game(1, 0)
    pos = dict(g.pos, cue=(BREAK["cue_x"], BREAK["cue_y"]))
    plan = break_plan(g.pos)
    st = run_plan(dict(pos, **{"15": (BREAK["cue_x"], BREAK["cue_y"] - 0.08)}), plan)   # ball 15 moved there
    assert st["touched"] and (not st["contact"] or st["touched"][0]["t"] < st["t_contact_s"]), st   # before the tip
    g.execute = lambda p, table, dec: st
    rec = g.shoot(0, {"type": "shoot", "aim_deg": 90.0, "speed": 2.0, "spin_x": 0.0, "spin_y": 0.0, "bridge": "hand",
                      "cue_xy": (BREAK["cue_x"], BREAK["cue_y"])})
    assert rec["foul"].startswith("touched ball") and rec["potted"] == [] and rec["first_hit"] is None, rec
    assert g.pos == pos and g.turn == 1 and g.ball_in_hand == "kitchen" and g.break_done      # D3: a foul on the break


def test_exploit_shot_clock():
    """WPA 3.14 (D16): a stroke that has not reached the cue ball within the stroke's time limit is a foul and moves no
    ball. A real stroke: the robot keeps its carry posture at a legal stance until the time runs out."""
    g = E8.Game(1, 0)
    pos = dict(g.pos, cue=(BREAK["cue_x"], BREAK["cue_y"]))
    plan = break_plan(g.pos)
    st = run_plan(pos, plan, rows=[[float(q) for q in stage.carry("hand")]] * 50)
    assert not st["contact"] and not st["touched"] and not st["fell"], st
    g.execute = lambda p, table, dec: st
    rec = g.shoot(0, {"type": "shoot", "aim_deg": 90.0, "speed": 2.0, "spin_x": 0.0, "spin_y": 0.0, "bridge": "hand",
                      "cue_xy": (BREAK["cue_x"], BREAK["cue_y"])})
    assert rec["foul"].startswith("shot clock") and g.pos == pos and g.turn == 1, rec


class _Lifted:
    """A stroke controller whose plans hold the left arm `off` rad higher at the shoulder (a bridge held up)."""

    def __init__(self, c, off):
        self.c, self.off, self.period = c, off, c.period

    def step(self, sensors):
        p = self.c.step(sensors)
        if p is not None and p.get("rows") is not None:
            r = np.array(p["rows"], float)
            r[:, stage.JOINTS.index("left_shoulder_pitch_joint")] -= self.off
            p = dict(p, rows=r)
        return p


def test_exploit_two_hands():
    """D21: a stroke is two-handed. Real strokes: the platform's plan for the break (the hand bridge on the head rail)
    meets the cue ball with the cue in the V and the bridge bearing on the rail; the same plan with the left shoulder
    0.05 rad higher (the bridge almost lifted: under BRIDGE_LOAD_MIN_N) or 0.1 rad higher (lifted: the cue never lies
    in the V) still meets it, and both are fouls that move no ball."""
    g0 = E8.Game(1, 0)
    pos = dict(g0.pos, cue=(BREAK["cue_x"], BREAK["cue_y"]))
    st = run_plan(pos, break_plan(g0.pos))
    assert st["contact"] and st["in_groove"] and st["bridge_load_n"] >= E8.BRIDGE_LOAD_MIN_N, st
    assert E8.stroke_fault(st) is None
    keys = ("qd", "tau", "kp", "kd", "grip_m", "ext_m")
    for off, why in ((0.05, "the bridge did not bear on the table"), (0.1, "the cue did not lie in the bridge")):
        plan = break_plan(g0.pos)
        rows = np.array(plan["rows"], float)
        rows[:, stage.JOINTS.index("left_shoulder_pitch_joint")] -= off
        st = stage.run(pos, "hand", plan["stance"], rows, controller=_Lifted(plan["controller"], off),
                       **{k: plan[k] for k in keys if plan.get(k) is not None})
        assert st["contact"] and not st["touched"] and not st["fell"], (off, st)
        assert E8.stroke_fault(st).startswith("no bridge: " + why), (off, E8.stroke_fault(st))
        g = copy.deepcopy(g0)
        g.execute = lambda p, table, dec: st
        rec = g.shoot(0, {"type": "shoot", "aim_deg": 90.0, "speed": 1.5, "spin_x": 0.0, "spin_y": 0.0,
                          "bridge": "hand", "cue_xy": (BREAK["cue_x"], BREAK["cue_y"])})
        assert rec["foul"].startswith("no bridge") and rec["potted"] == [] and rec["first_hit"] is None, rec
        assert g.pos == pos and g.turn == 1 and g.ball_in_hand == "kitchen", (off, g.turn, g.ball_in_hand)


def test_cue_speed_only_the_robots_limits():
    """D17: 0.3-1.75 m/s is the platform skill's range, no rule: the table takes a seat's own stroke at its measured
    speed, up to TABLE_V_MAX, whatever V_RANGE (the skill's strokes) says."""
    assert E8.V_RANGE[1] < 2.0 and E8.TABLE_V_MAX == 7.0
    real, seen = E8.simulate, []

    def spy(pos, phi, V, a, b, **kw):
        seen.append(V)
        return real(pos, phi, V, a, b, **kw)

    E8.simulate = spy
    try:
        for v0, want in ((2.5, 2.5), (4.0, 4.0), (9.0, 7.0)):
            g = E8.Game(1, 0)
            g.execute = lambda p, pos, dec, v=v0: {"contact": True, "V0": v, "phi": 90.0, "theta": 0.0, "a": 0.0, "b": 0.0}
            seen.clear()
            g.shoot(0, {"type": "shoot", "aim_deg": 90.0, "speed": 1.5, "spin_x": 0.0, "spin_y": 0.0, "bridge": "cloth"})
            assert abs(seen[0] - want) <= 0.1 * want and seen[0] <= E8.TABLE_V_MAX, (v0, seen)
    finally:
        E8.simulate = real


def test_exploit_shot_time():
    """D22: a shot sent more than SHOT_CLOCK_S of the shooter's own chess clock after its previous shot (or after the
    match began) is a foul and is not played: nothing moves, the other player has ball in hand; within it the shot is
    played. The clocks are core.turn's (clock_left_s at the shot), as a real match passes them."""
    m = SPORT.build(DUEL)
    shoot(m, m.to_move(), BREAK, {"A": 3600.0 - 20.0, "B": 3600.0})               # the break 20 s in: played
    assert m.g.break_done and not m.g.decisions[-1].get("late_s")
    seat = m.to_move()
    other = "B" if seat == "A" else "A"
    before = dict(m.g.pos)
    clocks = {s: (3600.0 - 20.0 if s == "A" else 3600.0) for s in ("A", "B")}
    clocks[seat] -= E8.SHOT_CLOCK_S + 15.0                                        # 135 s after its last shot
    out = shoot(m, seat, playable(m, seat, AIMS, 0.8, call="safety"), clocks)
    rec = out["rec"]
    assert rec["foul"].startswith("shot time") and rec["potted"] == [] and m.g.pos == before, rec
    assert m.to_move() == other and m.g.ball_in_hand == "anywhere", (m.to_move(), m.g.ball_in_hand)
    clocks[other] -= 100.0                                                        # 100 s (the review inside): played
    rec = shoot(m, other, playable(m, other, AIMS, 0.8, call="safety"), clocks)["rec"]
    assert not (rec.get("foul") or "").startswith("shot time"), rec
    assert E8.SHOT_CLOCK_S == 120.0


def test_fall_rule():
    """D16's falls (the G1 sports' rule): weight counts on a robot part on the floor other than a foot, or on the cloth
    other than the left wrist (the hand bridge's mount); a rail, the bridge and the rest are allowed; a trunk tilted
    more than 60 degrees has fallen."""
    W = stage.world("hand")
    m, d = W.m, W.d

    def geom(body):
        b = m.body(body).id
        return next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g]))
    floor, bed, rail = (m.geom(n).id for n in ("floor", "table_bed", "rail_b"))
    assert not W.bad[floor, geom("left_ankle_roll_link")] and W.bad[floor, geom("pelvis")]
    assert not W.bad[bed, geom("left_wrist_yaw_link")] and W.bad[bed, geom("right_wrist_yaw_link")]
    assert not W.bad[rail, geom("torso_link")] and not W.bad[bed, geom("bridge")] and W.bad[geom("pelvis"), floor]
    W.place([-0.8, 1.0, 0.0], {})
    W.borne[:] = 0.0
    assert not W._fallen(0)
    d.qpos[W.root + 2] = 1.0                                  # lifted clear of everything, then tilted 70 deg
    d.qpos[W.root + 3:W.root + 7] = [math.cos(math.radians(35)), 0.0, math.sin(math.radians(35)), 0.0]
    stage.mujoco.mj_forward(m, d)
    assert W._fallen(1) and d.xmat[W.torso, 8] < stage.FALL_TILT_COS


def test_the_bridge_aims_the_cue():
    """The right hand holds the cue in the closed sleeve while the robot carries it (stage.SLEEVE_GAP) and loosely once
    the cue lies in the bridge (stage.PIVOT, D19): a stroke opens the sleeve when the cue is seated; then the bridge holds the cue's line, and
    with the bridge gone (its contacts with the cue off) the cue falls: with the hand bridge the grip is in front of the
    balance point, so the butt drops and the front swings up."""
    pos, phi = {"cue": (0.5, 0.15)}, 90.0                   # off the rail with the hand bridge
    p = skill.plan(pos, phi, 1.0, 0.0, 0.0, "hand")
    o = stage.run(pos, "hand", p["stance"], p["rows"], qd=p["qd"], kp=p["kp"], kd=p["kd"], tau=p["tau"],
                  grip_m=p["grip_m"], ext_m=p["ext_m"], cap_s=p["t_contact_s"] + 0.5, controller=p["controller"])
    W = stage.world("hand", p["ext_m"])
    m, d, cue = W.m, W.d, W.m.body("cue").id
    assert o["contact"] and o["loose_s"] is not None and o["loose_s"] == o["loop_closed_s"]
    assert not d.eq_active[W.eqs[0]] and d.eq_active[W.pivot]
    elevation = lambda: math.degrees(math.asin(d.xmat[cue, 6]))   # the cue axis (to the tip) above the horizontal
    groove = [i for i in range(m.npair) if m.pair(i).name.startswith("groove_")]
    lifts = []
    for gap in (0.0, 1.0):                                    # the bridge under the cue, then gone
        m.pair_gap[groove] = gap
        e0 = elevation()
        for _ in range(30):                                   # 0.3 s holding the stroke's last row
            W._idle()
        lifts.append(elevation() - e0)
    m.pair_gap[groove] = 0.0
    assert abs(lifts[0]) < 5.0 and lifts[1] > 20.0, lifts
    W.place(p["stance"], pos, p["grip_m"])                   # the next stroke starts with the cue in the closed sleeve
    assert d.eq_active[W.pivot] and not d.eq_active[W.eqs[0]] and np.allclose(m.geom_pos[W.sleeve], W.sleeve_at)

def test_exploit_unplayable_stroke_refused():
    """A stroke the robot cannot play is refused (HTTP 400) with the reason and changes nothing: a direction no stance
    reaches (towards the head rail from the kitchen: the robot would stand beyond the foot rail), a bridge that does
    not reach (the rest 0.25 m from the cushion behind), a speed the backswing does not allow (the hand 0.15 m from
    the cushion behind: at most about 1.7 m/s)."""
    for cfg in (DUEL, SINGLE):
        m = SPORT.build(cfg)
        if m.to_move() is None:
            continue
        seat, d0 = m.to_move(), m.state_digest()
        assert "cannot play" in refused(m, seat, {**BREAK, "cue_y": 0.4453, "aim_deg": 270.0, "bridge": "rest"})
        assert "cannot play" in refused(m, seat, {**BREAK, "bridge": "rest"})
        assert "speed" in refused(m, seat, {**BREAK, "cue_y": 0.15})
        assert m.state_digest() == d0 and m.k == 0


def test_privileged_level_reads_the_players_aim():
    """Level 3 (privileged) reads the player's strokes (eightball_opponent.read_error): a straight pot into the top-right pocket stroked at
    the centre of the aims that pot it reads as about no error, 0.4 deg off as about 0.4 deg; a safety or a break is not
    read; the estimate starts at READ_PRIOR and moves towards the errors read (read_sigma)."""
    d = np.array([1.0, 1.0]) / math.sqrt(2.0)
    aim = E8.POCKET_AIM["rt"]
    table = {"cue": tuple(aim - 1.0 * d), "9": tuple(aim - 0.4 * d)}
    st = {"contact": True, "V0": 1.2, "a": 0.0, "b": 0.0, "theta": 0.0}
    errs = [EO.read_error(table, {"call": "9:rt", "stroke": dict(st, phi=45.0 + off)}) for off in (0.0, 0.4)]
    assert abs(errs[0]) < 0.1 and abs(errs[1] - 0.4) < 0.1, errs
    assert EO.read_error(table, {"call": "safety", "stroke": dict(st, phi=45.0)}) is None
    assert EO.read_error(table, {"break": True, "call": None, "stroke": dict(st, phi=45.0)}) is None
    assert EO.read_sigma([]) == EO.READ_PRIOR[0]
    assert EO.read_sigma([1.0] * 20) > EO.READ_PRIOR[0] > EO.read_sigma([0.05] * 20)


def test_stage_run_rounds_the_stance_as_the_match():
    """The toolkit's stage.run stands the robot where the match stands it for the same stance (D12): x, y and the
    facing in degrees rounded to 6 decimals, as a stroke command's stance (_floats, stance_rad); idempotent."""
    rng = np.random.default_rng(4)
    for _ in range(200):
        x, y, deg = float(rng.uniform(-0.6, 1.6)), float(rng.uniform(-0.6, 2.6)), float(rng.uniform(0.0, 360.0))
        match = PLUGIN_GLOBALS["stance_rad"](PLUGIN_GLOBALS["_floats"]("stance", [x, y, deg], (3,)))
        got = stage.match_stance([x, y, math.radians(deg)])
        assert got == match
        assert stage.match_stance(got) == got
