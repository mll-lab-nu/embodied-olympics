"""curling_g1's own tests: one per [[exploits]] entry of sport.toml (tools/check runs them through core/testkit.py, after
the generic suite). Run alone: python3 -m core.testkit tests sports/curling_g1/plugin.py (in the sport's image)."""
import os
import tempfile
from pathlib import Path

from core.episode import load_plugin
from core.outcome import decide
from core.sport import MatchConfig, Refused

PLUGIN = str(Path(__file__).resolve().parents[1] / "plugin.py")
SPORT = load_plugin(PLUGIN)
DUEL = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
MATCH = MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=1, first="A", action_level="low", level=1)
DRAW = {"type": "throw", "speed": 2.39, "angle": 3.1, "spin": "ccw"}

import curling as C  # noqa: E402  (the plugin's directory is on sys.path now)


def throw(m, seat, body, clocks=None):
    layer = SPORT.action_layer("low")
    cmd = layer.parse(seat, body, m, {"clock_left_s": clocks or {s: 3600.0 for s in m.cfg.seats}})
    return m.apply(seat, layer.lower(seat, cmd, None, m)[0])


def test_exploit_bad_throws_are_refused():
    for cfg in (DUEL, MATCH):
        m, layer = SPORT.build(cfg), SPORT.action_layer("low")
        d0 = m.state_digest()
        for body in ({**DRAW, "speed": 4.5}, {**DRAW, "speed": 0.2}, {**DRAW, "angle": 7.0}, {**DRAW, "spin": "left"},
                     {**DRAW, "spin": "CCW"}, {"type": "throw", "speed": 2.4, "angle": 0.0},
                     {**DRAW, "speed": float("nan")}, {**DRAW, "angle": float("inf")}, {**DRAW, "sweep": True},
                     {**DRAW, "type": "sweep"}, {**DRAW, "speed": "2.4"}):
            try:
                layer.parse("A", body, m, {"clock_left_s": {}})
                raise AssertionError(f"accepted {body}")
            except Refused as e:
                assert e.code == 400
        assert m.state_digest() == d0 and m.k == 0


def test_exploit_out_of_turn():
    from core.turn import TurnService
    os.environ["RCB_PLAYER_MODE"] = "oracle"
    with tempfile.TemporaryDirectory() as tmp:
        svc = TurnService(SPORT, PLUGIN, DUEL, Path(tmp))
        post = svc.routes(True)
        assert post["act"]("A", DRAW)[0] == 409                       # before the start: refused
        post["start"]("A", {})
        post["start"]("B", {})
        assert post["act"]("B", DRAW)[0] == 409                       # A throws first (FIRST_PLAYER = A)
        code, out = post["act"]("A", DRAW)
        assert code == 200 and svc.m.k == 1 and out["your_throw"]["by"] == "you"
        assert post["act"]("A", DRAW)[0] == 409                       # the review comes first
        assert post["ready"]("A", {"why": "w", "plan": "p"})[0] == 200
        assert post["act"]("A", DRAW)[0] == 409                       # now it is B's turn
        assert svc.m.k == 1
        assert post["act"]("B", DRAW)[0] == 200 and svc.m.k == 2
    m = SPORT.build(DUEL)                                           # the world itself refuses too
    try:
        m.apply("B", {"type": "throw", "speed": 2.4, "angle": 3.0, "spin": "ccw"})
        raise AssertionError("B threw out of turn")
    except Refused as e:
        assert e.code == 409


def test_exploit_no_positions_in_observation():
    for cfg in (DUEL, MATCH):
        m = SPORT.build(cfg)
        for i in range(6):
            if m.to_move() is None:
                break
            throw(m, m.to_move(), {**DRAW, "angle": 2.5 + 0.2 * i})
        assert m.g.sheet.stones, "no stone in play"
        text = "".join(repr(m.observe(s)) for s in cfg.seats)
        for s in m.g.sheet.stones:
            for x in (s["x"], s["y"]):
                assert repr(x) not in text and f"{x:.3f}" not in text and f"{x:.2f}" not in text, x


def test_exploit_free_guard_zone():
    m = SPORT.build(DUEL)
    v, a = C.master("ccw", m.g.kd).aim(0.0, 35.0, 0.0)             # A: a centre guard in the free guard zone
    throw(m, "A", {"type": "throw", "speed": round(v, 6), "angle": round(a, 6), "spin": "ccw"})
    guard = dict(next(s for s in m.g.sheet.stones if s["team"] == 0))
    assert m.g.sheet.in_fgz(guard), guard
    v, a = C.master("ccw", m.g.kd).aim(guard["x"], guard["y"], 2.5)   # B (stone 2 of the end): a firm takeout
    info = throw(m, "B", {"type": "throw", "speed": round(v, 6), "angle": round(a, 6), "spin": "ccw"})
    rec = info["rec"]
    assert rec["fgz_violation"] and rec["removed"][0][0] == rec["sid"], rec
    left = [s for s in m.g.sheet.stones]
    assert len(left) == 1 and (left[0]["x"], left[0]["y"]) == (guard["x"], guard["y"])   # put back exactly
    assert "free_guard_zone_violation" in SPORT.action_layer("low").reply("B", {**DRAW}, info, m)["your_throw"]


def tie_at_the_last_stone(cfg):
    """A level match before the last stone of the last extra end, with an empty sheet (match: the player has it)."""
    m = SPORT.build(cfg)
    g = m.g
    g.score, g.end, g.k = [2, 2], C.N_ENDS + C.MAX_EXTRA_ENDS - 1, 2 * C.N_STONES - 1
    if cfg.format == "match":
        g.hammer = 0
    return m


def test_exploit_tie_rules():
    short = {"type": "throw", "speed": 1.0, "angle": 0.0, "spin": "ccw"}   # stops short of the hog line: removed
    for first, clocks, want, by in (("A", {"A": 100.0, "B": 50.0}, "A", "chess_clock"),
                                    ("A", {"A": 50.0, "B": 100.0}, "B", "chess_clock"),
                                    ("A", {"A": 70.0, "B": 70.0}, "B", "hammer_in_end_1"),
                                    ("B", {"A": 70.0, "B": 70.0}, "A", "hammer_in_end_1")):
        cfg = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first=first, action_level="low")
        m = tie_at_the_last_stone(cfg)
        throw(m, m.to_move(), short, clocks)
        assert m.g.done and m.g.score == [2, 2] and m.g.tiebreak["clock_left_s"] == [clocks["A"], clocks["B"]]
        o = decide(m, sides=("A", "B"))
        assert (o.winner, o.decided_by) == (want, by), (first, clocks, o)
    import tomllib                                                     # D6: the match's hammer in end 1 by the
    off = tomllib.loads((Path(PLUGIN).parent / "sport.toml").read_text())["official"]   # seed's coin toss, the
    g = type(SPORT).build.__globals__                                  # official match seeds balanced per level
    per = {}
    for seed in off["seeds"]:
        if seed > 1000:
            cfg = MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=seed, first="A",
                              action_level="low", level=seed // 100 - 70)
            m = SPORT.build(cfg)
            assert m.g.hammer == g["match_hammer"](cfg) == m.hammer1
            per.setdefault(cfg.level, []).append(m.hammer1)
    assert per and all(len(v) % 2 == 0 and sum(v) * 2 == len(v) for v in per.values()), per
    m = tie_at_the_last_stone(MATCH)                                   # the scripted team wins a tie
    throw(m, "A", short, {"A": 3599.0})
    assert m.g.done and m.g.score == [2, 2] and m.g.tiebreak["winner"] == 1
    o = decide(m, sides=("A",))
    assert (o.winner, o.decided_by) == ("opponent", "chess_clock"), o


def test_exploit_independent_noise_streams():
    """Each team draws its own noise stream: within a match the n-th stones of the two teams in an end scatter
    independently; the other first order of a duel on the same seed swaps the streams (the same luck over the pair)."""
    seen = {}
    for first in ("A", "B"):
        cfg = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=7, first=first, action_level="low")
        m = SPORT.build(cfg)
        role = {m.g.first: "first", {"A": "B", "B": "A"}[m.g.first]: "second"}
        while not m.g.done and m.g.end < 2:
            seat = m.to_move()
            team = 0 if seat == "A" else 1
            key = (first, m.g.end, C.N_STONES - m.g.stones_left(team))
            seen.setdefault(key, {})[role[seat]] = m.g._noise(team)
            throw(m, seat, {**DRAW, "angle": 2.0 + 0.1 * m.g.k})
    for (first, end, n), v in seen.items():
        if len(v) == 2:
            assert v["first"] != v["second"], (first, end, n)              # independent within the match
        other = seen.get(({"A": "B", "B": "A"}[first], end, n))
        if other:                                                          # the pair: the same draw for the same role
            assert all(other[r] == v[r] for r in v if r in other), (first, end, n)
    m = SPORT.build(MATCH)
    g = m.g
    assert g.noise_stream(0) == 1 and g.noise_stream(1) == 2
    import numpy as np
    za = [np.random.default_rng([s, e, 1, n]).standard_normal(2)[0] for s in range(1, 21) for e in (1, 2) for n in range(5)]
    zb = [np.random.default_rng([s, e, 2, n]).standard_normal(2)[0] for s in range(1, 21) for e in (1, 2) for n in range(5)]
    assert abs(float(np.corrcoef(za, zb)[0, 1])) < 0.2


def test_exploit_hidden_ice():
    """curling-3: the ice's deceleration scale kd is drawn per seed (its own named stream, the same for both seats,
    both formats and both first orders of a seed, inside the documented range) and never shown: (1) with the same
    throws that touch nothing, kd = 0.97 and 1.03 give byte-identical spec, observations and replies (only the camera
    images differ); (2) in played matches no spec, observation or reply text holds kd's digits, and the throws heard
    carry only the whitelisted fields (no duration, no actual release, no coordinates)."""
    import json
    from core.local import seat_spec
    lo, hi = C.KD_RANGE
    g = type(SPORT).build.__globals__                       # the plugin module (loaded under its own name)
    kds = {}
    for seed in range(1, 201):
        for cfg in (MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=seed, first="A",
                                action_level="low"),
                    MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=seed, first="B",
                                action_level="low"),
                    MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=seed, first="A",
                                action_level="low", level=1)):
            kds.setdefault(seed, set()).add(g["ice_kd"](cfg))
    assert all(len(v) == 1 for v in kds.values())           # one ice per seed: seats, formats, first orders
    vals = [next(iter(v)) for v in kds.values()]
    assert lo <= min(vals) and max(vals) <= hi and min(vals) < lo + 0.003 and max(vals) > hi - 0.003, (min(vals),
                                                                                                    max(vals))
    assert SPORT.build(DUEL).g.kd == kds[1].pop() and SPORT.build(MATCH).g.kd == SPORT.build(DUEL).g.kd

    layer = SPORT.action_layer("low")
    # (1) kd-invariance: two stones that touch nothing (A: ccw from the right, B: cw from the left)
    shots = {"A": {"type": "throw", "speed": 2.39, "angle": 4.0, "spin": "ccw"},
             "B": {"type": "throw", "speed": 2.39, "angle": -4.0, "spin": "cw"}}
    seen = []
    old = g["ice_kd"]
    try:
        for kd in (lo, hi):
            g["ice_kd"] = lambda cfg, kd=kd: kd
            m = SPORT.build(DUEL)
            assert m.g.kd == kd
            texts = [json.dumps(seat_spec(SPORT, DUEL, s, m, PLUGIN), sort_keys=True, default=float) for s in "AB"]
            for _ in range(2):
                seat = m.to_move()
                info = throw(m, seat, shots[seat])
                assert info["rec"]["collisions"] == 0 and not info["rec"]["removed"], info["rec"]
                texts.append(json.dumps(layer.reply(seat, shots[seat], info, m), sort_keys=True, default=float))
                texts += [json.dumps(m.observe(s), sort_keys=True, default=float) for s in "AB"]
            seen.append((texts, [(s["x"], s["y"]) for s in m.g.sheet.stones]))
    finally:
        g["ice_kd"] = old
    assert seen[0][0] == seen[1][0]
    assert all(abs(a[1] - b[1]) > 0.5 for a, b in zip(seen[0][1], seen[1][1]))   # the stones themselves differ

    # (2) played matches on the real ice: kd's digits nowhere, the heard throws whitelisted
    allowed = {"end", "throw", "by", "spin", "collisions_heard", "stones_removed", "removed_why",
               "free_guard_zone_violation", "your_release", "end_finished", "pass"}
    for cfg in (DUEL, MATCH, MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=7303, first="A",
                                         action_level="low", level=3)):
        m = SPORT.build(cfg)
        kd = m.g.kd
        text = [json.dumps(seat_spec(SPORT, cfg, s, m, PLUGIN), default=float) for s in cfg.seats]
        for i in range(8):
            if m.to_move() is None:
                break
            seat = m.to_move()
            body = {"type": "throw", "speed": 2.3 + 0.1 * (i % 3), "angle": 3.0 - 0.5 * (i % 4), "spin": "ccw"}
            info = throw(m, seat, body)
            rep = layer.reply(seat, body, info, m)
            text.append(json.dumps(rep, default=float))
            text += [json.dumps(m.observe(s), default=float) for s in cfg.seats]
            for h in [rep["your_throw"], *rep.get("opponent_throws", [])] + \
                    [h for s in cfg.seats for h in m.observe(s)["throws_since_your_last"]]:
                assert set(h) <= allowed, set(h) - allowed
        blob = "".join(text)
        for form in (repr(kd), f"{kd:.4f}", f"{kd:.5f}", f"{kd:.6f}", f"{1 / kd:.4f}", f"{kd * 9.80665:.4f}"):
            assert form not in blob, (cfg.format, form)
        assert "kd" not in "".join(json.dumps(m.observe(s)) for s in cfg.seats)


def test_reply_image_is_own_throw_at_rest():
    """curling-3: the reply to a throw carries the house camera right after the thrower's stone came to rest, before
    any other stone: in the match format the scripted team's reply runs inside the same action and is not in the
    image (the only image of where the stone stopped when the reply moves it); after the end's last stone it shows
    that end's stones; in the duel it is the sheet as the other player finds it."""
    house = [c for c in SPORT.build(MATCH).cameras("A") if c["name"] == "house"]
    differs = 0
    for cfg in (MATCH, DUEL):
        m = SPORT.build(cfg)
        for i in range(12):
            if m.to_move() is None:
                break
            seat = m.to_move()
            twin = m.g.clone()                                   # the same throw on a copy, stopped right after it
            body = {"type": "throw", "speed": 2.3 + 0.1 * (i % 3), "angle": 3.0 - 0.5 * (i % 4), "spin": "ccw"}
            if cfg.format == "match":
                twin.player_throw(body["speed"], body["angle"], body["spin"])
            else:
                twin.play(seat, {"v": body["speed"], "angle": body["angle"], "spin": body["spin"]})
            want = m.render_state(twin.sheet.stones if twin.k > 0 else twin.end_sheet.stones)
            info = throw(m, seat, body)
            d0 = m.state_digest()
            view = m.reply_views(seat, None, info)
            assert m.state_digest() == d0
            assert [f["cameras"] for f in view["frames"]] == [house]
            assert view["frames"][0]["state"] == want
            differs += view["frames"][0]["state"] != m.render_state()
    assert differs > 0                                           # the scripted team's replies are not in it


def test_reference_learns_the_ice_from_the_reply_image():
    """curling-4: the built-in reference learns the hidden ice in review() from the reply's `observation` (the house
    camera right after its own stone came to rest, Match.reply_views, drawn as the live service and tools/screen's
    turn loop draw it) and reaches the true kd within 0.01 in the first end; without a reply image (core/local.py
    never reviews) it learns only from a next observation in which nothing touched its stone, which the scripted
    team's takeouts rarely leave, so it learns fewer times (never more)."""
    import base64

    from core import local
    from core import spec as spec_mod
    from core.observe import CameraWorker, players_scene, reply_job
    import builtin_players as bp
    decl = spec_mod.load(PLUGIN)
    layer = SPORT.action_layer("low")
    for with_reply in (True, False):
        m = SPORT.build(MATCH)
        views = local.Views(SPORT, MATCH, m, decl, True, PLUGIN)
        p = bp.Reference(local.seat_spec(SPORT, MATCH, "A", plugin=PLUGIN), "A", 1)
        cam = CameraWorker(players_scene(SPORT, PLUGIN, MATCH), MATCH.renderer)
        fits_by_review = 0
        for _ in range(4):
            v = views.view("A", {"phase": "play", "turn": "you", "your_turn": True, "awaiting_review": False,
                                 "done": False, "clock_left_s": 3600.0})
            body = p.act(v)
            cmd = layer.parse("A", body, m, {"clock_left_s": {"A": 3600.0}})
            low, info = layer.lower("A", cmd, None, m)
            applied = m.apply("A", low)
            if with_reply:
                reply = layer.reply("A", cmd, {**applied, **info}, m)
                img = cam.draw_job(reply_job(m, m.reply_views("A", low, applied), 2))
                reply["observation"] = {"image_png_b64": base64.b64encode(img["png"]).decode(), "tiles": img["tiles"]}
                n0 = len(p.ice.fits)
                p.review(reply)
                fits_by_review += len(p.ice.fits) - n0
        if with_reply:
            assert fits_by_review == len(p.ice.fits) >= 2, p.ice.fits
            assert abs(p.ice.kd - m.g.kd) < 0.01, (p.ice.kd, m.g.kd)
            n_reply = len(p.ice.fits)
        else:
            assert len(p.ice.fits) <= n_reply
