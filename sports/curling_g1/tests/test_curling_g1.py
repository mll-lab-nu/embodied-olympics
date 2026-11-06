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
DUEL = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")
MATCH = MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=1, first="A", action_level="high", level=1)
LOW = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
DRAW = {"type": "throw", "speed": 2.13, "angle": 3.1, "spin": "ccw"}   # at the release line (curling's 2.39 at the hack)

import curling as C  # noqa: E402  (the plugin's directory is on sys.path now)
import delivery as DV  # noqa: E402
import skill as SK  # noqa: E402


def throw(m, seat, body, clocks=None):
    """A throw (high level) or a deliver command (low level) through its layer, as the core applies it."""
    layer = SPORT.action_layer("high" if body.get("type") == "throw" else "low")
    cmd = layer.parse(seat, body, m, {"clock_left_s": clocks or {s: 3600.0 for s in m.cfg.seats}})
    return m.apply(seat, layer.lower(seat, cmd, None, m)[0])


def ramp(goal, n, frac=1.0):
    """Rows from the slide pose's targets towards `goal` (17), each step frac of the joints' speed limits."""
    import numpy as np
    dl = DV.shared()
    out, prev, step = [], dl.pose_row.copy(), dl.robot.row_speed * DV.ROW_DT * frac
    for _ in range(n):
        prev = prev + np.clip(np.asarray(goal) - prev, -step, step)
        out.append([round(float(v), 6) for v in prev])
    return out


def test_exploit_bad_throws_are_refused():
    """Both levels: a throw (high) or a deliver command's scalars (low) out of range or malformed is refused (400) and
    changes nothing; a throw is not a low-level act nor a deliver command a high-level one."""
    go = {"type": "deliver", "accel": [9.1] * 13 + [3.7], "angle": 1.0, "release_s": 3.0}
    bad = {"high": ({**DRAW, "speed": 4.5}, {**DRAW, "speed": 3.25}, {**DRAW, "speed": 0.2}, {**DRAW, "angle": 7.0},
                    {**DRAW, "spin": "left"}, {**DRAW, "spin": "CCW"}, {"type": "throw", "speed": 2.4, "angle": 0.0},
                    {**DRAW, "speed": float("nan")}, {**DRAW, "angle": float("inf")}, {**DRAW, "sweep": True},
                    {**DRAW, "type": "sweep"}, {**DRAW, "speed": "2.4"}, go),
           "low": ({**go, "accel": [9.1] * 19}, {**go, "accel": [9.11]}, {**go, "accel": [-0.01]},
                   {**go, "accel": [1.0] * (DV.PUSH_ROWS + 1)}, {**go, "accel": []}, {**go, "accel": 2.4},
                   {**go, "accel": ["2"]}, {**go, "accel": [float("nan")]}, {**go, "accel": [True]},
                   {**go, "push_off": 2.4}, {**go, "angle": 5.01}, {**go, "start_x": 0.051},
                   {**go, "start_x": -0.06}, {"type": "deliver", "angle": 1.0, "release_s": 3.0},
                   {**go, "spin": "ccw"}, {**go, "plan": None}, DRAW,
                   {k: v for k, v in go.items() if k != "release_s"}, {**go, "release_s": -0.01},
                   {**go, "release_s": DV.T_MAX + 0.01}, {**go, "release_s": float("inf")}, {**go, "release_s": "3"})}
    for cfg in (DUEL, MATCH):
        m = SPORT.build(cfg)
        d0 = m.state_digest()
        for level, bodies in bad.items():
            layer = SPORT.action_layer(level)
            for body in bodies:
                try:
                    layer.parse("A", body, m, {"clock_left_s": {}})
                    raise AssertionError(f"{level} accepted {body}")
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
    assert "free_guard_zone_violation" in SPORT.action_layer("high").reply("B", {**DRAW}, info, m)["your_throw"]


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
        cfg = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first=first, action_level="high")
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
                              action_level="high", level=seed // 100 - 71)   # 72xx level 1 .. 74xx level 3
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
        cfg = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=7, first=first, action_level="high")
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
    throws that touch nothing, kd = 0.85 and 1.05 give byte-identical spec, observations and replies (only the camera
    images differ; curling_g1-12: no throw stays in play at both ends of 0.80-1.10, whose distances differ 1.375 times,
    as the release line to the far hog line and to the back line do); (2) in played matches no spec, observation or reply text holds kd's digits, and the throws heard
    carry only the whitelisted fields (no duration, no actual release, no coordinates). The robot's sensors are kd's
    no matter: the delivery runs before the ice (E14: they end before the release)."""
    import json
    from core.local import seat_spec
    lo, hi = C.KD_RANGE
    g = type(SPORT).build.__globals__                       # the plugin module (loaded under its own name)
    kds = {}
    for seed in range(1, 201):
        for cfg in (MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=seed, first="A",
                                action_level="high"),
                    MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=seed, first="B",
                                action_level="high"),
                    MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=seed, first="A",
                                action_level="high", level=1)):
            kds.setdefault(seed, set()).add(g["ice_kd"](cfg))
    assert all(len(v) == 1 for v in kds.values())           # one ice per seed: seats, formats, first orders
    vals = [next(iter(v)) for v in kds.values()]
    edge = 0.05 * (hi - lo)                                 # 200 seeds reach both ends of the range
    assert lo <= min(vals) and max(vals) <= hi and min(vals) < lo + edge and max(vals) > hi - edge, (min(vals),
                                                                                                  max(vals))
    assert SPORT.build(DUEL).g.kd == kds[1].pop() and SPORT.build(MATCH).g.kd == SPORT.build(DUEL).g.kd

    layer = SPORT.action_layer("high")
    # (1) kd-invariance: two stones that touch nothing (A: ccw from the right, B: cw from the left)
    shots = {"A": {"type": "throw", "speed": 2.0, "angle": 4.0, "spin": "ccw"},
             "B": {"type": "throw", "speed": 2.0, "angle": -4.0, "spin": "cw"}}
    seen = []
    old = g["ice_kd"]
    try:
        for kd in (lo + 0.05, hi - 0.05):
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
               "free_guard_zone_violation", "your_command", "end_finished", "pass"}
    for cfg in (DUEL, MATCH, MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=7303, first="A",
                                         action_level="high", level=2)):
        m = SPORT.build(cfg)
        kd = m.g.kd
        text = [json.dumps(seat_spec(SPORT, cfg, s, m, PLUGIN), default=float) for s in cfg.seats]
        for i in range(8):
            if m.to_move() is None:
                break
            seat = m.to_move()
            body = {"type": "throw", "speed": 2.0 + 0.1 * (i % 3), "angle": 3.0 - 0.5 * (i % 4), "spin": "ccw"}
            info = throw(m, seat, body)
            rep = layer.reply(seat, body, info, m)
            # the robot's sensor samples are left out of the digit search: the delivery never reads kd (part (1): the
            # same replies, samples included, on both ices) and a 4-digit joint angle may equal kd's digits by chance
            text.append(json.dumps({**rep, "your_delivery": {**rep["your_delivery"], "sensors": None}}, default=float))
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
            body = {"type": "throw", "speed": 2.0 + 0.1 * (i % 3), "angle": 3.0 - 0.5 * (i % 4), "spin": "ccw"}
            low = SK.command(body["speed"], body["angle"], body["spin"])   # what the high level lowers it to
            if cfg.format == "match":
                twin.player_throw(low)
            else:
                twin.play(seat, low)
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
    import gc

    # free the renderers earlier tests left behind (TurnService) now: one garbage-collected while this test draws breaks
    # its reply images (the perceived stones go missing; seen once the curling_g1 tests were added before this one)
    gc.collect()
    from core import local
    from core import spec as spec_mod
    from core.observe import CameraWorker, players_scene, reply_job
    import builtin_players as bp
    decl = spec_mod.load(PLUGIN)
    layer = SPORT.action_layer("high")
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


def test_release_state_starts_the_path():
    """curling_g1: a throw starts its FCV1 path at the release state. throw() (the release model) and throw_from() of
    the same release state give identical stones; the path from the release point is the path from the hack moved by
    the release point (translation invariance, to rounding); the planning shortcut (fast) stays within a few mm; in a
    match the stone runs from the robot's release state (recorded with the throw: near the request, within the
    scatter), and curling.Match's default delivery (the ideal stub) releases a scattered throw at its release point."""
    import json
    import math
    def stepped(state):                                                # the bare ice law, no rules
        st = {"id": 0, "team": 0, **state, "a": 0.0}
        sh = C.Sheet()
        sh.stones = [st]
        sh._run({"collisions": 0, "removed": []}, set())
        return st

    for v, ang, sp in ((2.14, 2.3, "ccw"), (2.05, -1.5, "cw"), (2.1, 0.4, "ccw")):
        a, b = C.Sheet(), C.Sheet()
        a.throw(0, 0, v, ang, sp)
        rel = C.release_state(v, ang, sp)
        b.throw_from(0, 0, rel)
        assert a.stones == b.stones and len(a.stones) == 1
        assert (rel["x"], rel["y"]) == (C.RELEASE_Y * math.tan(math.radians(ang)), C.RELEASE_Y)
        pa, ph = stepped(rel), stepped({**rel, "x": 0.0, "y": 0.0})   # the same release at the hack
        assert (a.stones[0]["x"], a.stones[0]["y"]) == (pa["x"], pa["y"])
        assert abs(pa["x"] - ph["x"] - rel["x"]) < 1e-9 and abs(pa["y"] - ph["y"] - rel["y"]) < 1e-9
        f = C.Sheet()
        f.throw(0, 0, v, ang, sp, fast=True)
        assert math.hypot(f.stones[0]["x"] - pa["x"], f.stones[0]["y"] - pa["y"]) < 0.005
    m = SPORT.build(DUEL)
    rec = throw(m, "A", DRAW)["rec"]
    rel = rec["release"]
    assert rel["fault"] is None and rel["spin"] == "ccw" and rec["spin"] == "ccw" and abs(rel["y"] - C.RELEASE_Y) < 0.06
    assert abs(rel["speed"] - DRAW["speed"]) < 3 * C.PLAYER_NOISE["speed"] + 0.002       # 3 sigma (+ the skill's error)
    assert abs(rel["direction_deg"] - DRAW["angle"]) < 3 * C.PLAYER_NOISE["angle_deg"] + 0.03
    assert abs(rel["x"] - C.RELEASE_Y * math.tan(math.radians(DRAW["angle"]))) < 0.03
    alone = C.Sheet(m.g.kd)
    alone.throw_from(rec["sid"], 0, rel)                            # the same release state on an empty sheet
    assert [(s["x"], s["y"]) for s in alone.stones] == [(s["x"], s["y"]) for s in m.g.sheet.stones]
    plan = rec["cmd"]["plan"]                                      # the record keeps the plan's size and hash
    assert rec["cmd"]["type"] == "deliver" and set(plan) == {"k0", "rows", "sha256"} and isinstance(plan["rows"], int)
    assert len(json.dumps(rec)) < 1500
    g = C.Match(1)                                                  # curling.py alone: the ideal stub
    g.hammer = 1
    r0 = g.player_throw(DRAW)
    want = C.release_state(DRAW["speed"] + r0["noise"][0], DRAW["angle"] + r0["noise"][1], "ccw")
    assert all(r0["release"][k] == want[k] for k in want) and r0["release"]["fault"] is None


def test_planners_hit_their_targets_from_the_release_point():
    """With the noise off the scripted team's aim (curling.Master.aim) and the reference's (builtin_players.Path.aim,
    its ice scaled to kd) bring a lone stone from the release point to its target: a draw comes to rest within 2 cm
    of it, a takeout passes within 2 cm of it at the planned speed; a shot needing more than 3.2 m/s is dropped."""
    import math
    import builtin_players as bp
    for kd in (C.KD_RANGE[0], 1.0, C.KD_RANGE[1]):
        for sp in ("ccw", "cw"):
            for tx, ty, v_at in ((0.0, C.TEE_Y, 0.0), (0.45, C.TEE_Y + 0.3, 0.0), (-0.6, 35.0, 0.0),
                                 (0.3, C.TEE_Y, 1.6), (-0.2, C.TEE_Y - 0.5, 2.2)):
                for who, a in (("scripted", C.master(sp, kd).aim(tx, ty, v_at)),
                               ("reference", bp.path(sp, kd).aim(tx, ty, v_at))):
                    sh = C.Sheet(kd)
                    if v_at == 0.0:
                        sh.throw(0, 0, a[0], a[1], sp)
                        miss = math.hypot(sh.stones[0]["x"] - tx, sh.stones[0]["y"] - ty)
                    else:
                        s = C.release_state(a[0], a[1], sp)
                        st = {"id": 0, "team": 0, **s, "a": 0.0}
                        sh.stones, ev = [st], {"collisions": 0, "removed": []}
                        while math.hypot(st["vx"], st["vy"]) > v_at:
                            sh._step([st], ev, set())
                        miss = math.hypot(st["x"] - tx, st["y"] - ty)
                    assert a[0] <= C.V_MAX and miss < 0.02, (who, kd, sp, tx, ty, v_at, a, miss)
            assert C.master(sp, 1.0).aim(0.0, C.TEE_Y, 2.6) is None and bp.path(sp).aim(0.0, C.TEE_Y, 2.6) is None
            assert C.plan_to_throw({"spin": sp, "target": (0.0, C.TEE_Y), "v_at": 2.6}) is None


def lean_plan(n=25):
    """The left palm lifted off the ice (shoulder roll to 0) while the waist leans right to its limit: a fall."""
    dl = DV.shared()
    pose, names = dl.pose_row, DV.ROW_JOINTS
    goal = pose.copy()
    goal[names.index("left_shoulder_roll_joint")] = 0.0
    goal[names.index("waist_roll_joint")] = dl.A.hi[names.index("waist_roll_joint")]
    return [[round(float(v), 6) for v in pose + (goal - pose) * (i + 1) / n] for i in range(n)]


def test_delivery_fault_removes_only_the_thrown_stone():
    """A delivery fault (the robot falls before the release: a low-level plan that lifts the palm and leans) removes
    the thrown stone from play with the fault as the reason and moves nothing else; the throw record keeps the
    delivery's scalars, never its sensor log; the reply's robot record says the robot fell."""
    import json
    m = SPORT.build(LOW)
    for i in range(3):
        throw(m, m.to_move(), SK.command(DRAW["speed"], 2.5 + 0.3 * i, "ccw"))
    assert m.g.sheet.stones
    before = [dict(s) for s in m.g.sheet.stones]
    seat = m.to_move()
    body = {"type": "deliver", "accel": [9.1] * 13 + [6.7], "angle": 0.0, "release_s": 4.0,
            "plan": {"k0": 10, "rows": lean_plan()}}
    info = throw(m, seat, body)
    rec = info["rec"]
    assert rec["removed"] == [[rec["sid"], DV.FAULT_FALL]] and rec["collisions"] == 0, rec
    assert DV.FAULT_FALL.startswith(C.DELIVERY_FAULT) and m.g.sheet.stones == before
    assert rec["release"]["fell"] is True and rec["release"]["fell_t"] < 2.0 and "robot" not in rec["release"]
    assert len(json.dumps(rec)) < 1500
    rep = SPORT.action_layer("low").reply(seat, body, info, m)
    assert any(C.DELIVERY_FAULT in w for w in rep["your_throw"]["removed_why"]), rep["your_throw"]
    yd = rep["your_delivery"]
    assert yd["fell"] is True and yd["fault"] == DV.FAULT_FALL and yd["sensors"][-1]["t"] <= rec["release"]["fell_t"]
    assert m.observe(seat)["your_last_delivery"]["fault"] == DV.FAULT_FALL


def test_fall_after_the_release_keeps_the_stone():
    """A fall after the release is only recorded (stress test, 2026-10-20): a plan that lifts the left palm and rolls the
    waist to the left so the robot falls about 0.14 s after the release, away from the stone, and takes the right hand
    off the handle at the release
    (the thrower's own move: the turn table's lift, as the platform's skill), leaves the stone in play; the reply says nothing of the
    fall (fell False, no fault), its sensors end before the release and no reply or observation field holds the
    release or fall time (E7, E14). A fall that swings the body into the moving stone is a touch: only that stone
    leaves play."""
    import json
    import numpy as np
    dl = DV.shared()
    names = DV.ROW_JOINTS

    def rows(goal, frac, k0):
        """25 rows towards goal from k0, then held to the lift's end; the right arm lifted after the release."""
        prev, out, step = dl.pose_row.copy(), [], dl.robot.row_speed * DV.ROW_DT * frac
        lift = dl.lift[int(np.argmin(np.sum((dl.turn - dl.pose_row[DV.RIGHT]) ** 2, axis=1)))]
        for i in range(max(25, round((t_rel + DV.LIFT_S) / DV.ROW_DT) - k0)):
            prev = prev + np.clip(goal - prev, -step, step) if i < 25 else prev
            row = prev.copy()
            s = ((k0 + i + 1) * DV.ROW_DT - t_rel) / DV.LIFT_S
            if s > 0.0:
                row[DV.RIGHT] = prev[DV.RIGHT] + lift * DV.minjerk(min(s, 1.0))
            out.append([round(float(v), 6) for v in row])
        return out

    palm, swing = dl.pose_row.copy(), dl.pose_row.copy()
    palm[names.index("left_shoulder_pitch_joint")] += 1.27              # the palm off the ice: falls ~0.24 s later
    palm[names.index("left_shoulder_roll_joint")] -= 0.52
    palm[names.index("waist_roll_joint")] = dl.A.lo[names.index("waist_roll_joint")]   # leaning left, off the stone
    for j in ("waist_yaw_joint", "waist_roll_joint"):                   # the body turned into the stone: ~0.07 s
        swing[names.index(j)] = dl.A.hi[names.index(j)]
    push = DV.push_rows(2.45)
    t_rel = dl.planned_release_s(push, 0.0)
    m = SPORT.build(LOW)
    throw(m, "A", SK.command(DRAW["speed"], 2.5, "ccw"))
    for goal, frac, delay, want in ((palm, 0.5, 0.2, None), (swing, 0.98, 0.07, DV.FAULT_TOUCH)):
        seat = m.to_move()
        before = [dict(s) for s in m.g.sheet.stones]
        k0 = round((t_rel + 0.1 - delay) / DV.ROW_DT)
        body = {"type": "deliver", "accel": push, "angle": 0.0, "release_s": round(t_rel, 6),
                "plan": {"k0": k0, "rows": rows(goal, frac, k0)}}
        info = throw(m, seat, body)
        rec, rel = info["rec"], info["rec"]["release"]
        assert rel["fell"] and rel["t_release"] < rel["fell_t"] < rel["t_release"] + 0.2 and rel["fault"] == want, rel
        rep = SPORT.action_layer("low").reply(seat, body, info, m)
        yd = rep["your_delivery"]
        assert yd["fell"] is False and yd["fault"] == want
        assert yd["sensors"][-1]["t"] <= yd["sensors_until_s"] <= rel["t_release"]
        text = json.dumps(rep, default=float) + json.dumps(m.observe(seat), default=float)
        assert not any(k in text for k in ("t_release", "fell_t", "touched_t")), text[:200]
        if want is None:
            assert not any(r[0] == rec["sid"] for r in rec["removed"]), rec["removed"]
        else:
            assert rec["removed"] == [[rec["sid"], want]] and m.g.sheet.stones == before


def test_release_speed_above_the_human_top_is_refused():
    """The release speed is at most 3.2 m/s (the top of measured human releases): above it the act is refused with HTTP
    400 through the schema (the turn service's act raises Refused, which core/http.py answers with its code) and
    nothing changes; 3.2 itself is accepted."""
    from core.turn import TurnService
    os.environ["RCB_PLAYER_MODE"] = "oracle"
    with tempfile.TemporaryDirectory() as tmp:
        svc = TurnService(SPORT, PLUGIN, DUEL, Path(tmp))
        post = svc.routes(True)
        post["start"]("A", {})
        post["start"]("B", {})
        d0 = svc.m.state_digest()
        for speed in (3.2000001, 3.5, 4.0):
            try:
                post["act"]("A", {**DRAW, "speed": speed})
                raise AssertionError(f"accepted speed {speed}")
            except Refused as e:
                assert e.code == 400, (speed, e.code)
        assert svc.m.k == 0 and svc.m.state_digest() == d0
        assert post["act"]("A", {**DRAW, "speed": 3.2})[0] == 200 and svc.m.k == 1


def test_exploit_bad_plans_are_refused():
    """Low level: a malformed plan (rows, gains, torques) is refused (HTTP 400, through the core's parse_action too)
    and changes nothing; a plan inside the limits is accepted (k0 5.0 from a JSON client is step 5), with its gains
    and torques."""
    from core.sport import parse_action
    import numpy as np
    dl = DV.shared()
    pose = list(dl.pose_row)
    out = list(pose)
    out[1] = float(dl.A.hi[1]) + 0.01                                  # waist roll beyond its range
    fast = list(pose)
    fast[3] += float(dl.robot.row_speed[3]) * DV.ROW_DT * 1.5              # left shoulder pitch: 1.5 x its speed limit
    m = SPORT.build(LOW)
    layer = SPORT.action_layer("low")
    d0 = m.state_digest()
    go = {"type": "deliver", "accel": [9.1] * 13 + [3.7], "angle": 1.0, "release_s": 3.0}
    plans = [{"k0": 0, "rows": []}, {"k0": 0, "rows": [pose] * (DV.MAX_ROWS + 1)}, {"k0": 0, "rows": [pose[:16]]},
             {"k0": 0, "rows": [pose[:16] + [float("nan")]]}, {"k0": 0, "rows": [out]}, {"k0": 0, "rows": [fast]},
             {"k0": 0, "rows": [pose, fast]}, {"k0": -1, "rows": [pose]}, {"k0": 1.5, "rows": [pose]},
             {"k0": True, "rows": [pose]}, {"k0": DV.MAX_K0 + 1, "rows": [pose]}, {"k0": "1", "rows": [pose]},
             {"k0": 0, "rows": [pose], "k1": 0}, {"k0": 0}, "x", [1, 2], {"k0": 0, "rows": "x"},
             {"k0": 0, "rows": [[1, 2]]}, {"k0": 0, "rows": [[True] * 17]},
             {"k0": 0, "rows": [[10 ** 400] + pose[1:]]},                  # too large for a float (stress test)
             {"k0": 0, "rows": [pose], "kp": -1.0},
             {"k0": 0, "rows": [pose], "kp": [1.0] * 16}, {"k0": 0, "rows": [pose], "kp": "1"},
             {"k0": 0, "rows": [pose], "kd": True}, {"k0": 0, "rows": [pose], "kd": [float("nan")] * 17},
             {"k0": 0, "rows": [pose], "tau": [[0.0] * 16]}, {"k0": 0, "rows": [pose], "tau": [[0.0] * 17] * 2},
             {"k0": 0, "rows": [pose], "tau": [0.0] * 17}, {"k0": 0, "rows": [pose], "tau": [[float("inf")] * 17]}]
    for plan in plans:
        for parse in (lambda b: layer.parse("A", b, m, {"clock_left_s": {}}),
                      lambda b: parse_action(layer, "A", b, m, {"clock_left_s": {}})):
            try:
                parse({**go, "plan": plan})
                raise AssertionError(f"accepted plan {str(plan)[:80]}")
            except Refused as e:
                assert e.code == 400
    assert m.state_digest() == d0 and m.k == 0
    cmd = layer.parse("A", {**go, "plan": {"k0": 5.0, "rows": [pose, list(np.array(pose) + 0.001)]}}, m, {})
    assert cmd["plan"]["k0"] == 5 and len(cmd["plan"]["rows"]) == 2 and cmd["start_x"] == 0.0
    cmd = layer.parse("A", {**go, "plan": {"k0": 0, "rows": [pose], "kp": 100, "kd": [2.0] * 17,
                                           "tau": [[30.0] * 17]}}, m, {})
    assert cmd["plan"]["kp"] == 100.0 and cmd["plan"]["kd"] == [2.0] * 17 and cmd["plan"]["tau"] == [[30.0] * 17]


def test_exploit_sensors_never_give_the_release():
    """E7 for the robot: the sensors end at sensors_until_s (the commanded push, angle and release: the release,
    whose time is the command's whatever the scatter, draws up to 5 sigma, also at the slowest releases); the same
    command under different draws gives the same release time, the same sample times and values within 1e-4 (their
    resolution; the joint speeds within 1e-3: under main's implicit PD the push's scatter moves them by up to 5e-4,
    1/100 of their noise 0.05) at in-play speeds; the samples hold
    no velocity of the stone or the robot. In a match the samples carry the sensors' noise (the joints: the joint
    sensors' reading, the PD's, bodies/sensing.py; the IMU: SENSOR_NOISE; its own stream per throw): under one noise key
    the scatter still moves them by 1e-4 at most (joint speeds 1e-3), while the noise is ~2e-4 rad, 0.05 rad/s; two keys
    differ by both readings' noise and by the motion it moves (the PD acts on the reading): within 16 sigma (SIG).
    Through the plugin: the same throw in two matches whose scatter differs replies with the same sensors_until_s and
    sample times, the samples differing by the sensors' noise only."""
    dl = DV.shared()
    keys = {"t", "joints", "joint_speeds", "pelvis_quat", "pelvis_gyro"}
    tol = {k: 1e-3 if k == "joint_speeds" else 1e-4 for k in keys}
    SIG = {"joints": 3.5e-4, "joint_speeds": 0.05, **DV.SENSOR_NOISE}    # 1 sigma: body.toml [sensing] (1.89e-4 rad
                                                                        # + 5.47e-5 s x |qd| up to 3 rad/s), the IMU's
    draws = ((0.0, 0.0), (0.008, 0.06), (-0.008, -0.06), (0.02, -0.1), (-0.02, 0.1))
    for cmd in (SK.command(2.13, 3.1, "cw"), SK.command(3.1, -1.0, "ccw"), {"type": "deliver", "accel": DV.push_rows(2.6),
                                                                           "angle": -2.0, "release_s": 3.3}):
        until = dl.cut_s(cmd["accel"], cmd["angle"], cmd["release_s"])
        logs, t_rel = [], set()
        for sc in draws:
            r = dl.deliver(cmd, sc)
            assert r["released"] and r["log"][-1]["t"] <= until <= r["t_release"], (cmd["release_s"], sc)
            logs.append(r["log"])
            t_rel.add(r["t_release"])
        assert len(t_rel) == 1 and until == cmd["release_s"], t_rel
        for log in logs[1:]:
            assert [e["t"] for e in log] == [e["t"] for e in logs[0]]
            for a, b in zip(logs[0], log):
                assert set(a) == set(b) == keys
                for k in keys - {"t"}:
                    assert max(abs(x - y) for x, y in zip(a[k], b[k])) <= tol[k] + 1e-9, (k, a["t"])
    slow = SK.command(0.6, 2.0, "ccw")                                  # a 9 s slide: the scatter moves the stone most
    until = dl.cut_s(slow["accel"], slow["angle"], slow["release_s"])
    for sc in ((0.02, 0.1), (-0.02, -0.1)):
        r = dl.deliver(slow, sc)
        assert r["log"][-1]["t"] <= until <= r["t_release"] < until + DV.DT, (sc, until, r["t_release"])
    cmd, key = SK.command(2.13, 3.1, "cw"), [7, 1, 1, 2]
    clean, a, b = dl.deliver(cmd), dl.deliver(cmd, draws[1], sensor_key=key), dl.deliver(cmd, draws[2], sensor_key=key)
    for x, y, z in zip(a["log"], b["log"], clean["log"]):
        for k in keys - {"t"}:
            assert max(abs(u - v) for u, v in zip(x[k], y[k])) <= tol[k] + 1e-9, (k, x["t"])
            assert max(abs(u - v) for u, v in zip(x[k], z[k])) <= 16 * SIG[k] + tol[k], (k, x["t"])
    other = dl.deliver(cmd, draws[1], sensor_key=[7, 1, 1, 3])
    assert other["log"][3]["joints"] != a["log"][3]["joints"]
    seen = []
    for seed in (1, 2):
        cfg = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=seed, first="A",
                          action_level="high")
        m = SPORT.build(cfg)
        seat = m.to_move()
        info = throw(m, seat, DRAW)
        seen.append((info["rec"]["noise"], SPORT.action_layer("high").reply(seat, DRAW, info, m)["your_delivery"]))
    (n1, a), (n2, b) = seen
    assert n1 != n2 and a["sensors_until_s"] == b["sensors_until_s"] and len(a["sensors"]) == len(b["sensors"])
    for x, y in zip(a["sensors"], b["sensors"]):
        assert x["t"] == y["t"]
        assert all(abs(u - v) <= 16 * SIG[k] + tol[k] for k in keys - {"t"}
                   for u, v in zip(x[k], y[k]))


def test_exploit_a_late_release_is_a_hog_line_violation():
    """WCF R5(e): a deliver command whose release comes after the stone reaches the near hog line (its front edge) is
    a delivery fault: the stone is removed from play and moves nothing, the reply says why, and the sensors end
    CUT_M of the declared slide before the hog line (the fault's time, which the scatter moves, never shows). The
    same command released before the line is a legal throw."""
    dl = DV.shared()
    push = DV.push_rows(2.45)
    hog = dl.hog_s(push, 0.0)
    m = SPORT.build(LOW)
    late = {"type": "deliver", "accel": push, "angle": 0.0, "release_s": round(hog + 0.3, 6)}
    info = throw(m, "A", late)
    rec = info["rec"]
    assert rec["removed"] == [[rec["sid"], DV.FAULT_HOG]] and not m.g.sheet.stones, rec["removed"]
    assert DV.FAULT_HOG.startswith(C.DELIVERY_FAULT) and rec["release"]["t_release"] is None
    rep = SPORT.action_layer("low").reply("A", late, info, m)
    assert any(DV.FAULT_HOG in w for w in rep["your_throw"]["removed_why"]), rep["your_throw"]
    yd = rep["your_delivery"]
    assert yd["fault"] == DV.FAULT_HOG and not yd["fell"] and yd["sensors"][-1]["t"] <= yd["sensors_until_s"] < hog - 0.1
    ok = {**late, "release_s": round(hog - 0.3, 6)}
    rel = throw(m, m.to_move(), ok)["rec"]["release"]
    assert rel["fault"] is None and rel["y"] + C.R < C.NEAR_HOG_Y, rel


def test_exploit_self_collision_recorded_not_penalised():
    """A low-level plan that swings the right shoulder out (roll to half its range) brings the arm into the robot's
    own body (the plan at the platform skill's gains: under main's default waist and wrist gains the swung arm topples
    the robot): the delivery goes on (no fault; the stone, released at about 2.13 m/s, comes to rest in the house) and
    the reply's robot record holds the contacts."""
    dl = DV.shared()
    goal = dl.pose_row.copy()
    j = DV.ROW_JOINTS.index("right_shoulder_roll_joint")
    goal[j] += 0.5 * (dl.A.hi[j] - goal[j])
    m = SPORT.build(LOW)
    push, rows = DV.push_rows(2.45), ramp(goal, 60, 0.5)
    body = {"type": "deliver", "accel": push, "angle": 0.0, "release_s": round(dl.planned_release_s(push, 0.0), 6),
            "plan": {"k0": 10, "rows": rows, "tau": dl.gravity_tau(rows), "kp": SK.skill_kp(dl), "kd": SK.skill_kd(dl)}}
    info = throw(m, "A", body)
    rec = info["rec"]
    assert rec["release"]["fault"] is None and not rec["removed"] and len(m.g.sheet.stones) == 1, rec
    yd = SPORT.action_layer("low").reply("A", body, info, m)["your_delivery"]
    assert yd["fault"] is None and not yd["fell"] and yd["self_collisions"]["events"] >= 1, yd["self_collisions"]
    assert m.observe("A")["your_last_delivery"]["self_collisions"]["events"] == yd["self_collisions"]["events"]


def test_exploit_the_hand_off_the_handle_is_the_throwers():
    """The hand off the stone is the thrower's own move (WCF R9(a)(I)): the plan goes on after the release. Rows after
    the release change nothing up to it (the release, the sensors and their self-collision record, bit for bit) and
    move the robot after it: the platform skill's lift takes the hand off the handle without touching the moving
    stone, and the same plan cut at the release (the arm held where it let go) leaves a different robot."""
    import math
    dl = DV.shared()
    cmd = SK.command(2.2, 0.0, "ccw")
    P = cmd["plan"]
    n = math.ceil(round(cmd["release_s"] / DV.ROW_DT, 9)) - P["k0"]       # the rows that start before the release
    kw = dict(start_x=cmd["start_x"], release_s=cmd["release_s"], frames_every=0.1,
              log_s=dl.cut_s(cmd["accel"], cmd["angle"], cmd["release_s"]))
    kw.update(kp=P["kp"], kd=P["kd"])                                   # the skill's gains (its plan's)
    a = dl.run(cmd["accel"], cmd["angle"], rows=P["rows"], k0=P["k0"], tau=P["tau"], **kw)
    b = dl.run(cmd["accel"], cmd["angle"], rows=P["rows"][:n], k0=P["k0"], tau=P["tau"][:n], **kw)
    assert len(P["rows"]) > n and a["fault"] is None and not a["touched_stone"] and not a["fell"], a["fault"]
    for k in ("x", "y", "vx", "vy", "omega", "t_release", "spin", "log", "log_self_collisions"):
        assert a[k] == b[k], k
    assert a["frames"][-1]["robot"] != b["frames"][-1]["robot"]



# ------------------------------------------------------------------------------------------------ the robot drawn
def test_robot_drawn_scene_deterministic_and_within_budget():
    """The robot is in the scene (render.scene_xml: the delivery's G1), posed by render_state (ready in the hack: the
    same state from every build, its feet on the ice, its joints in the delivery's order); the players' images (house,
    head) are the same pixels from two renderers (the arena, scenery.py, is drawn the same every time) and the same
    with the robot hidden (it is far from the house camera's view; its own body is not in its head camera's view); the
    head camera (curling_g1-11) is the scene's head_left where the robot stands, the real G1's D435i (in torso_link at
    render.D435I_POS, tilted render.HEAD_PITCH down on the trunk, the trunk leaned back render.WAIT_WAIST_PITCH while
    it waits), and faces down the sheet: the ice 3 m ahead of the hack and the far tee in the image (11-03); the
    replay videos' scene of render.Renderer (the ice reflects) has
    the same bodies, joints and stone slots; each camera and the observation stay well inside [observation]
    frame_budget_ms."""
    import math
    import mujoco
    import numpy as np
    import plugin as P
    import renderers
    import render
    from core import spec as spec_mod
    decl = spec_mod.load(PLUGIN)
    budget = float(decl["observation"]["frame_budget_ms"])
    R = renderers.load(decl["observation"]["renderer"])
    m = SPORT.build(DUEL)
    st = m.render_state([{"id": 0, "team": 0, "x": 0.3, "y": 37.5, "a": 0.4},
                         {"id": 6, "team": 1, "x": -0.5, "y": 36.2, "a": 1.0}])
    assert st == SPORT.build(DUEL).render_state([{"id": 0, "team": 0, "x": 0.3, "y": 37.5, "a": 0.4},
                                                {"id": 6, "team": 1, "x": -0.5, "y": 36.2, "a": 1.0}])
    model = mujoco.MjModel.from_xml_string(SPORT.scene(DUEL).xml)
    assert len(st["qpos"]) == model.nq == 7 + len(DV.LOG_JOINTS) and model.nmocap == render.NSLOT
    assert [model.joint(j).name for j in range(1, model.njnt)] == DV.LOG_JOINTS
    d = mujoco.MjData(model)
    d.qpos[:] = st["qpos"]
    mujoco.mj_kinematics(model, d)
    feet = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
            and model.body_rootid[model.geom_bodyid[g]] != 0]
    assert abs(min(d.geom_xpos[g][2] - model.geom_size[g][0] for g in feet)) < 1e-3
    cams = m.cameras("A")
    assert [c["name"] for c in cams] == ["house", "head"] and cams[:1] == [c for c in P.CAMERAS if c["name"] == "house"]
    mujoco.mj_camlight(model, d)
    c = model.camera("head_left").id
    pos, Rc = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
    head = cams[1]
    ahead = np.subtract(head["lookat"], head["pos"])
    assert np.allclose(head["pos"], pos, atol=1e-6) and np.allclose(ahead, -Rc[:, 2], atol=2e-6)
    assert (head["fovy_deg"], head["width"], head["height"]) == (42.5, 640, 360)
    assert abs(math.asin(-Rc[2, 2]) + render.HEAD_PITCH + render.WAIT_WAIST_PITCH) < 0.02   # the tilt, trunk back
    t = model.body("torso_link").id
    assert np.allclose(d.xmat[t].reshape(3, 3).T @ (pos - d.xpos[t]), render.D435I_POS, atol=1e-9)
    f = head["height"] / 2 / math.tan(math.radians(head["fovy_deg"] / 2))

    def uv(p):                                                                  # camera frame: x right, y up, -z ahead
        c = np.subtract(p, pos) @ Rc
        return head["width"] / 2 + f * c[0] / -c[2], head["height"] / 2 - f * c[1] / -c[2]
    u, v = uv([0.0, 3.0, 0.0])                                                  # the ice 3 m ahead of the hack
    assert abs(u - head["width"] / 2) < 20 and 0 < v < head["height"], (u, v)
    u, v = uv([0.0, C.TEE_Y, 0.0])                                              # the far tee: in the image, near
    assert abs(u - head["width"] / 2) < 20 and 20 < v < head["height"] / 4, (u, v)   # its top
    shown = mujoco.MjModel.from_xml_string(render.scene_xml(spectators=True))
    assert (shown.nq, shown.nmocap, shown.nbody) == (model.nq, model.nmocap, model.nbody)
    assert [shown.joint(j).name for j in range(shown.njnt)] == [model.joint(j).name for j in range(model.njnt)]
    full = R(SPORT.scene(DUEL)).render(st, cams)
    again = R(SPORT.scene(DUEL)).render(st, cams)
    hidden = R(SPORT.scene(DUEL)).render(dict(st, qpos=st["qpos"][:2] + [-50.0] + st["qpos"][3:]), cams)
    assert all(np.array_equal(a, b) and np.array_equal(a, c) for a, b, c in zip(full, again, hidden))
    for cs in [[c] for c in cams] + [cams]:
        ms = _frame_ms(R, SPORT.scene(DUEL), st, cs, n=3)
        assert ms < budget / 3, (cs[0]["name"], ms)


def _frame_ms(renderer_cls, scene, state, cameras, n: int = 3) -> float:
    """Median wall milliseconds per observation after one untimed one (renderers/budget.py frame_ms; a sport imports
    only renderers and renderers.base: tools/ci/check-sport-isolation.sh)."""
    import time
    r = renderer_cls(scene)
    try:
        r.render(state, cameras)
        times = []
        for _ in range(n):
            t = time.perf_counter()
            r.render(state, cameras)
            times.append((time.perf_counter() - t) * 1000.0)
    finally:
        r.close()
    return sorted(times)[n // 2]


def test_delivery_frames_are_recorded_only():
    """delivery.Delivery.run's frames_every (the replay videos) records the robot's and the stone's qpos every so often
    from the start to the end of the run; every other field is the same as without it (bit for bit)."""
    dl = DV.shared()
    cmd = SK.command(2.13, 3.1, "ccw")
    a = dl.deliver(cmd, (0.01, -0.02), sensor_key=[1, 0, 1, 0])
    b = dl.deliver(cmd, (0.01, -0.02), sensor_key=[1, 0, 1, 0], frames_every=0.1)
    fr = b.pop("frames")
    assert "frames" not in a and a == b
    assert [f["t"] for f in fr[:3]] == [0.0, 0.1, 0.2] and fr[-1]["t"] == round(a["diag"]["sim_s"], 3)
    assert all(len(f["robot"]) == 7 + len(DV.LOG_JOINTS) and len(f["stone"]) == 7 for f in fr)
    assert fr[-1]["stone"][1] > a["y"] > fr[0]["stone"][1]


def test_replay_videos_show_the_delivery_and_change_nothing():
    """The replay videos draw every delivery (render.Recorder): duel_core.render_video writes a video of one delivery
    (chase view, then the travel); the core's spectator frames (CurlingMatch.spectator_frames) hold the delivery (the
    robot away from its place) and the travel (the robot back), and the match reaches the same state digest as without
    them, also for the scripted team's first stone thrown while the match was built (match format). The frames from
    the release on are marked for render.replay_video's top-down view, whose camera stays below the hall's lamps."""
    import imageio.v2 as imageio
    import duel_core as D
    import plugin as P
    import render
    out = Path(tempfile.mkdtemp(prefix="curling-g1-video-")) / "one.mp4"
    cmd = SK.command(2.13, 3.1, "ccw")
    D.render_video(1, "A", [{"seat": "A", "cmd": cmd}], str(out), P.make_deliver(DUEL), P.ice_kd(DUEL))
    n = imageio.get_reader(str(out)).count_frames()
    assert n > 10 + render.HOLD_FRAMES + 30, n                   # the title card, the delivery at 10 fps, the travel
    m, plain = SPORT.build(LOW), SPORT.build(LOW)
    assert m.spectator_frames() == []
    m.apply("A", cmd)
    plain.apply("A", cmd)
    frames = m.spectator_frames()
    assert m.state_digest() == plain.state_digest() and m.spectator_frames() == []
    away = [f["qpos"] != render.READY_QPOS for f in frames]
    assert sum(away) > 30 and not any(away[sum(away):]) and all(away[:sum(away)])
    rel = [f.get("released") is not None for f in frames]       # render.replay_video: the house camera from the release
    assert not rel[0] and rel[-1] and rel == sorted(rel)
    hc, house = render.house_camera(720), next(c for c in render.CAMERAS if c["name"] == "house")
    assert hc["pos"] == house["pos"] and hc["lookat"][:2] == house["pos"][:2] and hc["fovy_deg"] == house["fovy_deg"]
    assert (hc["width"], hc["height"]) == (432, 720)            # the player's picture (600 x 1000), its shape kept
    cfg = next(MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=s, first="A", action_level="low",
                           level=1) for s in range(1, 50) if P.match_hammer(MatchConfig(
                               sport="curling_g1", format="match", seats=("A",), seed=s, first="A", level=1)) == 0)
    m = SPORT.build(cfg)
    assert len(m.g.log) == 1                                     # the scripted team's first stone
    d0 = m.state_digest()
    first = m.spectator_frames()
    assert m.state_digest() == d0 and sum(f["qpos"] != render.READY_QPOS for f in first) > 30


def test_level_3_reads_the_players_commands():
    """Level 3 reads the player's issued commands before it plans (curling_g1-9, D11; level 4 until curling_g1-15):
    each command replayed once without the scatter (Match.player_spins), and after min_reads of the player's stones it
    answers its candidates only with replies of a spin the player has used; levels 1 and 2 read none."""
    import deep
    import builtin_players as B
    m = C.Match(3, 1.0)
    m.L["seed"], m.hammer = 11, 1                              # the player throws the first stone
    assert m.context()["player_spins"] == []
    m.player_throw({"type": "throw", "speed": 2.13, "angle": 0.4, "spin": "ccw"})
    assert m.context()["player_spins"] == ["ccw"]
    replies = B.shots([(0.0, 38.4, 0)], 1, False, False, 1.0, "reply")
    assert {s[2] for _, s in replies} == {"ccw", "cw"}
    assert deep.thrown(replies, ["ccw"] * 4, 5) == replies     # fewer than min_reads stones: every reply
    kept = deep.thrown(replies, ["ccw"] * 5, 5)
    assert kept and all(s[2] == "ccw" for _, s in kept)
    assert deep.thrown(replies, ["ccw", "cw"] * 3, 5) == replies
    assert "player_spins" not in C.Match(2, 1.0).context()


def test_scripted_levels():
    """The scripted team's levels are curling_opponent.LEVELS 1-3 (curling_g1-16: three official levels, no warm-up;
    the plugin refuses any other, 4 too). No level has an execution error of its own, every
    scripted throw draws at the player's sizes; levels 1 and 2 have no privilege. Levels 1 and 2 open an end without
    the hammer with a centre guard. Level 3 (deep.py, deviation D11), on the ideal release: its scatter is drawn from
    its own stream (stream 2, at the player's sizes) and cancelled (the delivery gets none, the record keeps the draw),
    the player's scatter and level 2's are not; its play is deterministic and each of its plans takes well under 10 s."""
    import time
    import numpy as np
    import curling_opponent as O
    assert sorted(O.LEVELS) == [1, 2, 3]
    for lv in (1, 2, 3):
        assert not {"speed", "angle_deg"} & set(O.LEVELS[lv]), lv
    for lv in (1, 2):                                            # no privilege: level 2 is level 3's search without
        assert not O.LEVELS[lv].get("cancels_noise") and not O.LEVELS[lv].get("reads_commands"), lv   # them
    for bad in (-1, 4, 5):
        try:
            SPORT.build(MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=1, first="A",
                                    action_level="high", level=bad))
        except ValueError:
            continue
        raise AssertionError(f"level {bad} accepted")
    ctx = {"d": 0, "end": 0, "hammer": 0, "k": 0, "left_me": 5, "left_opp": 5}
    for lv in (1, 2):
        assert O.opponent_plan(C.Sheet(1.0), lv, False, 5, fgz=True, ctx=ctx)["kind"] == "guard", lv

    def play(level):
        m = C.Match(level, 1.012)
        m.L["seed"], m.hammer = 11, 0                          # the scripted team throws the first stone
        slow = 0.0
        while not m.done and m.end < 2:
            t0 = time.time()
            m.run_to_decision()
            slow = max(slow, time.time() - t0)
            if not m.done and m.end < 2:
                m.player_throw({"type": "throw", "speed": 2.13, "angle": 0.4 * (m.k % 3 - 1), "spin": "ccw"})
        return m, slow

    m, slow = play(3)
    assert slow < 10.0, slow
    n_top = 0
    for r in m.log:
        n = r["sid"] - 5 * r["team"]
        z = np.random.default_rng([11, r["end"], r["team"] + 1, n]).standard_normal(2)
        drawn = [float(z[0] * C.PLAYER_NOISE["speed"]), float(z[1] * C.PLAYER_NOISE["angle_deg"])]
        if r["team"] == 1:
            assert r["noise"] == [0.0, 0.0] and r["noise_cancelled"] == drawn, r
            n_top += 1
        else:
            assert r["noise"] == drawn and "noise_cancelled" not in r, r
    assert n_top == 10
    assert play(3)[0].state_sha() == m.state_sha()             # deterministic
    for lv in (1, 2):                                          # every other level's scatter: the player's sizes
        ml, _ = play(lv)
        for r in ml.log:
            z = np.random.default_rng([11, r["end"], r["team"] + 1, r["sid"] - 5 * r["team"]]).standard_normal(2)
            assert "noise_cancelled" not in r and r["noise"] == [float(z[0] * C.PLAYER_NOISE["speed"]),
                                                                  float(z[1] * C.PLAYER_NOISE["angle_deg"])], (lv, r)


def test_a_stone_without_spin_curls_a_random_way():
    """D10 (curling_g1-12, the user 10-31): a stone released without spin (no plan: the handle never turns) curls a
    random way at the spun stone's SPIN_W, drawn per throw from the thrower's own stream (Match.curl_sign): the record's
    release has w = +-SPIN_W and spin None; the same seed gives the same way; over seeds both ways come."""
    import math
    import numpy as np
    P = DV.push_rows(2.4)
    body = {"type": "deliver", "accel": P, "angle": 0.0, "release_s": round(DV.shared().planned_release_s(P, 0.0), 6)}
    ways = {}
    for seed in range(1, 9):
        m = SPORT.build(MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=seed, first="A",
                                    action_level="low"))
        seat = m.to_move()
        stream = m.g.noise_stream({"A": 0, "B": 1}[seat])
        rec = throw(m, seat, body)["rec"]
        assert rec["spin"] is None and rec["release"]["fault"] is None, rec
        w = rec["release"]["w"]
        ways[seed] = w
        sign = 1.0 if np.random.default_rng([seed, 0, stream, 0, 0xC0]).random() < 0.5 else -1.0
        assert w == sign * C.SPIN_W, (seed, w)
    assert {math.copysign(1.0, w) for w in ways.values()} == {1.0, -1.0}, ways
    m = SPORT.build(LOW)
    assert throw(m, m.to_move(), body)["rec"]["release"]["w"] == ways[1]            # the same seed, the same way


def test_scripted_team_plays_as_a_platform_seat():
    """STANDARDS v0.1 1.4 (our branch: core/platform_seat.py TurnSeat; question 53 assumed yes): with
    cfg.platform_seat (sport.toml [platform_seat], format `match`) the scripted team plans in a process of its own and
    the match is the in-process one (same digest, levels 1 and 3); a copy of the match (a clone) plans in-process."""
    import copy
    from dataclasses import replace
    from core import platform_seat
    assert platform_seat.config(DUEL, SPORT.decl()).platform_seat is None          # the duel has no platform side
    for level in (1, 3):
        cfg = platform_seat.config(replace(MATCH, level=level), SPORT.decl())
        assert cfg.platform_seat == {"cpus": 16, "mode": "process"}, cfg.platform_seat
        a, b = SPORT.build(cfg), SPORT.build(replace(MATCH, level=level))
        assert b.platform_turn_seats() == {}
        try:
            for _ in range(3):
                throw(a, "A", DRAW)
                throw(b, "A", DRAW)
            assert a.state_digest() == b.state_digest(), level
            rep = a.platform_turn_seats()["opponent"].report()
            assert rep["mode"] == "process" and rep["decisions"] >= 3 and not rep["failed"], rep
            assert copy.deepcopy(a).platform_turn_seats() == {}
        finally:
            for s in a.platform_turn_seats().values():
                s.close()
