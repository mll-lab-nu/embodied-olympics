"""basketball3x3's practice worlds and practice player (devworld.py, practice_player/; sport.toml [devworld]):
the exploit tests E29-E31 (tools/check runs them through core/testkit.py) and the worlds' own tests. Run alone:
python3 -m pytest sports/basketball3x3/tests/test_practice.py, or tools/ci/sport_test_runner.py."""

import ast
import dataclasses
import hashlib
import importlib.abc
import importlib.util
import math
import sys
import tomllib
from pathlib import Path

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
_FW = HERE.parents[1] / "framework"
if importlib.util.find_spec("skilleval") is None and (_FW / "skilleval").is_dir() and str(_FW) not in sys.path:
    sys.path.append(str(_FW))
SPORT = load_plugin(PLUGIN)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import court as C  # noqa: E402
import devworld as D  # noqa: E402
import world as W  # noqa: E402

DECL = tomllib.loads((HERE / "sport.toml").read_text())
PP_DIR = HERE / "practice_player"
OFFICIAL = ("coach", "builtin_players")


def _cfg(fmt="match", seed=1, level=1):
    seats = ("A",) if fmt == "match" else ("A", "B")
    return MatchConfig(sport="basketball3x3", format=fmt, seats=seats, seed=seed, first="A",
                       level=level if fmt == "match" else None, action_level="low", slowdown=5)


def _world(opponent, fmt="match", seat="A", seed=3, scene=None, first=None):
    cfg_p = SPORT.practice_config(_cfg(fmt), seat, opponent, seed, scene, first=first)
    m = SPORT.build(cfg_p)
    if scene:
        SPORT.practice_scene(m, seat, scene)
    return cfg_p, m


def _step(m, n):
    """n world steps as the service runs them (a stoppage restarted at once, as in a practice world); False once over."""
    for _ in range(n):
        if m.w.done:
            return False
        if m.w.stopped:
            m.resume()
        m.step()
    return True


def _free(w, n, gap=1.2):
    """n spots inside the lines at least `gap` from every robot and from each other (a grid scan)."""
    out = []
    for x in (6.0, 4.0, 2.0, 0.5, 8.0):
        for y in (5.5, -5.5, 3.0, -3.0, 0.0, 6.5, -6.5):
            if all(math.dist((x, y), tuple(w.xy(i))) >= gap for i in range(len(w.robots))) and \
                    all(math.dist((x, y), o) >= gap for o in out):
                out.append((x, y))
            if len(out) == n:
                return out
    raise AssertionError("no free spots")


class _Block(importlib.abc.MetaPathFinder):
    """Makes an import of the official modules fail (E30)."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in OFFICIAL:
            raise ImportError(f"{name}: an official module, never in a practice world")
        return None


# ---------------------------------------------------------------------------------------------------- exploits
def test_exploit_practice_is_public():
    """E29: the practice worlds offer none, practice_player and self only; the official levels L1-L3, the reference and
    every other name are refused; sport.toml [devworld] names no official opponent; no format without a practice world
    is served."""
    dw = DECL["devworld"]
    offered = {tuple(v) for v in dw["opponents_by_format"].values()} | {tuple(dw["opponents"])}
    for opps in offered:
        assert set(opps) == {"none", "practice_player", "self"}, opps
        assert not any(o[:1] == "L" and o[1:].isdigit() for o in opps)
    assert dw["formats"] == ["match", "duel"] and dw["levels"] == ["low"]
    for fmt in ("match", "duel"):
        for bad in ("L1", "L2", "L3", "reference", "opponent", "npc", "coach", ""):
            try:
                SPORT.practice_config(_cfg(fmt), "A", bad, 1, None)
            except Refused:
                continue
            raise AssertionError(f"opponent {bad!r} was accepted in format {fmt}")
    for bad_seed in (-1, D.SEED0, 1.5, True, "3"):
        try:
            SPORT.practice_config(_cfg(), "A", "none", bad_seed, None)
        except Refused:
            continue
        raise AssertionError(f"seed {bad_seed!r} was accepted")
    try:
        SPORT.practice_config(dataclasses.replace(_cfg(), format="team"), "A1", "none", 1, None)
        raise AssertionError("the team format got a practice world")
    except Refused:
        pass


def test_exploit_practice_never_builds_the_scripted_team():
    """E30: a practice world never builds the official scripted team (coach.py) or the reference (builtin_players.py):
    with their import made to fail, none, self and practice_player worlds of both formats play on and neither module is
    loaded. Your robots are exactly the match's in every one (plain: no walker, walk refused); none builds your team
    alone (the other team is not in the world); the practice player's team walks on FALCON (the platform side's); its
    seat's observation carries the ball's true state, yours never does."""
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in OFFICIAL}
    block = _Block()
    sys.meta_path.insert(0, block)
    try:
        for fmt in ("match", "duel"):
            for seat in (("A",) if fmt == "match" else ("A", "B")):
                mine = W.TEAM_ROBOTS[seat]
                for opp in ("none", "self", "practice_player"):
                    cfg_p, m = _world(opp, fmt, seat)
                    w = m.w
                    assert m.platform_team is None and m.scripted is None and m.level is None
                    assert set(mine) <= w.plain, (fmt, seat, opp)
                    assert not m.walker_offered(seat)
                    try:
                        SPORT.action_layer("low").parse(seat, {"type": "walk", "v": [0.3, 0, 0], "entity": "1"}, m, {})
                        raise AssertionError("walk accepted for your robot in a practice world")
                    except Refused:
                        pass
                    if opp == "none":
                        assert w.robots == mine and cfg_p.seats == (seat,)
                        assert set(w.schedule) == {seat}
                    else:
                        assert len(w.robots) == 6 and cfg_p.seats == ("A", "B")
                    other = W.OTHER[seat]
                    if opp == "practice_player":
                        assert m.pp_team == other and m.walker_offered(other)
                        assert not set(W.TEAM_ROBOTS[other]) & w.plain
                        assert "practice_truth" in m.observe(other)["referee"]
                        assert SPORT.spec(cfg_p, other, m)["open_control"]["walker_offered"] is True
                    elif opp == "self":
                        assert set(W.ROBOTS) == w.plain and m.pp_team is None
                    obs = m.observe(seat)
                    assert "practice_truth" not in obs["referee"] and "practice_truth" not in str(obs)
                    assert SPORT.spec(cfg_p, seat, m)["open_control"]["walker_offered"] is False
                    _step(m, 60)
                    assert not [k for k in sys.modules if k.split(".")[0] in OFFICIAL]
    finally:
        sys.meta_path.remove(block)
        sys.modules.update(saved)


def _vendored(name: str) -> str:
    """What screen/pp_vendor.py writes for practice_player/<name> from the current sources (its rule, restated so that
    this test runs where screen/ is not shipped)."""
    vf = HERE / "screen" / "pp_vendor.py"
    if vf.is_file():
        spec = importlib.util.spec_from_file_location("bb3_pp_vendor", vf)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.outputs()[name]
    head = ("# Vendored by sports/basketball3x3/screen/pp_vendor.py from sports/basketball3x3/{src} (the practice player\n"
            "# plays official level 3's players without the level's handicaps: README.md, the practice player). Do not edit.\n")
    if name == "reference_play.py":
        return head.format(src="builtin_players.py") + (HERE / "builtin_players.py").read_text()
    src = (HERE / "coach.py").read_text()
    body = src[: src.index("\ndef robot_player(")].rstrip() + "\n"
    body = body.replace("import builtin_players as BP\n", "import reference_play as BP\n").replace("from core import parity\n", "")
    return head.format(src="coach.py") + body


def test_exploit_practice_player_is_a_black_box():
    """E31: the practice player ([devworld.practice_player]) is a black box of its own: declared non-official, its
    directory (practice_player/, mounted only by its own container) holds no file with the content of a private file
    of the sport (the scripted team, the reference, its walker, the skill's reference / evaluator / boundary, the
    hidden cases) and its code imports only the standard library, numpy, Pillow and its own modules; the vendored
    official level 3's players (reference_play.py, levels.py) are exactly what screen/pp_vendor.py writes from the
    current sources (never a fork); what makes it a tier of its own (the true ball, no reaction delay, asked every
    world step) is team.py's, and its cadence is the declared one (team.EVERY = [devworld.practice_player] every)."""
    pp = DECL["devworld"]["practice_player"]
    assert pp["official"] is False and pp["player"] == "team:PracticeTeam" and pp["truth_state"] is True
    if not PP_DIR.is_dir():  # (a simulator directory without the practice player: nothing to check here)
        print("practice_player/ not shipped here: skipped")
        return
    tree = ast.parse((PP_DIR / "team.py").read_text())  # (read, not imported: its modules are its container's)
    every = [n.value.value for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "EVERY"
                                                                                 for t in n.targets)]
    assert every == [pp["every"]] and pp["every"] < 5, (every, pp["every"])  # (the levels decide every 5: coach.EVERY)
    secret = set()
    for rel in DECL["package"]["private_official"]:
        p = HERE / rel
        if p.resolve() == PP_DIR.resolve():  # the practice player's own directory (private since main's #661): no
            continue                          # other private file's content is the rule, not its own
        for f in ([p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else []):
            secret.add(hashlib.sha256(f.read_bytes()).hexdigest())
    own = {f.stem for f in PP_DIR.glob("*.py")}
    allowed = {"__future__", "numpy", "PIL", "base64", "io", "json", "math", "os", "sys", "collections", "threading",
               "concurrent", "importlib", "time"} | own
    for f in sorted(PP_DIR.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        assert hashlib.sha256(f.read_bytes()).hexdigest() not in secret, f"{f.name} has a private file's content"
        if f.suffix == ".py":
            for node in ast.walk(ast.parse(f.read_bytes())):
                mods = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                        [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                for mname in mods:
                    assert mname.split(".")[0] in allowed, f"{f.name} imports {mname}"
    for name in ("reference_play.py", "levels.py"):
        assert (PP_DIR / name).read_text() == _vendored(name), f"practice_player/{name} is out of date: rerun screen/pp_vendor.py"


# ---------------------------------------------------------------------------------------------------- the worlds
def test_practice_first_check_ball():
    """Who takes the first check ball: /new first (you | opponent | A | B), else the practice seed (even: you, odd: the
    opponent); opponent none: always yours (first opponent refused)."""
    for seed, want in ((2, "A"), (3, "B")):
        cfg_p, m = _world("practice_player", seed=seed)
        assert cfg_p.first == want and m.w.holder == f"{want}1"
    assert _world("self", seed=3, first="you")[0].first == "A"
    assert _world("self", "duel", "B", seed=2, first="opponent")[0].first == "A"
    assert _world("none", seed=3)[0].first == "A"
    try:
        _world("none", seed=2, first="opponent")
        raise AssertionError("opponent none took first opponent")
    except Refused:
        pass


def test_practice_set_places_and_refuses():
    """/set: the match's check ball for either team, robot and ball placements as a referee placement (the holder's
    team in possession, cleared, the shot clock as set, live after 0.5 s; a free ball nobody's, live at once); the
    score and the check-ball count unchanged; malformed or impossible placements refused (nothing changes)."""
    cfg_p, m = _world("practice_player", seed=2)
    w = m.w
    _step(m, 30)
    played, score = w.played, dict(w.score)
    r = SPORT.practice_set(m, "A", {"check": "opponent"})
    assert r["ok"] and w.holder == "B1" and w.possession == "B" and w.live_k == w.k + 25
    (x1, y1), (x2, y2) = _free(w, 2)
    r = SPORT.practice_set(m, "A", {"robots": {"2": {"xy": [x1, y1], "yaw": 3.0}}, "opponents": {"3": {"xy": [x2, y2]}},
                                    "ball": {"holder": "2"}, "shot_clock_s": 6})
    assert r == {"ok": True, "placed": ["robots.2", "opponents.3", "ball holder 2"]}
    i = w.idx["A2"]
    assert math.dist(w.xy(i), (x1, y1)) < 1e-6 and abs(w.yaw(i) - 3.0) < 1e-6
    assert w.holder == "A2" and w.possession == "A" and w.cleared and abs(w.shot_clock() - 6.0) < 1e-9
    assert any(e["ev"] == "handed" for e in m.events_for("A"))
    r = SPORT.practice_set(m, "A", {"ball": {"pos": [2.0, 1.0, 4.0], "v": [0.0, 0.0, -1.0]}})
    assert r["ok"] and w.holder is None and w.possession is None and w.live_k == w.k
    assert w.played == played and w.score == score
    bad = [{}, {"x": 1}, {"check": "you", "ball": {"holder": "1"}}, {"check": "them"},
           {"robots": {"1": {"xy": [20.0, 0.0]}}}, {"robots": {"4": {"xy": [5.0, 0.0]}}},
           {"robots": {"1": {"xy": [5.0, 0.0]}, "2": {"xy": [5.3, 0.0]}}}, {"ball": {"xy": [5.0, 1.0], "v": [1, 0, 0]}},
           {"ball": {"pos": [C.RIM_R + C.RIM_TUBE, 0.0, C.RIM_Z]}}, {"ball": {"pos": [3.0, 0.0, 2.0], "v": [30.0, 0.0, 0.0]}},
           {"ball": {"xy": [3.0, 0.0]}, "shot_clock_s": 5}, {"ball": {"holder": "1"}, "shot_clock_s": 30}]
    for b in bad:
        k = w.k
        try:
            SPORT.practice_set(m, "A", b)
        except Refused:
            assert w.k == k
            continue
        raise AssertionError(f"/set {b} was accepted")
    cfg_n, mn = _world("none")
    for b in ({"check": "opponent"}, {"opponents": {"1": {"xy": [5.0, 0.0]}}}, {"ball": {"holder": "o1"}}):
        try:
            SPORT.practice_set(mn, "A", b)
            raise AssertionError(f"/set {b} accepted with nobody on the other team")
        except Refused:
            pass
    assert SPORT.practice_set(mn, "A", {"check": "you"})["ok"] and mn.w.holder == "A1"


def test_practice_none_world_every_check_ball_is_yours():
    """Opponent none: your team alone, every check ball yours (a stoppage's next one too), the cameras' scene without
    the other team."""
    for seat, fmt in (("A", "match"), ("B", "duel")):
        cfg_p, m = _world("none", fmt, seat)
        w = m.w
        assert w.robots == W.TEAM_ROBOTS[seat] and w.holder == f"{seat}1"
        xml = SPORT.scene(cfg_p).xml
        assert f'"{seat}1_' in xml and f'"{W.OTHER[seat]}1_' not in xml
        SPORT.practice_set(m, seat, {"ball": {"pos": [8.0, 6.5, 1.0], "v": [0.0, 4.0, 0.0]}})  # out of bounds
        for _ in range(100):
            m.step()
            if w.stopped:
                break
        assert w.stopped and w.stopped["restart"] == seat, w.stopped
        m.resume()
        assert w.holder == f"{seat}1" and m.observe(seat)["referee"]["check_ball"]["team"] == "us"


def test_practice_player_plays_on_its_truth():
    """The practice player (practice_player/team.py) plays its team in its practice world as official level 3 does,
    on the ball's true position (mode truth): its acts go through the seat's action layer and none is refused; its
    check ball's holder walks in on FALCON (walk commands accepted)."""
    if not PP_DIR.is_dir():
        print("practice_player/ not shipped here: skipped")
        return
    from core import local

    sys.path.insert(0, str(PP_DIR))
    try:
        import team as PT
    finally:
        sys.path.remove(str(PP_DIR))
    cfg_p, m = _world("practice_player", seed=3)  # odd seed: the practice player's check ball first
    seat = m.pp_team
    assert seat == "B" and m.w.holder == "B1"
    sp = local.seat_spec(SPORT, cfg_p, seat, plugin=PLUGIN)
    assert sp["practice_player"] == {"mode": "truth"}
    pp = PT.PracticeTeam(sp, seat, 3)
    assert pp.mode == "truth" and not pp.batch and all(p.use_truth and p.lead_s == 0 for p in pp.players.values())
    layer = SPORT.action_layer("low")
    acts = walks = 0
    for _ in range(150):
        if m.w.k % 5 == 0 and not m.w.stopped and not m.w.done:
            st = {"seat": seat, "step": m.w.k, "world": "running", **m.observe(seat)}
            body = pp.act({"state": st, "observation": {}})
            if body is not None:
                cmd = layer.parse(seat, body, m, {})
                out = m.apply(seat, cmd)
                assert "rejected" not in out and "refused" not in out, (body.get("type"), out)
                acts += 1
                walks += body.get("type") == "walk"
        if not _step(m, 1):
            break
    assert acts >= 10 and walks >= 1, (acts, walks)


def test_retest_level_21_is_the_practice_player():
    """The retest-only platform level 21 ([devworld.practice_player] platform_levels; the growth re-test): format match
    with the practice player as team B (plugin.PPTeam) as it plays a practice world (team B's observation with the true
    ball, a decision every PP_EVERY steps, the seat's action layer, its robots on FALCON), never a task level and never
    offered (not in [formats.match] levels or [official]); refused in the duel."""
    levels = DECL["devworld"]["practice_player"]["platform_levels"]
    assert levels == [21] and 21 not in DECL["formats"]["match"]["levels"]
    assert 21 not in (DECL.get("official") or {}).get("levels", [])
    try:
        SPORT.build(dataclasses.replace(_cfg("duel"), level=21))
        raise AssertionError("level 21 built in the duel")
    except ValueError:
        pass
    if not PP_DIR.is_dir():
        print("practice_player/ not shipped here: skipped")
        return
    m = SPORT.build(_cfg("match", seed=3, level=21))
    assert m.platform_team == "B" and m.level == 21 and m.walker_offered("opponent") and not set(W.TEAM_ROBOTS["B"]) & m.w.plain
    cmds = []
    for k in range(200):
        if m.w.stopped:
            m.resume()
        for side, cmd in m.platform_commands(m.w.k, wait=True):
            assert side == "opponent" and cmd["decided_step"] == m.w.k and "late_steps" not in cmd
            cmds.append(cmd)
            m.apply(side, {x: v for x, v in cmd.items() if x not in ("decided_step", "info_steps")})
        m.step()
    tm = m.scripted.timing  # (a refusal is the layer's, e.g. a fallen robot's command: as in its practice world)
    assert type(m.scripted).__name__ == "PPTeam" and tm["errors"] == 0 and tm["refused"] <= tm["jobs"] // 10, tm
    assert len(cmds) >= 20 and any(c["type"] == "walk" for c in cmds), len(cmds)
    m.scripted.close()
