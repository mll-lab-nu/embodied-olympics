"""javelin's practice worlds (sport.toml [devworld]; sports/_kit/throwing/sport.py practice_config) and its practice
player (practice_player/partner.py, [devworld.practice_player]). The practice player's directory is never in the sim (tools/sportlib.py NOT_IN_SIM):
the tests that need it run in the repository only."""
import ast
import contextlib
import dataclasses
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:          # the sport image has no pytest: core/testkit.py imports this file for its exploit test
    pytest = None

try:                                  # an assembled simulator has kit/ and skilleval/ (tools/sportlib.py assemble_sim)
    import kit, skilleval  # noqa: F401,E401
except ImportError:                   # the checkout (tools/ci/runner/sport_tests.sh, read-only): links to the same
    import os as _os                  # packages in a directory of its own, on the path of this process and of the
    import sys as _sys                # processes it starts (the field's, the platform seat's)
    import tempfile as _tf
    _links = _tf.mkdtemp(prefix="javelin-tests-")
    for _name, _rel in (("kit", "sports/_kit"), ("skilleval", "framework/skilleval")):
        _os.symlink(Path(__file__).resolve().parents[3] / _rel, Path(_links) / _name)
    _sys.path.insert(0, _links)
    _os.environ["PYTHONPATH"] = _os.pathsep.join([_links] + [p for p in [_os.environ.get("PYTHONPATH")] if p])

from core import practice, taskspec
from core.episode import load_plugin
from core.local import seat_spec
from core.sport import FINISHED, MatchConfig, Refused
from core.spec import load
from kit.throwing import sport as throwing_sport, technique

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
DECL = load(PLUGIN)
PP_DIR = HERE / "practice_player"
SINGLE = MatchConfig(sport="javelin", format="single", seats=("A",), seed=1, first="A", action_level="low", level=1,
                     platform={"B": {"kind": "scripted", "ref": "opponent", "levels": ["L1", "L2", "L3"]}})
with_pp = (pytest.mark.skipif(not PP_DIR.is_dir(), reason="the practice player's directory is not in the sim (NOT_IN_SIM)")
            if pytest else (lambda f: f))


@contextlib.contextmanager
def _raises(exc):
    """pytest.raises without pytest (the exploit test runs in the sport image too)."""
    try:
        yield
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


class _Idle:
    """A stand-in practice player (core/practice_player.py Local): never acts; counts its calls by whose trial it is."""
    calls: list = []

    def __init__(self, spec, seat, seed):
        self.seat = seat

    def act(self, view):
        _Idle.calls.append(bool(view["state"]["trial"]["yours"]))
        return None


def _pp_env(player):
    os.environ["PRACTICE_PLAYER_LOCAL"] = player
    taskspec.reset()


_STAND_INS = type(sys)("javelin_practice_stand_ins")   # _Idle under a module name core/practice_player.py imports
_STAND_INS._Idle = _Idle                              # (this file may be loaded under any name: the CI runner's,
sys.modules[_STAND_INS.__name__] = _STAND_INS         # pytest's, core/testkit's), so its calls are this _Idle's


def _pp_off():
    os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
    taskspec.reset()


def test_exploit_official_field_never_in_practice():
    """No scripted robot in any practice world: opponent none is the player's final alone (no field, no platform
    side), practice_player a final of two seats; an official level is refused; the sport offers no official level."""
    alone = SPORT.practice_config(SINGLE, "A", "none", 3, None)
    m = SPORT.build(alone)
    assert alone.seats == ("A",) and alone.platform is None and alone.level is None
    assert m.who == {1: "A"} and m.field is None and m.F is None and not m.scripted and not m.single
    assert m.tiebreaks() == [] and len(m.observe("A")["standings"]) == 1
    two = SPORT.practice_config(SINGLE, "A", "practice_player", 3, None)
    m2 = SPORT.build(two)
    assert two.seats == ("A", "B") and m2.who == {1: "A", 2: "B"} and m2.field is None and not m2.scripted
    m3 = SPORT.build(SPORT.practice_config(SINGLE, "A", "practice_player", 3, None, first="opponent"))
    assert m3.who == {1: "B", 2: "A"} and m3.on_turn("B") and not m3.on_turn("A")
    for opp in ("L1", "L2", "L3", "self"):
        with _raises(Refused):
            SPORT.practice_config(SINGLE, "A", opp, 3, None)
        with _raises(Refused):
            practice.PracticeWorld(PLUGIN, SINGLE, "A", opp, 3)
    assert not any(str(x).startswith("L") for x in DECL["devworld"]["opponents"])
    assert SPORT.build(SINGLE).field is not None                    # the official final keeps its field
    # the practice trees hold none of the field's data (sport.toml [package] private_official): both practice worlds
    # play without it, and a scripted level cannot start there
    private = set(DECL["package"]["private_official"])
    assert {"techniques.json", "throws.json", "boss.py", "boss.json", "boss_techniques.json"} <= private
    bare = dataclasses.replace(SPORT.ev, techniques={}, throws=(), boss=None)
    for cfg in (alone, two):
        assert SPORT.match(bare, cfg).who in ({1: "A"}, {1: "A", 2: "B"})
    for lv in DECL["spec"]["field_levels"]:
        with _raises(RuntimeError):
            SPORT.match(bare, dataclasses.replace(SINGLE, level=int(lv)))
    w = practice.PracticeWorld(PLUGIN, SINGLE, "A", "none", 3)
    try:
        assert w.m.who == {1: "A"} and w.mine == ("A",)
        now = w.now()
        assert [r["bib"] for r in now["standings"]] == [1] and now["trial"]["yours"]
    finally:
        w.close()


def test_practice_player_acts_only_through_its_seat():
    """The practice player drives seat B of the final of two; the player's acts on B's trial are refused; a final of two
    is decided by the tiebreaks."""
    _Idle.calls = []
    _pp_env("javelin_practice_stand_ins:_Idle")
    try:
        w = practice.PracticeWorld(PLUGIN, SINGLE, "A", "practice_player", 3, first="opponent")
        try:
            assert w.mine == ("A",) and w.pp_seats == ("B",)
            r = w.step({"acts": [{"type": "stance", "x": -2.0, "y": 0.0, "facing": 0.0}], "n": 20})
            assert r["results"][0].get("error") == "it is not your trial" and r["practice_player"]["faults"] == 0
            assert _Idle.calls and all(_Idle.calls)                 # it was asked on its own trial
            assert [x[0] for x in SPORT.build(w.cfg).tiebreaks()] == list(throwing_sport.TIEBREAKS)
        finally:
            w.close()
    finally:
        _pp_off()


# --------------------------------------------------------------------------------------------- the practice player itself
def _partner():
    sys.path.insert(0, str(PP_DIR))
    import partner
    return partner


@with_pp
def test_practice_player_is_a_black_box():
    """The practice player imports the standard library, numpy and Pillow only (no simulator, no official module), no file of
    it is a file of the sport (framework/task/practice.py practice_player_problems checks the release the same way), and its
    technique is its own."""
    import hashlib
    allowed = {"__future__", "base64", "io", "json", "math", "os", "numpy", "PIL"}
    for f in PP_DIR.rglob("*.py"):
        tree = ast.parse(f.read_text())
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert mods <= allowed, (f.name, mods - allowed)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()       # noqa: E731
    sport = {digest(p) for p in HERE.rglob("*")
             if p.is_file() and PP_DIR not in p.parents and "__pycache__" not in p.parts}
    assert not [p.name for p in PP_DIR.rglob("*") if p.is_file() and digest(p) in sport]
    assert DECL["devworld"]["practice_player"]["official"] is False
    official = technique.load(str(HERE / "techniques.json"))
    for name in ("technique.json", "strong.json"):             # mode l1's and mode strong's
        mine = json.loads((PP_DIR / name).read_text())
        for k, t in mine.items():
            if isinstance(t, dict) and "keys" in t:
                assert all(list(o.keys) != t["keys"] for o in official.values()), (name, k)


@with_pp
def test_practice_player_acts_only_on_its_trial():
    partner = _partner()
    spec = seat_spec(SPORT, SPORT.practice_config(SINGLE, "A", "practice_player", 3, None), "B", plugin=PLUGIN)
    p = partner.Partner(spec, "B", 3)
    st = {"round": 1, "step": 0, "trial": {"yours": False}, "body": {"last_release": None}}
    assert p.act({"state": st, "observation": {}}) is None
    first = p.act({"state": {**st, "trial": {"yours": True}}, "observation": {}})
    far = json.loads((PP_DIR / "technique.json").read_text())["far"]
    assert first == {"type": "stance", "x": far["x"], "y": far["y"], "facing": partner.LOOK_FACING} and not p.log
    early = {**st, "step": partner.LOOK - 1, "trial": {"yours": True}}
    assert p.act({"state": early, "observation": {}}) is None and not p.log  # its image not there yet: it waits
    now = {**st, "step": partner.LOOK, "trial": {"yours": True}}
    assert p.act({"state": now, "observation": {}}) == p.stance("far") and p.log[-1]["pick"] == "far"   # no images
    parts = [p.act({"state": now}) for _ in range(5)]
    parts = [x for x in parts if x]
    assert [x["k0"] for x in parts] == [partner.LOOK + partner.LEAD + i * partner.PART for i in range(len(parts))]
    assert sum(x["release_s"] >= 0 for x in parts) == 1


@with_pp
def test_practice_player_sees_from_the_head_camera_where_the_world_draws_it():
    """Its head camera standing ready (TORSO_READY and the /spec mount) is the one the world draws, at any stance."""
    import mujoco
    from kit.throwing import world
    partner = _partner()
    spec = seat_spec(SPORT, SINGLE, "A", plugin=PLUGIN)
    cam = next(c for c in spec["cameras"] if c["name"] == partner.VIEW)
    w = world.World(SPORT.ev)
    w.begin(throwing_sport.start(throwing_sport.READY["arc"]), np.zeros(2))
    for st in ({"x": -12.0, "y": 0.0, "facing": 0.0}, {"x": -6.0, "y": 1.0, "facing": 30.0},
               {"x": -20.0, "y": -1.2, "facing": -45.0}):
        w.place(throwing_sport.start(st))
        mujoco.mj_forward(w.model, w.data)
        live = throwing_sport.robot_camera(w, SPORT.ev.robot_cameras[0])
        lens = partner.Lens.head(cam, st["x"], st["y"], st["facing"])
        f = np.subtract(live["lookat"], live["pos"])
        assert np.allclose(lens.o, live["pos"], atol=1e-3) and np.allclose(lens.f, f / np.linalg.norm(f), atol=1e-4)
        assert np.allclose(lens.u, live["up"], atol=1e-3), st


@with_pp
def test_practice_player_expands_its_technique_as_the_kit_does():
    """Its own expansion of the key poses is the kit's (kit.throwing.technique), so it throws what its search scored."""
    partner = _partner()
    spec = seat_spec(SPORT, SINGLE, "A", plugin=PLUGIN)
    mine = json.loads((PP_DIR / "technique.json").read_text())
    for k in ("far", "safe"):
        t = mine[k]
        rows, qd, rel = partner.expand(t, spec["robot"])
        ref = technique.Technique(tuple(map(tuple, t["keys"])), tuple(t["times"]), t["release_s"], t["x"], t["y"],
                                  t["facing"]).commands(SPORT.ev.robot)[1]
        assert rows == ref["rows"] and qd == ref["qd"] and rel == ref["release_s"], k


@with_pp
def test_practice_player_reads_the_wind_and_throws_in_a_practice_final():
    """Mode l1: in a final of two (the practice player first) it reads the round's wind off the windsocks, throws its trial
    and nothing on the player's; the trial is judged as in the match."""
    _pp_env("partner:Partner")
    sys.path.insert(0, str(PP_DIR))
    try:
        for seed in (3, 8):
            w = practice.PracticeWorld(PLUGIN, SINGLE, "A", "practice_player", seed, scene={"practice_player": "l1"},
                                       first="opponent")
            try:
                n = 0
                while not (r := w.step({"acts": [], "n": 50}))["stoppages"]:
                    n += 50
                    assert n < 3000, "the practice player's trial did not end"
                acts = r["practice_player"]["acts"]
                assert acts >= 3 and r["practice_player"]["refused"] == 0 and r["practice_player"]["faults"] == 0, r["practice_player"]
                assert w.m.trials[0]["bib"] == 1 and w.m.on_turn("A")
                p = w.pp.players[(w.pp_world, "B")]
                (s, d), true = p.log[0]["wind"], w.m.winds[0]
                est = (s * math.cos(math.radians(d)), s * math.sin(math.radians(d)))
                assert math.hypot(est[0] - true[0], est[1] - true[1]) < 2.0, (est, true)
                r = w.step({"acts": [], "n": 50})
                assert r["practice_player"]["acts"] == acts                    # nothing on the player's trial
            finally:
                w.close()
    finally:
        _pp_off()


def test_practice_final_alone_ends_with_its_marks():
    """A final alone: six trials of the player (here: no throw, the trial's minute runs out), then over, no winner."""
    from core.outcome import decide
    from kit.throwing.world import RATE_HZ, TRIAL_CAP_S
    m = SPORT.build(SPORT.practice_config(SINGLE, "A", "none", 3, None))
    for _ in range(6):
        assert m.on_turn("A")
        m.W.steps = int(TRIAL_CAP_S * RATE_HZ)    # the trial's minute is over: a trial without a release
        while m.phase().state == "playing":
            m.step()
        m.resume()
    assert m.phase().state == FINISHED and m.scores() == {"A": 0.0}
    o = decide(m, None, None, ["A"], lambda s: s)
    assert o.solo and o.winner is None and np.isfinite(m.continuous_score()["A"])


# ------------------------------------------------------------------------------- mode strong: its own side's truth only
TRUTH_KEYS = {"practice_truth", "truth", "jitter", "jitter_s", "jitters", "wind", "winds"}


def _keys(x) -> set:
    """Every key of a nested observation."""
    if isinstance(x, dict):
        return set(x) | {k for v in x.values() for k in _keys(v)}
    if isinstance(x, list):
        return {k for v in x for k in _keys(v)}
    return set()


def test_player_seat_never_reads_the_truth():
    """C3.3, D1.2: the player's seat reads no wind and no timing error, in the match and in every practice world (opponent
    none, practice_player in both modes; self is refused); only the practice player's robot, on its own trial against the
    player in mode strong, reads its own side's truth (body.practice_truth: the round's wind, its own timing error)."""
    match = SPORT.match(SPORT.ev, SINGLE)
    assert not _keys(match.observe("A")) & TRUTH_KEYS
    assert "practice_player" not in seat_spec(SPORT, SINGLE, "A", plugin=PLUGIN)
    alone = SPORT.build(SPORT.practice_config(SINGLE, "A", "none", 3, None))
    assert not _keys(alone.observe("A")) & TRUTH_KEYS
    with _raises(Refused):
        SPORT.practice_config(SINGLE, "A", "self", 3, None)
    with _raises(Refused):
        SPORT.practice_config(SINGLE, "A", "none", 3, {"practice_player": "l1"})
    for mode, first in (("strong", "you"), ("strong", "opponent"), ("l1", "opponent")):
        cfg = SPORT.practice_config(SINGLE, "A", "practice_player", 3, {"practice_player": mode}, first=first)
        assert "practice_player" not in seat_spec(SPORT, cfg, "A", plugin=PLUGIN)
        assert seat_spec(SPORT, cfg, "B", plugin=PLUGIN)["practice_player"] == {"mode": mode}
        m = SPORT.build(cfg)
        assert not _keys(m.observe("A")) & TRUTH_KEYS, (mode, first)
        truth = (m.observe("B")["body"]).get("practice_truth")
        if mode == "strong" and first == "opponent":          # its own trial: the round's wind, its own timing error
            rnd, bib = m.current
            wind, jitter = m.conditions(rnd, bib)
            assert truth == {"wind": [round(float(w), 4) for w in wind[:2]], "jitter_s": round(float(jitter), 6)}
        else:
            assert truth is None, (mode, first)


def test_strong_practice_player_cancels_its_timing_error():
    """Mode strong: on its trial it throws in the round's true wind, its release sent its own timing error earlier."""
    partner = _partner()
    cfg = SPORT.practice_config(SINGLE, "A", "practice_player", 3, None, first="opponent")
    p = partner.Partner(seat_spec(SPORT, cfg, "B", plugin=PLUGIN), "B", 3)
    assert isinstance(p, partner.Strong)
    st = {"round": 1, "step": 0, "trial": {"yours": True}, "standings": [],
          "body": {"last_release": None, "practice_truth": {"wind": [1.5, -0.5], "jitter_s": 0.004}}}
    first = p.act({"state": st, "observation": {}})
    assert first == p.stance(p.pick) and p.log[-1] == {"round": 1, "wind": [1.5, -0.5], "jitter_s": 0.004,
                                                         "pick": p.pick}
    parts = [x for x in (p.act({"state": st}) for _ in range(8)) if x]
    rel = [x for x in parts if x["release_s"] >= 0]
    rows, speeds, release_s = p.motion[p.pick]
    assert len(rel) == 1 and abs(rel[0]["release_s"] + (rel[0]["k0"] - parts[0]["k0"]) / partner.RATE
                                  - (release_s - 0.004)) < 1e-6
