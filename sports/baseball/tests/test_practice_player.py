"""baseball's practice world (devworld.py: the configs, /set, the pitching machine, /truth), its practice player team
(practice_player/partner.py: the practice player's rule, a practice world it plays) and the private running policy (runner/: withheld from
the seat and the practice sandbox, identical to beach volleyball's copy). Run alone: pytest with framework on the
path (PYTHONPATH=framework python -m pytest sports/baseball/tests/test_practice_player.py)."""
import hashlib
import json
import math
import os
import re
import sys
import tomllib
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
PLUGIN = str(HERE / "plugin.py")
SINGLE = MatchConfig(sport="baseball", format="match", seats=("A",), seed=1, level=1, action_level="low")
DUEL = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
DECL = tomllib.loads((HERE / "sport.toml").read_text())
os.environ.setdefault("MUJOCO_GL", "egl")
SPORT = load_plugin(PLUGIN)                          # (the sport's directory on the path)
# the running policy's files as beach volleyball has them (v2: the beach-volleyball runner branch, commit 0a2887dc8
# sports/beachvolleyball/runner, iteration 4000): a deliberate copy until a shared private location exists (question 7)
RUNNER_SHA = {"runner.py": "34cdeaca4c000a057a4bf7c4a6ae6445027f941dbeff27cb23f18db480e5ffbb",
              "runner_g1.npz": "1443771a5262c525303aa907aa18e8998b239eded875f7a1cf18809ccc013d12",
              "__init__.py": "ba38bf4586b442eeac9b7319e53072d7ee74c7b2f747c2613800b70e330cb682"}


def world(cfg, seat, opponent, seed=3, scene=None):
    from core import practice
    return practice.PracticeWorld(PLUGIN, cfg, seat, opponent, seed, scene)


def step_to_ready(w, limit=3000):
    """Steps until a pitch is placed and not yet released (where /set takes a situation)."""
    for _ in range(limit // 10):
        if w.m.stage == "ready" and w.m.ump.released is None and (w.m.k - w.m.ump.k0) < 50:
            return
        w.step({"acts": [], "n": 10})
    raise AssertionError("no new placing")


def test_practice_config_no_scripted_team():
    """Every practice world is the duel's two sides without the scripted team; self only for a duel seat; an
    official opponent (a level) is refused."""
    sport = SPORT
    for cfg, seat in ((SINGLE, "A"), (DUEL, "B")):
        for opp in ("none", "practice_player") + (("self",) if cfg is DUEL else ()):
            c = sport.practice_config(cfg, seat, opp, 7, None)
            assert c.format == "duel" and c.seats == ("A", "B") and c.level is None and c.seed == 1_000_007
    for bad in ("L1", "L3", "opponent", "reference"):
        try:
            sport.practice_config(SINGLE, "A", bad, 0, None)
            raise AssertionError(f"{bad} must be refused")
        except Refused:
            pass
    try:
        sport.practice_config(SINGLE, "A", "self", 0, None)
        raise AssertionError("self is a duel seat's only")
    except Refused:
        pass
    assert sport.practice_seats(sport.practice_config(DUEL, "B", "self", 0, None), "B") == ("A", "B")
    assert sport.practice_seats(sport.practice_config(DUEL, "B", "practice_player", 0, None), "B") == ("B",)


def test_machine_and_situation():
    """Opponent none: the pitching machine pitches to the practising batter where /set aims it (no scatter: within
    3 cm of the aim); a situation moves the game (count, outs, runners, batter) and places the robots again; /set
    is refused once the pitch is released; /truth has the ball and every robot."""
    w = world(SINGLE, "A", "none")
    m, sport = w.m, w.sport
    assert m.scripted is None and m.batting() == "A"
    out = sport.practice_set(m, "A", {"situation": {"outs": 1, "balls": 2, "strikes": 1, "bases": [True, False, True],
                                                    "batter": "b3"},
                                      "pitch": {"speed": 9.5, "y": 0.1, "z": 0.45, "delay_s": 1.0}})
    assert out["situation"]["outs"] == 1 and out["situation"]["batter"] == "b3"
    assert out["situation"]["bases"]["1"] is not None and out["situation"]["bases"]["2"] is None
    robots = w.now()["robots"]
    assert set(robots) == {"b3", out["situation"]["bases"]["1"], out["situation"]["bases"]["3"]}
    for _ in range(30):
        w.step({"acts": [], "n": 10})
        if m.ump.info.get("cross") is not None:
            break
    y, z = m.ump.info["cross"]
    assert abs(y - 0.1) < 0.03 and abs(z - 0.45) < 0.03, m.ump.info
    try:
        sport.practice_set(m, "A", {"situation": {"outs": 0}})
        raise AssertionError("/set after the release must be refused")
    except Refused as e:
        assert e.code == 409
    t = sport.practice_truth(m, "A")
    assert len(t["ball"]["pos"]) == 3 and set(t["robots"]) == {"A", "B"} and len(t["robots"]["B"]) == 5
    w.close()


def test_practice_player_world_runs():
    """A practice world against the partner (PRACTICE_PLAYER_LOCAL: the practice player in this process, as core/practice_player.py's Local)
    runs a few hundred steps: the partner observes (images and the whitelisted state), acts at the low level
    without a refusal or a fault, and its pitcher pitches."""
    from core import taskspec
    sys.path.insert(0, str(HERE / "practice_player"))
    os.environ["PRACTICE_PLAYER_LOCAL"] = "partner:Partner"
    taskspec.reset()
    try:
        w = world(SINGLE, "A", "practice_player", scene={"first": "you"})
        assert w.mine == ("A",) and w.pp_seats == ("B",)
        r = None
        for _ in range(30):
            r = w.step({"acts": [], "n": 10})
        assert r["practice_player"]["acts"] >= 1 and r["practice_player"]["refused"] == 0 and r["practice_player"]["faults"] == 0, r["practice_player"]
        assert w.m.ump.released is not None or w.m.pitches, "the partner's pitcher has not pitched"
        # core 0.5.21: the practice world gives the match's delayed frames (step k - L's, none in a pitch's first L
        # steps, drawn at the practice player's image steps): look at its next image steps until one has a frame
        for _ in range(4):
            view = w.pp_view("B")
            if view["observation"].get("tiles"):
                break
            w.step({"acts": [], "n": w.pp_every})
        assert "game" in view["state"] and "robots" in view["state"] and view["observation"].get("tiles")
        w.close()
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()


def test_practice_truth_practice_player_only():
    """C3.3, D1.2 (11-02): practice_truth (sport.toml [devworld.practice_player] truth_state, plugin.py pp_truth) is in
    the practice player's observation only: never in the practising seat's (practice opponents none, practice_player,
    self), never in a match; the practice player's /spec names its mode (scene practice_player: strong | l1, opponent
    practice_player only), the seat's does not."""
    from core import taskspec
    assert DECL["devworld"]["practice_player"].get("truth_state") is True
    sys.path.insert(0, str(HERE / "practice_player"))
    os.environ["PRACTICE_PLAYER_LOCAL"] = "partner:Partner"
    taskspec.reset()
    try:
        for cfg, opp, scene in ((SINGLE, "none", None), (SINGLE, "practice_player", {"first": "you"}),
                                (DUEL, "self", None), (DUEL, "practice_player", {"practice_player": "l1"})):
            w = world(cfg, "A", opp, scene=scene)
            w.step({"acts": [], "n": 20})
            for s in w.mine:
                assert "practice_truth" not in json.dumps(w.state(s), default=str), (opp, s)
                assert "practice_player" not in SPORT.spec(w.cfg, s, w.m), (opp, s)
            if opp == "practice_player":
                pp = w.pp_seats[0]
                ball = w.pp_view(pp)["state"]["game"]["practice_truth"]["ball"]
                assert len(ball["pos"]) == 3 and len(ball["vel"]) == 3 and "held_by" in ball
                assert w.pp_spec(pp)["practice_player"]["mode"] == (scene or {}).get("practice_player", "strong")
            w.close()
        for bad in (("none", {"practice_player": "l1"}), ("practice_player", {"practice_player": "boss"})):
            try:
                world(SINGLE, "A", bad[0], scene=bad[1]).close()
                raise AssertionError(f"scene {bad} taken")
            except Refused:
                pass
    finally:
        os.environ.pop("PRACTICE_PLAYER_LOCAL", None)
        taskspec.reset()
    m = SPORT.build(DUEL)                                # a match: no seat observes the truth
    for _ in range(20):
        m.step()
    for s in ("A", "B"):
        assert "practice_truth" not in json.dumps(m.observe(s), default=str), s


def test_runner_private():
    """The running policy (runner/) is private_official: in no public group of [package], never in the seat's files
    ([seat.low] files), byte-identical to beach volleyball's copy."""
    sys.path.insert(0, str(REPO / "tools"))
    import gen_package
    man = gen_package.load_manifest(HERE, DECL)
    runner = {f: g for f, g in man["groups"].items() if f.startswith("runner/")}
    assert set(runner) >= {"runner/runner.py", "runner/runner_g1.npz"} and set(runner.values()) == {"private_official"}
    assert not gen_package.check_boundary(HERE, DECL)
    seat = DECL["seat"]["low"]["files"]
    assert not any("runner" in k or "runner" in v for k, v in seat.items())
    for f, want in RUNNER_SHA.items():
        assert hashlib.sha256((HERE / "runner" / f).read_bytes()).hexdigest() == want, f
    bv = REPO / "sports" / "beachvolleyball" / "runner"
    for f in RUNNER_SHA:
        if (bv / f).is_file():                       # beach volleyball's copy, where this checkout has it
            assert (bv / f).read_bytes() == (HERE / "runner" / f).read_bytes(), f
    pp = HERE / "practice_player"
    digests = {hashlib.sha256(p.read_bytes()).hexdigest() for p in pp.rglob("*") if p.is_file()}
    assert not digests & set(RUNNER_SHA.values()), "the practice player holds a copy of the running policy"


def test_machine_aim_solver():
    """The machine's aim (gravity and drag): its flight crosses the plate's middle plane where asked."""
    import devworld
    p0 = np.array([6.4, 0.25, 1.45])
    for speed, y, z in ((8.0, 0.0, 0.53), (9.0, -0.2, 0.4), (13.0, 0.2, 0.7)):
        v = devworld.aim(p0, speed, y, z)
        assert abs(np.linalg.norm(v) - speed) < 1e-6
        assert np.abs(devworld.cross(p0, v) - (y, z)).max() < 1e-3


def test_partner_reads_field_from_spec():
    """The partner takes every field dimension from /spec (field, zone), none of its own: it reads the bases as the
    field has them (field.BASE), and with the bases moved (13 m apart) and the plate's plane and the pitcher's place
    moved its runners head for the new bases and its zone and pitch corridor follow."""
    sys.path.insert(0, str(HERE / "practice_player"))
    import partner
    import field as F
    import world
    spec = {"field": DECL["spec"]["field"], "zone": DECL["spec"]["zone"], "cameras": [],
            "open_control": {"control_dt_s": world.DT}}
    p = partner.Partner(spec, "A", 1)
    for b in (1, 2, 3):
        assert np.allclose(p.field.bases[b], F.base_xy(b), atol=1e-3), (b, p.field.bases[b], F.base_xy(b))
    assert abs(p.field.zone_x - F.ZONE_X) < 1e-9 and abs(p.field.mound[0] - F.MOUND[0]) < 1e-9
    assert abs(p.field.zone[1] - F.ZONE_HI) < 1e-9
    assert p.field.fence == F.FENCE and p.field.backstop == F.BACKSTOP     # its ball gates (Field.x_in)
    r, k = 13.0 / math.sqrt(2), F.BAG / math.sqrt(2)
    new = {"first": (round(r, 3), round(-r + k, 3)), "second": (round(2 * r, 3), 0),
           "third": (round(r, 3), round(r - k, 3))}
    moved = spec["field"]
    for name, (x, y) in new.items():
        moved, n = re.subn(rf"{name} \([-0-9.]+, [-0-9.]+\)", f"{name} ({x}, {y})", moved)
        assert n == 1, name
    moved, n1 = re.subn(r"strike zone's plane\) at x = [0-9.]+", "strike zone's plane) at x = 0.25", moved)
    moved, n2 = re.subn(r"pitcher placed at x = [0-9.]+", "pitcher placed at x = 6.0", moved)
    assert n1 == n2 == 1
    q = partner.Partner({**spec, "field": moved}, "A", 1)
    assert q.field.bases[1] == new["first"] and q.field.bases[2] == (new["second"][0], 0.0)
    assert q.field.zone_x == 0.25 and q.field.mound == (6.0, 0.0) and q.field.bases[4] == (0.25, 0.0)
    g = {"phase": "live", "batted": "air", "runners": [{"name": "b1", "base": 0, "forced": True, "on_base": False,
                                                        "must_retouch": False}]}
    robots = {"b1": {"x": 0.15, "y": 0.47, "yaw": -1.57, "fallen": False, "walk": [0.0, 0.0, 0.0],
                     "pelvis_quat": [1.0, 0.0, 0.0, 0.0], "pelvis_gyro": [0.0, 0.0, 0.0], "joints": [0.0] * 29,
                     "joint_speeds": [0.0] * 29, "targets": [0.0] * 29}}
    q.running(g, robots)
    assert q.goals["b1"][:2] == new["first"]
    act = q.steer(robots)[0]                          # running: its own leg policy's 12 targets (+ the upper body)
    import lowcmd
    rows = np.atleast_2d(act["q"])                    # (mode strong: rows, each within the continuity limit)
    assert act["type"] == "joints" and act["entity"] == "b1" and rows.shape[1] == 29
    assert 1 <= rows.shape[0] <= lowcmd.MAX_ROWS


def test_machine_scatter():
    """The machine's direction noise (pitch.scatter): turned() moves the elevation and heading by the given angles,
    the speed kept; a pitch with scatter on leaves the aim (drawn from the fielding side's stream)."""
    import devworld
    v = np.array([-9.0, 0.3, 1.2])
    u = devworld.turned(v, 0.01, -0.02)
    el = lambda a: math.asin(a[2] / np.linalg.norm(a))   # noqa: E731
    az = lambda a: math.atan2(a[1], a[0])                # noqa: E731
    assert abs(np.linalg.norm(u) - np.linalg.norm(v)) < 1e-9
    assert abs(el(u) - el(v) - 0.01) < 1e-9 and abs(az(u) - az(v) + 0.02) < 1e-9
    w = world(SINGLE, "A", "none")
    m, sport = w.m, w.sport
    try:
        sport.practice_set(m, "A", {"pitch": {"scatter": 9}})
        raise AssertionError("a sigma beyond 5 deg must be refused")
    except Refused as e:
        assert "scatter" in str(e), e
    out = sport.practice_set(m, "A", {"pitch": {"speed": 9.0, "y": 0.0, "z": 0.53, "delay_s": 1.0, "scatter": 3.0}})
    assert out["machine"]["scatter"] == 3.0
    for _ in range(30):
        w.step({"acts": [], "n": 10})
        if m.ump.info.get("cross") is not None:
            break
    y, z = m.ump.info["cross"]
    assert 0.003 < math.hypot(y, z - 0.53) < 1.5, m.ump.info
    w.close()
