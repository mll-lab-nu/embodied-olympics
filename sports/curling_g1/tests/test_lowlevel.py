"""curling_g1's tests of the low level (Agent as Robotics Engineer; framework/skilleval/README.md, sport.toml [modes.low]): every
hidden API-test request feasible (with the B9 test, test_delivery.py), the toolkit (the manifest, the seat's models
made from the simulator's delivery, the rehearsal that runs a deliver command bit for bit as the match does), the
hidden API-test requests, the skill's view in the competition test. Run alone (the sport's image):
python3 -m skilleval.runtest sports/curling_g1/plugin.py TEST_NAME."""
import ast
import importlib.util
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SIMULATOR = {"plugin", "curling", "duel_core", "delivery", "skill", "builtin_players", "refcheck", "render", "grade",
             "core", "kit", "skilleval", "evaluator"}


def _toml():
    return tomllib.loads((HERE / "sport.toml").read_text())


def _module(name, rel):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / rel)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def _evaluator():
    return _module("curling_g1_lowlevel_evaluator", "lowlevel/evaluator.py")


def _imports(path):
    tree = ast.parse(Path(path).read_text())
    out = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    return out | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}


def _cases(which):
    from skilleval import cases as C
    cs = _toml()["modes"]["low"]["cases"]
    return C.load(HERE / cs[which])


# ------------------------------------------------------------------ feasibility (robot and mode rule 2, with B9)
def test_every_hidden_request_is_feasible():
    """Robot and mode rule 2 with the B9 test (test_delivery.py: the corners of the ranges): every hidden API-test
    request is delivered by the platform's skill (an upper-bound player: it knows the true state) under the real
    limits, through the evaluator's api_case: a command the low level accepts, no fault, within the contract's
    tolerances (noiseless)."""
    from skilleval.sandbox import InProcessSkill
    from skill_api import THROW
    ev = _evaluator()
    plat = InProcessSkill(ev.platform(), context={"spec": ev.skill_spec()})
    for case in _cases("hidden"):
        got = ev.api_case(case, plat)
        assert THROW.judge(got)["success"], (case["id"], case["request"], got)


# ------------------------------------------------------------------ the toolkit
def test_the_players_robot_model_is_the_sports():
    """seat/delivery.xml, robot_only.xml and slide.json are what lowlevel/seat.py makes from the simulator's delivery
    now (python3 sports/curling_g1/lowlevel/seat.py rewrites them; then refresh the manifest's sha256)."""
    seat = _module("curling_g1_lowlevel_seat", "lowlevel/seat.py")
    for name, text in seat.models().items():
        assert (HERE / "seat" / name).read_text() == text, name


def test_exploit_toolkit_rehearses_the_delivery_exactly():
    """The low level's toolkit holds the simulator's own delivery: lib/slide.py with delivery.xml and slide.json (and
    the robot library beside them) runs a deliver command in a player's own MuJoCo exactly as the match does, bit for
    bit: the release state, the faults, the sample times of the sensor log, the self-collision records and the whole
    physical state at the end (every joint's position and speed, robot and stone), for plans with a handle turn (the
    reference skill's), the pose held, a plan that throws the robot over and one that swings the forearm into the
    handle while it is held; and the plan check refuses what the match's refuses, with the same reasons. The sensor values themselves are not
    compared (the match may add sensor noise to them; the physics underneath is this state)."""
    import numpy as np
    import delivery as D
    slide = _module("curling_g1_seat_slide", "seat/lib/slide.py")
    ref = _module("curling_g1_reference_throw", "lowlevel/reference/throw.py")
    dl, rh = D.shared(), slide.Rehearsal()
    over = np.tile(np.array(slide.K["pose_targets"]), (60, 1))     # the left palm lifted off the ice: a fall
    over[:, 3] = np.clip(over[:, 3] - np.minimum(np.arange(1, 61) * 0.05, 1.5), rh.A.lo[3], rh.A.hi[3])
    twist = np.tile(np.array(slide.K["pose_targets"]), (60, 1))    # the waist twisted: the forearm hits the handle
    twist[:, 0] = np.maximum(twist[:, 0] - np.arange(1, 61) * rh.drive.speed[0] * 0.006, rh.A.lo[0])
    twist[:, 1] = np.maximum(twist[:, 1] - np.arange(1, 61) * rh.drive.speed[1] * 0.006, rh.A.lo[1])
    cmds = [ref.throw(2.25, 1.3, "ccw"), ref.throw(1.2, -3.0, "cw"),
            {"type": "deliver", "push_off": 3.0, "angle": -2.0, "start_x": 0.03},
            {"type": "deliver", "push_off": 2.0, "angle": 0.0, "plan": {"k0": 10, "rows": over.round(6).tolist()}},
            {"type": "deliver", "push_off": 2.45, "angle": 0.0, "plan": {"k0": 20, "rows": twist.round(6).tolist()}}]
    for cmd in cmds:
        plan = cmd.get("plan") or {}
        args = (cmd["push_off"], cmd["angle"], plan.get("rows"), plan.get("k0", 0), cmd.get("start_x", 0.0))
        cut = dl.cut_s(cmd["push_off"], cmd["angle"])
        a = dl.run(*args[:2], rows=args[2], k0=args[3], start_x=args[4], log_s=cut)
        b = rh.run(*args, log_s=cut)
        for k in ("x", "y", "vx", "vy", "omega", "t_release", "speed", "direction_deg", "spin", "released", "fault",
                  "fell", "fell_t", "touched_stone", "touched_t", "log_self_collisions", "self_collisions"):
            assert a[k] == b[k], (cmd["push_off"], cmd["angle"], k, a[k], b[k])
        assert [s["t"] for s in a["log"]] == [s["t"] for s in b["log"]], (cmd["push_off"], cmd["angle"])
        for k in ("time", "qpos", "qvel"):
            assert np.array_equal(getattr(dl.d, k), getattr(rh.d, k)), (cmd["push_off"], cmd["angle"], k)
    pose = list(slide.K["pose_targets"])                          # the match's plan check, refusals included
    for rows, k0 in (([pose], 0), ([[10 ** 400] + pose[1:]], 0), ([pose[:16]], 0), ([pose], 1.5), ("rows", 0)):
        assert rh.check_plan(rows, k0) == dl.check_plan(rows, k0), (str(rows)[:40], k0)


def test_exploit_toolkit_is_the_manifest():
    """The manifest's schema and sha256 hold, the two-mode declaration's cross-checks pass, and the seat's code
    imports nothing of the simulator: the rehearsal (lib/slide.py) only numpy, mujoco and the robot library, the
    reference skill (built from the toolkit alone) only the standard library, numpy and mujoco. The manifest's tool
    paths are repository paths (../../bodies from sports/curling_g1), so its checks run in the repository only (and in
    CI: tools/ci/check-skilleval.py); the sport image's /srv/sport has no ../../bodies."""
    from skilleval import declare, toolkit
    if HERE.parent.name == "sports":
        assert toolkit.problems(HERE / "seat" / "toolkit.toml", "curling_g1", "low") == []
        rows = declare.check("curling_g1", _toml(), HERE)
        assert all(ok for _, ok, _ in rows), [r for r in rows if not r[1]]
    assert _imports(HERE / "seat" / "lib" / "slide.py") <= {"__future__", "json", "math", "sys", "pathlib", "types",
                                                            "mujoco", "numpy", "bodies"}
    for f in ("throw.py", "make_data.py"):
        imps = _imports(HERE / "lowlevel" / "reference" / f)
        assert not imps & SIMULATOR, (f, imps & SIMULATOR)
    assert _imports(HERE / "lowlevel" / "boundary" / "throw.py") == set()


def test_exploit_hidden_cases_stay_in_the_simulator():
    """The API test's hidden requests stay on the simulator side: the seat gets only the public practice requests
    (request and our errors; no state, no seed), hidden and public are disjoint, every request is valid."""
    from skilleval import cases as C
    from skill_api import THROW
    d = _toml()
    cs = d["modes"]["low"]["cases"]
    hidden, public = _cases("hidden"), _cases("public")
    assert C.problems(hidden, public, THROW) == []
    seat = d["seat"]["low"]["files"]
    assert seat[cs["practice_path"]] == cs["public"]
    forbidden = tomllib.loads((HERE / "seat" / "toolkit.toml").read_text())["forbidden"]["modules"]
    for src in seat.values():
        assert not any(b == src or b.startswith(src.rstrip("/") + "/") for b in [cs["hidden"], *forbidden]), src


def test_exploit_skill_sees_only_the_observation():
    """The competition test's skill call (skilleval.layer.SkillLayer through evaluator.CompetitionLayer) gets the seat's
    whitelisted observation as `state` (no stone coordinates, no ice scale, no release); its answer goes through the
    low level's own parse; a call that fails lowers to no push-off (the stone never reaches the release line) and is
    counted."""
    from core.spec import whitelist
    from core.sport import parse_action
    from skilleval.sandbox import InProcessSkill
    ev = _evaluator()
    P = sys.modules["plugin"]
    seen = []

    class Rec:
        def throw(self, speed, angle, spin, *, state=None, spec=None):
            seen.append(state)
            return {"type": "deliver", "push_off": 2.0, "angle": 0.0}

    class Bad:
        def throw(self, speed, angle, spin, *, state=None, spec=None):
            return {"type": "deliver", "push_off": 9.0, "angle": 0.0}

    m = P.SPORT.build(ev.cfg(1, "high", fmt="duel"))
    seat = m.to_move()
    body = {"type": "throw", "speed": 2.2, "angle": 0.5, "spin": "ccw"}
    allowed = whitelist(ev.DECL)
    layer = ev.CompetitionLayer(InProcessSkill(Rec()))
    low, info = layer.lower(seat, parse_action(layer, seat, body, m, {}), None, m)
    assert low["type"] == "deliver" and low["push_off"] == 2.0 and info == {"skill": "throw"}
    assert seen and set(seen[0]) <= set(allowed), set(seen[0]) - set(allowed)
    text = repr(seen[0])
    assert "kd" not in seen[0] and repr(m.g.kd) not in text
    bad = ev.CompetitionLayer(InProcessSkill(Bad()))
    low, info = bad.lower(seat, parse_action(bad, seat, body, m, {}), None, m)
    assert low["push_off"] == 0.0 and info == {"skill_failed": True} and len(bad.failures) == 1


# ------------------------------------------------------------------ the skill in the loop
def test_exploit_skill_in_the_loop():
    """E21: with the seat's skill in the loop (RCB_SKILL_INLOOP_A, framework/skilleval/inloop.py, plugin.SkillInLoop) a deliver
    sent directly is refused (409) and a malformed throw call too (400); a throw call is lowered by the seat's own
    throw.py (the reference skill: exactly its command, through the low level's parse), logged with the sha256 of its
    files, with the chess clocks of the act, and its reply is the throw's (your_throw, your_delivery) plus the call's
    record; the skill gets the API test's spec; a skill that raises or answers an invalid command delivers nothing (the
    noop = the competition test's fallback: no push-off, the stone leaves play, the turn passes). Without the
    environment the low level is the plain DeliverLayer."""
    import json
    import os
    import tempfile
    from core.sport import Refused, parse_action
    from skilleval.inloop import files_sha
    ev = _evaluator()
    P = sys.modules["plugin"]
    ref = _module("curling_g1_reference_throw", "lowlevel/reference/throw.py")
    keys = ("RCB_SKILL_INLOOP_A", "RCB_SKILL_INLOOP_B", "RCB_SKILL_INLOOP", "RCB_SKILL_INLOOP_LOG",
            "RCB_SKILL_INLOOP_TIMING")
    saved = {k: os.environ.pop(k, None) for k in keys}
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    for name, body in (("broken", "    raise RuntimeError('no')\n"),
                       ("bad", "    return {'type': 'deliver', 'push_off': 9.0, 'angle': 0.0}\n")):
        (root / name).mkdir()
        (root / name / "throw.py").write_text(f"def throw(speed, angle, spin, *, state, spec):\n{body}")
    cfg = ev.cfg(1, "low", fmt="duel")                   # seed 1: A throws first
    req = {"type": "throw", "speed": 2.2, "angle": 0.5, "spin": "ccw"}
    ctx = {"clock_left_s": {"A": 3000.5, "B": 3100.0}}
    try:
        assert type(P.Curling().action_layer("low")) is P.DeliverLayer
        api_spec = ev.skill_spec()                       # the API test's (no skill in the loop there)
        os.environ["RCB_SKILL_INLOOP_LOG"] = str(root)
        os.environ["RCB_SKILL_INLOOP_TIMING"] = "wall"   # the generated tasks' default: the sport runs it "free"
        for skill in (HERE / "lowlevel" / "reference", root / "broken", root / "bad"):
            os.environ["RCB_SKILL_INLOOP_A"] = str(skill)
            sport = P.Curling()                          # the layer is built once per sport object
            low = sport.action_layer("low")
            assert isinstance(low, P.SkillInLoop) and type(sport.action_layer("high")) is P.ThrowLayer
            m = sport.build(cfg)
            for body, code in (({"type": "deliver", "push_off": 2.0, "angle": 0.0}, 409), ({**req, "x": 1}, 400),
                               ({**req, "speed": 3.3}, 400)):
                try:
                    parse_action(low, "A", body, m, ctx)
                    raise AssertionError(f"{body} passed")
                except Refused as r:
                    assert r.code == code, (body, r.code, str(r))
            cmd = parse_action(low, "A", req, m, ctx)
            got, info = low.lower("A", cmd, None, m)
            assert got["clock_left_s"] == ctx["clock_left_s"]
            if skill.name == "reference":
                assert {k: v for k, v in low.loops["A"].host.spec.items() if k != "timing"} == api_spec
                assert info["ok"] and info["sha256"] == files_sha(skill)
                assert got == {**P.parse_deliver(ref.throw(2.2, 0.5, "ccw")), "clock_left_s": ctx["clock_left_s"]}
                rep = low.reply("A", cmd, {**m.apply("A", got), **info}, m)
                assert rep["accepted"] == {k: req[k] for k in ("speed", "angle", "spin")}
                assert rep["your_throw"]["your_command"]["push_off"] == got["push_off"] and rep["your_delivery"]
                assert rep["skill"]["ok"] and rep["skill"]["sha256"] == info["sha256"]
                calls = [json.loads(x) for x in (root / "inloop_A.jsonl").read_text().splitlines()]
                assert [c["sha256"] for c in calls if c["op"] == "call"] == [info["sha256"]]
            else:
                assert info["skill_failed"] and got == {**P.parse_deliver(ev.NO_THROW), "clock_left_s": ctx["clock_left_s"]}
                before = [(s["id"], s["x"], s["y"]) for s in m.g.sheet.stones]
                m.apply("A", got)
                r = m.g.log[-1]
                assert r["removed"] == [[r["sid"], P.DV.FAULT_NO_RELEASE]], r["removed"]
                assert [(s["id"], s["x"], s["y"]) for s in m.g.sheet.stones] == before and m.to_move() == "B"
            low.close()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        tmp.cleanup()
