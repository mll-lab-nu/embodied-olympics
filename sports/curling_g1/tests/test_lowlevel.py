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
FRAMEWORK = HERE.parents[1] / "framework"       # skilleval: the repository's (tools/ci/runner/sport_tests.sh puts only
if FRAMEWORK.is_dir() and str(FRAMEWORK) not in sys.path:   # the checkout and the sport on PYTHONPATH)
    sys.path.insert(0, str(FRAMEWORK))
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


def _hidden_here() -> bool:
    """The hidden API-test requests are in this checkout: they are withheld from the public release (sportlib
    HIDDEN_WITHDRAWN), so a release clone holds only the public practice file."""
    return (HERE / _toml()["modes"]["low"]["cases"]["hidden"]).is_file()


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
    for case in _cases("hidden" if _hidden_here() else "public"):   # withheld from the public release: its public
        #                                                              cases (as billiards_g1 and javelin do)
        got = ev.api_case(case, plat)
        assert THROW.judge(got)["success"], (case["id"], case["request"], got)


# ------------------------------------------------------------------ the toolkit
def test_the_players_robot_model_is_the_sports():
    """seat/delivery.xml, robot_only.xml and slide.json are what lowlevel/seat.py makes from the simulator's delivery
    now (python3 sports/curling_g1/lowlevel/seat.py rewrites them; then refresh the manifest's sha256)."""
    seat = _module("curling_g1_lowlevel_seat", "lowlevel/seat.py")
    for name, text in seat.models().items():
        assert (HERE / "seat" / name).read_text() == text, name


def test_the_practice_trees_delivery_is_the_matchs():
    """A practice tree has no slide_pose.json (sport.toml [package] private_official: it holds the platform skill's
    side table); its delivery is built from the seat's toolkit files (delivery.seat_pose) and runs a deliver command
    bit for bit as the match's: the start state, the turn and lift tables, whole deliveries with the sensor noise
    (the pose held; the platform skill's handle turns and its lift off the handle after the release)."""
    import json
    import numpy as np
    import delivery as D
    import skill as K
    full, seat = D.shared(), D.Delivery(pose=D.seat_pose())
    for a in ("q_start", "pose_row", "turn", "lift"):
        assert np.array_equal(getattr(full, a), getattr(seat, a)), a
    assert seat.side is None and full.r0 == seat.r0 and np.array_equal(full.m.eq_data, seat.m.eq_data)
    dump = lambda r: json.dumps(r, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else repr(o))
    for cmd in ({"accel": D.push_rows(2.6), "angle": 2.0, "release_s": 3.5}, K.command(2.2, 1.0, "ccw"),
                K.command(2.9, -2.0, "cw")):
        assert dump(full.deliver(cmd, (0.003, -0.01), sensor_key=(7, 3))) == dump(
            seat.deliver(cmd, (0.003, -0.01), sensor_key=(7, 3))), cmd


def test_exploit_toolkit_rehearses_the_delivery_exactly():
    """The low level's toolkit holds the simulator's own delivery: lib/slide.py with delivery.xml and slide.json (and
    the robot library beside them) runs a deliver command in a player's own MuJoCo exactly as the match does, bit for
    bit: the release state, the faults, the sample times of the sensor log, the self-collision records and the whole
    physical state at the end (every joint's position and speed, robot and stone), for plans with a handle turn (the
    reference skill's, with its gravity feed-forward and lift off the handle), the pose held, a slow push at a
    lower acceleration, a plan at its own gains, a plan that throws the robot over and one that swings the forearm
    into the handle while it is held, and a release too late for the hog line; and the plan and push checks refuse
    what the match's refuse, with the same reasons. The sensor values themselves are not compared (the match may add
    sensor noise to them; the physics underneath is this state)."""
    import numpy as np
    import delivery as D
    slide = _module("curling_g1_seat_slide", "seat/lib/slide.py")
    ref = _module("curling_g1_reference_throw", "lowlevel/reference/throw.py")
    dl, rh = D.shared(), slide.Rehearsal()
    over = np.tile(np.array(slide.K["pose_targets"]), (60, 1))     # the left palm lifted off the ice: a fall
    over[:, 3] = np.clip(over[:, 3] - np.minimum(np.arange(1, 61) * 0.05, 1.5), rh.A.lo[3], rh.A.hi[3])
    twist = np.tile(np.array(slide.K["pose_targets"]), (60, 1))    # the waist twisted: the forearm hits the handle
    twist[:, 0] = np.maximum(twist[:, 0] - np.arange(1, 61) * rh.drive.row_speed[0] * 0.006, rh.A.lo[0])
    twist[:, 1] = np.maximum(twist[:, 1] - np.arange(1, 61) * rh.drive.row_speed[1] * 0.006, rh.A.lo[1])
    still = [list(slide.K["pose_targets"])] * 40
    cmds = [ref.throw(2.25, 1.3, "ccw"), ref.throw(1.2, -3.0, "cw"),
            {"type": "deliver", "accel": D.push_rows(3.0), "angle": -2.0, "start_x": 0.03, "release_s": 2.9},
            {"type": "deliver", "accel": [3.0] * 25, "angle": 0.5, "release_s": 3.5},             # a slower push
            {"type": "deliver", "accel": D.push_rows(2.6), "angle": 1.0, "release_s": 3.4,          # its own gains
             "plan": {"k0": 5, "rows": still, "kp": 150.0, "kd": [3.0] * 17, "tau": rh.gravity_tau(still)}},
            {"type": "deliver", "accel": D.push_rows(3.0), "angle": 1.0, "release_s": 4.5},         # past the hog line
            {"type": "deliver", "accel": D.push_rows(2.0), "angle": 0.0, "release_s": 4.0,
             "plan": {"k0": 10, "rows": over.round(6).tolist()}},
            {"type": "deliver", "accel": D.push_rows(2.45), "angle": 0.0, "release_s": 3.0,
             "plan": {"k0": 20, "rows": twist.round(6).tolist()}}]
    faults = set()
    for cmd in cmds:
        plan = cmd.get("plan") or {}
        kw = dict(rows=plan.get("rows"), k0=plan.get("k0", 0), start_x=cmd.get("start_x", 0.0),
                  **{g: plan[g] for g in ("kp", "kd", "tau") if g in plan})
        what = (D.push_speed(cmd["accel"]), cmd["angle"])
        cut = dl.cut_s(cmd["accel"], cmd["angle"], cmd["release_s"])
        assert cut == rh.cut_s(cmd["accel"], cmd["angle"], cmd["release_s"])
        a = dl.run(cmd["accel"], cmd["angle"], **kw, release_s=cmd["release_s"], log_s=cut)
        b = rh.run(cmd["accel"], cmd["angle"], **kw, release_s=cmd["release_s"], log_s=cut)
        faults.add(a["fault"])
        for k in ("x", "y", "vx", "vy", "omega", "t_release", "speed", "direction_deg", "spin", "released", "fault",
                  "fell", "fell_t", "touched_stone", "touched_t", "log_self_collisions", "self_collisions"):
            assert a[k] == b[k], (*what, k, a[k], b[k])
        assert [s["t"] for s in a["log"]] == [s["t"] for s in b["log"]], what
        for k in ("time", "qpos", "qvel"):
            assert np.array_equal(getattr(dl.d, k), getattr(rh.d, k)), (*what, k)
    assert faults == {None, D.FAULT_HOG, D.FAULT_FALL}, faults
    pose = list(slide.K["pose_targets"])                          # the match's plan check, refusals included
    for rows, k0, kw in (([pose], 0, {}), ([[10 ** 400] + pose[1:]], 0, {}), ([pose[:16]], 0, {}), ([pose], 1.5, {}),
                         ("rows", 0, {}), ([pose], 0, dict(kp=1e5)), ([pose], 0, dict(kd=[1.0] * 16)),
                         ([pose], 0, dict(tau=[[0.0] * 17] * 2)), ([pose], 0, dict(kp=100.0, tau=[[1.0] * 17]))):
        assert rh.check_plan(rows, k0, **kw) == dl.check_plan(rows, k0, **kw), (str(rows)[:40], k0, kw)
    for accel in ([], [9.2], [9.1] * 19, [1.0] * 33, [0.0], D.push_rows(3.45)):
        assert slide.check_push(accel) == D.check_push(accel), accel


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
        _sl = next((_p for _p in (HERE.parents[1] / "tools" / "skilleval_release.py",   # the release ships the
                                  HERE / "tests" / "skilleval_release.py") if _p.is_file()), None)   # public
        if _sl is not None:     # cases only: its rows as the release reads them (checkout, or a check's assembled sim)
            import importlib.util as _iu
            _sp = _iu.spec_from_file_location("_eo_skilleval_release", _sl)
            _m = _iu.module_from_spec(_sp)
            _sp.loader.exec_module(_m)
            rows = _m.skilleval_rows(rows, _toml(), HERE)
        assert all(ok for _, ok, _ in rows), [r for r in rows if not r[1]]
    assert _imports(HERE / "seat" / "lib" / "slide.py") <= {"__future__", "json", "math", "sys", "pathlib", "types",
                                                            "mujoco", "numpy", "bodies", "g1_hold"}
    assert _imports(HERE / "seat" / "lib" / "g1_hold.py") <= {"__future__", "numpy", "bodies"}
    for f in ("throw.py", "make_data.py"):
        imps = _imports(HERE / "lowlevel" / "reference" / f)
        assert not imps & SIMULATOR, (f, imps & SIMULATOR)
    assert _imports(HERE / "lowlevel" / "boundary" / "throw.py") == set()


def test_exploit_hidden_cases_stay_in_the_simulator():
    """The API test's hidden requests stay on the simulator side: the seat gets only the public practice requests
    (request and our errors; no state, no seed), hidden and public are disjoint, every request is valid. Where the
    hidden file is withheld (the public release) the disjointness has no object: the public file is checked alone, and
    the seat's files still never name the hidden path."""
    from skilleval import cases as C
    from skill_api import THROW
    d = _toml()
    cs = d["modes"]["low"]["cases"]
    public = _cases("public")
    if _hidden_here():
        assert C.problems(_cases("hidden"), public, THROW) == []
    else:          # withheld from the public release: the public file alone (unique ids, practice keys only, valid
        assert [x for x in C.problems([], public, THROW) if x != "no hidden case"] == []   # requests)
    seat = d["seat"]["low"]["files"]
    assert seat[cs["practice_path"]] == cs["public"]
    forbidden = tomllib.loads((HERE / "seat" / "toolkit.toml").read_text())["forbidden"]["modules"]
    for src in seat.values():
        assert not any(b == src or b.startswith(src.rstrip("/") + "/") for b in [cs["hidden"], *forbidden]), src


def test_exploit_skill_sees_only_the_observation():
    """The competition test's skill call (skilleval.layer.SkillLayer through evaluator.CompetitionLayer) gets the seat's
    whitelisted observation as `state` (no stone coordinates, no ice scale, no release); its answer goes through the
    low level's own parse; a call that fails lowers to no push (the stone never reaches the release line) and is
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
            return {"type": "deliver", "accel": [9.1] * 10 + [9.0], "angle": 0.0, "release_s": 3.0}

    class Bad:
        def throw(self, speed, angle, spin, *, state=None, spec=None):
            return {"type": "deliver", "accel": [20.0], "angle": 0.0, "release_s": 3.0}

    m = P.SPORT.build(ev.cfg(1, "high", fmt="duel"))
    seat = m.to_move()
    body = {"type": "throw", "speed": 2.2, "angle": 0.5, "spin": "ccw"}
    allowed = whitelist(ev.DECL)
    layer = ev.CompetitionLayer(InProcessSkill(Rec()))
    low, info = layer.lower(seat, parse_action(layer, seat, body, m, {}), None, m)
    assert low["type"] == "deliver" and low["accel"] == [9.1] * 10 + [9.0] and info == {"skill": "throw"}
    assert seen and set(seen[0]) <= set(allowed), set(seen[0]) - set(allowed)
    text = repr(seen[0])
    assert "kd" not in seen[0] and repr(m.g.kd) not in text
    bad = ev.CompetitionLayer(InProcessSkill(Bad()))
    low, info = bad.lower(seat, parse_action(bad, seat, body, m, {}), None, m)
    assert low["accel"] == [0.0] and info == {"skill_failed": True} and len(bad.failures) == 1


# ------------------------------------------------------------------ open robot control
def test_exploit_open_robot_control():
    """E21, open robot control (sport.toml [modes.low] official = "open", curling_g1-5): the low level is the plain
    DeliverLayer whatever RCB_SKILL_INLOOP_* says (no skill in the loop, no skill file needed): the seat's own deliver
    command, with or without a plan, is accepted on its turn and delivered, under the same checks (out of range or a bad
    plan: 400); a throw (the high level's act) is refused at the low level (400); the oracle (OpenReference) lowers the
    reference's throw by our toolkit-only reference skill in its own process into exactly that skill's command; the low
    /spec labels the throw contract an optional diagnostic, the high /spec does not."""
    import os
    from core.sport import Refused, parse_action
    ev = _evaluator()
    P = sys.modules["plugin"]
    bp = _module("builtin_players", "builtin_players.py")
    lo = _toml()["modes"]["low"]
    assert lo["official"] == "open" and "inloop" not in lo and lo["oracle_class"] == "builtin_players:OpenReference"
    assert not hasattr(P, "SkillInLoop") and not hasattr(P.Curling, "inloop_layer")
    saved = os.environ.get("RCB_SKILL_INLOOP_A")
    os.environ["RCB_SKILL_INLOOP_A"] = str(HERE / "lowlevel" / "reference")
    try:
        sport = P.Curling()
        low = sport.action_layer("low")
    finally:
        if saved is None:
            os.environ.pop("RCB_SKILL_INLOOP_A", None)
        else:
            os.environ["RCB_SKILL_INLOOP_A"] = saved
    assert type(low) is P.DeliverLayer and type(sport.action_layer("high")) is P.ThrowLayer
    cfg = ev.cfg(1, "low", fmt="duel")                   # seed 1: A throws first
    ctx = {"clock_left_s": {"A": 3000.5, "B": 3100.0}}
    m = sport.build(cfg)
    skill = bp._load_skill("throw", "test")             # our reference skill (lowlevel/reference), a library
    req = {"type": "throw", "speed": 2.2, "angle": 0.5, "spin": "ccw"}
    rows = skill.throw(2.2, 0.5, "ccw")["plan"]["rows"]
    go = {"type": "deliver", "accel": [9.1] * 13 + [5.0], "angle": 0.0, "release_s": 3.0}
    for body in (req, {**go, "accel": [9.2]}, {**go, "accel": [9.1] * 19}, {**go, "accel": 2.5},
                 {**go, "plan": {"k0": 0, "rows": [rows[0][:16]]}}, {**go, "plan": {"k0": 0, "rows": [[9.0] * 17]}},
                 {**go, "plan": {"k0": 0, "rows": rows[:1], "kp": -1.0}},
                 {**go, "plan": {"k0": 0, "rows": rows[:1], "tau": [[0.0] * 16]}},
                 {k: v for k, v in go.items() if k != "release_s"}):
        try:
            parse_action(low, "A", body, m, ctx)
            raise AssertionError(f"{body} passed")
        except Refused as r:
            assert r.code == 400, (body, r.code, str(r))

    class Fixed:                                         # a decision maker that always wants `req`
        def act(self, view):
            return dict(req)

        def review(self, reply):
            return ("fixed", "fixed")
    spec = ev.skill_spec()
    oracle = bp.OpenReference(spec, "A", 1, ref=Fixed())
    sent = oracle.act({"state": m.observe("A")})
    assert sent == skill.throw(2.2, 0.5, "ccw") and sent["plan"]["rows"]
    for seat, body in (("A", sent), ("B", {"type": "deliver", "accel": [9.1] * 14 + [3.6], "angle": -1.0,
                                           "release_s": 3.3})):
        assert m.to_move() == seat
        cmd = parse_action(low, seat, body, m, ctx)
        got, info = low.lower(seat, cmd, None, m)
        assert info == {} and got["clock_left_s"] == ctx["clock_left_s"]
        assert {k: v for k, v in got.items() if k != "clock_left_s"} == P.parse_deliver(body)
        rep = low.reply(seat, cmd, {**m.apply(seat, got), **info}, m)
        assert rep["your_throw"]["your_command"]["accel"] == body["accel"] and rep["your_delivery"]
        assert rep["your_delivery"]["fault"] is None, rep["your_delivery"]["fault"]
    high = P.Curling().spec(ev.cfg(1, "high", fmt="duel"), "A", m)["skill_contract"]
    assert "status" not in high and "optional diagnostic" in spec["skill_contract"]["status"]
