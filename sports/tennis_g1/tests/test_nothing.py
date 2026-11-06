"""tennis_g1-7 (B5): nothing is given for a seat's robot (sim/nothing.py, folded into plugin.py): the seat's walk act
refused and offered nowhere, no walker for its robot, every placement holding every joint at the interface's DEFAULT
gains only (under which the placed G1 falls); the platform's robot and the practice player's keep their walker.
(The tests of the GPU nothing-given test's wrapper, tools/test_only/test_tennis_g1_nothing.py on the test branches.)

Run from the repository root with MuJoCo 3.3.7 (as the sport tests), -s to see the measurements. It assembles the
sport's simulator directory (tools/sportlib.py) into a temporary directory and loads its plugin as the match service
does (core.episode.load_plugin)."""
from __future__ import annotations

import math
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SECONDS = 10.0
DEFAULT_LEG_KP = [100.0, 100.0, 100.0, 150.0, 40.0, 40.0]


_SIM: dict = {}


def _sim():
    """The assembled simulator's sport, once per process (no test framework needed: core/testkit.py imports these
    files in the image)."""
    if _SIM:
        return _SIM
    sys.path.insert(0, str(REPO / "tools"))
    import sportlib
    tmp = Path(tempfile.mkdtemp(prefix="nothing-"))
    out = sportlib.assemble_sim("tennis_g1", tmp / "sim")
    sys.path.insert(0, str(out))
    from core.episode import load_plugin
    from core.sport import MatchConfig, Refused
    sport = load_plugin(str(out / "sport" / "plugin.py"))
    import plugin as base
    import g1world as GW
    import nothing as W
    _SIM.update({"sport": sport, "base": base, "GW": GW, "W": W, "MatchConfig": MatchConfig, "Refused": Refused,
                 "tmp": tmp})
    return _SIM


def _raises(exc, fn):
    try:
        fn()
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} not raised")


def _match(S, fmt="match", only_a=False, level=2):
    seats = ("A",) if fmt == "match" else ("A", "B")
    cfg = S["MatchConfig"](sport="tennis_g1", format=fmt, seats=seats, seed=1, first="A",
                           level=level if fmt == "match" else None, action_level="low",
                           params={"walk_off_seats": ["A"]} if only_a else {})
    return cfg, S["sport"].build(cfg)


def _upright(m, R):
    root = m.g.d.qpos[R.root_q:R.root_q + 7]
    w, x, y, z = root[3:7]
    upz = 1.0 - 2.0 * (x * x + y * y)
    return float(root[2]), math.degrees(math.acos(max(-1.0, min(1.0, upz))))


def _stiff(S, R):
    """One stiff row: every joint at the ready pose, legs kp 400 / kd 8, waist and arms at the default gains."""
    kp, kd = R.arb.open_kp.copy(), R.arb.open_kd.copy()
    kp[:12], kd[:12] = 400.0, 8.0
    return {"type": "joints", "q": S["GW"].READY_Q.tolist(), "kp": kp.tolist(), "kd": kd.tolist()}


def _run_duel(S, stiff: bool):
    """A in the duel world (A nothing-given, B on its walker): SECONDS of control steps, A idle or one stiff row at
    the first step. Returns (min pelvis z, max tilt deg, fallen, time of the fall)."""
    cfg, m = _match(S, "duel", only_a=True)
    L = S["sport"].action_layer("low")
    R = m.g.W.robots["A"]
    if stiff:
        assert "rejected" not in m.apply("A", L.parse("A", _stiff(S, R), m, {}))
    zmin, tmax, t_fall = 9.0, 0.0, None
    for k in range(int(round(SECONDS / S["GW"].CONTROL_DT))):
        m.step()
        z, tl = _upright(m, R)
        zmin, tmax = min(zmin, z), max(tmax, tl)
        if R.fallen and t_fall is None:
            t_fall = (k + 1) * S["GW"].CONTROL_DT
            break
    assert R.arb.walker_usage()["walker_steps"] == 0 and R.arb.owner["legs"] == "plan"
    return zmin, tmax, R.fallen, t_fall


def test_placement_default_gains_no_walker():
    sim = _sim()
    S = sim
    cfg, m = _match(S)
    R = m.g.W.robots["A"]
    arb = R.arb
    kp, kd = S["W"].hold_gains(arb)
    assert dict(arb.owner) == {"legs": "plan", "waist": "plan", "arms": "plan"}
    for g, ix in arb.GROUPS.items():
        assert np.allclose(arb.plans[g]["Q"][0], S["GW"].READY_Q[ix])
        assert np.allclose(arb.plans[g]["kp"], kp[ix]) and np.allclose(arb.plans[g]["kd"], kd[ix])
    assert kp[:6].tolist() == DEFAULT_LEG_KP and np.allclose(kp, arb.open_kp) and np.allclose(kd, arb.open_kd)
    assert kp.tolist() == list(S["W"].DEFAULT_KP) and kd.tolist() == list(S["W"].DEFAULT_KD)   # #417's defaults
    for _ in range(20):
        m.step()
    assert not arb.bias_mask.any() and not arb.ff.any() and not arb.wrist_ff.any()   # plain PD only
    assert arb.walker_usage()["walker_steps"] == 0
    B = m.g.W.robots["B"]
    assert B.arb.owner["legs"] == "walk" and not getattr(B, "walk_off", False)
    m.g._apply_reset()                                              # the next placement: the same hold again
    assert dict(arb.owner) == {"legs": "plan", "waist": "plan", "arms": "plan"}
    assert np.allclose(arb.plans["legs"]["kp"], kp[arb.GROUPS["legs"]])


def test_idle_falls_stiff_row_stands():
    sim = _sim()
    """The facts the instructions state: placed and left alone (the default gains) the G1 falls within about 1.2 s;
    one stiff row (legs kp 400 / kd 8) holds it up standing still for 10 s (core 0.5.7, the joint sensors on:
    idle 1.15 s on seeds 1-4, kp 300 / kd 6 2.84-2.93 s; t8 gpunothing3/measure/hold_measure.py)."""
    idle = _run_duel(sim, stiff=False)
    stiff = _run_duel(sim, stiff=True)
    for name, r in (("idle (default gains)", idle), ("one stiff row (legs kp 400 kd 8)", stiff)):
        print(f"\n[nothing] {name}: pelvis z min {r[0]:.3f} m, tilt max {r[1]:.2f} deg, fallen {r[2]} at {r[3]}")
    assert idle[2] and idle[3] <= 2.0
    assert not stiff[2] and stiff[0] > 0.70 and stiff[1] < 10.0


def test_walk_refused_legs_kept():
    sim = _sim()
    S = sim
    cfg, m = _match(S)
    L = S["sport"].action_layer("low")
    R = m.g.W.robots["A"]
    for body in ({"type": "walk", "v": [0.3, 0.0, 0.0]},
                 {"type": "joints", "q": [0.0] * 17, "walk": [0.3, 0.0, 0.0]}):
        e = _raises(S["Refused"], lambda: L.parse("A", body, m, {}))
        assert e.code == 400 and "walk is not offered in this task (nothing is given" in str(e)
    for _ in range(5):
        m.step()
    assert R.arb.owner["legs"] == "plan" and R.arb.walker_usage()["walker_steps"] == 0
    e = _raises(S["Refused"], lambda: L.parse("A", {"type": "jump"}, m, {}))
    assert "'walk'" not in str(e) and "No walk act" in str(e)


def test_spec_and_observation_offer_no_walker():
    sim = _sim()
    S = sim
    cfg, m = _match(S)
    L = S["sport"].action_layer("low")
    schema = L.schema(m, "A")
    assert "walk" not in schema and "walk" not in schema["joints"] and {"joints", "toss"} <= set(schema)
    sp = S["sport"].spec(cfg, "A", m)
    al = S["base"].DECL["spec"]["action_low"]                # the [spec] texts reach /spec through the core
    assert "walk {v" not in al and "plain joint PD" in al
    assert "falls in about 1.2 s" in sp["interface"]["walker"] and "default gains" in sp["interface"]["each_point"]
    assert sp["interface"]["placement_hold"]["kp"][:6] == DEFAULT_LEG_KP
    assert m.observe("A")["walker"] == {"active": False, "available": False}


def test_failsafe_holds_by_plain_pd():
    sim = _sim()
    S = sim
    cfg, m = _match(S)
    R = m.g.W.robots["A"]
    fs = m.failsafe("A", "stop")
    assert fs["type"] == "joints" and len(fs["q"]) == 29 and fs["kp"][:6] == DEFAULT_LEG_KP
    assert "rejected" not in m.apply("A", fs)
    m.step()
    assert R.arb.owner["legs"] == "plan" and R.arb.walker_usage()["walker_steps"] == 0


def test_practice_player_unchanged():
    sim = _sim()
    S = sim
    cfg, _ = _match(S)
    pc = S["sport"].practice_config(cfg, "A", "practice_player", 3, None)
    assert pc.params["walk_off_seats"] == ["A"] and pc.seats == ("A", "B")
    m = S["sport"].build(pc)
    L = S["sport"].action_layer("low")
    assert L.parse("B", {"type": "walk", "v": [0.2, 0.0, 0.0]}, m, {})["type"] == "walk"
    assert m.g.W.robots["B"].arb.owner["legs"] == "walk"
    assert m.g.W.robots["A"].arb.owner["legs"] == "plan"
    assert np.allclose(m.g.W.robots["A"].arb.plans["legs"]["kp"][:6], DEFAULT_LEG_KP)


def test_texts():
    """sport.toml states the nothing-given seat (tennis_g1-7: the texts of the test branches' no_walk_decl)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("nothing_texts", REPO / "sports" / "tennis_g1" / "sim" / "nothing.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = tomllib.loads((REPO / "sports" / "tennis_g1" / "sport.toml").read_text())
    assert "walk [vx" not in d["spec"]["action_low"] and "walk {v" not in d["spec"]["action_low"]
    assert "nothing is given" in d["sport"]["summary"]
    g3 = next(x for x in d["deviations"] if x["id"] == "G3")["text"]
    assert "default gains" in g3 and "falls within about 1.2 s" in g3 and "the walker holds them standing" not in g3
    assert "walking command" not in d["timing"]["failure_rule"] and "default gains" in d["timing"]["failure_rule"]
    assert "on the walker" not in d["safe_action"]["text"]
    assert d["seat"]["low"]["policies"] == [] and d["seat"]["low"].get("train_kit")
    assert "stand-hold" not in mod.GAINS_TEXT and "100 100 100 150 40 40" in mod.GAINS_TEXT


def test_deterministic():
    sim = _sim()
    S = sim
    L = S["sport"].action_layer("low")
    digests = []
    for _ in range(2):
        cfg, m = _match(S, "duel", only_a=True)
        m.apply("A", L.parse("A", _stiff(S, m.g.W.robots["A"]), m, {}))
        q = S["GW"].READY_Q[12:].copy()
        for k in range(200):
            if k % 10 == 0:
                q[3] += 0.01
                m.apply("A", L.parse("A", {"type": "joints", "q": q.tolist()}, m, {}))
            m.step()
        digests.append(m.state_digest())
    assert digests[0] == digests[1]


def test_smoke_match_vs_l2_stiff_stand():
    sim = _sim()
    """A scripted program against the official L2 (the trained player on the cameras): one stiff row after every
    placement, and as the server a legal drop-serve toss (no swing). Every placement holds it up (A never falls);
    the match runs its points and ends by the rules (the third undue-delay fault, or the opponent's points)."""
    S = sim
    cfg, m = _match(S, "match", level=2)
    L = S["sport"].action_layer("low")
    R = m.g.W.robots["A"]
    from core.sport import FINISHED, UNIT_OVER
    import court as CO
    placed, tossed, points, falls, steps = True, 0, 0, 0, 0
    for k in range(int(240.0 / S["GW"].CONTROL_DT)):
        if placed:
            assert "rejected" not in m.apply("A", L.parse("A", _stiff(S, R), m, {}))
            placed = False
        o = m.observe("A")
        if o["you_serve"] and o["serve"]["phase"] == "open" and k % 50 == 0:
            p = o["pelvis"]["pos"]
            r = m.apply("A", L.parse("A", {"type": "toss", "pos": [p[0], -(CO.COURT_Y + 0.10), 1.0], "height": 0.0},
                                     m, {}))
            tossed += "rejected" not in r
        for seat, c in m.platform_commands(m.k, wait=True):
            m.apply(seat, c)
        m.step()
        steps += 1
        falls = max(falls, R.falls)
        ph = m.phase()
        if ph.state == UNIT_OVER:
            points += 1
            m.resume()
            placed = True
        elif ph.state == FINISHED:
            break
    print(f"\n[nothing] smoke vs L2: {steps * S['GW'].CONTROL_DT:.1f} s of game time, {points} points, score "
          f"{m.scores()}, tosses taken {tossed}, A falls {falls}, finished {m.phase().state == FINISHED}")
    assert points >= 1 and falls == 0 and R.arb.walker_usage()["walker_steps"] == 0


def test_practice_sandbox_builds_without_walker_files():
    """The release task's seat image (the generator's Dockerfile): its practice sandbox (environment/practice_sandbox,
    copied to /opt/practice) holds none of FALCON's files (nothing given), and the image's smoke step
    `import ro_practice as rp; w = rp.new(0); w.step([], n=5, truth=True); w.close()` builds the practice world from it
    alone (B5 57b4e7a55 failed here: g1world built every G1 with FALCON, ModuleNotFoundError bodies.unitree_g1.falcon,
    found by the VM's prebuild 11-03). The task is generated as tools/generate.py writes it; the smoke step runs in a
    fresh interpreter whose sys.path has only ro_practice.py's directory and the sandbox (no repository)."""
    import os
    import re
    import shlex
    import subprocess
    tmp = Path(tempfile.mkdtemp(prefix="sandbox-"))
    try:
        # the generator in a process of its own (this file's other tests put an assembled simulator on sys.path)
        gen = ("import sys; sys.path[:0] = ['tools', '.']; import generate; from pathlib import Path; "
               "tid, t = next((i, t) for i, t in generate.tasks_of('tennis_g1') if t['format'] == 'match'); "
               f"print(generate.write_task('tennis_g1', tid, t, Path({str(tmp)!r})))")
        r = subprocess.run([sys.executable, "-c", gen], cwd=REPO, capture_output=True, text=True, timeout=900,
                           env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
        assert r.returncode == 0, r.stderr[-3000:]
        for task in [Path(r.stdout.strip().splitlines()[-1])]:
            env_dir = task / "environment"
            sandbox = env_dir / "practice_sandbox"
            assert sandbox.is_dir() and (env_dir / "ro_practice.py").is_file()
            assert not [p for p in sandbox.rglob("*") if p.name.startswith("falcon")], "FALCON's files in the seat"
            docker = (env_dir / "Dockerfile").read_text()
            smoke = re.search(r'^RUN python -c "(import ro_practice[^"]*)"', docker, re.M).group(1)
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp)}
            for line in docker.splitlines():                   # the image's ENV lines (the defaults of ${X:-v})
                if line.startswith("ENV "):
                    for kv in shlex.split(line[4:]):
                        k, _, v = kv.partition("=")
                        env[k] = re.sub(r"\$\{[A-Z0-9_]+:-([^}]*)\}", r"\1", v)
            env["RO_PRACTICE_HOME"] = str(sandbox)
            env["RO_PRACTICE_LOG"] = str(tmp / "usage.jsonl")
            r = subprocess.run([sys.executable, "-s", "-c", smoke], cwd=env_dir, env=env, capture_output=True,
                               text=True, timeout=900)
            assert r.returncode == 0, r.stderr[-3000:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
