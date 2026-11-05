"""soccer_hsl's adoption of the GPU training kit (docs/gpu_training_kit.md): the seat's chains are the match's, and the
GPU twin (seat/lib/robot_sim_gpu.py on bodies/gpu/twin.py) agrees with robot_sim (the match's MuJoCo 3.3.7) within
the kit's tolerances (bodies/gpu/parity.py). Run: python3 tests/test_gpu_kit.py (the parity part needs the kit's
Python with a GPU: /opt/train/bin/python, RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips otherwise)."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(HERE, "seat"), os.path.join(HERE, "seat", "lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:                                   # the kit's Python: torch and torch._dynamo first (bodies/gpu/_imports.py; with
    import torch  # noqa: F401,E402     # mujoco first the run ended in a segmentation fault, 11-03)
    import torch._dynamo  # noqa: F401,E402
except ImportError:                    # the match's python3: no torch
    pass
import mujoco  # noqa: E402

BODIES = ("booster_t1_23dof", "booster_t2")


def test_soccer_twin_defaults_are_the_match():
    """TWINDEFAULT (Chi 11-03, STANDARDS C4): SoccerTwin and compose default to the match's 3 v 3 (the rules' team
    size); fewer robots stay a parameter. Read from the source: SoccerTwin needs the kit's GPU stack to import."""
    import ast
    import soccer_twin_model as STM
    assert STM.MAX_PER_TEAM == 3
    lib = os.path.join(HERE, "seat", "lib")
    for f, cls, fn in (("soccer_twin_gpu.py", "SoccerTwin", "__init__"), ("soccer_twin_model.py", None, "compose")):
        tree = ast.parse(open(os.path.join(lib, f)).read())
        scope = tree.body if cls is None else next(c for c in tree.body if isinstance(c, ast.ClassDef)
                                                   and c.name == cls).body
        node = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == fn)
        names = [a.arg for a in node.args.args]
        defaults = dict(zip(names[len(names) - len(node.args.defaults):], node.args.defaults))
        for k in ("team_a", "team_b"):
            assert "MAX_PER_TEAM" in ast.unparse(defaults[k]), (f, k, ast.unparse(defaults[k]))
    xml = STM.compose("booster_t1_23dof")
    m = mujoco.MjModel.from_xml_string(xml)
    trunks = sorted(m.body(i).name for i in range(m.nbody) if m.body(i).name.endswith(":trunk"))
    assert trunks == [f"{r}:trunk" for r in ("A1", "A2", "A3", "B1", "B2", "B3")], trunks


def test_seat_chains_are_the_match_chains():
    """seat/<body>_chain.json = the chain bodies/vendor_body.py JointPD gives on the seat's robot-only model (rerun
    seat/make_robot_only.py when a body, the PD or the motors change)."""
    import make_robot_only as MRO
    from bodies.gpu.chain import Chain
    for b in BODIES:
        if mujoco.__version__ != "3.3.7":
            print("  (not the match's MuJoCo: skipped)")
            return
        shipped = Chain.from_json(MRO.chain_path(b))
        assert shipped.same_as(MRO.chain_of(b)) == [], (b, shipped.same_as(MRO.chain_of(b)))
        assert shipped.latency_physics_steps * shipped.physics_dt == 0.02 and shipped.rate_limit_rad_s is None


def test_cpu_chain_is_robot_sim():
    """The kit's CPU copy of the chain (bodies/gpu/chain.py CpuChain) steps bit for bit like robot_sim."""
    import numpy as np
    import robot_sim
    from bodies.gpu.chain import Chain, CpuChain
    import make_robot_only as MRO
    for b in BODIES:
        s = robot_sim.RobotSim(b)
        c = Chain.from_json(MRO.chain_path(b))
        cc = CpuChain(s.m, c)
        st = s.reset(hold_s=1.0)
        cc.reset(hold_root_s=1.0)
        rest = np.array(st["joint_pos"])
        for k in range(75):
            r = rest + 0.3 * np.sin(0.1 * k + np.arange(len(rest)))
            s.step(r)
            cc.step(r)
        assert float(np.abs(s.d.qpos - cc.d.qpos).max()) == 0.0, b


def test_gpu_parity():
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return
    if not torch.cuda.is_available():
        print("  (no GPU: skipped)")
        return
    import robot_sim_gpu as RG
    for b in BODIES:
        rep = RG.fidelity(b, seconds=4.0)
        print(json.dumps({"body": b, **{t: {k: v for k, v in r.items() if "strict" in k or "first" in k}
                                          for t, r in rep["trials"].items()}}))
        assert rep["failures"] == [], (b, rep["failures"])
        bt = RG.RobotBatch(b, num_envs=64)
        st = bt.step(bt.twin.row)
        assert st["joint_pos"].shape == (64, len(bt.joints)) and not bool(st["fallen"].any())


# ------------------------------------------------------------------ the soccer twin (seat/lib/soccer_twin_gpu.py)
SOCCER_TOL = {"roll_pos_p95_m_3s": 1e-3, "bounce_apex_p95_m": 1e-3, "kick_touch_agree": 0.95,
              "kick_vel_err_median_ms": 0.05, "robots_contact_agree": 0.95, "robots_impulse_rel_median": 0.05}


def _run_match_python(code: str) -> str:
    import subprocess
    env = dict(os.environ)
    env.pop("SOCCER_BODY", None)
    return subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env,
                          cwd=HERE).stdout


def test_soccer_twin_files_are_the_match_world():
    """seat/<body>_soccer_twin.xml and seat/soccer_twin_rules.json are what seat/make_soccer_twin.py writes from the
    match's modules now (rerun it when the world, the robots or the referee's numbers change)."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_soccer_twin as MST
    for b in BODIES:
        code = ("import sys; sys.path.insert(0, %r); import make_soccer_twin as M; sys.stdout.write(M.twin_xml(%r))"
                % (os.path.join(HERE, "seat"), b))
        with open(MST.xml_path(b)) as fh:
            assert fh.read() == _run_match_python(code), f"{b}: rerun seat/make_soccer_twin.py"
    with open(MST.rules_path()) as fh:
        assert json.load(fh) == MST.rules(), "rerun seat/make_soccer_twin.py"


def _model_diffs(a, b, geoms_b=None):
    """What differs between two compiled soccer models (the twin's drops only drawn geoms: colliding geoms compared
    by name)."""
    import numpy as np
    out = []
    for f in ("nq", "nv", "nu", "nbody", "njnt", "npair", "nexclude", "nsensor"):
        if getattr(a, f) != getattr(b, f):
            out.append(f"{f}: {getattr(a, f)} vs {getattr(b, f)}")
    if out:
        return out
    for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "jnt_range", "dof_armature",
              "dof_damping", "actuator_ctrlrange", "actuator_gear", "pair_friction", "pair_solref", "pair_solimp",
              "pair_dim"):
        if not np.allclose(getattr(a, f), getattr(b, f), rtol=1e-12, atol=1e-15):
            out.append(f)
    for f in ("timestep", "impratio", "integrator", "cone", "jacobian", "solver", "iterations", "tolerance"):
        if getattr(a.opt, f) != getattr(b.opt, f):
            out.append(f"opt.{f}")
    ga = {a.geom(i).name: i for i in range(a.ngeom) if a.geom_contype[i] or a.geom_conaffinity[i]}
    gb = {b.geom(i).name: i for i in range(b.ngeom) if b.geom_contype[i] or b.geom_conaffinity[i]}
    if set(ga) != set(gb):
        out.append(f"colliding geoms: {len(ga)} vs {len(gb)}")
        return out
    for f in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
              "geom_priority", "geom_condim", "geom_contype", "geom_conaffinity", "geom_margin", "geom_bodyid"):
        x, y = getattr(a, f), getattr(b, f)
        for n, i in ga.items():
            if not np.allclose(x[i], y[gb[n]], rtol=1e-12, atol=1e-15):
                out.append(f"{f} ({n})")
                break
    return out


def test_soccer_twin_model_is_the_match_model():
    """soccer_twin_model.compose(body, 3, 3) compiles to the match's model (soccer_scene.build_model): the same bodies,
    masses, inertias, joints, motors, colliding geoms, contact pairs and options (the free bodies' initial poses
    differ: the twin's are the kick-off formation); the same physics for 0.5 s from a
    kick-off with the ball rolling (the robots without motors fall; float64 sums in another order); a twin with fewer robots drops exactly the others."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    code = r"""
import os, sys, json
os.environ["SOCCER_BODY"] = %r
sys.path[:0] = [%r, %r, %r, %r]
import numpy as np, mujoco
import soccer_scene as SC, soccer_twin_model as STM
import test_gpu_kit as TG
full = SC.build_model()
tw = mujoco.MjModel.from_xml_string(STM.compose(%r, 3, 3))
diffs = TG._model_diffs(tw, full)
da, db = mujoco.MjData(tw), mujoco.MjData(full)
for m, d in ((tw, da), (full, db)):
    d.qpos[:] = tw.qpos0                                 # the twin's kick-off formation (the same qpos layout)
    d.qvel[m.jnt_dofadr[m.joint("ball").id]:][:3] = [3.0, 1.0, 0.0]
    for _ in range(100):
        mujoco.mj_step(m, d)
small = mujoco.MjModel.from_xml_string(STM.compose(%r, 1, 0))
n1 = sum(1 for i in range(small.nbody) if small.body(i).name.startswith("A1:"))
print(json.dumps({"diffs": diffs, "qpos": float(np.abs(da.qpos - db.qpos).max()), "nbody_1v0": small.nbody,
                  "expect_1v0": 2 + n1, "nu_1v0": small.nu, "nu_full": full.nu}))
"""
    for b in BODIES:
        r = json.loads(_run_match_python(code % (b, HERE, ROOT, os.path.join(HERE, "seat", "lib"),
                                                 os.path.join(HERE, "tests"), b, b)).splitlines()[-1])
        print("  ", b, r)
        assert r["diffs"] == [], (b, r["diffs"])
        assert r["qpos"] < 1e-4, (b, r["qpos"])           # T1 3e-14; T2 2e-6 (the contacts' order: the dropped
                                                           # drawn geoms renumber the geoms)
        assert r["nbody_1v0"] == r["expect_1v0"] and r["nu_1v0"] * 6 == r["nu_full"], (b, r)


def test_soccer_twin_parity():
    """The soccer twin against the match world (seat/soccer_twin_parity.py, 64 samples a trial, the T1)."""
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return
    if not torch.cuda.is_available():
        print("  (no GPU: skipped)")
        return
    import soccer_twin_parity as P
    T = SOCCER_TOL
    rep = {}
    for kind in ("roll", "bounce", "kick", "robots"):
        S = P.make_samples(kind, "booster_t1_23dof", 64, 0)
        rep[kind] = P.compare(kind, S, P.run_gpu(S), P.run_cpu(S, 4))
    print(json.dumps(rep))
    assert rep["roll"]["ball_pos_err_m_3s"]["p95"] < T["roll_pos_p95_m_3s"]
    assert rep["bounce"]["apex_err_m"]["p95"] < T["bounce_apex_p95_m"]
    assert rep["kick"]["touch_agree"] >= T["kick_touch_agree"]
    assert rep["kick"]["ball_vel_err_ms_0.3s"]["median"] < T["kick_vel_err_median_ms"]
    assert rep["robots"]["contact_agree"] >= T["robots_contact_agree"]
    assert rep["robots"]["robot_impulse_Ns"]["rel_err_median"] < T["robots_impulse_rel_median"]
    for kind in rep:
        assert rep[kind]["buffer_use_max"] < 0.9, kind


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
