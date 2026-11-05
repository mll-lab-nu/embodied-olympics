"""amfootball's match-world twin (seat/lib/af_twin_gpu.py, seat/lib/af_twin_model.py): the defaults are the match
(8 v 8), the shipped model and numbers are what seat/make_af_twin.py writes from the match's modules, the model is the
match's model, and the twin agrees with the match world (seat/af_twin_parity.py). Run: python3 tests/test_gpu_twin.py
(the match's python3 with MuJoCo 3.3.7 for the model tests; the parity test needs the kit's Python with a GPU,
/opt/train/bin/python, and RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; each skips otherwise)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(HERE, "seat"), os.path.join(HERE, "seat", "lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:                                   # the kit's Python: torch and torch._dynamo first (bodies/gpu/_imports.py)
    import torch  # noqa: F401,E402
    import torch._dynamo  # noqa: F401,E402
except ImportError:                    # the match's python3: no torch
    pass
import mujoco  # noqa: E402

TOL = {"flight_pos_before_landing_p95_mm": 1.0, "flight_first_ground_same": 0.97, "catch_same_outcome": 0.97,
       "catch_first_within_1": 0.95, "contact_same": 0.97, "contact_impulse_rel_median": 0.05,
       "head_same": 0.95, "touch_agree": 0.97, "loose_same_outcome": 0.97, "held_ball_end_p95_mm": 2.0, "hold_same_slip": 0.9, "hold_letgo_within_1": 0.9,
       "hold_grip_err_median_n": 0.5, "hold_kind_same": 0.95}


def test_af_twin_defaults_are_the_match():
    """TWINDEFAULT (Chi 11-03, STANDARDS C4): AmFootballTwin and compose default to the match's 8 v 8 (the rules'
    team size); fewer robots stay a parameter. Read from the source: the twin needs the kit's GPU stack to import."""
    import ast
    import af_twin_model as FTM
    import afconst
    assert FTM.MAX_PER_TEAM == afconst.TEAM_SIZE == 8
    lib = os.path.join(HERE, "seat", "lib")
    for f, cls, fn in (("af_twin_gpu.py", "AmFootballTwin", "__init__"), ("af_twin_model.py", None, "compose")):
        tree = ast.parse(open(os.path.join(lib, f)).read())
        scope = tree.body if cls is None else next(c for c in tree.body if isinstance(c, ast.ClassDef)
                                                   and c.name == cls).body
        node = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == fn)
        names = [a.arg for a in node.args.args]
        defaults = dict(zip(names[len(names) - len(node.args.defaults):], node.args.defaults))
        for k in ("team_a", "team_b"):
            assert "MAX_PER_TEAM" in ast.unparse(defaults[k]), (f, k, ast.unparse(defaults[k]))
    m = mujoco.MjModel.from_xml_string(FTM.compose("booster_t1_23dof"))
    trunks = sorted(m.body(i).name for i in range(m.nbody) if m.body(i).name.endswith(":trunk"))
    assert trunks == [f"{t}{i}:trunk" for t in "AB" for i in range(1, 9)], trunks


def _match_mujoco():
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return False
    return True


def test_af_twin_files_are_the_match_world():
    """seat/booster_t1_23dof_af_twin.xml and seat/af_twin_rules.json are what seat/make_af_twin.py writes from the
    match's modules now (rerun it when the world, the robots or the referee's numbers change)."""
    if not _match_mujoco():
        return
    import make_af_twin as MFT
    with open(MFT.xml_path("booster_t1_23dof")) as fh:
        assert fh.read() == MFT.twin_xml("booster_t1_23dof"), "rerun seat/make_af_twin.py"
    with open(MFT.rules_path()) as fh:
        assert json.load(fh) == json.loads(json.dumps(MFT.rules())), "rerun seat/make_af_twin.py"


def is_shell(m, i):
    import af_scene as SC
    return int(m.geom_contype[i]) == SC.SHELL_BIT and not m.geom_conaffinity[i]


def _shell_diffs(a, b, qpos):
    """rc-13: the robots' visible shells (they touch only the ball): the twin writes each as its convex hull, shared by
    the robots; the same surfaces where the match puts them (the support of each body's shells in 64 directions at
    the same pose within 1e-6 m)."""
    import numpy as np
    out = []
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    for m, d in ((a, da), (b, db)):
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
    u = np.random.default_rng(0).normal(size=(64, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)

    def support(m, d):
        per = {}
        for g in range(m.ngeom):
            if not is_shell(m, g):
                continue
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
            per.setdefault(m.body(int(m.geom_bodyid[g])).name, []).append(np.sort((w @ u.T).max(0)))
        return {k: np.sort(np.stack(v), axis=0) for k, v in per.items()}
    sa, sb = support(a, da), support(b, db)
    if set(sa) != set(sb):
        return [f"shell bodies: {len(sa)} vs {len(sb)}"]
    for k in sa:
        if sa[k].shape != sb[k].shape or not np.allclose(sa[k], sb[k], atol=1e-6):
            out.append(f"shell surface ({k})")
            break
    return out


def _model_diffs(a, b):
    """What differs between two compiled American football models (the twin drops only drawn geoms: colliding geoms
    compared by name)."""
    import numpy as np
    out = []
    for f in ("nq", "nv", "nu", "nbody", "njnt", "npair", "nexclude", "nsensor", "neq", "nsite"):
        if getattr(a, f) != getattr(b, f):
            out.append(f"{f}: {getattr(a, f)} vs {getattr(b, f)}")
    if out:
        return out
    for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "jnt_range", "dof_armature",
              "dof_damping", "actuator_ctrlrange", "actuator_gear", "pair_friction", "pair_solref", "pair_solimp",
              "pair_dim", "eq_solref", "eq_obj1id", "eq_obj2id", "site_pos", "site_bodyid"):
        if not np.allclose(getattr(a, f), getattr(b, f), rtol=1e-12, atol=1e-15):
            out.append(f)
    for f in ("timestep", "impratio", "integrator", "cone", "jacobian", "solver", "iterations", "tolerance"):
        if getattr(a.opt, f) != getattr(b.opt, f):
            out.append(f"opt.{f}")

    def keep(m, i):
        if is_shell(m, i):
            return False                       # the shells: compared as surfaces (_shell_diffs)
        return bool(m.geom_contype[i] or m.geom_conaffinity[i]) or ":flag_" in (m.geom(i).name or "")
    ga = {a.geom(i).name: i for i in range(a.ngeom) if keep(a, i)}
    gb = {b.geom(i).name: i for i in range(b.ngeom) if keep(b, i)}
    if set(ga) != set(gb):
        out.append(f"kept geoms: {len(ga)} vs {len(gb)}")
        return out
    for f in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
              "geom_priority", "geom_condim", "geom_contype", "geom_conaffinity", "geom_margin", "geom_bodyid"):
        x, y = getattr(a, f), getattr(b, f)
        for n, i in ga.items():
            if not np.allclose(x[i], y[gb[n]], rtol=1e-12, atol=1e-15):
                out.append(f"{f} ({n})")
                break
    return out


def test_af_twin_model_is_the_match_model():
    """af_twin_model.compose(body, 8, 8) compiles to the match's model (af_scene.build_model): the same bodies,
    masses, inertias, joints, motors, colliding geoms, sites, contact pairs, hold welds and options (the free
    bodies' initial poses differ: the twin's are the formation); the same physics for 0.5 s from the formation with the
    ball thrown up (the robots without motors fall); a twin with fewer robots drops exactly the others."""
    if not _match_mujoco():
        return
    import numpy as np
    import af_scene as SC
    import af_twin_model as FTM
    full = SC.build_model()
    tw = mujoco.MjModel.from_xml_string(FTM.compose("booster_t1_23dof", 8, 8))
    diffs = _model_diffs(tw, full) + _shell_diffs(tw, full, tw.qpos0)
    assert diffs == [], diffs
    da, db = mujoco.MjData(tw), mujoco.MjData(full)
    for m, d in ((tw, da), (full, db)):
        d.qpos[:] = tw.qpos0
        d.qvel[m.jnt_dofadr[m.joint("ball").id]:][:3] = [0.0, 0.0, 3.0]   # straight up: the 8 v 8 formation stands
                                                    # 0.7 m from the spot, a ball thrown into a robot turns float
                                                    # round-off into mm (flagfootball threw [3, 1, 2])
        for _ in range(100):
            mujoco.mj_step(m, d)
    err = float(np.abs(da.qpos - db.qpos).max())
    assert err < 1e-4, err
    small = mujoco.MjModel.from_xml_string(FTM.compose("booster_t1_23dof", 1, 0))
    n1 = sum(1 for i in range(small.nbody) if small.body(i).name.startswith("A1:"))
    assert small.nbody == 2 + n1 and small.nu * 2 * SC.TEAM_SIZE == full.nu and small.neq == 2, \
        (small.nbody, small.nu, small.neq)


def test_af_twin_parity():
    """The twin against the match world (seat/af_twin_parity.py: flight, catch, hold, contact, loose; 64 samples a trial)."""
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return
    if not torch.cuda.is_available() or not os.environ.get("RO_MATCH_PYTHON"):
        print("  (no GPU or no RO_MATCH_PYTHON: skipped)")
        return
    import af_twin_parity as P
    mp = os.environ["RO_MATCH_PYTHON"]
    script = os.path.join(HERE, "seat", "af_twin_parity.py")
    with tempfile.TemporaryDirectory() as td:
        f = lambda n: os.path.join(td, n)  # noqa: E731
        subprocess.run([mp, script, "make", "--n", "64", "--out", f("P.npz")], check=True)
        subprocess.run([mp, script, "match", "--inp", f("P.npz"), "--out", f("M.npz"), "--procs", "4"], check=True)
        P.run_twin(f("P.npz"), f("T.npz"))
        rep = P.compare(f("P.npz"), f("M.npz"), f("T.npz"))
    print(json.dumps(rep))
    T = TOL
    assert rep["flight"]["pos_err_before_landing_mm"]["p95"] < T["flight_pos_before_landing_p95_mm"]
    assert rep["flight"]["first_ground_same_step"] >= T["flight_first_ground_same"]
    assert rep["catch"]["same_outcome"] >= T["catch_same_outcome"]
    assert rep["catch"]["first_within_1"] >= T["catch_first_within_1"]
    assert rep["catch"]["held_ball_err_end_mm"]["p95"] is None or \
        rep["catch"]["held_ball_err_end_mm"]["p95"] < T["held_ball_end_p95_mm"]
    assert rep["contact"]["same_contact"] >= T["contact_same"]
    assert rep["contact"]["impulse_rel_err"]["median"] is None or \
        rep["contact"]["impulse_rel_err"]["median"] < T["contact_impulse_rel_median"]
    assert rep["contact"]["same_head"] >= T["head_same"]
    assert rep["contact"]["touch_step_agreement"] >= T["touch_agree"]
    assert rep["loose"]["same_outcome"] >= T["loose_same_outcome"]
    assert rep["hold"]["same_slip"] >= T["hold_same_slip"]
    assert rep["hold"]["letgo_within_1"] >= T["hold_letgo_within_1"]
    assert rep["hold"]["grip_n"]["abs_err_median"] < T["hold_grip_err_median_n"]
    assert rep["hold"]["kind_same_step"] >= T["hold_kind_same"]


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
