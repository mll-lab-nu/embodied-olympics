"""tabletennis_g1's adoption of the GPU training kit (docs/gpu_training_kit.md): the seat's twin model and chain are the
match's (seat/make_twin.py), the kit's CPU chain steps the open-control arbiter's joint rows bit for bit (the joint
sensors' noise off on both sides: the chain carries its statistics, its random stream is its own), the toolkit
manifest's sha256 holds, and the GPU twin agrees with the CPU chain on the match's
MuJoCo within the kit's tolerances (bodies/gpu/parity.py). Run: python3 tests/test_gpu_kit.py (the parity part needs
the kit's Python with a GPU, /opt/train/bin/python, and RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips
otherwise)."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(HERE, "seat"), os.path.join(HERE, "seat", "lib"), os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402


def test_twin_files_are_the_match():
    """seat/g1_tt_twin.xml and seat/g1_tt_chain.json = what seat/make_twin.py writes now (rerun it when the body,
    the arbiter or the mount change)."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0
    assert shipped.sensing is not None                       # the match's joint sensors (#417)


def test_cpu_chain_is_the_arbiter():
    """Every group the player's, the pelvis held, the sensors' noise off on both sides: CpuChain and the match's
    OpenArbiter (sim/g1world.py Robot) step the twin model identically."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import make_twin as MT
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_path(MT.MODEL)
    d, rig, arb = MT.rig_of(m, sensing=False)
    c = CH.from_arbiter(arb, groups=MT.GROUPS, delay_control_steps=0, base_z=MT.stand_z(m))
    assert c.sensing is None
    shipped = CH.Chain.from_json(MT.CHAIN)
    for f in ("kp", "kd", "lo", "hi", "tau_max", "rate_limit_rad_s"):
        assert np.array_equal(np.asarray(getattr(c, f)), np.asarray(getattr(shipped, f))), f
    rq, rv = rig.fqadr, rig.fvadr
    pose, q0 = d.qpos[rq:rq + 7].copy(), d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(c.n)) for k in range(80)])
    for k in range(80):
        assert arb.command(d, q=rows[k:k + 1]) is None
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
        cc.step(rows[k])
    assert float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max()) == 0.0


def test_toolkit_manifests():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "tabletennis_g1", "low")
    arm = os.path.join(HERE, "variants", "nowalker", "toolkit.toml")
    if os.path.exists(arm):
        assert not tk.problems(arm, "tabletennis_g1", "low")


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
    import tempfile
    from bodies.gpu import parity as P
    from bodies.gpu.chain import Chain
    import make_twin as MT
    show = lambda rep: json.dumps({t: {k: v for k, v in r.items() if "strict" in k or "first" in k}  # noqa: E731
                                   for t, r in rep["trials"].items()})
    # the dynamics: the shipped chain without the joint sensors' noise (both sides would draw their own numbers from
    # the same distribution, torch's and numpy's generators: the noise is the same in law, not in value) -> strict
    c = Chain.from_json(MT.CHAIN)
    c.sensing = None
    with tempfile.TemporaryDirectory() as tmp:
        c.to_json(os.path.join(tmp, "chain.json"))
        rep = P.run(MT.MODEL, open(os.path.join(tmp, "chain.json")).read(), cpu="chain", seconds=4.0)
    print("no sensing", show(rep))
    assert rep["failures"] == [], rep["failures"]
    # the shipped chain (the sensors' noise on both sides, independent draws): reported, the held trial strict
    rep = P.run(MT.MODEL, open(MT.CHAIN).read(), cpu="chain", seconds=4.0)
    print("sensing", show(rep), rep["failures"])
    assert not [f for f in rep["failures"] if f.startswith("held")], rep["failures"]


# ---------------------------------------------------------------------------------------------- the ball, table and net
def _kit():
    """torch when this is the kit's Python (torch, MuJoCo Warp), else None."""
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except (ImportError, AttributeError):          # (AttributeError: MuJoCo Warp on the match's MuJoCo 3.3.7)
        print("  (not the kit's Python: skipped)")
        return None
    return torch


def test_match_twin_files_are_the_match():
    """seat/g1_tt_match_twin.xml (the twin's world: ball, table, net, floor, robot A) = what seat/make_twin.py writes
    now from sim/g1world.py scene_xml(("A",))."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    assert open(MT.MATCH_MODEL).read() == MT.match_model_xml()


def test_ball_table_net_are_the_match():
    """The twin's world compiles to the match world's ball, table, net, floor, blade, robot collision geoms, contact
    pairs and fluid model exactly (sim/g1world.py World(("A",)), bit for bit; the twin's file drops only visual
    geoms), and a spinning ball's flight with two bounces on it is the match's."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import make_twin as MT
    sys.path.insert(0, os.path.join(HERE, "sim"))
    import g1world as GW
    a, b = mujoco.MjModel.from_xml_path(MT.MATCH_MODEL), GW.World(("A",)).m
    G = mujoco.mjtObj.mjOBJ_GEOM
    name = lambda m, g: mujoco.mj_id2name(m, G, g)  # noqa: E731
    for f in ("nq", "nv", "nbody", "njnt", "npair", "nexclude"):
        assert getattr(a, f) == getattr(b, f), f
    for f in ("body_mass", "body_inertia", "body_ipos", "body_pos", "body_quat", "jnt_range", "dof_damping",
              "dof_armature", "dof_frictionloss"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    coll = lambda m: {name(m, g) for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]}  # noqa: E731
    pairs = lambda m: {(name(m, m.pair_geom1[i]), name(m, m.pair_geom2[i])) for i in range(m.npair)}  # noqa: E731
    assert coll(a) == coll(b) and None not in coll(a)
    assert pairs(a) == pairs(b)
    for n in sorted(coll(a) | {x for p in pairs(a) for x in p}):
        ga, gb = mujoco.mj_name2id(a, G, n), mujoco.mj_name2id(b, G, n)
        for f in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
                  "geom_solmix", "geom_margin", "geom_gap", "geom_condim", "geom_contype", "geom_conaffinity",
                  "geom_priority", "geom_fluid"):
            assert np.array_equal(getattr(a, f)[ga], getattr(b, f)[gb]), (n, f)
        assert a.geom_bodyid[ga] == b.geom_bodyid[gb], n
    ia = {(name(a, a.pair_geom1[i]), name(a, a.pair_geom2[i])): i for i in range(a.npair)}
    for i in range(b.npair):
        k = ia[(name(b, b.pair_geom1[i]), name(b, b.pair_geom2[i]))]
        for f in ("pair_solref", "pair_solreffriction", "pair_solimp", "pair_friction", "pair_margin", "pair_gap",
                  "pair_dim"):
            assert np.array_equal(getattr(a, f)[k], getattr(b, f)[i]), f
    for f in ("timestep", "density", "viscosity", "wind", "gravity", "integrator", "cone", "impratio", "iterations",
              "tolerance", "noslip_iterations", "disableflags", "enableflags"):
        assert np.array_equal(getattr(a.opt, f), getattr(b.opt, f)), "opt." + f
    for g in ("geom_ball", "geom_table", "geom_net", "floor", "A_hand_blade"):
        assert mujoco.mj_name2id(a, G, g) >= 0
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    for m, d in ((a, da), (b, db)):
        d.qpos[0:7] = [0.1, 1.2, 0.35, 1, 0, 0, 0]
        d.qvel[0:6] = [-0.4, -5.5, 1.0, 60.0, -20.0, 30.0]
        for _ in range(700):
            mujoco.mj_step(m, d)
    assert np.array_equal(da.qpos[0:7], db.qpos[0:7]) and np.array_equal(da.qvel[0:6], db.qvel[0:6])


def test_table_twin_defaults_are_the_match():
    """table_twin reads the match's own constants (sim/g1world.py, sim/g1duel.py, sim/serve.py: the same objects, not
    copies), places your robot as the match does (home, facing the net, the ready pose, the stand height of
    seat/make_twin.py), parks the ball where the referee parks it, and has a reason code for every rule of the referee
    and every service fault of ServeJudge."""
    torch = _kit()
    if torch is None:
        return
    import re
    import numpy as np
    import table_twin as TT                  # (first: the kit's import order; it puts the sport's sim/ on the path)
    import g1duel as GD
    import g1world as GW
    import serve as SV
    assert TT.GW is GW and TT.GD is GD and TT.SV is SV
    assert TT.HOME is GW.HOME and TT.READY_Q is GW.READY_Q and TT.PREFIX == GW.PREFIX["A"] and TT.FACE == GW.yaw_of("A")
    tw = TT.TableTwin(num_envs=2, device="cpu", graph=False)
    m = tw.m
    assert int(m.opt.timestep * 1e6) == int(GW.CONTROL_DT / GW.SUBSTEPS * 1e6) and tw.sub == GW.SUBSTEPS
    assert abs(float(m.geom_size[tw.g_ball][0]) - GW.BALL_R) < 1e-12
    root = tw.qpos[0, tw.rq7].double().cpu().numpy()
    assert np.allclose(root[:2], GW.HOME, atol=1e-6) and abs(root[2] - tw.base_z) < 1e-6
    yaw = 2 * np.arctan2(root[6], root[3])
    assert abs(yaw - GW.yaw_of("A")) < 1e-6
    assert np.allclose(tw.qpos[0, tw.jq].double().cpu().numpy(), GW.READY_Q, atol=1e-6)
    assert np.allclose(tw.ball_pos[0].double().cpu().numpy(), GD.HIDE, atol=1e-6)
    import make_twin as MT
    assert abs(tw.base_z - MT.stand_z(mujoco.MjModel.from_xml_path(MT.MODEL))) < 1e-9
    codes = set(re.findall(r'"([a-z_]+)"\)$', open(SV.__file__).read(), re.M)) - {"position"}   # (never reached)
    codes |= {"dropped", "in_front", "undecided"}
    assert {"serve_fault:" + c for c in codes} <= set(TT.CODES), codes - {c.split(":")[1] for c in TT.CODES if ":" in c}
    import table_parity as TP
    assert {code for _, code in TP.HOW} <= set(TT.CODES) | {"let"}


def test_shot_between_worlds():
    """A world's return is another world's incoming ball (table_twin: shot, mirror, launch(at_step)): world 0's G1
    hits a ball; its shot (the ball once off the blade) mirrored starts in world 1 (its robot far away) at that step as
    the opponent's rally hit; from then on the two balls are each other's mirror image, their events are each other's
    (table_A <-> table_B), and world 1's referee decides the point on them."""
    torch = _kit()
    if torch is None:
        return
    import table_twin as TT
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    log: list = []
    tw = TT.TableTwin(num_envs=2, device=dev, graph=False, log=log)
    pos = torch.tensor([[float(TT.HOME[0]), float(TT.HOME[1]) - 0.35, tw.base_z], [-6.0, -6.0, tw.base_z]],
                       device=tw.dev)
    tw.reset(pos=pos, yaw=TT.FACE)
    rows = torch.as_tensor(TT.READY_Q, dtype=torch.float32, device=tw.dev).expand(2, -1)
    kp, kd = tw.kp0.clone(), tw.kd0.clone()
    kp[:12], kd[:12] = 300.0, 6.0
    c, n = tw.racket()
    lead, g = 0.08, torch.tensor([0.0, 0.0, 9.81], device=tw.dev)
    # from over the table onto the face's centre (its normal, the site's x axis, points back from the net), 10 m/s
    # coming down (the robot does not swing: a low return onto its own half, world 1's referee gives you the point)
    d = n[0] - torch.tensor([0.0, 0.0, 0.5], device=tw.dev)
    d = d / d.norm()
    tw.launch([0], c[0] - 10.0 * lead * d + 0.5 * g * lead ** 2, 10.0 * d, kind=TT.FREE)
    for _ in range(40):
        tw.step(rows, kp=kp, kd=kd)
        if bool(tw.hit_now[0]):
            break
    assert bool(tw.hit_now[0]), "world 0 did not hit"
    for _ in range(10):
        if not bool(tw._shot_pend[0]):
            break
        tw.step(rows, kp=kp, kd=kd)
    k = int(tw.shot_step[0])                                              # the step after the ball left the blade
    assert k == int(tw.k[1]) and float((tw.shot["p"][0] - tw.ball_pos[0]).abs().max()) == 0.0
    tw.launch([1], TT.mirror(tw.shot["p"][:1]), TT.mirror(tw.shot["v"][:1]), TT.mirror(tw.shot["w"][:1]),
              kind=TT.RALLY, at_step=k)
    worst = 0.0
    for _ in range(300):
        tw.step(rows, kp=kp, kd=kd)
        if bool(tw.over[1]):
            break
        worst = max(worst, float((TT.mirror(tw.ball_pos[:1]) - tw.ball_pos[1:]).abs().max()))
    assert bool(tw.over[1]), "world 1's point was not decided"
    end = int(tw.over_step[1])
    ev0 = [tuple(e[1:]) for e in log if e[0] == 0 and k <= e[1] < end and e[2] != "point"]
    ev1 = [tuple(e[1:]) for e in log if e[0] == 1 and e[2] != "point"]
    swap = {"table_A": "table_B", "table_B": "table_A"}
    print(f"  shot at step {k}: v {TT.mirror(tw.shot['v'][:1])[0].tolist()} m/s; mirror error {worst:.2e} m; world 1: "
          f"{ev1}, {TT.CODES[int(tw.code[1])]}, won by {'you' if int(tw.winner[1]) == TT.YOU else 'the opponent'}")
    assert ev1 and [(s_, swap.get(x, x)) for s_, x in ev1] == ev0, (ev0, ev1)
    assert worst < 1e-4, worst


def test_table_parity_between_worlds():
    """seat/table_parity.py with a few seeded samples: match states (sim/g1duel.py Game, MuJoCo 3.3.7, in
    RO_MATCH_PYTHON) launched in the twin at their step (launch(..., at_step=k)): the ball every step, the referee's
    events and points, your service's toss and verdict, the blade contact; within the stated tolerances
    (table_parity.TOL). The full run: python seat/table_parity.py --n 1024 --serve 256 --contact 512."""
    torch = _kit()
    if torch is None:
        return
    import subprocess
    py = os.environ.get("RO_MATCH_PYTHON")
    if not py or subprocess.run([py, "-c", "import mujoco; assert mujoco.__version__ == '3.3.7'"],
                                capture_output=True).returncode:
        print("  (RO_MATCH_PYTHON is not a Python with the match's MuJoCo 3.3.7: skipped)")
        return
    import table_parity as TP
    rep = TP.run(n_flight=int(os.environ.get("TT_PARITY_N", "12")), n_serve=4, n_contact=6, seed=0, procs=4)
    print(json.dumps({k: rep.get(k) for k in ("flight", "serve", "contact", "seconds", "device")}))
    assert rep["failures"] == [], rep["failures"]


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
