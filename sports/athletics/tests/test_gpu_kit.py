"""athletics' adoption of the GPU training kit (docs/gpu_training_kit.md): the seat's twin model and chain are the
match's (seat/make_twin.py), the kit's CPU chain steps the arbiter's plan rows bit for bit, the toolkit manifest's
sha256 hold, and the GPU twin agrees with the CPU chain on the match's MuJoCo within the kit's tolerances
(bodies/gpu/parity.py); the track twin (seat/lib/track_gpu.py TrackTwin: the track, the hurdles, the starter, the
referee and the format's robots) is the match's world: its numbers and model (test_track_twin_files_are_the_match),
its defaults (test_track_twin_defaults_are_the_match), cross-world state transfer (test_track_race_between_worlds) and
parity with the match world over seeded episodes (test_track_parity, seat/track_parity.py).
Run: python3 tests/test_gpu_kit.py. The *_are_the_match model checks need the match's MuJoCo (3.3.7); the twin's
tests need the kit's Python (/opt/train/bin/python; CPU is enough), the match-side parts RO_MATCH_PYTHON = a Python with
MuJoCo 3.3.7; each skips otherwise. test_track_parity is long (minutes on CPU): TRACK_PARITY_N episodes (default 9, one
per scenario; 0 skips it), TRACK_PARITY_PROCS processes on the match side."""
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
    """seat/g1_twin.xml and seat/g1_chain.json = what seat/make_twin.py writes from the library and the sport now
    (rerun it when the body, the arbiter or the match's mount change)."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0
    assert shipped.control_dt == 0.01 and shipped.physics_dt == 0.001


def test_cpu_chain_is_the_arbiter():
    """Every group planned, the pelvis held: CpuChain and the library's Arbiter (the match's controller,
    track.Runner) step the twin model identically."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import make_twin as MT
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_path(MT.MODEL)
    d, rig, arb = MT.rig_of(m)
    c = MT.chain_of()
    rq, rv = rig.fqadr, rig.fvadr
    pose, q0 = d.qpos[rq:rq + 7].copy(), d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(c.n)) for k in range(80)])
    assert arb.plan(d, list(MT.GROUPS), rows) is None
    for k in range(80):
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
        cc.step(rows[k])
    assert float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max()) == 0.0


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "athletics", "low")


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
    from bodies.gpu import parity as P
    import make_twin as MT
    rep = P.run(MT.MODEL, open(MT.CHAIN).read(), cpu="chain", seconds=4.0)
    print(json.dumps({t: {k: v for k, v in r.items() if "strict" in k or "first" in k}
                      for t, r in rep["trials"].items()}))
    assert rep["failures"] == [], rep["failures"]


# ---------------------------------------------------------------------------------------------- the track twin
def _kit():
    try:
        import torch  # noqa: F401
        import mujoco_warp  # noqa: F401
    except ImportError:
        return False
    return True


def _match_python() -> bool:
    import subprocess
    exe = os.environ.get("RO_MATCH_PYTHON")
    if not exe:
        return False
    r = subprocess.run([exe, "-c", "import mujoco; print(mujoco.__version__)"], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == "3.3.7"


def _cmp(a, b, attrs, where, bad):
    import numpy as np
    for at in attrs:
        x, y = np.asarray(getattr(a, at), float), np.asarray(getattr(b, at), float)
        if x.shape != y.shape or float(np.abs(x - y).max(initial=0.0)) > 0.0:
            bad.append(f"{where}.{at}: {x.tolist()} != {y.tolist()}")


def test_track_twin_files_are_the_match():
    """seat/track_twin.json = what seat/make_twin.py writes from the simulator now, and the twin's world model of every
    format (track_twin_model.compose) is the match world's (track.build_model): the hurdles (bodies, hinges, geoms and
    their contact), the track's geoms, the robots' collision geoms and self-collision pairs (a duel's two robots, with
    the contact bits between them), the physics options; exactly."""
    if mujoco.__version__ != "3.3.7":
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    import track as T
    import track_twin_model as TM
    assert open(MT.RULES).read() == MT.rules_json()
    R = TM.rules(MT.RULES)
    bad = []
    for fmt, f in R["formats"].items():
        tw = mujoco.MjModel.from_xml_string(TM.compose(fmt, R=R))
        mm = T.build_model(f["event"], tuple(f["lanes"]))
        _cmp(tw.opt, mm.opt, ("timestep", "gravity", "integrator", "cone", "impratio", "o_solref", "o_solimp"),
             f"{fmt}.opt", bad)
        for n in f["lanes"]:
            for i in range(len(T.EVENTS[f["event"]]["hurdles"])):
                nm = TM.hurdle_name(n, i)
                b1, b2 = tw.body(nm), mm.body(nm)
                _cmp(b1, b2, ("pos", "quat", "mass", "inertia", "ipos", "iquat"), nm, bad)
                _cmp(tw.joint(nm), mm.joint(nm), ("range", "damping", "armature", "stiffness", "axis", "pos",
                                                  "frictionloss"), nm, bad)
                for g in range(mm.ngeom):
                    if mm.geom_bodyid[g] == b2.id:
                        _cmp(tw.geom(mm.geom(g).name), mm.geom(g), ("type", "size", "pos", "quat", "friction",
                             "contype", "conaffinity", "condim", "solref", "solimp", "margin", "priority"),
                             mm.geom(g).name, bad)
        for g in range(mm.ngeom):                           # the track: surface, lane lines, start and finish lines
            nm = mm.geom(g).name
            if mm.geom_bodyid[g] == 0 and nm.startswith(MT.TRACK_GEOMS):
                _cmp(tw.geom(nm), mm.geom(g), ("type", "size", "pos", "quat", "contype", "conaffinity"), nm, bad)
        _cmp(tw.geom("floor"), mm.geom("floor"), ("size", "pos", "friction", "contype", "conaffinity", "condim",
                                                  "solref", "solimp"), "floor", bad)
        pre = {T.prefix(n): TM.robot_prefix(fmt, side, R) for side, n in zip(TM.robot_names(fmt, R), f["lanes"])}
        nrob = 0
        for g in range(mm.ngeom):                           # the robots' collision geoms
            nm = mm.geom(g).name
            p = next((p for p in pre if nm.startswith(p)), None)
            if p is None or not (mm.geom_contype[g] or mm.geom_conaffinity[g]):
                continue
            nrob += 1
            _cmp(tw.geom(pre[p] + nm[len(p):]), mm.geom(g), ("type", "size", "contype", "conaffinity", "condim",
                 "friction", "solref", "solimp", "priority"), nm, bad)
        assert nrob == 38 * len(f["lanes"]), (fmt, nrob)
        name = lambda m, i: m.geom(i).name  # noqa: E731
        strip = lambda s: next((pre[p] + s[len(p):] for p in pre if s.startswith(p)), s)  # noqa: E731
        pm = sorted((strip(name(mm, int(a))), strip(name(mm, int(b)))) for a, b in zip(mm.pair_geom1, mm.pair_geom2))
        pt = sorted((name(tw, int(a)), name(tw, int(b))) for a, b in zip(tw.pair_geom1, tw.pair_geom2))
        if pm != pt:
            bad.append(f"{fmt}: the contact pairs differ ({len(pm)} / {len(pt)})")
        assert tw.nu == 29 * len(f["lanes"]) and tw.nexclude == mm.nexclude
    assert not bad, sorted({b.split(":")[0] for b in bad})[:20]


def test_track_twin_defaults_are_the_match():
    """The twin's defaults build the match: TrackTwin() is the 100m of the match; each format's twin has the format's
    robots (one alone, two in a duel) in the format's lanes at the match's start (toes 2 cm behind the line), the
    event's distance, hurdles (number, marks, height), time limit and starter; its rules are the match's
    (seat/track_twin.json, checked against the simulator above). The composed models (torch-free) run on any Python
    with MuJoCo; the twin itself needs the kit's Python (CPU is enough)."""
    import inspect
    import numpy as np
    import track_twin_model as TM
    import tomllib
    R = TM.rules()
    with open(os.path.join(HERE, "sport.toml"), "rb") as fh:
        sport = tomllib.load(fh)
    assert set(R["formats"]) == set(sport["formats"])
    for fmt, f in R["formats"].items():
        lanes = sport["spec"]["lanes"][:len(R["formats"][fmt]["lanes"])]
        assert f["lanes"] == lanes and TM.robot_names(fmt) == TM.SIDES[:len(lanes)]
        m = mujoco.MjModel.from_xml_string(TM.compose(fmt))
        assert m.nu == 29 * len(lanes)
        hurdles = [b for b in range(m.nbody) if m.body(b).name.startswith("H")]
        assert len(hurdles) == len(R["events"][f["event"]]["hurdles"]) * len(lanes)
    if not _kit():
        print("  (the twin needs the kit's Python: the rest skipped)")
        return
    import torch
    import track_gpu as TG
    assert inspect.signature(TG.TrackTwin).parameters["fmt"].default == "100m"
    for fmt, f in R["formats"].items():
        ev = R["events"][f["event"]]
        tw = TG.TrackTwin(fmt, num_envs=2, device="cpu", graph=False)
        st = tw.state()
        assert tw.robots == TM.SIDES[:len(f["lanes"])] and tw.lanes == tuple(f["lanes"])
        assert st["lane"].tolist() == [list(f["lanes"])] * 2
        assert tw.dist == ev["distance"] and tw.limit_s == ev["limit_s"] and tw.H == len(ev["hurdles"])
        assert np.allclose(tw.hx.cpu().numpy(), ev["hurdles"])
        toes = tw.toes().cpu().numpy()
        assert np.allclose(toes, -R["track"]["start_w"] - R["track"]["toe_gap"], atol=1e-5), toes
        assert np.allclose(st["root_pos"][..., 1].cpu().numpy(), [[TM.lane_y(n) for n in f["lanes"]]] * 2)
        hold = (tw.gun_k - tw.set_k).cpu().numpy() * tw.C
        assert (tw.set_k - tw.race_k0).tolist() == [round(R["referee"]["set_at_s"] / tw.C)] * 2
        assert ((hold >= R["referee"]["gun_hold_s"][0] - 1e-9) & (hold <= R["referee"]["gun_hold_s"][1] + 1e-9)).all()
        assert (st["status"] == TG.MARKS).all() and bool(tw.standing.all())
        assert float(tw.R["hurdle"]["toppling_force"]) > 0 and torch.isfinite(tw.time).sum() == 0


def test_track_race_between_worlds():
    """Cross-world state transfer: a race taken from one world (TrackTwin.snapshot) goes on in another, step for step
    (load now, and load(..., at_step=k) at that world's step k), and in another lane (a duel's robots swapped: each
    robot shifted across, its hurdles into its new lane's); a match world's state (track_twin_model.match_snapshot of a
    track.World, the simulator's) runs on in the twin with the same referee (RO_MATCH_PYTHON: the match side; the
    long version is test_track_parity's referee trial)."""
    if not _kit():
        print("  (not the kit's Python: skipped)")
        return
    import torch
    import track_gpu as TG
    tw = TG.TrackTwin("110mh-duel", num_envs=3, device="cpu", graph=False, log=True)
    tw.place(x=12.5, gun="now")                         # running towards the first hurdle (13.72 m)
    nan = torch.full((3, 2, 29), float("nan"))
    lean = tw.hold_tgt.reshape(3, 2, 29).clone()
    lean[:, 0, [4, 10]] += 0.15                          # robot A leans forwards, B stands
    lean[:, 1] = float("nan")
    for _ in range(15):
        tw.step(lean)
    snap = tw.snapshot([0])[0]
    tw.load([1], snap)                                  # now: world 1 goes on as world 0 from here
    tw.load([2], snap, at_step=int(tw.k[2]) + 1)        # at world 2's next step: one step behind
    q1, r1 = [], []
    for _ in range(40):
        tw.step(lean)
        assert float((tw.qpos[0] - tw.qpos[1]).abs().max()) == 0.0
        q1.append(tw.qpos[1].clone())
        r1.append(tw.snapshot([1])[0])
        if len(q1) > 1:                                 # world 2 now = world 1 one step ago (world 2's load re-ran
            # the kinematics of every world, as a GpuTwin.reset does: world 1's next step then started from them
            # instead of its last physics step's: 1e-7 m)
            assert float((tw.qpos[2] - q1[-2]).abs().max()) < 1e-5
            a, b = tw.snapshot([2])[0], r1[-2]
            assert a["race"] == b["race"]
            for x, y in zip(a["robots"], b["robots"]):
                rx, ry = x["race"], y["race"]
                assert {k: v for k, v in rx.items() if k not in ("progress", "front")} == \
                    {k: v for k, v in ry.items() if k not in ("progress", "front")}
                assert abs(rx["front"] - ry["front"]) < 1e-5 and abs(rx["progress"] - ry["progress"]) < 1e-5
    for key in ("status", "cleared", "progress", "knocked", "start_move", "down_since"):
        a = getattr(tw, key)
        assert torch.equal(a[0], a[1]), key
    snap = tw.snapshot([0])[0]
    tw.load([1], snap, lanes=[5, 4])                    # the duel's robots swapped
    dy = tw.lane_y[5] - tw.lane_y[4]
    q0, q1 = tw.root()[0], tw.root()[1]
    assert torch.allclose(q1[0, 1] - q0[0, 1], torch.tensor(dy, dtype=q0.dtype), atol=1e-9)
    assert torch.allclose(q1[1, 1] - q0[1, 1], torch.tensor(-dy, dtype=q0.dtype), atol=1e-9)
    assert torch.equal(tw.own_hurdle_q()[0], tw.own_hurdle_q()[1]) and tw.lane[1].tolist() == [5, 4]
    assert torch.equal(tw.status[0], tw.status[1]) and torch.equal(tw.cleared[0], tw.cleared[1])
    if not _match_python():
        print("  (RO_MATCH_PYTHON with MuJoCo 3.3.7 not set: the match side skipped)")
        return
    import track_parity as TP
    rep = TP.run(n=3, seed=1, device="cpu", procs=3, trials=("referee",))   # start, limp, lane from match states
    assert rep["referee"]["same_events"] == 1.0, rep["referee"]


def test_track_parity():
    """The track twin against the match world (seat/track_parity.py): the referee on the match's own states, the
    free physics from the same states and rows, the knock-over force; TRACK_PARITY_N episodes (default 9: each
    scenario once; 0 skips), within track_parity.TOL. Needs the kit's Python and RO_MATCH_PYTHON (MuJoCo 3.3.7)."""
    n = int(os.environ.get("TRACK_PARITY_N", "9"))
    if n <= 0 or not _kit() or not _match_python():
        print("  (needs the kit's Python, RO_MATCH_PYTHON and TRACK_PARITY_N > 0: skipped)")
        return
    import torch
    import track_parity as TP
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    rep = TP.run(n=n, seed=0, device=dev, procs=int(os.environ.get("TRACK_PARITY_PROCS", "8")))
    print(json.dumps({"referee": rep["referee"]["same_events"], "physics": rep["physics"]["same_rules"],
                      "stand_pelvis_mm": rep["physics"]["stand_pelvis_mm"], "hurdle": rep["hurdle"]["down_agree"]}))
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
