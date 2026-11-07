"""beachvolleyball's adoption of the GPU training kit (docs/gpu_training_kit.md section 6): the seat's twin model and
chain are the match's (seat/make_twin.py), the twin's robot is the match world's robot 0 body for body, the kit's CPU
chain steps the match's OpenArbiter command bit for bit (the joint sensors off, and on with the match's sensor
stream), the toolkit manifest's sha256 hold, and the GPU twin agrees with the CPU chain on the match's MuJoCo within
the kit's tolerances (bodies/gpu/parity.py). Run: python3 tests/test_gpu_kit.py (the parity part needs the kit's
Python with a GPU, /opt/train/bin/python, and RO_MATCH_PYTHON = a Python with MuJoCo 3.3.7; it skips otherwise)."""
from __future__ import annotations

import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, ROOT, os.path.join(HERE, "seat"), os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402

MATCH_MUJOCO = mujoco.__version__ == "3.3.7"


def test_twin_files_are_the_match():
    """seat/g1_twin.xml and seat/g1_chain.json = what seat/make_twin.py writes from the library and the sport now
    (rerun it when the body, the arbiter, the robot's mount or the sand change)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    from bodies.gpu.chain import Chain
    assert open(MT.MODEL).read() == MT.model_xml()
    shipped = Chain.from_json(MT.CHAIN)
    assert shipped.same_as(MT.chain_of()) == []
    assert shipped.prefix == "r0_" and sum(shipped.agent) == 29 and shipped.latency_physics_steps == 0
    assert shipped.control_dt == 0.01 and shipped.physics_dt == 0.002
    assert shipped.gains == "capped" and shipped.feedforward and shipped.sensing is not None
    assert shipped.damping == "implicit"


def test_court_files_are_the_match():
    """seat/g1_court_twin.xml (the match's four robots, the net, the sand; same physics as world.scene_xml, checked as
    it is written) and seat/g1_court.json (the numbers of court.py, referee.py, plugin.py, world.py, robot.py and
    sport.toml [spec] that court_gpu.py reads) = what seat/make_twin.py writes now."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_twin as MT
    assert open(MT.COURT_MODEL).read() == MT.court_model_xml()
    assert json.load(open(MT.COURT)) == json.loads(json.dumps(MT.court_facts()))


def test_twin_robot_is_the_match_robot():
    """The twin's robot and the match world's robot 0 (world.scene_xml, four robots, robot.contact_bits
    as World sets them) have the same bodies, joints, motors, sites, collision geoms, contact bits and self-collision
    pairs, number for number, on the same sand and <option>: only the net, the ball, the other robots and the venue
    are left out."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import numpy as np
    import make_twin as MT
    import plugin
    import robot as RB
    import world as W
    try:                                         # the match's scene with its looks (their textures need PIL); without
        import PIL  # noqa: F401                 # PIL the physics' copy (the looks change nothing: test_beachvolleyball.py)
        looks = True
    except ImportError:
        looks = False
    t = mujoco.MjModel.from_xml_path(MT.MODEL)
    w = mujoco.MjModel.from_xml_string(W.scene_xml(plugin.S, plugin.WIND_POLES, looks=looks, n=RB.N))
    RB.contact_bits(w, RB.N)                     # as World.__init__ (a World's servo rewrites the damping afterwards)
    MT.dynamic_bits(w)                           # the bits MuJoCo acts on (the palm boxes: their pairs only)
    for f in ("timestep", "integrator", "cone", "jacobian", "solver", "iterations", "tolerance", "ls_iterations",
              "noslip_iterations", "impratio", "gravity", "wind", "density", "viscosity", "o_margin", "disableflags",
              "enableflags"):
        assert np.array_equal(getattr(t.opt, f), getattr(w.opt, f)), f

    def ids(m, obj, n):
        return {mujoco.mj_id2name(m, obj, i): i for i in range(n) if mujoco.mj_id2name(m, obj, i)}

    tb, wb = ids(t, mujoco.mjtObj.mjOBJ_BODY, t.nbody), ids(w, mujoco.mjtObj.mjOBJ_BODY, w.nbody)
    pelvis = wb["r0_pelvis"]
    robot = [n for n, i in wb.items() if w.body_rootid[i] == pelvis]
    assert sorted(robot) == sorted(n for n in tb if n != "world"), "the twin's bodies are the match robot 0's"
    for n in robot:
        a, b = tb[n], wb[n]
        for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "body_contype",
                  "body_conaffinity"):
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (n, f)
    tj, wj = ids(t, mujoco.mjtObj.mjOBJ_JOINT, t.njnt), ids(w, mujoco.mjtObj.mjOBJ_JOINT, w.njnt)
    assert all(n in wj for n in tj) and len(tj) == sum(1 for n in wj if n.startswith("r0_"))
    for n, a in tj.items():
        b = wj[n]
        assert np.array_equal(t.jnt_range[a], w.jnt_range[b]) and t.jnt_type[a] == w.jnt_type[b], n
        for f in ("dof_armature", "dof_damping", "dof_frictionloss"):
            assert getattr(t, f)[t.jnt_dofadr[a]] == getattr(w, f)[w.jnt_dofadr[b]], (n, f)
    ta, wa = ids(t, mujoco.mjtObj.mjOBJ_ACTUATOR, t.nu), ids(w, mujoco.mjtObj.mjOBJ_ACTUATOR, w.nu)
    assert ta.keys() == {n for n in wa if n.startswith("r0_")}
    for n, a in ta.items():
        for f in ("actuator_ctrlrange", "actuator_gear", "actuator_gainprm", "actuator_biasprm"):
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[wa[n]]), (n, f)
    ts, ws = ids(t, mujoco.mjtObj.mjOBJ_SITE, t.nsite), ids(w, mujoco.mjtObj.mjOBJ_SITE, w.nsite)
    for n, a in ts.items():
        assert np.array_equal(t.site_pos[a], w.site_pos[ws[n]]) and np.array_equal(t.site_quat[a], w.site_quat[ws[n]]), n
    geom_fields = ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_solref", "geom_solimp",
                   "geom_solmix", "geom_priority", "geom_contype", "geom_conaffinity", "geom_condim", "geom_margin",
                   "geom_gap")
    tg, wg = ids(t, mujoco.mjtObj.mjOBJ_GEOM, t.ngeom), ids(w, mujoco.mjtObj.mjOBJ_GEOM, w.ngeom)
    assert set(tg) <= set(wg)
    for n, a in tg.items():
        for f in geom_fields:
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[wg[n]]), (n, f)
    coll = lambda m, g: m.geom_contype[g] or m.geom_conaffinity[g]   # noqa: E731
    mine = [g for g in range(w.ngeom) if w.body_rootid[w.geom_bodyid[g]] == pelvis and coll(w, g)]
    twin = [g for g in range(t.ngeom) if t.geom_bodyid[g] != 0 and coll(t, g)]
    assert len(mine) == len(twin)                 # every collision geom of robot 0, in order (unnamed ones too;
                                                  # the visual ones are dropped: bodies/gpu/model.py)
    for a, b in zip(twin, mine):
        assert mujoco.mj_id2name(t, mujoco.mjtObj.mjOBJ_BODY, t.geom_bodyid[a]) == \
            mujoco.mj_id2name(w, mujoco.mjtObj.mjOBJ_BODY, w.geom_bodyid[b])
        for f in geom_fields:
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (a, f)
    tp = {mujoco.mj_id2name(t, mujoco.mjtObj.mjOBJ_PAIR, i): i for i in range(t.npair)}
    wp = {mujoco.mj_id2name(w, mujoco.mjtObj.mjOBJ_PAIR, i): i for i in range(w.npair)}
    assert set(tp) == {p for p in wp if p.startswith("r0_")}, "the robot's self-collision pairs"
    gname = lambda m, g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)   # noqa: E731
    for n, a in tp.items():
        b = wp[n]
        assert (gname(t, t.pair_geom1[a]), gname(t, t.pair_geom2[a])) == (gname(w, w.pair_geom1[b]),
                                                                          gname(w, w.pair_geom2[b])), n
        for f in ("pair_dim", "pair_solref", "pair_solreffriction", "pair_solimp", "pair_margin", "pair_gap",
                  "pair_friction"):
            assert np.array_equal(getattr(t, f)[a], getattr(w, f)[b]), (n, f)
    assert t.nexclude == w.nexclude == 0 and t.neq == w.neq == 0


def _match_against_chain(sensing):
    """CpuChain and the match's OpenArbiter (sensing: off, or the match's sensors on seed 0's stream 0) from a
    placement, the pelvis held: 80 control steps of one joints command as an Engineer seat sends it (80 rows of all
    29 targets, one step of 0.5 rad on some joints and one row past a range: saturated at the speed limits and the
    ranges; qd; feed-forward tau; kp / kd per joint, two kp above the stability bound: clipped). The largest joint
    difference."""
    import numpy as np
    import make_twin as MT
    from bodies.gpu import chain as CH
    m = mujoco.MjModel.from_xml_path(MT.MODEL)
    d, rig, arb = MT.rig_of(m, sensing="match" if sensing else None)
    c = CH.Chain.from_json(MT.CHAIN)
    if not sensing:
        c.sensing = None
    rq, rv = rig.fqadr, rig.fvadr
    pose, q0 = d.qpos[rq:rq + 7].copy(), d.qpos[arb.qadr].copy()
    cc = CH.CpuChain(m, c)
    cc.reset(q=q0, root_pose=pose, hold_root_s=100.0)
    cc.d.qpos[:], cc.d.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, cc.d)
    cc.row = q0.copy()
    if sensing:
        assert arb.sense is not None and arb.sense.samples == 0
        cc.rng = copy.deepcopy(arb.sense.rng)          # the same draws, in the same order (one per physics step)
    n, steps = c.n, 80
    rows = np.array([q0 + 0.03 * np.sin(2 * np.pi * 0.7 * (k + 1) * 0.01 + np.arange(n)) for k in range(steps)])
    rows[40:, [3, 9, 18, 25]] += 0.5                   # knees, elbows: past the speed limit in one step
    rows[60, 13] = c.hi[13] + 0.2                      # the waist roll past its range
    qd = 0.2 * np.cos(np.arange(n))
    tau = 0.5 * np.sin(np.arange(n))
    kp = c.kp * 1.5
    kp[[0, 15]] = c.kp_max[[0, 15]] * 2.0             # clipped at the stability bound
    kd = c.kd * 1.2
    assert arb.command(d, q=rows, qd=qd, tau=tau, kp=kp, kd=kd) is None
    for k in range(steps):
        arb.begin_step(d)
        for j in range(1, arb.substeps + 1):
            arb.apply(d, j)
            mujoco.mj_step(m, d)
            d.qpos[rq:rq + 7], d.qvel[rv:rv + 6] = pose, 0.0
        cc.step(rows[k], qd=qd, tau=tau, kp=kp, kd=kd)
        assert np.array_equal(cc.row, arb.q_b), k     # the same saturated targets
    assert cc.saturations > 0 and arb.saturation()
    return float(np.abs(d.qpos[arb.qadr] - cc.d.qpos[cc.qadr]).max())


def test_cpu_chain_is_the_arbiter():
    """CpuChain and the match's OpenArbiter (world.py OPEN_ARB, the Engineer seat's walkerless robot) step the twin
    model identically: the joint sensors off, and on (the chain's sensor model with the match's sensor stream)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    assert _match_against_chain(sensing=False) == 0.0
    assert _match_against_chain(sensing=True) == 0.0


def test_toolkit_manifest():
    from skilleval import toolkit as tk
    assert not tk.problems(os.path.join(HERE, "seat", "toolkit.toml"), "beachvolleyball", "low")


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
    if rep.get("sensing") is not None:
        print(json.dumps({"sensing": rep["sensing"]}))
    assert rep["failures"] == [], rep["failures"]


# ---------------------------------------------------------------------------------------------- the court twin
def _kit():
    """(torch, court_gpu) with a GPU, else None (the court twin's tests need the kit's Python)."""
    try:
        import torch
        import mujoco_warp  # noqa: F401
    except ImportError:
        print("  (not the kit's Python: skipped)")
        return None
    if not torch.cuda.is_available():
        print("  (no GPU: skipped)")
        return None
    import court_gpu as CG
    return torch, CG


def _cpu_rally(CG, ri, rf):
    """referee.Rally from a world's rally_i / rally_f row."""
    import referee as RF
    g = lambda k: int(ri[CG.I[k]])  # noqa: E731
    r = RF.Rally(g("server"), g("serving_side"), float(rf[CG.F["whistle_t"]]))
    r.tossed, r.toss_t, r.served, r.hits, r.owner = bool(g("tossed")), float(rf[CG.F["toss_t"]]), bool(g("served")), \
        g("hits"), g("owner")
    r.received, r.last_side, r.blocked, r.attack_done = bool(g("received")), g("last_side"), bool(g("blocked")), \
        bool(g("attack_done"))
    if g("has_last"):
        kind = {CG.SERVE: "serve", CG.HIT: "touch", CG.LAUNCH: "launch"}[g("last_kind")]
        r.last = {"kind": kind, "robot": g("last_robot"), "t": float(rf[CG.F["last_t"]]),
                  "t0": float(rf[CG.F["last_t0"]])}
    return r


def _cpu_same(CG, r, ri, rf) -> list:
    """The fields where a referee.Rally and a kernel row differ."""
    bad = []
    g = lambda k: int(ri[CG.I[k]])  # noqa: E731
    for k, v in (("tossed", r.tossed), ("served", r.served), ("hits", r.hits), ("owner", r.owner),
                 ("received", r.received), ("last_side", r.last_side), ("blocked", r.blocked),
                 ("attack_done", r.attack_done), ("has_last", r.last is not None)):
        if int(v) != g(k):
            bad.append((k, int(v), g(k)))
    if r.last is not None:
        kind = {"serve": CG.SERVE, "touch": CG.HIT, "launch": CG.LAUNCH}[r.last["kind"]]
        for k, v in (("last_kind", kind), ("last_robot", r.last["robot"])):
            if int(v) != g(k):
                bad.append((k, int(v), g(k)))
        for k, v in (("last_t", r.last["t"]), ("last_t0", r.last.get("t0", r.last["t"]))):
            if abs(v - float(rf[CG.F[k]])) > 1e-12:
                bad.append((k, v, float(rf[CG.F[k]])))
    if r.tossed and abs(r.toss_t - float(rf[CG.F["toss_t"]])) > 1e-12:
        bad.append(("toss_t", r.toss_t, float(rf[CG.F["toss_t"]])))
    return bad


def _cpu_step(CG, r, ev, w, sides, t_end, end_xy, ball_p, bump, cap_s):
    """plugin.Volley.step's referee part for world w of a StepEvents: the clocks, the events in the world's order
    (World.step: per physics step the net touches, the toss, the ball steps' touches, crossing / under, antenna,
    landing), then the robots' contacts; returns referee.decide's outcome or None."""
    import math
    import referee as RF
    out = RF.serve_clock(r, t_end) or RF.rally_clock(r, t_end, cap_s)
    f = lambda x: float(x)  # noqa: E731

    def intruders(side):
        res = []
        for j in range(CG.R):
            sj = int(sides[j])
            x, y = f(end_xy[j, 0]), f(end_xy[j, 1])
            if sj != side and x * sj < 0 and math.hypot(x - f(ball_p[0]), y - f(ball_p[1])) < RF.INTERFERE_M:
                res.append(j)
        return res
    evs = []
    for s in range(CG.SUB):
        for i in range(CG.R):
            if bool(ev.net[s, w, i]):
                evs.append({"kind": "net", "robot": i, "side": int(sides[i]), "t": round(f(ev.t_phys[s, w]), 4)})
        if bool(ev.toss[s, w]):
            evs.append({"kind": "toss", "robot": int(ev.toss_robot[s, w]), "t": f(ev.toss_t[s, w])})
        for j in range(CG.BALL_SUB):
            b = s * CG.BALL_SUB + j
            t = f(ev.t_ball[b, w])
            for i in range(CG.R):
                if bool(ev.touch[b, w, i]):
                    side = int(sides[i])
                    evs.append({"kind": "touch", "robot": i, "side": side, "t": t,
                                "part": "palm" if int(ev.touch_part[b, w, i]) == CG.PALM else "body",
                                "palm_x": f(ev.touch_at[b, w, i, 0]), "palm_z": f(ev.touch_at[b, w, i, 2]),
                                "robot_x": f(ev.root_xy[s, w, i, 0]), "robot_y": f(ev.root_xy[s, w, i, 1]),
                                "vx": f(ev.touch_vx[b, w, i]), "top": 0.0, "near": intruders(side)})
            if bool(ev.cross[b, w]):
                evs.append({"kind": "cross", "t": t, "point": [f(x) for x in ev.cross_point[b, w]],
                            "inside": bool(ev.cross_inside[b, w])})
            if bool(ev.under[b, w]):
                evs.append({"kind": "under", "t": t})
            if bool(ev.antenna[b, w]):
                evs.append({"kind": "antenna", "t": t})
            if bool(ev.land[b, w]):
                evs.append({"kind": "land", "t": t, "point": [f(ev.land_point[b, w, 0]), f(ev.land_point[b, w, 1])],
                            "top": 0.0})
    for e in evs:
        if out:
            break
        out = RF.decide(r, e)
    if not out and bump:
        x = 0.5 * -bump                                       # a contact point on the faulting side's opponent's half
        out = RF.decide(r, {"kind": "bump", "robots": [0, 2], "sides": [bump, -bump], "t": t_end,
                            "point": [x, 0.0, 0.5]})
    return out


def test_court_referee_is_referee_py():
    """The court twin's referee kernel decides as referee.py (plugin.Volley.step's order) over random event streams:
    4096 worlds x 150 control steps of random touches (palms and bodies, near the net and away), net touches, tosses,
    crossings in and outside the crossing space, passes under, antennae, landings in and out, robots' contacts, the
    service and rally clocks, from fresh services, launches and random rallies: every outcome (the winning half, the
    rule and its text) and every field of the rally equal."""
    kit = _kit()
    if kit is None:
        return
    torch, CG = kit
    import referee as RF
    import court as CO
    dev = torch.device("cuda:0")
    N, steps, cap = 4096, 150, 30.0
    g = torch.Generator(device=dev)
    g.manual_seed(7)
    U = lambda *s: torch.rand(*s, generator=g, device=dev)  # noqa: E731
    ri = torch.zeros(N, len(CG.RI), dtype=torch.int32, device=dev)
    rf = torch.zeros(N, len(CG.RF_), dtype=torch.float64, device=dev)
    clock = (U(N).double() * 20.0)
    clock = torch.round(clock / 0.002) * 0.002
    sides = torch.where(U(N, 1) < 0.5, -1, 1).int() * torch.tensor([1, 1, -1, -1], device=dev).int()

    def fresh(w):
        k = len(w)
        ri[w] = 0
        rf[w] = 0.0
        team0 = sides[w, 0]
        serving = torch.where(U(k) < 0.5, team0, -team0)
        srv = torch.where(serving == team0, torch.where(U(k) < 0.5, 0, 1), torch.where(U(k) < 0.5, 2, 3)).int()
        ri[w, CG.I["server"]], ri[w, CG.I["serving_side"]] = srv, serving
        ri[w, CG.I["last_robot"]], ri[w, CG.I["active"]] = -1, 1
        back = torch.where(U(k) < 0.1, 28.0 + U(k).double() * 4.0, U(k).double() * 6.0) * (U(k) < 0.4).double()
        rf[w, CG.F["whistle_t"]] = clock[w] - back                # some near the service clock, some the rally cap
        mode = U(k)
        lau = mode < 0.3                                      # a launch (plugin.Volley.launch)
        mid = (mode >= 0.3) & (mode < 0.6)                    # a random rally under way
        for key, val in (("tossed", 1), ("served", 1), ("hits", 1), ("attack_done", 1), ("has_last", 1),
                         ("last_kind", CG.LAUNCH)):
            ri[w[lau], CG.I[key]] = val
        ri[w[lau], CG.I["owner"]] = serving[lau]
        ri[w[lau], CG.I["last_side"]] = serving[lau]
        rf[w[lau], CG.F["last_t"]] = rf[w[lau], CG.F["last_t0"]] = rf[w[lau], CG.F["whistle_t"]]
        m = w[mid]
        km = len(m)
        if km:
            own = torch.where(U(km) < 0.5, 1, -1).int()
            ri[m, CG.I["tossed"]] = ri[m, CG.I["served"]] = 1
            ri[m, CG.I["owner"]] = own
            ri[m, CG.I["hits"]] = (U(km) * 4).int()
            ri[m, CG.I["received"]] = (U(km) < 0.8).int()
            ri[m, CG.I["has_last"]] = 1
            ri[m, CG.I["last_robot"]] = (U(km) * 4).int()
            ri[m, CG.I["last_kind"]] = torch.where(U(km) < 0.2, CG.SERVE, CG.HIT).int()
            ri[m, CG.I["last_side"]] = own
            ri[m, CG.I["blocked"]] = (U(km) < 0.2).int()
            ri[m, CG.I["attack_done"]] = (U(km) < 0.5).int()
            lt = clock[m] - torch.round(U(km).double() * 300) * 0.001
            rf[m, CG.F["last_t"]] = torch.round(lt * 1e4) / 1e4
            rf[m, CG.F["last_t0"]] = torch.round((lt - torch.round(U(km).double() * 150) * 0.001) * 1e4) / 1e4
    fresh(torch.arange(N, device=dev))
    ev = CG.StepEvents(N, dev)
    point = torch.zeros(N, dtype=torch.int32, device=dev)
    mism, decided, kinds = [], 0, {}
    for k in range(steps):
        ev.clear()
        tossed = ri[:, CG.I["tossed"]] == 1
        for s in range(CG.SUB):
            clock = clock + 0.002
            ev.t_phys[s] = clock
            for j in range(CG.BALL_SUB):
                ev.t_ball[s * CG.BALL_SUB + j] = torch.round((clock - (CG.BALL_SUB - 1 - j) * 0.001) * 1e4) / 1e4
            ev.net[s] = U(N, CG.R) < 0.002
            ev.toss[s] = ~tossed & (U(N) < 0.08)
            ev.toss_t[s] = ev.t_phys[s] - 0.002 * (U(N) < 0.5).double()
            ev.toss_robot[s] = ri[:, CG.I["server"]].long()
            xy = torch.stack([(U(N, CG.R) - 0.5) * 2 * (CO.HALF_L + 1.5), (U(N, CG.R) - 0.5) * 2 * (CO.HALF_W + 1.0)], -1)
            ev.root_xy[s] = xy
        sb = CG.SB
        server = ri[:, CG.I["server"]].long()
        favor = torch.zeros(sb, N, CG.R, dtype=torch.bool, device=dev)
        favor[:, torch.arange(N, device=dev), server] = True               # the server touches more often
        ev.touch = (U(sb, N, CG.R) < 0.004) | (favor & (U(sb, N, CG.R) < 0.01))
        ev.touch_part = (U(sb, N, CG.R) < 0.3).int()
        ev.touch_at = torch.stack([(U(sb, N, CG.R) - 0.5) * 3.0, (U(sb, N, CG.R) - 0.5) * 4,
                                   0.6 + U(sb, N, CG.R) * 1.6], -1)
        ev.touch_vx = (U(sb, N, CG.R) - 0.5) * 16
        ev.cross = U(sb, N) < 0.01
        ev.cross_inside = U(sb, N) < 0.7
        ev.cross_point = (U(sb, N, 3) - 0.5)
        ev.under = U(sb, N) < 0.0005
        ev.antenna = U(sb, N) < 0.0005
        ev.land = U(sb, N) < 0.003
        ev.land_point = torch.stack([(U(sb, N) - 0.5) * 2 * (CO.HALF_L + 1.0), (U(sb, N) - 0.5) * 2 * (CO.HALF_W + 1.0)], -1)
        end_xy = ev.root_xy[-1] + (U(N, CG.R, 2) - 0.5) * 0.02
        ball_p = torch.stack([(U(N) - 0.5) * 3.0, (U(N) - 0.5) * 4.0, U(N) * 2], -1)
        bump = torch.where(U(N) < 0.003, torch.where(U(N) < 0.5, -1, 1), 0).int()
        before_i, before_f = ri.cpu().numpy().copy(), rf.cpu().numpy().copy()
        CG.run_referee(ri, rf, sides, ev, clock, end_xy, ball_p, torch.ones(N, dtype=torch.bool, device=dev), bump,
                       cap, point, "cuda:0")
        torch.cuda.synchronize()
        Ri, Rf, P = ri.cpu().numpy(), rf.cpu().numpy(), point.cpu().numpy()
        evc = type("E", (), {kk: getattr(ev, kk).cpu() for kk in vars(ev)})()
        sd, exy, bp, bm, ce = sides.cpu(), end_xy.cpu(), ball_p.cpu(), bump.cpu(), clock.cpu()
        for w in range(N):
            if not before_i[w, CG.I["active"]]:
                continue
            r = _cpu_rally(CG, before_i[w], before_f[w])
            out = _cpu_step(CG, r, evc, w, sd[w], float(ce[w]), exy[w], bp[w], int(bm[w]), cap)
            if bool(out) != bool(P[w]):
                mism.append((k, w, "decided", out, int(P[w]), CG.RULES[int(Ri[w, CG.I["rule"]])]))
            elif out:
                decided += 1
                kinds[out[1:]] = kinds.get(out[1:], 0) + 1
                got = (int(Ri[w, CG.I["winner"]]), *CG.RULES[int(Ri[w, CG.I["rule"]])])
                if got != tuple(out):
                    mism.append((k, w, "outcome", out, got))
            if not out:
                bad = _cpu_same(CG, r, Ri[w], Rf[w])
                if bad:
                    mism.append((k, w, "state", bad))
            if len(mism) > 20:
                break
        assert not mism, mism[:10]
        done = torch.as_tensor(P, device=dev).bool()
        if bool(done.any()):
            fresh(done.nonzero().flatten())
    print(f"  {decided} rallies decided, {len(kinds)} outcomes: " +
          ", ".join(f"{a} {n}" for (a, _), n in sorted(kinds.items(), key=lambda x: -x[1])))
    want = {(a, b) for a, b in CG.RULES[1:]}
    assert want <= set(kinds), want - set(kinds)


# ---------------------------------------------------------------------------------------------- the twin's ball
def test_ball_numbers_are_the_match():
    """seat/ball_twin.json = what seat/make_ball.py writes from the match's files now (rerun it when the ball, the
    court, the steps, the carry, the wind or the drill's ranges change)."""
    if not MATCH_MUJOCO:
        print("  (not the match's MuJoCo: skipped)")
        return
    import make_ball as MB
    assert open(MB.OUT).read() == MB.text()


def test_ball_parity():
    """The twin's ball (seat/ball_gpu.py, ball_shots.py) against the match's (seat/ball_parity.py, every trial; the
    match's side on RO_MATCH_PYTHON)."""
    if _kit() is None:
        return
    if not os.environ.get("RO_MATCH_PYTHON"):
        print("  (no RO_MATCH_PYTHON: skipped)")
        return
    import ball_parity as BP
    rep = BP.run(n=512, n_moving=64, procs=max(1, (os.cpu_count() or 2) // 2))
    print(json.dumps({t: {k: v for k, v in rep[t].items() if not isinstance(v, dict) or "median" in v}
                      for t in ("static", "flight", "shots", "moving")}))
    assert rep["failures"] == [], rep["failures"]


def _court_twin(torch, CG, n, chain_sensing=None):
    from bodies.gpu.chain import Chain
    c = Chain.from_json(os.path.join(HERE, "seat", "g1_chain.json"))
    c.sensing = chain_sensing
    return CG.CourtTwin(os.path.join(HERE, "seat", "g1_court_twin.xml"), c, num_envs=n, device="cuda:0", ball=False)


EXACT = ("rally_i", "score", "half", "serving", "server", "last_server", "scored", "set_over", "launched")
TIMES = ("rally_f", "down_for")                     # seconds relative to each world's clock
TRANSFER_TOL = {"joint_rad": 1e-4, "root_mm": 0.05, "root_deg": 0.01}   # while the contact points agree;
# measured over 10 runs each (copies, turned round): RTX 4090 <= 1.8e-6 / 2.4e-6 rad, 0.0010 / 0.0017 mm,
# 8.9e-5 / 1.5e-4 deg; RTX PRO 6000 <= 2.1e-6 / 6.5e-6 rad, 0.0012 / 0.0025 mm, 1.5e-4 / 3.1e-4 deg


def _same_state(torch, a: dict, b: dict, times: bool = True) -> list:
    """The snapshot fields that differ: the rally, the score and the turn exactly; the times to 1e-9 s (with times;
    down_for depends on the falls)."""
    bad = [k for k in EXACT if not bool((a[k] == b[k]).all())]
    return bad + [k for k in (TIMES if times else ("rally_f",)) if not bool(torch.allclose(a[k], b[k], rtol=0.0, atol=1e-9))]


def _robots_apart(torch, tw, CG, qa, qb) -> tuple:
    """(joints rad, roots mm, root rotation deg): the largest difference of two worlds' qpos (rows of (k, nq))."""
    q7 = tw.rq7
    pos = torch.cat([q7[i, :3] for i in range(CG.R)])
    jq = tw.jq
    dj = float((qa[:, jq] - qb[:, jq]).abs().max())
    dr = 1e3 * float((qa[:, pos] - qb[:, pos]).abs().max())
    ang = 0.0
    for i in range(CG.R):                            # the angle of qa^-1 qb (either sign of the quaternion)
        u, v = qa[:, q7[i, 3:]].double(), qb[:, q7[i, 3:]].double()
        rel = CG._quat_mul(torch.cat([u[:, :1], -u[:, 1:]], 1), v)
        ang = max(ang, float(2 * torch.rad2deg(torch.asin(rel[:, 1:].norm(dim=1).clamp(max=1.0))).max()))
    return dj, dr, ang


CONTACT_KINDS = 5                                    # foot-sand, other part-sand, net, self, another robot


def _contact_counts(torch, tw, CG, foot):
    """(N, 4, 5) int: each robot's contact points of each kind after the physics step (MuJoCo Warp's contacts)."""
    nc = int(tw.nacon[0])
    g = tw.contact_geom[:nc].long()
    w = tw.contact_world[:nc].long()
    o0, o1 = tw.owner[g[:, 0]], tw.owner[g[:, 1]]
    fl0, fl1 = g[:, 0] == tw.floor_geom, g[:, 1] == tw.floor_geom
    nt0, nt1 = g[:, 0] == tw.net_geom, g[:, 1] == tw.net_geom
    r = torch.where(o0 >= 0, o0, o1)
    other = torch.where(fl0 | nt0, g[:, 1], g[:, 0])
    kind = torch.where(fl0 | fl1, torch.where(foot[other], 0, 1),
                       torch.where(nt0 | nt1, 2, torch.where(o0 == o1, 3, 4)))
    keys = [(w * CG.R + r.clamp_min(0)) * CONTACT_KINDS + kind]
    two = (o0 >= 0) & (o1 >= 0) & (o0 != o1)                 # a contact of two robots counts for both
    keys.append(((w * CG.R + o1.clamp_min(0)) * CONTACT_KINDS + 4)[two])
    sel = [r >= 0, torch.ones(int(two.sum()), dtype=torch.bool, device=r.device)]
    out = torch.zeros(tw.n_envs * CG.R * CONTACT_KINDS, device=r.device)
    for k_, m_ in zip(keys, sel):
        out.index_add_(0, k_[m_], torch.ones(int(m_.sum()), device=r.device))
    return out.view(tw.n_envs, CG.R, CONTACT_KINDS).int()


def test_court_transfer_and_mirror():
    """Cross-world transfer and the mirror, mid-rally, at the places of a service on the platform's gains: "stand"
    (the robots free: they start to tip at about 0.9 s and fall at about 1.3 s) and "arms" (robots 1 and 2 raising
    their arms forward, every root held from the snapshot on). A world's snapshot at 0.4 s is written into two other
    worlds (one 7.25 s later on its clock) and back into itself; the turned-round snapshot (the teams' slots swapped)
    into a fourth, which gets the commands of the swapped slots; into a fifth the snapshot with its joints nudged by
    1e-6 rad (for scale). Turned round twice the snapshot is itself. Over the 1.5 s on: the rally, the score and the
    turn equal in the four at every step, each robot's first fall within a step. The robots: MuJoCo Warp is not
    bit-reproducible; in resting contact its steps agree to float32 rounding, but when rounding moves a contact
    point's appearing by one physics step (a foot tipping, a palm meeting the thigh) or a contact slides, worlds of
    one state jump apart (up to 3e-3 rad at once in identical copies). So the robots are compared while each world
    has the same contact points as world 0 at every physics step (the fourth's robots in their swapped slots), at
    least 30 control steps: within TRANSFER_TOL (the measured spread: its comment)."""
    kit = _kit()
    if kit is None:
        return
    torch, CG = kit
    import court_parity as CP
    S = CP.make_scenarios(n_wave=1, seed=3)
    mr = CG.MIRROR_ROBOT
    report = {}
    for name, src, held in (("stand", "stand", False), ("arms", "net0", True)):
        rows = torch.as_tensor(S["rows"][S["names"].index(src)], device="cuda:0")      # (K, 4, 29)
        tw = _court_twin(torch, CG, 5)
        m = tw.m
        foot = torch.as_tensor([CP.is_foot(m, g) for g in range(m.ngeom)], device="cuda:0")
        counts = []
        contacts = tw._contacts

        def hook(s_, contacts=contacts, tw=tw, foot=foot):
            contacts(s_)
            counts.append(_contact_counts(torch, tw, CG, foot))

        tw._contacts = hook
        tw.reset()
        tw.next_rally()
        k0 = 40
        for k in range(k0):
            tw.step(rows[k])
        tw.clock[2] += 7.25
        snap = tw.snapshot([0])
        twice = tw.mirror_snapshot(tw.mirror_snapshot(snap))             # turned round twice: the snapshot itself
        dj, dr, da = _robots_apart(torch, tw, CG, twice["qpos"], snap["qpos"])
        assert _same_state(torch, twice, snap) == [] and dj == dr == 0.0 and da < 1e-9 and \
            bool((twice["qvel"] == snap["qvel"]).all())
        tw.restore([0, 1, 2], snap)
        tw.restore([3], tw.mirror_snapshot(snap))
        nudged = {k_: (v.clone() if torch.is_tensor(v) else v) for k_, v in snap.items()}
        g = torch.Generator(device="cuda:0").manual_seed(7)
        nudged["qpos"][:, tw.jq] += 1e-6 * torch.randn(1, len(tw.jq), generator=g, device="cuda:0").to(snap["qpos"].dtype)
        tw.restore([4], nudged)
        if held:                                                         # the roots held where restore() put them
            tw.held_until[:] = tw.k + 10 ** 6
        same = {w: True for w in (1, 2, 3, 4)}                            # contact points as world 0's so far
        steps = {w: 0 for w in same}
        worst = {w: [0.0, 0.0, 0.0] for w in same}
        first_fall = torch.full((5, CG.R), -1, dtype=torch.long, device="cuda:0")
        for k in range(k0, k0 + 150):
            r = rows[k].expand(5, CG.R, CG.NJ).clone()
            r[3] = rows[k][mr]
            counts.clear()
            tw.step(r)
            cs = torch.stack(counts)                                     # (SUB, 5, 4, kinds)
            a, b = tw.snapshot([0, 1, 2]), tw.mirror_snapshot(tw.snapshot([3]))
            a0 = {key: v[:1] for key, v in a.items() if torch.is_tensor(v)}
            for w in (1, 2):
                assert _same_state(torch, {key: v[w:w + 1] for key, v in a.items() if torch.is_tensor(v)}, a0) == [], \
                    (name, k, w)
            assert _same_state(torch, b, a0, times=False) == [], (name, k, _same_state(torch, b, a0, times=False))
            fl = tw.fallen.clone()
            fl[3] = fl[3, mr]
            first_fall = torch.where((first_fall < 0) & fl, torch.full_like(first_fall, k), first_fall)
            ref = cs[:, 0]
            for w in same:
                mine = cs[:, w][:, mr] if w == 3 else cs[:, w]
                if same[w] and not bool((mine == ref).all()):
                    same[w] = False
                if not same[w]:
                    continue
                q = b["qpos"] if w == 3 else (tw.qpos[4:5] if w == 4 else a["qpos"][w:w + 1])
                d = _robots_apart(torch, tw, CG, q, a["qpos"][:1])
                worst[w] = [max(x, y) for x, y in zip(worst[w], d)]
                steps[w] += 1
        ff = first_fall[:4]
        assert bool(((ff[1:] - ff[:1]).abs() <= 1).all()) and bool(((ff[1:] >= 0) == (ff[:1] >= 0)).all()), \
            (name, ff.tolist())
        report[name] = {"compared_steps": {"copy": min(steps[1], steps[2]), "turned_round": steps[3], "nudged": steps[4]},
                        "copies": [round(max(x, y), 7) for x, y in zip(worst[1], worst[2])],
                        "turned_round": [round(x, 7) for x in worst[3]], "nudged": [round(x, 7) for x in worst[4]],
                        "first_fall": ff[0].tolist()}
        for w, lab in ((1, "copies"), (2, "copies"), (3, "turned_round")):
            for x, lim in zip(worst[w], (TRANSFER_TOL["joint_rad"], TRANSFER_TOL["root_mm"], TRANSFER_TOL["root_deg"])):
                assert x <= lim, (name, lab, report[name])
        assert min(steps.values()) >= 30, (name, "contacts differ within 30 steps", report[name])
    print("  " + json.dumps(report))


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
