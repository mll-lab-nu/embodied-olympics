"""WS4's tests (x1 speed, af_perf.py and af_contact.Digest): the batched paths are BIT-IDENTICAL to the per-robot /
per-contact code they stand for. Each test runs the world with the fast paths off (AMFOOTBALL_FASTPATH=0: the
per-robot PD writes, the per-contact ReferenceDigest, each robot's own policy weights) and on, side by side, and
compares after every control step: the state, the motors' commands and implicit damping, the contact digest (its
dicts and sets in their order), the events and the PD stages' counters.
Run alone (in the sport's image): python3 -m core.testkit tests sports/amfootball/plugin.py"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import af_contact  # noqa: E402
import af_perf  # noqa: E402
import af_world as F  # noqa: E402


def _world(fast, **kw):
    old = os.environ.get("AMFOOTBALL_FASTPATH")
    os.environ["AMFOOTBALL_FASTPATH"] = "1" if fast else "0"
    try:
        return F.World(seed=1, **kw)
    finally:
        if old is None:
            os.environ.pop("AMFOOTBALL_FASTPATH", None)
        else:
            os.environ["AMFOOTBALL_FASTPATH"] = old


def _digest(c):
    out = {k: (list(v.items()) if isinstance(v, dict) else sorted(v) if k == "pairs" else list(v)
               if isinstance(v, set) else v) for k, v in vars(c).items()}
    out["touch_sets"] = [(k, list(v)) for k, v in c.touch.items()]
    out["touch_any_sets"] = [(k, list(v)) for k, v in c.touch_any.items()]
    return out


def _lockstep(steps, rows_sd=0.0, **kw):
    """both worlds `steps` control steps; the joint-level robots get the same random rows every 0.5 s (rows_sd: their
    spread around the rest pose, rad: robots fall and pile)"""
    w0, w1 = _world(False, **kw), _world(True, **kw)
    assert w0._bpd is None and isinstance(w0.digest, af_contact.ReferenceDigest)
    assert w1._bpd is not None and w1._bpd.ok, "BatchPD fell back to the per-robot writes"
    assert type(w1.digest) is af_contact.Digest
    rng = np.random.default_rng(3)
    J = [r for r in F.ROBOTS if r in w0.joint]
    for k in range(steps):
        if w0.done:
            break
        rows = None
        if J and k % 25 == 0:
            rows = {r: np.clip(w0.rest_q + rng.normal(0, rows_sd, w0.rest_q.shape), w0._jlo[r], w0._jhi[r]) for r in J}
        for w in (w0, w1):
            if w.stopped:
                w.resume()
            if rows:
                for r in J:
                    w.jrow[r] = rows[r].copy()
            w.advance()
        for n in ("qpos", "qvel", "ctrl", "act", "qacc_warmstart"):
            assert np.array_equal(getattr(w0.d, n), getattr(w1.d, n)), f"step {k}: {n} differs"
        assert np.array_equal(w0.m.actuator_biasprm, w1.m.actuator_biasprm), f"step {k}: the implicit damping differs"
        assert _digest(w0.contacts) == _digest(w1.contacts), f"step {k}: the contact digest differs"
        assert w0.events == w1.events, f"step {k}: the events differ"
        assert all(w0.pd[r].act.stats == w1.pd[r].act.stats for r in F.ROBOTS), f"step {k}: PD counters differ"
    assert w0.state_sha() == w1.state_sha()
    return w0


def test_perf_skill_layer_is_bit_identical():
    """both teams scripted (skill layer: walking, get-up, tackles, a fumble and its recovery in the first 30 s)"""
    w = _lockstep(1500, scripted={"A": 2, "B": 3})
    evs = {e["ev"] for e in w.events}
    assert ("snap" in evs or "foul" in evs) and "fall" in evs, evs    # (WS1: whether the first snap is clean
                                                                      # depends on the levels' line-up)


def test_perf_joint_level_piles_are_bit_identical():
    """both teams at the joint level on random rows: robots fall and pile (~150 contacts per physics step)"""
    w = _lockstep(1000, rows_sd=0.35, joint=("A", "B"))
    assert sum(1 for e in w.events if e["ev"] == "fall") >= 8


def test_perf_shared_nets_are_the_same_weights():
    w = _world(True, scripted={"A": 2, "B": 3})
    nets = [w.skl[r]["loco"].net for r in F.ROBOTS if "loco" in w.skl[r] and hasattr(w.skl[r]["loco"], "net")]
    assert len(nets) == len(F.ROBOTS)
    assert all(n.W[0] is nets[0].W[0] and n.mean is nets[0].mean for n in nets)
    assert not nets[0].W[0].flags.writeable


def test_perf_batch_pd_refuses_other_stages():
    """a PD outside the batched stage (joint sensing, an instance override) makes BatchPD write per robot"""
    w = _world(True, joint=("A", "B"))
    pd = w.pd["A1"]
    pd.write = pd.write                               # an instance override: its own path
    assert not af_perf.BatchPD(w.pd, F.ROBOTS).ok
    del pd.write
    assert af_perf.BatchPD(w.pd, F.ROBOTS).ok


def test_perf_digest_builds_every_field():
    """Digest.finish() builds every ContactDigest field (a field the reference gains must be vectorised too)"""
    import dataclasses
    assert set(af_contact.Digest.FIELDS) == {f.name for f in dataclasses.fields(af_contact.ContactDigest)}


def test_perf_digest_equals_reference_on_random_contacts():
    """synthetic contact streams (robots, heads, the floor, the ball and its cover parts, inactive contacts) over four
    physics steps: Digest == ReferenceDigest, dict and set order included"""
    from types import SimpleNamespace as S
    w = _world(True, joint=("A", "B"))
    args = (w.m, F.ROBOTS, w.rob, w._floor, w._bg, F.PHYS_DT)
    ref, fast = af_contact.ReferenceDigest(*args), af_contact.Digest(*args)
    rng = np.random.default_rng(5)
    robot_g = np.nonzero(fast.g_robot >= 0)[0]
    special = np.array([w._floor, w._bg] + list(np.nonzero(fast.g_head)[0][:8]) + list(np.nonzero(fast.g_cover)[0][:8]))
    for trial in range(40):
        ref.begin(); fast.begin()
        for _ in range(4):
            n = int(rng.integers(0, 60))
            pool = np.concatenate([robot_g, np.repeat(special, 20)])
            g = rng.choice(pool, (n, 2))
            efc = np.where(rng.random(n) < 0.1, -1, np.arange(n) * 3)
            d = S(ncon=n, contact=S(geom=g, efc_address=efc), efc_force=rng.normal(0, 300, 3 * n + 1))
            ref.substep(d); fast.substep(d)
        assert _digest(ref.finish()) == _digest(fast.finish()), trial


def test_perf_batch_pd_keeps_odd_queues_and_frozen_gains():
    """a queued command with a velocity target goes the per-robot way; the batched constants cannot change in place"""
    w0, w1 = _world(False, joint=("A", "B")), _world(True, joint=("A", "B"))
    for w in (w0, w1):
        w.pd["A1"].queue[0] = (w.pd["A1"].queue[0][0], np.full(F.NJ, 0.5), None, None, None)
        w.advance()
    assert np.array_equal(w0.d.ctrl, w1.d.ctrl) and np.array_equal(w0.d.qpos, w1.d.qpos)
    try:
        w1.pd["A1"].kp[0] = 1.0
        raise AssertionError("an in-place gain change was accepted")
    except ValueError:
        pass
