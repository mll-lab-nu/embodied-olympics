"""The native joint PD step (core/native/pdstep.c, bodies/control/_ro_pd via bodies/control/native_pd.py)
against the numpy path of bodies/control/arbiter.py Arbiter.apply, bit for bit.

  python bodies/tests/test_native_pd.py [TRIALS]

On the G1 (OpenArbiter, capped gains + feed-forward, sensing on and off; envelope on and off; implicit and explicit
damping), each trial puts a random state into the robot (joint positions and speeds of every size: ordinary, past
the motor envelope and the torque limit, exact zeros of both signs, a few NaN and inf), random targets, gains,
feed-forward, bias masks and bias forces, then runs one physics step's apply() through the numpy path and through the
native one from the same starting point (the same sensor stream position) and compares every result: d.ctrl, the
actuators' damping (actuator_biasprm), the stage's torque and counters, the sensor's sample, count and stream
position: every bit, NaN signs included (a state with a NaN takes the numpy path inside the native call; counted).
Without the module the test is skipped (the numpy path is the only one)."""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bodies.control import native_pd as NP  # noqa: E402


def _g1(sensing):
    import mujoco
    import xml.etree.ElementTree as ET
    from bodies import load_body
    from bodies.conformance import WORLD
    from bodies.control.opencontrol import OpenArbiter
    B = load_body("unitree_g1")
    root = ET.fromstring(WORLD)
    B.mount(root, "", (0.0, 0.0, 0.0), 0.0)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    rig = B.rig(m, "")
    rig.place(d, rig.rest)
    mujoco.mj_forward(m, d)
    arb = OpenArbiter(rig, gains="capped", feedforward=True, sensing=sensing)
    arb.reset(d)
    return mujoco, m, d, arb


def _special(rng, n, scale):
    x = rng.standard_normal(n) * scale
    r = rng.random(n)
    x[r < 0.08] = 0.0
    x[(r >= 0.08) & (r < 0.14)] = -0.0
    x[(r >= 0.14) & (r < 0.18)] = rng.choice([1e3, -1e3, 50.0, -50.0], size=int(((r >= 0.14) & (r < 0.18)).sum()))
    return x


def _randomize(rng, d, arb, odd):
    n = arb.n
    d.qpos[arb.qadr] = _special(rng, n, 1.0)
    d.qvel[arb.vadr] = _special(rng, n, rng.choice([0.3, 3.0, 30.0]))
    d.qfrc_bias[arb.vadr] = _special(rng, n, 20.0)
    for name, sc in (("q_a", 1.0), ("q_b", 1.0), ("qd_des", 2.0), ("ff", 10.0), ("wrist_ff", 1.0)):
        getattr(arb, name)[:] = _special(rng, n, sc)
    arb.kp[:] = np.abs(_special(rng, n, 100.0))
    arb.kd[:] = np.abs(_special(rng, n, 5.0))
    arb.bias_mask[:] = rng.random(n) < 0.5
    if odd:                                  # NaN / inf here and there (a diverged state still gives the same bits)
        for arr in (d.qvel, d.qpos, d.qfrc_bias):
            ix = rng.choice(arb.vadr if arr is not d.qpos else arb.qadr, size=2, replace=False)
            arr[ix] = rng.choice([np.nan, np.inf, -np.inf], size=2)
        arb.kp[rng.integers(n)] = 0.0
        arb.q_b[rng.integers(n)] = np.nan
    if rng.random() < 0.2:                   # a joint with no torque at all: +0 v -0 at the clip
        arb.act.tau_max = arb.act.tau_max.copy()
        arb.act.tau_max[rng.integers(n)] = 0.0


def _snapshot(m, d, arb):
    a, s = arb.act, arb.sense
    out = {"ctrl": d.ctrl.tobytes(), "bias": m.actuator_biasprm.tobytes(), "tau": np.asarray(a.tau).tobytes(),
           "stats": dict(a.stats), "env": a.env is None}
    if s is not None:
        out.update(last=None if s.last is None else (s.last[0].tobytes(), s.last[1].tobytes()), samples=s.samples,
                   rng=s.rng.bit_generator.state)
    return out


NAN_STATES = [0]


def run(trials=20000, seed=1):
    if NP.PD is None:
        if (os.environ.get("EO_NATIVES_REQUIRED") or "").strip() == "1":     # the CI's native sim image
            raise AssertionError("_ro_pd is not loaded; EO_NATIVES_REQUIRED=1")
        print("native PD module not built (or EO_NATIVE_PD=0): skipped")
        return 0
    rng = np.random.default_rng(seed)
    mods = [_g1(None), _g1(7)]
    bad = 0
    for t in range(trials):
        mujoco, m, d, arb = mods[t % 2]
        arb.use_envelope = bool(rng.random() < 0.8)
        imp0 = arb.act.implicit
        if rng.random() < 0.15:
            arb.act.implicit = False         # the explicit stage (bias left as it is)
        _randomize(rng, d, arb, odd=rng.random() < 0.3)
        j = int(rng.integers(1, arb.substeps + 1))
        d0 = copy.copy(d)                    # MjData copy (apply writes d.ctrl and the model's biasprm only)
        bias0 = m.actuator_biasprm.copy()
        a0 = (copy.deepcopy(arb.act.stats), np.asarray(arb.act.tau).copy(), arb.act.env, arb.act._nt)
        s0 = None if arb.sense is None else (arb.sense.rng.bit_generator.state, arb.sense.last, arb.sense.samples)
        tm0 = arb.act.tau_max
        assert NP.covered(arb)
        NP.LIB_APPLY(arb, d, j)              # numpy path (the library's apply)
        want = _snapshot(m, d, arb)
        # back to the starting point
        d.ctrl[:] = d0.ctrl
        m.actuator_biasprm[:] = bias0
        arb.act.stats.clear()
        arb.act.stats.update(a0[0])
        arb.act.tau, arb.act.env, arb.act._nt, arb.act.tau_max = a0[1], a0[2], a0[3], tm0
        if s0 is not None:
            arb.sense.rng.bit_generator.state, arb.sense.last, arb.sense.samples = s0
        NP.apply_native(arb, d, j)           # native path
        got = _snapshot(m, d, arb)
        if any(np.isnan(np.frombuffer(want[k])).any() for k in ("ctrl", "bias", "tau")):
            NAN_STATES[0] += 1                # the kernel's NaN fallback ran (pdstep.c): checked bit for bit as well
        if got != want:
            bad += 1
            if bad <= 5:
                diff = [k for k in want if got.get(k) != want.get(k)]
                print(f"trial {t}: differs in {diff}", flush=True)
                if "ctrl" in diff:
                    a = np.frombuffer(want["ctrl"]); b = np.frombuffer(got["ctrl"])
                    ix = np.flatnonzero(a.view(np.int64) != b.view(np.int64))
                    print("   ctrl idx", ix[:6], a[ix[:6]], b[ix[:6]])
        arb.act.implicit = imp0
        if arb.act.tau_max is not tm0:
            arb.act.tau_max = tm0
    print(f"native PD: {trials} trials (seed {seed}, numpy {np.__version__}), {bad} differ; states with a NaN result "
          f"(numpy fallback): {NAN_STATES[0]}")
    return bad


def test_native_pd():
    assert run(3000) == 0


def test_instance_override_after_first_call():
    """An instance that replaces write (or limit, or the sensor's measure) after the first native step gets its own
    method from then on (a test recording the torques does this)."""
    if NP.PD is None or not NP.installed():
        print("native PD module not built or not installed: skipped")
        return
    mujoco, m, d, arb = _g1(7)
    arb.begin_step(d)
    arb.apply(d, 1)                          # the first call: covered, native
    calls = []
    write = arb.act.write

    def recording(dd, t, *kd):
        calls.append(1)
        return write(dd, t, *kd)
    arb.act.write = recording
    arb.apply(d, 2)
    assert calls == [1]
    del arb.act.write
    sn = arb.sense
    measure = sn.measure
    seen = []

    def m2(q, qd):
        seen.append(1)
        return measure(q, qd)
    sn.measure = m2
    arb.apply(d, 3)
    assert seen == [1]


if __name__ == "__main__":
    sys.exit(1 if run(int(sys.argv[1]) if len(sys.argv) > 1 else 20000, int(sys.argv[2]) if len(sys.argv) > 2 else 1)
             else 0)
