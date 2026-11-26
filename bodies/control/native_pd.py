"""The library robots' joint PD step in one native call, for the world only (a sport opts in).

    from bodies.control import native_pd  # noqa: F401   (a world opts in by importing it; nothing else changes)

Importing this module in the world's process puts a dispatcher in front of bodies/control/arbiter.py Arbiter.apply
(OpenArbiter inherits it): for the stage the native unit covers it runs core/native/pdstep.c (module _ro_pd, built by
core/native/build.py), else the library's own apply. Arbiter.apply -> JointSensing.measure -> Actuators.write / limit
give the same bits either way (bodies/tests/test_native_pd.py; each enabled sport's per-step golden replay with the
module on and off). The library files (the seats' toolkit, sha256-pinned in the task manifests) stay as they are; a
seat or a practice world without the module runs the numpy path, with the same results.

Loaded only when: the module imports (bodies.control._ro_pd next to this file in a working tree, else the top-level
_ro_pd the sim images install), its ABI is 1, its SRC equals the sha256 of core/native/pdstep.c where that source is
present, numpy is a version the module was proven against (NUMPY: maximum / minimum's choice between +0 and -0 is the
loop's), and EO_NATIVE_PD is not "0". Otherwise nothing is installed: the numpy path. core/natives.py's report()
lists the module where that file exists.

Covered stage (else the library's apply, checked at every call): a 29-joint robot (the G1: the size the tests prove),
the library's own Actuators.write / limit / _curve and JointSensing.measure (no subclass override, and no instance
override at the time of the call), no rate limit, thermal or power model. The sensor's noise is drawn here from its own generator,
exactly as measure() draws it. A step whose state or result holds a NaN runs the numpy path with the same noise (the
kernel writes nothing then): every bit, NaN signs included, is the numpy path's."""
from __future__ import annotations

import hashlib
import importlib
import os
import weakref

import numpy as np

from .. import servo as SV
from . import arbiter as AR

NAME, SOURCE, SWITCH = "_ro_pd", "pdstep.c", "EO_NATIVE_PD"
NUMPY = ("2.2.6",)                        # the numpy versions the kernel is proven against (bodies/tests/test_native_pd.py)
JOINTS = (29,)                            # the robot sizes the kernel is proven on
HERE = os.path.dirname(os.path.abspath(__file__))
LIB_APPLY = AR.Arbiter.apply              # the library's own (numpy) apply
STATUS = "python (not tried)"


def _source_sha():
    try:
        with open(os.path.join(HERE, "..", "..", "core", "native", SOURCE), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _load():
    global STATUS
    if (os.environ.get(SWITCH) or "").strip() == "0":
        STATUS = f"python ({SWITCH}=0)"
        return None
    if np.__version__ not in NUMPY:
        STATUS = f"python (numpy {np.__version__} not proven)"
        return None
    mod = None
    for full in (f"{__package__}.{NAME}", NAME):
        try:
            mod = importlib.import_module(full)
            break
        except ImportError:
            continue
    want = _source_sha()
    if mod is None:
        STATUS = "python (not built)"
    elif getattr(mod, "ABI", None) != 1:
        STATUS, mod = "python (other ABI)", None
    elif want is not None and getattr(mod, "SRC", None) != want:
        STATUS, mod = "python (built from another source)", None
    else:
        STATUS = "native"
    try:                                  # the core's record of its native modules (final.json runtime.natives)
        from core import natives as _N
        _N.STATUS[NAME] = STATUS
    except (ImportError, AttributeError):
        pass
    return mod


PD = _load()
_ARR = weakref.WeakKeyDictionary()        # arbiter -> its MjData's arrays and indices; sensor -> its quantum divisor
_OK = weakref.WeakKeyDictionary()         # arbiter -> (stage, sensor, covered)


class _Given:
    """A sensor generator that hands out the noise already drawn (the numpy fallback of a NaN step)."""

    def __init__(self, z):
        self.z = z

    def standard_normal(self, n):
        assert n == len(self.z)
        return self.z


def covered(arb) -> bool:
    """Whether the native step reproduces this arbiter's apply (module docstring)."""
    act, sn = arb.act, arb.sense
    if arb.n not in JOINTS or len(act.aid) != arb.n:
        return False
    if type(act).write is not SV.Actuators.write or type(act).limit is not SV.Actuators.limit \
            or type(act)._curve is not SV.Actuators._curve or {"write", "limit", "_curve"} & vars(act).keys() \
            or "apply" in vars(arb):
        return False
    if sn is not None:
        from .. import sensing as SN
        if type(sn).measure is not SN.JointSensing.measure or "measure" in vars(sn) or sn.n != arb.n:
            return False
    return True


def apply_native(arb, d, j):
    """Arbiter.apply(d, j) through the native unit: the same state afterwards."""
    act, sn = arb.act, arb.sense
    c = _ARR.get(arb)
    if c is None or c[0] is not d or c[1] is not act:
        c = _ARR[arb] = (d, act, d.qpos, d.qvel, d.qfrc_bias, d.ctrl,
                         np.ascontiguousarray(arb.qadr, np.int64), np.ascontiguousarray(arb.vadr, np.int64),
                         np.ascontiguousarray(act.vadr, np.int64), np.ascontiguousarray(act.aid, np.int64))
    _, _, qpos, qvel, qfrc, ctrl, qadr, vadr, avadr, aid = c
    n = len(qadr)
    env = arb._env if arb.use_envelope else None
    if sn is not None:
        z = sn.rng.standard_normal(2 * sn.n)             # measure()'s draw, from the sensor's own stream
        sc = _ARR.get(sn)
        if sc is None or sc[0] is not sn.quantum:
            sc = _ARR[sn] = (sn.quantum, np.where(sn.quantum > 0, sn.quantum, 1.0))
        qm, qdm = np.empty(n), np.empty(n)
        sargs = (z, sn.q_std, sn.q_std_v, sn.qd_std, sn.quantum, sc[1], qm, qdm)
    else:
        sargs = (None,) * 8
    act.env = env
    if act._nt[0] is not act.tau_max:
        act._nt = (act.tau_max, -act.tau_max)
    if env is not None:
        X1, X1s, D, Y1, Y2m = act._curve()
    else:
        X1 = X1s = D = Y1 = Y2m = None
    imp = act.implicit
    flat, bix = act._bias if imp else (None, None)
    tau = np.empty(n)
    r = PD.pd(qpos, qvel, qfrc, ctrl, flat, qadr, vadr, avadr, aid, bix,
              arb.q_a, arb.q_b, arb.kp, arb.kd, arb.qd_des, arb.ff, arb.wrist_ff, arb.bias_mask,
              j / arb.substeps, *sargs, X1, X1s, D, Y1, Y2m, act.tau_max, act._nt[1], act.inertia,
              act.dt, imp, tau)
    if r is None:                                      # a NaN step: the numpy path, with the noise already drawn
        if sn is None:
            return LIB_APPLY(arb, d, j)
        rng = sn.rng
        sn.rng = _Given(z)
        try:
            return LIB_APPLY(arb, d, j)
        finally:
            sn.rng = rng
    if sn is not None:
        sn.last = (qm, qdm)
        sn.samples += 1
    st = act.stats
    st["steps"] += 1
    if env is not None:
        st["envelope_clipped"] += r[0]
    st["torque_clipped"] += r[1]
    act.tau = tau


def apply(self, d, j):
    """Arbiter.apply's dispatcher: the native step where covered (module docstring), else the library's apply."""
    act = self.act
    k = _OK.get(self)
    if k is None or k[0] is not act or k[1] is not self.sense:
        k = _OK[self] = (act, self.sense, covered(self))
    sn = self.sense
    ad = act.__dict__                   # checked every call: an instance may replace write / limit / measure at any
    if k[2] and act.step_max is None and act.thermal is None and act.power is None \
            and "write" not in ad and "limit" not in ad and "_curve" not in ad \
            and (sn is None or "measure" not in sn.__dict__):    # time (a test recording the torques, a sport's own)
        return apply_native(self, d, j)
    return LIB_APPLY(self, d, j)


def installed() -> bool:
    return AR.Arbiter.apply is apply


if PD is not None and AR.Arbiter.apply is LIB_APPLY:
    AR.Arbiter.apply = apply
