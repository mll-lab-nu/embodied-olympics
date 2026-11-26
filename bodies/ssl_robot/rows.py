"""The SSL robot's base generators stepped in C (core 0.5.41): bodies/servo.py PlanarBase.step_many with its per-row
arithmetic (_step_rows) in bodies/ssl_robot/_ro_sslstep (core/native/sslstep.c), bit for bit the numpy version, and
the small helpers the rig uses (a 2-vector's norm and rotation through numpy's own BLAS). bodies/servo.py itself is
unchanged (other sports' seat toolkits pin it); only soccer_ssl's robot (body.py Group) calls step_many here.
Without the module (or EO_NATIVE_STEP=0, or numpy's BLAS symbols not found) step_many is servo.PlanarBase.step_many.
sports/soccer_ssl/tests/test_native_rows.py and test_native_small.py check it against numpy."""
from __future__ import annotations

import math
import os

import numpy as np

from .. import servo as SV
from . import native as nm


def _brake_consts(A, J):
    """limits.brake_speed's constants as it computes them (numpy on 0-d arrays): A^3 / J^2, A^4 / J^2, -A A / J, 8 A"""
    A, J = np.asarray(A, float), np.asarray(J, float)
    return float(A**3 / J**2), float(A**4 / J**2), float(-A * A / J), float(8.0 * A)


def _native_rows():
    """core 0.5.41: bodies/ssl_robot/_ro_sslstep's step_rows (core/native/sslstep.c) with numpy's own BLAS opened, or None
    (EO_NATIVE_STEP=0, no module, no BLAS symbols found: the numpy path)"""
    try:
        import glob
        ns = nm.load("_ro_sslstep")
        if ns is None:
            return None
        libs = sorted(glob.glob(os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs", "*openblas*.so*")))
        for lib in libs:
            for pre in ("scipy_", ""):
                for suf in ("64_", ""):
                    if ns.init_blas(lib, f"{pre}cblas_ddot{suf}", f"{pre}cblas_dgemv{suf}"):
                        return ns
        nm.note("_ro_sslstep", "python (numpy's BLAS symbols not found)")
        return None
    except Exception:  # noqa: BLE001
        return None


_NROWS = _native_rows()
NATIVE_ROWS = _NROWS is not None          # step_rows in C (bit for bit); False = servo's numpy path
_POW3 = lambda x, y: np.power(x, 3, out=y)   # noqa: E731  (an array's ** 3: numpy's power loop)
_CBRT = lambda x, y: np.cbrt(x, out=y)       # noqa: E731


def _step_rows_native(bases, r, rd):
    """_step_rows through the C kernel (bodies/ssl_robot/_ro_sslstep step_rows): the same floats, the same state left
    in every generator (rows of the same arrays)"""
    b0 = bases[0]
    L, dt = b0.lim, b0.dt
    # b0's limits as they are now (a generator's batch_key is cached at its first use; the numpy path reads b0.lim)
    key = (type(b0), dt, b0.KP, b0.KV, b0.BRAKE, L.speed, L.accel, L.jerk, L.yaw_rate, L.yaw_accel, L.yaw_jerk,
           getattr(L, "brake", None))
    c = _ROWS_CONSTS.get(key)
    if c is None:
        Ay, Jy = float(L.yaw_accel), float(L.yaw_jerk)
        As, Js = float(L.accel), float(L.jerk)
        ty, ts = _brake_consts(b0.BRAKE * L.yaw_accel, L.yaw_jerk), _brake_consts(b0.BRAKE * As, Js)
        B = getattr(L, "brake", None)
        c = _ROWS_CONSTS[key] = (float(dt), float(dt ** 3), float(b0.KP), float(b0.KV), float(L.yaw_rate), Ay, Jy, *ty,
                                 float(L.speed), As, Js, *ts, math.nan if B is None else float(B))
    n = len(bases)
    yaw = np.array([b.yaw for b in bases], float)
    w = np.array([b.w for b in bases], float)
    wd = np.array([b.wd for b in bases], float)
    P = np.array([b.p for b in bases], float)
    Vb = np.array([b.v for b in bases], float)
    Ab = np.array([b.a for b in bases], float)
    r, rd = np.ascontiguousarray(r, float), np.ascontiguousarray(rd, float)
    p_new, v_new, a_new = np.empty((n, 2)), np.empty((n, 2)), np.empty((n, 2))
    yaw_new, w_new, wd_new = np.empty(n), np.empty(n), np.empty(n)
    Q, QD, QDD = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3))
    _NROWS.step_rows((yaw, w, wd, P, Vb, Ab, r, rd), (p_new, v_new, a_new, yaw_new, w_new, wd_new, Q, QD, QDD), c,
                     _POW3, _CBRT, np.empty(n), np.empty(n))
    for i, b in enumerate(bases):
        b.p, b.v, b.a = p_new[i], v_new[i], a_new[i]
        b.yaw, b.w, b.wd = yaw_new[i], w_new[i], wd_new[i]
    return Q, QD, QDD


_ROWS_CONSTS: dict = {}


def step_many(bases, r, rd):
    """servo.PlanarBase.step_many, the same groups in the same order; a "norm" group of 2 to 256 generators through
    the C kernel (_step_rows_native), every other group exactly as servo steps it."""
    if not NATIVE_ROWS:
        return SV.PlanarBase.step_many(bases, r, rd)
    r, rd = np.asarray(r, float), np.asarray(rd, float)
    n = len(bases)
    Q, QD, QDD = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3))
    groups: dict = {}
    for i, b in enumerate(bases):
        groups.setdefault(b.batch_key(), []).append(i)
    for idx in groups.values():
        b0 = bases[idx[0]]
        if not b0.norm or len(idx) == 1:
            for i in idx:
                Q[i], QD[i], QDD[i] = bases[i].step(r[i], rd[i])
            continue
        ix = np.asarray(idx)
        group = [bases[i] for i in idx]
        Q[ix], QD[ix], QDD[ix] = (_step_rows_native(group, r[ix], rd[ix]) if len(group) <= 256
                                  else SV._step_rows(group, r[ix], rd[ix]))
    return Q, QD, QDD
