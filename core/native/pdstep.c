/* One physics step of a library robot's joint PD in C, bit for bit the numpy code it replaces:
 * bodies/control/arbiter.py Arbiter.apply -> bodies/sensing.py JointSensing.measure (the noise drawn by the caller
 * from the sensor's own generator, as measure() draws it) -> bodies/servo.py Actuators.write (+ limit: the motor
 * envelope, the torque limit, the implicit damping), for the stage without a rate limit, thermal or power model.
 * Loaded and dispatched by bodies/control/native_pd.py (a world opts in by importing it).
 *
 * Element-wise only (+, -, *, /, fabs, rint, comparisons): no BLAS, no SVML. Built with -ffp-contract=off (no fused
 * multiply-add) like the other native units. maximum / minimum as numpy's AVX2 loops: NaN propagated, of two equal
 * operands (+0 v -0) the second. NaN: when a NaN is in the state it reads or in any result it would store, the call
 * writes nothing and returns None, and the caller runs the numpy path for that step (numpy's own loops give the first
 * or the second operand's NaN depending on the array length and the element's place, so no fixed order reproduces a
 * NaN's sign; the fallback makes every bit the numpy path's). Robots of more than MAXN joints: None too.
 * Tested element for element against the numpy path (bodies/tests/test_native_pd.py).
 *
 *   pd(qpos, qvel, qfrc_bias, ctrl, bias_flat, qadr, vadr, avadr, aid, bix,
 *      q_a, q_b, kp, kd, qd_des, ff, wrist_ff, bias_mask, s,
 *      z, q_std, q_std_v, qd_std, quantum, qdiv, qm_out, qdm_out,
 *      X1, X1s, D, Y1, Y2m, tau_max, ntau, inertia, dt, implicit, tau_out)
 *      -> (envelope_clipped, torque_clipped), or None (nothing written: run the numpy path)
 *   z None: no sensing (q, qd exact). X1 None: no envelope. inertia None: no braking test. bix None: explicit.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>

#define NARGS 38
#define MAXN 64
#ifndef RO_SRC_SHA256
#define RO_SRC_SHA256 ""
#endif

/* numpy's AVX2 maxn / minn (npyv_maxn_f64: blend(a, max_pd(a, b), ordered(a))): a NaN a stays, else max_pd(a, b)
 * (a > b ? a : b: a NaN b, and the second of two equal operands, +0 v -0) */
static inline double np_max(double a, double b) { return a != a ? a : (a > b ? a : b); }
static inline double np_min(double a, double b) { return a != a ? a : (a < b ? a : b); }

typedef struct { Py_buffer b; int set; } buf_t;

static int get(PyObject *o, buf_t *B, const char *fmt, Py_ssize_t n, int writable, const char *name) {
    B->set = 0;
    if (o == Py_None)
        return 0;
    if (PyObject_GetBuffer(o, &B->b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0)) < 0)
        return -1;
    B->set = 1;
    if (B->b.format == NULL || strcmp(B->b.format, fmt) != 0 || (n >= 0 && B->b.len / B->b.itemsize < n)) {
        PyErr_Format(PyExc_TypeError, "pd: %s: want format %s, at least %zd items", name, fmt, n);
        return -1;
    }
    return 0;
}

static PyObject *py_pd(PyObject *self, PyObject *const *a, Py_ssize_t na) {
    if (na != NARGS) {
        PyErr_Format(PyExc_TypeError, "pd: %d arguments, got %zd", NARGS, na);
        return NULL;
    }
    buf_t B[NARGS];
    memset(B, 0, sizeof B);
    PyObject *ret = NULL;
    Py_ssize_t n = PyObject_Length(a[5]);
    if (n < 0)
        return NULL;
    /* index of each argument */
    enum { QPOS, QVEL, QFRC, CTRL, BFLAT, QADR, VADR, AVADR, AID, BIX, QA, QB, KP, KD, QDD, FF, WFF, BMASK, S,
           Z, QSTD, QSTDV, QDSTD, QUANT, QDIV, QMO, QDMO, X1, X1S, DD, Y1, Y2M, TMAX, NTAU, INER, DT, IMPL, TOUT };
    static const char *names[NARGS] = {"qpos", "qvel", "qfrc_bias", "ctrl", "bias_flat", "qadr", "vadr", "avadr",
        "aid", "bix", "q_a", "q_b", "kp", "kd", "qd_des", "ff", "wrist_ff", "bias_mask", "s", "z", "q_std", "q_std_v",
        "qd_std", "quantum", "qdiv", "qm_out", "qdm_out", "X1", "X1s", "D", "Y1", "Y2m", "tau_max", "ntau", "inertia",
        "dt", "implicit", "tau_out"};
    for (int i = 0; i < NARGS; i++) {
        if (i == S || i == DT || i == IMPL)
            continue;
        const char *fmt = "d";
        Py_ssize_t want = n;
        int w = 0;
        if (i == QPOS || i == QVEL || i == QFRC || i == CTRL || i == BFLAT)
            want = 0;
        if (i == CTRL || i == BFLAT || i == QMO || i == QDMO || i == TOUT)
            w = 1;
        if (i == QADR || i == VADR || i == AVADR || i == AID || i == BIX)
            fmt = "l";
        if (i == BMASK)
            fmt = "?";
        if (i == Z)
            want = 2 * n;
        if (get(a[i], &B[i], fmt, want, w, names[i]) < 0)
            goto done;
    }
    const double s = PyFloat_AsDouble(a[S]);
    const double dt = PyFloat_AsDouble(a[DT]);
    const int implicit = PyObject_IsTrue(a[IMPL]);
    if (PyErr_Occurred() || implicit < 0)
        goto done;
    if (!B[TOUT].set || !B[QPOS].set || !B[QVEL].set || !B[CTRL].set || (implicit && (!B[BIX].set || !B[BFLAT].set))
        || (B[Z].set && !(B[QMO].set && B[QDMO].set && B[QSTD].set && B[QSTDV].set && B[QDSTD].set && B[QUANT].set
                          && B[QDIV].set))
        || (B[X1].set && !(B[X1S].set && B[DD].set && B[Y1].set && B[Y2M].set))) {
        PyErr_SetString(PyExc_TypeError, "pd: missing array");
        goto done;
    }
#define D(k) ((double *)B[k].b.buf)
#define L(k) ((long *)B[k].b.buf)
    const double *qpos = D(QPOS), *qvel = D(QVEL), *qfrc = B[QFRC].set ? D(QFRC) : NULL;
    double *ctrl = D(CTRL), *bflat = B[BFLAT].set ? D(BFLAT) : NULL;
    const Py_ssize_t npos = B[QPOS].b.len / 8, nvel = B[QVEL].b.len / 8, nctrl = B[CTRL].b.len / 8;
    const Py_ssize_t nflat = bflat ? B[BFLAT].b.len / 8 : 0, nfrc = qfrc ? B[QFRC].b.len / 8 : 0;
    const long *qadr = L(QADR), *vadr = L(VADR), *avadr = L(AVADR), *aid = L(AID), *bix = B[BIX].set ? L(BIX) : NULL;
    const unsigned char *mask = (const unsigned char *)B[BMASK].b.buf;
    const int sense = B[Z].set, env = B[X1].set, iner = B[INER].set;
    int env_clip = 0, tq_clip = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        if (qadr[i] < 0 || qadr[i] >= npos || vadr[i] < 0 || vadr[i] >= nvel || avadr[i] < 0 || avadr[i] >= nvel
            || aid[i] < 0 || aid[i] >= nctrl || (bix && (bix[i] < 0 || bix[i] >= nflat))
            || (mask[i] && (!qfrc || vadr[i] >= nfrc))) {
            PyErr_SetString(PyExc_IndexError, "pd: index out of range");
            goto done;
        }
    }
    if (n > MAXN) {                                         /* a robot this size: the caller's numpy path */
        Py_INCREF(Py_None);
        ret = Py_None;
        goto done;
    }
    double tq_[MAXN], ct_[MAXN], k_[MAXN], qm_[MAXN], qdm_[MAXN];
    int nan = 0;
    for (Py_ssize_t i = 0; i < n && !nan; i++) {
        double q = qpos[qadr[i]], qd = qvel[vadr[i]];
        const double v = qvel[avadr[i]];
        nan |= q != q || qd != qd || v != v || (mask[i] && qfrc[vadr[i]] != qfrc[vadr[i]]);
        if (sense) {                                        /* JointSensing.measure */
            const double *z = D(Z);
            double qm = q + (D(QSTD)[i] + D(QSTDV)[i] * fabs(qd)) * z[i];
            if (D(QUANT)[i] > 0)
                qm = rint(qm / D(QDIV)[i]) * D(QUANT)[i];
            double qdm = qd + D(QDSTD)[i] * z[n + i];
            qm_[i] = qm;
            qdm_[i] = qdm;
            nan |= qm != qm || qdm != qdm;
            q = qm;
            qd = qdm;
        }
        /* Arbiter.apply */
        const double qa = D(QA)[i];
        const double q_des = qa + (D(QB)[i] - qa) * s;
        double tau = D(KP)[i] * (q_des - q) + D(KD)[i] * (D(QDD)[i] - qd) + D(FF)[i] + D(WFF)[i];
        tau = tau + (mask[i] ? qfrc[vadr[i]] : 0.0);
        /* Actuators.write */
        const double t_in = tau;
        double t = tau;
        const double tm = D(TMAX)[i];
        if (env) {
            const double av = fabs(v);
            const double fall = np_min(np_max(1.0 - (av - D(X1S)[i]) / D(DD)[i], 0.0), 1.0);
            const double k = av < D(X1)[i] ? 1.0 : fall;
            const double along = np_min(D(Y1)[i] * k, tm), against = D(Y2M)[i];
            const double lim = t * v > 0 ? along : against;
            const double c = np_min(np_max(t, -lim), lim);
            if ((fabs(c) < fabs(t) - 1e-12) && (lim < tm))
                env_clip = 1;
            t = c;
        }
        const double c = np_min(np_max(t, D(NTAU)[i]), tm);
        if (c != t)
            tq_clip = 1;
        t = c;
        tq_[i] = t;
        if (implicit) {
            int free_ = t == t_in;
            if (iner)
                free_ = free_ || ((t * v < 0) && (fabs(v) * D(INER)[i] < dt * fabs(t)));
            k_[i] = free_ ? D(KD)[i] : 0.0;
            ct_[i] = t + k_[i] * v;
            nan |= k_[i] != k_[i];
        } else {
            ct_[i] = t;
        }
        nan |= t != t || ct_[i] != ct_[i];
    }
    if (nan) {                       /* a NaN in the state or a result: the caller's numpy path (pdstep.c header) */
        Py_INCREF(Py_None);
        ret = Py_None;
        goto done;
    }
    double *tout = D(TOUT);
    for (Py_ssize_t i = 0; i < n; i++) {                    /* nothing is written before here */
        if (sense) {
            D(QMO)[i] = qm_[i];
            D(QDMO)[i] = qdm_[i];
        }
        tout[i] = tq_[i];
        if (implicit)
            bflat[bix[i]] = -k_[i];
        ctrl[aid[i]] = ct_[i];
    }
    ret = Py_BuildValue("(ii)", env_clip, tq_clip);
done:
    for (int i = 0; i < NARGS; i++)
        if (B[i].set)
            PyBuffer_Release(&B[i].b);
    return ret;
}

static PyMethodDef methods[] = {
    {"pd", (PyCFunction)(void (*)(void))py_pd, METH_FASTCALL, "one physics step of the joint PD (module docstring)"},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_ro_pd", NULL, -1, methods};
PyMODINIT_FUNC PyInit__ro_pd(void) {
    PyObject *m = PyModule_Create(&mod);
    if (m && (PyModule_AddIntConstant(m, "ABI", 1) < 0 || PyModule_AddStringConstant(m, "SRC", RO_SRC_SHA256) < 0)) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
