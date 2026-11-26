/* core/native/sslstep.c (core 0.5.41): the soccer_ssl world's 1 kHz physics loop in C, bit for bit.

   One control step's physics sub-steps (sports/soccer_ssl/sim/world.py World.step with bodies/ssl_robot/body.py
   Group): per sub-step the robots' base velocities before it (World's vprev), the vectorised PD of every base and
   dribbler motor (Group.substep) through the output stage (bodies/servo.py Actuators.write of a plain stage: the
   torque limit only), mj_step, then the sub-step's time and the ball's position and velocity. The same IEEE double
   operations in the same order as the numpy code (elementwise -, *, + of the PD; np.maximum / np.minimum with NaN
   propagated); built with -ffp-contract=off and without -ffast-math.

   What stays in Python, called back with the GIL held, at the same point of the sub-step as before:
   - Group._rest (the rigs' 1 kHz parts: capacitor, break beam, armed kick, grip) whenever a sub-step needs more than
     the calm rigs' bookkeeping (a rig in full_list, a capacitor charging, a watched rig with the ball in reach, an
     armed kick expiring); the calm rigs' bookkeeping (_now, beam, _substeps_seen) of the sub-steps run here is done
     by Group._calm_done before any call back and at the end (nothing reads it in between);
   - World's contact bookkeeping (on_contact(k)) for a sub-step whose contacts involve a robot's geom (or a flex).
   Everything else runs with the GIL released, so other threads run Python during the physics.

   mj_step is MuJoCo's own (the libmujoco the Python bindings loaded: init(path) opens it with RTLD_NOLOAD); as in
   the bindings, an mju_error inside it raises mujoco.FatalError (a thread-local error handler, longjmp); warnings
   take MuJoCo's default path, as they do through the bindings. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <dlfcn.h>
#include <math.h>
#include <setjmp.h>
#include <string.h>
#include "mujoco/mujoco.h"

typedef void (*mj_step_t)(const mjModel *, mjData *);
typedef int (*mj_version_t)(void);
typedef void (*errfn_t)(const char *);
typedef void (*set_errfn_t)(errfn_t);
typedef errfn_t (*get_errfn_t)(void);

static mj_step_t p_mj_step = NULL;
typedef mjtNum (*ray_mesh_t)(const mjModel *, const mjData *, int, const mjtNum *, const mjtNum *);
typedef mjtNum (*ray_geom_t)(const mjtNum *, const mjtNum *, const mjtNum *, const mjtNum *, const mjtNum *, int);
static ray_mesh_t p_ray_mesh = NULL, p_ray_hfield = NULL;
static ray_geom_t p_ray_geom = NULL;
static set_errfn_t p_set_err = NULL;
static get_errfn_t p_get_err = NULL;

static __thread jmp_buf *tls_jb = NULL;
static __thread char tls_msg[1024];

static void on_mj_error(const char *msg) {
    strncpy(tls_msg, msg ? msg : "", sizeof(tls_msg) - 1);
    tls_msg[sizeof(tls_msg) - 1] = 0;
    if (tls_jb) longjmp(*tls_jb, 1);
}

static PyObject *py_init(PyObject *self, PyObject *args) {
    const char *path;
    if (!PyArg_ParseTuple(args, "s", &path)) return NULL;
    void *h = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
    if (!h) Py_RETURN_FALSE;
    mj_version_t ver = (mj_version_t)dlsym(h, "mj_version");
    p_mj_step = (mj_step_t)dlsym(h, "mj_step");
    p_set_err = (set_errfn_t)dlsym(h, "_mjPRIVATE__set_tls_error_fn");
    p_get_err = (get_errfn_t)dlsym(h, "_mjPRIVATE__get_tls_error_fn");
    p_ray_mesh = (ray_mesh_t)dlsym(h, "mj_rayMesh");
    p_ray_hfield = (ray_mesh_t)dlsym(h, "mj_rayHfield");
    p_ray_geom = (ray_geom_t)dlsym(h, "mju_rayGeom");
    if (!ver || !p_mj_step || !p_set_err || !p_get_err || ver() != mjVERSION_HEADER) {
        p_mj_step = NULL;
        Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

/* a C-contiguous buffer of doubles ('d') or of 64-bit ints ('l' / 'q') */
static int getbuf(PyObject *o, Py_buffer *b, int want_double, int writable) {
    if (PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0)) < 0) return -1;
    const char *f = b->format ? b->format : "B";
    if (f[0] == '<' || f[0] == '=' || f[0] == '@') f++;
    int ok = want_double ? (b->itemsize == 8 && f[0] == 'd' && !f[1])
                         : (b->itemsize == 8 && (f[0] == 'l' || f[0] == 'q') && !f[1]);
    if (!ok) {
        PyBuffer_Release(b);
        PyErr_SetString(PyExc_TypeError, "sslstep: float64 / int64 C-contiguous arrays only");
        return -1;
    }
    return 0;
}

static double getf(PyObject *o, const char *name, int *err) {
    PyObject *v = PyObject_GetAttrString(o, name);
    if (!v) { *err = 1; return 0.0; }
    double x = PyFloat_AsDouble(v);
    Py_DECREF(v);
    if (x == -1.0 && PyErr_Occurred()) *err = 1;
    return x;
}

static Py_ssize_t getlen(PyObject *o, const char *name, int *err) {
    PyObject *v = PyObject_GetAttrString(o, name);
    if (!v) { *err = 1; return 0; }
    Py_ssize_t n = PyObject_Length(v);
    Py_DECREF(v);
    if (n < 0) *err = 1;
    return n;
}

#define NB_MAX 4096
#define NW_MAX 1024

/* the Group's lists that decide whether a sub-step needs Python (re-read after every call back) */
typedef struct {
    int full, charging, nwatch;
    double until_min;
    long long watch_body[NW_MAX];
} lists_t;

static int load_lists(PyObject *g, const long long *body_ids, Py_ssize_t nrig, lists_t *L) {
    int err = 0;
    L->full = getlen(g, "full_list", &err) > 0;
    L->charging = getlen(g, "charging", &err) > 0;
    L->until_min = getf(g, "until_min", &err);
    if (err) return -1;
    PyObject *w = PyObject_GetAttrString(g, "watch");
    if (!w) return -1;
    Py_buffer b;
    if (getbuf(w, &b, 0, 0) < 0) { Py_DECREF(w); return -1; }
    Py_ssize_t n = b.len / 8;
    if (n > NW_MAX) { PyBuffer_Release(&b); Py_DECREF(w); PyErr_SetString(PyExc_ValueError, "sslstep: watch"); return -1; }
    const long long *ix = (const long long *)b.buf;
    for (Py_ssize_t i = 0; i < n; i++) {
        if (ix[i] < 0 || ix[i] >= nrig) { n = -1; break; }
        L->watch_body[i] = body_ids[ix[i]];
    }
    PyBuffer_Release(&b);
    Py_DECREF(w);
    if (n < 0) { PyErr_SetString(PyExc_IndexError, "sslstep: watch index"); return -1; }
    L->nwatch = (int)n;
    return 0;
}

/* substeps(model_addr, data_addr, data, group, n, j0, u0, wt, qa, va, rv, kp, kd, kdr, tau_max, aid, body_ids,
            balls, r2, vel_idx, geom_robot, ball_qa, ball_va, sub_t, ballk, vbuf, buf, tau, on_contact)
   -> (j, steps, torque_clipped).  u0: (rows, nb); buf, tau: (nb + nr,) written with the last sub-step's PD and
   clipped torque; sub_t (n,), ballk (n, 6), vbuf (n, N, 2) written per sub-step. */
static PyObject *py_substeps(PyObject *self, PyObject *args) {
    unsigned long long maddr, daddr;
    PyObject *data_o, *g, *o_u0, *o_wt, *o_qa, *o_va, *o_rv, *o_kp, *o_kd, *o_kdr, *o_tm, *o_aid, *o_bid, *o_balls;
    PyObject *o_vix, *o_gr, *o_subt, *o_ballk, *o_vbuf, *o_buf, *o_tau, *on_contact;
    Py_ssize_t n, j0, bqa, bva;
    double r2;
    if (!PyArg_ParseTuple(args, "KKOOnnOOOOOOOOOOOOdOOnnOOOOOO", &maddr, &daddr, &data_o, &g, &n, &j0, &o_u0, &o_wt,
                          &o_qa, &o_va, &o_rv, &o_kp, &o_kd, &o_kdr, &o_tm, &o_aid, &o_bid, &o_balls, &r2, &o_vix,
                          &o_gr, &bqa, &bva, &o_subt, &o_ballk, &o_vbuf, &o_buf, &o_tau, &on_contact))
        return NULL;
    if (!p_mj_step) { PyErr_SetString(PyExc_RuntimeError, "sslstep: init() first"); return NULL; }
    const mjModel *m = (const mjModel *)(uintptr_t)maddr;
    mjData *d = (mjData *)(uintptr_t)daddr;
    PyObject *objs[] = {o_u0, o_wt, o_qa, o_va, o_rv, o_kp, o_kd, o_kdr, o_tm, o_aid, o_bid, o_balls, o_vix, o_gr,
                        o_subt, o_ballk, o_vbuf, o_buf, o_tau};
    const int dbl[] = {1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    const int wr[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    enum { NBUF = 19 };
    Py_buffer B[NBUF];
    int got = 0;
    for (; got < NBUF; got++)
        if (getbuf(objs[got], &B[got], dbl[got], wr[got]) < 0) break;
    PyObject *ret = NULL;
    if (got < NBUF) goto done;
    const double *u0 = B[0].buf, *wt = B[1].buf, *kp = B[5].buf, *kd = B[6].buf, *kdr = B[7].buf, *tm = B[8].buf;
    const long long *qa = B[2].buf, *va = B[3].buf, *rv = B[4].buf, *aid = B[9].buf, *bid = B[10].buf,
                    *balls = B[11].buf, *vix = B[12].buf, *gr = B[13].buf;
    double *sub_t = B[14].buf, *ballk = B[15].buf, *vbuf = B[16].buf, *buf = B[17].buf, *tau = B[18].buf;
    Py_ssize_t nb = B[3].len / 8, nr = B[4].len / 8, nt = nb + nr, nrig = B[10].len / 8, nball = B[11].len / 8;
    Py_ssize_t nvix = B[12].len / 8, ngr = B[13].len / 8;
    Py_ssize_t rows = nb ? B[0].len / 8 / nb : 0;
    /* shapes and indices: anything out of range -> an error (the caller runs the Python loop) */
    int bad = nb != B[2].len / 8 || nb != B[5].len / 8 || nb != B[6].len / 8 || nr != B[7].len / 8 ||
              nr != B[1].len / 8 || nt != B[8].len / 8 || nt != B[9].len / 8 || nt > NB_MAX || rows < 1 ||
              rows * nb * 8 != B[0].len || B[14].len / 8 < n || B[15].len / 8 < 6 * n ||
              B[16].len / 8 < n * nvix || B[17].len / 8 != nt || B[18].len / 8 != nt || ngr != m->ngeom ||
              n < 0 || bqa < 0 || bqa + 3 > m->nq || bva < 0 || bva + 3 > m->nv;
    for (Py_ssize_t i = 0; !bad && i < nb; i++) bad = qa[i] < 0 || qa[i] >= m->nq || va[i] < 0 || va[i] >= m->nv;
    for (Py_ssize_t i = 0; !bad && i < nr; i++) bad = rv[i] < 0 || rv[i] >= m->nv;
    for (Py_ssize_t i = 0; !bad && i < nt; i++) bad = aid[i] < 0 || aid[i] >= m->nu;
    for (Py_ssize_t i = 0; !bad && i < nvix; i++) bad = vix[i] < 0 || vix[i] >= m->nv;
    for (Py_ssize_t i = 0; !bad && i < nrig; i++) bad = bid[i] < 0 || bid[i] >= m->nbody;
    for (Py_ssize_t i = 0; !bad && i < nball; i++) bad = balls[i] < 0 || balls[i] >= m->nbody;
    if (bad) { PyErr_SetString(PyExc_ValueError, "sslstep: shapes / indices"); goto done; }

    lists_t L;
    if (load_lists(g, bid, nrig, &L) < 0) goto done;
    Py_ssize_t j = j0;
    long long steps = 0, clipped = 0, pending = 0;
    double t_last = 0.0;
    double b[NB_MAX];
    jmp_buf jb;
    volatile int have_gil = 1;
    errfn_t old_err = p_get_err();
    PyThreadState *volatile ts = NULL;
    tls_jb = &jb;
    p_set_err(on_mj_error);
    if (setjmp(jb)) {                                        /* mju_error inside mj_step */
        p_set_err(old_err);
        tls_jb = NULL;
        if (!have_gil) PyEval_RestoreThread(ts);
        PyObject *mjm = PyImport_ImportModule("mujoco");
        PyObject *E = mjm ? PyObject_GetAttrString(mjm, "FatalError") : NULL;
        PyErr_SetString(E ? E : PyExc_RuntimeError, tls_msg);
        Py_XDECREF(E);
        Py_XDECREF(mjm);
        goto done;
    }
    ts = PyEval_SaveThread();
    have_gil = 0;
#define WITH_GIL_BEGIN do { PyEval_RestoreThread(ts); have_gil = 1; } while (0)
#define WITH_GIL_END do { ts = PyEval_SaveThread(); have_gil = 0; } while (0)
#define FLUSH_CALM(failjump)                                                                            \
    if (pending) {                                                                                      \
        PyObject *r_ = PyObject_CallMethod(g, "_calm_done", "dL", t_last, pending);                    \
        pending = 0;                                                                                    \
        if (!r_) failjump;                                                                              \
        Py_DECREF(r_);                                                                                  \
    }
    for (Py_ssize_t k = 0; k < n; k++) {
        const double *qpos = d->qpos, *qvel = d->qvel, *bias = d->qfrc_bias;
        double *vb = vbuf + k * nvix;
        for (Py_ssize_t i = 0; i < nvix; i++) vb[i] = qvel[vix[i]];             /* World: vprev */
        const double *u = u0 + (j < rows - 1 ? j : rows - 1) * nb;             /* min(self.j, self.n - 1) */
        for (Py_ssize_t i = 0; i < nb; i++) {
            double x = u[i] - kp[i] * qpos[qa[i]];
            x = x - kd[i] * qvel[va[i]];
            b[i] = x + bias[va[i]];
        }
        for (Py_ssize_t i = 0; i < nr; i++) b[nb + i] = kdr[i] * (wt[i] - qvel[rv[i]]);
        int any = 0;                                          /* Actuators.write: the torque limit */
        for (Py_ssize_t i = 0; i < nt; i++) {
            double t = b[i], lo = -tm[i], hi = tm[i];
            double mx = (isnan(t) || t >= lo) ? t : lo;      /* np.maximum (NaN propagates) */
            double c = (isnan(mx) || mx <= hi) ? mx : hi;    /* np.minimum */
            if (c != t) any = 1;
            tau[i] = c;
            d->ctrl[aid[i]] = c;
        }
        steps++;
        clipped += any;
        double t = d->time;                                   /* Group.substep: t = float(data.time) */
        int impure = L.full || L.charging || t > L.until_min;
        for (int w = 0; !impure && w < L.nwatch; w++) {      /* Rig._ball_near over the watched rigs */
            const double *X = d->xpos + 3 * L.watch_body[w];
            for (Py_ssize_t q = 0; q < nball; q++) {
                const double *P = d->xpos + 3 * balls[q];
                double dx = P[0] - X[0], dy = P[1] - X[1];
                if (dx * dx + dy * dy < r2) { impure = 1; break; }
            }
        }
        if (impure) {
            WITH_GIL_BEGIN;
            FLUSH_CALM(goto fail_gil);
            PyObject *r = PyObject_CallMethod(g, "_rest", "O", data_o);
            if (!r) goto fail_gil;
            Py_DECREF(r);
            if (load_lists(g, bid, nrig, &L) < 0) goto fail_gil;
            WITH_GIL_END;
        } else {
            pending++;
            t_last = t;
        }
        j++;
        p_mj_step(m, d);
        sub_t[k] = d->time;
        for (int q = 0; q < 3; q++) {
            ballk[6 * k + q] = d->qpos[bqa + q];
            ballk[6 * k + 3 + q] = d->qvel[bva + q];
        }
        int robot = 0;
        for (int c = 0; c < d->ncon && !robot; c++) {
            int g0 = d->contact[c].geom[0], g1 = d->contact[c].geom[1];
            robot = g0 < 0 || g1 < 0 || gr[g0] >= 0 || gr[g1] >= 0;
        }
        if (robot) {
            WITH_GIL_BEGIN;
            FLUSH_CALM(goto fail_gil);
            PyObject *r = PyObject_CallFunction(on_contact, "n", k);
            if (!r) goto fail_gil;
            Py_DECREF(r);
            WITH_GIL_END;
        }
    }
    WITH_GIL_BEGIN;
    p_set_err(old_err);
    tls_jb = NULL;
    memcpy(buf, b, nt * sizeof(double));
    FLUSH_CALM(goto fail_gil2);
    ret = Py_BuildValue("nLL", j, steps, clipped);
    goto done;
fail_gil:
    p_set_err(old_err);
    tls_jb = NULL;
fail_gil2:
    ret = NULL;
done:
    for (int i = 0; i < got; i++) PyBuffer_Release(&B[i]);
    return ret;
}


/* ------------------------------------------------------------------------------------------------------------------
   step_rows: bodies/servo.py _step_rows (PlanarBase.step for a batch of "norm" generators), bit for bit.

   numpy's semantics written out: np.maximum / np.minimum / np.clip return the second operand when the two compare
   equal (+0 / -0 included: the SIMD max / min of x86) and propagate NaN; np.sign(+-0) = +0. Products of 2-vectors
   (_dot_rows, _norm_rows, the 2 x 2 rotations of _rot_rows) go through the BLAS routines numpy's matmul calls for them
   (the same OpenBLAS, opened by init_blas: cblas_ddot for (1, 2) @ (2, 1), cblas_dgemv column-major transposed for
   (2, 2) @ (2, 1)); numpy's transcendental loops whose results depend on the CPU (np.power for the yaw's t ** 3,
   np.cbrt in limits.brake_speed: SVML on AVX-512 hosts) are numpy's own, called back on the same rows; Python's
   float ** 3 is libm pow; math.cos / math.sin are libm's. */
typedef double (*ddot_t)(long long, const double *, long long, const double *, long long);
typedef void (*dgemv_t)(int, int, long long, long long, double, const double *, long long, const double *, long long,
                        double, double *, long long);
static ddot_t p_ddot = NULL;
static dgemv_t p_dgemv = NULL;

static PyObject *py_init_blas(PyObject *self, PyObject *args) {
    const char *path, *ddot_name, *dgemv_name;
    if (!PyArg_ParseTuple(args, "sss", &path, &ddot_name, &dgemv_name)) return NULL;
    void *h = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
    if (!h) Py_RETURN_FALSE;
    p_ddot = (ddot_t)dlsym(h, ddot_name);
    p_dgemv = (dgemv_t)dlsym(h, dgemv_name);
    if (!p_ddot || !p_dgemv) { p_ddot = NULL; p_dgemv = NULL; Py_RETURN_FALSE; }
    Py_RETURN_TRUE;
}

static inline double nmax(double a, double b) { return isnan(a) ? a : (isnan(b) ? b : (a > b ? a : b)); }
static inline double nmin(double a, double b) { return isnan(a) ? a : (isnan(b) ? b : (a < b ? a : b)); }
static inline double nclip(double x, double lo, double hi) {         /* numpy 2 _NPY_CLIP: min(max(x, lo), hi) */
    double m = isnan(x) ? x : (x > lo ? x : lo);
    return isnan(m) ? m : (m < hi ? m : hi);
}
static inline double nsign(double x) { return x > 0 ? 1.0 : (x < 0 ? -1.0 : (x == 0 ? 0.0 : x)); }
static inline double dot2(const double *x, const double *y) { return 0.0 + p_ddot(2, x, 1, y, 1); }  /* DOUBLE_dot */
static inline double norm2(const double *x) { return sqrt(dot2(x, x)); }
/* _rot_rows: R = [[c, -sign s], [sign s, c]] (row-major) @ x, as numpy's matmul calls gemv for it */
static inline void rot2(double c, double s, double sign, const double *x, double *y) {
    double R[4] = {c, (-sign) * s, sign * s, c};
    double out[2] = {0.0, 0.0};
    p_dgemv(102 /* ColMajor */, 112 /* Trans */, 2, 2, 1.0, R, 2, x, 1, 0.0, out, 1);
    y[0] = out[0];
    y[1] = out[1];
}
/* limits._sqrt_ctrl for one value */
static inline double sqrt_ctrl(double err, double k, double d) {
    double lin = d / (k * k);
    double a = fabs(err);
    return a <= lin ? k * err : nsign(err) * sqrt(nmax(0.0, 2.0 * d * (a - 0.5 * lin)));
}
/* _clipn_rows for one row (in place on out) */
static inline void clipn(const double *v, double lim, double *out) {
    double n = norm2(v);
    if ((n <= lim) || (n == 0.0)) { out[0] = v[0]; out[1] = v[1]; }
    else { double f = lim / n; out[0] = v[0] * f; out[1] = v[1] * f; }
}

/* fn(x, out) on the scratch rows (numpy's own loop), then out -> dst */
static int np_call(PyObject *fn, PyObject *xo, double *xbuf, PyObject *yo, double *ybuf, const double *src, double *dst,
                   Py_ssize_t n) {
    memcpy(xbuf, src, n * sizeof(double));
    PyObject *r = PyObject_CallFunctionObjArgs(fn, xo, yo, NULL);
    if (!r) return -1;
    Py_DECREF(r);
    memcpy(dst, ybuf, n * sizeof(double));
    return 0;
}

#define NR_MAX 256
/* step_rows((yaw, w, wd, P, V, A, r, rd), (p_new, v_new, a_new, yaw_new, w_new, wd_new, Q, QD, QDD), consts, pow3,
             cbrt, x, y): inputs (n,), (n, 2), (n, 3) float64; outputs written; consts = (dt, dt3, KP, KV,
             yaw: V, A, J, thr, K4, AAJ, A8, translation: V, A, J, thr, K4, AAJ, A8, brake or nan); pow3(x, y) / cbrt(x, y):
             numpy's loops on the scratch rows x -> y. */
static PyObject *py_step_rows(PyObject *self, PyObject *args) {
    PyObject *o_in[8], *o_out[9], *o_c, *pow3, *cbrt_, *o_x, *o_y;
    if (!PyArg_ParseTuple(args, "(OOOOOOOO)(OOOOOOOOO)OOOOO", &o_in[0], &o_in[1], &o_in[2], &o_in[3], &o_in[4],
                          &o_in[5], &o_in[6], &o_in[7], &o_out[0], &o_out[1], &o_out[2], &o_out[3], &o_out[4],
                          &o_out[5], &o_out[6], &o_out[7], &o_out[8], &o_c, &pow3, &cbrt_, &o_x, &o_y))
        return NULL;
    if (!p_ddot) { PyErr_SetString(PyExc_RuntimeError, "sslstep: init_blas() first"); return NULL; }
    double C[19];
    if (!PyTuple_Check(o_c) || PyTuple_GET_SIZE(o_c) != 19) { PyErr_SetString(PyExc_TypeError, "consts"); return NULL; }
    for (int i = 0; i < 19; i++) {
        C[i] = PyFloat_AsDouble(PyTuple_GET_ITEM(o_c, i));
        if (C[i] == -1.0 && PyErr_Occurred()) return NULL;
    }
    const double dt = C[0], dt3 = C[1], KP = C[2], KV = C[3];
    const double yV = C[4], yA = C[5], yJ = C[6], ythr = C[7], yK4 = C[8], yAAJ = C[9], yA8 = C[10];
    const double sV = C[11], sA = C[12], sJ = C[13], sthr = C[14], sK4 = C[15], sAAJ = C[16], sA8 = C[17], Bb = C[18];
    const int hasB = !isnan(Bb);
    Py_buffer B[19];
    PyObject *all[19];
    for (int i = 0; i < 8; i++) all[i] = o_in[i];
    for (int i = 0; i < 9; i++) all[8 + i] = o_out[i];
    all[17] = o_x;
    all[18] = o_y;
    int got = 0;
    for (; got < 19; got++)
        if (getbuf(all[got], &B[got], 1, got >= 8) < 0) break;
    PyObject *ret = NULL;
    if (got < 19) goto done;
    Py_ssize_t n = B[0].len / 8;
    const Py_ssize_t want[19] = {1, 1, 1, 2, 2, 2, 3, 3, 2, 2, 2, 1, 1, 1, 3, 3, 3, 1, 1};
    int bad = n < 1 || n > NR_MAX;
    for (int i = 0; i < 19 && !bad; i++) bad = B[i].len != want[i] * n * 8;
    if (bad) { PyErr_SetString(PyExc_ValueError, "step_rows: shapes"); goto done; }
    {
    const double *yaw = B[0].buf, *w = B[1].buf, *wd = B[2].buf, *P = B[3].buf, *Vb = B[4].buf, *Ab = B[5].buf,
                 *r = B[6].buf, *rd = B[7].buf;
    double *p_new = B[8].buf, *v_new = B[9].buf, *a_new = B[10].buf, *yaw_new = B[11].buf, *w_new = B[12].buf,
           *wd_new = B[13].buf, *Q = B[14].buf, *QD = B[15].buf, *QDD = B[16].buf, *xs = B[17].buf, *ys = B[18].buf;
    double tY[NR_MAX], t3Y[NR_MAX], eY[NR_MAX], argY[NR_MAX], cbY[NR_MAX], jw[NR_MAX];
    double eb[NR_MAX][2], rdb[NR_MAX][2], e2[NR_MAX][2], ne[NR_MAX], argN[NR_MAX], cbN[NR_MAX];
    /* ---- the yaw: PlanarBase._axis(e, rd, v = w, a = wd, yaw_rate, yaw_accel, yaw_jerk, norm=False) on rows */
    const double VgY = yV - yJ * dt * dt - yA * dt;
    for (Py_ssize_t i = 0; i < n; i++) tY[i] = fabs(wd[i]) / yJ;
    if (np_call(pow3, o_x, xs, o_y, ys, tY, t3Y, n) < 0) goto done;              /* t ** 3 (numpy) */
    for (Py_ssize_t i = 0; i < n; i++) {
        double e0 = r[3 * i + 2] - yaw[i];
        double X = (w[i] - rd[3 * i + 2]) * tY[i] + 0.5 * wd[i] * tY[i] * tY[i];
        X = X - nsign(wd[i]) * yJ * t3Y[i] / 6.0;
        eY[i] = e0 - X;
        double dist = nmax(fabs(eY[i]), 0.0);
        argY[i] = dist * dist * yJ;
    }
    if (np_call(cbrt_, o_x, xs, o_y, ys, argY, cbY, n) < 0) goto done;           /* np.cbrt */
    for (Py_ssize_t i = 0; i < n; i++) {
        double ae = fabs(eY[i]);
        double dist = nmax(ae, 0.0);
        double bs = dist <= ythr ? cbY[i] : 0.5 * (yAAJ + sqrt(yK4 + yA8 * dist));
        double v_pos = nsign(eY[i]) * nmin(KP * ae, bs);
        double v_cmd = nclip(rd[3 * i + 2] + v_pos, -VgY, VgY);
        double a_raw = sqrt_ctrl(v_cmd - w[i], KV, yJ);
        double a_cmd = nclip(a_raw, -yA, yA);
        double room_up = nmax(0.0, VgY - w[i]), room_dn = nmax(0.0, VgY + w[i]);
        a_cmd = nclip(a_cmd, -sqrt(2.0 * yJ * room_dn), sqrt(2.0 * yJ * room_up));
        jw[i] = nclip((a_cmd - wd[i]) / dt, -yJ, yJ);
    }
    /* ---- the translation: into the body frame, then _axis_norm_rows */
    const double Vg = sV - sJ * dt * dt - sA * dt;
    for (Py_ssize_t i = 0; i < n; i++) {
        double c = cos(yaw[i]), s = sin(yaw[i]);
        double x[2] = {r[3 * i] - P[2 * i], r[3 * i + 1] - P[2 * i + 1]};
        rot2(c, s, -1.0, x, eb[i]);
        double x2[2] = {rd[3 * i], rd[3 * i + 1]};
        rot2(c, s, -1.0, x2, rdb[i]);
        const double *v = Vb + 2 * i, *a = Ab + 2 * i;
        double na = norm2(a);
        double t = na / sJ;
        double t3 = pow(t, 3.0);                                               /* Python's float ** */
        if (!isfinite(t) || isinf(t3)) { PyErr_SetString(PyExc_ArithmeticError, "step_rows: t ** 3"); goto done; }
        for (int q = 0; q < 2; q++) {
            if (na > 0.0) {
                double X = (v[q] - rdb[i][q]) * t + 0.5 * a[q] * t * t;
                X = X - a[q] / na * sJ * t3 / 6.0;
                e2[i][q] = eb[i][q] - X;
            } else {
                e2[i][q] = eb[i][q];
            }
        }
        ne[i] = norm2(e2[i]);
        double dist = nmax(ne[i], 0.0);
        argN[i] = dist * dist * sJ;
    }
    if (np_call(cbrt_, o_x, xs, o_y, ys, argN, cbN, n) < 0) goto done;           /* np.cbrt */
    for (Py_ssize_t i = 0; i < n; i++) {
        const double *v = Vb + 2 * i, *a = Ab + 2 * i;
        double dist = nmax(ne[i], 0.0);
        double bs = dist <= sthr ? cbN[i] : 0.5 * (sAAJ + sqrt(sK4 + sA8 * dist));
        double sp = nmin(KP * ne[i], bs);
        double vpos[2], x[2], vcmd[2], err[2], a_raw[2], a_cmd[2], u[2], jj[2];
        for (int q = 0; q < 2; q++) vpos[q] = ne[i] > 0 ? e2[i][q] / ne[i] * sp : 0.0;
        for (int q = 0; q < 2; q++) x[q] = rdb[i][q] + vpos[q];
        clipn(x, Vg, vcmd);
        for (int q = 0; q < 2; q++) err[q] = vcmd[q] - v[q];
        double nerr = norm2(err);                                              /* _sqrtn_rows */
        double sc = sqrt_ctrl(nerr, KV, sJ);
        for (int q = 0; q < 2; q++) a_raw[q] = nerr == 0.0 ? 0.0 : err[q] / nerr * sc;
        clipn(a_raw, sA, a_cmd);
        double sp0 = norm2(v);
        u[0] = v[0] / sp0;
        u[1] = v[1] / sp0;
        if (hasB) {                                                            /* braking up to `brake`: one grip */
            double ap = dot2(a_raw, u);
            double ab = nmax(ap, -Bb);
            double side = nmin(sA, sqrt(nmax(0.0, Bb * Bb - ab * ab)));
            if ((sp0 > 1e-6) && (ap < 0.0)) {
                double z[2] = {a_raw[0] - ap * u[0], a_raw[1] - ap * u[1]}, zc[2];
                clipn(z, side, zc);
                a_cmd[0] = ab * u[0] + zc[0];
                a_cmd[1] = ab * u[1] + zc[1];
            }
        }
        double ap = dot2(a_cmd, u);                                            /* the velocity guard */
        double cap = sqrt(2.0 * sJ * nmax(0.0, Vg - sp0));
        if ((sp0 > 0.0) && (ap > cap)) {
            a_cmd[0] = a_cmd[0] - (ap - cap) * u[0];
            a_cmd[1] = a_cmd[1] - (ap - cap) * u[1];
        }
        double z[2] = {(a_cmd[0] - a[0]) / dt, (a_cmd[1] - a[1]) / dt};
        clipn(z, sJ, jj);
        /* ---- integrate (_step_rows' tail) */
        double vn[2], dp[2], an[2];
        for (int q = 0; q < 2; q++) {
            vn[q] = v[q] + a[q] * dt + 0.5 * jj[q] * dt * dt;
            dp[q] = v[q] * dt + 0.5 * a[q] * dt * dt + jj[q] * dt3 / 6.0;
            an[q] = a[q] + jj[q] * dt;
        }
        double ym = yaw[i] + 0.5 * w[i] * dt;
        double cm = cos(ym), sm = sin(ym);
        p_new[2 * i] = P[2 * i] + (cm * dp[0] - sm * dp[1]);
        p_new[2 * i + 1] = P[2 * i + 1] + (sm * dp[0] + cm * dp[1]);
        double yn = yaw[i] + (w[i] * dt + 0.5 * wd[i] * dt * dt + jw[i] * dt3 / 6.0);
        double wn = w[i] + (wd[i] * dt + 0.5 * jw[i] * dt * dt);
        double wdn = wd[i] + jw[i] * dt;
        v_new[2 * i] = vn[0]; v_new[2 * i + 1] = vn[1];
        a_new[2 * i] = an[0]; a_new[2 * i + 1] = an[1];
        yaw_new[i] = yn; w_new[i] = wn; wd_new[i] = wdn;
        double c = cos(yn), s = sin(yn), vw[2], aw[2];
        rot2(c, s, 1.0, vn, vw);
        rot2(c, s, 1.0, an, aw);
        Q[3 * i] = p_new[2 * i]; Q[3 * i + 1] = p_new[2 * i + 1]; Q[3 * i + 2] = yn;
        QD[3 * i] = vw[0]; QD[3 * i + 1] = vw[1]; QD[3 * i + 2] = wn;
        QDD[3 * i] = aw[0]; QDD[3 * i + 1] = aw[1]; QDD[3 * i + 2] = wdn;
    }
    ret = Py_None;
    Py_INCREF(ret);
    }
done:
    for (int i = 0; i < got; i++) PyBuffer_Release(&B[i]);
    return ret;
}


/* hermite(P0, V0, P1, V1, Hm, kp, kd, M, q, qd, qdd, u0): bodies/ssl_robot/body.py Group._hermite's arithmetic.
   Hm (12, n): the rows of H, Hd, Hdd (4 each, the (n, 1) columns); q, qd, qdd, u0 (n, nb) written:
   q = sum(c * x for c, x in zip(H, (P0, V0, P1, V1))) (Python's sum: 0 + the first term, then left to right),
   u0 = kp q + kd qd + M qdd. */
static PyObject *py_hermite(PyObject *self, PyObject *args) {
    PyObject *o[12];
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOO", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &o[8], &o[9],
                          &o[10], &o[11]))
        return NULL;
    Py_buffer B[12];
    int got = 0;
    for (; got < 12; got++)
        if (getbuf(o[got], &B[got], 1, got >= 8) < 0) break;
    PyObject *ret = NULL;
    if (got < 12) goto done;
    Py_ssize_t nb = B[0].len / 8, n = B[4].len / 8 / 12;
    int bad = n < 1 || B[4].len != 12 * n * 8;
    for (int i = 0; i < 8 && !bad; i++) if (i != 4) bad = B[i].len != nb * 8;
    for (int i = 8; i < 12 && !bad; i++) bad = B[i].len != n * nb * 8;
    if (bad) { PyErr_SetString(PyExc_ValueError, "hermite: shapes"); goto done; }
    {
    const double *X[4] = {B[0].buf, B[1].buf, B[2].buf, B[3].buf}, *H = B[4].buf, *kp = B[5].buf, *kd = B[6].buf,
                 *M = B[7].buf;
    double *out[3] = {B[8].buf, B[9].buf, B[10].buf}, *u0 = B[11].buf;
    for (Py_ssize_t k = 0; k < n; k++)
        for (Py_ssize_t i = 0; i < nb; i++) {
            double v3[3];
            for (int d = 0; d < 3; d++) {
                const double *h = H + (4 * d) * n + k;
                double acc = 0.0 + h[0] * X[0][i];
                acc = acc + h[n] * X[1][i];
                acc = acc + h[2 * n] * X[2][i];
                acc = acc + h[3 * n] * X[3][i];
                v3[d] = acc;
                out[d][k * nb + i] = acc;
            }
            u0[k * nb + i] = kp[i] * v3[0] + kd[i] * v3[1] + M[i] * v3[2];
        }
    ret = Py_None;
    Py_INCREF(ret);
    }
done:
    for (int i = 0; i < got; i++) PyBuffer_Release(&B[i]);
    return ret;
}


/* vnorm(x0, x1) -> np.linalg.norm of the float64 2-vector (sqrt of numpy's 1-D dot: 0.0 + cblas_ddot);
   rot(c, s, v0, v1) -> np.array([[c, -s], [s, c]]) @ np.array([v0, v1]) (numpy's matmul: gemv) as two floats */
static PyObject *py_vnorm(PyObject *self, PyObject *args) {
    double x[2];
    if (!PyArg_ParseTuple(args, "dd", &x[0], &x[1])) return NULL;
    if (!p_ddot) { PyErr_SetString(PyExc_RuntimeError, "sslstep: init_blas() first"); return NULL; }
    return PyFloat_FromDouble(norm2(x));
}

static PyObject *py_rot(PyObject *self, PyObject *args) {
    double c, s, x[2], y[2];
    if (!PyArg_ParseTuple(args, "dddd", &c, &s, &x[0], &x[1])) return NULL;
    if (!p_dgemv) { PyErr_SetString(PyExc_RuntimeError, "sslstep: init_blas() first"); return NULL; }
    rot2(c, s, 1.0, x, y);
    return Py_BuildValue("dd", y[0], y[1]);
}


/* beam(model_addr, data_addr, site_a, site_b, geomgroup (6 bytes), bodyexclude, beam_prep bytes) -> (x, geomid) or None.
   bodies/ssl_robot/body.py Rig._beam's ray: mj_ray(m, d, site_xpos[a], site_xpos[b] - site_xpos[a], geomgroup,
   flg_static=1, bodyexclude) (MuJoCo 3.3.7 engine_ray.c, the same elimination rules and the same per-geom functions
   in the same order, the nearest hit kept by the same test), but a geom whose bounding sphere (geom_rbound about
   geom_xpos, with a margin) cannot reach the segment pnt + x vec, 0 <= x <= 1, is not tested: the caller only asks
   whether the nearest hit is at 0 <= x <= 1 and which geom it is, and that answer is the same (a skipped geom has no
   hit in [0, 1], so it is never the nearest hit in [0, 1]). None: a case this does not cover (an SDF geom, a vector
   too short: mj_ray's own error) -> the caller calls mj_ray. */
/* beam_prep(model_addr) -> bytes: per body a radius about its origin (body_xpos) within which all its geoms lie
   (max |geom_pos| + geom_rbound over its geoms), or -1 when a geom of it is not bounded that way (plane, hfield, sdf,
   rbound 0); empty bytes when the geoms are not numbered body by body (then beam tests every geom) */
static PyObject *py_beam_prep(PyObject *self, PyObject *args) {
    unsigned long long maddr;
    if (!PyArg_ParseTuple(args, "K", &maddr)) return NULL;
    const mjModel *m = (const mjModel *)(uintptr_t)maddr;
    int next = 0;
    for (int b = 0; b < m->nbody; b++) {
        if (m->body_geomnum[b] == 0) continue;
        if (m->body_geomadr[b] != next) return PyBytes_FromStringAndSize("", 0);
        next += m->body_geomnum[b];
    }
    if (next != m->ngeom) return PyBytes_FromStringAndSize("", 0);
    PyObject *o = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)m->nbody * 8);
    if (!o) return NULL;
    double *R = (double *)PyBytes_AS_STRING(o);
    for (int b = 0; b < m->nbody; b++) {
        double r = 0;
        for (int i = m->body_geomadr[b]; i < m->body_geomadr[b] + m->body_geomnum[b]; i++) {
            int type = m->geom_type[i];
            if (!(m->geom_rbound[i] > 0) || !(type == mjGEOM_SPHERE || type == mjGEOM_CAPSULE ||
                type == mjGEOM_ELLIPSOID || type == mjGEOM_CYLINDER || type == mjGEOM_BOX || type == mjGEOM_MESH)) {
                r = -1;
                break;
            }
            const mjtNum *gp = m->geom_pos + 3 * i;
            double gr = sqrt(gp[0] * gp[0] + gp[1] * gp[1] + gp[2] * gp[2]) + m->geom_rbound[i];
            if (gr > r) r = gr;
        }
        R[b] = r;
    }
    return o;
}

/* the closest point of the segment p + t v (0 <= t <= 1) to c farther than lim from it */
static inline int seg_far(const mjtNum *c, const mjtNum *p, const mjtNum *v, mjtNum vv, mjtNum lim) {
    mjtNum w0 = c[0] - p[0], w1 = c[1] - p[1], w2 = c[2] - p[2];
    mjtNum t = (w0 * v[0] + w1 * v[1] + w2 * v[2]) / vv;
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    mjtNum e0 = w0 - t * v[0], e1 = w1 - t * v[1], e2 = w2 - t * v[2];
    return e0 * e0 + e1 * e1 + e2 * e2 > lim * lim;
}

static PyObject *py_beam(PyObject *self, PyObject *args) {
    unsigned long long maddr, daddr;
    int sa, sb, bodyexclude;
    Py_buffer gg, bp;
    if (!PyArg_ParseTuple(args, "KKiiy*iy*", &maddr, &daddr, &sa, &sb, &gg, &bodyexclude, &bp)) return NULL;
    const mjModel *m = (const mjModel *)(uintptr_t)maddr;
    const mjData *d = (const mjData *)(uintptr_t)daddr;
    const unsigned char *geomgroup = gg.buf;
    PyObject *ret = NULL;
    if (gg.len < mjNGROUP || !p_ray_geom || !p_ray_mesh || !p_ray_hfield || sa < 0 || sb < 0 || sa >= m->nsite ||
        sb >= m->nsite) {
        ret = Py_None; Py_INCREF(ret); goto done;
    }
    {
    const mjtNum *pa = d->site_xpos + 3 * sa, *pb = d->site_xpos + 3 * sb;
    mjtNum pnt[3] = {pa[0], pa[1], pa[2]};
    mjtNum vec[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
    mjtNum vv = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
    if (!(sqrt(vv) >= 1e-14)) { ret = Py_None; Py_INCREF(ret); goto done; }   /* mj_ray's mjMINVAL check: its path */
    mjtNum dist = -1;
    int id = -1;
    const double *BR = bp.len == (Py_ssize_t)m->nbody * 8 ? (const double *)bp.buf : NULL;
    int bnext = 0;                                       /* geoms before this id belong to bodies already judged */
    for (int i = 0; i < m->ngeom; i++) {
        if (BR && i >= bnext) {                          /* a new body: skip all its geoms if it is out of reach */
            int b = m->geom_bodyid[i];
            bnext = m->body_geomadr[b] + m->body_geomnum[b];
            if (BR[b] >= 0 && seg_far(d->xpos + 3 * b, pnt, vec, vv, BR[b] * (1 + 1e-6) + 1e-6)) {
                i = bnext - 1;
                continue;
            }
        }
        /* ray_eliminate */
        if (m->geom_bodyid[i] == bodyexclude) continue;
        if (m->geom_matid[i] < 0 && m->geom_rgba[4 * i + 3] == 0) continue;
        if (m->geom_matid[i] >= 0 && m->mat_rgba[4 * m->geom_matid[i] + 3] == 0) continue;
        int grp = m->geom_group[i];
        grp = grp < 0 ? 0 : (grp > mjNGROUP - 1 ? mjNGROUP - 1 : grp);
        if (geomgroup[grp] == 0) continue;
        int type = m->geom_type[i];
        if (type == mjGEOM_SDF) { ret = Py_None; Py_INCREF(ret); goto done; }
        /* the cull: the closest point of the segment to the geom's centre farther than its bounding sphere */
        mjtNum rb = m->geom_rbound[i];
        if (rb > 0 && (type == mjGEOM_SPHERE || type == mjGEOM_CAPSULE || type == mjGEOM_ELLIPSOID ||
                       type == mjGEOM_CYLINDER || type == mjGEOM_BOX || type == mjGEOM_MESH) &&
            seg_far(d->geom_xpos + 3 * i, pnt, vec, vv, rb * (1 + 1e-6) + 1e-6))
            continue;
        mjtNum newdist;
        if (type == mjGEOM_MESH) newdist = p_ray_mesh(m, d, i, pnt, vec);
        else if (type == mjGEOM_HFIELD) newdist = p_ray_hfield(m, d, i, pnt, vec);
        else newdist = p_ray_geom(d->geom_xpos + 3 * i, d->geom_xmat + 9 * i, m->geom_size + 3 * i, pnt, vec, type);
        if (newdist >= 0 && (newdist < dist || dist < 0)) {
            dist = newdist;
            id = i;
        }
    }
    ret = Py_BuildValue("di", (double)dist, id);
    }
done:
    PyBuffer_Release(&gg);
    PyBuffer_Release(&bp);
    return ret;
}


/* rnd(x, n): Python's round(x, n), the same float. For a float x and 0 <= n <= 22 the exact path: k = the integer
   nearest to x 10^n (exact value: p = fl(x 10^n) and its exact error e = fma(x, 10^n, -p)), decided only when the
   exact offset is clear of the half (0.5 - |p - rint(p)| > |e|), then k / 10^n (one correctly rounded division =
   CPython's strtod of the rounded decimal); a zero keeps x's sign. Anything else (another type, n out of range,
   inf / nan, |x 10^n| >= 2^50, a tie or near tie) -> round(x, n) itself. */
static const double P10[23] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14,
                               1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
static PyObject *round_fn = NULL;

static PyObject *py_rnd(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "rnd(x, n)"); return NULL; }
    PyObject *xo = args[0], *no = args[1];
    if (PyFloat_CheckExact(xo) && PyLong_CheckExact(no)) {
        long n = PyLong_AsLong(no);
        if (n == -1 && PyErr_Occurred()) PyErr_Clear();
        else if (n >= 0 && n <= 22) {
            double x = PyFloat_AS_DOUBLE(xo);
            if (isfinite(x) && x != 0.0) {
                double P = P10[n], p = x * P;
                if (fabs(p) < 0.25) return PyFloat_FromDouble(copysign(0.0, x));
                if (fabs(p) < 1125899906842624.0) {                     /* 2^50 */
                    double e = fma(x, P, -p);
                    double k0 = rint(p), r = p - k0;
                    if (0.5 - fabs(r) > fabs(e)) {
                        double res = k0 / P;
                        if (res == 0.0) res = copysign(0.0, x);
                        return PyFloat_FromDouble(res);
                    }
                }
            }
        }
    }
    if (!round_fn) {
        PyObject *bi = PyEval_GetBuiltins();
        round_fn = bi ? PyDict_GetItemString(bi, "round") : NULL;
        if (!round_fn) { PyErr_SetString(PyExc_RuntimeError, "rnd: no builtins.round"); return NULL; }
        Py_INCREF(round_fn);
    }
    return PyObject_Vectorcall(round_fn, args, 2, NULL);
}

static PyMethodDef methods[] = {
    {"init", py_init, METH_VARARGS, "init(libmujoco_path) -> bool: open the loaded libmujoco (RTLD_NOLOAD)"},
    {"substeps", py_substeps, METH_VARARGS, "one control step's physics sub-steps (see the file's comment)"},
    {"init_blas", py_init_blas, METH_VARARGS, "init_blas(numpy's BLAS library, ddot symbol, dgemv symbol) -> bool"},
    {"rnd", (PyCFunction)(void (*)(void))py_rnd, METH_FASTCALL, "round(x, n), the same float (see its comment)"},
    {"beam_prep", py_beam_prep, METH_VARARGS, "per-body bounding radii for beam (see its comment)"},
    {"beam", py_beam, METH_VARARGS, "Rig._beam's ray (mj_ray with a bounding-sphere cull; see its comment)"},
    {"vnorm", py_vnorm, METH_VARARGS, "np.linalg.norm of a 2-vector (numpy's BLAS dot)"},
    {"rot", py_rot, METH_VARARGS, "[[c, -s], [s, c]] @ v (numpy's BLAS gemv)"},
    {"hermite", py_hermite, METH_VARARGS, "Group._hermite's tables (see its comment)"},
    {"step_rows", py_step_rows, METH_VARARGS, "bodies/servo.py _step_rows, bit for bit (see step_rows' comment)"},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_ro_sslstep", NULL, -1, methods};

/* core/native/build.py passes the sha256 of this file: core/natives.py loads only a module built from the source
   next to it (a stale build takes the Python path) */
#ifndef RO_SRC_SHA256
#define RO_SRC_SHA256 ""
#endif
PyMODINIT_FUNC PyInit__ro_sslstep(void) {
    PyObject *m = PyModule_Create(&mod);
    if (m) PyModule_AddIntConstant(m, "ABI", 1);
    if (m) PyModule_AddStringConstant(m, "SRC", RO_SRC_SHA256);
    return m;
}
