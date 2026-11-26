/* core/native/traj.c (core 0.5.41): bodies/ssl_robot/trajectory.py Plan2D._sync_T in C, bit for bit.

   sync_T(x0, xv0, x1, xv1, y0, yv0, y1, yv1, V, A) -> (max(tx, ty), alpha)

   The same IEEE double operations in the same order as the Python (BangBang1D.duration, the 24-step bisection):
   +, -, *, /, sqrt and fabs are correctly rounded in both; cos / sin are the C library's, which math.cos / math.sin
   call; Python's max / min are written as its comparisons (NaN included). Built with -ffp-contract=off (no fused
   multiply-add) and without -ffast-math; anything else would change the last bits. Arguments are Python floats. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

static inline double pmax2(double a, double b) { return b > a ? b : a; }   /* max(a, b): b only if b > a */

static double duration(double s0, double v0, double s1, double v1, double V, double A) {
    V = 1e-9 > V ? 1e-9 : V;
    A = 1e-9 > A ? 1e-9 : A;
    v0 = v0 < -V ? -V : (v0 > V ? V : v0);
    v1 = v1 < -V ? -V : (v1 > V ? V : v1);
    double ds = s1 - s0;
    double d_direct = (v0 + v1) / 2.0 * fabs(v1 - v0) / A;
    double sgn = ds >= d_direct ? 1.0 : -1.0;
    double ds_ = sgn * ds, v0_ = sgn * v0, v1_ = sgn * v1;
    double r2 = A * ds_ + 0.5 * (v0_ * v0_ + v1_ * v1_);
    double r = sqrt(pmax2(0.0, r2));
    double mv = pmax2(v0_, v1_);
    double vp = (-r >= mv - 1e-12) ? -r : r;
    vp = pmax2(pmax2(vp, v0_), v1_);
    if (vp > V) {
        double t1 = (V - v0_) / A;
        double t3 = (V - v1_) / A;
        double d1 = (V * V - v0_ * v0_) / (2 * A);
        double d3 = (V * V - v1_ * v1_) / (2 * A);
        double tc = pmax2(0.0, (ds_ - d1 - d3) / V);
        return 0.0 + pmax2(0.0, t1) + pmax2(0.0, tc) + pmax2(0.0, t3);
    }
    return 0.0 + pmax2(0.0, (vp - v0_) / A) + pmax2(0.0, 0.0) + pmax2(0.0, (vp - v1_) / A);
}

static PyObject *py_sync_T(PyObject *self, PyObject *args) {
    double x0, xv0, x1, xv1, y0, yv0, y1, yv1, V, A;
    if (!PyArg_ParseTuple(args, "dddddddddd", &x0, &xv0, &x1, &xv1, &y0, &yv0, &y1, &yv1, &V, &A)) return NULL;
    double lo = 1e-3, hi = M_PI / 2 - 1e-3, mid = M_PI / 4, tx = 0.0, ty = 0.0;
    for (int i = 0; i < 24; i++) {
        mid = 0.5 * (lo + hi);
        double c = cos(mid), s = sin(mid);
        tx = duration(x0, xv0, x1, xv1, V * c, A * c);
        ty = duration(y0, yv0, y1, yv1, V * s, A * s);
        if (tx > ty) hi = mid;
        else lo = mid;
    }
    return Py_BuildValue("(dd)", pmax2(tx, ty), mid);
}

static PyObject *py_duration(PyObject *self, PyObject *args) {
    double s0, v0, s1, v1, V, A;
    if (!PyArg_ParseTuple(args, "dddddd", &s0, &v0, &s1, &v1, &V, &A)) return NULL;
    return PyFloat_FromDouble(duration(s0, v0, s1, v1, V, A));
}

static PyMethodDef methods[] = {
    {"sync_T", py_sync_T, METH_VARARGS, "Plan2D._sync_T on floats -> (T, alpha)"},
    {"duration", py_duration, METH_VARARGS, "BangBang1D.duration"},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_ro_traj", NULL, -1, methods};
/* core/native/build.py passes the sha256 of this file: core/natives.py loads only a module built from the source
   next to it (a stale build takes the Python path) */
#ifndef RO_SRC_SHA256
#define RO_SRC_SHA256 ""
#endif
PyMODINIT_FUNC PyInit__ro_traj(void) {
    PyObject *m = PyModule_Create(&mod);
    if (m) PyModule_AddIntConstant(m, "ABI", 1);
    if (m) PyModule_AddStringConstant(m, "SRC", RO_SRC_SHA256);
    return m;
}
