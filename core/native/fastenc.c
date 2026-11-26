/* core/native/fastenc.c (core 0.5.41): one pass that scrubs a hidden seed out of a reply and encodes it as JSON.

   encode(value, seeds, strs, keep, raw_type) -> list of pieces (bytes, and memoryviews of spliced JsonRaw text)

   The bytes are exactly those of the core's pure-Python path (core/fastenc.py py_encode):
       core.http.encode_reply(core.seeds.scrub(value, seed, salt, world))     (seeds non-empty: a hidden-seed match)
       core.http.encode_reply(value)                                          (seeds empty: nothing to hide)
   i.e. json.dumps(..., default=float) with the default separators ", " / ": ", ensure_ascii, allow_nan, and every
   core.http.JsonRaw that encode_reply splices (one reached through dicts only, at most 4 levels down) written as a
   JSON string whose text is the raw bytes (not copied: the piece is the JsonRaw's memoryview).

   Anything this module does not reproduce exactly raises fastenc.Fallback and the caller takes the Python path:
   subclasses of dict / list / tuple, a JsonRaw anywhere else, nesting deeper than MAX_DEPTH, a seed outside int64,
   an object whose float() fails (the Python path then raises its own error). The GIL is held throughout (the walk
   reads Python objects); the point is that it is held for far less time. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <string.h>

#define MAX_DEPTH 200
#define MAX_SEEDS 8
#define MAX_STRS 8

static PyObject *Fallback;

typedef struct {
    char *buf;
    Py_ssize_t len, cap;
    PyObject *pieces;           /* list of finished pieces (only when a JsonRaw was spliced) */
    long long seeds[MAX_SEEDS];
    int nseeds;
    PyObject *strs[MAX_STRS];   /* borrowed */
    int nstrs;
    PyObject *keep;             /* a frozenset/set of str (borrowed) */
    PyObject *raw_type;         /* core.http.JsonRaw or NULL (borrowed) */
} W;

static int grow(W *w, Py_ssize_t need) {
    if (w->len + need <= w->cap) return 0;
    Py_ssize_t cap = w->cap ? w->cap : 4096;
    while (cap < w->len + need) cap *= 2;
    char *nb = PyMem_Realloc(w->buf, cap);
    if (!nb) { PyErr_NoMemory(); return -1; }
    w->buf = nb;
    w->cap = cap;
    return 0;
}

static inline int put(W *w, const char *s, Py_ssize_t n) {
    if (grow(w, n) < 0) return -1;
    memcpy(w->buf + w->len, s, n);
    w->len += n;
    return 0;
}
#define PUTS(w, lit) put((w), (lit), (Py_ssize_t)(sizeof(lit) - 1))

static int fallback(const char *why) {
    if (!PyErr_Occurred()) PyErr_SetString(Fallback, why);
    else {
        PyErr_Clear();
        PyErr_SetString(Fallback, why);
    }
    return -1;
}

/* json's ascii escaping (CPython Modules/_json.c ascii_escape_unicode) */
static int put_str(W *w, PyObject *s) {
    Py_ssize_t n = PyUnicode_GET_LENGTH(s);
    int kind = PyUnicode_KIND(s);
    const void *data = PyUnicode_DATA(s);
    if (grow(w, n + 2) < 0) return -1;
    w->buf[w->len++] = '"';
    if (kind == PyUnicode_1BYTE_KIND) {             /* fast path: runs of plain characters copied at once */
        const unsigned char *p = (const unsigned char *)data;
        Py_ssize_t i = 0;
        while (i < n) {
            Py_ssize_t j = i;
            while (j < n && p[j] >= ' ' && p[j] <= '~' && p[j] != '\\' && p[j] != '"') j++;
            if (j > i && put(w, (const char *)p + i, j - i) < 0) return -1;
            if (j >= n) break;
            unsigned c = p[j];
            char tmp[8];
            int k = 0;
            tmp[k++] = '\\';
            switch (c) {
            case '\\': tmp[k++] = '\\'; break;
            case '"': tmp[k++] = '"'; break;
            case '\b': tmp[k++] = 'b'; break;
            case '\f': tmp[k++] = 'f'; break;
            case '\n': tmp[k++] = 'n'; break;
            case '\r': tmp[k++] = 'r'; break;
            case '\t': tmp[k++] = 't'; break;
            default: k += sprintf(tmp + k, "u%04x", c);
            }
            if (put(w, tmp, k) < 0) return -1;
            i = j + 1;
        }
        goto done;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        Py_UCS4 c = PyUnicode_READ(kind, data, i);
        char tmp[16];
        int k = 0;
        if (c >= ' ' && c <= '~' && c != '\\' && c != '"') { tmp[k++] = (char)c; }
        else {
            tmp[k++] = '\\';
            switch (c) {
            case '\\': tmp[k++] = '\\'; break;
            case '"': tmp[k++] = '"'; break;
            case '\b': tmp[k++] = 'b'; break;
            case '\f': tmp[k++] = 'f'; break;
            case '\n': tmp[k++] = 'n'; break;
            case '\r': tmp[k++] = 'r'; break;
            case '\t': tmp[k++] = 't'; break;
            default:
                if (c >= 0x10000) {
                    Py_UCS4 v = c - 0x10000;
                    Py_UCS4 hi = 0xd800 | ((v >> 10) & 0x3ff), lo = 0xdc00 | (v & 0x3ff);
                    k += sprintf(tmp + k, "u%04x\\u%04x", (unsigned)hi, (unsigned)lo);
                } else {
                    k += sprintf(tmp + k, "u%04x", (unsigned)c);
                }
            }
        }
        if (put(w, tmp, k) < 0) return -1;
    }
done:
    if (grow(w, 1) < 0) return -1;
    w->buf[w->len++] = '"';
    return 0;
}

/* float: json's encoder_encode_float (NaN / Infinity / -Infinity, else float.__repr__) */
static int put_double(W *w, double d) {
    if (!isfinite(d)) {
        if (d > 0) return PUTS(w, "Infinity");
        if (d < 0) return PUTS(w, "-Infinity");
        return PUTS(w, "NaN");
    }
    /* fast path (most of a reply's floats are rounded to a few decimals): the shortest p in 0..9 with
       x = round(d * 10^p) and x / 10^p == d (IEEE: the double nearest to the decimal x / 10^p is d, so that decimal
       round-trips); |d| * 10^p < 2^50 keeps the round-trip interval (< 1 ulp) narrower than 10^-p / 4, so x is the
       only p-decimal that does, and no shorter string can (fewer decimals failed; the integer part is exact). For
       1e-3 <= |d| < 1e15 float.__repr__ writes exactly these digits in fixed notation ("x.0" when p = 0). */
    static const double P10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9};
    double a = fabs(d);
    if (d == 0.0) return signbit(d) ? PUTS(w, "-0.0") : PUTS(w, "0.0");
    if (a >= 1e-3 && a < 1e15) {
        for (int p = 0; p <= 9; p++) {
            double y = a * P10[p];
            if (y >= 1125899906842624.0) break;            /* 2^50 */
            double xr = nearbyint(y);
            if (xr / P10[p] != a) continue;
            unsigned long long x = (unsigned long long)xr;
            char tmp[40];
            char *e = tmp + sizeof tmp;
            char *q = e;
            int digits = 0;
            if (p == 0) { *--q = '0'; *--q = '.'; }
            do {
                *--q = (char)('0' + (int)(x % 10));
                x /= 10;
                digits++;
                if (digits == p) *--q = '.';
            } while (x || digits <= p);
            if (q[0] == '.') *--q = '0';
            if (d < 0) *--q = '-';
            return put(w, q, e - q);
        }
    }
    char *s = PyOS_double_to_string(d, 'r', 0, Py_DTSF_ADD_DOT_0, NULL);
    if (!s) return -1;
    int r = put(w, s, (Py_ssize_t)strlen(s));
    PyMem_Free(s);
    return r;
}

/* int: PyLong_Type.tp_repr (json's path for int and its subclasses) */
static int put_long(W *w, PyObject *o) {
    int of = 0;
    long long v = PyLong_AsLongLongAndOverflow(o, &of);
    if (v == -1 && PyErr_Occurred()) return -1;
    if (!of) {
        char tmp[24];
        int k = snprintf(tmp, sizeof tmp, "%lld", v);
        return put(w, tmp, k);
    }
    PyObject *r = PyLong_Type.tp_repr(o);
    if (!r) return -1;
    Py_ssize_t n;
    const char *s = PyUnicode_AsUTF8AndSize(r, &n);
    int rc = s ? put(w, s, n) : -1;
    Py_DECREF(r);
    return rc;
}

static inline int seed_int(W *w, PyObject *o) {   /* isinstance(o, int) and o in ints */
    int of = 0;
    long long v = PyLong_AsLongLongAndOverflow(o, &of);
    if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); return 0; }
    if (of) return 0;
    for (int i = 0; i < w->nseeds; i++) if (w->seeds[i] == v) return 1;
    return 0;
}

static inline int seed_float(W *w, double d) {     /* isinstance(o, float) and o in ints (exact comparison) */
    if (!isfinite(d) || d != floor(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) return 0;
    long long v = (long long)d;
    for (int i = 0; i < w->nseeds; i++) if (w->seeds[i] == v) return 1;
    return 0;
}

static inline int seed_str(W *w, PyObject *o) {
    for (int i = 0; i < w->nstrs; i++) {
        PyObject *s = w->strs[i];
        if (PyUnicode_GET_LENGTH(s) == PyUnicode_GET_LENGTH(o) && PyUnicode_Compare(s, o) == 0) return 1;
    }
    if (PyErr_Occurred()) PyErr_Clear();
    return 0;
}

/* the scrub's key tests on str(key): "seed" / "*_seed", and KEEP */
static inline int key_seedish(PyObject *key) {
    if (!key) return 0;
    Py_ssize_t n;
    const char *s = PyUnicode_AsUTF8AndSize(key, &n);
    if (!s) { PyErr_Clear(); return 0; }
    if (n == 4 && memcmp(s, "seed", 4) == 0) return 1;
    return n >= 5 && memcmp(s + n - 5, "_seed", 5) == 0;
}

static int flush_raw(W *w, PyObject *raw) {
    /* the text so far becomes a piece, then the raw memoryview; a JsonRaw is written as "<raw>" */
    if (put(w, "\"", 1) < 0) return -1;
    PyObject *b = PyBytes_FromStringAndSize(w->buf, w->len);
    if (!b) return -1;
    if (PyList_Append(w->pieces, b) < 0) { Py_DECREF(b); return -1; }
    Py_DECREF(b);
    w->len = 0;
    PyObject *mv = PyObject_GetAttrString(raw, "raw");
    if (!mv) return -1;
    int r = PyList_Append(w->pieces, mv);
    Py_DECREF(mv);
    if (r < 0) return -1;
    return put(w, "\"", 1);
}

/* enc: go(x, key) of core/seeds.py scrub (when sc), then json's encoding of the result.
   key: str(key) of the dict entry holding x (NULL: a list item or the top). rawok: x is reached through dicts only and
   at most 4 levels down (where encode_reply would splice a JsonRaw). */
static int enc(W *w, PyObject *x, PyObject *key, int sc, int depth, int rawok) {
    if (depth > MAX_DEPTH) return fallback("too deep");
    if (sc && key) {
        if (key_seedish(key) && !PyDict_Check(x) && !PyList_Check(x) && !PyTuple_Check(x))
            return PUTS(w, "-1");
        if (PySet_Contains(w->keep, key) == 1) sc = 0;          /* KEEP: the value as it is */
        else if (PyErr_Occurred()) PyErr_Clear();
    }
    if (x == Py_None) return PUTS(w, "null");
    if (x == Py_True) return PUTS(w, "true");
    if (x == Py_False) return PUTS(w, "false");
    if (PyUnicode_Check(x)) {
        if (sc && w->nstrs && seed_str(w, x)) return PUTS(w, "\"-1\"");
        return put_str(w, x);
    }
    if (PyLong_Check(x)) {
        if (sc && seed_int(w, x)) return PUTS(w, "-1");
        return put_long(w, x);
    }
    if (PyFloat_Check(x)) {
        double d = PyFloat_AS_DOUBLE(x);
        if (sc && seed_float(w, d)) return PUTS(w, "-1.0");
        return put_double(w, d);
    }
    if (PyList_CheckExact(x) || PyTuple_CheckExact(x)) {
        Py_ssize_t n = PySequence_Fast_GET_SIZE(x);
        if (n == 0) return PUTS(w, "[]");
        if (PUTS(w, "[") < 0) return -1;
        for (Py_ssize_t i = 0; i < n; i++) {
            if (i && PUTS(w, ", ") < 0) return -1;
            PyObject *v = PySequence_Fast_GET_ITEM(x, i);
            if (enc(w, v, NULL, sc, depth + 1, 0) < 0) return -1;
            if (PyList_CheckExact(x) && PyList_GET_SIZE(x) != n) return fallback("list changed");
        }
        return PUTS(w, "]");
    }
    if (PyDict_CheckExact(x)) {
        if (PyDict_GET_SIZE(x) == 0) return PUTS(w, "{}");
        if (PUTS(w, "{") < 0) return -1;
        Py_ssize_t pos = 0, i = 0, n0 = PyDict_GET_SIZE(x);
        PyObject *k, *v;
        while (PyDict_Next(x, &pos, &k, &v)) {
            if (i++ && PUTS(w, ", ") < 0) return -1;
            PyObject *kstr = NULL;                   /* str(k) for the scrub's tests (str keys only can match) */
            if (PyUnicode_Check(k)) {
                if (!PyUnicode_CheckExact(k)) return fallback("str subclass key");
                kstr = k;
                if (put_str(w, k) < 0) return -1;
            } else if (PyFloat_Check(k)) {
                if (PUTS(w, "\"") < 0 || put_double(w, PyFloat_AS_DOUBLE(k)) < 0 || PUTS(w, "\"") < 0) return -1;
            } else if (k == Py_True) { if (PUTS(w, "\"true\"") < 0) return -1; }
            else if (k == Py_False) { if (PUTS(w, "\"false\"") < 0) return -1; }
            else if (k == Py_None) { if (PUTS(w, "\"null\"") < 0) return -1; }
            else if (PyLong_Check(k)) {
                if (PUTS(w, "\"") < 0 || put_long(w, k) < 0 || PUTS(w, "\"") < 0) return -1;
            } else return fallback("key type");
            if (PUTS(w, ": ") < 0) return -1;
            /* a non-str key: str(k) is never "seed", "*_seed" nor a KEEP name; the scrub still recurses with it */
            static PyObject *empty = NULL;
            if (!empty) { empty = PyUnicode_FromString(""); if (!empty) return -1; }
            Py_INCREF(v);                            /* hold v across the recursion (a default= call may run code) */
            int r = enc(w, v, kstr ? kstr : empty, sc, depth + 1, rawok && depth < 4);
            Py_DECREF(v);
            if (r < 0) return -1;
            if (PyDict_GET_SIZE(x) != n0) return fallback("dict changed");
        }
        return PUTS(w, "}");
    }
    if (PyDict_Check(x) || PyList_Check(x) || PyTuple_Check(x)) return fallback("container subclass");
    if (w->raw_type && Py_IS_TYPE(x, (PyTypeObject *)w->raw_type)) {
        if (!rawok || !w->pieces) return fallback("JsonRaw outside the spliced places");
        return flush_raw(w, x);
    }
    /* default=float: float(x), encoded as a float (the scrub left x as it was) */
    PyObject *f = PyNumber_Float(x);
    if (!f) return fallback("default=float failed");
    double d = PyFloat_AS_DOUBLE(f);
    Py_DECREF(f);
    return put_double(w, d);
}

static PyObject *py_encode(PyObject *self, PyObject *args) {
    PyObject *value, *seeds, *strs, *keep, *raw_type;
    if (!PyArg_ParseTuple(args, "OOOOO", &value, &seeds, &strs, &keep, &raw_type)) return NULL;
    W w;
    memset(&w, 0, sizeof w);
    if (!PyTuple_Check(seeds) || !PyTuple_Check(strs) || !PyAnySet_Check(keep))
        return PyErr_Format(PyExc_TypeError, "encode(value, seeds: tuple, strs: tuple, keep: set, raw_type)"), NULL;
    if (PyTuple_GET_SIZE(seeds) > MAX_SEEDS || PyTuple_GET_SIZE(strs) > MAX_STRS) { fallback("too many seeds"); return NULL; }
    w.nseeds = (int)PyTuple_GET_SIZE(seeds);
    for (int i = 0; i < w.nseeds; i++) {
        int of = 0;
        PyObject *s = PyTuple_GET_ITEM(seeds, i);
        if (!PyLong_CheckExact(s)) { fallback("seed type"); return NULL; }
        w.seeds[i] = PyLong_AsLongLongAndOverflow(s, &of);
        if (of || PyErr_Occurred()) { fallback("seed outside int64"); return NULL; }
    }
    w.nstrs = (int)PyTuple_GET_SIZE(strs);
    for (int i = 0; i < w.nstrs; i++) {
        PyObject *s = PyTuple_GET_ITEM(strs, i);
        if (!PyUnicode_CheckExact(s)) { fallback("str type"); return NULL; }
        w.strs[i] = s;
    }
    w.keep = keep;
    w.raw_type = raw_type == Py_None ? NULL : raw_type;
    int sc = w.nseeds > 0 || w.nstrs > 0;
    w.pieces = PyList_New(0);
    if (!w.pieces) return NULL;
    PyObject *empty = PyUnicode_FromString("");
    int r = empty ? enc(&w, value, sc ? empty : NULL, sc, 0, 1) : -1;
    Py_XDECREF(empty);
    PyObject *out = NULL;
    if (r == 0) {
        PyObject *b = PyBytes_FromStringAndSize(w.buf ? w.buf : "", w.len);
        if (b) {
            if (PyList_Append(w.pieces, b) == 0) { out = w.pieces; w.pieces = NULL; }
            Py_DECREF(b);
        }
    }
    PyMem_Free(w.buf);
    Py_XDECREF(w.pieces);
    return out;
}

static PyMethodDef methods[] = {
    {"encode", py_encode, METH_VARARGS,
     "encode(value, seeds, strs, keep, raw_type) -> [pieces]: core.http.encode_reply(core.seeds.scrub(value, ...))"},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_ro_fastenc", NULL, -1, methods};

/* core/native/build.py passes the sha256 of this file: core/natives.py loads only a module built from the source
   next to it (a stale build takes the Python path) */
#ifndef RO_SRC_SHA256
#define RO_SRC_SHA256 ""
#endif
PyMODINIT_FUNC PyInit__ro_fastenc(void) {
    PyObject *m = PyModule_Create(&mod);
    if (!m) return NULL;
    Fallback = PyErr_NewException("_ro_fastenc.Fallback", PyExc_Exception, NULL);
    if (!Fallback || PyModule_AddObject(m, "Fallback", Fallback) < 0) return NULL;
    Py_INCREF(Fallback);
    PyModule_AddIntConstant(m, "ABI", 1);
    PyModule_AddStringConstant(m, "SRC", RO_SRC_SHA256);
    return m;
}
