/* core/native/fastdec.c (core 0.5.41): the seat's JSON reader for match replies, the same objects as json.loads.

   loads(data: bytes-like) -> object

   Equal to json.loads(data) for the replies the core sends: an ASCII text (the core encodes with ensure_ascii) of
   objects, arrays, strings (with \-escapes, surrogate pairs joined as json does, lone surrogates kept), numbers
   (no fraction and no exponent: int; else float, correctly rounded: an exact fast path when the decimal has at most
   15 significant digits and a power of ten up to 22, else CPython's own PyOS_string_to_double, which float() uses),
   true / false / null, NaN / Infinity / -Infinity, whitespace " \t\n\r". Duplicate keys: the last value at the first
   key's place (dict assignment, as json). Anything else (a non-ASCII byte, a control character in a string, a
   malformed text, nesting deeper than MAX_DEPTH, an int that int() refuses) raises Fallback and the caller uses
   json.loads, which then gives its own result or error. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>

#define MAX_DEPTH 200

static PyObject *Fallback;

#define KT 1024                 /* key table (power of two): plain ASCII keys by their bytes, no str made per key */
typedef struct {
    const unsigned char *p, *end;
    PyObject *memo;           /* key text -> the one str object (json's memo) */
    const unsigned char *kp[KT];
    Py_ssize_t kn[KT];
    PyObject *ko[KT];         /* borrowed from memo */
    Py_UCS4 *ubuf;            /* scratch for escaped strings */
    Py_ssize_t ucap;
} R;

static PyObject *fb(const char *why) {
    if (PyErr_Occurred()) PyErr_Clear();
    PyErr_SetString(Fallback, why);
    return NULL;
}

static inline void ws(R *r) {
    while (r->p < r->end && (*r->p == ' ' || *r->p == '\t' || *r->p == '\n' || *r->p == '\r')) r->p++;
}

static int hex4(const unsigned char *s, Py_UCS4 *out) {
    Py_UCS4 v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else return -1;
    }
    *out = v;
    return 0;
}

static PyObject *string(R *r, int key) {
    const unsigned char *s = ++r->p;              /* after the opening quote */
    const unsigned char *q = s;
    while (q < r->end && *q != '"' && *q != '\\') {
        if (*q < 0x20 || *q >= 0x80) return fb("control or non-ASCII byte in a string");
        q++;
    }
    if (q >= r->end) return fb("unterminated string");
    if (*q == '"') {                               /* no escape: the bytes are the text */
        r->p = q + 1;
        if (key) {
            Py_ssize_t n = q - s;
            unsigned h = 2166136261u;
            for (Py_ssize_t i = 0; i < n; i++) h = (h ^ s[i]) * 16777619u;
            unsigned slot = h & (KT - 1);
            for (int probe = 0; probe < 8; probe++, slot = (slot + 1) & (KT - 1)) {
                if (r->ko[slot] == NULL) break;
                if (r->kn[slot] == n && memcmp(r->kp[slot], s, n) == 0) { Py_INCREF(r->ko[slot]); return r->ko[slot]; }
            }
            PyObject *k = PyUnicode_DecodeASCII((const char *)s, n, NULL);
            if (!k) return NULL;
            PyObject *hit = PyDict_SetDefault(r->memo, k, k);
            Py_DECREF(k);
            if (!hit) return NULL;
            if (r->ko[slot] == NULL) { r->kp[slot] = s; r->kn[slot] = n; r->ko[slot] = hit; }
            Py_INCREF(hit);
            return hit;
        }
        return PyUnicode_DecodeASCII((const char *)s, q - s, NULL);
    }
    /* escapes: code points into ubuf */
    Py_ssize_t n = 0;
    Py_UCS4 maxc = 0x7f;
    const unsigned char *p = s;
    for (;;) {
        if (p >= r->end) return fb("unterminated string");
        unsigned c = *p;
        Py_UCS4 cp;
        if (c == '"') break;
        if (c < 0x20 || c >= 0x80) return fb("control or non-ASCII byte in a string");
        if (c != '\\') { cp = c; p++; }
        else {
            if (p + 1 >= r->end) return fb("bad escape");
            unsigned e = p[1];
            p += 2;
            switch (e) {
            case '"': cp = '"'; break;
            case '\\': cp = '\\'; break;
            case '/': cp = '/'; break;
            case 'b': cp = '\b'; break;
            case 'f': cp = '\f'; break;
            case 'n': cp = '\n'; break;
            case 'r': cp = '\r'; break;
            case 't': cp = '\t'; break;
            case 'u':
                if (p + 4 > r->end || hex4(p, &cp) < 0) return fb("bad \\u escape");
                p += 4;
                if (cp >= 0xd800 && cp <= 0xdbff && p + 6 <= r->end && p[0] == '\\' && p[1] == 'u') {
                    Py_UCS4 lo;
                    if (hex4(p + 2, &lo) == 0 && lo >= 0xdc00 && lo <= 0xdfff) {
                        cp = 0x10000 + (((cp - 0xd800) << 10) | (lo - 0xdc00));
                        p += 6;
                    }
                }
                break;
            default:
                return fb("bad escape");
            }
        }
        if (n >= r->ucap) {
            Py_ssize_t cap = r->ucap ? 2 * r->ucap : 256;
            Py_UCS4 *nb = PyMem_Realloc(r->ubuf, cap * sizeof(Py_UCS4));
            if (!nb) { PyErr_NoMemory(); return NULL; }
            r->ubuf = nb;
            r->ucap = cap;
        }
        r->ubuf[n++] = cp;
        if (cp > maxc) maxc = cp;
    }
    r->p = p + 1;
    PyObject *u = PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, r->ubuf, n);
    if (!u || !key) return u;
    PyObject *hit = PyDict_SetDefault(r->memo, u, u);
    Py_XINCREF(hit);
    Py_DECREF(u);
    return hit;
}

static const double P10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                             1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

static PyObject *number(R *r) {
    const unsigned char *s = r->p, *p = r->p;
    int neg = 0;
    if (p < r->end && *p == '-') { neg = 1; p++; }
    if (p >= r->end) return fb("bad number");
    if (*p == 'I') {                                /* -Infinity */
        if (neg && r->end - p >= 8 && memcmp(p, "Infinity", 8) == 0) { r->p = p + 8; return PyFloat_FromDouble(-Py_HUGE_VAL); }
        return fb("bad number");
    }
    const unsigned char *ip = p;
    if (*p == '0') p++;
    else if (*p >= '1' && *p <= '9') while (p < r->end && *p >= '0' && *p <= '9') p++;
    else return fb("bad number");
    const unsigned char *ie = p, *fs = NULL, *fe = NULL;
    int isfloat = 0;
    long e10 = 0;
    if (p + 1 < r->end && *p == '.' && p[1] >= '0' && p[1] <= '9') {
        isfloat = 1;
        fs = ++p;
        while (p < r->end && *p >= '0' && *p <= '9') p++;
        fe = p;
    }
    if (p < r->end && (*p == 'e' || *p == 'E')) {
        const unsigned char *q = p + 1;
        int eneg = 0;
        if (q < r->end && (*q == '+' || *q == '-')) { eneg = *q == '-'; q++; }
        if (q < r->end && *q >= '0' && *q <= '9') {   /* json: an exponent only with digits, else the number ends */
            isfloat = 1;
            long ev = 0;
            while (q < r->end && *q >= '0' && *q <= '9') { if (ev < 100000) ev = ev * 10 + (*q - '0'); q++; }
            e10 = eneg ? -ev : ev;
            p = q;
        }
    }
    r->p = p;
    if (!isfloat) {
        Py_ssize_t nd = ie - ip;
        if (nd <= 18) {
            long long v = 0;
            for (const unsigned char *d = ip; d < ie; d++) v = v * 10 + (*d - '0');
            return PyLong_FromLongLong(neg ? -v : v);
        }
        PyObject *t = PyUnicode_DecodeASCII((const char *)s, p - s, NULL);
        if (!t) return NULL;
        PyObject *v = PyLong_FromUnicodeObject(t, 10);
        Py_DECREF(t);
        if (!v) return fb("int() refused");
        return v;
    }
    /* digits of the decimal, leading zeros dropped */
    unsigned long long m = 0;
    int nd = 0, nz = 1;
    for (const unsigned char *d = ip; d < ie; d++) {
        if (nz && *d == '0') continue;
        nz = 0;
        if (++nd > 15) break;
        m = m * 10 + (*d - '0');
    }
    if (fs) {
        for (const unsigned char *d = fs; d < fe && nd <= 15; d++) {
            e10--;
            if (nz && *d == '0') continue;
            nz = 0;
            if (++nd > 15) break;
            m = m * 10 + (*d - '0');
        }
    }
    if (nd <= 15 && e10 >= -22 && e10 <= 22) {     /* exact: m and 10^|e10| are doubles; one IEEE op rounds once */
        double v = (double)m;
        v = e10 >= 0 ? v * P10[e10] : v / P10[-e10];
        return PyFloat_FromDouble(neg ? -v : v);
    }
    char tmp[64];
    char *heap = NULL, *b = tmp;
    Py_ssize_t len = p - s;
    if (len >= (Py_ssize_t)sizeof tmp) {
        heap = PyMem_Malloc(len + 1);
        if (!heap) { PyErr_NoMemory(); return NULL; }
        b = heap;
    }
    memcpy(b, s, len);
    b[len] = 0;
    char *endp = NULL;
    double v = PyOS_string_to_double(b, &endp, NULL);
    int ok = !(v == -1.0 && PyErr_Occurred()) && endp == b + len;
    PyMem_Free(heap);
    if (!ok) return fb("float() refused");
    return PyFloat_FromDouble(v);
}

static PyObject *value(R *r, int depth);

static PyObject *object(R *r, int depth) {
    r->p++;
    PyObject *d = PyDict_New();
    if (!d) return NULL;
    ws(r);
    if (r->p < r->end && *r->p == '}') { r->p++; return d; }
    for (;;) {
        ws(r);
        if (r->p >= r->end || *r->p != '"') { Py_DECREF(d); return fb("key expected"); }
        PyObject *k = string(r, 1);
        if (!k) { Py_DECREF(d); return NULL; }
        ws(r);
        if (r->p >= r->end || *r->p != ':') { Py_DECREF(k); Py_DECREF(d); return fb("':' expected"); }
        r->p++;
        ws(r);
        PyObject *v = value(r, depth + 1);
        if (!v) { Py_DECREF(k); Py_DECREF(d); return NULL; }
        int rc = PyDict_SetItem(d, k, v);
        Py_DECREF(k);
        Py_DECREF(v);
        if (rc < 0) { Py_DECREF(d); return NULL; }
        ws(r);
        if (r->p < r->end && *r->p == ',') { r->p++; continue; }
        if (r->p < r->end && *r->p == '}') { r->p++; return d; }
        Py_DECREF(d);
        return fb("',' or '}' expected");
    }
}

static PyObject *array(R *r, int depth) {
    r->p++;
    PyObject *l = PyList_New(0);
    if (!l) return NULL;
    ws(r);
    if (r->p < r->end && *r->p == ']') { r->p++; return l; }
    for (;;) {
        ws(r);
        PyObject *v = value(r, depth + 1);
        if (!v) { Py_DECREF(l); return NULL; }
        int rc = PyList_Append(l, v);
        Py_DECREF(v);
        if (rc < 0) { Py_DECREF(l); return NULL; }
        ws(r);
        if (r->p < r->end && *r->p == ',') { r->p++; continue; }
        if (r->p < r->end && *r->p == ']') { r->p++; return l; }
        Py_DECREF(l);
        return fb("',' or ']' expected");
    }
}

static int lit(R *r, const char *w, Py_ssize_t n) {
    if (r->end - r->p >= n && memcmp(r->p, w, n) == 0) { r->p += n; return 1; }
    return 0;
}

static PyObject *value(R *r, int depth) {
    if (depth > MAX_DEPTH) return fb("too deep");
    if (r->p >= r->end) return fb("value expected");
    switch (*r->p) {
    case '{': return object(r, depth);
    case '[': return array(r, depth);
    case '"': return string(r, 0);
    case 't': if (lit(r, "true", 4)) Py_RETURN_TRUE; break;
    case 'f': if (lit(r, "false", 5)) Py_RETURN_FALSE; break;
    case 'n': if (lit(r, "null", 4)) Py_RETURN_NONE; break;
    case 'N': if (lit(r, "NaN", 3)) return PyFloat_FromDouble(Py_NAN); break;
    case 'I': if (lit(r, "Infinity", 8)) return PyFloat_FromDouble(Py_HUGE_VAL); break;
    default:
        if (*r->p == '-' || (*r->p >= '0' && *r->p <= '9')) return number(r);
    }
    return fb("bad value");
}

static PyObject *py_loads(PyObject *self, PyObject *arg) {
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) < 0) return NULL;
    R r;                                    /* ~24 KB on the stack; ko[] zeroed (the slots' emptiness) */
    r.memo = NULL;
    r.ubuf = NULL;
    r.ucap = 0;
    memset(r.ko, 0, sizeof r.ko);
    r.p = view.buf;
    r.end = r.p + view.len;
    r.memo = PyDict_New();
    PyObject *out = NULL;
    if (r.memo) {
        ws(&r);
        out = value(&r, 0);
        if (out) {
            ws(&r);
            if (r.p != r.end) { Py_DECREF(out); out = fb("extra data"); }
        }
    }
    Py_XDECREF(r.memo);
    PyMem_Free(r.ubuf);
    PyBuffer_Release(&view);
    return out;
}

/* core 0.5.41 (delta replies): clone(x) -> a fresh copy of a decoded JSON value, as _py_clone in core/client.py: new dicts (exact
   dict, same key order) and lists (exact list), the same str / int / float / bool / None objects. Anything else
   (a subclass, a tuple, nesting deeper than MAX_DEPTH) raises Fallback. */
static PyObject *cl(PyObject *x, int depth) {
    if (depth > MAX_DEPTH) return fb("too deep");
    if (PyDict_CheckExact(x)) {
        PyObject *d = PyDict_Copy(x);       /* same order; values replaced in place below (no resize) */
        if (!d) return NULL;
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        while (PyDict_Next(d, &pos, &k, &v)) {
            if (PyDict_CheckExact(v) || PyList_CheckExact(v)) {
                PyObject *c = cl(v, depth + 1);
                if (!c || PyDict_SetItem(d, k, c) < 0) { Py_XDECREF(c); Py_DECREF(d); return NULL; }
                Py_DECREF(c);
            } else if (PyTuple_Check(v) || PyDict_Check(v) || PyList_Check(v)) {
                Py_DECREF(d);
                return fb("not a decoded value");
            }
        }
        return d;
    }
    if (PyList_CheckExact(x)) {
        Py_ssize_t n = PyList_GET_SIZE(x);
        PyObject *l = PyList_New(n);
        if (!l) return NULL;
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *v = PyList_GET_ITEM(x, i), *c;
            if (PyDict_CheckExact(v) || PyList_CheckExact(v)) {
                c = cl(v, depth + 1);
                if (!c) { Py_DECREF(l); return NULL; }
            } else if (PyTuple_Check(v) || PyDict_Check(v) || PyList_Check(v)) {
                Py_DECREF(l);
                return fb("not a decoded value");
            } else {
                Py_INCREF(v);
                c = v;
            }
            PyList_SET_ITEM(l, i, c);
        }
        return l;
    }
    if (PyTuple_Check(x) || PyDict_Check(x) || PyList_Check(x)) return fb("not a decoded value");
    Py_INCREF(x);
    return x;
}

static PyObject *py_clone(PyObject *self, PyObject *arg) {
    return cl(arg, 0);
}

static PyMethodDef methods[] = {
    {"loads", py_loads, METH_O, "loads(data) -> object: json.loads(data) for an ASCII reply text, else Fallback"},
    {"clone", py_clone, METH_O, "clone(x) -> a fresh copy of a decoded JSON value (new dicts and lists), else Fallback"},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_ro_fastdec", NULL, -1, methods};

/* core/native/build.py passes the sha256 of this file: core/natives.py loads only a module built from the source
   next to it (a stale build takes the Python path) */
#ifndef RO_SRC_SHA256
#define RO_SRC_SHA256 ""
#endif
PyMODINIT_FUNC PyInit__ro_fastdec(void) {
    PyObject *m = PyModule_Create(&mod);
    if (!m) return NULL;
    Fallback = PyErr_NewException("_ro_fastdec.Fallback", PyExc_Exception, NULL);
    if (!Fallback || PyModule_AddObject(m, "Fallback", Fallback) < 0) return NULL;
    Py_INCREF(Fallback);
    PyModule_AddIntConstant(m, "ABI", 1);
    PyModule_AddStringConstant(m, "SRC", RO_SRC_SHA256);
    return m;
}
