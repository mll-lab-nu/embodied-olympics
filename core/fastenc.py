"""core 0.5.41: a reply's bytes in one native pass, the same bytes as the pure-Python path.

    encode(value, hidden=None) -> pieces      == http.encode_reply(seeds.scrub(value, **hidden)) (hidden: a
                                                 hidden-seed match's {"seed", "salt", "world"}), else
                                                 == http.encode_reply(value)
    public_parts(service, value) -> pieces    what the HTTP layer sends: service.public(value), encoded

The native module (core/native/fastenc.c, built as _ro_fastenc by core/native/build.py, loaded by core/natives.py;
installed in the native sim images) walks the reply once: it applies the scrub's rules and writes JSON as
json.dumps(default=float) does (separators ", " / ": ", ensure_ascii, NaN / Infinity, float.__repr__ digits) straight
into one buffer. Whatever it does not reproduce exactly (subclasses of dict / list / tuple, a JsonRaw outside the
places encode_reply splices, very deep nesting, an object whose float() fails) it hands back (_ro_fastenc.Fallback)
and this module takes the Python path for that reply. Without the native module (not built, another platform,
EO_FASTENC=0) every reply takes the Python path: the same bytes, only slower. `NATIVE` says which is in use
(final.json runtime.natives)."""
from __future__ import annotations

from . import seeds as seeds_mod
from . import natives as _natives
from .http import JsonRaw, encode_reply

_native = _natives.load("_ro_fastenc", __package__)   # core/natives.py (EO_FASTENC=0: the Python path)
NATIVE = _native is not None
KEEP = frozenset(seeds_mod.KEEP)
STATS = {"native": 0, "fallback": 0, "python": 0}


def _hidden_args(hidden) -> tuple[tuple, tuple]:
    if not hidden:
        return (), ()
    ints = {int(hidden["seed"])} | ({int(hidden["world"])} if hidden.get("world") is not None else set())
    strs = {str(x) for x in ints} | ({hidden["salt"]} if hidden.get("salt") else set())
    return tuple(ints), tuple(strs)


def py_encode(value, hidden=None) -> list:
    """The reference path (and the fallback)."""
    if hidden:
        value = seeds_mod.scrub(value, hidden["seed"], hidden.get("salt") or "", hidden.get("world"))
    return encode_reply(value)


def encode(value, hidden=None) -> list:
    if _native is not None:
        ints, strs = _hidden_args(hidden)
        try:
            out = _native.encode(value, ints, strs, KEEP, JsonRaw)
            STATS["native"] += 1
            return out
        except _native.Fallback:
            STATS["fallback"] += 1
    else:
        STATS["python"] += 1
    return py_encode(value, hidden)


def public_parts(service, value) -> list:
    """service.public(value) encoded (core/http.py Handler): the native pass when the service's public() is the
    core's own seed scrub (core/service.py Service.public), else public() then the Python encoder."""
    pub = getattr(service, "public", None)
    if pub is None:
        return encode(value)
    from .service import Service
    if getattr(type(service), "public", None) is Service.public:
        return encode(value, getattr(service, "hidden", None) or None)
    return encode(pub(value))
