"""Canonical JSON (RFC 8785, JCS) and content digests of the records this package writes (fwspec common.schema.yaml,
Digest): a JSON record's digest is sha256 over its canonical form, written "sha256:<64 hex>".

JCS here: object keys sorted (code point order, which equals JCS's UTF-16 order outside the astral planes), no
insignificant whitespace, strings as JSON with non-ASCII kept as UTF-8, integral numbers without a fraction, other
finite numbers in their shortest round-trip form. framework/run/canon.py and framework/judge/canon.py implement the
same rule; the integration keeps one of them. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

PREFIX = "sha256:"


def _number(x) -> str:
    if isinstance(x, int):
        return str(x)
    if not math.isfinite(x):
        raise ValueError(f"no canonical form for {x!r}")
    if x == 0:
        return "0"
    if x.is_integer() and abs(x) < 1e21:
        return str(int(x))
    r = repr(x)
    if "e" in r:
        mant, exp = r.split("e")
        e = int(exp)
        return f"{mant}e{'+' if e > 0 else '-'}{abs(e)}"
    return r


def _encode(o) -> str:
    if o is None:
        return "null"
    if o is True:
        return "true"
    if o is False:
        return "false"
    if isinstance(o, (int, float)):
        return _number(o)
    if isinstance(o, str):
        return json.dumps(o, ensure_ascii=False)
    if isinstance(o, (list, tuple)):
        return "[" + ",".join(_encode(x) for x in o) + "]"
    if isinstance(o, dict):
        for k in o:
            if not isinstance(k, str):
                raise TypeError(f"canonical JSON keys are strings, got {k!r}")
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + _encode(o[k]) for k in sorted(o)) + "}"
    raise TypeError(f"no canonical JSON form for {type(o).__name__}")


def jcs(obj) -> bytes:
    """The canonical form of a JSON value, as UTF-8 bytes."""
    return _encode(obj).encode("utf-8")


def digest(obj) -> str:
    """sha256:<64 hex> of a JSON value's canonical form."""
    return PREFIX + hashlib.sha256(jcs(obj)).hexdigest()


def without(record: dict, *keys: str) -> dict:
    """The record without the given top-level keys (a record's own digest field never enters its digest)."""
    return {k: v for k, v in record.items() if k not in keys}


def utc_now() -> str:
    """Now as a common.schema.yaml Timestamp (UTC, seconds)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def epoch_of(ts: str | None) -> float | None:
    if not ts:
        return None
    s = ts.rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def write_json(path: Path | str, obj, indent: int | None = 1) -> None:
    """Atomic write (tmp file + rename) of a JSON file with sorted keys and a trailing newline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path | str, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
