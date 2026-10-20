"""Canonical JSON and content digests of the framework's records (fwspec common.schema.yaml Digest).

A JSON record's digest is sha256 over its RFC 8785 (JCS) canonical form; a file's digest is sha256 over its bytes. Both
are written "sha256:<64 hex>". jcs() covers the JSON the records use: objects (keys sorted by code point, which equals
JCS's UTF-16 order outside the astral planes), arrays, strings (JSON escaping, non-ASCII as UTF-8), integers, finite
floats in ECMAScript's shortest form (1.0 -> 1, 1e-07 -> 1e-7), booleans and null. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

PREFIX = "sha256:"


def _num(x: float) -> str:
    if not math.isfinite(x):
        raise ValueError(f"JCS has no form for {x!r}")
    if x == 0:
        return "0"
    if x.is_integer() and abs(x) < 1e21:
        return str(int(x))
    r = repr(x)                                   # shortest round-trip digits, like ECMAScript's Number.toString
    if "e" in r:
        mant, exp = r.split("e")
        e = int(exp)
        return f"{mant}e{'+' if e > 0 else '-'}{abs(e)}"
    return r


def _enc(o) -> str:
    if o is None:
        return "null"
    if o is True:
        return "true"
    if o is False:
        return "false"
    if isinstance(o, int):
        return str(o)
    if isinstance(o, float):
        return _num(o)
    if isinstance(o, str):
        return json.dumps(o, ensure_ascii=False)
    if isinstance(o, (list, tuple)):
        return "[" + ",".join(_enc(x) for x in o) + "]"
    if isinstance(o, dict):
        for k in o:
            if not isinstance(k, str):
                raise TypeError(f"JCS object keys must be strings, got {k!r}")
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + _enc(o[k]) for k in sorted(o)) + "}"
    raise TypeError(f"no JCS form for {type(o).__name__}")


def jcs(obj) -> bytes:
    """The RFC 8785 canonical form of a JSON value, as UTF-8 bytes."""
    return _enc(obj).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(obj) -> str:
    """sha256:<hex> of a JSON value's canonical form."""
    return PREFIX + sha256_hex(jcs(obj))


def bytes_digest(data: bytes) -> str:
    return PREFIX + sha256_hex(data)


def file_digest(path: Path | str) -> str:
    """sha256:<hex> of a file's bytes (streamed)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return PREFIX + h.hexdigest()


def tree_digest(root: Path | str, ignore=("__pycache__",)) -> str:
    """sha256:<hex> over a directory's files: (relative path, file digest) in path order; directories named in
    `ignore` are skipped. Symlinks are recorded by their target text."""
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("*")):
        if any(part in ignore for part in p.relative_to(root).parts):
            continue
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            rows.append([rel, "link:" + str(p.readlink())])
        elif p.is_file():
            rows.append([rel, file_digest(p)])
    return digest(rows)


def without(record: dict, *keys: str) -> dict:
    """The record without the given top-level keys (a record's own digest field is never part of its digest)."""
    return {k: v for k, v in record.items() if k not in keys}


def write_json(path: Path | str, obj, indent: int | None = 1) -> None:
    """Atomic write of a JSON file (tmp + rename), sorted keys, trailing newline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_json(path: Path | str, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default
