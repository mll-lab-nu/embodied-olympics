"""Canonical JSON and content digests of the framework's records (fwspec common.schema.yaml Digest).

A JSON record's digest is sha256 over its RFC 8785 (JCS) canonical form (framework/canon.py: the platform's one
implementation); a file's digest is sha256 over its bytes. Both
are written "sha256:<64 hex>". jcs() covers the JSON the records use: objects (keys sorted by code point, which equals
JCS's UTF-16 order outside the astral planes), arrays, strings (JSON escaping, non-ASCII as UTF-8), integers, finite
floats in ECMAScript's shortest form (1.0 -> 1, 1e-07 -> 1e-7), booleans and null. Standard library only.
"""
from __future__ import annotations

import json
from pathlib import Path

from framework.canon import PREFIX, bytes_digest, digest, file_digest, jcs, sha256_hex  # noqa: E402,F401  the one
# canonical form (framework/judge/canon.py)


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
