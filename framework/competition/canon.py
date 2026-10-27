"""Canonical JSON (RFC 8785, JCS) and content digests of the records this package writes (fwspec common.schema.yaml,
Digest): a JSON record's digest is sha256 over its canonical form, written "sha256:<64 hex>".

JCS here: object keys sorted (code point order, which equals JCS's UTF-16 order outside the astral planes), no
insignificant whitespace, strings as JSON with non-ASCII kept as UTF-8, integral numbers without a fraction, other
finite numbers in their shortest round-trip form: framework/canon.py, the platform's one implementation (FWINT2 10-20
kept the Judge's). Standard library only.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from framework.canon import PREFIX, digest, jcs  # noqa: E402,F401  the one canonical form (framework/judge/canon.py)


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
