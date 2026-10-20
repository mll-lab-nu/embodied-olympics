"""Canonical JSON and content digests of the Task records (fwspec common.schema.yaml Digest, task-release.schema.yaml).

    canonical(x) -> bytes        JSON with sorted keys, no spaces, UTF-8, integral floats written as integers: the RFC
                                 8785 (JCS) approximation the spec's checker uses (check_examples.py jcs)
    digest_json(x)               "sha256:<64 hex>" of canonical(x)
    digest_bytes(b), digest_text(s), digest_file(path)
    tree_files(root, ...)        {relative posix path: sha256 hex} of every file under root
    digest_files(rows)           the digest of such a table: digest_json({"files": rows})
    digest_tree(root, ...)       digest_files(tree_files(root, ...))

Text (instruction.md, RULES.md) is hashed as UTF-8 with LF line ends (CRLF and CR read as LF). Standard library only.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
from pathlib import Path

PREFIX = "sha256:"
SKIP_NAMES = ("__pycache__",)
SKIP_SUFFIXES = (".pyc", ".pyo")


def _norm(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("canonical JSON has no NaN or infinity")
        return int(x) if x.is_integer() else x
    if isinstance(x, int):
        return x
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if not isinstance(k, str):
                raise ValueError(f"canonical JSON keys are strings, not {k!r}")
            out[k] = _norm(v)
        return out
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    raise ValueError(f"not a JSON value: {type(x).__name__}")


def canonical(x) -> bytes:
    """The canonical bytes of a JSON value (sorted keys, no spaces, UTF-8, integral floats as integers)."""
    return json.dumps(_norm(x), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def digest_bytes(b: bytes) -> str:
    return PREFIX + sha256_hex(b)


def digest_json(x) -> str:
    return digest_bytes(canonical(x))


def lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def digest_text(text: str) -> str:
    """A text file's digest: its UTF-8 bytes with LF line ends."""
    return digest_bytes(lf(text).encode("utf-8"))


def digest_file(path) -> str:
    return digest_bytes(Path(path).read_bytes())


def is_digest(s) -> bool:
    return (isinstance(s, str) and s.startswith(PREFIX) and len(s) == len(PREFIX) + 64
            and all(c in "0123456789abcdef" for c in s[len(PREFIX):]))


def _skipped(rel: str, exclude) -> bool:
    parts = rel.split("/")
    if any(p in SKIP_NAMES for p in parts) or rel.endswith(SKIP_SUFFIXES):
        return True
    return any(fnmatch.fnmatchcase(rel, pat) or rel == pat or rel.startswith(pat.rstrip("/") + "/")
               for pat in exclude)


def tree_files(root, exclude=(), prefix: str = "") -> dict:
    """{prefix + relative posix path: sha256 hex} of every regular file under `root` (symlinks are followed as files;
    __pycache__ and .pyc never count); `exclude`: posix paths (a directory stands for everything under it) or globs
    relative to root. A file `root` is one row named by `prefix` or its name."""
    root = Path(root)
    if root.is_file():
        return {prefix or root.name: sha256_hex(root.read_bytes())}
    out = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if _skipped(rel, exclude):
            continue
        out[prefix + rel] = sha256_hex(p.read_bytes())
    return out


def digest_files(rows: dict) -> str:
    """The digest of a file table {path: sha256 hex} (paths sorted by the canonical form)."""
    return digest_json({"files": rows})


def digest_tree(root, exclude=(), prefix: str = "") -> str:
    return digest_files(tree_files(root, exclude, prefix))


__all__ = ["canonical", "digest_json", "digest_bytes", "digest_text", "digest_file", "digest_files", "digest_tree",
           "tree_files", "sha256_hex", "is_digest", "lf", "PREFIX"]
