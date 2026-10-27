"""The canonical JSON form and content digests of every eo-* record: RFC 8785 (JCS), "sha256:<64 hex>".

One implementation, framework/judge/canon.py (the Judge recomputes every digest the other packages write, and its copy
ships with each task's verifier), re-exported here for the Runner, the Task package and the Competition.
"""
from framework.judge.canon import PREFIX, bytes_digest, digest, file_digest, jcs, sha256_hex  # noqa: F401

__all__ = ["PREFIX", "bytes_digest", "digest", "file_digest", "jcs", "sha256_hex"]
