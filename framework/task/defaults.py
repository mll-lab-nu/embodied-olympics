"""The one configurable point for undecided items and undeclared sport facts: framework/task/defaults.toml.

    get("integrity.abort") -> "at_breach"      a dotted path into the file (KeyError when it is not there)
    load() -> dict                             the whole file (parsed once)
"""
from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

FILE = Path(__file__).resolve().parent / "defaults.toml"


@lru_cache(maxsize=1)
def load() -> dict:
    return tomllib.loads(FILE.read_text())


def get(path: str):
    x = load()
    for part in path.split("."):
        x = x[part]
    return x


__all__ = ["get", "load", "FILE"]
