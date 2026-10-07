"""Third-party model files of the presentation scenes, fetched at build time (never committed): every file is pinned
to one upstream commit and checked against its sha256 in the manifest (menagerie.json, next to this file). The files
are untrusted data: they are only read (MJCF parsed, meshes loaded by MuJoCo), never executed. Their licences are
kept next to the manifest (LICENSE.<model>) and credited in NOTICE.

    python3 -m renderers.presentation.assets fetch [MODEL ...]     download the missing files (all models by default)
    python3 -m renderers.presentation.assets verify [MODEL ...]    check what is in the cache
    python3 -m renderers.presentation.assets where                 print the cache directory

The cache: $RO_ASSET_CACHE, else <repo>/.cache/assets (git-ignored); files at <cache>/<source>/<commit>/<path>.
Standard library only (python >= 3.8), so the fetch runs on any host; the renderers read the cache inside the image.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFESTS = ("menagerie.json",)
_verified: set = set()


class _Unavailable(RuntimeError):
    pass


def _err(msg):
    try:
        from . import PresentationUnavailable
    except ImportError:                       # pragma: no cover - run as a script on a host without numpy
        return _Unavailable(msg)
    return PresentationUnavailable(msg)


def manifests() -> list:
    return [json.loads((HERE / m).read_text()) for m in MANIFESTS]


def _find(name: str):
    for man in manifests():
        if name in man["models"]:
            return man, man["models"][name]
    raise KeyError(f"no presentation model {name!r} in {', '.join(MANIFESTS)}")


def cache_root() -> Path:
    env = os.environ.get("RO_ASSET_CACHE")
    return Path(env) if env else HERE.parents[1] / ".cache" / "assets"


def _base(man) -> Path:
    return cache_root() / man["name"] / man["commit"]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def missing(name: str) -> list:
    """The files of model `name` that are absent from the cache or do not match their checksum."""
    man, mod = _find(name)
    base = _base(man)
    return [p for p, sha in mod["files"].items() if not (base / p).is_file() or _sha(base / p) != sha]


def model_xml(name: str) -> Path:
    """The model's MJCF file in the cache, all its files verified (once per process)."""
    man, mod = _find(name)
    if name not in _verified:
        bad = missing(name)
        if bad:
            raise _err(f"presentation model {name}: {len(bad)} of {len(mod['files'])} files missing or not matching "
                       f"their sha256 in {cache_root()} (run: python3 -m renderers.presentation.assets fetch {name})")
        _verified.add(name)
    return _base(man) / mod["xml"]


def credit(name: str) -> str:
    man, mod = _find(name)
    return (f"{mod['title']}: {man['title']} ({man['source']}, commit {man['commit'][:12]}, {mod['path']}), "
            f"{mod['copyright']}, {mod['license']} (renderers/presentation/{mod['license_file']})")


def fetch(name: str, log=print) -> int:
    man, mod = _find(name)
    base = _base(man)
    n = 0
    for p, sha in sorted(mod["files"].items()):
        dst = base / p
        if dst.is_file() and _sha(dst) == sha:
            continue
        url = man["url"].format(commit=man["commit"], path=p)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        got = _sha(tmp)
        if got != sha:
            tmp.unlink()
            raise _err(f"{url}: sha256 {got} != {sha} (manifest); nothing kept")
        tmp.replace(dst)
        n += 1
    log(f"{name}: {len(mod['files'])} files in {base} ({n} downloaded)")
    return n


def main(argv) -> int:
    cmd, names = (argv[0] if argv else "verify"), argv[1:]
    if cmd == "where":
        print(cache_root())
        return 0
    names = names or [n for man in manifests() for n in man["models"]]
    rc = 0
    for n in names:
        if cmd == "fetch":
            fetch(n)
        elif cmd == "verify":
            bad = missing(n)
            print(f"{n}: " + ("ok" if not bad else f"{len(bad)} files missing or changed"))
            rc |= bool(bad)
        else:
            print(__doc__)
            return 2
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
