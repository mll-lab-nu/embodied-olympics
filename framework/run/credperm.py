"""Credential files must be private: the runner refuses to start when a file it is about to read a secret from (an
`--env-file`, a `--credential SEAT:VAR=FILE`) can be read by the file's group or by other users. A shared machine
(and a clone made readable for the containers' non-root user) must never expose a token. Only the mode is read,
never the content. A file on a site's submit side (`remote:PATH`) is checked there, not here.

Keep credentials outside the repository, e.g. ~/.config/eo/secrets/<name>.env with mode 600 (docs/QUICKSTART.md).
"""
from __future__ import annotations

import os
import stat
from pathlib import Path


def too_open(path: str | os.PathLike) -> str | None:
    """Why `path` may not hold a secret (one line), or None when it is private (or does not exist: the backend's own
    check names a missing file)."""
    p = Path(os.path.expanduser(str(path)))
    try:
        st = p.stat()
    except OSError:
        return None
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077:
        return (f"credentials file {p} has mode {mode:03o}: its group or other users can read it; make it private "
                f"(chmod 600 {p}) and keep it outside the repository (e.g. ~/.config/eo/secrets/)")
    return None


def check(paths) -> str | None:
    """The first problem among the files a run is about to read secrets from, or None."""
    for x in paths:
        if not x or str(x).startswith("remote:"):
            continue
        why = too_open(x)
        if why:
            return why
    return None


def files_of(env_file=None, credentials=None) -> list[str]:
    """The local files of an --env-file and of --credential rows ({"file": ...}) or specs (SEAT:VAR=FILE[:VAR])."""
    out = [env_file] if env_file else []
    for c in credentials or []:
        if isinstance(c, dict):
            out.append(c.get("file"))
        else:
            fv = str(c).partition("=")[2]
            head, sep, tail = fv.rpartition(":")
            out.append(head if sep and tail.isidentifier() and head else fv)
    return [x for x in out if x]
