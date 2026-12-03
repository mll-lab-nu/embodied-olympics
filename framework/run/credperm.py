"""Credential files must be private and outside the repository: the runner refuses to start when a file it is about
to read a secret from (an `--env-file`, a `--credential SEAT:VAR=FILE`, `eo comp run --credentials`) can be read by the
file's group or by other users, or lies inside the repository tree (a clone may be made readable for the containers,
and a file inside it can be committed by mistake). Only the mode and the path are read, never the content. A file on
a site's submit side (`remote:PATH`) is checked where it is read: the apptainer backend's pre-start row asks its mode
on the submit side (framework/backends/apptainer.py remote_secret_mode; remote_secret_place refuses one inside the
repository, when the submit side is this machine, or inside the site's work directory) and the node's reader skips an
open one, or one whose mode cannot be read (apptainer_node/jobctl.py node_credentials); the same rule, group and other
bits refused. EO_ALLOW_OPEN_SECRETS=1 turns the check off (test
fixtures only; docs/ENV.md).

Keep credentials in ~/.config/eo/ (the directory mode 700, each file 600): docs/QUICKSTART.md, section 0.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def check_secret_file(path: str | os.PathLike, repo: Path = REPO) -> str | None:
    """Why `path` may not hold a secret (one line), or None when it is private and outside the repository (or does
    not exist: the backend's own check names a missing file)."""
    p = Path(os.path.expanduser(str(path)))
    try:
        st = p.stat()
        real = p.resolve()
    except OSError:
        return None
    try:
        real.relative_to(Path(repo).resolve())
        inside = True
    except ValueError:
        inside = False
    if inside:
        return inside_message(p)
    if stat.S_ISDIR(st.st_mode):
        return (f"credentials file {p} is a directory: give the file that holds the variables (KEY=value lines, "
                "e.g. ~/.config/eo/claude.env, mode 600)")
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077:
        return (f"credentials file {p} has mode {mode:03o}: its group or other users can read it; chmod 600 {p} "
                "(and keep it in ~/.config/eo/, mode 700)")
    return None


def inside_message(p) -> str:
    """The one line for a credentials file inside the repository (a local file, or a `remote:` one on a submit side
    that is this machine)."""
    return (f"credentials file {p} is inside the repository: move it to ~/.config/eo/ (mode 600), where a commit "
            "or a permission change of the clone cannot expose it")


def inside_repo(path, repo: Path = REPO) -> bool:
    """Whether PATH (already resolved, or resolved here) lies in the repository tree."""
    try:
        Path(os.path.realpath(os.path.expanduser(str(path)))).relative_to(Path(repo).resolve())
        return True
    except ValueError:
        return False


too_open = check_secret_file


def check(paths) -> str | None:
    """The first problem among the files a run is about to read secrets from, or None."""
    if os.environ.get("EO_ALLOW_OPEN_SECRETS") == "1":
        return None
    for x in paths:
        if not x or str(x).startswith("remote:"):
            continue
        why = check_secret_file(x)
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
