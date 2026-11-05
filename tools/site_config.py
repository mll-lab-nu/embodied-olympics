"""Settings of one installation that do not belong in the repository: host names, local paths, URLs, ssh users.

The tools read them from a TOML file outside the checkout: $EO_SITE_CONFIG when it is set, else
~/.config/embodied-olympics/site.toml. Every key is optional; a missing file means the generic defaults the tools
document (the local host only, paths under the current user's home). tools/site.example.toml lists the keys with
placeholder values: copy it and edit the copy, never the example.

    from site_config import setting
    hosts = setting("remote", "hosts", [])

Standard library only (tomllib, or tomli on Python 3.10)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

DEFAULT_PATH = Path.home() / ".config" / "embodied-olympics" / "site.toml"


def path() -> Path:
    """The site file in use: $EO_SITE_CONFIG, else ~/.config/embodied-olympics/site.toml (it need not exist)."""
    return Path(os.environ.get("EO_SITE_CONFIG") or DEFAULT_PATH).expanduser()


@lru_cache(maxsize=None)
def _load(p: str) -> dict:
    f = Path(p)
    if not f.is_file():
        return {}
    if tomllib is None:
        raise RuntimeError(f"{f}: reading the site config needs Python >= 3.11 (tomllib) or the tomli package")
    with f.open("rb") as fh:
        return tomllib.load(fh)


def load() -> dict:
    """The whole site config ({} without a file)."""
    return _load(str(path()))


def setting(section: str, key: str, default=None):
    """One value: [section] key of the site config, or default."""
    sec = load().get(section) or {}
    return sec.get(key, default) if isinstance(sec, dict) else default


def expand(p: str) -> str:
    """A configured path with ~ and $VARS expanded."""
    return os.path.expandvars(os.path.expanduser(str(p)))


def ssh_target(host: str) -> str:
    """HOST, or USER@HOST when the site config sets [remote] ssh_user (else your ssh config decides the user)."""
    user = setting("remote", "ssh_user", "") or ""
    return f"{user}@{host}" if user and "@" not in host else host


def short_host(host: str) -> str:
    """A short display name of a host: "local" stays, a domain name keeps its first label."""
    return host if host == "local" else host.split(".")[0]
