"""Whose account a model seat plays on: the USER's own, read from a per-user file outside the repository.

The repository names no account. Whoever runs a match says, per vendor, how their seats authenticate, in
~/.config/eo/credentials.toml (or the file $EO_CREDENTIALS names; template: players/credentials.example.toml):

    [google]                       # one table per vendor (VENDORS below)
    mode = "subscription"          # subscription | api_key
    login_dir = "~/.antigravity-eo" # subscription: the dedicated HOME the vendor's own login wrote (tools/eo_login.py)
    [moonshot]
    mode = "api_key"
    env = "MOONSHOT_API_KEY"       # api_key (and env-token subscriptions): the variable NAME holding the secret in the
                                   # runner's environment (.env); never the value

Two ways a seat gets its credential, one interface (`plan(vendor)`):
  * at the proxy (api_key, and the subscriptions whose token the proxy can carry: Claude, ChatGPT): the secret is an
    environment variable of the runner, given to that seat's metering proxy only; the seat holds a placeholder;
  * in the seat (a subscription whose login is a file the vendor's CLI must read itself: Antigravity, Kimi Code):
    the adapter copies the login files from `login_dir` into the seat (mode 600) at setup; the seat's only egress is
    its proxy, which forwards that vendor's model paths only (route option auth=seat) and tunnels nothing but the
    vendor's auth hosts; the files are in the adapter's snapshot_exclude (players/adapters.toml), so no snapshot,
    carry, transcript or log ever holds them.
    On an apptainer site whose nodes do not see `login_dir` at the same path (a remote site reached over ssh), the
    vendor's table may add `remote_login_dir = "/absolute/path/on/the/site"`: a copy of the login folder the operator
    placed on the site beforehand (directory mode 700, files 600). The apptainer backend binds that folder instead of
    login_dir and checks it on the site (the submit side before the start, the node before any seat starts); with
    remote_login_dir alone, nothing is checked on this machine and only the apptainer backend can play the vendor.
Without a file (CI, a fresh clone) every vendor is `api_key` with its default variable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:          # python 3.10 run hosts: no per-user file (api_key defaults)
    tomllib = None

# vendor -> its harness, its proxy routes per mode, the default secret variable, and (subscription in the seat) the
# login: the vendor's own command (run with HOME=<login_dir>), the files it writes there (relative to that HOME) and
# where the seat's harness reads them (relative to the seat user's HOME).
VENDORS = {
    "anthropic": {"harness": "claude-code", "api_key": {"route": "anthropic", "env": ["CLAUDE_CODE_OAUTH_TOKEN"]},
                  "subscription": {"route": "anthropic", "env": ["CLAUDE_CODE_OAUTH_TOKEN"], "at": "proxy",
                                   "login": "claude setup-token   # prints a token: store it under the env name"}},
    "openai": {"harness": "codex", "api_key": {"route": "openrouter", "env": ["OPENROUTER_API_KEY"]},
               "subscription": {"route": "chatgpt", "env": ["CODEX_ACCESS_TOKEN", "CODEX_ACCOUNT_ID"], "at": "proxy",
                                "login": "codex login   # then store the access token and account id under the env names"}},
    "google": {"harness": "antigravity", "api_key": {"route": "gemini", "env": ["GEMINI_API_KEY"]},
               "subscription": {"route": "cloudcode", "at": "seat",
                                "login": "env -u DBUS_SESSION_BUS_ADDRESS agy   # sign in, then /quit",
                                "files": [".gemini/antigravity-cli/antigravity-oauth-token",
                                          ".gemini/antigravity-cli/cache/default_project_id.txt",
                                          ".gemini/antigravity-cli/cache/onboarding.json",
                                          ".gemini/config/projects/default-cli-project.json"],
                                "required": [".gemini/antigravity-cli/antigravity-oauth-token"]}},
    "moonshot": {"harness": "kimi-code", "api_key": {"route": "moonshot", "env": ["MOONSHOT_API_KEY"]},
                 "subscription": {"route": "kimi_code", "at": "seat", "login": "kimi login   # device code",
                                  "files": [".kimi-code/credentials"], "required": [".kimi-code/credentials"]}},
    "deepseek": {"harness": "deepseek-harness", "api_key": {"route": "deepseek", "env": ["DEEPSEEK_API_KEY"]}},
}
MODES = ("api_key", "subscription")


@dataclass
class Plan:
    vendor: str
    mode: str
    route: str
    env: list[str] = field(default_factory=list)        # secret variable NAMES the seat's proxy gets
    at: str = "proxy"                                    # proxy | seat
    login_dir: str | None = None                         # seat: the host directory holding the login files
    files: list[str] = field(default_factory=list)       # seat: login files relative to login_dir / the seat HOME
    required: list[str] = field(default_factory=list)    # seat: the login files that must exist
    remote_login_dir: str | None = None                  # seat: the operator's copy of the login folder on an
    #                                                      apptainer site (submit side and nodes), bound there instead


def user_file() -> Path:
    return Path(os.environ.get("EO_CREDENTIALS") or Path.home() / ".config" / "eo" / "credentials.toml").expanduser()


def user_config(path: Path | None = None) -> dict:
    path = path or user_file()
    if tomllib is None or not path.is_file():
        return {}
    return tomllib.loads(path.read_text())


def plan(vendor: str, config: dict | None = None) -> Plan:
    """How seats of `vendor` authenticate for this user (no secret is read here: names and paths only)."""
    if vendor not in VENDORS:
        raise KeyError(f"unknown vendor {vendor!r}: one of {', '.join(VENDORS)}")
    v = VENDORS[vendor]
    mine = (user_config() if config is None else config).get(vendor, {})
    mode = mine.get("mode", "api_key")
    if mode not in MODES:
        raise ValueError(f"{vendor}: mode must be one of {MODES}, got {mode!r}")
    if mode not in v:
        raise ValueError(f"{vendor}: no {mode} mode for {v['harness']} (supported: "
                         f"{', '.join(m for m in MODES if m in v)})")
    spec = v[mode]
    env = [mine["env"]] if isinstance(mine.get("env"), str) else list(mine.get("env") or spec.get("env", []))
    p = Plan(vendor=vendor, mode=mode, route=spec["route"], env=env, at=spec.get("at", "proxy"))
    if p.at == "seat":
        remote = mine.get("remote_login_dir")
        if remote is not None and not (isinstance(remote, str) and remote.startswith("/")):
            raise ValueError(f"{vendor}: remote_login_dir must be an absolute path on the apptainer site, got "
                             f"{remote!r}")
        p.files = list(spec.get("files", []))
        p.required = list(spec.get("required", []))
        if remote:
            p.remote_login_dir = remote.rstrip("/") or "/"
            if not mine.get("login_dir"):    # pre-placed on the site only: checked there (apptainer backend)
                return p
        if not mine.get("login_dir"):
            raise ValueError(f"{vendor}: subscription in the seat needs login_dir (run tools/eo_login.py {vendor})")
        p.login_dir = str(Path(mine["login_dir"]).expanduser())
        missing = [f for f in spec.get("required", []) if not (Path(p.login_dir) / f).exists()]
        if missing:
            raise ValueError(f"{vendor}: {p.login_dir} has no {missing} (log in first: tools/eo_login.py {vendor})")
        why = login_problem(p)
        if why:
            raise ValueError(f"{vendor}: subscription login refused: {why}")
    return p


def _credperm():
    """framework/run/credperm.py (standard library only), also where the repository root is not on sys.path."""
    try:
        from framework.run import credperm  # noqa: PLC0415
        return credperm
    except ImportError:
        import importlib.util  # noqa: PLC0415
        spec = importlib.util.spec_from_file_location(
            "_eo_credperm", Path(__file__).resolve().parents[1] / "framework" / "run" / "credperm.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m


def login_problem(p: Plan) -> str | None:
    """Why the login files of a subscription in the seat may not be uploaded, or None: the rule of every credential
    file (framework/run/credperm.py): the login directory outside the repository, each login file there readable by
    its owner only (tools/eo_login.py logs in under umask 077). Only modes and paths are read, never the content."""
    cp = _credperm()
    if os.environ.get("EO_ALLOW_OPEN_SECRETS") == "1":
        return None
    if cp.inside_repo(p.login_dir):
        return (f"login_dir {p.login_dir} is inside the repository: log in again into a directory outside it "
                f"(tools/eo_login.py {p.vendor})")
    import stat  # noqa: PLC0415
    paths = []
    for rel in p.files:
        f = Path(p.login_dir) / rel
        paths += sorted(x for x in f.rglob("*") if x.is_file()) if f.is_dir() else [f]
    inside = [x for x in paths if x.exists() and cp.inside_repo(x)]      # a link into the repository
    if inside:
        return (f"login file {inside[0]} lies inside the repository: log in again into a directory outside it "
                f"(tools/eo_login.py {p.vendor})")
    open_ = []
    for x in paths:
        try:
            mode = stat.S_IMODE(x.stat().st_mode)
        except OSError:
            continue
        if mode & 0o077:
            open_.append((x, mode))
    if open_:
        x, mode = open_[0]
        return (f"{len(open_)} login file(s) in {p.login_dir} can be read by their group or other users (e.g. "
                f"{x.relative_to(p.login_dir) if x.is_relative_to(p.login_dir) else x}, mode {mode:03o}): "
                f"chmod -R go-rwx {p.login_dir}")
    return None


def route_spec(p: Plan, effort: str | None = None, side: list[str] | None = None) -> str:
    """THINK_OPENAI_ROUTE_<seat> for the seat's proxy: route plus options (effort cap, auxiliary models, seat auth)."""
    opts = [p.route] + ([f"effort={effort}"] if effort else []) + (["side=" + "|".join(side)] if side else [])
    if p.at == "seat":
        opts.append("auth=seat")
    return ";".join(opts)


def seat_kwargs(p: Plan, remote: bool = False) -> dict:
    """The adapter's seat kwargs for this plan (the adapter reads only these). `remote`: for the apptainer backend,
    whose seat driver reads the login on the site (remote_login_dir when the user set one, else login_dir)."""
    out = {"auth_mode": p.mode}
    if p.at == "seat":
        login = p.remote_login_dir if remote and p.remote_login_dir else p.login_dir
        if not login:
            raise ValueError(f"{p.vendor}: only remote_login_dir is set, which only the apptainer backend uses; this "
                             f"backend reads the login on this machine: set login_dir too (tools/eo_login.py {p.vendor})")
        out.update(login_dir=login, login_files=",".join(p.files))
    return out
