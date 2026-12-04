"""The site of an apptainer backend: where and how its matches run (framework/backends/apptainer.py).

Nothing about a particular cluster lives in the repository: an operator describes their site in a TOML file
(`eo run --backend apptainer --site FILE`, or $EO_APPTAINER_SITE) - the documented template is
framework/backends/apptainer_site.example.toml. This module reads it and gives the backend three things:

  Site        the settings, with their defaults (scheduler, the submit host, the work directory, the node-local
              scratch, the apptainer binary and its setup lines, the Slurm account / partition / limits, the egress
              allowlists per model route, ...)
  Transport   commands and files on the submit side: this machine, or `ssh <dest>` (BatchMode: it never prompts;
              an ssh master connection the operator opened is reused) - run, read, write (0600), put / get (rsync)
  Scheduler   how a job starts, is watched and is cancelled: `slurm` (sbatch / squeue / scancel on the submit
              host) or `local` (the job controller as a detached process of this machine)

Standard library only.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

try:
    import tomllib
except ImportError:  # python 3.10
    import tomli as tomllib  # type: ignore

DEFAULT_ALLOW = {"anthropic": ["api.anthropic.com:443"], "chatgpt": ["chatgpt.com:443"],
                 "openrouter": ["openrouter.ai:443"], "azure": [], "azure_sol": [],
                 # the self-hosted models' routes (players/metering/think_proxy.py VENDOR_ROUTES): plain HTTP,
                 # tunnelled; the endpoints are the operator's: $EO_SELFHOST_ROUTES (selfhost_routes) or the site
                 # file's [egress.allow]
                 "selfhost_glm": [], "selfhost_deepseek": []}
SELFHOST_ENV = "EO_SELFHOST_ROUTES"
PROXY_SOURCE = Path(__file__).resolve().parents[2] / "players" / "metering" / "think_proxy.py"
_VENDOR_ALLOW: dict[str, list[str]] = {}


def vendor_allow(source: Path = PROXY_SOURCE) -> dict[str, list[str]]:
    """The egress allowlists of the metering proxy's native-harness vendor routes (VENDOR_ROUTES in
    players/metering/think_proxy.py, the one table): each route's upstream host:port and, for a subscription route, the
    auth hosts its harness's OAuth refresh tunnels to (`tunnel_hosts`). Read from the proxy's source, never imported
    (the proxy reads its seat's environment at import). A route without a fixed upstream (self-hosted: the operator's,
    selfhost_routes) is left out. {} when the source is missing or holds no such table."""
    if source == PROXY_SOURCE and _VENDOR_ALLOW:
        return dict(_VENDOR_ALLOW)
    import ast  # noqa: PLC0415
    try:
        tree = ast.parse(Path(source).read_text())
    except (OSError, SyntaxError):
        return {}
    table = next((n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)
                  and any(isinstance(t, ast.Name) and t.id == "VENDOR_ROUTES" for t in n.targets)), None)
    out: dict[str, list[str]] = {}
    for k, v in zip(getattr(table, "keys", []), getattr(table, "values", [])):
        if not (isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, ast.Dict)):
            continue
        fields = {f.value: x for f, x in zip(v.keys, v.values) if isinstance(f, ast.Constant)}
        up = fields.get("upstream")
        if not (isinstance(up, ast.Constant) and isinstance(up.value, str) and up.value):
            continue
        tunnels = fields.get("tunnel_hosts")
        extra = [e.value for e in getattr(tunnels, "elts", [])
                 if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        out[k.value] = [host_port(up.value), *extra]
    if source == PROXY_SOURCE:
        _VENDOR_ALLOW.update(out)
    return out


def selfhost_routes(env: str | None = None) -> dict[str, str]:
    """The self-hosted model routes the operator configured: $EO_SELFHOST_ROUTES, comma-separated ROUTE=URL pairs,
    e.g. "selfhost_glm=http://203.0.113.10:8080,selfhost_deepseek=http://203.0.113.10:8082" ({} when unset). The
    model proxy (players/metering/think_proxy.py) reads the same variable for its upstreams."""
    raw = os.environ.get(SELFHOST_ENV, "") if env is None else env
    out = {}
    for part in raw.split(","):
        if part.strip():
            route, sep, url = part.partition("=")
            if not sep or not route.strip() or not url.strip():
                raise ValueError(f"${SELFHOST_ENV}: {part.strip()!r} is not ROUTE=URL")
            out[route.strip()] = url.strip()
    return out


def host_port(url: str) -> str:
    """host:port of an upstream URL (the default port of its scheme when it names none)."""
    p = urlsplit(url if "://" in url else "http://" + url)
    return f"{p.hostname}:{p.port or (443 if p.scheme == 'https' else 80)}"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3"]



RSYNC_TRIES = 6
RSYNC_WAIT_S = 10.0
RSYNC_LINK_CODES = (12, 30, 35, 255)    # protocol stream broken, timeouts, the ssh transport gone


def rsync_link_dropped(code: int, stderr: str) -> bool:
    """An rsync that failed because the link went away, before or in the middle of the transfer (retried: a carry-out
    or snapshot store lost to one dropped connection loses a Persistent line's state). Exit 255 counts only with an
    ssh connection error or a closed connection; a missing file or a full disk is never retried."""
    if code not in RSYNC_LINK_CODES:
        return False
    if code == 255:
        return _ssh_connect_error(stderr) or "connection unexpectedly closed" in stderr or "Broken pipe" in stderr
    return True

class SiteError(RuntimeError):
    pass


class LinkError(SiteError):
    """The submit side could not be reached (ssh could not connect, or a command over ssh timed out): a fault of the
    connection, which says nothing about the command or about the match on the node."""


@dataclass
class Site:
    name: str = "local"
    scheduler: str = "local"                   # slurm | local
    ssh: str = ""                              # ssh destination of the submit side ("" = this machine)
    workdir: str = ""                          # on the submit side, shared with the nodes: runs/, images/
    node_tmp: str = "/tmp"                     # node-local scratch ($VARS expanded on the node)
    python: str = "python3"                    # Python >= 3.6 on the nodes (the job controller)
    apptainer: str = "apptainer"
    setup: list = field(default_factory=list)  # shell lines before apptainer / python / sbatch
    keep_remote: bool = False
    build_tmp: str = ""                        # APPTAINER_TMPDIR / CACHEDIR for SIF builds (default workdir/tmp)
    images: str = ""                           # the SIF store (default workdir/images)
    build: str = "remote"                      # where SIFs are built: remote (the submit side's apptainer) | local
    #                                            (this machine's) | job (a short scheduler job on a node)
    verify: str = "submit"                     # where a SIF's sha256 is checked: submit (the submit side, once per
    #                                            run) | job (the match's job on its node, before any container starts)
    ssh_multiplex: bool = False                # one shared ssh connection of our own (ControlMaster): for a host
    #                                            whose sshd refuses many quick connections; leave it off when your
    #                                            ssh config already multiplexes the host (an existing master is reused)
    local_apptainer: str = ""                  # build = local: this machine's apptainer (default: `apptainer`)
    local_cache: str = ""                      # build = local: where built SIFs are kept here, by docker image ID
    slurm: dict = field(default_factory=dict)
    local: dict = field(default_factory=dict)
    egress: dict = field(default_factory=dict)
    gpu: dict = field(default_factory=dict)    # [gpu]: per_node, model, gres, min_driver, isolation
    path: str | None = None

    # ---------------------------------------------------------------- reading
    @classmethod
    def load(cls, path: str | None = None, scheduler: str | None = None) -> "Site":
        """The site file (path, else $EO_APPTAINER_SITE); without one: this machine, local scheduler, work directory
        $EO_APPTAINER_WORKDIR or ~/.cache/eo-apptainer. `scheduler` (eo run --scheduler) overrides the file's."""
        path = path or os.environ.get("EO_APPTAINER_SITE") or None
        raw: dict = {}
        if path:
            p = Path(path).expanduser()
            if not p.is_file():
                raise SiteError(f"site file {p} not found")
            raw = tomllib.loads(p.read_text())
        s = dict(raw.get("site") or {})
        site = cls(name=str(s.get("name") or ("local" if not path else Path(path).stem)),
                   scheduler=str(scheduler or s.get("scheduler") or "local"),
                   ssh=str(s.get("ssh") or ""),
                   workdir=str(s.get("workdir") or os.environ.get("EO_APPTAINER_WORKDIR") or ""),
                   node_tmp=str(s.get("node_tmp") or "/tmp"), python=str(s.get("python") or "python3"),
                   apptainer=str(s.get("apptainer") or os.environ.get("EO_APPTAINER") or "apptainer"),
                   setup=[str(x) for x in s.get("setup") or []], keep_remote=bool(s.get("keep_remote")),
                   build_tmp=str(s.get("build_tmp") or ""), images=str(s.get("images") or ""),
                   build=str(s.get("build") or "remote"), verify=str(s.get("verify") or "submit"),
                   ssh_multiplex=bool(s.get("ssh_multiplex")),
                   local_apptainer=str(s.get("local_apptainer") or os.environ.get("EO_LOCAL_APPTAINER") or ""),
                   local_cache=str(s.get("local_cache") or ""),
                   slurm=dict(raw.get("slurm") or {}), local=dict(raw.get("local") or {}),
                   egress=dict(raw.get("egress") or {}), gpu=dict(raw.get("gpu") or {}),
                   path=str(path) if path else None)
        if site.scheduler not in ("slurm", "local"):
            raise SiteError(f"scheduler {site.scheduler!r}: slurm or local")
        if site.build not in ("remote", "local", "job"):
            raise SiteError(f"build {site.build!r}: remote, local or job")
        if site.verify not in ("submit", "job"):
            raise SiteError(f"verify {site.verify!r}: submit or job")
        if site.scheduler == "slurm" and not site.workdir:
            raise SiteError("a slurm site needs [site] workdir (a directory the submit host and the nodes share)")
        if not site.workdir:
            site.workdir = str(Path.home() / ".cache" / "eo-apptainer")
        return site

    def describe(self) -> dict:
        """What the Run records of the site (no account name: the scheduler and its shape only)."""
        return {"name": self.name, "scheduler": self.scheduler, "remote": bool(self.ssh),
                "partition": self.slurm.get("partition") or None, "cgroup": self.cgroup(),
                "file": Path(self.path).name if self.path else None}

    # ---------------------------------------------------------------- derived settings
    def cgroup(self) -> bool:
        """Whether each job step gets its own cgroup (cpuset + memory). Slurm: [slurm] cgroup (false when the
        cluster's TaskPlugin lacks task/cgroup: CPUs pinned by affinity only, memory not enforced per step);
        local: [local] limits = systemd (memory, pids; CPUs by taskset)."""
        if self.scheduler == "slurm":
            return bool(self.slurm.get("cgroup", True))
        return self.local_limits() == "systemd"

    def gres(self, n: int) -> str:
        """The scheduler's request for n GPUs ([gpu] gres, "{n}" replaced; default "gpu:{n}", e.g. a typed
        "gpu:a100:{n}" on a cluster with several GPU models in one partition)."""
        return str(self.gpu.get("gres") or "gpu:{n}").replace("{n}", str(int(n)))

    def gpus_per_node(self) -> int:
        return int(self.gpu.get("per_node") or 0)

    def min_driver(self) -> int:
        """The NVIDIA driver's lowest major version the seat images' CUDA stacks need ([gpu] min_driver; 580: the
        training kit's PyTorch is a CUDA 13 build, docs/gpu_training_kit.md)."""
        return int(self.gpu.get("min_driver") or 580)

    def gpu_isolation(self) -> str:
        """How a GPU container gets its GPU ([gpu] isolation):
          nvccli  apptainer --nvccli with NVIDIA_VISIBLE_DEVICES = the step's GPU(s) / MIG instance(s):
                  nvidia-container-cli puts only those devices' nodes (and, for MIG, only their capability nodes and
                  /proc entries) into the container, so a seat cannot reach another seat's GPU or MIG instance
                  whatever it sets CUDA_VISIBLE_DEVICES to. Needs nvidia-container-cli on the node.
          nv      apptainer --nv: every GPU device node of the node (all GPUs, all MIG capabilities) is in the
                  container and only CUDA_VISIBLE_DEVICES points at the step's. Safe only where the scheduler's
                  device cgroup hides the other GPUs (Slurm ConstrainDevices with whole GPUs).
        Default: nvccli on a local scheduler, nv under Slurm. Either way every GPU seat's probe counts the devices it
        can really use and the Run fails when that is more than it was given (ApptainerBackend._gpu_check)."""
        v = str(self.gpu.get("isolation") or ("nv" if self.scheduler == "slurm" else "nvccli"))
        if v not in ("nvccli", "nv"):
            raise SiteError(f"[gpu] isolation {v!r}: nvccli or nv")
        return v

    def slurm_memory(self) -> bool:
        """Whether jobs and steps ask Slurm for memory (--mem): false on a cluster whose nodes declare none."""
        return bool(self.slurm.get("memory", True))

    def local_limits(self) -> str:
        return str(self.local.get("limits") or "systemd")

    def allow(self, route: str) -> list[str]:
        table = {**DEFAULT_ALLOW, **vendor_allow(), **{k: [host_port(u)] for k, u in selfhost_routes().items()},
                 **{k: list(v) for k, v in (self.egress.get("allow") or {}).items()}}
        return list(table.get(route) or [])

    def upstream(self) -> str:
        return str(self.egress.get("upstream") or "")

    def runs_dir(self) -> str:
        return f"{self.workdir.rstrip('/')}/runs"

    def images_dir(self) -> str:
        return self.images or f"{self.workdir.rstrip('/')}/images"

    def prelude(self) -> str:
        """The site's setup lines, then the container runtime's temporary and cache directories, in both variable
        families (apptainer reads APPTAINER_*, Singularity 3.x SINGULARITY_*: with one family only, a Singularity
        build wrote its cache into the user's HOME)."""
        tmp = self.build_tmp or f"{self.workdir.rstrip('/')}/tmp"
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in container_tmp_env(tmp).items())
        lines = list(self.setup) + [f"export {env}", f"mkdir -p {shlex.quote(tmp)}/cache"]
        return "\n".join(lines)


def container_tmp_env(tmp: str) -> dict:
    """The temporary and cache directories of a container runtime build under TMP, for apptainer and Singularity
    alike (each reads its own family: APPTAINER_TMPDIR / APPTAINER_CACHEDIR, SINGULARITY_TMPDIR /
    SINGULARITY_CACHEDIR)."""
    return {"APPTAINER_TMPDIR": tmp, "APPTAINER_CACHEDIR": f"{tmp}/cache",
            "SINGULARITY_TMPDIR": tmp, "SINGULARITY_CACHEDIR": f"{tmp}/cache"}


# ------------------------------------------------------------------ the submit side: this machine or ssh
class Transport:
    """Commands and files on the submit side. Every remote command goes through `bash -c` (login shell with
    `login=True`, for the site's `module` lines); credentials never pass through here as arguments."""

    def __init__(self, site: Site, log=None):
        self.site = site
        self.log = log or (lambda *a: None)
        if self.remote and control_tag() and not site.ssh_multiplex:
            self.log(f"$EO_SSH_CONTROL_TAG is set but site {site.name!r} has ssh_multiplex = false: ignored, this run "
                     f"uses the connection of your ssh config (a site you open yourself, e.g. password + 2FA, keeps "
                     f"that one shared connection)")

    @property
    def remote(self) -> bool:
        return bool(self.site.ssh)

    def ssh_opts(self) -> list[str]:
        opts = list(SSH_OPTS)
        if self.site.ssh_multiplex:
            tag = control_tag()
            opts += ["-o", "ControlMaster=auto", "-o", f"ControlPath=~/.ssh/eo-cm-{tag + '-' if tag else ''}%C",
                     "-o", "ControlPersist=15m"]
        return opts

    def drop_master(self) -> None:
        """Close our own ssh master connection (ssh_multiplex) after a reset or a hung request: the next command opens
        a fresh one. A master of the operator's own ssh config is never touched (it may need a person to reopen)."""
        if not (self.remote and self.site.ssh_multiplex):
            return
        try:
            subprocess.run(["ssh", *self.ssh_opts(), "-O", "exit", self.site.ssh], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def argv(self, cmd: str, login: bool = False) -> list[str]:
        shell = ["bash", "-lc" if login else "-c", cmd]
        if not self.remote:
            return shell
        return ["ssh", *self.ssh_opts(), self.site.ssh, "--", " ".join(shlex.quote(x) for x in shell)]

    def run(self, cmd: str, input: bytes | None = None, timeout: float = 120, login: bool = False,
            check: bool = False, retries: int = 4) -> subprocess.CompletedProcess:
        """One command on the submit side; an ssh connection failure (exit 255 before the command ran: a reset, a
        refused or throttled connection) is retried with a back-off (our own master connection dropped first, so the
        retry opens a fresh one), never the command's own failure. A remote command that times out raises LinkError
        (not retried: it may have run)."""
        for attempt in range(retries + 1):
            try:
                r = subprocess.run(self.argv(cmd, login), input=input, capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired as e:
                self.drop_master()                 # a hung master would hang the next command too
                raise (LinkError if self.remote else SiteError)(
                    f"{'ssh ' + self.site.ssh if self.remote else 'local'}: timed out after {timeout:g} s: "
                    f"{cmd[:120]}") from e
            if not self.link_failed(r) or attempt == retries:
                break
            self.drop_master()
            time.sleep(5 * (attempt + 1))
        if check and r.returncode != 0:
            raise SiteError(f"{'ssh ' + self.site.ssh if self.remote else 'local'} (rc {r.returncode}): "
                            f"{cmd[:160]}: {(r.stderr or r.stdout or b'').decode(errors='replace')[-600:]}")
        return r

    def link_failed(self, r: subprocess.CompletedProcess) -> bool:
        """ssh could not connect (exit 255 before the command ran)."""
        return self.remote and r.returncode == 255 and _ssh_connect_error((r.stderr or b"").decode(errors="replace"))

    def await_link(self, bound_s: float, every_s: float = 5.0, log=None) -> bool:
        """Until a trivial command gets through (the link is back) or `bound_s` seconds passed; True when it did. The
        wait between tries doubles up to a minute. Always True on this machine."""
        if not self.remote:
            return True
        t0, wait = time.time(), every_s
        while True:
            try:
                if self.run("true", timeout=60, retries=0).returncode == 0:
                    return True
            except SiteError:
                pass
            if time.time() - t0 >= bound_s:
                return False
            (log or self.log)(f"ssh {self.site.ssh}: unreachable for {time.time() - t0:.0f} s, retrying")
            time.sleep(min(wait, max(0.0, bound_s - (time.time() - t0))))
            wait = min(60.0, wait * 2)

    def text(self, cmd: str, **kw) -> str:
        return (self.run(cmd, **kw).stdout or b"").decode(errors="replace")

    def read(self, path: str, offset: int = 0, retries: int = 4) -> bytes | None:
        q = shlex.quote(path)
        r = self.run(f"[ -f {q} ] && tail -c +{int(offset) + 1} {q}", timeout=120, retries=retries)
        return r.stdout if r.returncode == 0 else None

    def read_json(self, path: str):
        b = self.read(path)
        try:
            return json.loads(b) if b else None
        except ValueError:
            return None

    def write(self, path: str, data: bytes | str, mode: str = "600") -> None:
        if isinstance(data, str):
            data = data.encode()
        q = shlex.quote(path)
        self.run(f"umask 077; mkdir -p $(dirname {q}) && cat > {q}.tmp && chmod {mode} {q}.tmp && mv -f {q}.tmp {q}",
                 input=data, check=True)

    def exists(self, path: str) -> bool:
        return self.run(f"[ -e {shlex.quote(path)} ]").returncode == 0

    def mkdir(self, *paths: str) -> None:
        self.run("mkdir -p " + " ".join(shlex.quote(p) for p in paths), check=True)

    def _rsync(self, src: str, dst: str, timeout: float, extra=(), delete: bool = True) -> None:
        argv = ["rsync", "-a", *(["--delete"] if delete else []), *extra]
        if self.remote:
            argv += ["-e", "ssh " + " ".join(self.ssh_opts())]
        for attempt in range(RSYNC_TRIES):
            r = subprocess.run(argv + [src, dst], capture_output=True, timeout=timeout)
            if not rsync_link_dropped(r.returncode, r.stderr.decode(errors="replace")):
                break
            time.sleep(RSYNC_WAIT_S * (attempt + 1))
        if r.returncode not in (0, 24):                # 24: files vanished while copying (a live run dir)
            raise SiteError(f"rsync {src} -> {dst}: {r.stderr.decode(errors='replace')[-400:]}")

    def put(self, local: str | Path, remote: str, timeout: float = 3600, extra=()) -> None:
        """A local directory's contents (or a file) to the submit side."""
        src = str(local) + ("/" if Path(local).is_dir() else "")
        self._rsync(src, (f"{self.site.ssh}:" if self.remote else "") + remote, timeout, extra)

    def get(self, remote: str, local: str | Path, timeout: float = 3600, extra=(), delete: bool = True) -> None:
        """A directory of the submit side into a local one (delete=False: merged, nothing local removed)."""
        Path(local).mkdir(parents=True, exist_ok=True)
        self._rsync((f"{self.site.ssh}:" if self.remote else "") + remote.rstrip("/") + "/", str(local), timeout,
                    extra, delete=delete)

    def pipe_in(self, producer: list[str], remote_cmd: str, timeout: float = 3600, login: bool = False) -> None:
        """`producer | <remote_cmd>`: bytes from a local command (docker save, a credential extraction) straight
        into a command on the submit side; this process never holds them."""
        if self.remote:
            self.run("true")                       # the connection first (a pipe cannot be replayed on a reset)
        p1 = subprocess.Popen(producer, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            r = subprocess.run(self.argv(remote_cmd, login), stdin=p1.stdout, capture_output=True, timeout=timeout)
        finally:
            p1.stdout.close()
            err1 = p1.stderr.read().decode(errors="replace")
            p1.wait(timeout=60)
        if p1.returncode != 0 or r.returncode != 0:
            raise SiteError(f"{producer[0]} | {remote_cmd[:80]}: rc {p1.returncode}/{r.returncode} "
                            f"{(err1 + (r.stderr or b'').decode(errors='replace'))[-400:]}")


def control_tag() -> str:
    """$EO_SSH_CONTROL_TAG (opt-in, sites with ssh_multiplex = true only): a run with it opens its own multiplexed
    connection (~/.ssh/eo-cm-<tag>-%C) instead of the one every run on the site shares. sshd caps the sessions on one
    connection (MaxSessions); a few dozen runs on one shared connection get "Session open refused by peer". Only for a
    key-authenticated site, where a new connection opens unattended; letters, digits, _ and - (24 at most)."""
    return re.sub(r"[^A-Za-z0-9_-]", "", os.environ.get("EO_SSH_CONTROL_TAG", ""))[:24]


def _ssh_connect_error(err: str) -> bool:
    return any(x in err for x in ("Connection reset", "Connection refused", "Connection closed", "kex_exchange",
                                  "Connection timed out", "ssh_exchange_identification", "mux_client"))


# ------------------------------------------------------------------ schedulers
def parse_time(s: str) -> int:
    """Slurm time ("D-HH:MM:SS", "HH:MM:SS", "MM") -> seconds."""
    s = str(s).strip()
    days = 0
    if "-" in s:
        d, _, s = s.partition("-")
        days = int(d)
    parts = [int(x) for x in s.split(":")] if s else [0]
    if len(parts) == 1:
        h, m, sec = 0, parts[0], 0
    elif len(parts) == 2:
        h, m, sec = 0, parts[0], parts[1]
    else:
        h, m, sec = parts[-3:]
    return days * 86400 + h * 3600 + m * 60 + sec


def fmt_time(seconds: float) -> str:
    s = int(max(60, seconds))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return (f"{d}-" if d else "") + f"{h:02d}:{m:02d}:{s:02d}"


def size_mb(v) -> int:
    m = re.fullmatch(r"\s*([0-9.]+)\s*([kKmMgGtT]?)i?[bB]?\s*", str(v or "0"))
    if not m:
        return 0
    return int(float(m.group(1)) * {"": 1 / (1 << 20), "k": 1 / 1024, "m": 1, "g": 1024, "t": 1 << 20}[
        m.group(2).lower()])


MIN_POLL_S = 60.0                             # the shortest [slurm] poll_s a site file can set


# Slurm's job states (squeue %T), by what they mean for a Run's job. Any other word is UNKNOWN for that job.
SLURM_RUNNING = frozenset({"RUNNING", "COMPLETING", "STAGE_OUT", "SIGNALING", "RESIZING"})
SLURM_PENDING = frozenset({"PENDING", "CONFIGURING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESV_DEL_HOLD",
                           "POWER_UP_NODE"})
SLURM_ENDED = frozenset({"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL",
                         "DEADLINE", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "LAUNCH_FAILED"})
SLURM_HELD = frozenset({"SUSPENDED", "STOPPED"})
SLURM_STATES = SLURM_RUNNING | SLURM_PENDING | SLURM_ENDED | SLURM_HELD


def parse_squeue(out) -> tuple[dict, bool]:
    """({jobid: state}, complete) from `squeue -h -o '%A %T'`. A job id is compared as an integer (Slurm prints plain
    decimal ids for the jobs this backend submits; "011" is job 11). A row that is exactly "<decimal id> <one of
    Slurm's job states>" gives that job its state. Any other row (an unknown state word, extra or missing columns)
    makes its job UNKNOWN, and two rows of one job that disagree make it UNKNOWN; a row whose first column is no
    decimal id (an array or het job form, a header, an error line) names no job of ours. `complete` is True only when
    every non-empty row was well formed and unambiguous: only then does a job's absence say it is gone (DONE),
    exactly as before (one unreadable row made the whole answer unreadable)."""
    jobs, complete = {}, True
    for line in (out or b"").decode(errors="replace").split("\n"):
        parts = line.split()
        if not parts:
            continue
        if not parts[0].isdigit():
            complete = False
            continue
        key = str(int(parts[0]))
        st = parts[1] if len(parts) == 2 and parts[1] in SLURM_STATES else "UNKNOWN"
        if st == "UNKNOWN" or (key in jobs and jobs[key] != st):
            complete = False
            st = "UNKNOWN"
        jobs[key] = st
    return jobs, complete


class Scheduler:
    """Start / watch / cancel the job of one Run. `slurm`: one sbatch job on one node (its steps are the match's
    containers); `local`: the job controller as a detached process of this machine (its pid is the job id)."""

    # One consolidated squeue per site, shared by every Scheduler of this process and (through a locked cache file)
    # by every process on this host: clusters limit how often users query the scheduler, and a per-job `squeue -j`
    # every few seconds from several match drivers is far over such limits. `[slurm] poll_s` (default 300 s, at
    # least 60 s; EO_SLURM_POLL_S overrides, tests use 0) bounds how often the scheduler is asked, whatever the
    # number of jobs or drivers. A job's start is also seen from its own output file (status/job.out, written by
    # Slurm when it starts) and its end from status/done.json, so a 5-minute poll does not slow a match down.
    _SNAP: dict = {}

    def __init__(self, site: Site, tr: Transport):
        self.site, self.tr = site, tr
        self.kind = site.scheduler
        self._submitted: dict = {}                 # jid -> time this process submitted it
        self._cancelled: set = set()               # scancel accepted: the job counts as DONE
        self._unknown_since: dict = {}             # jid -> since when its state has been UNKNOWN

    def poll_s(self) -> float:
        """Seconds between two scheduler queries: EO_SLURM_POLL_S (any value; tests use 0), else the site file's
        [slurm] poll_s (default 300, raised to MIN_POLL_S)."""
        env = os.environ.get("EO_SLURM_POLL_S")
        if env not in (None, ""):
            return float(env)
        return max(MIN_POLL_S, float(self.site.slurm.get("poll_s", 300)))

    def _snap_key(self) -> str:
        import hashlib  # noqa: PLC0415
        ident = f"{self.site.ssh or 'local'}|{self.site.workdir}|{self.site.slurm.get('account', '')}"
        return hashlib.sha1(ident.encode()).hexdigest()[:16]

    def _snapshot(self) -> dict | None:
        """{"t": time, "jobs": {jobid: state}} of ALL our jobs from at most one `squeue -u $USER` per poll_s.
        None = no snapshot yet and the submit side unreachable."""
        import fcntl  # noqa: PLC0415
        key, ttl = self._snap_key(), self.poll_s()
        snap = Scheduler._SNAP.get(key)
        cdir = Path(os.environ.get("EO_SLURM_CACHE_DIR") or Path.home() / ".cache" / "eo-slurm")
        cf = cdir / f"fw-{key}.json"
        if ttl > 0:
            try:
                disk = json.loads(cf.read_text())
                if not snap or disk.get("t", 0) > snap.get("t", 0):
                    snap = Scheduler._SNAP[key] = disk
            except (OSError, ValueError):
                pass
            if snap and time.time() - max(snap.get("t", 0), snap.get("tried", 0)) < ttl:
                return snap if "jobs" in snap and not snap.get("stale") else None
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            lk = open(cdir / f"fw-{key}.lock", "a+")
        except OSError:
            lk = None
        try:
            if lk is not None and ttl > 0:
                try:
                    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:            # another driver is asking right now: use what is there
                    return snap if snap and "jobs" in snap and not snap.get("stale") else None
                try:                               # holding the lock: another driver may have asked between our
                    disk = json.loads(cf.read_text())      # cache read and the lock; its fresh answer serves us too
                    if time.time() - max(disk.get("t", 0), disk.get("tried", 0)) < ttl:
                        Scheduler._SNAP[key] = disk
                        return disk if "jobs" in disk and not disk.get("stale") else None
                except (OSError, ValueError):
                    pass
            t = time.time()                        # BEFORE the query: a job submitted while it runs (by any driver)
            try:                                   # is newer than the snapshot, so PENDING, never DONE
                r = self.tr.run("squeue -u \"$USER\" -h -o '%A %T'", timeout=60)
            except SiteError:                      # unreachable or timed out (LinkError, a local timeout): counted
                r = None                           # as an attempt (no retry before poll_s)
            jobs, complete = parse_squeue(r.stdout) if r is not None and r.returncode == 0 else (None, False)
            if jobs is None:                       # failed: wait a full poll_s before asking again; until then every
                new = dict(snap or {}, tried=t, stale=True)   # job is UNKNOWN (an old answer: never DONE)
            else:                                  # an answer with an unreadable row: the rows it does read stand,
                new = {"t": t, "tried": t, "jobs": jobs, "complete": complete}   # an absent job is UNKNOWN
            Scheduler._SNAP[key] = new
            if ttl > 0:
                tmp = cf.with_name(f".{cf.name}.{os.getpid()}")
                tmp.write_text(json.dumps(new))
                os.replace(tmp, cf)
            if r is None:
                raise LinkError("submit side unreachable (squeue)")
            if jobs is None:
                return None                        # unknown this round: the caller keeps polling (state UNKNOWN)
            return new
        finally:
            if lk is not None:
                lk.close()

    def batch_script(self, rdir: str, name: str, cpus: int, mem_mb: int, time_s: float, gpus: int = 0) -> str:
        sl = self.site.slurm
        head = ["#!/bin/bash", f"#SBATCH -J {name}", "#SBATCH -N 1", "#SBATCH -n 1", f"#SBATCH -c {cpus}",
                f"#SBATCH -t {fmt_time(time_s)}", f"#SBATCH -o {rdir}/status/job.out", f"#SBATCH -D {rdir}"]
        if self.site.slurm_memory():
            head.append(f"#SBATCH --mem={mem_mb}M")
        if gpus:
            head.append(f"#SBATCH --gres={self.site.gres(gpus)}")
        for k, flag in (("account", "-A"), ("partition", "-p"), ("qos", "-q")):
            if sl.get(k):
                head.append(f"#SBATCH {flag} {sl[k]}")
        head += [f"#SBATCH {x}" for x in sl.get("sbatch_extra") or []]
        return "\n".join(head + ["set -u", self.site.prelude(),
                                 f"exec {self.site.python} {rdir}/ctl/jobctl.py {rdir}", ""])

    def submit_script(self, script: str, out: str, name: str, cpus: int = 2, mem_mb: int = 8192,
                      time_s: float = 3600) -> str:
        """A short job of the platform's own (a SIF build): the shell script `script` (already on the submit side)
        on one node, its output to `out`. Slurm: its job id; local: the pid of the detached script."""
        if self.kind == "slurm":
            sl = self.site.slurm
            head = ["#!/bin/bash", f"#SBATCH -J {name}", "#SBATCH -N 1", "#SBATCH -n 1", f"#SBATCH -c {int(cpus)}",
                    f"#SBATCH -t {fmt_time(time_s)}", f"#SBATCH -o {out}"]
            if self.site.slurm_memory():
                head.append(f"#SBATCH --mem={int(mem_mb)}M")
            for k, flag in (("account", "-A"), ("partition", "-p"), ("qos", "-q")):
                if sl.get(k):
                    head.append(f"#SBATCH {flag} {sl[k]}")
            head += [f"#SBATCH {x}" for x in sl.get("sbatch_extra") or []]
            sb = f"{script}.sbatch"
            self.tr.write(sb, "\n".join(head + [f"exec bash {shlex.quote(script)}", ""]), mode="700")
            r = self.tr.run(f"sbatch --parsable {shlex.quote(sb)}", login=True, timeout=180)
            got = (r.stdout or b"").decode(errors="replace").strip()
            jid = got.splitlines()[-1].split(";")[0].strip() if got else ""
            if not jid.isdigit():
                raise SiteError(f"sbatch: no job id ({(got + ' ' + (r.stderr or b'').decode(errors='replace'))[-400:]})")
            self._submitted[jid] = time.time()
            return jid
        got = self.tr.text(f"setsid nohup bash {shlex.quote(script)} > {shlex.quote(out)} 2>&1 < /dev/null &\necho $!",
                           timeout=120).strip()
        pid = got.splitlines()[-1] if got else ""
        if not pid.isdigit():
            raise SiteError(f"local build script did not start ({got[-300:]})")
        return pid

    def submit(self, rdir: str, name: str, cpus: int, mem_mb: int, time_s: float, gpus: int = 0) -> str:
        if self.kind == "slurm":
            script = self.batch_script(rdir, name, cpus, mem_mb, time_s, gpus)
            self.tr.write(f"{rdir}/job.sbatch", script, mode="700")
            r = self.tr.run(f"sbatch --parsable {shlex.quote(rdir)}/job.sbatch", login=True, timeout=180)
            out = (r.stdout or b"").decode(errors="replace").strip()
            jid = out.splitlines()[-1].split(";")[0].strip() if out else ""
            if not jid.isdigit():
                raise SiteError(f"sbatch: no job id ({(out + ' ' + (r.stderr or b'').decode(errors='replace'))[-400:]})")
            self._submitted[jid] = time.time()
            return jid
        cmd = (f"cd {shlex.quote(rdir)}\n{self.site.prelude()}\nsetsid nohup {self.site.python} ctl/jobctl.py "
               f"{shlex.quote(rdir)} > status/job.out 2>&1 < /dev/null &\necho $!")
        out = self.tr.text(cmd, login=bool(self.site.setup), timeout=120).strip()
        pid = out.splitlines()[-1] if out else ""
        if not pid.isdigit():
            raise SiteError(f"local job controller did not start ({out[-300:]})")
        return pid

    def state(self, jid: str, fail_unknown: bool = False) -> str:
        """PENDING | RUNNING | SUSPENDED | DONE (gone or ended) | UNKNOWN (the submit side unreachable, its answer
        unreadable, or a state word Slurm does not define). UNKNOWN is never DONE. With fail_unknown (the waits for a job's start and progress), a job whose
        state stays unknown for longer than unknown_limit_s() raises SiteError: the Run fails loudly instead of
        waiting for ever. Teardown asks without it, so a cancel is never skipped."""
        try:
            st = self._state(jid)
        except SiteError:
            st = "UNKNOWN"
        if st != "UNKNOWN":
            self._unknown_since.pop(str(jid), None)
            return st
        since = self._unknown_since.setdefault(str(jid), time.time())
        if fail_unknown and time.time() - since > self.unknown_limit_s():
            raise SiteError(f"job {jid}: the scheduler's state of this job has been unknown for "
                            f"{time.time() - since:.0f} s (submit side unreachable or squeue output unreadable)")
        return "UNKNOWN"

    def unknown_limit_s(self) -> float:
        """How long a job's state may stay UNKNOWN: EO_SLURM_UNKNOWN_S, else 4 poll intervals and at least 30 min."""
        env = os.environ.get("EO_SLURM_UNKNOWN_S")
        if env not in (None, ""):
            return float(env)
        return max(1800.0, 4 * self.poll_s())

    def _state(self, jid: str) -> str:
        if self.kind == "slurm":
            jid = str(int(jid))
            if jid in self._cancelled:
                return "DONE"
            snap = self._snapshot()
            if snap is None:
                return "UNKNOWN"
            st = snap["jobs"].get(jid, "")
            if not st:                             # not listed: gone, unless submitted after this snapshot was taken,
                if not snap.get("complete", True):         # or the answer had a row it could not read (then the
                    return "UNKNOWN"                       # absence proves nothing)
                return "PENDING" if self._submitted.get(jid, 0) > snap.get("t", 0) else "DONE"
            return ("RUNNING" if st in SLURM_RUNNING else "PENDING" if st in SLURM_PENDING else "DONE"
                    if st in SLURM_ENDED else "SUSPENDED" if st in SLURM_HELD else "UNKNOWN")
        r = self.tr.run(f"kill -0 {int(jid)} 2>/dev/null", timeout=30)
        if self.tr.link_failed(r):
            return "UNKNOWN"                       # the submit side unreachable: nothing known about the job
        return "RUNNING" if r.returncode == 0 else "DONE"

    def cancel(self, jid: str) -> None:
        """The job and everything in it (Slurm: scancel by job id; local: SIGTERM to the controller, which stops its
        steps; SIGKILL to its process group after 60 s)."""
        if self.kind == "slurm":
            r = self.tr.run(f"scancel {int(jid)}", timeout=60)
            if r.returncode == 0:
                self._cancelled.add(str(int(jid)))
            return
        self.tr.run(f"kill -TERM {int(jid)} 2>/dev/null; for i in $(seq 60); do kill -0 {int(jid)} 2>/dev/null || "
                    f"exit 0; sleep 1; done; kill -KILL -{int(jid)} 2>/dev/null; true", timeout=120)

    def node_shape(self) -> dict:
        """{"cores", "mem_mb", "max_time_s"} of one node of the site's partition (Slurm: sinfo, unless the site file
        says; local: this machine)."""
        sl = self.site.slurm
        if self.kind == "local":
            from framework.run import alloc  # noqa: PLC0415
            mem = 0
            try:
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemTotal:"):
                        mem = int(line.split()[1]) // 1024
            except OSError:
                pass
            return {"cpus": len([t for c in alloc.PA.topology() for t in c["threads"]]), "mem_mb": mem,
                    "max_time_s": None}
        cpus, mem, tmax = int(sl.get("cpus_per_node") or 0), size_mb(sl.get("mem_per_node") or 0), \
            parse_time(sl["max_time"]) if sl.get("max_time") else None
        if not cpus or not mem or tmax is None:
            part = f"-p {shlex.quote(sl['partition'])}" if sl.get("partition") else ""
            out = self.tr.text(f"sinfo -h {part} -o '%c %m %l'", timeout=60).split()
            if len(out) >= 3:
                c, m, lim = out[:3]
                cpus = cpus or int(re.sub(r"\D", "", c) or 0)
                mem = mem or int(re.sub(r"\D", "", m) or 0)
                if tmax is None and lim not in ("infinite", "UNLIMITED"):
                    tmax = parse_time(lim)
        return {"cpus": cpus, "mem_mb": mem, "max_time_s": tmax}


def poll_until(fn, timeout_s: float, every_s: float = 3.0, check=None):
    """fn() until it returns a truthy value or timeout_s passes (None)."""
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        if check is not None:
            check()
        v = fn()
        if v:
            return v
        time.sleep(every_s)
    return None
