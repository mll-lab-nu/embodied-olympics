"""The container execution layer shared by ComposeBackend and the tools that start containers themselves
(tools/conformance.py, tools/offline_eval.py, tools/live.py): one place for docker / docker compose calls, project
naming, image tagging by content, the compose override (Harbor's idle `main` disabled, seat images built once and
reused, missing limits filled), the flattened network-lean variant, up with retries on a busy host, down by project
name, exec / cp / read, and the cgroup readings. Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

KEEP_ENV = ("PATH", "HOME", "USER", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "XDG_RUNTIME_DIR", "LANG",
            "TMPDIR")
ADDRESS_POOL = ("address pools have been fully subnetted", "could not find an available, non-overlapping")


def minimal_env(extra: dict | None = None) -> dict:
    """The process environment for docker / compose: no credential of the caller's shell reaches compose."""
    out = {k: os.environ[k] for k in KEEP_ENV if k in os.environ}
    out.update({k: str(v) for k, v in (extra or {}).items()})
    return out


def sh(cmd, timeout=None, check=False, env=None, input=None, text=True) -> subprocess.CompletedProcess:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=text, timeout=timeout,
                       env=env or minimal_env(), input=input)
    if check and r.returncode != 0:
        err = (r.stderr or r.stdout) if text else (r.stderr or b"").decode(errors="replace")
        raise RuntimeError(f"rc {r.returncode}: {err[-700:]} [{' '.join(map(str, cmd))[-200:]}]")
    return r


def slug(s: str, n: int = 24) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:n].strip("-")


def tree_hash(d: Path) -> str:
    """12 hex of a build context's content (paths and bytes): the tag of an image built from it."""
    h = hashlib.sha256()
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(d)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def image_present(ref: str) -> bool:
    """The image is on this host (a pinned image ID also when the containerd store knows it by its manifest)."""
    return sh(["docker", "image", "inspect", ref], timeout=60).returncode == 0 or \
        (str(ref).startswith("sha256:") and bool(image_identity(ref)))


def store_ref(ref: str) -> str:
    """The reference this host's docker resolves for `ref` (a pinned image ID: the store's own ID of that image)."""
    return image_identity(ref).get("store_id") or ref if str(ref).startswith("sha256:") else ref


def image_identity(ref: str) -> dict:
    """{"ref", "id", "repo_digests", "store_id"} of a local image ({} when absent). "id" is the image ID the pins and
    the Task locks use (the configuration digest) on either image store (framework/task/images.py docker_inspect: under
    the containerd store a pinned image is found and identified by its recorded manifest digest); "store_id" is the ID
    this host's store uses, the reference to give docker (run, save, tag, compose) for that image."""
    from framework.task import images as pins_mod  # noqa: PLC0415
    d = pins_mod.docker_inspect(ref)
    if d is None:
        return {}
    return {"ref": ref, "id": d.get("Id"), "repo_digests": d.get("RepoDigests") or [], "store_id": d.get("StoreId")}


class ImageBuildError(RuntimeError):
    """A docker build that failed: the same context fails again, so the Runner does not rerun the match for it."""


class BaseImageError(ImageBuildError):
    """A build's pinned base image is on this host under its build name but is another image than the pin."""


_FROM = re.compile(r"^[ \t]*FROM[ \t]+(?:--\S+[ \t]+)*(\S+)(?:[ \t]+AS[ \t]+(\S+))?[ \t]*$", re.I | re.M)


def dockerfile_bases(text: str) -> list[str]:
    """The external images a Dockerfile's FROM lines name (not its own build stages, not `scratch`), in order."""
    out, stages = [], set()
    for m in _FROM.finditer(text):
        ref, alias = m.group(1), m.group(2)
        if ref.lower() != "scratch" and ref.lower() not in stages and ref not in out:
            out.append(ref)
        if alias:
            stages.add(alias.lower())
    return out


def pinned_name_of_id(ref: str, pins: dict | None = None) -> str | None:
    """The pinned build name (tools/images/digests.json) whose image ID is `ref` (sha256:...), else None."""
    if not str(ref).startswith("sha256:"):
        return None
    if pins is None:
        from framework.task import images as pins_mod  # noqa: PLC0415
        pins = pins_mod.load()
    return next((t for t, p in sorted((pins.get("images") or {}).items()) if p.get("digest") == ref), None)


def fetch_pinned(name: str, log=print, pull=None) -> bool:
    """A pinned image this host lacks, pulled under its Embodied Olympics name (tools/images/aliases.json: the
    registry copy of the pinned manifest, pulled by digest), its image ID checked against the pin and tagged under the
    pinned build name as well (framework/task/image_names.py). False when the table has no copy of it or the pull or
    the check failed (each problem logged)."""
    from framework.task import image_names as names  # noqa: PLC0415
    from framework.task import images as pins_mod  # noqa: PLC0415
    al, pins = names.load(), pins_mod.load()
    tag = next((t for t, v in (al.get("tags") or {}).items() if v.get("pin") == name), None)
    if tag is None:
        return False
    bad = (pull or names.pull)(names.plan([tag], al, pins), log=log)
    for line in bad:
        log(f"pulling {name} as {names.name_of(al, tag)}: {line}")
    return not bad


def ensure_pinned(ref: str, log=print, fetch=None) -> bool:
    """True when the image `ref` is on this host, after fetching it under its Embodied Olympics name when `ref` is a
    pinned image (by its ID or its build name) this host lacks; False otherwise (not pinned, or the fetch failed)."""
    if image_present(ref):
        return True
    from framework.task import images as pins_mod  # noqa: PLC0415
    pins = pins_mod.load()
    name = pinned_name_of_id(ref, pins) or (ref if ref in (pins.get("images") or {}) else None)
    if name is None:
        return False
    return bool((fetch or (lambda n: fetch_pinned(n, log=log)))(name)) and image_present(ref)


def ensure_bases(ctx: Path, dockerfile: str = "Dockerfile", log=print, pins: dict | None = None,
                 identity=None, tag_run=None, fetch=None) -> list[str]:
    """Before a build: every FROM of the Dockerfile that is a pinned build name (tools/images/digests.json, e.g. the
    GPU training kit's seat base) must be exactly the pinned image on this host.
      * on this host under that name with the pinned ID: nothing to do;
      * not under that name, but the pinned image ID is here (pulled under its Embodied Olympics name,
        ghcr.io/mll-lab-nu/embodied-olympics:<tag>, or loaded): tagged under the build name;
      * not here at all: pulled under its Embodied Olympics name by digest and checked (fetch_pinned); when the table
        has no copy of it, docker build pulls the build name itself, as before;
      * here under that name as another image (a local build, a moved tag): BaseImageError, the build would not start
        from the pinned base.
    Returns the names it tagged or fetched."""
    if pins is None:
        from framework.task import images as pins_mod  # noqa: PLC0415
        pins = pins_mod.load()
    identity = identity or image_identity
    tag_run = tag_run or (lambda src, dst: sh(["docker", "tag", src, dst], timeout=120, check=True))
    fetch = fetch or (lambda name: fetch_pinned(name, log=log))
    p = Path(ctx) / dockerfile
    if not p.is_file():
        return []
    done = []
    for ref in dockerfile_bases(p.read_text()):
        pin = (pins.get("images") or {}).get(ref)
        if pin is None:
            continue
        want = pin["digest"]
        have = identity(ref).get("id")
        if have == want:
            continue
        if have:
            raise BaseImageError(f"{ref} on this host is image {have}, not the pinned {want} (tools/images/digests.json):"
                                 f" remove or rename that image, then `./eo images pull` gets the pinned one")
        local = identity(want)
        if local.get("id") == want:
            tag_run(local.get("store_id") or want, ref)
            log(f"{ref}: the pinned image {want[:19]} is here under another name; tagged for the build")
            done.append(ref)
        elif fetch(ref):
            if identity(ref).get("id") != want:
                raise BaseImageError(f"{ref}: the fetched image is not the pinned {want}")
            done.append(ref)
    return done


def build_image(ctx: Path, tag: str, dockerfile: str = "Dockerfile", log=print) -> str:
    if not image_present(tag):
        ensure_bases(ctx, dockerfile, log=log)
        log(f"building {tag} from {ctx}")
        r = sh(["docker", "build", "-q", "-t", tag, "-f", str(Path(ctx) / dockerfile), str(ctx)], timeout=3600)
        if r.returncode != 0:
            lines = [x for x in (r.stderr or r.stdout or "").splitlines() if x.strip()][-20:]
            raise ImageBuildError(f"image build failed: {tag} from {ctx}/{dockerfile} (rc {r.returncode}); the "
                                  "build's last lines:\n" + "\n".join(lines))
    return tag


def ensure_image(ref: str, log=print) -> None:
    """The image on this host, pulled when absent. A pinned image named by its ID (a compose file names the official
    images so) or by its build name comes from its Embodied Olympics name (fetch_pinned): a registry cannot be asked
    for an image ID, and the build names need not be public."""
    if not image_present(ref) and not ensure_pinned(ref, log=log):
        log(f"pulling {ref}")
        sh(["docker", "pull", ref], timeout=3600, check=True)


def inspect(ids_or_names) -> list[dict]:
    ids_or_names = [x for x in ids_or_names if x]
    if not ids_or_names:
        return []
    r = sh(["docker", "inspect", *ids_or_names], timeout=120)
    try:
        return json.loads(r.stdout or "[]")
    except ValueError:
        return []


def running(name: str) -> bool:
    r = sh(["docker", "inspect", "-f", "{{.State.Running}}", name], timeout=60)
    return r.returncode == 0 and r.stdout.strip() == "true"


def rm_force(*names) -> None:
    for n in names:
        sh(["docker", "rm", "-f", n], timeout=120)


def cgroup_cpu_seconds(cid: str) -> float | None:
    """CPU seconds a container used (systemd cgroup driver, cgroup v2)."""
    try:
        st = Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/cpu.stat").read_text()
        return round(int(st.split()[1]) / 1e6, 1)
    except (OSError, IndexError, ValueError):
        return None


def network_create(name: str, internal: bool = True) -> None:
    sh(["docker", "network", "create", *(["--internal"] if internal else []), name], check=True, timeout=120)


def network_rm(name: str) -> None:
    sh(["docker", "network", "rm", name], timeout=120)


def project_containers(project: str, all_: bool = True) -> list[str]:
    r = sh(["docker", "ps", *(["-a"] if all_ else []), "-q", "--filter", f"label=com.docker.compose.project={project}"],
           timeout=60)
    return r.stdout.split()


def project_networks(project: str) -> list[str]:
    r = sh(["docker", "network", "ls", "-q", "--filter", f"label=com.docker.compose.project={project}"], timeout=60)
    return r.stdout.split()


def network_count() -> int | None:
    r = sh(["docker", "network", "ls", "-q"], timeout=60)
    return len(r.stdout.split()) if r.returncode == 0 else None


DOCKER_DEFAULT_POOLS = 31        # no default-address-pools: 172.17-31.0.0/16 (15) + 192.168.0.0/16 by /20 (16)


def network_pool_size(daemon_json: Path = Path("/etc/docker/daemon.json")) -> int:
    """How many networks the docker daemon can address: $EO_DOCKER_NETWORK_POOL, else the subnets of the daemon's
    default-address-pools, else docker's built-in 31 (a host with no pools configured; one with /24 pools has
    thousands). A team match on Harbor needs 2 x seats + 1 networks."""
    if os.environ.get("EO_DOCKER_NETWORK_POOL"):
        return int(os.environ["EO_DOCKER_NETWORK_POOL"])
    try:
        cfg = json.loads(Path(daemon_json).read_text())
    except FileNotFoundError:
        return DOCKER_DEFAULT_POOLS
    except (OSError, ValueError):
        return 200                                 # unreadable: unknown (the old estimate)
    pools = cfg.get("default-address-pools") or []
    if not pools:
        return DOCKER_DEFAULT_POOLS
    n = 0
    for p in pools:
        try:
            n += 2 ** max(0, int(p["size"]) - int(str(p["base"]).split("/")[1]))
        except (KeyError, ValueError, IndexError):
            continue
    return n or DOCKER_DEFAULT_POOLS


def free_networks() -> int | None:
    n = network_count()
    return None if n is None else max(0, network_pool_size() - n)


# Credentials by pointing at their files: a bash wrapper sources each file in a subshell and exports one variable of
# it under the name compose interpolates (e.g. OPENROUTER_API_KEY of FILE as OPENROUTER_API_KEY_A), then execs the
# command (docker compose up). The values live only in that process tree (bash, docker compose, the container it
# creates): never in the caller's Python process, a file or a log. It reports each target variable as found or absent
# (names only) on stderr: "eo-cred: found NAME" / "eo-cred: none NAME". Without a command it only reports (a probe).
CRED_LOADER = r'''
n=${EO_CRED_N:-0}; i=0
while [ "$i" -lt "$n" ]; do
  fv="EO_CRED_${i}_FILE"; sv="EO_CRED_${i}_FROM"; dv="EO_CRED_${i}_TO"
  f=${!fv}; s=${!sv}; d=${!dv}
  v=$( set -a; . "$f" >/dev/null 2>&1 </dev/null; printenv -- "$s" ) || v=""
  if [ -n "$v" ]; then export "$d=$v"; echo "eo-cred: found $d" >&2; else echo "eo-cred: none $d" >&2; fi
  unset "$fv" "$sv" "$dv" v
  i=$((i + 1))
done
unset EO_CRED_N n i f s d fv sv dv
if [ "$#" -gt 0 ]; then exec "$@"; fi
'''


def secret_env(secrets) -> dict:
    """The loader's own environment for [(file, variable in it, exported name)]: paths and names, never a value."""
    out = {"EO_CRED_N": str(len(secrets or []))}
    for i, (f, src, dst) in enumerate(secrets or []):
        out.update({f"EO_CRED_{i}_FILE": str(f), f"EO_CRED_{i}_FROM": str(src), f"EO_CRED_{i}_TO": str(dst)})
    return out


def with_secrets(cmd: list, env: dict, secrets) -> tuple[list, dict]:
    """(argv, env) of `cmd` run through CRED_LOADER with `secrets` exported (unchanged when there are none)."""
    if not secrets:
        return list(cmd), env
    return ["bash", "-c", CRED_LOADER, "eo-cred", *[str(c) for c in cmd]], {**env, **secret_env(secrets)}


def found_secrets(stderr: str) -> dict:
    """{exported name: found} from the loader's report lines."""
    out = {}
    for line in (stderr or "").splitlines():
        m = re.fullmatch(r"eo-cred: (found|none) ([A-Za-z_][A-Za-z0-9_]*)", line.strip())
        if m:
            out[m.group(2)] = m.group(1) == "found"
    return out


def probe_secrets(secrets) -> dict:
    """Which of the target variables the files hold (names only; the values never leave the probe's subshells)."""
    argv, env = with_secrets([], minimal_env(), secrets)
    if not secrets:
        return {}
    r = sh(argv, timeout=60, env=env)
    return found_secrets(r.stderr)


class ComposeProject:
    """One compose project (a match's stack) by project name: the task's compose file plus an override, or a
    flattened network-lean file; `env` interpolates the compose variables (an env file, or the process environment
    when `env_file` is None: nothing secret lands on disk)."""

    def __init__(self, project: str, env_dir: Path, compose: Path, out: Path, env: dict, env_file: bool = True,
                 keep: bool = False, log=print, image_prefix: str = "pilotcheck", task_name: str = ""):
        self.project, self.env_dir, self.compose, self.out = project, Path(env_dir), Path(compose), Path(out)
        self.keep, self.log = keep, log
        self.out.mkdir(parents=True, exist_ok=True)
        self.override = self.out / "compose.override.yaml"
        self.env = dict(env)
        self.use_env_file = env_file
        self.env_file = self.out / "compose.env"
        if env_file:
            self.env_file.write_text("".join(f"{k}={v}\n" for k, v in self.env.items()))
        self.services: dict = {}
        self.limit_rows: list = []
        self.up_ok = False
        self.lean_file: Path | None = None
        self.lean_dropped: list = []
        self.image_prefix = image_prefix
        self.task_name = task_name or Path(env_dir).parent.name
        self.built: dict = {}                          # service -> image tag built from its context

    # -- compose calls
    def dc(self, *args, timeout=600, check=False, input=None, files=True, secrets=None) -> subprocess.CompletedProcess:
        """docker compose on this project; `secrets` [(file, variable, exported name)]: credentials the command gets
        from their files through CRED_LOADER (the `up` that creates the containers), never through this process."""
        cmd = ["docker", "compose", "-p", self.project, "--project-directory", str(self.env_dir)]
        if self.use_env_file:
            cmd += ["--env-file", str(self.env_file)]
        if files and self.lean_file is not None:
            cmd += ["-f", str(self.lean_file)]
        elif files:
            cmd += ["-f", str(self.compose)] + (["-f", str(self.override)] if self.override.exists() else [])
        env = minimal_env() if self.use_env_file else minimal_env(self.env)
        argv, env = with_secrets(cmd + list(args), env, secrets)
        return sh(argv, timeout=timeout, check=check, input=input, env=env)

    def config(self, interpolate: bool = True) -> dict:
        r = self.dc("config", "--format", "json", *([] if interpolate else ["--no-interpolate"]), check=True,
                    timeout=60)
        return json.loads(r.stdout)

    def prepare(self, default_cpus=2.0, default_mem="4g", default_pids=256, extra: dict | None = None,
                build: bool = True):
        """The override: `main` (Harbor's agent container, idle here) disabled, every build service tagged by its
        context's content (built once, reused), a missing limit filled in (and reported); `extra` merged per
        service (e.g. environment or cpuset)."""
        raw = {"services": {}}
        self.override.write_text(json.dumps({"services": {"main": {"image": "busybox", "profiles": ["harbor-main"]}}}))
        cfg = self.config()
        svcs = {n: s for n, s in cfg["services"].items() if n != "main"}
        builds = {}
        for n, s in svcs.items():
            o = raw["services"].setdefault(n, {})
            if s.get("build"):
                ctx = Path(s["build"]["context"])
                df = s["build"].get("dockerfile", "Dockerfile")
                tag = f"{self.image_prefix}/{slug(self.task_name, 40)}-{slug(ctx.name, 12)}:{tree_hash(ctx)}"
                o["image"] = tag
                builds[tag] = (ctx, df)
                self.built[n] = tag
            lim = s.get("deploy", {}).get("resources", {}).get("limits", {}) if s.get("deploy") else {}
            cpu = s.get("cpus") or lim.get("cpus") or s.get("cpuset") or s.get("cpu_quota")
            mem = s.get("mem_limit") or lim.get("memory")
            pids = s.get("pids_limit") or lim.get("pids")
            missing = [k for k, v in (("cpu", cpu), ("memory", mem), ("pids", pids)) if not v]
            for m in missing:
                o.update({"cpu": {"cpus": default_cpus}, "memory": {"mem_limit": default_mem},
                          "pids": {"pids_limit": default_pids}}[m])
            self.limit_rows.append({"service": n, "cpus": s.get("cpus") or lim.get("cpus"), "cpuset": s.get("cpuset"),
                                    "mem": mem, "pids": pids, "cgroup_parent": s.get("cgroup_parent"),
                                    "missing": missing})
            for k, v in ((extra or {}).get(n) or {}).items():
                if k == "environment" and isinstance(v, dict):
                    o.setdefault("environment", {}).update(v)
                else:
                    o[k] = v
            img = s.get("image")
            if img and not s.get("build") and str(img).startswith("sha256:") and build:
                ensure_image(img, log=self.log)            # a pinned image by its ID: the containerd store knows it
                sref = store_ref(img)                       # by its manifest digest, so compose gets that reference
                if sref != img:
                    o["image"] = sref
        main = {"image": "busybox", "profiles": ["harbor-main"], "cpus": 0.1, "mem_limit": "64m", "pids_limit": 16}
        raw["services"]["main"] = main
        self.override.write_text(json.dumps(raw, indent=1))
        self.services = {n: s for n, s in self.config()["services"].items() if n != "main"}
        if build:
            for tag, (ctx, df) in builds.items():
                build_image(ctx, tag, df, log=self.log)
            for n, s in self.services.items():
                img = s.get("image")
                if img and not s.get("build"):
                    ensure_image(img, log=self.log)

    def lean(self, drop_default: bool = True):
        """A flattened compose file without the networks only Harbor / a model needs (egress_<seat>: the agent's
        install; the sim's `default`: the model API): no-model runs need only the seat networks (net_<seat> / play).
        Flattened without interpolation, so the variables (a seed) stay in the environment, never in the file."""
        cfg = self.config(interpolate=self.use_env_file)
        cfg.pop("name", None)
        drop = {n for n in cfg.get("networks", {}) if (n == "default" and drop_default) or n.startswith("egress")}
        for n, svc in cfg["services"].items():
            nets = svc.get("networks")
            if isinstance(nets, dict):
                svc["networks"] = {k: v for k, v in nets.items() if k not in drop}
            elif isinstance(nets, list):
                svc["networks"] = [k for k in nets if k not in drop]
        cfg["networks"] = {k: v for k, v in cfg.get("networks", {}).items() if k not in drop}
        self.lean_file = self.out / "compose.lean.json"
        self.lean_file.write_text(json.dumps(cfg, indent=1))
        self.lean_dropped = sorted(drop)
        self.log(f"lean compose: dropped networks {sorted(drop)}")

    def up(self, services=None, tries: int = 3, lean_on_pool: bool = True, secrets=None) -> dict:
        """Start the services. `secrets`: credentials from their files (dc); returns which exported names were found
        ({name: bool}, names only). lean_on_pool: on an exhausted address pool, retry without the networks no
        built-in match needs (never for a model match: its world needs the gateway route, its seats the install)."""
        services = list(services or self.services)
        self.log(f"compose up {self.project}: {', '.join(services)}")
        r = None
        for i in range(tries):            # a busy host may run out of network address pools for a moment: retry
            r = self.dc("up", "-d", "--no-build", "--pull", "never", *services, timeout=600, secrets=secrets)
            if r.returncode == 0:
                self.up_ok = True
                return found_secrets(r.stderr)
            self.log(f"compose up failed (try {i + 1}/{tries}): "
                     f"{' '.join(x for x in r.stderr.strip().splitlines() if not x.startswith('eo-cred:'))[-400:]}")
            sh(["docker", "compose", "-p", self.project, "down", "-v", "--remove-orphans", "-t", "5"], timeout=300)
            if any(x in r.stderr for x in ADDRESS_POOL) and self.lean_file is None and lean_on_pool:
                self.lean()                   # the host is out of network subnets: drop the networks no check needs
                continue
            time.sleep(30)
        raise RuntimeError(f"compose up failed: {(r.stderr if r else '').strip()[-700:]}")

    def down(self) -> list[str]:
        """Remove the project's containers, networks and volumes; the containers / networks still left after it."""
        if self.keep:
            self.log(f"keep: project {self.project} left running; stop it with: docker compose -p {self.project} down -v")
            return []
        r = sh(["docker", "compose", "-p", self.project, "down", "-v", "--remove-orphans", "-t", "5"], timeout=300)
        if r.returncode != 0:     # the project's files may be gone; the project name alone is enough for down
            self.log("down:", r.stderr[-400:])
        for cid in project_containers(self.project):
            sh(["docker", "rm", "-f", cid], timeout=120)
        for net in project_networks(self.project):
            sh(["docker", "network", "rm", net], timeout=120)
        return project_containers(self.project) + project_networks(self.project)

    # -- one service
    def cid(self, svc) -> str | None:
        r = self.dc("ps", "-a", "-q", svc, timeout=60)
        ids = r.stdout.split()
        return ids[0] if ids else None

    def exec(self, svc, cmd: str, timeout=600, detach=False, env: dict | None = None,
             user: str | None = None) -> subprocess.CompletedProcess:
        e = [x for k, v in (env or {}).items() for x in ("-e", f"{k}={v}")]
        u = ["-u", user] if user else []
        return self.dc("exec", *(["-d"] if detach else []), "-T", *u, *e, svc, "sh", "-c", cmd, timeout=timeout)

    def cp_in(self, src, svc: str, dst: str, contents: bool = False):
        """docker compose cp; contents: the directory's contents into dst (SRC/.), not the directory itself."""
        self.dc("cp", f"{src}/." if contents else str(src), f"{svc}:{dst}", check=True, timeout=300)

    def cp_out(self, svc: str, src: str, dst: Path) -> bool:
        """docker compose cp out of a service; a stopped or dead container by its id (docker cp reads those too)."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        if self.dc("cp", f"{svc}:{src}", str(dst), timeout=600).returncode == 0:
            return True
        cid = self.cid(svc)
        return bool(cid) and sh(["docker", "cp", f"{cid}:{src}", str(dst)], timeout=600).returncode == 0

    def read(self, svc, path) -> str | None:
        r = self.exec(svc, f"cat {shlex.quote(path)} 2>/dev/null", timeout=60)
        return r.stdout if r.returncode == 0 else None

    def json_out(self, svc, cmd, timeout=600):
        r = self.exec(svc, cmd, timeout=timeout)
        for line in reversed(r.stdout.strip().splitlines()):
            try:
                return json.loads(line)
            except ValueError:
                continue
        return {"error": (r.stderr or r.stdout)[-600:], "rc": r.returncode}

    def cpu_usec(self, svc) -> float | None:
        out = self.read(svc, "/sys/fs/cgroup/cpu.stat")
        m = re.search(r"usage_usec (\d+)", out or "")
        return float(m.group(1)) if m else None

    def cpu_stall_usec(self, svc) -> float | None:
        """cgroup v2 PSI: the total time some task of the container waited for a CPU (cpu.pressure some total)."""
        m = re.search(r"some .*total=(\d+)", self.read(svc, "/sys/fs/cgroup/cpu.pressure") or "")
        return float(m.group(1)) if m else None

    def mem_events(self, svc) -> dict:
        out = self.read(svc, "/sys/fs/cgroup/memory.events") or ""
        return {k: int(v) for k, v in (l.split() for l in out.splitlines() if len(l.split()) == 2)}

    def running(self, svc) -> dict:
        cid = self.cid(svc)
        if not cid:
            return {"running": False, "oom": None}
        r = sh(["docker", "inspect", "-f", "{{.State.Running}} {{.State.OOMKilled}}", cid])
        a = (r.stdout.split() + ["?", "?"])[:2]
        return {"running": a[0] == "true", "oom": a[1] == "true"}
