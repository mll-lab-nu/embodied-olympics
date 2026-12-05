"""The job plan of one apptainer match, made from the Task's own docker-compose.yaml (the source of truth for every
container: image, command, environment, volumes, limits, networks), so that a match under apptainer runs the same
containers with the same settings as under ComposeBackend.

Topology. Every container runs with no network but its own loopback (`--net --network none`). Two containers may
talk when the compose file puts them on a common network (the install-egress networks and `default` aside); the
caller then reaches each port the server listens on through a pair of relays (apptainer_node/relay.py): the server's
relay offers the port as a unix socket in a directory made for that one (server, caller) pair, which the caller
mounts read-only, and the caller's relay offers it again on its own 127.0.0.1. The server's relay dials the service
from an address of its own for each caller (127.0.0.10, .11, ...), and the server's /etc/hosts gives the caller's
service name that address: the world's Host still tells its seats apart by the caller's address (SEAT_HOSTS) and each
metering proxy serves only its own seat (THINK_CLIENT_HOST). A seat's gateway port (18090 + its index) is offered to
that seat's container only. Nothing of another seat is mounted into a seat; the world mounts the egress directory,
where the job controller's allow-listed CONNECT proxies (one per model seat) wait, and each model seat's metering
proxy gets HTTPS_PROXY to its own one.

Steps (each its own resource container: a Slurm job step, or locally a systemd scope pinned with taskset):
  world            the official world (compose `sim`)
  seat_<S>         seat S's container and the sidecars in its pool (the compose services pinned to the seat's cpuset:
                   its practice service), sharing the seat's CPUs and memory as the compose file shares them
  <sidecar>        a seat's sidecar outside its pool (the practice player), with its own limits
  driver_<S>       a model seat's seat driver (the pinned Harbor fork's adapter), linked to the seat by the exec
                   channel; outside the seat's pool, as ComposeBackend runs it outside the seat's containers

Standard library only (PyYAML or `docker compose config` reads the compose file).
"""
from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from framework.run.tasks import size_bytes

KNOWN_PORTS = {"practice": ("PRACTICE_PORT", 8100), "practice_player": ("PRACTICE_PLAYER_PORT", 8200)}
WORLD_PORT = ("RCB_PORT", 8000)
GATEWAY_BASE = 18090                       # core/launch.py: seat i's metering proxy on 18090 + i
EGRESS_BASE = 3128                         # the world's local port of seat i's egress proxy: 3128 + i
SRC_BASE = 10                              # caller addresses 127.0.0.10, .11, ... (127.0.0.1 is each container's own)
POOL_PREFIXES = ("practice", "skill", "onboard", "ctrl")
SEAT_WRITABLE = ("/app", "/logs/agent", "/var/log/ro_practice")   # /app/output lives in /app


class PlanError(RuntimeError):
    pass


# ------------------------------------------------------------------ the compose file
def load_compose(path: Path) -> dict:
    """The compose file as data, its ${...} left as written (we substitute them ourselves): PyYAML when present,
    else `docker compose config --no-interpolate`."""
    try:
        import yaml  # type: ignore  # noqa: PLC0415
        return yaml.safe_load(Path(path).read_text()) or {}
    except ImportError:
        pass
    if shutil.which("docker"):
        r = subprocess.run(["docker", "compose", "-f", str(path), "config", "--no-interpolate", "--format", "json"],
                           capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            return json.loads(r.stdout)
    raise PlanError("reading the task's docker-compose.yaml needs PyYAML (pip install pyyaml) or docker compose")


_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:?[-?])?((?:[^{}]|\$\{[^{}]*\})*)\}")


def subst(v, env: dict):
    """Compose's interpolation: ${VAR}, ${VAR:-default} (unset or empty), ${VAR-default} (unset), nested defaults,
    ${VAR:?message} / ${VAR?message} (unset: PlanError, as compose stops)."""
    if v is None:
        return None
    s = str(v)

    def rep(m):
        name, op, default = m.group(1), m.group(2), m.group(3) or ""
        val = env.get(name)
        if op == ":-":
            return val if val else subst(default, env)
        if op == "-":
            return val if val is not None else subst(default, env)
        if op in (":?", "?"):
            if (not val) if op == ":?" else val is None:
                raise PlanError(f"{name}: {default or 'not set'}")
            return val
        return val or ""
    prev = None
    while prev != s:
        prev = s
        s = _VAR.sub(rep, s)
    return s.replace("$$", "$")


def env_of(svc: dict, env: dict) -> dict:
    """A service's environment with the variables substituted; `KEY: null` takes KEY from the variables (compose:
    from the caller's environment), dropped when unset."""
    raw = svc.get("environment") or {}
    if isinstance(raw, list):
        raw = dict(x.split("=", 1) if "=" in x else (x, None) for x in raw)
    out = {}
    for k, v in raw.items():
        if v is None:
            if env.get(k) not in (None, ""):
                out[k] = str(env[k])
            continue
        out[k] = subst(v, env)
    return out


def command_of(svc: dict) -> list[str]:
    c = svc.get("command")
    if c is None:
        return []
    return [str(x) for x in c] if isinstance(c, list) else shlex.split(str(c))


def networks_of(svc: dict) -> dict:
    n = svc.get("networks") or {}
    if isinstance(n, list):
        return {x: [] for x in n}
    return {k: list((v or {}).get("aliases") or []) for k, v in n.items()}


def gpus_of(svc: dict) -> tuple[int, str]:
    """(GPUs, the device expression) a compose service reserves: deploy.resources.reservations.devices entries with
    capability gpu (device_ids: one each; count: that many; "all": 1), or the short `gpus:` key."""
    n, keys = 0, []
    devs = (((svc.get("deploy") or {}).get("resources") or {}).get("reservations") or {}).get("devices") or []
    for d in devs:
        caps = [c for group in (d.get("capabilities") or []) for c in (group if isinstance(group, list) else [group])]
        if "gpu" not in caps:
            continue
        ids = d.get("device_ids") or []
        cnt = d.get("count")
        n += len(ids) if ids else (1 if cnt in (None, "all") else int(cnt))
        keys += [str(x) for x in ids]
    if not n and svc.get("gpus"):
        g = svc["gpus"]
        n = 1 if g == "all" else int(g)
    return n, ",".join(keys)


def env_file_text(env: dict) -> str:
    """An apptainer --env-file (shell syntax): one KEY='value' a line."""
    return "".join(f"{k}='" + str(v).replace("'", "'\\''") + "'\n" for k, v in sorted(env.items()))


# ------------------------------------------------------------------ the plan
@dataclass
class Container:
    name: str                       # compose service
    role: str                       # world | seat | sidecar | driver
    seat: str | None
    image: str                      # the key of its SIF in `sifs`
    env: dict
    command: list
    workdir: str
    volumes: list                   # [(kind: bind|volume, source, target, ro)]
    networks: dict                  # {network: [aliases]}
    cpus: float
    mem_mb: int
    pids: int
    ports: list = field(default_factory=list)
    pool: bool = False              # in its seat's step
    gpus: int = 0                   # GPUs the compose file gives it (deploy.resources devices with capability gpu)
    gpu_key: str = ""               # which of the seat's GPUs (its device_ids expression): one step = one set
    src: str = ""                   # its caller address (127.0.0.x) in every server it dials
    home: tuple | None = None       # (source, the seat user's home): `--home`


@dataclass
class Bundle:
    job: dict
    files: dict                     # remote relative path -> text
    uploads: dict                   # remote relative dir -> local dir (the task's environment parts)
    world_env: str                  # the world's env file (secret: the seed); written apart, 0600
    probes: dict                    # seat -> probe spec
    containers: dict                # name -> Container
    steps: list                     # the step specs (job["steps"])
    clients: dict                   # (server, client) -> [ports]


def _mb(v, default_mb: int) -> int:
    b = size_bytes(v) if v else None
    return int(b // (1 << 20)) if b else default_mb


OWN_IMAGE = "image:"                # the SIF key of a sidecar's own compose image: "image:<compose image>"


def own_images(task) -> list[str]:
    """The compose images of the task's sidecars that are not the world's (e.g. the practice player's own image,
    sport.toml [devworld.practice_player] image): each needs its SIF under sifs[OWN_IMAGE + image]."""
    comp = load_compose(Path(task.path) / "environment" / "docker-compose.yaml")
    svcs = comp.get("services") or {}
    world = (svcs.get("sim") or {}).get("image")
    seat_svcs = set((task.services or {}).values()) | {"main"}
    return sorted({str(s["image"]) for n, s in svcs.items() if n != "sim" and n not in seat_svcs
                   and not s.get("build") and s.get("image") and s.get("image") != world})


def build(task, plan, *, sifs: dict, entry_kinds: dict, egress: dict, site, video: bool = False,
          adapters: dict | None = None) -> Bundle:
    """The job of one Run. task: TaskView; plan: backends.base.Plan; sifs: {"world": path, "seat": path, per-seat
    "seat:<S>" (an installed seat image), "driver", "image:<ref>" per own_images(task)}; entry_kinds: {seat: oracle | nop | adapter}; egress: {seat:
    [host:port]} for the model seats; adapters: {seat: (driver spec, instruction)} for the model seats."""
    comp_path = Path(task.path) / "environment" / "docker-compose.yaml"
    comp = load_compose(comp_path)
    svcs = {n: s for n, s in (comp.get("services") or {}).items() if n != "main"}
    if "sim" not in svcs:
        raise PlanError("the task's compose has no `sim` service (the official world)")
    vars_ = {"RCB_RENDER_VIDEO": "1" if video else "0", "RCB_BROADCAST": "1" if video else "0",
             "RCB_PLAYER_MODE": "oracle"}
    from .base import host_env  # noqa: PLC0415
    vars_.update(host_env())      # the run host's operator settings (base.HOST_ENV): the world runs --cleanenv
    vars_.update({k: str(v) for k, v in plan.world_env.items()})
    for e in plan.seat_env.values():
        vars_.update({k: str(v) for k, v in e.items()})
    # the reservation's variables (cpusets, the platform seat's CPUs) are the compose file's, as the compose backend
    # passes them: without them the world's RO_PLATFORM_CPUS took the compose default, CPUs of the reference machine
    # outside the slot, and a match with a platform seat refused to start; no reservation: the world
    # container's last N CPUs (base.platform_env)
    vars_.update({k: str(v) for k, v in ((plan.reservation or {}).get("env") or {}).items()})
    from .base import platform_env  # noqa: PLC0415
    vars_.update(platform_env(task, vars_))
    seat_of_svc = {v: s for s, v in task.services.items() if s in plan.entries}
    seats = [s for s in task.seats if s in plan.entries]
    world_seats = [x for x in (env_of(svcs["sim"], vars_).get("RO_SEATS") or ",".join(seats)).split(",") if x]

    # every service: its role and seat
    cont: dict = {}
    for n, s in svcs.items():
        if n == "sim":
            role, seat = "world", None
        elif n in seat_of_svc:
            role, seat = "seat", seat_of_svc[n]
        else:
            seat = next((x for x in seats if n.endswith("_" + x.lower()) and n.split("_")[0] in POOL_PREFIXES), None)
            if seat is None and len(seats) == 1 and n in ("practice", "skill", "onboard", "practice_player"):
                seat = seats[0]
            if seat is None:
                raise PlanError(f"compose service {n!r} is neither the world, a seat nor a seat's sidecar")
            role = "sidecar"
        if s.get("build"):
            image = f"seat:{seat}" if role == "seat" else "seat"
        elif role == "sidecar" and s.get("image") and s.get("image") != svcs["sim"].get("image"):
            image = OWN_IMAGE + str(s["image"])          # a sidecar with an image of its own (the practice player's)
        else:
            image = "world" if role != "seat" else f"seat:{seat}"
        env = env_of(s, vars_)
        if role == "world":           # X1RT 11-03 (core/lend.py): nothing is lent here (a practice service runs in its
            env.pop("RO_LEND_PRACTICE", None)   # seat's pool step, RCB_PRACTICE_CPUS_<seat> below), none to ask back
        vols = []
        for v in s.get("volumes") or []:
            if isinstance(v, dict):
                src, dst, ro = v.get("source"), v.get("target"), bool(v.get("read_only"))
                kind = "bind" if v.get("type") == "bind" else "volume"
            else:
                parts = str(v).split(":")
                src, dst = parts[0], parts[1]
                ro = len(parts) > 2 and "ro" in parts[2].split(",")
                kind = "bind" if src.startswith((".", "/")) else "volume"
            vols.append((kind, src, dst, ro))
        c = Container(name=n, role=role, seat=seat, image=image, env=env, command=command_of(s),
                      workdir=str(s.get("working_dir") or ("/app" if role == "seat" else "/")),
                      volumes=vols, networks=networks_of(s), cpus=float(s.get("cpus") or 1),
                      mem_mb=_mb(s.get("mem_limit"), 4096), pids=int(s.get("pids_limit") or 0))
        if role != "world":                               # the official world never gets a GPU
            c.gpus, c.gpu_key = gpus_of(s)
        cpuset = str(s.get("cpuset") or "")
        c.pool = role == "sidecar" and seat is not None and (f"RCB_POOL_CPUS_{seat}" in cpuset or
                                                             f"RCB_PRACTICE_CPUS_{seat}" in cpuset)
        if role == "world":
            port = int(env.get(WORLD_PORT[0]) or WORLD_PORT[1])
            c.ports = [port] + [GATEWAY_BASE + i for i in range(len(world_seats))]
        elif role == "sidecar":
            base = "practice_player" if n.startswith("practice_player") else n.split("_")[0]
            if base in KNOWN_PORTS:
                var, dflt = KNOWN_PORTS[base]
                c.ports = [int(env.get(var) or dflt)]
        cont[n] = c
    for i, n in enumerate(sorted(x for x in cont if x != "sim")):
        cont[n].src = f"127.0.0.{SRC_BASE + i}"

    # who may call whom: a common network (not the install egress, not `default`)
    def nets(c):
        return {k for k in c.networks if k != "default" and not k.startswith("egress")}
    clients: dict = {}
    for srv in cont.values():
        if not srv.ports:
            continue
        for cli in cont.values():
            if cli is srv or cli.role == "world" or not (nets(srv) & nets(cli)):
                continue
            ports = list(srv.ports)
            if srv.role == "world":                       # a seat's gateway port: that seat's container only
                gw = {GATEWAY_BASE + i: s for i, s in enumerate(world_seats)}
                ports = [p for p in ports if p not in gw or (cli.role == "seat" and gw[p] == cli.seat)]
            if ports:
                clients[(srv.name, cli.name)] = ports
    for cli in cont.values():                             # a caller's ports must not collide
        seen: dict = {}
        for (s, c), ports in clients.items():
            if c != cli.name:
                continue
            for p in ports:
                if p in seen:
                    raise PlanError(f"{cli.name} reaches port {p} on both {seen[p]} and {s}")
                seen[p] = s

    files: dict = {}
    uploads: dict = {}
    nt_dirs = {"eg"}
    binds: dict = {n: [] for n in cont}
    relays: dict = {n: [] for n in cont}
    names_of: dict = {n: {"127.0.0.1": {"localhost", n}} for n in cont}
    for (s, c), ports in clients.items():
        d = f"k/{s}--{c}"
        nt_dirs.add(d)
        binds[s].append(("$NT/" + d, f"/eo/s/{c}", False))          # what the server offers this caller
        binds[c].append(("$NT/" + d, f"/eo/k/{s}", True))           # what the caller reaches of this server
        for p in ports:
            relays[s].append(f"unix:/eo/s/{c}/{p}.sock=tcp:127.0.0.1:{p}@{cont[c].src}")
            relays[c].append(f"tcp:127.0.0.1:{p}=unix:/eo/k/{s}/{p}.sock")
        shared = nets(cont[s]) & nets(cont[c])
        aliases = {s} | {a for net in shared for a in cont[s].networks.get(net, [])}
        names_of[c]["127.0.0.1"] |= aliases
        names_of[s].setdefault(cont[c].src, set()).add(c)
    for c in cont.values():                               # the world knows every caller by its address
        if c.role != "world" and c.src:
            names_of["sim"].setdefault(c.src, set()).add(c.name)

    # the world's egress: one allow-listed proxy per model seat, reached on 127.0.0.1:3128+i
    world = cont["sim"]
    if plan.world_env.get("RO_THINK_RAW"):                # 11-05: the proxies' raw traffic log (core/launch.py)
        world.env["RO_THINK_RAW"] = str(plan.world_env["RO_THINK_RAW"])
    egress_rows = []
    for i, s in enumerate(world_seats):
        if s not in egress:
            continue
        port = EGRESS_BASE + i
        egress_rows.append({"seat": s, "sock": f"eg/egress-{s.lower()}.sock", "allow": sorted(egress[s]),
                            "upstream": site.upstream()})
        relays["sim"].append(f"tcp:127.0.0.1:{port}=unix:/eo/eg/egress-{s.lower()}.sock")
        for var in ("HTTPS_PROXY", "https_proxy"):
            world.env[f"RO_SEAT_ENV_{var}_{s}"] = f"http://127.0.0.1:{port}"
        for var in ("NO_PROXY", "no_proxy"):
            world.env[f"RO_SEAT_ENV_{var}_{s}"] = "localhost,127.0.0.1,sim"
    if egress_rows:
        binds["sim"].append(("$NT/eg", "/eo/eg", True))

    # volumes: the task's directories (uploaded once per Run) and the named volumes (a directory each)
    vol_dirs = set()
    for c in cont.values():
        for kind, src, dst, ro in c.volumes:
            if c.role == "seat" and any(dst == p or dst.startswith(p + "/") for p in SEAT_WRITABLE):
                continue                                  # the backend's own writable path (e.g. /app/output)
            if kind == "bind":
                rel = str(Path(src)).lstrip("./") or "."
                local = (comp_path.parent / src).resolve()
                if not local.exists():
                    raise PlanError(f"{c.name}: volume source {src} missing in the task package")
                uploads[f"task/{rel}"] = local
                binds[c.name].append((f"$R/task/{rel}", dst, ro))
            else:
                vol_dirs.add(src)
                binds[c.name].append((f"$R/vol/{src}", dst, ro))

    # per-container control: relays, hosts, env files
    for n, c in cont.items():
        files[f"ctl/relays/{n}.txt"] = "\n".join(relays[n]) + ("\n" if relays[n] else "")
        files[f"ctl/hosts/{n}"] = "".join(f"{a} {' '.join(sorted(h))}\n" for a, h in sorted(names_of[n].items()))
        if c.role != "world":
            files[f"env/{n}.env"] = env_file_text(c.env)
    world_env = env_file_text(world.env)
    for c in cont.values():                               # nothing secret outside the world's environment
        if c.role != "world":
            for k in ("DUEL_SEED", "RCB_SEED", "RCB_SEED_SALT", "RO_SEAT_CODES"):
                if vars_.get(k) and any(vars_[k] == v for kk, v in c.env.items() if "SEED" in kk or "CODES" in kk):
                    raise PlanError(f"{c.name}'s environment carries {k}: only the world may hold it")

    # the seats: writable paths, the entry, the probe
    user = _agent_user(task.path)
    home = f"/home/{user}" if user and user != "root" else None
    probes, harness, seat_ready, prepare = {}, {}, {}, []
    from . import model_seats as ms  # noqa: PLC0415  (a competition's fixture: `game rules` = Part A + Part B,
    brief = ms.plan_brief(plan, task)      # the text the Runner composed: Plan.brief)
    comp_rules = brief["rules"] if brief is not None else None
    for s in seats:
        svc = task.services[s]
        c = cont[svc]
        kind = entry_kinds[s]
        if comp_rules is not None:
            files[f"seats/{s}/rules/RULES.md"] = comp_rules
            binds[svc].append((f"$R/seats/{s}/rules/RULES.md", ms.SEAT_RULES_PATH, True))
        for p in SEAT_WRITABLE:
            binds[svc].append((f"$R/seats/{s}/fs{p}", p, False))
        if home:
            c.home = (f"$R/seats/{s}/home", home)                 # --home: HOME is the seat user's, as in docker
            prepare.append(_home_cmd(site, sifs[c.image], home, f"$EO_R/seats/{s}/home"))
        if kind == "oracle":
            binds[svc].append((f"$R/seats/{s}/solution", "/solution", False))
            uploads[f"seats/{s}/solution"] = Path(task.path) / "solution"
            harness[s] = {"kind": "builtin", "exit_file": f"seats/{s}/fs/logs/agent/harness_exit.code"}
        elif kind == "adapter":
            nt_dirs.add(f"x/{s.lower()}")
            binds[svc].append((f"$NT/x/{s.lower()}", "/eo/x", False))
            harness[s] = {"kind": "adapter", "exit_file": f"seats/{s}/driver/exit.json"}
        binds[svc].append((f"$R/gate/{s}", "/eo/gate", True))
        seat_ready[s] = f"logs/{svc}/ready"
        mine = {svc} | {x.name for x in cont.values() if x.seat == s}
        gw_other = [GATEWAY_BASE + i for i, x in enumerate(world_seats) if x != s]
        probes[s] = {"others": sorted(n for n in cont if n not in mine and n != "sim"),
                     "world": ["sim", world.ports[0]], "other_ports": gw_other}
        files[f"ctl/probe_{svc}.json"] = json.dumps(probes[s], sort_keys=True)

    # steps
    res = plan.reservation.get("env") or {}
    steps = []

    def needs_of(members):
        """The sockets a step waits for: those of the servers its members call in the steps started before it (a
        server started later is dialled when it is there: the relays connect per call)."""
        earlier = {m for st in steps for m in st["members"]}
        out = []
        for m in members:
            for (srv, cli), ports in clients.items():
                if cli == m and srv in earlier:
                    out += [f"k/{srv}--{cli}/{p}.sock" for p in ports]
        return sorted(set(out))

    def step(name, kind, seat, members, cpus, mem_mb, pids, cpuset, script):
        files[f"steps/{name}.sh"] = script
        # the step's GPUs: the distinct GPUs its members reserve (a seat and its practice share the seat's one)
        sets = {}
        for m in members:
            c = cont.get(m)
            if c is not None and c.gpus:
                sets[c.gpu_key or c.name] = max(sets.get(c.gpu_key or c.name, 0), c.gpus)
        ngpu = sum(sets.values())
        steps.append({"name": name, "kind": kind, "seat": seat, "members": members, "cpus": int(cpus),
                      "mem_mb": int(mem_mb), "pids": int(pids or 0), "cpuset": cpuset or "",
                      "script": f"steps/{name}.sh", "needs": needs_of(members), "gpus": ngpu,
                      "gres": site.gres(ngpu) if ngpu else "",
                      "gpu_devices": res.get(f"RCB_POOL_GPU_{seat}", "") if ngpu and seat else ""})

    step("world", "world", None, ["sim"], max(1, round(world.cpus)), world.mem_mb, world.pids,
         res.get("RCB_SIM_CPUS", ""), _script(site, "world", [world], cont, binds, sifs, clients, entry_kinds))
    for c in cont.values():
        if c.role == "sidecar" and not c.pool:
            step(c.name, "sidecar", c.seat, [c.name], max(1, round(c.cpus)), c.mem_mb, c.pids, "",
                 _script(site, c.name, [c], cont, binds, sifs, clients, entry_kinds))
    for s in seats:
        svc = task.services[s]
        members = [x for x in cont.values() if x.seat == s and x.pool] + [cont[svc]]
        cpus = int(float(task.per_seat.get("cpus") or cont[svc].cpus))
        step(f"seat_{s}", "seat", s, [m.name for m in members], cpus, sum(m.mem_mb for m in members),
             sum(m.pids for m in members), res.get(f"RCB_POOL_CPUS_{s}", ""),
             _script(site, f"seat_{s}", members, cont, binds, sifs, clients, entry_kinds))
    for s, (spec, instruction) in (adapters or {}).items():
        files[f"seats/{s}/driver/spec.json"] = json.dumps(spec, indent=1, sort_keys=True)
        files[f"seats/{s}/driver/instruction.md"] = instruction
        if spec.get("login_check") and spec.get("login_host_dir"):     # a login folder placed on the site by the
            lc = spec["login_check"]                                     # operator: checked on the node first
            prepare.append(login_check_cmd(s, spec["login_host_dir"], lc.get("files") or [], lc.get("required") or []))
        step(f"driver_{s}", "driver", s, [], 1, 2048, 256, "", _driver_script(site, s, sifs, spec.get("login_host_dir")))
        steps[-1]["needs"] = [f"x/{s.lower()}/exec.sock"]

    files["ctl/README"] = "the job controller and the containers' entries (framework/backends/apptainer_node)\n"
    job = {"schema": "eo-apptainer-job/1", "slug": plan.run_dir.parent.name[:24] + "-" + plan.run_dir.name,
           "scheduler": site.scheduler, "local_limits": site.local_limits(), "node_tmp": site.node_tmp,
           "apptainer": site.apptainer, "nt_dirs": sorted(nt_dirs) + [f"work/{n}" for n in cont]
           + [f"work/driver_{s}" for s in (adapters or {})],
           "egress": egress_rows, "prepare": prepare, "steps": steps, "harness": harness, "seat_ready": seat_ready,
           "world_final": "world_data/final.json", "world_step": "world",
           "srun_extra": list(site.slurm.get("srun_extra") or []), "srun_mem": site.slurm_memory(),
           "cpu_bind": site.slurm.get("cpu_bind", "cores") if site.cgroup() or site.scheduler == "slurm" else "",
           "ready_timeout_s": 900, "job_end_margin_s": 600, "vol_dirs": sorted(vol_dirs)}
    return Bundle(job=job, files=files, uploads=uploads, world_env=world_env, probes=probes, containers=cont,
                  steps=steps, clients=clients)


def _agent_user(task_dir) -> str | None:
    from . import model_seats as ms  # noqa: PLC0415
    return ms.agent_user(Path(task_dir))


def _home_cmd(site, sif: str, home: str, dest: str) -> str:
    """The seat user's home as the image has it (the harness a seat image was installed with lives there), copied
    into the seat's writable home before the seat starts."""
    return (f"mkdir -p {dest} && {site.apptainer} exec --containall --cleanenv --net --network none {shlex.quote(sif)} "
            f"tar -C {home} -cf - . 2>/dev/null | tar -C {dest} -xf - --no-same-owner 2>/dev/null; true")


def _apptainer(site, c: Container, binds: list, sif: str, extra=()) -> list[str]:
    a = [site.apptainer, "exec", "--containall", "--cleanenv", "--net", "--network", "none",
         "--workdir", f"$NT/work/{c.name}", "--pwd", c.workdir]
    a += ["--env-file", "$NT/world.env" if c.role == "world" else f"$R/env/{c.name}.env"]
    if c.home:
        a += ["--home", f"{c.home[0]}:{c.home[1]}"]
    for src, dst, ro in binds:
        a += ["-B", f"{src}:{dst}" + (":ro" if ro else "")]
    a += ["-B", f"$R/ctl:/eo/ctl:ro", "-B", f"$R/ctl/hosts/{c.name}:/etc/hosts:ro", "-B", f"$R/logs/{c.name}:/eo/log"]
    if c.role == "world":
        a += ["-B", "$R/mgmt:/eo/mgmt", "-B", "$R/world_data:/data"]    # the world's /data: its report, read live
    if c.role == "seat":
        a += ["--writable-tmpfs"]
    if c.gpus:                                            # the host's driver and nvidia-smi; with nvccli only the
        a += ["--nvccli" if site.gpu_isolation() == "nvccli" else "--nv"]   # step's GPU / MIG instance (gpu_env)
    return a + list(extra) + [sif]


GPU_ENV = ('[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" '
           'SINGULARITYENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; true')

# isolation nvccli (Site.gpu_isolation): nvidia-container-cli gives the container the devices in NVIDIA_VISIBLE_DEVICES
# (read from apptainer's own environment, never the container's) and nothing else: the step's GPU(s) / MIG
# instance(s) the controller or the scheduler put in CUDA_VISIBLE_DEVICES; every GPU of the node only for a step
# without a reservation. Inside, CUDA_VISIBLE_DEVICES names the same devices: UUIDs as they are, indices renumbered
# from 0 (the container's own numbering). Capabilities: compute, utility (nvidia-smi) and graphics (EGL rendering
# with the image's glvnd loader).
GPU_ENV_NVCCLI = (
    'if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then export NVIDIA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; '
    'case "$CUDA_VISIBLE_DEVICES" in *GPU-*|*MIG-*) v="$CUDA_VISIBLE_DEVICES" ;; '
    '*) v=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, \'{for (i = 0; i < NF; i++) printf "%s%d", (i ? "," : ""), i}\') ;; '
    'esac; export APPTAINERENV_CUDA_VISIBLE_DEVICES="$v" SINGULARITYENV_CUDA_VISIBLE_DEVICES="$v"; '
    'else export NVIDIA_VISIBLE_DEVICES=all; fi; export NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics')


def gpu_env(site) -> str:
    """The step script's line that hands the step's GPU(s) to its GPU containers (Site.gpu_isolation)."""
    return GPU_ENV_NVCCLI if site.gpu_isolation() == "nvccli" else GPU_ENV


def _q(x: str) -> str:
    """Shell-quote, leaving $R / $NT for the step's shell to expand."""
    if x.startswith(("$R/", "$NT/")) or x in ("$R", "$NT"):
        return '"' + x + '"'
    if ":" in x and x.split(":", 1)[0].startswith(("$R/", "$NT/")):
        return '"' + x + '"'
    return shlex.quote(x)


def _script(site, name: str, members: list, cont: dict, binds: dict, sifs: dict, clients: dict,
            entry_kinds: dict) -> str:
    """One step's script: its resources recorded (stepinfo.py), its background members started (each waits for the
    sockets of the members it calls), its last member in the foreground (the seat, or the step's only container)."""
    lines = ["#!/bin/bash", f"# step {name}: {', '.join(m.name for m in members)} (generated by ApptainerBackend)",
             "set -u", 'R=$EO_R; NT=$EO_NT',
             f'{site.python} "$R/ctl/stepinfo.py" > "$R/status/res_{name}.json" 2>/dev/null']
    if any(m.gpus for m in members):                      # the step's GPU (Slurm / the controller set it) into the
        lines.append(gpu_env(site))                       # containers, which start with a clean environment
    names = {m.name for m in members}
    for i, m in enumerate(members):
        for (srv, cli), ports in clients.items():
            if cli == m.name and srv in names:
                for p in ports:
                    lines.append(f'for i in $(seq 1 600); do [ -S "$NT/k/{srv}--{cli}/{p}.sock" ] && break; '
                                 f'sleep 0.2; done')
        sif = sifs[m.image]
        if m.role == "seat":
            argv = ["bash", "/eo/ctl/seat_entry.sh", m.name, entry_kinds[m.seat]] + (["gpu"] if m.gpus else [])
        else:
            argv = ["bash", "/eo/ctl/entry.sh", m.name] + (["--mgmt"] if m.role == "world" else []) + ["--"] + \
                (m.command or ["sleep", "infinity"])
        cmd = " ".join(_q(x) for x in _apptainer(site, m, binds[m.name], sif) + argv)
        last = i == len(members) - 1
        lines.append(("exec " if last else "") + cmd + ("" if last else " &"))
    return "\n".join(lines) + "\n"


def login_check_cmd(seat: str, login: str, files: list, required: list) -> str:
    """A bash check of a login folder the operator placed on the site (players/credentials.py remote_login_dir), run
    on the node before any seat starts (a `prepare` command of the job) and on the submit side before the match
    (apptainer.remote_login_problem): the folder exists, holds the vendor's required login files, and neither the
    folder nor any login file in it can be read by its group or other users (framework/run/credperm.py's rule;
    EO_ALLOW_OPEN_SECRETS=1 skips the modes). On failure it prints one sentence and exits 1. Paths and modes only."""
    q = shlex.quote
    lines = [f'd={q(login)}; at="seat {seat}: login folder $d on $(hostname)"',
             '[ -d "$d" ] || { echo "$at is missing: place the vendor login there before the match '
             '(remote_login_dir in the credentials file)"; exit 1; }']
    for rel in required:
        lines.append(f'[ -e "$d"/{q(rel)} ] || {{ echo "$at has no {rel}: log in again and place the folder there"; '
                     'exit 1; }')
    lines += ['[ "${EO_ALLOW_OPEN_SECRETS:-}" = 1 ] && exit 0',
              'm=$(stat -L -c %a "$d" 2>/dev/null) || { echo "$at: its mode could not be read"; exit 1; }',
              '[ $((8#$m & 8#077)) -eq 0 ] || { echo "$at has mode $m (its group or other users can open it): '
              'chmod -R go-rwx $d"; exit 1; }']
    if files:
        lines += ["o=$(find -L " + " ".join(f'"$d"/{q(rel)}' for rel in files)
                  + " -type f -perm /077 2>/dev/null | head -n 1)",
                  '[ -z "$o" ] || { echo "$at holds a login file its group or other users can read ($o): '
                  'chmod -R go-rwx $d"; exit 1; }']
    return "\n".join(lines) + "\n"


def _driver_script(site, seat: str, sifs: dict, login: str | None = None) -> str:
    """A model seat's seat driver (framework/backends/seat_driver.py under the pinned Harbor fork) in its own step:
    no network; the seat reached only through the exec channel; told to run by the platform's start (the gate).
    `login`: the user's subscription login directory on the node (players/credentials.py login_dir), bound read-only
    at /eo/login for the adapter to copy into its seat (never into the Run's files)."""
    a = [site.apptainer, "exec", "--containall", "--cleanenv", "--net", "--network", "none",
         "--workdir", f"$NT/work/driver_{seat}", "--pwd", "/eo/repo",
         "--env", "PYTHONPATH=/eo/repo", "--env", "PYTHONUNBUFFERED=1", "--env", "PYTHONDONTWRITEBYTECODE=1",
         "-B", f"$R/repo:/eo/repo:ro", "-B", f"$NT/x/{seat.lower()}:/eo/x:ro", "-B", f"$R/gate/{seat}:/eo/gate:ro",
         "-B", f"$R/seats/{seat}/driver:/eo/status", "-B", f"$R/seats/{seat}/agent_host:/eo/logs",
         *(["-B", f"{login}:/eo/login:ro"] if login else []), sifs["driver"]]
    run = (f"(while [ ! -e /eo/gate/go ] && [ ! -e /eo/gate/no ]; do sleep 0.5; done; "
           f"[ -e /eo/gate/go ] && echo run) | python3 -m framework.backends.seat_driver /eo/status/spec.json")
    return "\n".join(["#!/bin/bash", f"# step driver_{seat}: the seat driver of seat {seat}", "set -u",
                      'R=$EO_R; NT=$EO_NT',
                      f'{site.python} "$R/ctl/stepinfo.py" > "$R/status/res_driver_{seat}.json" 2>/dev/null',
                      "exec " + " ".join(_q(x) for x in a) + " bash -c " + shlex.quote(run)]) + "\n"
