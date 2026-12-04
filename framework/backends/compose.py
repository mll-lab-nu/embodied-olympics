"""ComposeBackend: the task's compose stack run by the framework itself (the second backend,
taking in the execution code tools/live.py, tools/offline_eval.py and tools/conformance.py had each grown).

One compose project per Run (eo-<run slug>), the task's docker-compose.yaml plus an override: Harbor's idle `main`
disabled, the seat images built from their context and tagged by content, every seat's containers pinned to the seat's
reserved cpuset (the per-seat pool; the world to its own), the seats' anonymous codes passed to the Host
(RO_SEAT_CODES). The compose variables (the seed among them) are passed in the process environment, never written to a
file. Entries: the built-in reference player (solution/solve.sh, as Harbor's oracle agent does) or nothing (nop), and
every entry with one of our seat adapters (players/harnesses, listed in players/adapters.toml), each run by a
seat driver under the pinned Harbor fork's interpreter with HarborBackend's seat contract (model_seats.py: non-root
harness, install-time egress cut before the match, per-seat credentials by file, the metering proxy the only way out).

Lifecycle: provision = images, `up` (built-in entries only: network-lean, no egress, no internet; with an adapter seat:
the task's networks, the seats' credentials from their files), the carry-in snapshot loaded into each seat and verified
by digest, the adapters' harnesses installed, the install-time egress cut and every seat checked to be on internal
networks only; start = each seat's entry launched (its exit is an event: the seat container lives on until the match is
over plus the grace period; a persistent Run: then the world alone until its broadcast video is ready); wait = the
world's final.json (graded_ready), the world dying, or the wall cap (the Host's
own, from t0; this backend's fallback a margin later ends the match through the management channel, SIGUSR2), then
the grace period, then every seat reclaimed whatever its harness does (a harness still running is an event); collect =
the world's /data, every seat's /app/output and harness logs, the carry-out snapshots from the stopped seats; release =
delivered resources from `docker inspect`, then down -v by project name, leftovers removed, the pool reservation freed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path

from framework.run import alloc, canon, carry, entries as entmod, ids, stop
from framework.run.tasks import size_text
from . import docker as dk
from . import model_seats as ms
from . import base
from . import crash_files
from .base import Backend, BackendError, EventLog, Plan, giveback_extension_s

FORBIDDEN_CLEAR = {"/", "/usr", "/bin", "/sbin", "/etc", "/lib", "/lib64", "/var", "/opt", "/srv", "/data", "/proc",
                   "/sys", "/dev", "/boot", "/tmp", "/app", "/home"}
POLL_S = 3.0
# the built-in nop's whole harness: open the seat's session (players/harnesses/seat_session.py SESSION_COMMAND), then
# nothing. Before, it never opened one, so every Run with a nop was void (platform/no_session, R-NOSESSION)
NOP_SESSION = "python3 -m ro_client --session > /logs/agent/nop_session.txt 2>&1"


def _say(*a) -> None:
    """The backend's default log line: runner.say (a write error to a closed terminal or pipe is dropped)."""
    from framework.run.runner import say  # noqa: PLC0415
    say(*a)

def project_name(run_id: str) -> str:
    fx, n = ids.parse_run_id(run_id)
    return f"eo-{dk.slug(fx, 40)}-r{n}"


WALL_CAP_MARGIN_S = float(os.environ.get("EO_WALL_CAP_MARGIN_S", 300))   # the fallback, after the Host's own cap


class ComposeHandle:
    def __init__(self, plan: Plan, project: dk.ComposeProject, events: EventLog):
        self.plan, self.p, self.events = plan, project, events
        self.seat_svc = dict(plan.task.services)
        self.homes: dict = {}
        self.owners: dict = {}                    # seat -> "uid:gid" of the seat image's user (non-root seats)
        self.started = None
        self.watch = None
        self.watch_stop = threading.Event()
        self.harness_done: dict = {}
        self.ended = None
        self.images: dict = {}
        self.inspected: dict = {}
        self.released = False
        self.numeric: dict = {}
        self.adapters: dict = {}                  # seat -> EntryView of the seats run by a seat driver
        self.drivers: dict = {}                   # seat -> model_seats.Driver
        self.cred_sources: dict = {}              # seat -> [{"var", "to", "file", "from"}] (names and paths only)
        self.cred_found: dict = {}                # exported name -> found
        self.cut: dict = {}                       # seat -> [install networks cut]
        self.reclaimed = False
        self.tail = None                          # base.GatewayTail: the live gateway logs (the integrity monitor)
        self.ckpt = None                          # framework.ckpt.Watcher: the controller snapshots


class ComposeBackend(Backend):
    kind = "compose"
    version = "compose-backend 0.2.0"

    def __init__(self, backend_id: str | None = None, keep: bool = False, lean: bool = True, video: bool = False,
                 log=None, certification: str | None = None, env_file: str | None = None,
                 credentials: list | None = None):
        """env_file: the credentials file each adapter seat's declared variables are read from (seat-scoped);
        credentials: [{"seat", "var", "file", "from"}] per seat (eo run --credential SEAT:VAR=FILE[:VARIABLE]).
        Only paths and names are kept: docker compose gets the values from the files (docker.CRED_LOADER)."""
        super().__init__(backend_id=backend_id, certification=certification)
        self.keep, self.lean_net, self.video = keep, lean, video
        self.env_file = env_file
        self.credentials = list(credentials or [])
        self.log = log or (lambda *a: _say("[compose]", *a))   # a dead terminal or pipe never breaks a cleanup

    # ------------------------------------------------------------------ capabilities and check
    def capabilities(self) -> dict:
        cores = alloc.PA.topology()
        gpus = alloc.PA.gpus()
        from framework.run import admission  # noqa: PLC0415
        mem = _mem_total()
        nets = self.free_networks()
        return {"schema": "eo-backend-capability/1", "backend_id": self.backend_id, "kind": "compose",
                "version": self.version,
                "hosts": [{"name": admission.hostname(), "physical_cores": len(cores), "reserved_cores": 0,
                           "memory": size_text(mem) or "0GiB", "gpus": [g["index"] for g in gpus],
                           "cpu_model": admission.cpu_model()}],
                "certification": {"id": self.certification, "suites": [], "passed_at": None},
                "capabilities": {
                    "max_seats": 16,
                    "topology": {"world": 1, "gateway": "per_seat_identity", "practice_sidecar": "per_seat"},
                    "isolation": {"seat_network": "isolated", "cross_seat": "deny", "egress_after_install": "cut"},
                    "cpu": {"whole_cores": True, "cpuset": True, "smt_share": False},
                    "memory": {"pool": "per_container"},
                    "gpu": {"exclusive_per_seat": True, "max_per_match": len(gpus)},
                    "network": {"networks_per_match": "2n+1 with an adapter seat (each seat's install egress, the "
                                                      "world's gateway route); n+1 for built-in entries only",
                                "address_pool_free": nets if nets is not None else 0},
                    "snapshot": {"supported": True,
                                 "method": "docker cp of the stopped seat, deterministic tar; over the quota: "
                                           "carry_nothing (no disk limit on these hosts)",
                                 "max_size": size_text(carry.cap_bytes())},
                    "seat_auth": "address",
                    "events": ["container_start", "container_exit", "oom_kill", "harness_install", "egress_cut",
                               "harness_start", "harness_exit", "harness_reclaimed", "carry_in_loaded", "series_feed", "match_start",
                               "match_end", "seat_reclaimed", "fault_injected", "cleanup"],
                    "collect": True, "long_running_harness": True, "safeguards": dict(self.SAFEGUARDS),
                    "service_guarantees": base.declared_service_guarantees("compose")}}

    def launchable(self, entry) -> str | None:
        if entry.builtin and str(entry.player.get("agent_import_path") or
                                 (entry.record["harness"]["adapter"] or {}).get("ref")) in ("oracle", "nop", "controller"):
            return None                      # controller: a frozen controller snapshot (framework/ckpt/replay.py)
        if ms.is_adapter(entry):
            return None                      # one of our seat adapters, in a seat driver (model_seats.py)
        return "ComposeBackend launches the built-in entries and the seat adapters of players/harnesses only"

    def check(self, run_id, request, entries, reserve=True, task=None, mode="official", carry_in=None) -> dict:
        """The base pre-start check, plus for the seats run by a seat driver: the adapters' runtime (the pinned Harbor
        fork), the seat's declaration in task.toml, and its credentials (files readable, a per-seat slot in the
        task's compose, every variable the seat's gateway reads present and non-empty: model_seats.required_credentials;
        names only). None of these is waived in dev mode: a
        seat that cannot install or reach its model cannot play."""
        rows = []
        adapters = {s: ev for s, ev in entries.items() if ms.is_adapter(ev)}
        if adapters:
            rows.append(ms.runtime_row())
            seats = ms.task_seats(task.path) if task is not None else {}
            comp = task.path / "environment" / "docker-compose.yaml" if task is not None else None
            text = comp.read_text() if comp is not None and comp.is_file() else ""
            for s, ev in adapters.items():
                if task is not None:
                    rows.append({"name": f"seat_spec.{s}", "need": "task.toml [[seats]] declares the seat",
                                 "offer": "yes" if s in seats else "no [[seats]] entry", "ok": s in seats})
                src = ms.credential_sources(s, ev, self.env_file, self.credentials)
                rows.append(ms.credential_row(s, ev, text, src))
        ok = all(r["ok"] for r in rows)
        pre = super().check(run_id, request, entries, reserve=reserve and ok, task=task, mode=mode,
                            carry_in=carry_in)
        pre["checks"] += rows          # network capacity is never waived (decided 10-21): refuse, the Runner retries
        if base.verdict_of(pre["checks"], mode) == "refuse":      # the one waiver rule (base.WAIVABLE_CATEGORIES)
            if pre.get("reservation"):
                alloc.release(pre["reservation"]["key"])
            pre["result"], pre["reservation"] = "refuse", None
        return pre

    def free_networks(self) -> int | None:
        return dk.free_networks()

    def networks_needed(self, request: dict, entries: dict, task=None) -> int:
        """Built-in entries only: the network-lean stack (docker.ComposeProject.lean drops `default` and the install
        egress networks), so the check asks for the seat networks it really creates; with an adapter seat (or lean
        off) every network of the Task's compose, 2n+1. Never waived either way (#272, #273)."""
        if not self.lean_net or any(ms.is_adapter(ev) for ev in entries.values()):
            return int(request["networks"])
        try:                     # the compose's top-level `networks:` keys (standard library only, as the Runner)
            text = (task.path / "environment" / "docker-compose.yaml").read_text()
        except (AttributeError, OSError):         # no task at hand, no package yet: one network per seat
            return int(request["seats"])
        names, inside = [], False
        for line in text.splitlines():
            if line and not line[0].isspace() and not line.lstrip().startswith("#"):
                inside = line.rstrip().startswith("networks:")
            elif inside and re.match(r"^  [A-Za-z0-9_.-]+:", line):
                names.append(line.strip().split(":", 1)[0])
        lean = [n for n in names if n != "default" and not n.startswith("egress")]
        return len(lean) if names else int(request["seats"])

    # ------------------------------------------------------------------ provision
    def provision(self, plan: Plan) -> ComposeHandle:
        task = plan.task
        events = EventLog(plan.run_dir / "platform" / "events.jsonl")
        env = self._env(plan)
        pdir = plan.run_dir / "platform" / "compose"
        proj = dk.ComposeProject(project_name(plan.run_id), task.path / "environment",
                                 task.path / "environment" / "docker-compose.yaml", pdir, env, env_file=False,
                                 log=self.log, image_prefix="eo-seat", task_name=task.key)
        h = ComposeHandle(plan, proj, events)
        h.adapters = {s: ev for s, ev in plan.entries.items() if ms.is_adapter(ev)}
        try:
            proj.prepare(extra=self._extra(plan))
            for svc, tag in proj.built.items():
                h.images[svc] = dk.image_identity(tag)
            for n, s in proj.services.items():
                if s.get("image") and n not in proj.built:
                    h.images[n] = dk.image_identity(s["image"])
            self._check_lock(plan, h)
            if self.lean_net and not h.adapters:
                proj.lean()
            self._watch_events(h)
            h.cred_found = proj.up(lean_on_pool=not h.adapters, secrets=self._secrets(h)) or {}
            for c in dk.inspect(dk.project_containers(proj.project)):
                events.add("container_start", service=_svc_of(c), id=c.get("Id", "")[:12])
            if h.adapters:
                self._credentials_found(h)
            for s in plan.entries:
                h.homes[s] = self._home(h, s)
            h.numeric = self._world_probe(h)
            self._gpu_check(h)                   # before anything of the entrant: each GPU seat reaches its GPU only
            for s in plan.entries:               # the platform's log dir (Harbor makes it so too): a carried harness
                h.p.exec(h.seat_svc[s], "mkdir -p /logs/agent && chmod 777 /logs/agent", timeout=120, user="root")
            for s, c in plan.carry_in.items():   # state dir may live under it
                self._load_carry(h, s, c)
            for s, d in plan.series_feed.items():     # persistent: the previous match's feed (outside the carried paths)
                self._series_feed(h, s, d)
            self._competition_rules(h)
            if h.adapters:
                self._install(h)
            self._cut(h)
            if plan.options.get("probe_isolation"):
                self._probe(h)
            return h
        except BaseException:          # also an operator stop during the minutes of a harness install: never a stack
            self.release(h)            # or a seat driver left behind (the Runner has no handle to release)
            raise

    def _competition_rules(self, h: ComposeHandle) -> None:
        """A fixture of a competition (the Runner's option `competition`): every seat's `game rules` file becomes the
        Task's rules (Part A) followed by the competition's (Part B): the text the Runner composed (Plan.brief,
        model_seats.seat_brief); ad hoc: unchanged."""
        brief = ms.plan_brief(h.plan)
        if brief is None:
            return
        text = brief["rules"]
        f = h.plan.run_dir / "platform" / "RULES.md"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        for s in h.plan.entries:
            h.p.cp_in(f, h.seat_svc[s], ms.SEAT_RULES_PATH)
            h.p.exec(h.seat_svc[s], f"chmod 644 {ms.SEAT_RULES_PATH}", timeout=60, user="root")
        h.events.add("competition_rules", seats=sorted(h.plan.entries),
                     digest="sha256:" + hashlib.sha256(text.encode()).hexdigest())

    # ------------------------------------------------------------------ adapter seats (model_seats.py)
    def _secrets(self, h: ComposeHandle) -> list:
        """The adapter seats' credentials as [(file, variable, exported <VAR>_<seat>)] for `up` (names and paths)."""
        env_file = self.env_file or h.plan.options.get("env_file")
        h.cred_sources = {s: ms.credential_sources(s, ev, env_file, self.credentials) for s, ev in h.adapters.items()}
        return ms.secrets_of(h.cred_sources)

    def _credentials_found(self, h: ComposeHandle) -> None:
        canon.write_json(h.plan.run_dir / "platform" / "credentials.json",
                         ms.credentials_record(h.cred_sources, h.cred_found))
        ms.check_found(h.cred_sources, h.cred_found, h.adapters)    # every variable the seat's gateway reads

    def _install(self, h: ComposeHandle) -> None:
        """Every adapter seat's harness installed at once (Harbor sets the seats up concurrently), each by its seat
        driver while the seat still has its install-time egress: system packages as root, the harness as the task's
        agent user. A failed install is a BackendError (the Run's provisioning failed)."""
        plan, task = h.plan, h.plan.task
        py = ms.adapter_python()
        if not py:
            raise BackendError("harness install: no interpreter of the pinned Harbor fork for the seat adapters "
                               "(set HARBOR or EO_ADAPTER_PYTHON)")
        seats, user = ms.task_seats(task.path), ms.agent_user(task.path)
        extra = plan.options.get("seat_kwargs") or {}
        for s, ev in h.adapters.items():
            more = {**ms.account_kwargs(ev), **dict(extra.get(s) or {})}   # the user's account (as on Harbor)
            if plan.carry_out:                   # persistent: the Entry's resume policy (none | last), as on Harbor
                more.setdefault("resume", entmod.resume_policy(ev))
            svc = h.seat_svc[s]
            h.p.exec(svc, "mkdir -p /logs/agent && chmod 777 /logs/agent", timeout=120, user="root")
            d = plan.run_dir / "platform" / "seats" / s
            d.mkdir(parents=True, exist_ok=True)
            brief = ms.plan_brief(plan)        # a competition's fixture: the instruction the Runner composed
            (d / "instruction.md").write_text(brief["instruction"][s] if brief is not None else
                                              ms.instruction(task.path, seats.get(s) or {}))
            spec = {"seat": s, "container": h.p.cid(svc), "service": svc, "user": user,
                    "import_path": ms.import_path(ev), "model_name": ev.player.get("model") or None,
                    "kwargs": ms.adapter_kwargs(ev, seats.get(s) or {}, task.path, more),
                    "instruction_file": str(d / "instruction.md"), "logs_dir": str(d / "agent_host"),
                    "status_dir": str(d), "setup_timeout_s": ms.setup_timeout_s(),
                    "session_id": f"{h.p.project}__seat_{s}"}
            h.drivers[s] = ms.spawn(py, spec, d)
        self.log(f"installing the harness of seat(s) {', '.join(h.drivers)} (install-time egress)")
        setups = ms.await_setup(h.drivers, ms.setup_timeout_s() + 120, check=stop.check)
        for s, st in setups.items():
            agent = st.get("agent") or {}
            h.events.add("harness_install", at=ids.epoch_of(st.get("finished_at")), seat=s,
                         started=st.get("started_at"), finished=st.get("finished_at"), harness=agent.get("name"),
                         version=agent.get("version"))

    def _cut(self, h: ComposeHandle) -> None:
        """Every seat off its install-time networks (event egress_cut); with an adapter seat, every container of every
        seat group then checked to be on internal networks only (the world's metering proxy is the way out)."""
        task = h.plan.task
        nets = {s: (sp or {}).get("setup_networks") or [] for s, sp in ms.task_seats(task.path).items()}
        seats = {s: h.p.cid(h.seat_svc[s]) for s in h.plan.entries}
        groups = {s: [c for c in (h.p.cid(g) for g in _seat_group(task, s)) if c] for s in h.plan.entries} \
            if h.adapters else {}
        h.cut = ms.cut_setup_networks(h.p.project, {s: c for s, c in seats.items() if c}, groups,
                                      {s: nets.get(s) or [] for s in h.plan.entries}, h.events)

    def _world_probe(self, h: ComposeHandle) -> dict:
        """The world's numeric stack as it runs (framework/run/fingerprint.py WORLD_PROBE): replay conditions."""
        from framework.run import fingerprint  # noqa: PLC0415
        r = dk.sh(["docker", "exec", h.p.cid("sim"), "python3", "-c", fingerprint.WORLD_PROBE], timeout=120)
        try:
            out = json.loads((r.stdout or "").strip().splitlines()[-1])
        except (ValueError, IndexError):
            out = {"error": (r.stderr or r.stdout or "")[-300:]}
        canon.write_json(h.plan.run_dir / "platform" / "world_runtime.json", out)
        return out

    def _gpu_check(self, h: ComposeHandle) -> dict:
        """Each GPU seat's probe (apptainer_node/gpu_probe.py, run inside the seat container before anything of the
        entrant): nvidia-smi, the driver, PyTorch, and every GPU / MIG instance the seat can create a
        CUDA context on (`usable`). The NVIDIA runtime gives the container only the device(s) of its compose
        device_ids (RCB_POOL_GPU_<seat>, a MIG UUID on a MIG card); a seat that can compute on more than it was given
        could use another seat's GPU: the Run's provisioning failed (BackendError). platform/gpu.json keeps it."""
        probe = (Path(__file__).resolve().parent / "apptainer_node" / "gpu_probe.py").read_text()
        out, bad = {}, []
        for s in h.plan.entries:
            cid = h.p.cid(h.seat_svc[s])
            res = _container_resources(next(iter(dk.inspect([cid])), None)) if cid else {}
            if not res.get("gpu"):
                continue
            r = dk.sh(["docker", "exec", "-i", cid, "python3", "-"], input=probe, timeout=900)
            try:
                got = json.loads((r.stdout or "").strip().splitlines()[-1])
            except (ValueError, IndexError):
                got = {"error": (r.stderr or r.stdout or "")[-300:]}
            use = got.get("usable")
            n = None if res["gpu"] == "all" else len([x for x in res["gpu"].split(",") if x])
            got["isolation"] = {"mode": "docker", "reserved": res["gpu"], "usable": use}
            if use is not None and n is not None and len(use) > n:
                bad.append(f"seat {s}: can use {len(use)} GPU device(s), {n} reserved ({res['gpu']}): {', '.join(use)}")
            out[s] = got
        if out:
            canon.write_json(h.plan.run_dir / "platform" / "gpu.json", out)
            h.events.add("gpu_probe", ok=not bad, isolation="docker", seats={
                s: {"usable": v.get("usable"), "reserved": v["isolation"]["reserved"]} for s, v in out.items()})
        if bad:
            raise BackendError("GPU check failed: " + " | ".join(bad))
        return out

    def _probe(self, h: ComposeHandle) -> dict:
        from .base import isolation_probe  # noqa: PLC0415

        def ex(seat, argv):
            r = dk.sh(["docker", "exec", h.p.cid(h.seat_svc[seat]), *argv], timeout=120)
            return r.stdout
        res = isolation_probe(ex, {s: h.seat_svc[s] for s in h.plan.entries}, list(h.p.services),
                              groups={s: _seat_group(h.plan.task, s) for s in h.plan.entries})
        canon.write_json(h.plan.run_dir / "platform" / "isolation.json", res)
        h.events.add("isolation_probe", ok=all(v.get("ok") for v in res.values()))
        return res

    def _env(self, plan: Plan) -> dict:
        env = {"RCB_RENDER_VIDEO": "1" if self.video else "0", "RCB_BROADCAST": "1" if self.video else "0",
               "RCB_PLAYER_MODE": "oracle"}
        from .base import host_env  # noqa: PLC0415
        env.update(host_env())                        # the run host's operator settings (base.HOST_ENV)
        env.update(plan.world_env)
        for s, e in plan.seat_env.items():
            env.update(e)
        env.update(plan.reservation.get("env") or {})
        from .base import platform_env  # noqa: PLC0415   (no reservation: the world's last N CPUs, never the default)
        env.update(platform_env(plan.task, env))
        return {k: str(v) for k, v in env.items()}

    def _extra(self, plan: Plan) -> dict:
        """Per-service additions: the seats' codes and the continuity to the Host, and every container of a seat
        (and the world) pinned to the reserved cpuset when the task's compose does not pin them itself (no [pool])."""
        task = plan.task
        res = plan.reservation.get("env") or {}
        extra = {"sim": {"environment": {"RO_SEAT_CODES": plan.world_env.get("RO_SEAT_CODES", ""),
                                         "RO_CONTINUITY": plan.world_env.get("RO_CONTINUITY", "")}}}
        if plan.world_env.get("RO_THINK_RAW"):         # 11-05: the proxies' raw traffic log (core/launch.py)
            extra["sim"]["environment"]["RO_THINK_RAW"] = plan.world_env["RO_THINK_RAW"]
        if not task.pool and res:
            if res.get("RCB_SIM_CPUS"):
                extra["sim"]["cpuset"] = res["RCB_SIM_CPUS"]
            for s in task.seats:
                cs = res.get(f"RCB_POOL_CPUS_{s}")
                if not cs:
                    continue
                for svc in _seat_group(task, s):
                    extra.setdefault(svc, {})["cpuset"] = cs
        return extra

    def _check_lock(self, plan: Plan, h: ComposeHandle) -> None:
        """At the start, the images must be the ones the Task release locks (a stub lock locks none: recorded)."""
        from .base import digest_matches  # noqa: PLC0415
        lock = (plan.task.lock or {}).get("artifacts") or {}
        if plan.task.lock.get("stub"):
            return

        def ok(want, ident):
            return any(digest_matches(want, x) for x in [ident.get("id"), *(ident.get("repo_digests") or [])] if x)
        want_world = (lock.get("official_runtime") or {}).get("digest")
        if want_world and not ok(want_world, h.images.get("sim") or {}):
            raise BackendError(f"the official world image is not the locked one ({want_world})")
        want_seat = (lock.get("seat_runtime") or {}).get("digest")
        if str((lock.get("seat_runtime") or {}).get("ref") or "").startswith("build:"):
            want_seat = None                  # locked as its build context (the Task package's own check covers it)
        seats = [v for k, v in h.images.items() if k in plan.task.services.values()]
        if want_seat and seats and not all(ok(want_seat, v) for v in seats):
            raise BackendError(f"the seat image is not the locked one ({want_seat})")

    def _home(self, h: ComposeHandle, seat: str) -> str:
        """The seat user's home; also records its uid:gid (a gen-2 seat image runs as the non-root user `player`)."""
        r = h.p.exec(h.seat_svc[seat], 'printf "%s %s:%s" "$HOME" "$(id -u)" "$(id -g)"', timeout=60)
        home, _, owner = (r.stdout or "").strip().partition(" ")
        if re.fullmatch(r"[0-9]+:[0-9]+", owner or ""):
            h.owners[seat] = owner
        return home or "/root"

    def _own(self, h: ComposeHandle, seat: str, paths: list) -> None:
        """Give paths written as root (docker cp, the solution) back to the seat's user."""
        owner = h.owners.get(seat)
        if owner and owner != "0:0" and paths:
            h.p.exec(h.seat_svc[seat], "chown -R " + owner + " " + " ".join(_q(p) for p in paths), timeout=600,
                     user="root")

    def _paths(self, h: ComposeHandle, seat: str) -> tuple[list, list, list]:
        """(include, exclude, skip) of a seat's snapshot, $HOME expanded: the Entry's persistence declaration."""
        sp = h.plan.snapshot_paths.get(seat) or {"include": ["/app/output", "$HOME"], "exclude": []}
        home = h.homes.get(seat) or "/root"
        return (entmod.expand_home(sp["include"], home), entmod.expand_home(sp["exclude"], home),
                entmod.expand_home(sp.get("skip") or [], home))

    def _streams(self, h: ComposeHandle, seat: str, include: list) -> list:
        from .base import container_streams  # noqa: PLC0415
        return container_streams(h.p.cid(h.seat_svc[seat]), include)

    def _load_carry(self, h: ComposeHandle, seat: str, c: dict) -> None:
        include, exclude, skip = self._paths(h, seat)
        svc = h.seat_svc[seat]
        for path in include:
            p = path.rstrip("/")
            if p in FORBIDDEN_CLEAR or p.count("/") < 1 or not p.startswith("/"):
                raise BackendError(f"refusing to clear {path!r} in seat {seat} (not a workspace or home path)")
        # the seat starts from exactly the snapshot's state: every declared root the snapshot holds is emptied and
        # loaded; a root it does not hold (the seat had none then) is not made now
        roots = carry.roots_present(c["tar"], include)
        for p in roots:
            # missing parents made by the seat's user (a harness state dir under /tmp: its harness writes next to
            # it), then the root emptied as root
            h.p.exec(svc, f"mkdir -p {_q(os.path.dirname(p))} 2>/dev/null; true", timeout=120)
            h.p.exec(svc, f"mkdir -p {_q(p)} && find {_q(p)} -mindepth 1 -maxdepth 1 -exec rm -rf {{}} +",
                     timeout=600, user="root")
        cid = h.p.cid(svc)
        with open(c["tar"], "rb") as f:
            r = subprocess.run(["docker", "cp", "-", f"{cid}:/"], stdin=f, capture_output=True, timeout=1800,
                               env=dk.minimal_env())
        if r.returncode != 0:
            raise BackendError(f"carry-in to seat {seat}: {r.stderr.decode(errors='replace')[-300:]}")
        self._own(h, seat, roots)                     # the snapshot is stored with uid/gid 0
        got, _ = carry.state_digest(self._streams(h, seat, roots), exclude, skip)
        canon.write_json(h.plan.run_dir / "carry" / f"{seat}.in.json",
                         {"expected": c["digest"], "loaded": got, "include": include, "roots": roots,
                          "exclude": exclude, "skip": skip})
        h.events.add("carry_in_loaded", seat=seat, digest=got, expected=c["digest"])
        if got != c["digest"]:
            raise BackendError(f"seat {seat}: the loaded state {got} is not the carry-in snapshot {c['digest']}")

    def _series_feed(self, h: ComposeHandle, seat: str, local) -> None:
        """The seat's series feed at SERIES_DIR (framework/run/series_feed.py; prev/, library/): root-owned, read-only for the
        seat, outside its snapshot paths (never carried, never counted against the cap)."""
        from .base import SERIES_DIR, series_tar  # noqa: PLC0415
        cid = h.p.cid(h.seat_svc[seat])
        r = subprocess.run(["docker", "cp", "-", f"{cid}:/"], input=series_tar(local), capture_output=True,
                           timeout=600, env=dk.minimal_env())
        if r.returncode != 0:
            raise BackendError(f"series feed to seat {seat}: {r.stderr.decode(errors='replace')[-300:]}")
        h.events.add("series_feed", seat=seat, path=SERIES_DIR,
                     files=sorted(f.relative_to(local).as_posix() for f in Path(local).rglob("*") if f.is_file()))

    # ------------------------------------------------------------------ start, events, wait
    def start(self, h: ComposeHandle) -> None:
        task = h.plan.task
        sol = task.path / "solution"
        for s, ev in h.plan.entries.items():
            svc = h.seat_svc[s]
            if s in h.drivers:                   # an adapter seat: its driver runs the harness now (installed, cut off)
                ms.tell_run(h.drivers[s])
                h.events.add("harness_start", seat=s, harness=ms.import_path(ev))
                continue
            kind = str(ev.player.get("agent_import_path") or (ev.record["harness"]["adapter"] or {}).get("ref"))
            if kind == "nop":           # the built-in nop opens its session (it is present at the start barrier, like
                h.p.exec(svc, "mkdir -p /logs/agent", timeout=120, user="root")      # any harness) and never plays:
                self._own(h, s, ["/logs/agent"])             # absent at the preparation deadline, its side loses
                h.p.exec(svc, NOP_SESSION, detach=True, timeout=60)     # (no_show), the agent's own doing (R-NOSHOW)
                h.events.add("harness_start", seat=s, harness="none")
                h.harness_done[s] = True
                continue
            h.p.exec(svc, "rm -rf /solution && mkdir -p /solution /logs/agent", timeout=120, user="root")
            from framework.ckpt import replay  # noqa: PLC0415
            h.p.cp_in(replay.solution_dir(ev, task) if replay.is_controller(ev) else sol, svc, "/solution",
                      contents=True)
            self._own(h, s, ["/solution", "/logs/agent"])            # the harness runs as the seat's user
            h.p.exec(svc, "cd /solution && (bash /solution/solve.sh > /logs/agent/oracle.txt 2>&1; "
                          "echo $? > /logs/agent/harness_exit.code)", detach=True, timeout=60)
            h.events.add("harness_start", seat=s, harness=kind)
        h.started = time.time()
        self._ckpt_start(h)

    # ------------------------------------------------------------------ controller checkpoints (framework/ckpt)
    def _ckpt_start(self, h: ComposeHandle) -> None:
        """Every seat's controller snapshots from now on (read-only, from outside; never part of the evidence)."""
        try:
            from framework.ckpt.docker_reader import start_watcher  # noqa: PLC0415
            h.ckpt = start_watcher(h.plan, {s: h.p.cid(h.seat_svc[s]) for s in h.plan.entries}, h.homes,
                                   {s: _image_ident(h.images.get(h.seat_svc[s])) for s in h.plan.entries},
                                   world_cid=h.p.cid("sim"), log=self.log,
                                   gpu_cids={s: [c for c in (h.p.cid(g) for g in _seat_group(h.plan.task, s)) if c]
                                             for s in h.plan.entries})
        except Exception as e:  # noqa: BLE001  (a diagnostic: the match goes on without it)
            self.log(f"controller snapshots off: {type(e).__name__}: {e}")

    @staticmethod
    def _ckpt_end(h: ComposeHandle, why: str = "end") -> None:
        if h.ckpt is not None:
            h.ckpt.finish(why)

    @staticmethod
    def _ckpt_link(h: ComposeHandle, run_dir: Path) -> None:
        cfg = h.plan.controllers
        if cfg:
            try:
                from framework.ckpt import link  # noqa: PLC0415
                link.finalize(run_dir, cfg["store"], seats=list(h.plan.entries))
            except Exception as e:  # noqa: BLE001
                _say(f"[compose] controller snapshots: link failed: {type(e).__name__}: {e}")

    def _watch_events(self, h: ComposeHandle) -> None:
        """docker events of the project -> platform events (container start / die / OOM / kill)."""
        f = h.plan.run_dir / "platform" / "docker_events.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(["docker", "events", "--filter", f"label=com.docker.compose.project={h.p.project}",
                                 "--filter", "type=container", "--format", "{{json .}}"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dk.minimal_env())
        h.watch = proc

        def pump():
            with f.open("a") as out:
                for line in proc.stdout:
                    out.write(line)
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    act = e.get("Action") or e.get("status") or ""
                    attrs = (e.get("Actor") or {}).get("Attributes") or {}
                    svc = attrs.get("com.docker.compose.service")
                    if act in ("die", "oom", "kill"):
                        h.events.add({"die": "container_exit", "oom": "oom_kill", "kill": "container_kill"}[act],
                                     service=svc, code=attrs.get("exitCode"), signal=attrs.get("signal"))
        threading.Thread(target=pump, daemon=True).start()

    def events(self, h: ComposeHandle) -> list[dict]:
        return list(h.events.rows)

    def _poll_harness(self, h: ComposeHandle) -> None:
        for s in h.plan.entries:
            if h.harness_done.get(s):
                continue
            d = h.drivers.get(s)
            if d is not None:                    # an adapter seat: its driver returns when the harness exits
                if d.told is None or d.proc.poll() is None:
                    continue
                ex = ms.exit_record(d)
                h.harness_done[s] = True
                h.events.add("harness_exit", at=ex.get("finished_t"), seat=s, code=d.proc.returncode,
                             exception=(ex.get("exception") or {}).get("type"))
                self._session_event(h, s, d.proc.returncode)
                continue
            txt = h.p.read(h.seat_svc[s], "/logs/agent/harness_exit.code")
            if txt and txt.strip().lstrip("-").isdigit():
                h.harness_done[s] = True
                h.events.add("harness_exit", seat=s, code=int(txt.strip()))
                self._session_event(h, s, int(txt.strip()))

    @staticmethod
    def _session_event(h: ComposeHandle, seat: str, code: int) -> None:
        """core 0.4.0's session channel: the Host records a seat's harness exit as an event (a line in
        RO_SESSION_EVENTS, default /data/session_events.jsonl, then SIGUSR1; the match goes on). A Host before 0.4.0
        ends the match on SIGUSR1, so it is told nothing. Never fails the Run."""
        try:
            rt = canon.read_json(Path(h.plan.task.path) / "environment" / "sim" / "taskspec.json", {}) or {}
            if tuple(int(x) for x in str(rt.get("core") or "0").split(".")[:2]) < (0, 4):
                return
            line = json.dumps({"seat": seat, "event": "harness_exit", "code": code, "at": ids.utc_now()})
            h.p.exec("sim", "printf '%s\\n' " + shlex.quote(line) + " >> /data/session_events.jsonl && "
                     "kill -USR1 $(cat /data/server.pid)", timeout=60)
        except Exception:  # noqa: BLE001
            pass

    def live_metrics(self, h: ComposeHandle) -> dict:
        """The Host's integrity block of the world's final.json (base.integrity_of) and each model seat's time lost
        to model-service failures, from its live gateway log (base.GatewayTail)."""
        from .base import GatewayTail, heartbeat_of, integrity_of, model_seats  # noqa: PLC0415
        final = self._final(h)
        out = integrity_of(final)
        if (final or {}).get("phase") == "over":
            return {**out, "over": True}             # nothing left to end: the monitor stops
        hb = heartbeat_of(final)
        if hb:
            out["heartbeat"] = hb
        if h.tail is None:
            h.tail = GatewayTail(model_seats(h.plan), lambda s, off: h.p.exec(
                "sim", f"tail -c +{int(off) + 1} /data/think_calls_{s}.jsonl 2>/dev/null", timeout=60).stdout)
        access = h.tail.access()
        if access:
            out["model_access"] = access
        return out

    def world_final(self, h: ComposeHandle) -> dict | None:
        return self._final(h)

    def _final(self, h: ComposeHandle) -> dict | None:
        txt = h.p.read("sim", "/data/final.json")
        try:
            return json.loads(txt or "")
        except ValueError:
            return None

    def wait(self, h: ComposeHandle, deadline: float) -> dict:
        """Until the world reports the match over. The Host's own wall cap counts from t0; this backend's fallback
        fires only WALL_CAP_MARGIN_S after it (t0 + wall_cap_s + margin; before t0 the Runner's outer deadline), and
        then ends the match through the management channel (SIGUSR2: a platform fault)."""
        seen_start, t0 = False, None
        while True:
            stop.check()                               # an operator stop (eo comp run): the Runner's cleanup path
            self._poll_harness(h)
            if not seen_start:
                ep = h.p.exec("sim", "grep -m1 -c -E '\"ev\": \"(run|start|turn)\"' /data/episode.jsonl", timeout=60)
                if ep.stdout.strip().isdigit() and int(ep.stdout.strip()) > 0:
                    seen_start = True
                    h.events.add("match_start")
            fin = self._final(h)
            t0 = t0 or ((fin or {}).get("t0") or {}).get("epoch")
            if fin and fin.get("graded_ready") and fin.get("reason"):
                h.ended = {"ended": "world", "reason": fin.get("reason")}
                h.events.add("match_end", reason=fin.get("reason"))
                break
            if not h.p.running("sim")["running"]:
                h.ended = {"ended": "world_exited", "reason": None}
                h.events.add("match_end", reason="world_exited")
                break
            ext = giveback_extension_s(fin)          # core 0.5.34: the preparation give-back moved the Host's cap
            cap = float(t0) + h.plan.wall_cap_s + ext + WALL_CAP_MARGIN_S if t0 else deadline
            if time.time() > min(cap, deadline):
                h.events.add("wall_cap", wall_cap_s=h.plan.wall_cap_s, t0=t0, fallback=True,
                             **({"giveback_s": ext} if ext else {}))
                try:
                    self.abort(h, reason="wall_cap_exceeded", where="runner")
                except Exception as e:  # noqa: BLE001
                    h.events.add("management_failed", error=str(e)[:200])
                t = time.time()
                while time.time() - t < 900 and h.p.running("sim")["running"]:
                    fin = self._final(h)
                    if fin and fin.get("graded_ready"):
                        break
                    time.sleep(POLL_S)
                h.ended = {"ended": "wall_cap", "reason": (fin or {}).get("reason")}
                h.events.add("match_end", reason="wall_cap")
                break
            time.sleep(POLL_S)
        self._ckpt_end(h)                              # each seat's controller as the match ended
        # the seats live on for the whole grace period after the match (a harness exit never ended it, and the
        # entrant's own programs may still be writing), then they are reclaimed
        t_end = time.time() + max(0.0, h.plan.grace_s)
        while time.time() < t_end:
            self._poll_harness(h)
            stop.pause(min(POLL_S, max(0.0, t_end - time.time())))
        self._poll_harness(h)
        self._reclaim(h)
        # a persistent Run: the world goes on drawing the match's whole broadcast video (its own CPUs; the seats are
        # reclaimed already); the Run is collected, and the line's next match prepared, only once it is ready
        # (base.await_series_video)
        from .base import await_series_video  # noqa: PLC0415
        await_series_video(h.plan, h.events, lambda: self._final(h), lambda: h.p.running("sim")["running"],
                           lambda: None, pause=stop.pause)
        return dict(h.ended or {})

    def _reclaim(self, h: ComposeHandle) -> None:
        """Match end + grace: every seat is reclaimed whatever its harness does (decided rule 3, the other way). A
        harness still running is an event (harness_reclaimed: neither the agent's fault nor the platform's); the
        seat drivers stop and every seat's containers stop (no compute after the match; collect reads them stopped)."""
        self._note_reclaims(h)
        for s in h.plan.entries:
            if any(e.get("seat") == s for e in h.events.of("harness_reclaimed")):
                h.harness_done[s] = True         # stopped by us, not an exit of its own
        for d in h.drivers.values():
            ms.stop(d)
        h.events.tearing_down()
        groups = [g for s in h.plan.entries for g in _seat_group(h.plan.task, s)]
        if groups:
            h.p.dc("stop", "-t", "10", *groups, timeout=300)
        for s in h.plan.entries:
            h.events.add("seat_reclaimed", seat=s)
        h.reclaimed = True

    def world_exec(self, h: ComposeHandle, cmd: str, user: str = "root"):
        r = h.p.exec("sim", cmd, timeout=120, user=user)
        h.events.add("management", cmd=cmd[:120], code=r.returncode)
        return r

    def force_end(self, h: ComposeHandle, why: str = "") -> dict:
        from .base import stop_world  # noqa: PLC0415
        return stop_world(h.p.cid("sim"), h.events, why)

    def inject(self, h: ComposeHandle, fault: str) -> dict:
        """kill_world: stop the official world; stall_world:<s>: freeze it for s seconds (docker pause), then let it
        go on (its lag spikes by s: the integrity monitor's test)."""
        if fault.startswith("stall_world"):
            return stall_world(h.p.cid("sim"), fault, h.events)
        if fault != "kill_world":
            raise NotImplementedError(fault)
        cid = h.p.cid("sim")
        dk.sh(["docker", "kill", cid], timeout=120)
        h.events.add("fault_injected", fault=fault, service="sim")
        return {"killed": cid[:12] if cid else None}

    # ------------------------------------------------------------------ collect and release
    def _note_reclaims(self, h: ComposeHandle) -> None:
        """Match end + grace: a harness still running is reclaimed with its seat (an event, neither the agent's
        fault nor the platform's; decided rule 3, the other way)."""
        self._poll_harness(h)
        started = {e.get("seat") for e in h.events.of("harness_start")}
        for s in h.plan.entries:
            if s in started and not h.harness_done.get(s) and \
                    not any(e.get("seat") == s for e in h.events.of("harness_reclaimed")):
                h.events.add("harness_reclaimed", seat=s, why=f"match over + grace {h.plan.grace_s:g} s",
                             during_match=False, by="backend")

    def collect(self, h: ComposeHandle, run_dir: Path) -> dict:
        run_dir = Path(run_dir)
        self._note_reclaims(h)
        missing = []
        world = run_dir / "world"
        world.mkdir(parents=True, exist_ok=True)
        crashes = crash_files.Ledger(run_dir, h.events)      # core dumps: removed from the copies, recorded
        if not h.p.cp_out("sim", "/data/.", world):
            missing.append({"name": "world_report", "reason": "the world's /data could not be copied"})
        crashes.note(world, crash_files.prune(world))
        for f in ("server.pid",):
            (world / f).unlink(missing_ok=True)
        h.inspected = {_svc_of(c): c for c in dk.inspect(dk.project_containers(h.p.project))}
        for s in h.plan.entries:
            svc = h.seat_svc[s]
            sd = run_dir / "seats" / s
            if not h.p.cp_out(svc, "/app/output/.", sd / "output"):
                missing.append({"name": f"snapshots.{s}", "reason": "the seat's /app/output could not be copied"})
            h.p.cp_out(svc, "/logs/agent/.", sd / "agent")
            for d in (sd / "output", sd / "agent"):
                crashes.note(d, crash_files.prune(d), s)
        crash_rows = crashes.write()
        self._fullsave(h, run_dir)
        carry_out = {}
        if h.plan.carry_out:
            for s in h.plan.entries:
                carry_out[s] = self._carry_out(h, s, run_dir)
        sim = h.inspected.get("sim") or {}
        world_env = dict(x.split("=", 1) for x in ((sim.get("Config") or {}).get("Env") or []) if "=" in x)
        seat_img = next((h.images[k] for k in h.images if k in h.plan.task.services.values()), {})
        images = {"official_runtime": (h.images.get("sim") or {}).get("id"),
                  "seat_runtime": seat_img.get("id"),
                  "official_runtime_ref": (h.images.get("sim") or {}).get("repo_digests") or
                  [(h.images.get("sim") or {}).get("ref")],
                  "seat_runtime_ref": seat_img.get("ref")}
        world_env = scrub_env(world_env, {c[k] for rows in h.cred_sources.values() for c in rows
                                          for k in ("var", "to")})
        canon.write_json(run_dir / "platform" / "images.json", images)
        runtime = {s: ms.seat_runtime(ev, h.drivers.get(s), h.cut.get(s),
                                      [{**c, "found": h.cred_found.get(c["to"])} for c in h.cred_sources.get(s) or []],
                                      None) for s, ev in h.plan.entries.items()}
        canon.write_json(run_dir / "platform" / "seat_runtime.json", runtime)
        self._ckpt_link(h, run_dir)
        return {"missing": missing, "carry_out": carry_out, "world_env": world_env, "events": list(h.events.rows),
                "images": {"official_runtime": images["official_runtime"], "seat_runtime": images["seat_runtime"]},
                "numeric": h.numeric, "seat_runtime": runtime, "crash_artifacts": crash_rows}

    def _fullsave(self, h: ComposeHandle, run_dir: Path) -> None:
        """11-05 "save everything" (framework/run/fullsave.py): each seat's practice journal from its practice
        service and, when the Run asks, its filesystem capture (/tmp, home: never the credentials) from its seat
        container, running or stopped (collect runs before release on a void or aborted Run too)."""
        from framework.run import fullsave  # noqa: PLC0415
        from .base import container_home  # noqa: PLC0415
        save = h.plan.save or {}
        for s in h.plan.entries:
            if save.get("practice_log", True):
                for svc in _seat_group(h.plan.task, s):
                    if svc.split("_")[0] == "practice":
                        fullsave.practice_from_container(h.p, svc, s, run_dir, h.events)
            if save.get("fs_capture"):
                c = h.inspected.get(h.seat_svc[s]) or {}
                home = h.homes.get(s) or (container_home(c) if c else None)
                fullsave.capture_container(h.plan, h.events, s, h.p.cid(h.seat_svc[s]), home, run_dir)

    def _carry_out(self, h: ComposeHandle, seat: str, run_dir: Path) -> dict:
        """Stop the seat (no compute between matches; already done when the seats were reclaimed at match end +
        grace), then snapshot its persistent state."""
        from .base import snapshot_seat  # noqa: PLC0415
        include, exclude, skip = self._paths(h, seat)
        if not h.reclaimed:
            h.events.tearing_down()
            for g in _seat_group(h.plan.task, seat):
                h.p.dc("stop", "-t", "10", g, timeout=120)
            h.events.add("seat_reclaimed", seat=seat)
        return snapshot_seat(h.plan, h.events, seat, h.p.cid(h.seat_svc[seat]), include, exclude, h.homes.get(seat),
                             run_dir, skip=skip)

    def release(self, h: ComposeHandle) -> dict:
        if h.released:
            return {}
        h.released = True
        self._ckpt_end(h, "released")               # a Run that never reached its end (an operator stop, a fault)
        for d in h.drivers.values():                # a driver left (a failed provisioning, an operator stop)
            ms.stop(d)
        h.events.tearing_down()
        delivered = {"world": {}, "seats": {}}
        try:
            cs = h.inspected or {_svc_of(c): c for c in dk.inspect(dk.project_containers(h.p.project))}
            delivered = self._delivered(h, cs)
        except Exception as e:  # noqa: BLE001
            delivered["error"] = str(e)[:300]
        for s in h.plan.entries:
            if not h.events.of("seat_reclaimed") or s not in {e.get("seat") for e in h.events.of("seat_reclaimed")}:
                h.events.add("seat_reclaimed", seat=s)
        def count():                                       # a diagnostic: a failed count never skips the cleanup
            try:
                return len(dk.project_containers(h.p.project))
            except Exception as e:  # noqa: BLE001
                delivered.setdefault("error", f"container count: {e}"[:300])
                return None
        mine = count()                                     # safeguard (c): every container this Run started, by
        key = (h.plan.reservation or {}).get("key")        # its compose project (never by a name pattern)
        try:
            left = h.p.down()
        finally:                                           # the core reservation goes whatever down() did
            if h.watch is not None:
                h.watch.terminate()
            if key:
                alloc.release(key)
        h.events.add("cleanup", leftovers=left, reservation_released=bool(key))
        delivered["released_at"] = ids.utc_now()
        delivered["leftovers"] = left
        delivered["removed"] = {"at": delivered["released_at"], "count": mine, "leftover": count()}
        canon.write_json(h.plan.run_dir / "platform" / "delivered.json", delivered)
        return delivered

    def _delivered(self, h: ComposeHandle, cs: dict) -> dict:
        task = h.plan.task
        from framework.run import admission  # noqa: PLC0415
        out = {"world": {**_container_resources(cs.get("sim")), "host": admission.hostname()}, "seats": {}}
        for s in h.plan.entries:
            group = [cs[g] for g in _seat_group(task, s) if g in cs]
            res = [_container_resources(c) for c in group]
            cpus = sorted({x for r in res for x in alloc.parse(r.get("cpuset") or "")})
            seat_c = cs.get(h.seat_svc[s]) or {}
            nets = sorted(((seat_c.get("NetworkSettings") or {}).get("Networks") or {}).keys())
            internal = all(_net_internal(n) for n in nets) if nets else None
            gpu = next((r.get("gpu") for r in res if r.get("gpu")), None)
            out["seats"][s] = {"cpuset": alloc.PA.fmt_list(cpus), "whole_cores": alloc.whole_cores(alloc.PA.fmt_list(cpus)),
                               "memory": size_text(sum(r.get("memory_bytes") or 0 for r in res)) or "0MiB",
                               "gpu": gpu, "pids": sum(r.get("pids") or 0 for r in res),
                               "network": ("isolated: " if internal else "networks: ") + ",".join(
                                   n.replace(h.p.project + "_", "") for n in nets),
                               "containers": {(c.get("Config") or {}).get("Labels", {}).get(
                                   "com.docker.compose.service"): r for c, r in zip(group, res)}}
        return out


def stall_world(cid: str | None, fault: str, events: EventLog) -> dict:
    """The stall_world:<seconds> test fault: docker pause the world's container, wait, docker unpause."""
    if not cid:
        raise BackendError("no running world container")
    secs = float(fault.partition(":")[2] or 5)
    dk.sh(["docker", "pause", cid], timeout=60)
    events.add("fault_injected", fault=fault, service="sim", paused_s=secs)
    time.sleep(secs)
    dk.sh(["docker", "unpause", cid], timeout=60)
    return {"paused": cid[:12], "seconds": secs}


SECRET_MARKS = ("KEY", "TOKEN", "SECRET", "ACCOUNT", "ENDPOINT", "PASSWORD")


def scrub_env(env: dict, names=()) -> dict:
    """A container environment fit for a record: no seed (RO_SEED*, DUEL_SEED, RCB_SEED*), no per-seat proxy setting
    (RO_SEAT_ENV_*: the seats' credentials among them), none of `names` (the credential variables), nothing whose name
    looks like a credential."""
    names = set(names or ())
    return {k: v for k, v in env.items()
            if not (k.startswith(("RO_SEED", "DUEL_SEED", "RCB_SEED", "RO_SEAT_ENV_")) or k in names
                    or any(m in k.upper() for m in SECRET_MARKS))}


def _image_ident(img: dict | None) -> dict | None:
    """A seat image's identity for a controller snapshot: its docker ID and reference (no build details)."""
    if not img:
        return None
    return {k: img[k] for k in ("id", "ref", "repo_digests") if img.get(k)}


def _q(s: str) -> str:
    import shlex  # noqa: PLC0415
    return shlex.quote(s)


def _svc_of(c: dict) -> str | None:
    return ((c.get("Config") or {}).get("Labels") or {}).get("com.docker.compose.service")


def _seat_group(task, seat: str) -> list[str]:
    """The compose services of one seat's pool: its seat container and its practice / skill sidecars."""
    svc = task.services.get(seat, "main")
    s = seat.lower()
    out = [svc]
    comp = task.path / "environment" / "docker-compose.yaml"
    names, inside = [], False          # the `services:` keys only (a practice player's network is no service)
    for line in (comp.read_text().splitlines() if comp.is_file() else []):
        if line and not line[0].isspace() and not line.startswith("#"):
            inside = line.rstrip() == "services:"
        elif inside and (m := re.match(r"^  ([a-z0-9_]+):\s*$", line)):
            names.append(m.group(1))
    single = len(task.seats) == 1
    for n in names:
        if n == svc:
            continue
        if n.endswith("_" + s) and n.split("_")[0] in ("practice", "skill", "onboard", "ctrl"):
            out.append(n)
        elif single and n in ("practice", "skill", "onboard"):
            out.append(n)
    return out


def _container_resources(c: dict | None) -> dict:
    if not c:
        return {}
    hc = c.get("HostConfig") or {}
    gpus = [d for d in (hc.get("DeviceRequests") or []) if "gpu" in json.dumps(d).lower()]
    env = dict(x.split("=", 1) for x in ((c.get("Config") or {}).get("Env") or []) if "=" in x)
    return {"cpuset": hc.get("CpusetCpus") or "", "nano_cpus": hc.get("NanoCpus") or 0,
            "memory_bytes": hc.get("Memory") or 0, "memory": size_text(hc.get("Memory") or 0),
            "pids": hc.get("PidsLimit") or 0,
            "gpu": ",".join(gpus[0].get("DeviceIDs") or ["all"]) if gpus else (env.get("NVIDIA_VISIBLE_DEVICES") or None),
            "oom_killed": (c.get("State") or {}).get("OOMKilled"),
            "image": c.get("Image")}


def _net_internal(name: str) -> bool:
    r = dk.sh(["docker", "network", "inspect", "-f", "{{.Internal}}", name], timeout=60)
    return r.stdout.strip() == "true"


def _mem_total() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None
