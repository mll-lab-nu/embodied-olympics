"""Model entries on ComposeBackend: each model seat's harness adapter (players/harnesses, listed in
players/adapters.toml; OracleSeat for the reference player as an adapter) runs in a seat driver, a child process of
the Runner under the pinned Harbor fork's interpreter (seat_driver.py), against the seat's container through
SeatEnvironment (seat_env.py).
The seat contract is HarborBackend's, implemented by this backend itself:

  non-root seat     the harness runs as the task's [agent] user (gen-2: `player`), installs ask for root
  install egress    the seat starts on its setup networks (task.toml [[seats]] setup_networks: internet for the
                    installer); once every seat is installed they are disconnected (event egress_cut) and every
                    container of every seat group is checked to be on internal networks only: during the match the
                    world's metering proxy (the model gateway) is the only way out
  credentials       per seat, by pointing at files: each credential variable the Entry declares (players.toml
                    account_env) is exported to `docker compose up` as <VAR>_<seat> from the file (docker.CRED_LOADER),
                    so it reaches that seat's metering proxy only (core/launch.py RO_SEAT_ENV_*); this process never
                    holds a value; the Run records names and file paths only (platform/credentials.json)
  gateway URL       the adapter's think_proxy_url from task.toml [[seats]] agent_kwargs, as Harbor passes it
  lifetime          the driver returns when the harness exits (an event); the backend keeps the seat until match end
                    + grace and reclaims it then, the harness still running or not (decided rule 3, both ways)

Standard library only.
"""
from __future__ import annotations

import hashlib
import json

import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from framework.run import canon
from . import docker as dk
from .base import BackendError

REPO = Path(__file__).resolve().parents[2]
ADAPTER_MODULES = ("players.harnesses.",)
ORACLE_SEAT = "players.harnesses.oracle_seat:OracleSeat"
STUB_SEAT = "players.harnesses.stub_wake:StubWake"     # the re-wake test seat: the reference program too
# the platform's own settings of the adapters an operator may set (none is a credential): the model guard's limits,
# the request-repair proxy, the driver's log level. Nothing harness-specific comes from the operator's shell: what
# configures a harness is the Entry's (players.toml agent_kwargs), frozen with it
DRIVER_PASS = ("RCB_MODEL_GUARD_FIRST_BYTE_S", "RCB_MODEL_GUARD_RETRIES", "RCB_OR_PROXY", "EO_SEAT_LOG_LEVEL")


def setup_timeout_s() -> float:
    """Harbor's agent setup timeout (trial.py _AGENT_SETUP_TIMEOUT_SEC = 360); $EO_SEAT_SETUP_TIMEOUT_S."""
    return float(os.environ.get("EO_SEAT_SETUP_TIMEOUT_S") or 360)


def import_path(ev) -> str:
    return str(ev.player.get("agent_import_path") or ((ev.record.get("harness") or {}).get("adapter") or {}).get("ref")
               or "")


def is_adapter(ev) -> bool:
    """The entry runs through one of our seat adapters (a seat driver): every model entry, and OracleSeat."""
    ip = import_path(ev)
    return ":" in ip and ip.split(":", 1)[0].startswith(ADAPTER_MODULES)


# ------------------------------------------------------------------ the task's seat declarations (task.toml)
def _toml(path: Path) -> dict:
    try:
        import tomllib  # noqa: PLC0415
    except ImportError:  # python 3.10
        import tomli as tomllib  # type: ignore  # noqa: PLC0415
    try:
        return tomllib.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def task_seats(task_dir: Path) -> dict:
    """task.toml [[seats]] by name: {"service", "agent_kwargs", "setup_networks", "instruction"} (Harbor's SeatSpec)."""
    out = {}
    for s in _toml(Path(task_dir) / "task.toml").get("seats") or []:
        if isinstance(s, dict) and s.get("name"):
            out[str(s["name"])] = {"service": s.get("service"), "agent_kwargs": dict(s.get("agent_kwargs") or {}),
                                   "setup_networks": list(s.get("setup_networks") or []),
                                   "instruction": s.get("instruction")}
    return out


def agent_user(task_dir: Path):
    """task.toml [agent] user: the user the harness runs as (gen-2: "player"); None = the image's USER."""
    return (_toml(Path(task_dir) / "task.toml").get("agent") or {}).get("user") or None


_CANARY = re.compile(r"^(<!--.*canary.*-->|#.*canary.*)$", re.IGNORECASE)


def strip_canary(text: str) -> str:
    """Harbor's Task.instruction: leading canary marker lines and the blank lines after them dropped."""
    lines = text.split("\n")
    i = 0
    while i < len(lines) and _CANARY.match(lines[i].strip()):
        i += 1
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    return "\n".join(lines[i:])


def _taskspec(task_dir: Path) -> dict:
    """The Task's TaskSpec (eo-taskspec/1, the slots the brief reads): the Task's own taskspec.json; the package's
    environment/sim/taskspec.json is the core's options record, a different schema."""
    for p in (Path(task_dir) / "taskspec.json", Path(task_dir) / "tests" / "task" / "taskspec.json"):
        if p.is_file():
            doc = json.loads(p.read_text())
            if doc.get("schema") == "eo-taskspec/1":
                return doc
    raise FileNotFoundError(f"{task_dir}: no eo-taskspec/1 taskspec.json")


def instruction(task_dir: Path, seat_spec: dict, competition: dict | None = None) -> str:
    """The seat's instruction as Harbor's multi-seat trial gives it: the seat's own file, else instruction.md; for a
    fixture of a competition (the Runner's option `competition`: its eo-competition/1 definition) with the
    competition's brief composed in (framework/competition/brief.py, the unified instruction of 10-30)."""
    if seat_spec.get("instruction"):
        text = (Path(task_dir) / seat_spec["instruction"]).read_text()
    else:
        text = strip_canary((Path(task_dir) / "instruction.md").read_text())
    if not competition:
        return text
    from framework.competition import brief  # noqa: PLC0415
    return brief.seat_files(competition, _taskspec(task_dir), text, None)[0]


def rules_file(task_dir: Path) -> Path | None:
    """The Task's RULES.md in its package (the seat image's /opt/rules/RULES.md: Part A of `game rules`)."""
    for p in (Path(task_dir) / "environment" / "seat" / "RULES.md", Path(task_dir) / "environment" / "RULES.md"):
        if p.is_file():
            return p
    return None


def seat_rules(task_dir: Path, competition: dict | None) -> str | None:
    """`game rules` for a fixture of a competition: the Task's RULES.md (Part A) followed by the competition's Part B
    (framework/competition/brief.py); None for an ad-hoc run (the seat image's file stands as it is)."""
    if not competition:
        return None
    f = rules_file(task_dir)
    if f is None:
        raise FileNotFoundError(f"{task_dir}: the package has no RULES.md to add the competition's rules to")
    from framework.competition import brief  # noqa: PLC0415
    return f.read_text().rstrip("\n") + "\n\n" + brief.part_b(competition, _taskspec(task_dir))


SEAT_RULES_PATH = "/opt/rules/RULES.md"      # core/taskspec.py RO_RULES default: what `game rules` prints


def _sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def seat_brief(task_dir: Path, seats, competition: dict | None) -> dict | None:
    """What every seat of a competition's fixture gets (the unified instruction of 10-30), composed once by the Runner
    and delivered the same way by every backend (compose, harbor, apptainer):

        {"competition_id": ..., "instruction": {seat: text}, "rules": text,
         "digests": {"instruction": {seat: sha256:...}, "rules": sha256:...}}

    instruction  the seat's instruction (its own file, else instruction.md) with the competition's brief composed in
    rules        `game rules` (the seat's /opt/rules/RULES.md): the Task's RULES.md (Part A) + the competition's Part B

    None for an ad-hoc run: the seats get the frozen files as they are."""
    if not competition:
        return None
    specs = task_seats(task_dir)
    ins = {s: instruction(task_dir, specs.get(s) or {}, competition) for s in seats}
    rules = seat_rules(task_dir, competition)
    return {"competition_id": competition.get("competition_id"), "instruction": ins, "rules": rules,
            "digests": {"instruction": {s: _sha(t) for s, t in ins.items()}, "rules": _sha(rules)}}


def plan_brief(plan, task=None) -> dict | None:
    """The Run's seat brief: the one the Runner composed (Plan.brief), else composed here from the Runner's option
    `competition` (a backend driven without the Runner: tests, tools)."""
    b = getattr(plan, "brief", None)
    if b is not None:
        return b
    comp = (getattr(plan, "options", None) or {}).get("competition")
    if not comp:
        return None
    task = task if task is not None else getattr(plan, "task", None)
    seats = list(getattr(plan, "entries", None) or getattr(task, "seats", None) or [])
    return seat_brief(task.path, seats, comp)


def write_brief(brief: dict | None, under: Path) -> None:
    """The Run's record of what its seats were given: <under>/brief/ (the Runner: <run>/task/brief/) with brief.json
    (the digests) and the texts."""
    if not brief:
        return
    d = Path(under) / "brief"
    d.mkdir(parents=True, exist_ok=True)
    for s, t in brief["instruction"].items():
        (d / f"instruction.{s}.md").write_text(t)
    (d / "RULES.md").write_text(brief["rules"])
    canon.write_json(d / "brief.json", {"schema": "eo-seat-brief/1", "competition_id": brief.get("competition_id"),
                                        "digests": brief["digests"],
                                        "files": {"instruction": {s: f"instruction.{s}.md"
                                                                  for s in brief["instruction"]},
                                                  "rules": "RULES.md"}})


def task_wake(task_dir: Path) -> dict | None:
    """The TaskSpec's review.wake (framework/task/spec.py; the re-wake of an exited seat, players/harnesses/wake.py),
    from the built task (environment/sim/taskspec.json) or the task's own taskspec.json; None when it has none."""
    for p in (Path(task_dir) / "environment" / "sim" / "taskspec.json", Path(task_dir) / "taskspec.json"):
        try:
            w = (json.loads(p.read_text()).get("review") or {}).get("wake")
        except (OSError, ValueError):
            continue
        if isinstance(w, dict):
            return w
    return None


def seat_memory_mb(task_dir: Path) -> int:
    """The seat's declared memory in MiB (TaskSpec seat_resources.memory, e.g. "32GiB"); 0 when the Task has none."""
    try:
        v = str((_taskspec(task_dir).get("seat_resources") or {}).get("memory") or "")
    except (OSError, ValueError):
        return 0
    m = re.fullmatch(r"\s*([0-9.]+)\s*([kKmMgGtT]?)i?[bB]?\s*", v)
    if not m:
        return 0
    return int(float(m.group(1)) * {"": 1 / (1 << 20), "k": 1 / 1024, "m": 1, "g": 1024, "t": 1 << 20}[m.group(2).lower()])


def adapter_kwargs(ev, seat_spec: dict, task_dir: Path, extra: dict | None = None) -> dict:
    """The adapter's constructor kwargs as Harbor's multi-seat trial builds them: the task's seat agent_kwargs (the
    metering proxy URL), overridden by the entry's (players.toml agent_kwargs, Harbor's --seat-kwarg), then test
    kwargs; the reference player as an adapter gets the task's solution directory (as HarborBackend passes it)."""
    kw = dict(seat_spec.get("agent_kwargs") or {})
    kw.update(dict(ev.player.get("agent_kwargs") or {}))
    if import_path(ev) in (ORACLE_SEAT, STUB_SEAT):
        kw.setdefault("solution_dir", str(Path(task_dir) / "solution"))
    if import_path(ev) == STUB_SEAT:                   # the full-load seat's memory budget (stub_agent.py memory_budget):
        mb = seat_memory_mb(task_dir)                  # the declared seat memory, as apptainer hides the cgroup limit
        if mb:
            kw.setdefault("seat_memory_mb", mb)
    if import_path(ev) != ORACLE_SEAT:
        w = task_wake(task_dir)
        if w is not None:                              # the re-wake settings of the task (players/harnesses/wake.py)
            kw.setdefault("wake", w)
    kw.update(dict(extra or {}))
    return kw


# ------------------------------------------------------------------ the adapters' interpreter
def adapter_python() -> str | None:
    """The interpreter of the pinned Harbor fork, whose classes the seat adapters are: $EO_ADAPTER_PYTHON, else the
    #! line of $HARBOR (or `harbor` on PATH), the binary harbor_guard checks."""
    if os.environ.get("EO_ADAPTER_PYTHON"):
        return os.environ["EO_ADAPTER_PYTHON"]
    from .harbor import harbor_bin  # noqa: PLC0415
    exe = shutil.which(harbor_bin())
    if not exe:
        return None
    try:
        line = Path(exe).read_text(errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return None
    if not line.startswith("#!"):
        return None
    words = line[2:].split()
    if words and Path(words[0]).name == "env":
        words = words[1:]
    return words[0] if words else None


def runtime_row() -> dict:
    """The pre-start check's row for the adapters' runtime: the pinned Harbor fork (harbor_guard) and its python."""
    from .harbor import FORK, guard, pin  # noqa: PLC0415
    ok, msg = guard()
    py = adapter_python()
    p = pin() or "unpinned"
    return {"name": "seat_adapters", "need": f"the pinned Harbor fork {FORK}@{p[:8]} (the seat adapters)",
            "offer": (py or "no interpreter") if ok else msg, "ok": bool(ok and py)}


# ------------------------------------------------------------------ credentials by pointing at files
def credential_sources(seat: str, ev, env_file: str | None, explicit: list | None) -> list[dict]:
    """Where each credential variable of the seat's Entry comes from: [{"var", "to" (<VAR>_<seat>), "file", "from"}].
    `explicit`: [{"seat", "var", "file", "from"}] (eo run --credential SEAT:VAR=FILE[:FROM]); else every declared
    variable from `env_file` under its own name. Explicit rows for undeclared variables are kept (e.g. a pool)."""
    refs = list((ev.record.get("credentials") or {}).get("refs") or [])
    mine = {c["var"]: c for c in explicit or [] if c.get("seat") == seat}
    out = []
    for var in refs + [v for v in mine if v not in refs]:
        c = mine.get(var)
        f, src = (c["file"], c.get("from") or var) if c else (env_file, var)
        if f:
            out.append({"var": var, "to": f"{var}_{seat}", "file": str(f), "from": src})
    return out


# The variables a seat's gateway (players/metering/think_proxy.py, the seat's sidecar in the world) reads for the model
# API the seat's Entry calls are listed by the players list (players/players.py GATEWAY_CREDENTIALS, per route): with one
# of them empty the gateway answers every model call with 500 "<VAR> ... not set in the sidecar" (once: a
# mistyped --credential source, 11 failed calls per seat, the match voided by hand after 34 min). The pre-start check
# refuses the match unless each of them resolves to a non-empty value; the Entry's other declared variables are
# optional (a second account the legacy run scripts select, a failover pool).


def account_kwargs(ev, remote: bool = False) -> dict:
    """A native-harness seat's account kwargs (players/credentials.py, the user's own file: names and paths only):
    auth_mode, and for a subscription whose login the harness reads itself (players/credentials.py at = "seat")
    login_dir and login_files. The match's adapter needs them (HarborBackend passes them as --seat-kwarg,
    players.seat_args); the install into an image never gets them (apptainer_harness.installed_image: no login in a
    committed image). `remote`: the apptainer backend's seat driver, which reads the login on the site
    (remote_login_dir when the user set one: remote_login).
    Empty for every other player."""
    if not ev.player.get("vendor"):
        return {}
    from framework.run.entries import pl  # noqa: PLC0415
    if remote:
        from players import credentials  # noqa: PLC0415
        return dict(credentials.seat_kwargs(pl().vendor_plan(ev.player), remote=True))
    return dict(pl().vendor_kwargs(ev.player))


def remote_login(ev):
    """The user's auth plan (players/credentials.py Plan) of a native-harness seat whose login folder the operator
    placed on the apptainer site (remote_login_dir), else None. Names and paths only."""
    if not ev.player.get("vendor"):
        return None
    from framework.run.entries import pl  # noqa: PLC0415
    p = pl().vendor_plan(ev.player)
    return p if p.at == "seat" and p.remote_login_dir else None


def seat_route(ev) -> str:
    """The model API a seat's gateway calls: the Entry's gateway route (players.toml `route`); `default` is the
    provider's own API (the metering proxy routes Anthropic-style requests to Anthropic, the rest to OpenRouter)."""
    m = ev.record.get("model") or {}
    if ev.player.get("vendor"):                 # a native harness: the user's mode decides the route
        from framework.run.entries import pl  # noqa: PLC0415
        return pl().vendor_plan(ev.player).route
    route = str(ev.player.get("route") or (m.get("route") or {}).get("gateway_route") or "default")
    if route == "default":
        return "anthropic" if (m.get("provider") or str(ev.player.get("model") or "").split("/")[0]) == "anthropic" \
            else "openrouter"
    return route


def required_credentials(ev) -> list[str]:
    """The credential variables a model seat cannot play without: those its gateway reads on the seat's route
    (players.py GATEWAY_CREDENTIALS), every declared one on a route the table does not know, none when the Entry declares none
    (the built-in players, the test seats)."""
    refs = list((ev.record.get("credentials") or {}).get("refs") or [])
    if not refs:
        return []
    from framework.run.entries import pl  # noqa: PLC0415
    need = pl().GATEWAY_CREDENTIALS.get(seat_route(ev))
    return list(refs if need is None else need)


def seat_login_row(seat: str, ev, remote: bool = False) -> dict | None:
    """GEMVM 11-05: the pre-start row of a native-harness seat on a subscription whose login its harness reads itself
    (players/credentials.py at = "seat") when no credential file was given: the seat's gateway
    reads no secret on that route (players.py GATEWAY_CREDENTIALS empty), so no file is needed; the login dir the run's
    credentials file (EO_CREDENTIALS) names must hold the vendor's required login files (credentials.plan checks).
    None for every other seat (the file rules apply). `remote`: the apptainer backend, which may bind the login folder
    the operator placed on the site (remote_login_dir; apptainer.remote_login_problem checks it there). Names and
    paths only."""
    if not ev.player.get("vendor"):
        return None
    from framework.run.entries import pl  # noqa: PLC0415
    refs = list((ev.record.get("credentials") or {}).get("refs") or [])
    name, need = f"credentials.{seat}", f"seat-scoped: {', '.join(refs) or 'none'}; required: none (login in the seat)"
    try:
        p = pl().vendor_plan(ev.player)
    except (KeyError, ValueError) as e:
        return {"name": name, "need": need, "offer": str(e)[:400], "ok": False}
    if p.at != "seat" or required_credentials(ev):
        return None
    if remote and p.remote_login_dir:
        return {"name": name, "need": need, "ok": True,
                "offer": f"{p.vendor} {p.mode} in the seat: login dir remote:{p.remote_login_dir} on the site "
                         f"({len(p.files)} login files, placed there by the operator); the gateway reads no secret"}
    if not p.login_dir:
        return {"name": name, "need": need, "ok": False,
                "offer": f"{p.vendor}: only remote_login_dir is set, which only the apptainer backend uses; this "
                         f"backend reads the login on this machine: set login_dir too (tools/eo_login.py {p.vendor})"}
    return {"name": name, "need": need, "ok": True,
            "offer": f"{p.vendor} {p.mode} in the seat: login dir {p.login_dir} ({len(p.files)} login files); "
                     "the gateway reads no secret"}


def missing_credentials(seat: str, ev, rows: list, found: dict) -> list[str]:
    """The required variables of `seat` (required_credentials) that no source gave a non-empty value. `rows`: its
    credential_sources; `found`: {exported <VAR>_<seat>: bool} (docker.probe_secrets, the loader's report)."""
    have = {c["var"] for c in rows if found.get(c["to"])}
    return [v for v in required_credentials(ev) if v not in have]


def missing_text(seat: str, missing: list, rows: list) -> str:
    """'seat A: credential not set: VAR (SOURCE in FILE)': variable names and files only, never a value, a length or
    a prefix."""
    src = {c["var"]: c for c in rows}
    parts = []
    for v in missing:
        c = src.get(v)
        where = "no source: not declared, no --credential" if c is None else \
            (f"{c['from']} in {c['file']}" if c["from"] != v else f"in {c['file']}")
        parts.append(f"{v} ({where})")
    return f"seat {seat}: credential not set: " + ", ".join(parts)


def check_found(sources: dict, found: dict, entries: dict) -> None:
    """After the values were loaded (compose `up`, the apptainer world's env file, the node's report): BackendError
    naming each seat and variable its gateway would lack, so the match never starts. Names only."""
    bad = [missing_text(s, m, rows) for s, rows in sorted(sources.items())
           if s in entries and (m := missing_credentials(s, entries[s], rows, found))]
    if bad:
        raise BackendError("; ".join(bad))


def secrets_of(sources: dict) -> list:
    """[(file, variable, exported name)] for docker.CRED_LOADER, every seat's."""
    return [(c["file"], c["from"], c["to"]) for rows in sources.values() for c in rows]


def credential_row(seat: str, ev, compose_text: str, rows: list) -> dict:
    """The pre-start check's row for one model seat's credentials (names and files only)."""
    refs = list((ev.record.get("credentials") or {}).get("refs") or [])
    name = f"credentials.{seat}"
    need = f"seat-scoped: {', '.join(refs) or 'none'}"
    if not refs:
        return {"name": name, "need": need, "offer": "none declared", "ok": True}
    if not rows and (lr := seat_login_row(seat, ev)) is not None:
        return lr
    if not rows:
        return {"name": name, "need": need, "offer": "no credentials file for this seat (eo run --env-file FILE, or "
                "--credential SEAT:VAR=FILE[:VARIABLE])", "ok": False}
    bad = sorted({c["file"] for c in rows if not os.access(c["file"], os.R_OK)})
    if bad:
        return {"name": name, "need": need, "offer": f"not readable: {', '.join(bad)}", "ok": False}
    slots = [c["var"] for c in rows if "${" + c["to"] not in compose_text]
    if slots:
        return {"name": name, "need": need, "offer": f"the task's compose has no per-seat slot for {', '.join(slots)}",
                "ok": False}
    found = dk.probe_secrets([(c["file"], c["from"], c["to"]) for c in rows])
    return found_row(seat, ev, rows, found)


def found_row(seat: str, ev, rows: list, found: dict) -> dict:
    """The credentials row once every source was probed: ok when each required variable (required_credentials) has a
    non-empty value; else the offer names the seat and the missing variables first. Names and files only."""
    refs = list((ev.record.get("credentials") or {}).get("refs") or [])
    missing = missing_credentials(seat, ev, rows, found)
    offer = "; ".join(f"{c['var']} from {c['file']}{'' if c['from'] == c['var'] else ' (' + c['from'] + ')'}: "
                      f"{'found' if found.get(c['to']) else 'absent'}" for c in rows if c["var"] not in missing)
    if missing:
        offer = missing_text(seat, missing, rows) + (f"; {offer}" if offer else "")
    return {"name": f"credentials.{seat}", "need": f"seat-scoped: {', '.join(refs) or 'none'}; required: "
            f"{', '.join(required_credentials(ev)) or 'none'}", "offer": offer[:400], "ok": not missing}


def credentials_record(sources: dict, found: dict) -> dict:
    """platform/credentials.json: each seat's credential variables, their files and whether they were found."""
    return {"scope": "seat", "values": "never recorded",
            "seats": {s: [{**c, "found": bool(found.get(c["to"]))} for c in rows] for s, rows in sources.items()}}


# ------------------------------------------------------------------ the seat drivers
@dataclass
class Driver:
    seat: str
    service: str
    import_path: str
    dir: Path
    proc: subprocess.Popen
    log: object
    spawned: float = field(default_factory=time.time)
    setup: dict | None = None
    told: float | None = None


def driver_env() -> dict:
    env = dk.minimal_env({"PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    env.update({k: os.environ[k] for k in DRIVER_PASS if k in os.environ})
    return env


def spawn(python: str, spec: dict, status_dir: Path) -> Driver:
    """Start one seat driver: its spec in <status_dir>/spec.json, its output in driver.log, its own process group (the
    backend stops the group: the driver and the docker clients it runs)."""
    status_dir.mkdir(parents=True, exist_ok=True)
    canon.write_json(status_dir / "spec.json", spec)
    log = open(status_dir / "driver.log", "ab")
    proc = subprocess.Popen([python, "-m", "framework.backends.seat_driver", str(status_dir / "spec.json")],
                            stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO),
                            env=driver_env(), start_new_session=True)
    return Driver(seat=spec["seat"], service=spec.get("service") or "", import_path=spec["import_path"],
                  dir=status_dir, proc=proc, log=log)


def await_setup(drivers: dict, timeout_s: float, check=None, poll_s: float = 1.0) -> dict:
    """Until every driver has written its setup record; {seat: setup record}. BackendError when one fails or does not
    report within timeout_s (a harness install failure: the Run's provisioning failed)."""
    t_end = time.time() + timeout_s
    pending = set(drivers)
    failed = []
    while pending:
        if check is not None:
            check()                                 # an operator stop
        for s in sorted(pending):
            d = drivers[s]
            st = canon.read_json(d.dir / "setup.json")
            if isinstance(st, dict) and "ok" in st:
                d.setup = st
                pending.discard(s)
                if not st["ok"]:
                    err = st.get("error") or {}
                    failed.append(f"seat {s}: {err.get('type')}: {str(err.get('message'))[-300:]}")
            elif d.proc.poll() is not None:
                pending.discard(s)
                failed.append(f"seat {s}: the seat driver exited with {d.proc.returncode} before its setup record "
                              f"({tail(d.dir / 'driver.log')})")
        if failed:
            break
        if pending and time.time() > t_end:
            failed.append(f"seat(s) {', '.join(sorted(pending))}: no setup record after {timeout_s:g} s")
            break
        if pending:
            time.sleep(poll_s)
    if failed:
        raise BackendError("harness install failed: " + "; ".join(failed))
    return {s: d.setup for s, d in drivers.items()}


def tell_run(d: Driver) -> None:
    """The backend's word: every seat installed, the install-time egress cut: run the harness."""
    try:
        d.proc.stdin.write(b"run\n")
        d.proc.stdin.flush()
        d.proc.stdin.close()
    except (BrokenPipeError, OSError, ValueError) as e:
        raise BackendError(f"seat {d.seat}: the seat driver is gone ({e})") from e
    d.told = time.time()


def stop(d: Driver, wait_s: float = 10.0) -> int | None:
    """Stop a seat driver and the docker clients it runs (its process group: SIGTERM, then SIGKILL); its exit code."""
    if d.proc.poll() is None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(d.proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                d.proc.wait(timeout=wait_s)
                break
            except subprocess.TimeoutExpired:
                continue
    try:
        if d.proc.stdin and not d.proc.stdin.closed:
            d.proc.stdin.close()
    except OSError:
        pass
    try:
        d.log.close()
    except Exception:  # noqa: BLE001
        pass
    return d.proc.poll()


def exit_record(d: Driver) -> dict:
    return canon.read_json(d.dir / "exit.json", {}) or {}


def tail(path: Path, n: int = 300) -> str:
    try:
        return Path(path).read_text(errors="replace")[-n:].replace("\n", " | ")
    except OSError:
        return ""


# ------------------------------------------------------------------ networks: install egress, then internal only
def cut_setup_networks(project: str, seats: dict, groups: dict, setup_nets: dict, events) -> dict:
    """Disconnect every seat's container from its setup networks (Harbor: after all seats are set up, before any
    runs), then check every container of every seat group is on internal networks only. seats: {seat: container id};
    groups: {seat: [container ids of its group]}; setup_nets: {seat: [compose network names]}. {seat: [cut]}; a
    container still on a network with a way out is a BackendError (never a match with internet in a seat)."""
    out = {}
    for s, cid in seats.items():
        c = (dk.inspect([cid]) or [{}])[0]
        nets = list(((c.get("NetworkSettings") or {}).get("Networks") or {}).keys())
        out[s] = []
        for net in setup_nets.get(s) or []:
            full = f"{project}_{net}"
            if full not in nets:
                continue
            r = dk.sh(["docker", "network", "disconnect", "-f", full, cid], timeout=120)
            if r.returncode != 0:
                raise BackendError(f"seat {s}: could not cut its install network {net}: {r.stderr.strip()[-200:]}")
            events.add("egress_cut", seat=s, network=net, container=cid[:12])
            out[s].append(net)
    internal: dict = {}
    for s, cids in groups.items():
        for c in dk.inspect(cids):
            for n in ((c.get("NetworkSettings") or {}).get("Networks") or {}):
                if n not in internal:
                    r = dk.sh(["docker", "network", "inspect", "-f", "{{.Internal}}", n], timeout=60)
                    internal[n] = r.stdout.strip() == "true"
                if not internal[n]:
                    raise BackendError(f"seat {s}: container {str(c.get('Name', '')).lstrip('/')} is still on {n}, "
                                       "a network with a way out (the match never starts with internet in a seat)")
    return out


def seat_runtime(ev, d: Driver | None, cut: list, creds: list, installed: dict | None) -> dict:
    """fingerprint.json seat_runtime.<seat>: what ran the seat (adapter and its digest, the harness version the
    adapter installed, the adapters' runtime), the install times, the egress cut, the credential names (no value)."""
    from .harbor import FORK, pin  # noqa: PLC0415
    h = ev.record.get("harness") or {}
    out = {"adapter": import_path(ev), "adapter_digest": (h.get("adapter") or {}).get("digest"),
           "harness": h.get("name"), "harness_version_declared": h.get("version"),
           "runner": "seat_driver" if d is not None else "builtin"}
    if d is not None:
        st = d.setup or canon.read_json(d.dir / "setup.json", {}) or {}
        agent = st.get("agent") or {}
        out.update(harness_version_installed=agent.get("version"), agent_name=agent.get("name"),
                   adapters_runtime={"harbor": f"{FORK}@{(pin() or 'unpinned')[:12]}",
                                     "python": st.get("python")},
                   install={"started": st.get("started_at"), "finished": st.get("finished_at")})
        ex = exit_record(d)
        out["harness_run"] = {k: ex.get(k) for k in ("started_at", "finished_at", "ok") if k in ex}
        if ex.get("exception"):
            out["harness_run"]["exception"] = (ex.get("exception") or {}).get("type")
    out["egress_cut"] = list(cut or [])
    out["credentials"] = [{"var": c["var"], "file": c["file"], "from": c["from"], "found": c.get("found")}
                          for c in creds or []]
    if installed:
        out["install_event"] = installed
    return out
