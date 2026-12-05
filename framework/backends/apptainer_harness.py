"""Model seats on ApptainerBackend: the seat adapters of players/harnesses, unchanged.

An apptainer seat never has a network, not even while its harness is installed, and it has no root. So the install
moves before the match, to this host (docker, egress): the adapter's own setup() runs once against a container of
the Task's seat image, through the same seat driver as on ComposeBackend, and the container is committed as the
"installed seat image" (labels: the base image, the adapter and its digest, the harness version it installed, the
pinned Harbor fork). It is converted to a SIF like every other image. In the match the adapter runs in its seat
driver (a driver image: python + the pinned Harbor fork, framework/ and players/ from the Run), in a job step of its
own, and reaches its seat only through the exec channel (apptainer_node/exec_agent.py, seat_env.ExecChannelEnvironment);
its setup() runs again there and finds the harness at the requested version (Harbor's installs skip then).

    installed_image(task, entry, seat, base_tag, run_dir)  -> {"tag", "record"}   (built once per key, then reused)
    driver_image()                                         -> the driver image's tag (built once per Harbor pin)
    driver_spec(task, entry, seat, plan)                   -> (seat driver spec, the seat's instruction)
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from framework.run import canon
from . import docker as dk
from . import model_seats as ms
from .base import BackendError

INSTALL_LIMITS = ["--pids-limit", "1024", "--memory", "8g"]
LOGIN_MOUNT = "/eo/login"          # a subscription login the harness reads itself, in the driver step (read-only)


def why_not(entry) -> str | None:
    """None when this host can prepare the entry's seat (docker for the install, the pinned Harbor fork's python)."""
    if not shutil.which("docker"):
        return "ApptainerBackend installs a model seat's harness with docker on the submit host: no docker here"
    if not ms.adapter_python():
        return "no interpreter of the pinned Harbor fork for the seat adapters (set HARBOR or EO_ADAPTER_PYTHON)"
    return None


def _adapter_env() -> dict:
    """The seat adapters' interpreter as a driver image needs it: its Python version, its site-packages and the
    Harbor package's own directory (an editable install keeps it outside site-packages)."""
    py = ms.adapter_python()
    if not py:
        raise BackendError("no interpreter of the pinned Harbor fork (HARBOR / EO_ADAPTER_PYTHON)")
    code = ("import harbor, json, pathlib, sys, sysconfig; print(json.dumps({'version': '%d.%d' % sys.version_info[:2], "
            "'purelib': sysconfig.get_paths()['purelib'], 'harbor': str(pathlib.Path(harbor.__file__).parent)}))")
    out = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise BackendError(f"the Harbor fork's interpreter cannot import harbor: {out.stderr[-300:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def install_key(entry, base_id: str) -> str:
    h = entry.record.get("harness") or {}
    key = {"format": 2,                                  # 2: the agent's home readable by any user (apptainer)
           "base": base_id, "adapter": ms.import_path(entry), "adapter_digest": (h.get("adapter") or {}).get("digest"),
           "harness": h.get("name"), "version": h.get("version"), "model": entry.player.get("model"),
           "agent_kwargs": entry.player.get("agent_kwargs") or {}}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def installed_image(task, entry, seat: str, base_tag: str, run_dir: Path, log=print) -> dict:
    """The Task's seat image with the entry's harness installed by its adapter's setup() (docker, with egress)."""
    base = dk.image_identity(base_tag)
    if not base.get("id"):
        raise BackendError(f"seat image {base_tag} missing")
    key = install_key(entry, base["id"])
    tag = f"eo-seat-installed/{dk.slug(task.key, 30)}:{key}"
    if dk.image_present(tag):
        lab = json.loads(dk.sh(["docker", "image", "inspect", tag, "--format", "{{json .Config.Labels}}"],
                               timeout=60).stdout or "{}") or {}
        rec = json.loads(lab.get("eo.installed") or "{}")
        return {"tag": tag, "record": rec}
    py = ms.adapter_python()
    seats = ms.task_seats(task.path)
    user = ms.agent_user(task.path)
    d = Path(run_dir) / "platform" / "seats" / seat / "install"
    d.mkdir(parents=True, exist_ok=True)
    name = f"eo-install-{key}-{int(time.time())}"
    log(f"installing {ms.import_path(entry)} into {base_tag} (docker, with egress) -> {tag}")
    dk.sh(["docker", "run", "-d", "--name", name, *INSTALL_LIMITS, "--entrypoint", "sh", base_tag, "-c",
           "sleep infinity"], timeout=300, check=True)
    try:
        cid = dk.sh(["docker", "inspect", "-f", "{{.Id}}", name], timeout=60).stdout.strip()
        (d / "instruction.md").write_text("install only\n")
        spec = {"seat": seat, "container": cid, "service": name, "user": user, "import_path": ms.import_path(entry),
                "model_name": entry.player.get("model") or None,
                "kwargs": ms.adapter_kwargs(entry, seats.get(seat) or {}, task.path, {}),
                "instruction_file": str(d / "instruction.md"), "logs_dir": str(d / "agent_host"),
                "status_dir": str(d), "setup_timeout_s": max(900.0, ms.setup_timeout_s()),
                "session_id": f"install__{key}"}
        drv = ms.spawn(py, spec, d)
        try:
            st = ms.await_setup({seat: drv}, spec["setup_timeout_s"] + 120)[seat]
        finally:
            ms.stop(drv)
        # the agent user's home (the harness lives there) readable by every user: on the node the seat runs as the
        # job's user, not as the image's (a setuid runtime shows the image's owners as they are)
        home = f"/home/{user}" if user and user != "root" else "/root"
        dk.sh(["docker", "exec", "-u", "root", cid, "sh", "-c", f"chmod -R a+rX {home} /installed-agent 2>/dev/null; "
               "true"], timeout=600)
        agent = st.get("agent") or {}
        from .harbor import FORK, pin  # noqa: PLC0415
        rec = {"base": base["id"], "base_ref": base_tag, "adapter": ms.import_path(entry),
               "adapter_digest": ((entry.record.get("harness") or {}).get("adapter") or {}).get("digest"),
               "harness": agent.get("name"), "harness_version_installed": agent.get("version"),
               "harbor": f"{FORK}@{(pin() or 'unpinned')[:12]}", "installed_at": st.get("finished_at"),
               "key": key}
        dk.sh(["docker", "commit", "--change", "LABEL eo.installed=" + json.dumps(json.dumps(rec, sort_keys=True)),
               cid, tag], timeout=1800, check=True)
        canon.write_json(d / "installed.json", rec)
        return {"tag": tag, "record": rec}
    finally:
        dk.sh(["docker", "rm", "-f", name], timeout=120)


def normalize_modes(root: Path) -> None:
    """Every file readable and every directory enterable by other users (a+rX): a copy keeps this host's modes, and a
    venv made under a restrictive umask or a directory ACL (other::---) would leave the image's non-root user unable
    to import its packages."""
    import os  # noqa: PLC0415
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | 0o555)
        for n in filenames:
            q = os.path.join(dirpath, n)
            if not os.path.islink(q):
                os.chmod(q, os.stat(q).st_mode | 0o444)


def driver_image(log=print) -> str:
    """python:<the adapters' version>-slim with the adapters' interpreter's packages (the pinned Harbor fork and its
    dependencies; an editable Harbor is copied in as a package)."""
    from .harbor import pin  # noqa: PLC0415
    env = _adapter_env()
    sp, hb = Path(env["purelib"]), Path(env["harbor"])
    tag = f"eo-seat-driver:{(pin() or 'unpinned')[:12]}-py{env['version']}-{dk.tree_hash(hb)[:8]}"
    if dk.image_present(tag):
        return tag
    base = f"python:{env['version']}-slim"
    dk.ensure_image(base, log=log)
    log(f"building the seat driver image {tag} ({base}, {sp})")
    with tempfile.TemporaryDirectory(prefix="eo-driver-") as tmp:
        dst = Path(tmp) / "site-packages"
        shutil.copytree(sp, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if not (dst / "harbor").is_dir():                # an editable install: the package itself
            shutil.copytree(hb, dst / "harbor", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for pth in dst.glob("*.pth"):                    # paths of this host mean nothing in the image
            if "harbor" in pth.name:
                pth.unlink()
        normalize_modes(dst)                             # readable by the seat driver's non-root user
        (Path(tmp) / "Dockerfile").write_text(
            f"FROM {base}\nCOPY site-packages /usr/local/lib/python{env['version']}/site-packages\n"
            "RUN python3 -c 'import harbor'\n")
        dk.sh(["docker", "build", "-q", "-t", tag, tmp], timeout=3600, check=True)
    return tag


def driver_spec(task, entry, seat: str, plan) -> tuple[dict, str]:
    """The seat driver's spec on the node: the seat by its exec channel, its files in the driver step's mounts."""
    seats = ms.task_seats(task.path)
    remote = ms.remote_login(entry)                   # the login folder the operator placed on the site, if any
    acct = ms.account_kwargs(entry, remote=remote is not None)   # the user's account (as on Harbor); a login the
    login_host = acct.get("login_dir")                # harness reads itself is bound read-only into the driver step at
    if login_host:                                    # LOGIN_MOUNT (login_dir: the same path on the node)
        acct["login_dir"] = LOGIN_MOUNT
    more = {**acct, **dict((plan.options.get("seat_kwargs") or {}).get(seat) or {})}
    if ms.import_path(entry) == ms.STUB_SEAT:         # the re-wake test seat: the reference program the backend
        more.setdefault("solution_dir", "/eo/logs/solution")   # staged into the driver's logs mount (apptainer.py)
    if plan.carry_out:                                # persistent: the Entry's resume policy (none | last), as on the
        from framework.run import entries as entmod   # noqa: PLC0415  docker backends
        more.setdefault("resume", entmod.resume_policy(entry))
    spec = {"seat": seat, "container": "unix:/eo/x/exec.sock", "service": task.services[seat], "user": None,
            "import_path": ms.import_path(entry), "model_name": entry.player.get("model") or None,
            "kwargs": ms.adapter_kwargs(entry, seats.get(seat) or {}, task.path, more),
            "instruction_file": "/eo/status/instruction.md", "logs_dir": "/eo/logs", "status_dir": "/eo/status",
            "setup_timeout_s": ms.setup_timeout_s(), "session_id": f"{plan.run_id.replace('/', '_')}__seat_{seat}"}
    if login_host and more.get("login_dir") == LOGIN_MOUNT:
        spec["login_host_dir"] = login_host           # apptainer_plan binds it (read-only) into the driver step
        if remote is not None:                        # remote_login_dir: the node checks it before any seat
            spec["login_check"] = {"files": list(remote.files), "required": list(remote.required)}   # starts
    brief = ms.plan_brief(plan, task)          # a competition's fixture: the instruction the Runner composed
    return spec, (brief["instruction"][seat] if brief is not None else ms.instruction(task.path, seats.get(seat) or {}))
