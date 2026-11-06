"""The live credential check before every start of a Run (the first one and every rerun of the same fixture).

The pre-start check (framework/backends/model_seats.py credential_row) sees whether each model seat's credential
variables are SET in their files. It cannot see whether the account still ACCEPTS them: a subscription whose login was
replaced during a long session (a plan change logs the old login out) keeps its old token in the delivered file, and
every model call of that seat then answers 401. A rerun the Runner makes of a void Run reads the credential files again
(every backend loads them anew at each start: docker.CRED_LOADER at the compose `up`, ApptainerBackend._credentials,
the seat's login dir at its setup), so it plays on whatever is in those files: when nobody re-delivered them, the same
stale credentials.

So before each start the Runner makes ONE cheap probe call per model seat with the seat's own credentials
through the players' probe (players/metering/cred_probe.py: per gateway route, the provider's no-cost usage / key
endpoint where one exists, else a one-token call; this module names no provider and only passes the seat's route),
run in a child process that loads the values from their files itself (docker.CRED_LOADER: this process holds names and
paths only). A seat whose account rejects the probe (401, or a JSON 403) makes the row credentials.<seat>.live unmet
(category harness: never waived), the start is refused before anything ran (a refused Run does not count against the
fixture's reruns), and the Runner records the platform event credentials_stale {seat, route, status, files} in the
refused Run's platform/events.jsonl. Whoever delivers the credentials (the operator, a driver) re-delivers fresh ones to
the same files and starts the fixture again; or, with credential_wait_s > 0, the Runner itself waits that long for the
files to change and tries again. A probe without a verdict (429, 5xx, a network error) never refuses a start: it is
recorded and the match's own monitor (framework/run/monitor.py seat_auth_breach) still guards it.

Not probed: a seat whose credentials are a file on a remote site (remote:PATH: read there by the job's controller), a
subscription logged in inside the seat (auth=seat: the proxy holds nothing), a seat with no credential source.

Switch: Runner option credential_probe (else $EO_CREDENTIAL_PROBE): on (default) | off.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "players" / "metering" / "cred_probe.py"   # the players' per-route probe definitions
TIMEOUT_S = float(os.environ.get("EO_CREDENTIAL_PROBE_TIMEOUT_S", 30.0))
WAIT_POLL_S = 5.0
# the runner's environment variables the probe's child may see (no credential among them): the upstream overrides the
# seat's proxy also reads, the egress proxy, and the locale / path basics docker.minimal_env keeps
PASS_ENV_PREFIXES = ("THINK_",)
PASS_ENV = ("EO_SELFHOST_ROUTES", "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy", "SSL_CERT_FILE",
            "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE")
STALE_EVENT = "credentials_stale"


def enabled(options: dict) -> bool:
    v = str(options.get("credential_probe") or os.environ.get("EO_CREDENTIAL_PROBE") or "on").lower()
    return v not in ("off", "0", "false", "no")


def wait_s(options: dict) -> float:
    """How long the Runner waits for re-delivered credential files after a stale probe (0: it stops at once)."""
    v = options.get("credential_wait_s")
    if v is None:
        v = os.environ.get("EO_CREDENTIAL_WAIT_S") or 0
    try:
        return max(0.0, float(v))
    except (TypeError, ValueError):
        return 0.0


def targets(backend, ents: dict) -> list[dict]:
    """The model seats to probe: [{seat, route, model, env, secrets [(file, variable in it, exported name)], files}].
    Names and paths only. A backend without file credentials (no `credentials` / `env_file`: Fake, Harbor's own) and
    a seat without a local credential source give none."""
    from framework.backends import model_seats as ms  # noqa: PLC0415
    from framework.run import entries as entmod  # noqa: PLC0415
    explicit = getattr(backend, "credentials", None)
    env_file = getattr(backend, "env_file", None)
    if explicit is None and env_file is None:
        return []
    out = []
    for s, ev in sorted(ents.items()):
        if getattr(ev, "builtin", False) or not ms.is_adapter(ev) or not ms.required_credentials(ev):
            continue
        rows = [c for c in ms.credential_sources(s, ev, env_file, explicit) if not str(c["file"]).startswith("remote:")]
        if not rows:
            continue
        try:
            route = ms.seat_route(ev)
            senv = entmod.seat_env(ev, s)
        except (KeyError, ValueError):
            continue
        env = {k[:-len(s) - 1]: v for k, v in senv.items() if k.endswith(f"_{s}") and k.startswith("THINK_") and v}
        model = (env.get("THINK_CHATGPT_MODEL") or env.get("THINK_MODEL") or "").split(",")[0].strip() or None
        out.append({"seat": s, "route": route, "model": model, "env": env,
                    "secrets": [(c["file"], c["from"], c["var"]) for c in rows],
                    "files": sorted({str(c["file"]) for c in rows})})
    return out


def probe(t: dict, timeout: float | None = None) -> dict:
    """One seat's probe in a child that loads its credentials from their files: {seat, route, result, status, why}."""
    from framework.backends import docker as dk  # noqa: PLC0415
    timeout = TIMEOUT_S if timeout is None else float(timeout)
    env = dk.minimal_env({k: v for k, v in os.environ.items() if k in PASS_ENV or k.startswith(PASS_ENV_PREFIXES)})
    env.update(t.get("env") or {})
    cmd = [sys.executable, "-I", str(PROBE), t["route"], "--timeout", str(timeout)] + \
        (["--model", t["model"]] if t.get("model") else [])
    argv, env = dk.with_secrets(cmd, env, t["secrets"])
    base = {"seat": t["seat"], "route": t["route"], "files": t["files"]}
    try:
        r = dk.sh(argv, timeout=timeout + 30, env=env)
    except Exception as e:  # noqa: BLE001  (the probe could not run: no verdict)
        return {**base, "result": "unknown", "status": None, "why": f"probe did not run: {type(e).__name__}"}
    line = next((x for x in reversed((r.stdout or "").splitlines()) if x.startswith("{")), "")
    try:
        got = json.loads(line)
    except ValueError:
        return {**base, "result": "unknown", "status": None, "why": f"probe rc {r.returncode}, no answer"}
    return {**base, "result": got.get("result") or "unknown", "status": got.get("status"),
            "why": str(got.get("why") or "")[:200]}


def row(p: dict) -> dict:
    """The pre-start row credentials.<seat>.live of one probe (names, the route and the HTTP status only)."""
    need = "the seat's account accepts its credentials (one probe call before the start)"
    st = f" ({p['status']})" if p.get("status") is not None else ""
    if p["result"] == "stale":
        offer = (f"credentials stale: {p['route']} answered{st} to the probe; re-deliver the seat's credentials "
                 f"({', '.join(p['files'])}) and start again")
    else:
        offer = f"{p['route']}: {p['result']}{st}" + (f": {p['why']}" if p.get("why") else "")
    return {"name": f"credentials.{p['seat']}.live", "need": need, "offer": offer[:400], "ok": p["result"] != "stale"}


def check(backend, ents: dict, options: dict, timeout: float | None = None) -> list[dict]:
    """Every probe of this start ([] when the switch is off or there is nothing to probe)."""
    if not enabled(options):
        return []
    return [probe(t, timeout) for t in targets(backend, ents)]


def stale(probes: list) -> list:
    return [p for p in probes or [] if p.get("result") == "stale"]


def record(run_dir: Path, probes: list) -> None:
    """platform/credential_probe.json (every probe), and one credentials_stale event per rejected seat in
    platform/events.jsonl (what a driver reads to re-deliver the seat's credentials)."""
    if not probes:
        return
    from framework.run import canon, ids  # noqa: PLC0415
    d = Path(run_dir) / "platform"
    d.mkdir(parents=True, exist_ok=True)
    canon.write_json(d / "credential_probe.json", {"schema": "eo-credential-probe/1", "at": ids.utc_now(),
                                                   "probes": probes})
    t = time.time()
    with (d / "events.jsonl").open("a") as f:
        for p in stale(probes):
            f.write(json.dumps({"at": ids.utc_of(t), "t": round(t, 3), "ev": STALE_EVENT, "seat": p["seat"],
                                "route": p["route"], "status": p.get("status"), "files": p["files"],
                                "action": "re-deliver the seat's credentials, then start again"},
                               sort_keys=True) + "\n")


def files_signature(files) -> tuple:
    """What changes when a credential file is re-delivered (written anew or replaced): its inode, size and mtime."""
    out = []
    for f in sorted(set(files or [])):
        try:
            st = os.stat(f)
            out.append((f, st.st_ino, st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((f, None, None, None))
    return tuple(out)


def await_redelivery(files, limit_s: float, pause, poll_s: float | None = None) -> bool:
    """Wait up to limit_s for any of `files` to change (pause: the Runner's interruptible sleep); True when one did."""
    poll = WAIT_POLL_S if poll_s is None else float(poll_s)
    before = files_signature(files)
    t_end = time.time() + limit_s
    while time.time() < t_end:
        pause(min(poll, max(0.0, t_end - time.time())))
        if files_signature(files) != before:
            return True
    return False
