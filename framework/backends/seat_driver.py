"""One model seat's harness adapter on ComposeBackend: a child process of the Runner, one per seat, under the pinned
Harbor fork's interpreter (the adapters in players/harnesses are Harbor installed agents; the Runner's interpreter has
no Harbor package).

    python -m framework.backends.seat_driver SPEC.json

SPEC (written by ComposeBackend into the Run's platform/seats/<seat>/spec.json, by ApptainerBackend into the seat's
driver directory, its container then "unix:<the seat's exec channel>"; no secret in it): seat, container,
service, user, import_path, model_name, kwargs, instruction_file, logs_dir, status_dir, setup_timeout_s, session_id.

1. setup: the adapter's setup() through a SeatEnvironment on the seat's container: its harness installed (system
   packages as root, the harness as the seat's user) while the seat still has its install-time egress network
   -> <status_dir>/setup.json.
2. the backend's word on stdin: "run" once every seat is installed and the install-time egress is cut; end of input
   without it (the backend gave up) ends the driver without running anything.
3. run: the adapter's run() (model guard, seat session = the start barrier, the harness under run_seat, which on a
   SeatEnvironment returns when the harness exits: the backend holds the seat until match end + grace)
   -> <status_dir>/exit.json.

Exit code: 0 the harness ended without an exception, 1 it raised, 2 setup failed, 3 told not to run.
The backend stops a driver whose harness still runs at match end + grace (its process group: SIGTERM, then SIGKILL).
"""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import sys
import time
from pathlib import Path


def _utc(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1000):03d}Z"


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def _exc(e: BaseException) -> dict:
    return {"type": type(e).__name__, "message": str(e)[-600:]}


def load_class(import_path: str):
    mod, _, cls = import_path.partition(":")
    if not mod or not cls:
        raise ValueError(f"not an adapter import path (module:Class): {import_path!r}")
    return getattr(importlib.import_module(mod), cls)


def _extra_env(agent) -> dict:
    try:
        return dict(getattr(agent, "extra_env", None) or {})
    except Exception:  # noqa: BLE001
        return {}


def agent_info(agent) -> dict:
    try:
        info = agent.to_agent_info()
        return info.model_dump(mode="json") if hasattr(info, "model_dump") else dict(info)
    except Exception:  # noqa: BLE001
        return {"name": getattr(agent, "name", lambda: None)(), "version": getattr(agent, "_version", None)}


async def drive(spec: dict, stdin=None) -> int:
    from framework.backends.seat_env import environment_for  # noqa: PLC0415

    status = Path(spec["status_dir"])
    status.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(f"eo.seat.{spec['seat']}")
    # docker exec on ComposeBackend; the seat's exec channel (container "unix:<socket>") on ApptainerBackend
    env = environment_for(spec["container"], spec.get("service") or "", default_user=spec.get("user"))
    setup = {"seat": spec["seat"], "import_path": spec["import_path"], "model_name": spec.get("model_name"),
             "python": sys.version.split()[0], "started_at": _utc(time.time())}
    try:
        cls = load_class(spec["import_path"])
        logs_dir = Path(spec["logs_dir"])
        logs_dir.mkdir(parents=True, exist_ok=True)
        agent = cls(logs_dir=logs_dir, model_name=spec.get("model_name") or None, logger=log,
                    **dict(spec.get("kwargs") or {}))
        agent.session_id = spec.get("session_id")
        with env.scoped_exec_env(_extra_env(agent)):       # as Harbor's trial: the agent's own env on its execs
            await asyncio.wait_for(agent.setup(environment=env), timeout=float(spec.get("setup_timeout_s") or 360))
    except BaseException as e:  # noqa: BLE001  (a failed install, a timeout, an adapter that does not load)
        if isinstance(e, asyncio.TimeoutError):
            e = TimeoutError(f"seat {spec['seat']}: harness setup timed out after {spec.get('setup_timeout_s')} s")
        setup.update(ok=False, error=_exc(e), finished_at=_utc(time.time()))
        _write(status / "setup.json", setup)
        log.error("setup failed: %r", e)
        return 2
    setup.update(ok=True, agent=agent_info(agent), finished_at=_utc(time.time()))
    _write(status / "setup.json", setup)
    log.info("setup done: %s", setup["agent"])

    stdin = stdin or sys.stdin
    word = await asyncio.get_running_loop().run_in_executor(None, stdin.readline)
    if word.strip() != "run":
        _write(status / "exit.json", {"ran": False, "at": _utc(time.time()), "why": "the backend did not start it"})
        return 3

    instruction = Path(spec["instruction_file"]).read_text()
    ctx = None
    try:
        from harbor.models.agent.context import AgentContext  # noqa: PLC0415
        ctx = AgentContext()
    except ImportError:          # the unit tests' stand-in adapters take any context
        ctx = {}
    rec = {"ran": True, "started_at": _utc(time.time())}
    _write(status / "run.json", rec)
    code = 0
    try:
        with env.scoped_exec_env(_extra_env(agent)):
            await agent.run(instruction=instruction, environment=env, context=ctx)
        rec["ok"] = True
    except BaseException as e:  # noqa: BLE001  (the harness exited non-zero, or the adapter failed)
        rec.update(ok=False, exception=_exc(e))
        code = 1
    rec["finished_at"] = _utc(time.time())
    rec["finished_t"] = round(time.time(), 3)
    try:
        if hasattr(ctx, "model_dump"):
            rec["context"] = {k: v for k, v in ctx.model_dump(mode="json").items() if v not in (None, [], {})}
    except Exception:  # noqa: BLE001
        pass
    _write(status / "exit.json", rec)
    log.info("harness ended: %s", "ok" if rec["ok"] else rec.get("exception"))
    return code


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 64
    spec = json.loads(Path(argv[0]).read_text())
    level = os.environ.get("EO_SEAT_LOG_LEVEL", "INFO")
    logging.basicConfig(level=level, stream=sys.stderr, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for handler in logging.getLogger().handlers:       # Harbor's own loggers run at DEBUG: the handler decides
        handler.setLevel(level)
    return asyncio.run(drive(spec))


if __name__ == "__main__":
    sys.exit(main())
