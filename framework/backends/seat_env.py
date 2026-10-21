"""A Harbor environment over one seat container of a ComposeBackend match (model entries on ComposeBackend; the IMPL-RUN
handoff impl_run_1020.md §7.5 lists what lifting "built-in entries only" takes).

The seat adapters in players/harnesses are Harbor installed agents: they install and run their harness only through
the `environment` they are given (exec / upload / download, as a user, with environment variables). SeatEnvironment
gives them that interface over one running container of our own compose project, with Harbor's semantics where a
seat depends on them (harbor environments/docker: _compose_exec, service_upload_file, _tar_file):

    exec(command, cwd, env, timeout_sec, user)  docker exec [-w CWD] [-e K=V ...] [-u USER] CID bash -c COMMAND, its
                                                stderr merged into stdout (as Harbor's compose exec); user None = the
                                                default user (the task's [agent] user: a gen-2 seat runs the harness
                                                as the non-root `player`; installs ask for root); a timeout ends the
                                                docker exec client and raises RuntimeError, as Harbor's does
    upload_file / upload_dir                    a tar with owner 0:0 unpacked as root (Harbor's tar path)
    download_file / download_dir                docker cp out of the container
    holds_seat = True                           the backend, not the adapter, holds the seat until match end + grace
                                                and reclaims it (players/harnesses/seat_session.run_seat returns when
                                                the harness exits: its exit is an event)

Standard library only: the seat driver (seat_driver.py) imports it under the pinned Harbor fork's interpreter, the
backend's unit tests under the Runner's. No credential ever passes through here: the seat gets none (the metering
proxy in the world container holds them).
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import io
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass
class Result:
    """Harbor's ExecResult shape (used when the Harbor package is not importable: the unit tests)."""
    stdout: str | None = None
    stderr: str | None = None
    return_code: int = 0


def exec_result(stdout: str | None, stderr: str | None, rc: int):
    try:
        from harbor.environments.base import ExecResult  # noqa: PLC0415  (the adapters' own result type)
        return ExecResult(stdout=stdout, stderr=stderr, return_code=rc)
    except ImportError:
        return Result(stdout, stderr, rc)


def _owner_root(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def tar_file(source: Path | str, arcname: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        t.add(str(source), arcname=arcname, filter=_owner_root)
    return buf.getvalue()


def tar_dir_contents(source: Path | str) -> bytes:
    src = Path(source)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for p in sorted(src.rglob("*")):
            t.add(str(p), arcname=p.relative_to(src).as_posix(), recursive=False, filter=_owner_root)
    return buf.getvalue()


async def _terminate(proc) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
        await asyncio.wait_for(proc.wait(), timeout=5)
    except (ProcessLookupError, asyncio.TimeoutError):
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass


class SeatEnvironment:
    """The environment a seat adapter gets on ComposeBackend: one container, addressed by its ID."""

    holds_seat = True              # seat_session.run_seat: the backend keeps and reclaims the seat (rule 3)

    def __init__(self, container: str, service: str = "", default_user: str | int | None = None,
                 docker: str = "docker"):
        self.container = container
        self.seat_service = service
        self.default_user = default_user
        self.docker = docker
        self._overlays: contextvars.ContextVar = contextvars.ContextVar(f"seat_env_{id(self)}", default=())

    # ---------------------------------------------------------------- Harbor's environment interface
    def _merge_env(self, env: dict | None) -> dict | None:
        merged = dict(env or {})
        for o in self._overlays.get():
            merged.update(o)
        return merged or None

    @contextlib.contextmanager
    def scoped_exec_env(self, env: dict):
        if not env:
            yield
            return
        token = self._overlays.set((*self._overlays.get(), dict(env)))
        try:
            yield
        finally:
            self._overlays.reset(token)

    def exec_argv(self, command: str, cwd: str | None = None, env: dict | None = None,
                  user: str | int | None = None) -> list[str]:
        argv = [self.docker, "exec"]
        if cwd:
            argv += ["-w", cwd]
        for k, v in (env or {}).items():
            argv += ["-e", f"{k}={v}"]
        user = user if user is not None else self.default_user
        if user is not None:
            argv += ["-u", str(user)]
        return argv + [self.container, "bash", "-c", command]

    async def exec(self, command: str, cwd: str | None = None, env: dict | None = None,
                   timeout_sec: int | float | None = None, user: str | int | None = None):
        argv = self.exec_argv(command, cwd, self._merge_env(env), user)
        out, rc = await self._run(argv, timeout_sec=timeout_sec)
        return exec_result(out.decode(errors="replace") if out else None, None, rc)

    async def is_dir(self, path: str, user: str | int | None = None) -> bool:
        return (await self.exec(f"test -d {_q(path)}", user=user, timeout_sec=60)).return_code == 0

    async def is_file(self, path: str, user: str | int | None = None) -> bool:
        return (await self.exec(f"test -f {_q(path)}", user=user, timeout_sec=60)).return_code == 0

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        to_dir = target_path.endswith("/")
        if not to_dir:
            _, rc = await self._run([self.docker, "exec", "-u", "root", self.container, "test", "-d", target_path],
                                    timeout_sec=60)
            to_dir = rc == 0
        if to_dir:
            d, name = target_path.rstrip("/") or "/", Path(source_path).name
        else:
            t = PurePosixPath(target_path)
            d, name = t.parent.as_posix(), t.name
        await self._extract(tar_file(source_path, name), d)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        await self._extract(tar_dir_contents(source_dir), target_dir)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        await self._check([self.docker, "cp", f"{self.container}:{source_path}", str(target_path)])

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        Path(target_dir).mkdir(parents=True, exist_ok=True)
        await self._check([self.docker, "cp", f"{self.container}:{source_dir.rstrip('/')}/.", str(target_dir)])

    # ---------------------------------------------------------------- docker calls
    async def _extract(self, data: bytes, target_dir: str) -> None:
        await self._check([self.docker, "exec", "-u", "root", self.container, "mkdir", "-p", target_dir])
        await self._check([self.docker, "exec", "-i", "-u", "root", self.container, "tar", "-xf", "-", "-C",
                           target_dir], stdin=data)

    async def _check(self, argv: list[str], stdin: bytes | None = None) -> None:
        out, rc = await self._run(argv, stdin=stdin, timeout_sec=1800)
        if rc != 0:
            tail = (out or b"").decode(errors="replace")[-400:]
            raise RuntimeError(f"{' '.join(argv[:3])} ... failed ({rc}): {tail}")

    async def _run(self, argv: list[str], stdin: bytes | None = None,
                   timeout_sec: int | float | None = None) -> tuple[bytes, int]:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            if timeout_sec:
                out, _ = await asyncio.wait_for(proc.communicate(input=stdin), timeout=timeout_sec)
            else:
                out, _ = await proc.communicate(input=stdin)
        except asyncio.TimeoutError:
            await _terminate(proc)
            raise RuntimeError(f"Command timed out after {timeout_sec} seconds") from None
        except BaseException:                  # cancelled (the adapter gave up on it): no docker client left behind
            await _terminate(proc)
            raise
        return out or b"", proc.returncode or 0


def _q(s: str) -> str:
    import shlex  # noqa: PLC0415
    return shlex.quote(s)
