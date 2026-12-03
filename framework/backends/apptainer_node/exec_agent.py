#!/usr/bin/env python3
"""The exec channel of a model seat in an apptainer match: inside the seat's container (as the seat's user), a unix
socket that only the seat's driver step mounts. Through it the seat adapter (players/harnesses, unchanged) does what
it does through `docker exec` / `docker cp` on the docker backends (seat_env.ExecChannelEnvironment is the client).

    exec_agent.py SOCKET

One request per connection: a JSON line, then (put) `len` bytes; one answer: a JSON line {"rc", "len", ...}, then
`len` bytes.
  {"op": "exec", "command", "cwd", "env", "timeout"}   bash -c COMMAND (stderr merged into stdout, as Harbor's
                                                       compose exec); the answer when the command exits (its
                                                       output so far; a background child keeping the pipe open does
                                                       not hold the answer, as with docker exec); a timeout kills
                                                       the command's process group (rc 124, "timed_out")
  {"op": "put", "dir", "len", "private"?} + tar        unpacked into DIR (made first; 0700 when private); every
                                                       file is created owner-only and then given its tar mode
                                                       (a credential-class upload stays owner-only throughout)
  {"op": "get", "path"}                                a tar of PATH (its last component as the top entry; "DIR/."
                                                       for the contents only), as `docker cp CID:PATH -`
Standard library only.
"""
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time


TAR_KW = {"filter": "fully_trusted"} if hasattr(tarfile, "fully_trusted_filter") else {}   # names checked above

def recv_line(c):
    buf = b""
    while not buf.endswith(b"\n"):
        b = c.recv(1)
        if not b:
            break
        buf += b
    return buf


def recv_n(c, n):
    out = bytearray()
    while len(out) < n:
        b = c.recv(min(1 << 20, n - len(out)))
        if not b:
            break
        out += b
    return bytes(out)


def answer(c, head, data=b""):
    head = dict(head, len=len(data))
    c.sendall(json.dumps(head).encode() + b"\n" + data)


def run_exec(req):
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in (req.get("env") or {}).items()})
    cwd = req.get("cwd") or None
    if cwd and not os.path.isdir(cwd):
        return {"rc": 1}, f"cd: {cwd}: no such directory\n".encode()
    p = subprocess.Popen(["bash", "-c", req.get("command") or "true"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd, env=env,
                         start_new_session=True)
    chunks = []

    def read():
        try:
            for b in iter(lambda: p.stdout.read1(65536) if hasattr(p.stdout, "read1") else p.stdout.read(65536), b""):
                chunks.append(b)
        except (OSError, ValueError):
            pass
    t = threading.Thread(target=read, daemon=True)
    t.start()
    timed_out = False
    try:
        p.wait(timeout=float(req["timeout"]) if req.get("timeout") else None)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.wait()
    t.join(timeout=1.0)                 # a background child may hold the pipe: answer anyway
    head = {"rc": 124 if timed_out else p.returncode}
    if timed_out:
        head["timed_out"] = True
    return head, b"".join(chunks)


def _put_file(t, m, p):
    """A regular file: written to an owner-only temporary next to P (os.open mode 0600, so under any umask), given its
    tar mode, then renamed over P. Nobody else can read it before its mode says so."""
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = os.path.join(os.path.dirname(p) or ".", ".eo-put-%s" % os.urandom(6).hex())   # short: a 255-byte name fits
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            src = t.extractfile(m)
            while True:
                b = src.read(1 << 20)
                if not b:
                    break
                f.write(b)
            os.fchmod(f.fileno(), (m.mode & 0o7777) | 0o200)
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def run_put(req, data):
    d = req.get("dir") or "/"
    os.makedirs(d, mode=0o700 if req.get("private") else 0o777, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as t:
        for m in t.getmembers():               # no owner change (one user), no absolute or parent paths
            if m.name.startswith("/") or ".." in m.name.split("/"):
                continue
            p = os.path.join(d, m.name)
            if m.isfile():
                _put_file(t, m, p)
                continue
            if m.isdir():
                os.makedirs(p, mode=m.mode & 0o777, exist_ok=True)
                try:
                    os.chmod(p, m.mode | 0o200)
                except OSError:
                    pass
            else:
                t.extract(m, d, set_attrs=False, **TAR_KW)
    return {"rc": 0}, b""


def run_get(req):
    path = req.get("path") or ""
    contents = path.endswith("/.")
    base = path[:-2] if contents else path.rstrip("/")
    if not os.path.exists(base):
        return {"rc": 1, "error": "no such file or directory"}, b""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        if contents and os.path.isdir(base):
            for n in sorted(os.listdir(base)):
                t.add(os.path.join(base, n), arcname=n)
        else:
            t.add(base, arcname=os.path.basename(base) or ".")
    return {"rc": 0}, buf.getvalue()


def serve(c):
    try:
        line = recv_line(c)
        if not line:
            return
        req = json.loads(line)
        op = req.get("op")
        if op == "exec":
            head, data = run_exec(req)
        elif op == "put":
            head, data = run_put(req, recv_n(c, int(req.get("len") or 0)))
        elif op == "get":
            head, data = run_get(req)
        else:
            head, data = {"rc": 2, "error": f"unknown op {op!r}"}, b""
        answer(c, head, data)
    except Exception as e:  # noqa: BLE001
        try:
            answer(c, {"rc": 2, "error": repr(e)[:300]})
        except OSError:
            pass
    finally:
        c.close()


def main(path):
    for p in (path, path + ".part"):
        try:
            os.unlink(p)
        except OSError:
            pass
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path + ".part")
    os.chmod(path + ".part", 0o600)
    os.rename(path + ".part", path)
    s.listen(64)
    sys.stderr.write(json.dumps({"exec_agent": "up", "socket": path, "t": round(time.time(), 3)}) + "\n")
    sys.stderr.flush()
    while True:
        c, _ = s.accept()
        threading.Thread(target=serve, args=(c,), daemon=True).start()


if __name__ == "__main__":
    main(sys.argv[1])
