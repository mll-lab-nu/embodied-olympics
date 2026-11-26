#!/usr/bin/env python3
"""Byte relays between network namespaces through unix sockets: the only links between the containers of an
apptainer match (every container runs with no network but its own loopback, `--net --network none`).

    relay.py SPEC [SPEC ...]
      tcp:HOST:PORT=unix:PATH            listen on TCP HOST:PORT, forward each connection to the unix socket PATH
      unix:PATH=tcp:HOST:PORT[@SRC]      listen on the unix socket PATH, forward each connection to TCP HOST:PORT,
                                         dialling from the local address SRC (the world tells its seats apart by the
                                         caller's address: seat A's relays dial from 127.0.0.2, seat B's from
                                         127.0.0.3, ... and the world's /etc/hosts names them seat_a, seat_b, ...)
      connect:PATH=ALLOW[,ALLOW...]      an HTTP CONNECT proxy on the unix socket PATH that opens tunnels only to the
                                         listed host:port pairs (TLS stays end to end); anything else gets 403
      connect:PATH=ALLOW...^UPSTREAM     the same, its tunnels opened through the site's own HTTP proxy
                                         UPSTREAM (host:port; nodes that reach the internet only through one)

One JSON line per connection on stderr (no payload). A unix listener appears only when it accepts (bound under a
temporary name, then renamed). Standard library only, Python >= 3.6 (it also runs on a cluster node's system Python).
"""
import json
import os
import socket
import sys
import threading
import time


def log(**kw):
    kw["t"] = round(time.time(), 3)
    sys.stderr.write(json.dumps(kw, sort_keys=True) + "\n")
    sys.stderr.flush()


def pipe(a, b):
    def one(src, dst):
        try:
            while True:
                buf = src.recv(65536)
                if not buf:
                    break
                dst.sendall(buf)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass
    t = threading.Thread(target=one, args=(b, a))
    t.daemon = True
    t.start()
    one(a, b)
    t.join()
    a.close()
    b.close()


def nodelay(s):
    """No Nagle delay on a TCP socket (a no-op on a unix socket): a request and its reply cross a relay as the
    endpoints wrote them. Without it a kept HTTP connection (core 0.5.41's client) waits for the peer's delayed ACK
    whenever a reply crosses in more than one piece."""
    if s.family in (socket.AF_INET, socket.AF_INET6):
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
    return s


def dial(target):
    kind, _, rest = target.partition(":")
    if kind == "unix":
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(rest)
        return s
    addr, _, src = rest.partition("@")
    host, _, port = addr.rpartition(":")
    if src:
        return nodelay(socket.create_connection((host, int(port)), timeout=30, source_address=(src, 0)))
    return nodelay(socket.create_connection((host, int(port)), timeout=30))


def listen(spec):
    kind, _, rest = spec.partition(":")
    if kind == "unix":
        for p in (rest, rest + ".part"):
            try:
                os.unlink(p)
            except OSError:
                pass
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(rest + ".part")
        os.chmod(rest + ".part", 0o600)
        os.rename(rest + ".part", rest)
    else:
        host, _, port = rest.rpartition(":")
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, int(port)))
    s.listen(256)
    return s


def forward(src, dst):
    srv = listen(src)
    log(relay="up", listen=src, to=dst)
    while True:
        c, _ = srv.accept()
        nodelay(c)

        def serve(c=c):
            try:
                u = dial(dst)
            except OSError as e:
                log(relay="dial_failed", listen=src, to=dst, error=repr(e)[:200])
                c.close()
                return
            u.settimeout(None)
            pipe(c, u)
        t = threading.Thread(target=serve)
        t.daemon = True
        t.start()


def _upstream_tunnel(upstream, target):
    host, _, port = upstream.rpartition(":")
    u = socket.create_connection((host, int(port)), timeout=30)
    u.sendall(("CONNECT %s HTTP/1.1\r\nHost: %s\r\n\r\n" % (target, target)).encode("latin-1"))
    head = b""
    while b"\r\n\r\n" not in head and len(head) < 8192:
        buf = u.recv(4096)
        if not buf:
            break
        head += buf
    line = head.split(b"\r\n", 1)[0].decode("latin-1")
    if " 200" not in line:
        u.close()
        raise OSError("upstream proxy refused: " + line[:80])
    return u, head.split(b"\r\n\r\n", 1)[1]


def connect_proxy(path, allow, upstream=None):
    srv = listen("unix:" + path)
    log(relay="up", connect_proxy=path, allow=sorted(allow), upstream=upstream or None)
    while True:
        c, _ = srv.accept()

        def serve(c=c):
            head = b""
            try:
                while b"\r\n\r\n" not in head and len(head) < 8192:
                    buf = c.recv(4096)
                    if not buf:
                        break
                    head += buf
                line = head.split(b"\r\n", 1)[0].decode("latin-1")
                parts = line.split()
                target = parts[1] if len(parts) == 3 and parts[0] == "CONNECT" else ""
                if target not in allow:
                    log(relay="refused", proxy=path, target=target or line[:80])
                    c.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                    c.close()
                    return
                if upstream:
                    u, early = _upstream_tunnel(upstream, target)
                else:
                    host, _, port = target.rpartition(":")
                    u, early = socket.create_connection((host, int(port)), timeout=30), b""
                u.settimeout(None)
                c.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                if early:
                    c.sendall(early)
                rest = head.split(b"\r\n\r\n", 1)[1]
                if rest:
                    u.sendall(rest)
                log(relay="tunnel", proxy=path, target=target)
                pipe(c, u)
            except OSError as e:
                log(relay="tunnel_error", proxy=path, error=repr(e)[:200])
                c.close()
        t = threading.Thread(target=serve)
        t.daemon = True
        t.start()


def main(specs):
    threads = []
    for spec in specs:
        if spec.startswith("connect:"):
            path, _, allow = spec[len("connect:"):].partition("=")
            allow, _, upstream = allow.partition("^")
            th = threading.Thread(target=connect_proxy, args=(path, set(filter(None, allow.split(","))), upstream))
        else:
            src, _, dst = spec.partition("=")
            th = threading.Thread(target=forward, args=(src, dst))
        th.daemon = True
        th.start()
        threads.append(th)
    while all(t.is_alive() for t in threads):
        time.sleep(1)
    sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
