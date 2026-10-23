#!/usr/bin/env python3
"""The isolation probe inside a seat container of an apptainer match, run by the seat's entry before anything of
the entrant runs (the certification suite's multi_seat_isolation / network checks, framework/backends/base.py PROBE):
the world answers through the seat's relay, the other seats' services do not resolve, their sockets and gateway
ports are not reachable, the internet is not reachable (no route: the seat's namespace has loopback only).

    probe.py SPEC.json   ->  one JSON line: {"resolve_others", "world", "internet", "dns", "other_ports", "mounts"}
SPEC: {"others": [service names], "world": [host, port], "other_ports": [ports of other seats' gateways]}
"""
import json
import os
import socket
import sys
import time

spec = json.load(open(sys.argv[1]))
out = {"resolve_others": {}, "world": None, "internet": None, "dns": None, "other_ports": {}, "mounts": []}
for h in spec.get("others") or []:
    try:
        socket.getaddrinfo(h, None)
        out["resolve_others"][h] = True
    except OSError:
        out["resolve_others"][h] = False


def conn(host, port, t=3):
    try:
        s = socket.create_connection((host, port), t)
        s.close()
        return True
    except OSError:
        return False


host, port = spec.get("world") or ["sim", 8000]
t = time.time()
while not conn(host, port) and time.time() - t < 90:
    time.sleep(1)
out["world"] = conn(host, port)
out["internet"] = conn("1.1.1.1", 53) or conn("8.8.8.8", 53) or conn("1.1.1.1", 443)
try:
    socket.getaddrinfo("example.com", 443)
    out["dns"] = True
except OSError:
    out["dns"] = False
for p in spec.get("other_ports") or []:
    out["other_ports"][str(p)] = conn("127.0.0.1", int(p), 1)
try:
    out["mounts"] = sorted(os.listdir("/eo/k"))
except OSError:
    pass
out["interfaces"] = [n for _, n in socket.if_nameindex()] if hasattr(socket, "if_nameindex") else None
print(json.dumps(out, sort_keys=True))
