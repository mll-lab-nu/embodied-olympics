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


def series_check(feed="/app/series/prev"):
    """A persistent seat's previous-match feed (framework/run/series_feed.py), checked as the seat sees it: the files,
    the statistics' seat, and the recording opened in a replay world of the seat's practice service and moved to a
    few seconds in (core/replayworld.py), then closed. Information only: never part of the isolation verdict."""
    if not os.path.isdir(feed):
        return None
    import urllib.request
    r = {"files": {f: os.path.getsize(os.path.join(feed, f)) for f in sorted(os.listdir(feed))}}
    try:
        st = json.load(open(os.path.join(feed, "stats.json")))
        r["stats"] = {"schema": st.get("schema"), "you": (st.get("you") or {}).get("seat"), "match": st.get("match"),
                      "result": (st.get("result") or {}).get("you"), "units": len(st.get("score_timeline") or [])}
    except (OSError, ValueError) as e:
        r["stats"] = {"error": str(e)[:200]}
    rp = os.path.join(feed, "replay.jsonl.gz")
    base = os.environ.get("PRACTICE_URL") or "http://practice:8100"
    if not os.path.isfile(rp):
        return r
    host = base.split("//", 1)[-1].split(":", 1)[0].split("/", 1)[0]
    try:
        socket.getaddrinfo(host, None)
    except OSError:                          # a task without a practice service: the recording is a file only
        r["replay"] = {"skipped": f"no practice service ({host} does not resolve)"}
        return r

    def post(ep, data, ctype="application/json", timeout=300):
        req = urllib.request.Request(base + "/" + ep, data=data, headers={"Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=timeout) as x:
            return json.loads(x.read())
    t = time.time()
    while time.time() - t < 120:
        try:
            info = post("replay/new", open(rp, "rb").read(), "application/gzip")
            break
        except Exception as e:  # noqa: BLE001  (the practice service may still be starting)
            info = {"error": str(e)[:200]}
            time.sleep(3)
    r["replay"] = {k: info.get(k) for k in ("error", "you", "k_end", "t_end", "exact", "rows")}
    if info.get("id"):
        try:
            got = post("replay/seek", json.dumps({"id": info["id"], "t": min(5.0, float(info.get("t_end") or 0))})
                       .encode())
            r["replay"]["seek"] = {k: got.get(k) for k in ("k", "t", "scores", "error")}
        except Exception as e:  # noqa: BLE001
            r["replay"]["seek"] = {"error": str(e)[:200]}
        try:
            post("replay/close", json.dumps({"id": info["id"]}).encode())
        except Exception:  # noqa: BLE001
            pass
    r["replay"]["wall_s"] = round(time.time() - t, 1)
    return r


try:
    out["series"] = series_check()
except Exception as e:  # noqa: BLE001
    out["series"] = {"error": str(e)[:200]}
print(json.dumps(out, sort_keys=True))
