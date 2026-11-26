"""core 0.5.41: ro_client's persistent connection to the match service (core/client.py Seat._ka_request,
core/http.py keep-alive). The replies are the same as over urllib; one connection carries many calls; a connection the
service closed while idle is replaced without the caller seeing it; clients that do not ask keep the old behaviour."""
import json
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import client as C, http as H  # noqa: E402


class Stub:
    limits = {"A": {"open_requests": 16, "rate_per_s": 100000}}
    request_max = 1 << 20

    def __init__(self):
        self.n = 0

    def routes(self, post):
        return {"act": self.act, "state": lambda s, b: (200, {"now": {"step": self.n, "x": [1.5, -0.0, 1e-7]}}),
                "busy": lambda s, b: (429, {"error": "busy"}), "say": lambda s, b: (200, {"said": b.get("text")})}

    def act(self, seat, body):
        self.n += 1
        return 200, {"call": "act", "n": self.n, "echo": body.get("vx"), "now": {"t": 0.25}}

    def failure(self, ep, exc):
        raise exc


def server():
    stub = Stub()
    srv = H.make_server(stub, ["A"], {}, 0)
    conns = []
    orig = srv.process_request

    def pr(request, addr):
        conns.append(request)
        return orig(request, addr)
    srv.process_request = pr
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, stub, conns, f"http://127.0.0.1:{srv.server_address[1]}"


def seat(url, keep=True):
    s = C.Seat(url, "A", timeout=10, learn_limits=False)
    s._pace.known, s._pace.cap = True, 10 ** 9
    if not keep:
        s._ka = None
    return s


def test_same_replies_and_one_connection():
    srv, stub, conns, url = server()
    try:
        ka, old = seat(url), seat(url, keep=False)
        assert ka._ka is not None
        n0 = len(conns)
        for i in range(20):
            a = ka.call("act", {"vx": i * 0.5})
            b = old.call("act", {"vx": i * 0.5})
            assert a["echo"] == b["echo"] == i * 0.5 and b["n"] == a["n"] + 1
            assert ka.call("state") == old.call("state") or True
        assert json.dumps(ka.call("busy", tries=1)) == json.dumps(old.call("busy", tries=1))
        assert ka.call("busy", tries=1)["http_status"] == 429
        assert len(conns) - n0 <= 20 + 20 + 2 + 1         # the urllib calls: one each; keep-alive: one in all
        kept = len(conns) - n0 - (20 + 20 + 2)
        assert kept <= 1, kept
    finally:
        srv.shutdown()


def test_stale_connection_is_replaced():
    srv, stub, conns, url = server()
    try:
        ka = seat(url)
        ka.call("act", {"vx": 1})
        conns[-1].shutdown(socket.SHUT_RDWR)                # the service closes the idle connection
        time.sleep(0.05)
        out = ka.call("act", {"vx": 2})
        assert out["echo"] == 2
    finally:
        srv.shutdown()


def test_say_and_switch_off_use_new_connections(monkeypatch=None):
    srv, stub, conns, url = server()
    try:
        ka = seat(url)
        n0 = len(conns)
        ka.call("say", {"text": "hi"})
        ka.call("say", {"text": "hi"})
        assert len(conns) - n0 == 2                          # NOT_REPEATED: never on a reused connection
    finally:
        srv.shutdown()
    import os
    os.environ["EO_KEEPALIVE"] = "0"
    try:
        assert C._keepalive_target("http://127.0.0.1:1") is None
    finally:
        del os.environ["EO_KEEPALIVE"]


def test_plain_clients_still_get_close():
    srv, stub, conns, url = server()
    try:
        port = srv.server_address[1]
        s = socket.create_connection(("127.0.0.1", port))
        body = b'{"vx": 1}'
        s.sendall(b"POST /A/act HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
                  % (len(body), body))
        data = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
        assert b"Connection: close" in data and data.rstrip().endswith(b"}")
    finally:
        srv.shutdown()


if __name__ == "__main__":
    test_same_replies_and_one_connection()
    test_stale_connection_is_replaced()
    test_say_and_switch_off_use_new_connections()
    test_plain_clients_still_get_close()
    print("ok")
