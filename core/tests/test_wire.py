"""core 0.5.41: delta replies (core/wire.py world side, core/client.py wire_loads / Seat._loads client side). The object a
client rebuilds from a wire message is the object the plain reply decodes to: same types, dict key order, float bit
patterns, list order; also after lost replies, unknown or stale tokens, a restarted world, a program that changes the
objects it was given, and with the hidden-seed scrub. Clients that do not ask (raw HTTP, EO_WIRE=0) get the plain
bytes; a world without the lists answers plain."""
import json
import math
import random
import struct
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import client as C, fastenc, http as H, seeds, wire as W  # noqa: E402

HID = {"seed": 424242, "salt": "s-a-l-t", "world": seeds.world_seed("a-sport", 424242, "s-a-l-t")}


def same(a, b, path="$"):
    """Deep identity of decoded values: types, dict key order, float bits, list lengths."""
    if type(a) is not type(b):
        raise AssertionError(f"{path}: {type(a).__name__} v {type(b).__name__}")
    if type(a) is dict:
        if list(a) != list(b):
            raise AssertionError(f"{path}: keys {list(a)[:8]} v {list(b)[:8]}")
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif type(a) is list:
        if len(a) != len(b):
            raise AssertionError(f"{path}: len {len(a)} v {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif type(a) is float:
        if struct.pack("<d", a) != struct.pack("<d", b):
            raise AssertionError(f"{path}: {a!r} v {b!r}")
    elif a != b:
        raise AssertionError(f"{path}: {a!r} v {b!r}")


def rnd_val(r, d=0):
    c = r.random()
    if d > 3 or c < 0.5:
        return r.choice([r.uniform(-1e4, 1e4), round(r.uniform(-9, 9), 4), r.randint(-10 ** 7, 10 ** 7), True, None,
                         "x" * r.randint(0, 5), 424242, "s-a-l-t", -0.0, float("nan"), 1e-300, math.inf,
                         struct.unpack("<d", struct.pack("<Q", r.getrandbits(64)))[0]])
    if c < 0.75:
        return [rnd_val(r, d + 1) for _ in range(r.randint(0, 4))]
    return {r.choice(["a", "b", "seed", "k_seed", "step", "x", "é"]) + str(r.randint(0, 3)): rnd_val(r, d + 1)
            for _ in range(r.randint(0, 5))}


def plain(out, hidden):
    return C.reply_loads(b"".join(bytes(p) for p in fastenc.encode(out, hidden)))


def wire_round(w, seat, held, out, have=None):
    parts = w.compose(seat, have if have is not None else (held[0] if held else None), out)
    if parts is None:
        return None, held
    pre = C.preclone(held) if held and len(held[0]) % 2 else None   # both ways: copies made while waiting, or not
    return C.wire_loads(b"".join(bytes(p) for p in parts), held, pre)


def test_random_streams(n=3000, seed=1):
    r = random.Random(seed)
    for hidden in (None, HID):
        w = W.Wire([("vision", "packets"), ("ev",)], hidden, check=True)
        pool = [rnd_val(r) for _ in range(60)]
        held = {"A": None, "B": None}
        old = {"A": [], "B": []}
        for i in range(n):
            seat = r.choice("AB")
            win = r.randint(0, 12)
            j = r.randint(0, len(pool) - win)
            if r.random() < 0.05:                 # a new item appears (the newest capture)
                pool.append(rnd_val(r))
            now = {"step": i, "seed": 7, "vision": {"packets": pool[j:j + win], "window_s": 0.1},
                   "ev": [pool[x] for x in r.sample(range(len(pool)), r.randint(0, 3))], "z": rnd_val(r)}
            if r.random() < 0.1:
                now["ev"] = (1, 2)                # not a list: stays in the body
            out = {"call": "act", "act_id": i, "now": now}
            c = r.random()
            if c < 0.03:                          # a token the world never gave: it sends every item
                got, new = wire_round(w, seat, None, out, have="bogus.1")
            elif c < 0.08 and old[seat]:          # an older reply this client still holds (another thread)
                got, new = wire_round(w, seat, r.choice(old[seat]), out)
            else:
                if r.random() < 0.03:
                    held[seat] = None             # a lost reply / restarted client: holds nothing
                got, new = wire_round(w, seat, held[seat], out)
            same(got, plain(out, hidden))
            held[seat] = new
            old[seat] = (old[seat] + [new])[-W.RING:]
            if r.random() < 0.3:                  # the program changes what it was given: the cache stays intact
                for p in got["now"]["vision"]["packets"]:
                    if type(p) is dict:
                        p.clear()
                    elif type(p) is list:
                        p.append(0)
        assert w.stats["changed"] == 0
        assert w.stats["sent"] < w.stats["items"]


def test_restart_and_shapes():
    w1 = W.Wire([("v", "p")], None)
    out = {"now": {"v": {"p": [{"a": 1.5}, [2, 3]]}, "q": 1}}
    got, held = wire_round(w1, "A", None, out)
    same(got, plain(out, None))
    w2 = W.Wire([("v", "p")], None)            # a restarted world: the old token means nothing there
    got, held2 = wire_round(w2, "A", held, out)
    same(got, plain(out, None))
    assert held2[0].split(".")[0] != held[0].split(".")[0]
    for o in ({"now": {"v": {"p": None}}}, {"now": {"v": [1]}}, {"x": 1}, {"now": 3}, [1, 2]):
        assert w1.compose("A", None, o) is None   # nothing to share: the plain reply
    # an item in two lists and twice in one list: sent once
    it = {"k": [1.25]}
    w = W.Wire([("a",), ("b",)], None)
    out = {"now": {"a": [it, it], "b": [it], "c": "x"}}
    parts = w.compose("A", None, out)
    msg = json.loads(b"".join(parts))
    assert len(msg["new"]) == 1
    got, _ = C.wire_loads(b"".join(parts), None)
    same(got, plain(out, None))
    assert got["now"]["a"][0] is not got["now"]["a"][1]


def test_clone():
    r = random.Random(3)
    for _ in range(2000):
        v = C.reply_loads(json.dumps(rnd_val(r)).encode())
        c = C._clone(v)
        same(c, v)
        if type(v) in (dict, list):
            assert c is not v
        same(C._py_clone(v), v)


class Stub:
    limits = {"A": {"open_requests": 16, "rate_per_s": 100000}}
    request_max = 1 << 20

    class M:
        wire_lists = (("vision", "packets"),)

    def __init__(self):
        self.m = self.M()
        self.n = 0
        self.pk = [{"detection": {"t_capture": i * 0.015, "x": [i * 1.1, -0.0]}} for i in range(40)]

    def routes(self, post):
        return {"act": self.act, "status": lambda s, b: (200, self.reply()), "spec": lambda s, b: (200, {"x": 1}),
                "bad": lambda s, b: (409, self.reply())}

    def reply(self):
        self.n += 1
        j = self.n % 30
        return {"call": "act", "n": self.n, "now": {"step": self.n, "vision": {"packets": self.pk[j:j + 7]}}}

    def act(self, seat, body):
        return 200, self.reply()

    def failure(self, ep, exc):
        raise exc


def _serve(stub):
    srv = H.make_server(stub, ["A"], {}, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_http_end_to_end():
    stub = Stub()
    srv, base = _serve(stub)
    try:
        seat = C.Seat(base, "A", learn_limits=False)
        assert seat._wire
        for i in range(60):
            want_n = stub.n + 1
            got = seat.call("status")
            j = want_n % 30
            same(got, {"call": "act", "n": want_n, "now": {"step": want_n, "vision": {"packets": stub.pk[j:j + 7]}}})
            if i % 7 == 3:
                got["now"]["vision"]["packets"][0]["detection"]["x"].append(9)   # the program edits its copy
        assert seat._held is not None
        got = seat.call("bad")                   # >= 400: always plain
        assert got["http_status"] == 409 and len(got["now"]["vision"]["packets"]) == 7
        seat._wire = False                       # a client that does not ask: plain
        same(seat.call("spec"), {"x": 1})
        got = seat.call("status")
        assert len(got["now"]["vision"]["packets"]) == 7
        # urllib path (no kept connection) reads the header too
        seat2 = C.Seat(base, "A", learn_limits=False)
        seat2._ka = None
        for _ in range(5):
            want_n = stub.n + 1
            got = seat2.call("status")
            j = want_n % 30
            same(got, {"call": "act", "n": want_n, "now": {"step": want_n, "vision": {"packets": stub.pk[j:j + 7]}}})
        assert seat2._held is not None
    finally:
        srv.shutdown()


def test_plain_bytes_without_header():
    import http.client as hc
    stub = Stub()
    srv, base = _serve(stub)
    try:
        port = srv.server_address[1]
        for hdrs, wire_expected in (({}, False), ({"X-RO-Wire": "2"}, False), ({"X-RO-Wire": "1"}, True),
                                    ({"X-RO-Wire": "2, 1"}, True)):
            c = hc.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", "/A/status", headers=hdrs)
            r = c.getresponse()
            raw = r.read()
            assert (r.getheader("X-RO-Wire") == "1") == wire_expected, hdrs
            msg = json.loads(raw)
            assert ("tok" in msg) == wire_expected
            if not wire_expected:
                n = msg["n"]
                j = n % 30
                ref = {"call": "act", "n": n, "now": {"step": n, "vision": {"packets": stub.pk[j:j + 7]}}}
                assert raw == b"".join(bytes(p) for p in fastenc.encode(ref))
            c.close()
    finally:
        srv.shutdown()


if __name__ == "__main__":
    print("native clone:", C._dec_clone is not None, "native enc:", fastenc.NATIVE)
    test_random_streams(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
    test_restart_and_shapes()
    test_clone()
    test_http_end_to_end()
    test_plain_bytes_without_header()
    print("ok")
