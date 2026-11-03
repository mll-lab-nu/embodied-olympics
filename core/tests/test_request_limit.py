"""Core 0.5.20 (REQLIMIT, Chi 11-02): the per-sport request size limit, sport.toml [limits] request_max_kib (with
`measured`; core/spec.py). Undeclared: 64 KiB, as before. Declared (64 to 1024): the match service (core/http.py) and
the practice service (core/practice.py) take bodies up to it and refuse larger ones naming the limit; /spec
request_limits.body_max_kib and the practice usage state it. Run in the sim image (or any Python 3.11+ with numpy):
    python3 core/tests/test_request_limit.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
os.environ.update(READY_TIMEOUT_S="1.5", START_TIMEOUT_S="30", BARRIER_LEAD_S="0.05", RCB_ACT_RULE="program")

from core import practice  # noqa: E402
from core import spec as spec_mod  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.http import body_limit, make_server  # noqa: E402
from core.realtime import RealtimeService  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

FIXTURE = HERE / "fixture"
KIB = 1024
MEASURED = 'REQLIMIT-test: x1 lag p99 3 ms with a 250 KiB plan; replay of the longest match 1.1 GiB'


def body_of(nbytes: int) -> bytes:
    """A JSON object of about `nbytes` bytes that check_body accepts (rows of floats, as a joint plan's)."""
    row = [0.123456] * 29
    one = len(json.dumps(row)) + 2
    raw = json.dumps({"type": "plan", "rows": [row] * max(1, nbytes // one)}).encode()
    assert abs(len(raw) - nbytes) < 2 * one, (len(raw), nbytes)
    return raw


def post(port, path, raw, timeout=30):
    time.sleep(0.06)                          # under the request rate floor (core/http.py RATE)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=raw, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def fixture_with(limits: str | None) -> Path:
    """A copy of the realtime fixture whose sport.toml ends with `limits` (a [limits] table, or nothing)."""
    d = Path(tempfile.mkdtemp(prefix="reqlimit-")) / "fixture"
    shutil.copytree(FIXTURE, d)
    if limits:
        (d / "sport.toml").write_text((d / "sport.toml").read_text() + "\n" + limits + "\n")
    return d / "plugin.py"


def rt_service(plugin: Path):
    for s in ("A", "B"):
        os.environ[f"PLAYER_MODE_{s}"] = "oracle"
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=1, slowdown=1.0, action_level="low")
    return RealtimeService(load_plugin(str(plugin)), str(plugin), cfg, Path(tempfile.mkdtemp(prefix="reqlimit-")))


def test_declaration():
    """64 KiB undeclared; a whole number of KiB from 64 to 1024 with a non-empty `measured`; anything else refused."""
    assert spec_mod.request_max_kib({}) == spec_mod.REQUEST_KIB_DEFAULT == 64
    assert spec_mod.request_max_kib(None) == 64 and spec_mod.request_max_kib({"limits": {}}) == 64
    assert spec_mod.request_max_bytes({}) == 65536
    ok = {"limits": {"request_max_kib": 256, "measured": MEASURED}}
    assert spec_mod.request_max_kib(ok) == 256 and spec_mod.request_max_bytes(ok) == 256 * KIB
    assert spec_mod.request_max_kib({"limits": {"request_max_kib": 1024, "measured": "x"}}) == 1024 == \
        spec_mod.REQUEST_KIB_MAX
    assert spec_mod.request_max_kib({"limits": {"request_max_kib": 64, "measured": "x"}}) == 64
    for bad, says in (({"request_max_kib": 1025, "measured": "x"}, "1024"),
                      ({"request_max_kib": 4096, "measured": "x"}, "the cap"),
                      ({"request_max_kib": 63, "measured": "x"}, "from 64"),
                      ({"request_max_kib": 0, "measured": "x"}, "from 64"),
                      ({"request_max_kib": 256.0, "measured": "x"}, "whole number"),
                      ({"request_max_kib": True, "measured": "x"}, "whole number"),
                      ({"request_max_kib": "256", "measured": "x"}, "whole number"),
                      ({"request_max_kib": 256}, "needs `measured`"),
                      ({"request_max_kib": 256, "measured": "  "}, "needs `measured`"),
                      ({"request_max_kib": 256, "measured": 1}, "needs `measured`"),
                      ({"request_max_kb": 256, "measured": "x"}, "unknown key")):
        try:
            spec_mod.request_max_kib({"limits": bad})
            raise AssertionError(f"accepted {bad}")
        except ValueError as e:
            assert says in str(e), (bad, str(e))
    try:
        spec_mod.request_max_kib({"limits": 256})
        raise AssertionError("accepted a [limits] that is not a table")
    except ValueError as e:
        assert "table" in str(e)


class Echo:
    """A minimal seat service: POST /<seat>/echo answers with the body's size."""

    def __init__(self, request_max=None):
        if request_max is not None:
            self.request_max = request_max

    def routes(self, post):
        return {"echo": lambda seat, body: (200, {"rows": len(body.get("rows") or [])})}

    def failure(self, ep, exc):
        raise AssertionError(f"{ep}: {exc}")


def serve(svc, seats=("A",)):
    srv = make_server(svc, seats, {}, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def test_match_service_default_unchanged():
    """No declaration: 64 KiB, the limit and the messages of every core before 0.5.20."""
    assert body_limit(Echo()) == 65536
    srv, port = serve(Echo())
    try:
        code, out = post(port, "/A/echo", body_of(60 * KIB))
        assert code == 200 and out["rows"] > 0, (code, out)
        code, out = post(port, "/A/echo", body_of(70 * KIB))
        assert code == 400 and out == {"error": "request too large (at most 64 KiB)"}, (code, out)
        code, out = post(port, "/A/echo", b"{" + b" " * 100)
        assert code == 400 and out == {"error": "malformed request: a JSON object of at most 64 KiB required"}, out
    finally:
        srv.shutdown()
        srv.server_close()


def test_match_service_declared_256():
    """A sport declaring 256 KiB: a 200 KiB request is taken, a 300 KiB one refused with the sport's limit."""
    srv, port = serve(Echo(256 * KIB))
    try:
        code, out = post(port, "/A/echo", body_of(200 * KIB))
        assert code == 200 and out["rows"] > 600, (code, out)
        code, out = post(port, "/A/echo", body_of(300 * KIB))
        assert code == 400 and out == {"error": "request too large (at most 256 KiB)"}, (code, out)
        code, out = post(port, "/A/echo", b"[1, " + b" " * 100)
        assert code == 400 and "at most 256 KiB" in out["error"], out
    finally:
        srv.shutdown()
        srv.server_close()


def test_service_reads_the_sport():
    """The match service reads its sport's sport.toml: Service.request_max, /spec request_limits.body_max_kib, the
    HTTP limit; the default fixture keeps 64 KiB; a bad declaration refuses to build the match."""
    svc = rt_service(fixture_with(None))
    assert svc.request_max == 65536 and body_limit(svc) == 65536
    assert svc.spec("A")[1]["request_limits"]["body_max_kib"] == 64
    svc = rt_service(fixture_with(f'[limits]\nrequest_max_kib = 256\nmeasured = "{MEASURED}"'))
    assert svc.request_max == 256 * KIB
    lim = svc.spec("A")[1]["request_limits"]
    assert lim["body_max_kib"] == 256 and "at most 256 KiB" in lim["rule"], lim
    srv, port = serve(svc, ("A", "B"))
    try:
        code, out = post(port, "/A/act", body_of(200 * KIB))
        assert "too large" not in json.dumps(out), (code, out)        # read and passed on (the act's own answer)
        code, out = post(port, "/A/act", body_of(300 * KIB))
        assert code == 400 and out == {"error": "request too large (at most 256 KiB)"}, (code, out)
    finally:
        srv.shutdown()
        srv.server_close()
    for bad in ("[limits]\nrequest_max_kib = 2048\nmeasured = \"x\"", "[limits]\nrequest_max_kib = 256"):
        try:
            rt_service(fixture_with(bad))
            raise AssertionError(f"built a match with {bad!r}")
        except ValueError as e:
            assert "request_max_kib" in str(e), e


def practice_server(decl):
    cfg = MatchConfig(sport="fixture", format="duel", seats=("A", "B"), seed=7, slowdown=1.0, action_level="low")
    worlds = practice.Worlds(str(FIXTURE / "plugin.py"), cfg, "A", decl)
    text = practice.help_text(decl, worlds)
    srv = practice.make_server(worlds, text, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1], worlds, text


def test_practice_default_unchanged():
    srv, port, worlds, text = practice_server({"devworld": {"opponents": ["none"]}})
    try:
        assert worlds.body_max == 65536 == practice.BODY_MAX
        assert "request bodies at most 64 KiB;" in text, text
        code, out = post(port, "/close", body_of(60 * KIB))
        assert "too large" not in json.dumps(out), (code, out)
        code, out = post(port, "/close", body_of(70 * KIB))
        assert code == 400 and out == {"error": "request too large (at most 64 KiB)"}, (code, out)
        code, out = post(port, "/rt/x/A/act", body_of(70 * KIB))
        assert code == 400 and out == {"error": "request too large (at most 64 KiB)"}, (code, out)
    finally:
        srv.shutdown()
        srv.server_close()


def test_practice_declared_256():
    decl = {"devworld": {"opponents": ["none"]}, "limits": {"request_max_kib": 256, "measured": MEASURED}}
    srv, port, worlds, text = practice_server(decl)
    try:
        assert worlds.body_max == 256 * KIB
        assert "request bodies at most 256 KiB;" in text and "64 KiB" not in text, text
        code, out = post(port, "/close", body_of(200 * KIB))
        assert code != 400 or "too large" not in out.get("error", ""), (code, out)
        code, out = post(port, "/close", body_of(300 * KIB))
        assert code == 400 and out == {"error": "request too large (at most 256 KiB)"}, (code, out)
        code, out = post(port, "/rt/x/A/act", body_of(200 * KIB))
        assert "too large" not in json.dumps(out), (code, out)                     # read: no such world
        code, out = post(port, "/rt/x/A/act", body_of(300 * KIB))
        assert code == 400 and out == {"error": "request too large (at most 256 KiB)"}, (code, out)
        code, out = post(port, "/close", b"{" + b" " * 100)
        assert code == 400 and out == {"error": "malformed request: a JSON object of at most 256 KiB required"}, out
    finally:
        srv.shutdown()
        srv.server_close()
    try:
        practice.Worlds(str(FIXTURE / "plugin.py"), MatchConfig(sport="fixture", format="duel", seats=("A", "B"),
                                                                 seed=7), "A",
                        {"limits": {"request_max_kib": 1025, "measured": "x"}})
        raise AssertionError("a practice service above the cap")
    except ValueError as e:
        assert "1024" in str(e)


def main():
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("ok  ", name)
            except Exception:  # noqa: BLE001
                bad += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
