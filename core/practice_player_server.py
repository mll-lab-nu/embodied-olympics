"""The practice player's container server (core/practice_player.py explains the protocol): standalone (no core/ next to it in the
container: /srv holds this file and the sport's practice player directory), standard library only.

    python3 practice_player_server.py serve      # PRACTICE_PLAYER_CLASS = module:Class (sport.toml [devworld.practice_player] player), PRACTICE_PLAYER_PORT (8200)
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8200
BODY_MAX = 16 * 1024 * 1024
MAX_WORLDS = 16


class Local:
    """The practice player's players, one per (world, seat)."""

    def __init__(self, cls):
        self.cls, self.players = cls, {}

    def begin(self, world, seat, seed, spec):
        self.players[(world, seat)] = self.cls(spec, seat, seed)
        return {"ok": True}

    def act(self, world, seat, view):
        p = self.players.get((world, seat))
        return {"act": None if p is None else p.act(view)}

    def end(self, world):
        for k in [k for k in self.players if k[0] == world]:
            self.players.pop(k, None)
        return {"ok": True}


def load(ref: str):
    mod, _, cls = ref.partition(":")
    return getattr(importlib.import_module(mod), cls)


def serve(port: int = PORT, player: str | None = None) -> None:
    ref = player or os.environ.get("PRACTICE_PLAYER_CLASS")
    if not ref:
        raise SystemExit("PRACTICE_PLAYER_CLASS (module:Class) is not set")
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    pp = Local(load(ref))
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _reply(self, code, obj):
            b = json.dumps(obj, default=float).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._reply(200, {"practice_player": ref, "worlds": len({k[0] for k in pp.players})})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > BODY_MAX:
                return self._reply(413, {"error": "body too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                with lock:
                    if self.path == "/begin":
                        if len({k[0] for k in pp.players}) >= MAX_WORLDS:
                            pp.end(next(iter(pp.players))[0])       # the oldest world goes
                        out = pp.begin(body["world"], body["seat"], int(body.get("seed") or 0), body["spec"])
                    elif self.path == "/act":
                        out = pp.act(body["world"], body["seat"], body["view"])
                    elif self.path == "/end":
                        out = pp.end(body["world"])
                    else:
                        return self._reply(404, {"error": "POST /begin, /act or /end"})
                self._reply(200, out)
            except Exception as exc:  # noqa: BLE001  (a fault of the practice player: the practice service acts nothing)
                self._reply(500, {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-600:]})

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    print(f"practice player {ref} on :{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve(int(os.environ.get("PRACTICE_PLAYER_PORT", PORT)))
    else:
        print(__doc__)
