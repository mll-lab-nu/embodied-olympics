"""core 0.5.41: delta replies between the match service and ro_client. Wire change only: the client
rebuilds the very object the full reply decodes to (same types, key order, float bits), so programs, replays and
scores see nothing new.

Why: a wheeled-soccer reply's `now` carries the SSL-Vision packets of the last 0.1 s (~38 of ~54 KB); a seat that acts
every step already holds all but the newest capture's 4 packets. Each reply re-scrubbed, re-encoded, sent and
re-decoded them.

Negotiation (per request, no state outside the two ends):
  request header  X-RO-Wire: 1                 the client reads wire version 1
                  X-RO-Wire-Have: <token>      the token of a wire reply the client has decoded and still holds
  reply header    X-RO-Wire: 1                 only then the body is a wire message (else the plain reply)
A request without the header (raw HTTP, older clients, EO_WIRE=0 at the seat) gets the plain reply, byte for byte as
before. A world without this module (or EO_WIRE=0 at the world, or a status >= 400, or a reply without the declared
lists) answers plain, and the client decodes plain. Request bodies are unchanged (the 64 KiB limit is untouched; the
header adds ~40 bytes).

Wire message (version 1, JSON; written as pieces, the body through the same scrub + encoder as a plain reply):
  {"tok": "<nonce>.<n>", "new": [[id, <item>], ...], "refs": [[[key, ...], [id, ...]], ...], "body": <reply>}
`body` is the reply with null in place of each declared list (Match.wire_lists: key paths inside `now`, e.g.
("vision", "packets")); `refs` names, per path, the list's items in order by id; `new` holds the items the client does
not hold yet. The client holds exactly the items of the reply whose token it names: the world keeps, per seat, the
last RING tokens' id sets; a token it does not know (another world process: the nonce; too old; never given) means
"holds nothing" and every item is sent. So a lost reply, a reconnect, a restarted client or world, several threads
or processes of one seat, all cost at most one full-size reply and never a wrong one.

Items: the objects of the declared lists must not change once shown (wheeled soccer: a delivered SSL_WrapperPacket is
never touched again; the world keeps the objects in Vision.frames). Each such object is scrubbed (hidden seed) and
encoded once in its life, by identity (the memo holds the object, so its id() is not reused while the entry lives),
and shared by every seat and every later reply. Ids are per seat (counters of their own), so a seat learns nothing
of another seat's items. Memory: two generations of GEN objects (memo, per-seat id maps) + RING id sets per seat.
`check=True` (EO_WIRE_CHECK=1) re-encodes every item and counts changes (`stats["changed"]`): the tests' guard."""
from __future__ import annotations

import json
import secrets
import sys
import threading

from . import fastenc, taskspec

VERSION = "1"
HEADER = "X-RO-Wire"
HAVE = "X-RO-Wire-Have"
RING = 8
GEN = 1024


def enabled() -> bool:
    return (taskspec.setting("EO_WIRE") or "").strip() != "0"


class _Gen:
    """id(obj) -> value, holding obj, in two generations of at most GEN entries (an entry used in the last GEN..2 GEN
    lookups survives)."""
    __slots__ = ("cur", "old")

    def __init__(self):
        self.cur, self.old = {}, {}

    def get(self, obj):
        k = id(obj)
        e = self.cur.get(k)
        if e is not None and e[0] is obj:
            return e
        e = self.old.get(k)
        if e is not None and e[0] is obj:
            self.put(e)
            return e
        return None

    def put(self, e):
        if len(self.cur) >= GEN:
            self.old, self.cur = self.cur, {}
        self.cur[id(e[0])] = e


class Wire:
    def __init__(self, paths, hidden=None, check: bool | None = None):
        self.paths = tuple(tuple(str(k) for k in p) for p in paths if p)
        self.hidden = hidden or None
        self.check = (taskspec.setting("EO_WIRE_CHECK") or "").strip() == "1" if check is None else check
        self.nonce = secrets.token_hex(4)
        self.n = 0
        self.memo = _Gen()                      # id(item) -> [item, encoded bytes]
        self.seat = {}                          # seat -> {"ids": _Gen of [item, id], "next": int, "ring": {tok: set}}
        self.lock = threading.Lock()
        self.log_every = int(taskspec.setting("EO_WIRE_LOG") or 0)     # stats to stderr every N wire replies
        self.stats = {"wire": 0, "plain": 0, "items": 0, "sent": 0, "encoded": 0, "miss": 0, "changed": 0}

    # -------------------------------------------------------------- world side
    def _bytes(self, item):
        e = self.memo.get(item)
        if e is not None and not self.check:
            return e[1]
        b = b"".join(bytes(p) for p in fastenc.encode(item, self.hidden))
        if e is None:
            self.memo.put([item, b])
            self.stats["encoded"] += 1
        elif e[1] != b:
            self.stats["changed"] += 1
            e[1] = b
        return b

    def compose(self, seat, have, out):
        """The wire message of reply `out` for `seat`, which names `have` (a token or None) -> list of byte pieces, or
        None (send the plain reply)."""
        now = out.get("now") if type(out) is dict else None
        if type(now) is not dict:
            return None
        found = []
        for path in self.paths:
            x = now
            for key in path:
                x = x.get(key) if type(x) is dict else None
            if type(x) is list:
                found.append((path, x))
        if not found:
            return None
        with self.lock:
            st = self.seat.get(seat)
            if st is None:
                st = self.seat[seat] = {"ids": _Gen(), "next": 0, "ring": {}}
            held = st["ring"].get(have) if have else None
            if have and held is None:
                self.stats["miss"] += 1
            refs, new, keep = [], [], set()
            for path, items in found:
                ids = []
                for item in items:
                    e = st["ids"].get(item)
                    if e is None:
                        st["next"] += 1
                        e = [item, st["next"]]
                        st["ids"].put(e)
                    i = e[1]
                    ids.append(i)
                    if (held is None or i not in held) and i not in keep:
                        new.append(b"[%d, " % i + self._bytes(item) + b"]")
                    keep.add(i)
                refs.append([["now", *path], ids])
            self.n += 1
            tok = f"{self.nonce}.{self.n}"
            ring = st["ring"]
            ring[tok] = keep
            while len(ring) > RING:
                del ring[next(iter(ring))]
            self.stats["wire"] += 1
            if self.log_every and self.stats["wire"] % self.log_every == 0:
                print("wire:", json.dumps(self.stats), file=sys.stderr, flush=True)
            self.stats["items"] += sum(len(x) for _, x in found)
            self.stats["sent"] += len(new)
        body = dict(out)
        nn = now
        for path, _ in found:
            nn = _null_at(nn, path)
        body["now"] = nn
        head = (b'{"tok": "' + tok.encode() + b'", "new": [' + b", ".join(new) + b'], "refs": ' +
                json.dumps(refs).encode() + b', "body": ')
        return [head, *fastenc.encode(body, self.hidden), b"}"]


def _null_at(d: dict, path) -> dict:
    """A copy of d with None at the key path (each dict on the way copied, nothing of d changed)."""
    c = dict(d)
    c[path[0]] = None if len(path) == 1 else _null_at(c[path[0]], path[1:])
    return c


def for_service(service):
    """The service's Wire, or None (switched off; the sport declares no lists; a public() other than the core's own
    seed scrub, which the wire's pieces could not reproduce)."""
    if not enabled():
        return None
    paths = getattr(getattr(service, "m", None), "wire_lists", None)
    if not paths:
        return None
    pub = getattr(type(service), "public", None)
    if pub is not None:
        from .service import Service
        if pub is not Service.public:
            return None
    return Wire(paths, getattr(service, "hidden", None) or None)
