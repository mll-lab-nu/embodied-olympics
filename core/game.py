#!/usr/bin/env python3
"""game - your seat in the match (the same commands for every sport; the actions are the sport's, see `game spec`).

  game spec                  the sport: actions (types, fields, ranges), cameras, units, rules, timing (the two
                             phases: `phases` = preparation deadline + match time, what is left; `failure_rule`:
                             what happens when your program crashes, goes silent or answers late)
  game rules                 the task's full rules and every deviation from the rulebook (RULES.md)
  game status                the current state, no images (`phase`, `world`: frozen / running); in a series
                             (persistent) also your carried state's disk use against the cap (`disk`: a warning
                             at 80 %; over the cap at the end of the match, that match's state is not carried)
  game time                  one line: the current phase and the time left in it (whole seconds; `none`: the
                             phase has no limit of its own; `not_started`: the preparation clock starts when every
                             seat has connected), then what else is counting, e.g.
                               phase=prepare left=1442s wall_cap_left=29180s
                               phase=review left=41s match_left=1630s wall_cap_left=27210s
                               phase=play left=none turn=you clock_left=812s opponent_clock_left=790s
                             (the numbers of `game status` `deadlines`; turn-based: your chess clock `clock_left_s`)
  game start                 you are ready (preparation over); returns at once; the match begins when every seat
                             has started (before the preparation deadline: `start` / `phases` in `game spec`)
  game wait [SECONDS]        turn-based: block until it is your turn; real time: let the world run SECONDS (<= 1);
                             while the world is frozen (before the start, in a review) it returns when the world
                             runs again, when the match is over, or at once if a start / ready is due from you
  game observe [QUERY_JSON]  the state and the camera images (saved as PNG under /app/output/views/)
  game act ACTION_JSON       one action, e.g. game act '{"type": "throw", ...}' (if the sport shows the result
                             in images, they are saved like observe's, as reply_*.png); a JSON list of actions, one
                             per robot (each with its "entity"), takes effect at the same control step
  game ready "WHY" "PLAN"    your review (after each of your actions, turn-based; at each review, real time);
                             returns at once: play goes on when every seat due is ready (`game status` / `game wait`),
                             or when the review window ends (a missing review never loses; it is recorded)
  game resign                your side leaves the match: with two sides it loses (the match ends), with more it
                             retires and the others play on
  game rules                 the full rules of this task (RULES.md in your seat)
  game say "TEXT"            team formats: a message to your teammates (never shown to the other side)
  game team [SINCE]          team formats: your teammates' messages after seq SINCE (default 0); reading never
                             consumes them (observe / status show the recent ones and team_seq, the newest seq)
Your programs (core 0.4.8; replace a program with these, never with `pkill -f`, which also matches your own shell):
  game program start [OPTS] CMD      start CMD (one shell command line, or the words of one command) in a session of
                                     its own (setsid): it keeps playing when your session ends; output appended to
                                     /app/output/program.log (--log PATH); refused while the program still runs
  game program restart [OPTS] CMD    replace it: stop the running program's process group (TERM, KILL after --grace
                                     seconds, default 5; never your own shell), then start CMD as `start` does; --pid
                                     PID also stops a program you started by hand
  game program stop [OPTS]           stop it (--pid PID: that process's group instead)
  game program status [--name NAME]  what runs (pid, command, launch number, log); every name without --name
                                     OPTS: --name NAME (several programs side by side; default main), --log PATH,
                                     --grace S, --pid PID. Every start is a launch (/app/output/.ro_program/
                                     launches.jsonl); the match's deploy record names the launch of each act's program.
Development world (tasks that have one: http://practice:8100/, GET / explains it; not scored):
  game practice new [SEED [OPPONENT]] | new BODY_JSON     open a practice world -> its id (BODY: seed, opponent,
                                                          scene, first)
  game practice step ID ACTS_JSON [N]   acts ([act, ...] or {"SEAT": [...]}), then N control steps (real time)
  game practice observe ID [QUERY_JSON] the state and the camera images, exactly as in the match (practice_*.png)
  game practice set ID BODY_JSON        the sport's /set (e.g. a ball machine, a placement)
  game practice close ID | worlds
Your previous match (a persistent series, from its second match on: /app/series/prev/, stats.md and stats.json; the
recording replay.jsonl.gz plays back in the development world; not scored):
  game replay open [FILE]               load the recording into a replay world (the previous match by default)
  game replay seek T | k=STEP           go to match time T seconds (or a control step); backwards replays from the start
  game replay step [N]                  N control steps forward (default 1)
  game replay observe [QUERY_JSON]      the cameras of the seat you played, at this moment (replay_*.png)
  game replay view                      a spectator camera's still at this moment (spectator_*.png)
  game replay truth | info | close      the recorded world's full state now | where you are | close it
                                        (each takes --id ID; default the world `open` made last)
Sport shortcuts (generated from the sport's declaration):
@@SHORTCUTS@@"""
import os
import sys

# core 0.5.3 (CLIFAST, 10-30): one `game` call is one short process, so it imports only os and sys at the start (the
# interpreter's own ~15 ms is the floor). The match calls (spec, status, start, wait, observe, act, ready, resign, say,
# team, the shortcuts) go over a plain socket with the C parts of json; the client module (ro_client, whose imports
# and the TaskSpec reader cost ~0.1-0.3 s) is imported only for what needs it: `game program`, `game practice`, a
# persistent seat's disk count, and every request the fast path does not finish itself (a bare 429, a connection
# that fails or drops, a proxy in the environment), which it hands to ro_client.Seat with the same body and
# request_id. Same commands, arguments, output, exit status and identity headers as before
# (core/tests/test_game_fast.py).
VIEWS = "/app/output/views"
SEAT_ENV = '@@SEAT_ENV@@'                 # tools/generate.py: the declared defaults of the seat's settings
                                          # (core/taskspec.py ENV); not filled in (the repository): ro_client.settings()


def _client():
    """The client module (core 0.3.0: core/client.py, the seat's ro_client), imported on first use."""
    try:
        import ro_client
    except ImportError:                   # outside a seat (the repository's tests): the same module
        from core import client as ro_client
    return ro_client


# ------------------------------------------------------------------ JSON without the json package (its re: ~10 ms)
class _Ctx:                               # = json.JSONDecoder()'s settings, for the C scanner
    strict, object_hook, object_pairs_hook, parse_float, parse_int, memo = True, None, None, float, int, {}
    parse_constant = {"-Infinity": float("-inf"), "Infinity": float("inf"), "NaN": float("nan")}.__getitem__


def loads(s):
    """= json.loads(s): the C scanner json uses (_json), with json's own fallback for anything else (the same value
    or the same error)."""
    orig = s
    try:
        import _json
        if isinstance(s, (bytes, bytearray)):
            s = s.decode("utf-8")
        n, i = len(s), 0
        while i < n and s[i] in " \t\n\r":
            i += 1
        obj, i = _json.make_scanner(_Ctx)(s, i)
        while i < n and s[i] in " \t\n\r":
            i += 1
        if i == n:
            return obj
    except Exception:  # noqa: BLE001  (json says what is wrong)
        pass
    import json
    return json.loads(orig)


class _Other(Exception):
    pass


def dumps(o, indent=None, separators=None):
    """= json.dumps(o, indent=indent, separators=separators) for JSON values (dict with str keys, list, tuple, str, int,
    float, bool, None); anything else through json itself."""
    try:
        from _json import encode_basestring_ascii as enc
        item, key = separators or ((",", ": ") if indent is not None else (", ", ": "))
        pad = None if indent is None else " " * indent
        out = []

        def flt(x):
            if x != x:
                return "NaN"
            if x in (float("inf"), float("-inf")):
                return "Infinity" if x > 0 else "-Infinity"
            return float.__repr__(x)

        def val(v, level):
            if isinstance(v, str):
                out.append(enc(v))
            elif v is None:
                out.append("null")
            elif v is True:
                out.append("true")
            elif v is False:
                out.append("false")
            elif isinstance(v, int):
                out.append(int.__repr__(v))
            elif isinstance(v, float):
                out.append(flt(v))
            elif isinstance(v, (list, tuple, dict)):
                if not v:
                    out.append("{}" if isinstance(v, dict) else "[]")
                    return
                nl = None if pad is None else "\n" + pad * (level + 1)
                out.append("{" if isinstance(v, dict) else "[")
                if nl:
                    out.append(nl)
                first = True
                for x in v:
                    if not first:
                        out.append(item + nl if nl else item)
                    first = False
                    if isinstance(v, dict):
                        if not isinstance(x, str):
                            raise _Other
                        out.append(enc(x) + key)
                        val(v[x], level + 1)
                    else:
                        val(x, level + 1)
                if nl:
                    out.append("\n" + pad * level)
                out.append("}" if isinstance(v, dict) else "]")
            else:
                raise _Other
        val(o, 0)
        return "".join(out)
    except (_Other, ImportError, RecursionError):
        import json
        return json.dumps(o, indent=indent, separators=separators)


COMMANDS = loads('@@COMMANDS@@')          # shortcut -> [action type, field, field, ...]


# ------------------------------------------------------------------ the seat's settings
def _settings() -> dict:
    """The seat's settings `game` uses (= core/taskspec.py seat_settings: a name's value, or its declared default when
    unset or empty). SEAT_ENV holds the declared defaults (tools/generate.py, from taskspec.ENV): read here without
    importing the TaskSpec reader (~50 ms). Not filled in (the repository): ro_client.settings()."""
    if SEAT_ENV.startswith("@" + "@"):
        return _client().settings()
    dflt, env = loads(SEAT_ENV), os.environ

    def s(name):
        v = env.get(name)
        return v if v not in (None, "") else dflt.get(name)
    name, n = s("RO_PROGRAM_NAME"), s("RO_PROGRAM_LAUNCH")
    try:
        launch = (str(name)[:40], int(n)) if name and n else None
    except ValueError:
        launch = None
    return {"sim_url": s("SIM_URL"), "seat": s("SEAT"), "practice_url": s("PRACTICE_URL"),
            "agent_shells": tuple(x.strip() for x in (s("RO_AGENT_SHELLS") or "").split(",") if x.strip()),
            "program_dir": s("RO_PROGRAM_DIR"), "program_launch": launch, "rules_file": s("RO_RULES")}


_CF = _settings()
SIM, SEAT = _CF["sim_url"], _CF["seat"]
BASE = SIM + "/" + SEAT
PRACTICE = _CF["practice_url"]


# ------------------------------------------------------------------ D3: the identity of the program sending an act
# The same rules as core/client.py (program_sha, proc_ident, Ident.headers; its constants), here without its imports;
# core/tests/test_game_fast.py checks that both give the same headers. Record only (core/deploys.py).
PROG_EXT = ("py", "sh", "bash", "js", "mjs", "ts", "toml", "yaml", "yml", "cfg", "ini", "c", "cc", "cpp", "h", "hpp",
            "rs", "go", "jl", "r", "lua", "m")
PROG_NAMES = ("Makefile",)
PROG_SKIP = ("views", "frames", "snapshots", "__pycache__", ".git", "node_modules", ".cache")
MAX_FILES, MAX_HASH_BYTES = 4000, 32 << 20
WRAPPERS = ("sh", "bash", "dash", "zsh", "ash", "env", "timeout", "nohup", "setsid", "stdbuf", "nice", "time",
            "xargs", "flock", "taskset", "chrt", "ionice")
GENERIC_SHELLS = ("tmux", "tmux: server", "script", "sshd", "tini", "dumb-init", "docker-init")
CACHE_FILE = "/tmp/.ro_game_program_cache.json"       # D3: program file digests by mtime / size, across calls


def _sha256(data: bytes) -> str:
    try:
        from _sha2 import sha256          # Python 3.12 (the seat's), without OpenSSL's start-up
    except ImportError:
        from hashlib import sha256
    return sha256(data).hexdigest()


def program_sha(root, cache):
    """= ro_client.program_sha: (sha256[:16] of the program files under root, how many), cached by mtime / size."""
    rows, budget, n = [], MAX_HASH_BYTES, 0
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in PROG_SKIP)
        for f in sorted(files):
            if (f.rpartition(".")[2].lower() if "." in f else "") not in PROG_EXT and f not in PROG_NAMES:
                continue
            n += 1
            if n > MAX_FILES:
                break
            p = os.path.join(d, f)
            try:
                st = os.stat(p)
            except OSError:
                continue
            key = [st.st_mtime_ns, st.st_size]
            got = cache.get(p)
            if got and got[:2] == key:
                dig = got[2]
            elif st.st_size <= budget:
                try:
                    with open(p, "rb") as fh:
                        dig = _sha256(fh.read())[:16]
                except OSError:
                    continue
                budget -= st.st_size
                cache[p] = key + [dig]
            else:
                dig = f"size{st.st_size}-mtime{st.st_mtime_ns}"
            rows.append(f"{os.path.relpath(p, root)}\0{dig}\n")
        if n > MAX_FILES:
            break
    seen = {os.path.join(root, r.partition("\0")[0]) for r in rows}
    for p in [p for p in cache if p not in seen]:
        del cache[p]
    return _sha256("".join(rows).encode())[:16], min(n, MAX_FILES)


def _proc(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        with open(f"/proc/{pid}/stat") as f:
            rest = f.read().rpartition(")")[2].split()
        return argv, int(rest[1]), int(rest[19])        # argv, ppid, starttime
    except (OSError, ValueError, IndexError):
        return None


def proc_ident(via, pid):
    """= ro_client.proc_ident: the nearest process from pid up that is not a command wrapper; `interactive` when the
    walk ends at the agent's shell or harness (the review rule: core/sources.py)."""
    markers, pid = _CF["agent_shells"], pid or os.getpid()
    for _ in range(16):
        got = _proc(pid)
        if got is None:
            return None
        argv, ppid, start = got
        base = os.path.basename(argv[0]) if argv else ""
        wrapper = base in WRAPPERS and (base not in ("sh", "bash", "dash", "zsh", "ash") or len(argv) == 1 or
                                        argv[1].startswith("-"))
        if not wrapper or ppid <= 1:
            shell = base in GENERIC_SHELLS or (bool(markers) and base.startswith(markers))
            return {"pid": pid, "start": start, "argv": [a[:200] for a in argv[:8]], "via": via,
                    "interactive": shell or wrapper}
        pid = ppid
    return None


def _cache() -> dict:
    try:
        with open(CACHE_FILE) as f:
            cache = loads(f.read())
    except (OSError, ValueError):
        cache = {}
    return cache if isinstance(cache, dict) else {}


def _save(cache):
    try:
        tmp = f"{CACHE_FILE}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(dumps(cache))
        os.replace(tmp, CACHE_FILE)
    except OSError:
        pass


def ident_headers(cache=None):
    """= ro_client.Ident("game", <the caller of `game`>).headers(): the headers naming the program that runs `game
    act` (record only; {} when anything fails, as there)."""
    try:
        cache = {} if cache is None else cache
        sha = program_sha(_CF["program_dir"], cache)
        proc = proc_ident("game", os.getppid()) or {}
        launch = _CF["program_launch"]       # started by `game program` (core 0.4.8): its launch row
        if launch and proc:
            proc["program"], proc["launch"] = launch
        return {"X-RO-Program-Sha": sha[0], "X-RO-Program-Files": str(sha[1]),
                "X-RO-Proc": dumps(proc, separators=(",", ":"))[:4000]}
    except Exception:  # noqa: BLE001  (a record only: never stop an act)
        return {}


# ------------------------------------------------------------------ one request to the match
IDENT_EPS = ("act", "ready", "start", "resign")       # = ro_client.Seat.call: the requests with identity headers
NOT_REPEATED = ("say",)                               # = ro_client.Seat.NOT_REPEATED
HAND_OVER, REFUSED = object(), object()        # _fast: Seat.call's own way; refused (it waits, then again)


def _request_id() -> str:
    """= ro_client.new_request_id(): uuid4().hex."""
    b = bytearray(os.urandom(16))
    b[6], b[8] = (b[6] & 0x0F) | 0x40, (b[8] & 0x3F) | 0x80
    return b.hex()


def _fast(ep, body, headers, timeout=600.0):
    """One request to the match as ro_client.Seat.call sends it (urllib: GET without a body, else POST; Connection:
    close), over a plain socket. The reply as Seat.call returns it, or HAND_OVER for what Seat.call itself must do (a
    bare 429, a connection that fails or drops: REFUSED; an address or a reply out of the ordinary, a proxy)."""
    env = os.environ
    if env.get("http_proxy") or env.get("HTTP_PROXY") or not SIM.startswith("http://"):
        return HAND_OVER                  # urllib would use the proxy: its own way
    hostport, _, prefix = SIM[7:].partition("/")
    host, _, port = hostport.rpartition(":") if ":" in hostport else (hostport, "", "80")
    if not host or host.startswith("[") or not port.isdigit():
        return HAND_OVER
    path = ("/" + prefix).rstrip("/") + f"/{SEAT}/{ep}"
    data = None if body is None else dumps(body).encode()
    head = [f"{'GET' if data is None else 'POST'} {path} HTTP/1.1", f"Host: {hostport}", "Accept-Encoding: identity",
            "Content-Type: application/json", "Connection: close"]
    if data is not None:
        head.append(f"Content-Length: {len(data)}")
    head += [f"{k}: {v}" for k, v in headers.items()]
    raw = ("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + (data or b"")
    import _socket
    try:
        so, last = None, None
        for af, kind, proto, _, addr in _socket.getaddrinfo(host.encode("ascii"), int(port), 0,   # bytes: no idna
                                                            _socket.SOCK_STREAM):                 # codec (re: ~10 ms)
            try:
                so = _socket.socket(af, kind, proto)
                so.settimeout(timeout)
                so.connect(addr)
                break
            except OSError as exc:
                last = exc
                if so is not None:
                    so.close()
                so = None
        if so is None:
            raise last or OSError("no address")
        try:
            so.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
        except OSError:
            pass
        so.sendall(raw)
    except UnicodeError:
        return HAND_OVER
    except OSError:
        return REFUSED                    # never reached the match (urllib: URLError; Seat.call retries or raises)

    def dropped(why):                     # after the request went out: Seat.call sends it again (an act with the same
        if ep in NOT_REPEATED:            # request_id), except what may have reached the match and is never sent twice
            return {"error": f"the connection dropped before the reply ({why})", "http_status": -1}
        return REFUSED
    chunks = []
    try:
        while True:
            got = so.recv(1 << 20)
            if not got:
                break
            chunks.append(got)
    except TimeoutError:
        raise
    except OSError as exc:
        return dropped(type(exc).__name__)
    finally:
        so.close()
    reply = b"".join(chunks)
    top, sep, rest = reply.partition(b"\r\n\r\n")
    lines = top.decode("latin-1").split("\r\n")
    status = lines[0].split(" ", 2)
    if not sep or len(status) < 2 or not status[0].startswith("HTTP/") or not status[1].isdigit():
        return dropped("RemoteDisconnected") if not reply else HAND_OVER if ep not in NOT_REPEATED else \
            dropped("BadStatusLine")
    code, reason = int(status[1]), status[2] if len(status) > 2 else ""
    length = None
    for line in lines[1:]:
        k, _, v = line.partition(":")
        if k.strip().lower() == "content-length" and v.strip().isdigit():
            length = int(v.strip())
        elif k.strip().lower() == "transfer-encoding" and ep not in NOT_REPEATED:
            return HAND_OVER
    if length is not None:
        if len(rest) < length:            # cut short (http.client: IncompleteRead)
            return HAND_OVER if ep not in NOT_REPEATED else dropped("IncompleteRead")
        rest = rest[:length]
    if 200 <= code < 300:
        return loads(rest)                # = json.load(r)
    if code < 400:
        return HAND_OVER                  # (urllib follows redirects; the service sends none)
    if code == 429 and not rest:
        return REFUSED                    # the HTTP layer's limit, not the match's: Seat.call retries it
    try:
        out = loads(rest)
    except ValueError:
        out = {"error": f"HTTP Error {code}: {reason}"}
    out["http_status"] = code
    return out


def call(ep, body=None, base=None):
    if base is None:                     # the match: the identity headers (act, ready: the review from your shell), a
        if ep == "act" and isinstance(body, dict) and "request_id" not in body:     # request_id on every act (sent
            body = {**body, "request_id": _request_id()}     # again with the same id when the connection drops)
        cache = _cache() if ep in IDENT_EPS else {}
        try:
            out = _fast(ep, body, ident_headers(cache) if ep in IDENT_EPS else {})
            if out is not HAND_OVER and out is not REFUSED:
                return out
            ro_client = _client()        # the client module retries refused requests (core 0.3.0), same body and id
            seat = ro_client.Seat(SIM, SEAT, timeout=600, ident=ro_client.Ident("game", os.getppid(), cache=cache),
                                  learn_limits=False)   # one call per process: no pacing to learn (core 0.5.4)
            if out is REFUSED:           # its wait after a refusal, before it sends again
                import time
                backoff = getattr(seat, "backoff", None)
                time.sleep(backoff(0) if backoff else 0.25)
            return seat.call(ep, body)
        finally:
            if ep in ("act", "ready"):
                _save(cache)
    import urllib.error
    import urllib.request
    req = urllib.request.Request(base + "/" + ep, data=None if body is None else dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read()
            return loads(raw) if raw[:1] in (b"{", b"[") else {"text": raw.decode()}
    except urllib.error.HTTPError as e:
        try:
            out = loads(e.read())
        except ValueError:
            out = {"error": str(e)}
        out["http_status"] = e.code
        return out


def save(b64, name):
    """= base64.b64decode + tempfile.mkstemp(dir=VIEWS, prefix=name + "_", suffix=".png") (names of 8 characters of
    [a-z0-9_], mode 0600), without importing either."""
    import binascii
    os.makedirs(VIEWS, exist_ok=True)
    data = binascii.a2b_base64(b64.encode("ascii") if isinstance(b64, str) else b64)
    chars = "abcdefghijklmnopqrstuvwxyz0123456789_"
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    for _ in range(10000):
        p = os.path.join(os.path.abspath(VIEWS), name + "_" + "".join(chars[b % 37] for b in os.urandom(8)) + ".png")
        try:
            fd = os.open(p, flags, 0o600)
        except FileExistsError:
            continue
        with open(fd, "wb") as f:
            f.write(data)
        return p
    raise FileExistsError(17, "No usable temporary file name found")


def post_match_of(o):
    """core 0.4.9: the post-match request a reply carries after the final whistle (top level: status / wait / observe
    in real time; `now`: a refused act or ready; `state`: turn-based wait), else None."""
    if not isinstance(o, dict):
        return None
    for v in (o, o.get("now"), o.get("state")):
        pm = v.get("post_match") if isinstance(v, dict) else None
        if isinstance(pm, dict) and pm.get("text"):
            return pm
    return None


def show(o, prefix=""):
    pm = post_match_of(o)
    if pm:                               # on stderr and first: seen even when the JSON is piped into a parser or head
        sys.stderr.write(f"POST-MATCH STEP ({pm.get('left_s')} s left): {pm['text']}\n")
        sys.stderr.flush()
    if set(o) == {"text"}:
        print(o["text"])
        return
    ob = o.get("observation")
    if isinstance(ob, dict) and ob.get("image_png_b64"):
        ob["image_file"] = save(ob.pop("image_png_b64"), prefix + ("reply" if ob.get("of") else "obs"))
    for r in (o.get("results") or []) + (o.get("earlier") or []):      # practice /step: reply images per act
        rb = r.get("observation") if isinstance(r, dict) else None
        if isinstance(rb, dict) and rb.get("image_png_b64"):
            rb["image_file"] = save(rb.pop("image_png_b64"), prefix + "reply")
    for k in [k for k in o if k.endswith("_image_b64")]:
        if o[k]:
            o[k[:-4] + "_file"] = save(o.pop(k), k[:-10])
        else:
            o.pop(k)
    print(dumps(o, indent=1))




CURRENT = {"prepare": "prepare_left_s", "review": "review_left_s", "running": "match_left_s", "play": "match_left_s"}


def time_line(o):
    """`game time` (core 0.5.14): one `status` reply -> one line, the current phase and the time left in it, then the
    other clocks that count (`deadlines`, the same numbers as `game status`; turn-based: the chess clocks of `state`
    and the review window when your review is due). None when the reply carries no deadlines (an older service)."""
    if not isinstance(o, dict):
        return None
    d = o.get("deadlines")
    st = o.get("state") if isinstance(o.get("state"), dict) else o          # turn-based: {"state", "deadlines"}
    phase = st.get("phase") if isinstance(st, dict) else None
    if not isinstance(d, dict) or not isinstance(phase, str):
        return None

    def sec(v):
        return "none" if v is None else f"{int(max(0.0, float(v)))}s"      # whole seconds, never rounded up

    turn = st.get("turn") if "state" in o else None
    key = CURRENT.get(phase)
    out = [f"phase={phase}"]
    if key is not None:
        left = d.get(key)
        out.append("left=" + ("not_started" if phase == "prepare" and left is None else sec(left)))
    if turn is not None and phase == "play":
        out.append(f"turn={turn}")
        if turn == "review" and d.get("review_left_s") is not None:
            out.append("review_left=" + sec(d["review_left_s"]))
        for k in ("clock_left_s", "opponent_clock_left_s"):
            if st.get(k) is not None:
                out.append(f"{k[:-2]}={sec(st[k])}")
    for k in ("match_left_s", "wall_cap_left_s"):
        if k != key and d.get(k) is not None:
            out.append(f"{k[:-2]}={sec(d[k])}")
    if phase == "over" and st.get("reason"):
        out.append(f"reason={st['reason']}")
    return " ".join(out)


def game_time():
    """`game time`: one request (GET status), one line on stdout; exit 1 with the reason on stderr when the service
    does not answer or gives no deadlines."""
    o = call("status")
    pm = post_match_of(o)
    if pm:                               # as `game status` shows it: on stderr, first
        sys.stderr.write(f"POST-MATCH STEP ({pm.get('left_s')} s left): {pm['text']}\n")
        sys.stderr.flush()
    if not isinstance(o, dict):
        sys.exit(f"game time: the match service did not answer: {o!r}")
    if "error" in o or "http_status" in o:
        sys.exit(f"game time: the match service did not answer: {o.get('error') or o.get('text') or o}")
    line = time_line(o)
    if line is None:
        sys.exit("game time: this match's `status` reply gives no time left (`deadlines`); see `game spec` "
                 "phases.left")
    print(line)


def rules_text() -> str:
    """`game rules`: the seat's RULES.md (the task's full rules and every deviation from the rulebook; written by the
    generator: /opt/rules/RULES.md, or RO_RULES); no network."""
    path = _CF.get("rules_file") or "/opt/rules/RULES.md"
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        sys.exit(f"game rules: {e}")


def arg(name, x):
    """A shortcut's argument as the act body carries it: `entity` as written (an id), true / false as booleans, a
    number as a number, anything else (an enum value) as written; the core checks every field against the schema."""
    if name == "entity":
        return x
    if x in ("true", "false"):
        return x == "true"
    try:
        return float(x)
    except ValueError:
        return x


def practice(a):
    """game practice ...: the development world's service (core/practice.py)."""
    p = lambda ep, body=None: call(ep, body, PRACTICE)  # noqa: E731
    if a[:1] == ["new"] and len(a) == 2 and a[1].lstrip().startswith("{"):
        return p("new", loads(a[1]))
    if a[:1] == ["new"] and len(a) <= 3:
        body = {"seed": int(a[1]) if len(a) > 1 else 0}
        if len(a) == 3:
            body["opponent"] = a[2]
        return p("new", body)
    if a[:1] == ["step"] and len(a) in (3, 4):
        body = {"id": a[1], "acts": loads(a[2])}
        if len(a) == 4:
            body["n"] = int(a[3])
        return p("step", body)
    if a[:1] == ["observe"] and len(a) in (2, 3):
        return p("observe", {"id": a[1], **({"query": loads(a[2])} if len(a) == 3 else {})})
    if a[:1] == ["set"] and len(a) == 3:
        return p("set", {**loads(a[2]), "id": a[1]})
    if a[:1] == ["close"] and len(a) == 2:
        return p("close", {"id": a[1]})
    if a == ["worlds"]:
        return p("worlds")
    if a == [] or a == ["help"]:
        return p("")
    sys.exit(__doc__)


def _replay_id_file():
    return os.path.join(os.path.expanduser("~"), ".ro_replay_id")


def replay(a):
    """game replay ...: the previous match of a persistent series in a replay world of the development world's service
    (core/replayworld.py, core/practice.py /replay/...)."""
    wid = None
    if "--id" in a and a.index("--id") + 1 < len(a):
        i = a.index("--id")
        wid, a = a[i + 1], a[:i] + a[i + 2:]
    if a[:1] == ["open"] and len(a) <= 2:
        import urllib.error
        import urllib.request
        path = a[1] if len(a) == 2 else "/app/series/prev/replay.jsonl.gz"
        if not os.path.isfile(path):
            return {"error": f"no replay file at {path} (a persistent series has one from its second match on)"}
        with open(path, "rb") as f:
            data = f.read()
        req = urllib.request.Request(PRACTICE + "/replay/new", data=data,
                                     headers={"Content-Type": "application/gzip"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                out = loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                out = loads(e.read())
            except ValueError:
                out = {"error": str(e)}
            out["http_status"] = e.code
        except (urllib.error.URLError, OSError) as e:
            return {"error": f"the development world's service did not answer ({e}); this task may have none"}
        if out.get("id"):
            try:
                with open(_replay_id_file(), "w") as f:
                    f.write(str(out["id"]))
            except OSError:
                pass
        return out
    if wid is None:
        try:
            with open(_replay_id_file()) as f:
                wid = f.read().strip()
        except OSError:
            return {"error": "no replay world open: `game replay open` first (or --id ID)"}
    p = lambda ep, body=None: call("replay/" + ep, {"id": wid, **(body or {})}, PRACTICE)  # noqa: E731
    if a[:1] == ["seek"] and len(a) == 2:
        x = a[1]
        return p("seek", {"k": int(x[2:])} if x.startswith("k=") else {"t": float(x[2:] if x.startswith("t=") else x)})
    if a[:1] == ["step"] and len(a) <= 2:
        return p("step", {"n": int(a[1]) if len(a) == 2 else 1})
    if a[:1] == ["observe"] and len(a) <= 2:
        return p("observe", {"query": loads(a[1])} if len(a) == 2 else {})
    if a == ["view"]:
        o = p("spectator")
        if isinstance(o, dict) and o.get("image_png_b64"):
            o["spectator_image_b64"] = o.pop("image_png_b64")
        return o
    if a == ["truth"]:
        return p("truth")
    if a == ["info"]:
        return p("info")
    if a == ["close"]:
        return p("close")
    sys.exit(__doc__)


def program(a):
    """game program ...: start, replace, stop your programs (core/client.py program_*)."""
    if not a or a[0] not in ("start", "restart", "stop", "status"):
        sys.exit(__doc__)
    verb, rest, opts = a[0], a[1:], {}
    while rest and rest[0] in ("--name", "--log", "--grace", "--pid") and len(rest) >= 2:
        opts[rest[0][2:]] = rest[1]
        rest = rest[2:]
    if rest[:1] == ["--"]:
        rest = rest[1:]
    name = opts.get("name", "main")
    grace = float(opts.get("grace", 5.0))
    pid = int(opts["pid"]) if "pid" in opts else None
    try:
        if verb == "status":
            ro_client = _client()
            if "name" in opts:
                return ro_client.program_status(name)
            d = ro_client._state_dir()
            names = sorted(f[:-5] for f in (os.listdir(d) if os.path.isdir(d) else []) if f.endswith(".json"))
            return {"programs": [ro_client.program_status(n) for n in names]}
        if verb == "stop":
            if rest:
                sys.exit("game program stop takes no command (options: --name NAME, --pid PID, --grace S)")
            return _client().program_stop(name, pid=pid, grace_s=grace)
        if not rest:
            sys.exit(f"game program {verb}: the command to run is missing")
        cmd = rest[0] if len(rest) == 1 else rest
        if verb == "start":
            return _client().program_start(cmd, name=name, log=opts.get("log"))
        return _client().program_restart(cmd, name=name, log=opts.get("log"), grace_s=grace, pid=pid)
    except (RuntimeError, ValueError, OSError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def main(a):
    if a[:1] == ["program"]:
        o = program(a[1:])
        print(dumps(o, indent=1))
        sys.exit(1 if "error" in o or o.get("exited") is not None or o.get("stopped") is False else 0)
    if a[:1] == ["practice"]:
        return show(practice(a[1:]), "practice_")
    if a[:1] == ["replay"]:
        return show(replay(a[1:]), "replay_")
    turn = call("spec").get("protocol", "").startswith("eai-standard-turn") if a[:1] == ["wait"] else None
    if a == ["spec"]:
        show(call("spec"))
    elif a == ["status"]:
        st = call("status")
        if isinstance(st.get("disk"), dict) and "counts" in st["disk"]:   # persistent: the disk's use (core 0.4.3)
            ro_client = _client()
            st["disk"] = ro_client.disk_status(st["disk"], ro_client.user_home())
        show(st)
    elif a == ["time"]:                          # core 0.5.14: the phase and the time left in it, one line
        game_time()
    elif a == ["rules"]:                         # gen-2: the task's full rules and deviations (RULES.md in the seat)
        sys.stdout.write(rules_text())           # (impl/task 59dfa6b9's place; read through the loader: RO_RULES)
    elif a == ["start"]:
        show(call("start", {}))
    elif a[:1] == ["wait"] and len(a) <= 2:
        if turn:
            while True:
                o = call("wait", {"timeout_s": 60})
                st = o.get("state") or {}
                if "error" in o or st.get("done") or st.get("your_turn"):
                    break
            show(o)
        else:
            show(call("wait", {"dt": float(a[1]) if len(a) == 2 else 0.1}))
    elif a[:1] == ["observe"] and len(a) <= 2:
        show(call("observe", {"query": loads(a[1])} if len(a) == 2 else {}))
    elif a[:1] == ["act"] and len(a) == 2:
        v = loads(a[1])                     # a JSON list: a batch, one act per entity (core 0.3.0)
        show(call("act", {"acts": v} if isinstance(v, list) else v))
    elif a[:1] == ["ready"] and len(a) == 3:
        show(call("ready", {"why": a[1], "plan": a[2]}))
    elif a == ["resign"]:
        show(call("resign", {"confirm": True}))
    elif a[:1] == ["say"] and len(a) == 2:
        show(call("say", {"text": a[1]}))
    elif a[:1] == ["team"] and len(a) <= 2:
        show(call("team", {"since": int(a[1]) if len(a) == 2 else 0}))
    elif a and a[0] in COMMANDS and len(a) == len(COMMANDS[a[0]]):
        kind, *names = COMMANDS[a[0]]
        show(call("act", {"type": kind, **{n: arg(n, x) for n, x in zip(names, a[1:])}}))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
