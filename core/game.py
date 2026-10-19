#!/usr/bin/env python3
"""game - your seat in the match (the same commands for every sport; the actions are the sport's, see `game spec`).

  game spec                  the sport: actions (types, fields, ranges), cameras, units, rules, timing (the two
                             phases: `phases` = preparation deadline + match time, what is left; `failure_rule`:
                             what happens when your program crashes, goes silent or answers late)
  game status                the current state, no images (`phase`, `world`: frozen / running)
  game start                 you are ready (preparation over); returns at once; the match begins when every seat
                             has started (before the preparation deadline: `start` / `phases` in `game spec`)
  game wait [SECONDS]        turn-based: block until it is your turn; real time: let the world run SECONDS (<= 1);
                             while the world is frozen (before the start, in a review) it returns when the world
                             runs again, when the match is over, or at once if a start / ready is due from you
  game observe [QUERY_JSON]  the state and the camera images (saved as PNG under /app/output/views/)
  game act ACTION_JSON       one action, e.g. game act '{"type": "throw", ...}' (if the sport shows the result
                             in images, they are saved like observe's, as reply_*.png)
  game ready "WHY" "PLAN"    your review (after each of your actions, turn-based; at each review, real time);
                             returns at once: play goes on when every seat due is ready (`game status` / `game wait`)
  game say "TEXT"            team formats: a message to your teammates (never shown to the other side)
  game team [SINCE]          team formats: your teammates' messages after seq SINCE (default 0); reading never
                             consumes them (observe / status show the recent ones and team_seq, the newest seq)
Development world (tasks that have one: http://practice:8100/, GET / explains it; not scored):
  game practice new [SEED [OPPONENT]] | new BODY_JSON     open a practice world -> its id (BODY: seed, opponent,
                                                          scene, first)
  game practice step ID ACTS_JSON [N]   acts ([act, ...] or {"SEAT": [...]}), then N control steps (real time)
  game practice observe ID [QUERY_JSON] the state and the camera images, exactly as in the match (practice_*.png)
  game practice set ID BODY_JSON        the sport's /set (e.g. a ball machine, a placement)
  game practice close ID | worlds
Sport shortcuts (generated from the sport's declaration):
@@SHORTCUTS@@"""
import base64
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request

COMMANDS = json.loads('@@COMMANDS@@')       # shortcut -> [action type, field, field, ...]
VIEWS = "/app/output/views"
BASE = os.environ.get("SIM_URL", "http://sim:8000") + "/" + os.environ.get("SEAT", "A")
PRACTICE = os.environ.get("PRACTICE_URL", "http://practice:8100")

# ---------------------------------------------------------------- D3: the identity of the program sending an act
# (core/deploys.py; the same code in core/game.py): request headers, record only (never scored, never replayed).
PROG_EXT = ("py", "sh", "bash", "js", "mjs", "ts", "toml", "yaml", "yml", "cfg", "ini", "c", "cc", "cpp", "h", "hpp",
            "rs", "go", "jl", "r", "lua", "m")            # = tools/snapshot_watch.py PROG_EXT
PROG_NAMES = ("Makefile",)
PROG_SKIP = ("views", "frames", "snapshots", "__pycache__", ".git", "node_modules", ".cache")
MAX_FILES, MAX_HASH_BYTES = 4000, 32 << 20
WRAPPERS = ("sh", "bash", "dash", "zsh", "ash", "env", "timeout", "nohup", "setsid", "stdbuf", "nice", "time",
            "xargs", "flock", "taskset", "chrt", "ionice")
HARNESS_PREFIXES = ("codex", "claude")    # the harness binaries themselves (Codex runs `bash -lc CMD` under
                                          # its own binary: core 0.2.39, the review from the shell)
AGENT_SHELLS = tuple(os.environ.get("RO_AGENT_SHELLS", "node,tmux,tmux: server,script,sshd,tini,dumb-init,"
                                     "docker-init").split(","))   # + the harness's own binary names, if the seat sets them


def program_sha(root=None, cache=None):
    """(sha256[:16] of the seat's program files under root, how many): paths + contents, cached by mtime / size."""
    root = root or os.environ.get("RO_PROGRAM_DIR", "/app/output")
    cache = {} if cache is None else cache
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
                        dig = hashlib.sha256(fh.read()).hexdigest()[:16]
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
    return hashlib.sha256("".join(rows).encode()).hexdigest()[:16], min(n, MAX_FILES)


def _proc(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        with open(f"/proc/{pid}/stat") as f:
            rest = f.read().rpartition(")")[2].split()
        return argv, int(rest[1]), int(rest[19])        # argv, ppid, starttime
    except (OSError, ValueError, IndexError):
        return None


def proc_ident(via, pid=None):
    """The program process: the nearest process from pid (default: this one) up that is not a command wrapper."""
    pid = pid or os.getpid()
    for _ in range(16):
        got = _proc(pid)
        if got is None:
            return None
        argv, ppid, start = got
        base = os.path.basename(argv[0]) if argv else ""
        wrapper = base in WRAPPERS and (base not in ("sh", "bash", "dash", "zsh", "ash") or len(argv) == 1 or
                                        argv[1].startswith("-"))
        if not wrapper or ppid <= 1:
            return {"pid": pid, "start": start, "argv": [a[:200] for a in argv[:8]], "via": via,
                    "interactive": base in AGENT_SHELLS or base.startswith(HARNESS_PREFIXES) or wrapper}
        pid = ppid
    return None


class Ident:
    """The headers of this process's acts (the program sha recomputed at most every `every_s` seconds)."""

    def __init__(self, via="client", pid=None, every_s=1.0, cache=None):
        self.via, self.pid, self.every_s, self.t, self.sha = via, pid, every_s, -1e9, None
        self.cache = {} if cache is None else cache
        self.proc = None

    def headers(self) -> dict:
        try:
            if time.monotonic() - self.t >= self.every_s:
                self.sha, self.t = program_sha(cache=self.cache), time.monotonic()
            if self.proc is None:
                self.proc = proc_ident(self.via, self.pid) or {}
            return {"X-RO-Program-Sha": self.sha[0], "X-RO-Program-Files": str(self.sha[1]),
                    "X-RO-Proc": json.dumps(self.proc, separators=(",", ":"))[:4000]}
        except Exception:  # noqa: BLE001  (a record only: never stop an act)
            return {}
# ---------------------------------------------------------------- end D3


CACHE_FILE = "/tmp/.ro_game_program_cache.json"       # D3: program file digests by mtime / size, across calls


def ident_headers():
    """D3 (core/deploys.py): the headers naming the program that runs `game act` (record only)."""
    try:
        with open(CACHE_FILE) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    out = Ident("game", os.getppid(), cache=cache if isinstance(cache, dict) else {}).headers()
    try:
        tmp = f"{CACHE_FILE}.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(cache, f)
        os.replace(tmp, CACHE_FILE)
    except OSError:
        pass
    return out


def call(ep, body=None, base=None):
    extra = ident_headers() if ep in ("act", "ready") and base is None else {}   # ready: from your shell only
    req = urllib.request.Request((base or BASE) + "/" + ep, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **extra})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read()
            return json.loads(raw) if raw[:1] in (b"{", b"[") else {"text": raw.decode()}
    except urllib.error.HTTPError as e:
        try:
            out = json.load(e)
        except ValueError:
            out = {"error": str(e)}
        out["http_status"] = e.code
        return out


def save(b64, name):
    os.makedirs(VIEWS, exist_ok=True)
    fd, p = tempfile.mkstemp(dir=VIEWS, prefix=name + "_", suffix=".png")
    with os.fdopen(fd, "wb") as f:
        f.write(base64.b64decode(b64))
    return p


def show(o, prefix=""):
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
    print(json.dumps(o, indent=1))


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
        return p("new", json.loads(a[1]))
    if a[:1] == ["new"] and len(a) <= 3:
        body = {"seed": int(a[1]) if len(a) > 1 else 0}
        if len(a) == 3:
            body["opponent"] = a[2]
        return p("new", body)
    if a[:1] == ["step"] and len(a) in (3, 4):
        body = {"id": a[1], "acts": json.loads(a[2])}
        if len(a) == 4:
            body["n"] = int(a[3])
        return p("step", body)
    if a[:1] == ["observe"] and len(a) in (2, 3):
        return p("observe", {"id": a[1], **({"query": json.loads(a[2])} if len(a) == 3 else {})})
    if a[:1] == ["set"] and len(a) == 3:
        return p("set", {**json.loads(a[2]), "id": a[1]})
    if a[:1] == ["close"] and len(a) == 2:
        return p("close", {"id": a[1]})
    if a == ["worlds"]:
        return p("worlds")
    if a == [] or a == ["help"]:
        return p("")
    sys.exit(__doc__)


def main(a):
    if a[:1] == ["practice"]:
        return show(practice(a[1:]), "practice_")
    turn = call("spec").get("protocol", "").startswith("eai-standard-turn") if a[:1] == ["wait"] else None
    if a == ["spec"]:
        show(call("spec"))
    elif a == ["status"]:
        show(call("status"))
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
        show(call("observe", {"query": json.loads(a[1])} if len(a) == 2 else {}))
    elif a[:1] == ["act"] and len(a) == 2:
        show(call("act", json.loads(a[1])))
    elif a[:1] == ["ready"] and len(a) == 3:
        show(call("ready", {"why": a[1], "plan": a[2]}))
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
