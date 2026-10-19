"""Contract ①, the player's side: a stdlib client of the match service and the loop that lets a built-in player (the
sport's reference player, scripted opponents, check policies) play over HTTP exactly as a model's program would.

A built-in player is an object made by factory(spec, seat, seed) with
    act(view) -> body | None     view = {"state": <the seat's state>, "observation": <the /observe observation>}
                                 (body = the /act request; None = nothing now, realtime only)
    review(reply) -> (why, plan) optional; called after each own action (turn) or at each review (realtime)
    message(view) -> text | None optional (realtime, core 0.2.21): a team-channel message to the seat's teammates
                                 (POST /say; refused messages, e.g. faster than the channel allows, are dropped)
    every_s                      optional attribute (realtime): the game seconds the loop waits after each decision
                                 (default 0.05); a player that controls at a faster rate declares it (e.g. 0.01)

    python3 -m core.client MODULE:FACTORY        (SIM_URL, SEAT; e.g. the task's solution/oracle_play.py)
"""
from __future__ import annotations

import hashlib
import http.client
import importlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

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


class Seat:
    """One seat's calls. The service allows 20 requests per second and 4 open requests per seat: the client keeps
    under that (MIN_GAP_S between calls) and retries a request the HTTP layer refused before reading it (a bare 429
    or a reset connection), which never reached the match. A connection that drops before its reply (core 0.2.35:
    http.client.RemoteDisconnected, ConnectionResetError or BrokenPipeError raised while the reply is read, which
    urllib does not wrap) is retried the same way, except for the calls that change the match (NOT_REPEATED: the
    request may have reached it, so it is never sent twice): those return {"error", "http_status": -1}, and the
    loop goes on as after a refused call."""
    MIN_GAP_S = 0.06
    NOT_REPEATED = ("act", "say")

    def __init__(self, base: str, seat: str, timeout: float = 600):
        self.base, self.seat, self.timeout, self.last = base.rstrip("/"), seat, timeout, 0.0
        self.ident = Ident("client")             # D3: the act's program (headers; core/deploys.py)

    def call(self, ep: str, body: dict | None = None, tries: int = 20) -> dict:
        for i in range(tries):
            time.sleep(max(0.0, self.last + self.MIN_GAP_S - time.monotonic()))
            self.last = time.monotonic()
            req = urllib.request.Request(f"{self.base}/{self.seat}/{ep}",
                                         data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  **(self.ident.headers() if ep in ("act", "ready") else {})})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                raw = e.read()
                if e.code == 429 and not raw and i + 1 < tries:          # the HTTP layer's limit, not the match's
                    time.sleep(0.25 * (i + 1))
                    continue
                try:
                    out = json.loads(raw)
                except ValueError:
                    out = {"error": str(e)}
                out["http_status"] = e.code
                return out
            except urllib.error.URLError as e:
                if isinstance(e.reason, (BrokenPipeError, ConnectionResetError, ConnectionRefusedError)) and \
                        i + 1 < tries:
                    time.sleep(0.25 * (i + 1))
                    continue
                raise
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError) as e:
                if ep in self.NOT_REPEATED:     # it may have reached the match: report it, never send it twice
                    return {"error": f"the connection dropped before the reply ({type(e).__name__})",
                            "http_status": -1}
                if i + 1 < tries:
                    time.sleep(0.25 * (i + 1))
                    continue
                raise
        raise RuntimeError("the match service kept refusing")


def wait_for(base: str, seat: str, deadline_s: float = 300) -> dict:
    t = time.time()
    while time.time() - t < deadline_s:
        try:
            out = Seat(base, seat, 10).call("spec")
            if "error" not in out:
                return out
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("the match service did not answer")


def review_of(player, reply) -> tuple[str, str]:
    f = getattr(player, "review", None)
    return f(reply) if f else ("played as planned", "go on with the same plan")


REPLY_IMAGES = [0]                      # acts whose reply carried images of their result (core 0.2.8)


def play_turn(c: Seat, player) -> dict:
    c.call("start", {})
    while True:
        st = c.call("wait", {"timeout_s": 60}).get("state") or {}
        if st.get("done"):
            return st
        if not st.get("your_turn"):
            continue
        if st.get("awaiting_review"):
            why, plan = review_of(player, st)
            c.call("ready", {"why": why, "plan": plan})
            continue
        view = c.call("observe", {})
        body = player.act({"state": view.get("state") or {}, "observation": view.get("observation") or {}})
        reply = c.call("act", body)
        REPLY_IMAGES[0] += bool((reply.get("observation") or {}).get("image_png_b64"))
        if (reply.get("state") or {}).get("done"):
            return reply["state"]
        if reply.get("http_status"):
            print("refused:", json.dumps(reply)[:300], file=sys.stderr)
            continue
        why, plan = review_of(player, reply)
        c.call("ready", {"why": why, "plan": plan})


def play_realtime(c: Seat, player, every_s: float = 0.05) -> dict:
    every_s = float(getattr(player, "every_s", every_s))   # the player's declared decision cadence (game seconds)
    c.call("start", {})
    while True:
        view = c.call("observe", {})
        now = view.get("now") or {}
        if now.get("done"):
            return now
        if now.get("world") == "frozen" and now.get("phase") == "review" and not now.get("ready", {}).get(c.seat):
            why, plan = review_of(player, now)
            c.call("ready", {"why": why, "plan": plan})
            c.call("wait", {"dt": every_s})      # D2: ready returns at once; a frozen wait returns when play resumes
            continue
        if now.get("world") == "running":
            v = {"state": now, "observation": view.get("observation") or {}}
            body = player.act(v)
            if body is not None:
                c.call("act", body)
            say = getattr(player, "message", None)
            text = say(v) if say is not None else None
            if text:
                c.call("say", {"text": text})
        c.call("wait", {"dt": every_s})


def main(argv):
    mod, _, name = argv[0].partition(":")
    sys.path.insert(0, os.getcwd())
    factory = getattr(importlib.import_module(mod), name or "Reference")
    base, seat = os.environ.get("SIM_URL", "http://sim:8000"), os.environ.get("SEAT", "A")
    spec = wait_for(base, seat)
    player = factory(spec, seat, int(os.environ.get("RO_PLAYER_SEED", "0")))
    c = Seat(base, seat)
    proto = spec.get("protocol", "")
    end = play_turn(c, player) if proto.startswith("eai-standard-turn") else play_realtime(c, player)
    print(json.dumps({"final_state": {k: end.get(k) for k in ("reason", "won", "winner", "scores") if k in end},
                      "replies_with_images": REPLY_IMAGES[0]}))


if __name__ == "__main__":
    main(sys.argv[1:])
