#!/usr/bin/env python3
"""game - your seat in the match (the same commands for every sport; the actions are the sport's, see `game spec`).

  game spec                  the sport: actions (types, fields, ranges), cameras, units, rules, timing (the two
                             phases: `phases` = preparation deadline + match time, what is left; `failure_rule`:
                             what happens when your program crashes, goes silent or answers late)
  game rules                 the task's full rules and every deviation from the rulebook (RULES.md)
  game status                the current state, no images (`phase`, `world`: frozen / running); in a series
                             (persistent) also your carried state's disk use against the cap (`disk`: a warning
                             at 80 %; over the cap at the end of the match, that match's state is not carried)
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
Sport shortcuts (generated from the sport's declaration):
@@SHORTCUTS@@"""
import base64
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request

COMMANDS = json.loads('@@COMMANDS@@')       # shortcut -> [action type, field, field, ...]
VIEWS = "/app/output/views"

try:                                      # core 0.3.0: one client module (core/client.py, the seat's ro_client)
    import ro_client
except ImportError:                       # outside a seat (the repository's tests): the same module
    from core import client as ro_client

_CF = ro_client.settings()                # core 0.4.0: the seat's settings (core/taskspec.py, the one reader)
SIM, SEAT = _CF["sim_url"], _CF["seat"]
BASE = SIM + "/" + SEAT
PRACTICE = _CF["practice_url"]

# D3: the identity of the program sending an act (core/deploys.py), computed by the client module: record only.
Ident = ro_client.Ident


CACHE_FILE = "/tmp/.ro_game_program_cache.json"       # D3: program file digests by mtime / size, across calls


def _cache() -> dict:
    try:
        with open(CACHE_FILE) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        cache = {}
    return cache if isinstance(cache, dict) else {}


def _save(cache):
    try:
        tmp = f"{CACHE_FILE}.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(cache, f)
        os.replace(tmp, CACHE_FILE)
    except OSError:
        pass


def ident_headers():
    """D3 (core/deploys.py): the headers naming the program that runs `game act` (record only)."""
    cache = _cache()
    out = Ident("game", os.getppid(), cache=cache).headers()
    _save(cache)
    return out


def call(ep, body=None, base=None):
    if base is None:                     # the match, through the client module (core 0.3.0): the identity headers
        cache = _cache()                 # (act, ready: the review from your shell), a request_id on every act (sent
        seat = ro_client.Seat(SIM, SEAT, timeout=600, ident=Ident("game", os.getppid(), cache=cache),   # again
                              learn_limits=False)    # one call per process: no pacing to learn (core 0.5.0)
        try:                             # with the same id when the connection drops), retries of refused requests
            return seat.call(ep, body)
        finally:
            if ep in ("act", "ready"):
                _save(cache)
    req = urllib.request.Request(base + "/" + ep, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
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
    print(json.dumps(o, indent=1))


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
            if "name" in opts:
                return ro_client.program_status(name)
            d = ro_client._state_dir()
            names = sorted(f[:-5] for f in (os.listdir(d) if os.path.isdir(d) else []) if f.endswith(".json"))
            return {"programs": [ro_client.program_status(n) for n in names]}
        if verb == "stop":
            if rest:
                sys.exit("game program stop takes no command (options: --name NAME, --pid PID, --grace S)")
            return ro_client.program_stop(name, pid=pid, grace_s=grace)
        if not rest:
            sys.exit(f"game program {verb}: the command to run is missing")
        cmd = rest[0] if len(rest) == 1 else rest
        if verb == "start":
            return ro_client.program_start(cmd, name=name, log=opts.get("log"))
        return ro_client.program_restart(cmd, name=name, log=opts.get("log"), grace_s=grace, pid=pid)
    except (RuntimeError, ValueError, OSError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def main(a):
    if a[:1] == ["program"]:
        o = program(a[1:])
        print(json.dumps(o, indent=1))
        sys.exit(1 if "error" in o or o.get("exited") is not None or o.get("stopped") is False else 0)
    if a[:1] == ["practice"]:
        return show(practice(a[1:]), "practice_")
    turn = call("spec").get("protocol", "").startswith("eai-standard-turn") if a[:1] == ["wait"] else None
    if a == ["spec"]:
        show(call("spec"))
    elif a == ["status"]:
        st = call("status")
        if isinstance(st.get("disk"), dict) and "counts" in st["disk"]:   # persistent: the disk's use (core 0.4.3)
            st["disk"] = ro_client.disk_status(st["disk"], ro_client.user_home())
        show(st)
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
        show(call("observe", {"query": json.loads(a[1])} if len(a) == 2 else {}))
    elif a[:1] == ["act"] and len(a) == 2:
        v = json.loads(a[1])                     # a JSON list: a batch, one act per entity (core 0.3.0)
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
