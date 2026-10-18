#!/usr/bin/env python3
"""game - your seat in the match (the same commands for every sport; the actions are the sport's, see `game spec`).

  game spec                  the sport: actions (types, fields, ranges), cameras, units, rules, timing
  game status                the current state, no images
  game start                 you are ready (preparation over); the match begins when every seat has started
  game wait [SECONDS]        turn-based: block until it is your turn; real time: let the world run SECONDS (<= 1)
  game observe [QUERY_JSON]  the state and the camera images (saved as PNG under /app/output/views/)
  game act ACTION_JSON       one action, e.g. game act '{"type": "throw", ...}' (if the sport shows the result
                             in images, they are saved like observe's, as reply_*.png)
  game ready "WHY" "PLAN"    your review (after each of your actions, turn-based; at each review, real time)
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
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request

COMMANDS = json.loads('@@COMMANDS@@')       # shortcut -> [action type, field, field, ...]
VIEWS = "/app/output/views"
BASE = os.environ.get("SIM_URL", "http://sim:8000") + "/" + os.environ.get("SEAT", "A")
PRACTICE = os.environ.get("PRACTICE_URL", "http://practice:8100")


def call(ep, body=None, base=None):
    req = urllib.request.Request((base or BASE) + "/" + ep, data=None if body is None else json.dumps(body).encode(),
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
