#!/usr/bin/env python3
"""The delta observation replies give the program exactly the plain reply's objects (core 0.5.41, core/wire.py): over a
recorded match's replay, for every step and every seat, the act reply the world would send (`now` = the core's state
fields + Match.observe, the observe cache on as in a live world): the object ro_client rebuilds from the wire message
(core/wire.py compose -> core/client.py wire_loads) is identical to the object the plain reply decodes to (types,
dict key order, float bits, list order). Every list item is re-encoded at every use (check mode): an item whose bytes
change while it is shown is counted (must be 0). Perturbations: lost replies, restarted clients (hold nothing), stale
tokens from an earlier reply, tokens the world never gave, replies skipped, and the program editing its copies.

    python3 tools/realtime/wire_identity.py EPISODE hidden|dev OUT.json [STEPS]

hidden: a hidden-seed match with a dummy seed and salt (the scrub on every reply); dev: a public seed. The CI runs a
slice (sports/soccer_ssl/tests/test_wire_identity.py); the release gate the whole match (tools/realtime/release_gate.sh)."""
import dataclasses, gzip, json, os, random, struct, sys, time
from collections import defaultdict
EP, MODE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "framework")]; os.chdir(REPO)
from core.episode import header_cfg, load_plugin
from core import client as C, fastenc, seeds, wire as W
rows = [json.loads(l) for l in gzip.open(EP, "rt")]
cfg = dataclasses.replace(header_cfg(rows[0]), slowdown=1.0)
m = load_plugin(str(REPO / "sports" / rows[0]["sport"] / "plugin.py")).build(cfg)
assert m._obs_cache is not None
at = defaultdict(list)
for r in rows:
    if r.get("ev") == "cmd":
        at[int(r["k"])].append(r)
DUMMY_SEED, DUMMY_SALT = 424242, "wire-identity-dummy-salt"      # a made-up hidden seed: the scrub's work, no secret
H = ({"seed": DUMMY_SEED, "salt": DUMMY_SALT, "world": seeds.world_seed(rows[0]["sport"], DUMMY_SEED, DUMMY_SALT)}
     if MODE == "hidden" else None)
w = W.Wire(m.wire_lists, H, check=True)
rng = random.Random(11)


def same(a, b, path="$"):
    if type(a) is not type(b):
        raise AssertionError(f"{path}: {type(a).__name__} v {type(b).__name__}")
    if type(a) is dict:
        if list(a) != list(b):
            raise AssertionError(f"{path}: keys differ")
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif type(a) is list:
        if len(a) != len(b):
            raise AssertionError(f"{path}: len {len(a)} v {len(b)}")
        for i in range(len(a)):
            same(a[i], b[i], f"{path}[{i}]")
    elif type(a) is float:
        if struct.pack("<d", a) != struct.pack("<d", b):
            raise AssertionError(f"{path}: {a!r} v {b!r}")
    elif a != b:
        raise AssertionError(f"{path}: {a!r} v {b!r}")


held = {s: None for s in cfg.seats}
old = {s: [] for s in cfg.seats}
cnt = defaultdict(int)
t0 = time.time()
n = 0
while n < N:
    k = m.k
    for r in at.get(k, ()):
        m.apply(r["seat"], r["cmd"])
    m.step()
    n += 1
    for s in cfg.seats:
        if rng.random() < 0.15:
            cnt["skipped"] += 1
            continue
        now = {"phase": "running", "done": False, "reason": None, "ready": {x: False for x in cfg.seats},
               "world": "running", "step": m.k, "t_sim": m.k * m.dt, **m.observe(s, None)}
        out = {"call": "act", "act_id": n, "received_step": k, "effect_step": k, "took_effect": {"step": k}, "now": now}
        ref = C.reply_loads(b"".join(bytes(p) for p in fastenc.encode(out, H)))
        c = rng.random()
        if c < 0.01:
            use, have = None, "0badc0de.%d" % n          # a token the world never gave
            cnt["bogus"] += 1
        elif c < 0.04 and old[s]:
            use = rng.choice(old[s]); have = use[0]      # an older reply still held (another thread / process)
            cnt["stale"] += 1
        else:
            if c > 0.98:
                held[s] = None                           # a restarted client
                cnt["restart"] += 1
            use = held[s]; have = use[0] if use else None
        parts = w.compose(s, have, out)
        assert parts is not None
        pre = C.preclone(use) if rng.random() < 0.5 else None    # the copies made while waiting (kept connection)
        if pre is not None:
            cnt["preclone"] += 1
        got, new = C.wire_loads(b"".join(bytes(p) for p in parts), use, pre)
        same(got, ref)
        cnt["compared"] += 1
        if rng.random() < 0.03:
            cnt["lost"] += 1                             # the reply never reached the client: it keeps what it held
        else:
            held[s] = new
            old[s] = (old[s] + [new])[-W.RING:]
        if rng.random() < 0.2:                           # the program edits what it got: the cache stays intact
            for p in got["now"]["vision"]["packets"]:
                p["detection"]["robots_blue"] = []
                p.pop("detection", None)
    st = m.phase().state
    if st == "finished":
        break
    if st != "playing":
        try:
            m.resume()
        except Exception:
            break
    if n % 5000 == 0:
        print(n, dict(cnt), dict(w.stats), round(time.time() - t0), flush=True)
assert w.stats["changed"] == 0, w.stats
res = {"mode": MODE, "steps": n, "final_state_sha": m.state_digest(), "counts": dict(cnt), "wire_stats": dict(w.stats),
       "packets_changed_while_shown": w.stats["changed"], "identical": True, "wall_s": round(time.time() - t0, 1)}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res))
