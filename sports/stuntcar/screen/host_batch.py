"""Host-side batch for step 4 (fast path; the official loop is tools/screen/play.py in the sport's image, one container
per match). The loop model: a seat with nothing in flight observes every D = 3 control steps (30 ms); an act takes
effect D steps after the state it answers (a simulated program latency, as play.py --program-latency 3; the match's
rule itself is e = r + L, core 0.5.0); the layer's tick runs every step.
Matches run in worker processes (no containers). Usage:

    python screen/host_batch.py --formats bigair --levels 1-4 --seeds 1-20 --variants reference,nop,... --out FILE.jsonl [--opt calm=1]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def rng_list(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def one(args):
    fmt, level, seed, variant, opts = args
    import importlib
    import hooks
    importlib.reload(hooks)
    if hasattr(hooks, "prepare"):
        hooks.prepare(variant, opts)
    import stunt as S
    import plugin as P
    from core.sport import MatchConfig
    t0 = time.time()
    alevel = getattr(hooks, "ACTION_LEVELS", {}).get(variant, "high")
    params = dict(getattr(hooks, "PARAMS", {}).get(variant, {}))
    cfg = MatchConfig(sport="stuntcar", format=fmt, seats=("A",), seed=seed, first="A", action_level=alevel, level=level,
                      params=params)
    m = P.SPORT.build(cfg)
    layer = P.SPORT.action_layer(alevel)
    spec = P.SPORT.spec(cfg, "A", m)
    spec["action_level"] = alevel
    player = hooks.make_player(variant, spec, "A", seed, 3, opts)
    D = int(opts.get("D", 3))                          # the simulated program latency (the former reaction delay)
    live = "live" in opts                              # --opt live=1 [--opt D=P]: the live loop of FlatReference.play: a
    # new act as soon as the last took effect (every P steps), computed from the state P steps before its effect with
    # lead = P (+ --opt ins=1: + the INS estimate's step) and play()'s hold
    every = 1 if live else int(opts.get("every", D))                  # tools/screen/play.py: a seat with nothing in flight observes every D
    # steps; --opt every=9: the core client's loop over HTTP in a Harbor match (wait 0.05 s + the act's round trip)
    pending = []
    while not m.ev.over:
        if m.review:
            m.resume()
            pending = []
            continue
        k = m.k
        tick = layer.tick("A", m) if hasattr(layer, "tick") else None
        if tick is not None:
            m.apply("A", tick)
        due = [c for (kk, c) in pending if kk <= k]
        pending = [(kk, c) for (kk, c) in pending if kk > k]
        for c in due:                                       # an act takes effect D steps after the state it answered
            low, _ = layer.lower("A", c, None, m)
            if low.get("type") != "noop":
                m.apply("A", low)
        if k % every == 0 and not pending:                  # one act in flight; observe again once it took effect
            st = m.observe("A")
            st["world"] = "running"
            if live:
                a = player.act({"state": st, "observation": {}}, lead=(D + int(opts.get("ins", 0))) * 0.01,
                               hold=min(player.HOLD_MAX_S, max(player.HOLD_S, player.HOLD_LOOPS * D * 0.01)))
            else:
                a = player.act({"state": st, "observation": {}})
            if a is not None:
                pending = [(k + D, layer.parse("A", a, m, {}))]
        m.step()
    f = m.final_fields()
    res = {"sport_fields": f}
    out = dict(fmt=fmt, level=level, seed=seed, variant=variant, opts=opts, total=f["total"], success=f["success"],
               runs=[(r["points"], r.get("trick"), r.get("fail"), r.get("air_used_kg")) for r in f["results"]],
               digest=m.state_digest(), wall=round(time.time() - t0, 1))
    out.update(hooks.summary(res, None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", default="bigair"); ap.add_argument("--levels", default="1-4"); ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--variants", default="reference"); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--opt", action="append", default=[])
    a = ap.parse_args()
    opts = dict(o.split("=", 1) for o in a.opt)
    done = set()
    if Path(a.out).exists():
        for line in open(a.out):
            try:
                r = json.loads(line)
                done.add((r["fmt"], r["level"], r["seed"], r["variant"]))
            except Exception:
                pass
    jobs = [(f, l, s, v, opts) for f in a.formats.split(",") for v in a.variants.split(",") for l in rng_list(a.levels)
            for s in rng_list(a.seeds) if (f, l, s, v) not in done]
    with Pool(a.jobs) as p, open(a.out, "a") as fh:
        for r in p.imap_unordered(one, jobs):
            fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
