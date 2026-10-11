"""One in-process match for the model-free screening checks (docs/construction_zh.md step 4): a player VARIANT that
the sport's screening hooks build (sports/<sport>/screen/hooks.py), against the sport's scripted opponent (format
match) or another variant (format duel), with an effect delay.

Runs inside the sport's image with the assembled simulator directory (tools/sportlib.assemble_sim) at /srv and the
hooks at /screen (tools/screen/batch.py starts it):

    python3 /tools/play.py --hooks /screen/hooks.py --variant V [--opp-variant W] --level L --seed S --delay D \
        --out DIR

The loop is core/local.py's real-time loop with one change, the latency model: an action takes effect D control steps
after the observation it answers, and it is lowered by the action layer at the step where it takes effect (as the live
service lowers an action at the control-step boundary where it takes effect); one action per seat in flight, a seat
observes every D steps while it has nothing in flight (the validity pilot's loop). D = 0 is core/local.py's loop (an
action takes effect at once, observed every `--every` steps).

Writes DIR/result.json: the configuration, scores, winner, the sport's final fields, the hooks' summary(), wall time.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

SRV = Path("/srv")


def load_hooks(path: str):
    spec = importlib.util.spec_from_file_location("screen_hooks", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec.loader.exec_module(mod)
    return mod


def _jd(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hooks", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--opp-variant", default=None, help="format duel: the other seat's variant")
    ap.add_argument("--format", default=None)
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--first", default=None, help="format duel: the first mover / server")
    ap.add_argument("--delay", type=int, default=None)
    ap.add_argument("--every", type=int, default=5, help="observation period (steps) of a seat with nothing in flight")
    ap.add_argument("--action-level", default=None)
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--opt", action="append", default=[], help="KEY=VALUE options for the hooks (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRV))
    opts = dict(o.split("=", 1) for o in a.opt)
    plugin = str(SRV / "sport" / "plugin.py")

    from core.episode import load_plugin
    from core import local
    from core import spec as spec_mod
    from core.sport import FINISHED, UNIT_OVER, MatchConfig, Refused, parse_action
    from core.outcome import decide

    sport = load_plugin(plugin)
    if str(SRV / "sport") not in sys.path:        # the hooks import the sport's own modules (its built-in players)
        sys.path.insert(1, str(SRV / "sport"))
    H = load_hooks(a.hooks)
    fmt = a.format or getattr(H, "FORMAT", "match")
    level = a.level
    delay = getattr(H, "DELAY", 0) if a.delay is None else a.delay
    alevel = a.action_level or getattr(H, "ACTION_LEVEL", "high")
    seats = ("A",) if fmt == "match" else ("A", "B")
    kw = dict(sport=sport.name, format=fmt, seats=seats, seed=a.seed, action_level=alevel)
    if level is not None:
        kw["level"] = level
    if a.first:
        kw["first"] = a.first
    cfg = MatchConfig(**kw)
    if hasattr(H, "prepare"):                     # process-wide settings of a variant (before the world is built)
        H.prepare(a.variant, opts)
    decl = spec_mod.load(plugin)
    m = sport.build(cfg)
    if hasattr(H, "patch_match"):                 # an opponent change of a variant (e.g. a planted weakness)
        H.patch_match(m, a.variant, opts)
    layer = sport.action_layer(alevel)
    views = local.Views(sport, cfg, m, decl, True, plugin)
    variants = {"A": a.variant}
    if fmt != "match":
        variants["B"] = a.opp_variant or a.variant
    players = {s: H.make_player(v, local.seat_spec(sport, cfg, s, plugin=plugin), s, a.seed, delay, opts)
               for s, v in variants.items()}
    plan = {s: sport.worker_init("plan", s, cfg) for s in seats} if getattr(layer, "worker", None) else {}
    pending: dict = {}                            # seat -> (k_eff, cmd)
    refused = {s: 0 for s in seats}
    rejected = {s: 0 for s in seats}
    n_act = {s: 0 for s in seats}
    t0 = time.time()

    def effect(seat, cmd):
        job = layer.snapshot(seat, cmd, m, m.k)
        prepared = None
        if job is not None:
            prepared = sport.worker_call(plan[seat], "plan", job) if plan else layer.prepare(job)
        low, info = layer.lower(seat, cmd, prepared, m)
        res = m.apply(seat, low) or {}
        if "rejected" in res:
            rejected[seat] += 1
        if hasattr(players[seat], "on_reply"):
            try:
                players[seat].on_reply(layer.reply(seat, cmd, info, m))
            except Exception:  # noqa: BLE001  (a reply the player cannot use changes nothing)
                pass

    while m.phase().state != FINISHED and m.k < a.max_steps:
        if m.phase().state == UNIT_OVER:
            pending.clear()
            m.resume()
        for seat in seats:
            if seat in pending and pending[seat][0] <= m.k:
                _, cmd = pending.pop(seat)
                effect(seat, cmd)
        for seat in seats:
            if seat in pending or m.k % (delay or a.every) != 0:
                continue
            wants = getattr(H, "wants_images", None)
            views.render = True if wants is None else bool(wants(players[seat], m, seat))
            v = views.view(seat, {"phase": "running", "world": "running", "step": m.k, "t_sim": m.k * m.dt,
                                  "done": False})
            if hasattr(H, "augment_view"):        # e.g. a truth-perception variant: the true state added (screening only)
                H.augment_view(v, m, seat, players[seat])
            body = players[seat].act(v)
            if body is None:
                continue
            try:
                cmd = parse_action(layer, seat, body, m, {})
            except Refused:
                refused[seat] += 1
                continue
            n_act[seat] += 1
            if delay:
                pending[seat] = (m.k + delay, cmd)
            else:
                effect(seat, cmd)
        m.step()

    finished = m.phase().state == FINISHED
    oc = decide(m, None, None, cfg.side_list(), cfg.side_of)
    ff = m.final_fields()
    res = {"sport": sport.name, "revision": sport.revision, "variant": a.variant, "opp_variant": variants.get("B"),
           "format": fmt, "level": level, "seed": a.seed, "first": a.first, "delay": delay, "action_level": alevel,
           "opts": opts, "finished": finished, "k": int(m.k), "wall_s": round(time.time() - t0, 1),
           "scores": m.scores(), "winner": oc.winner, "decided_by": oc.decided_by, "refused": refused,
           "rejected": rejected, "acts": n_act, "final_fields": ff}
    if hasattr(H, "summary"):
        res["summary"] = H.summary(res, players)
    (out / "result.json").write_text(json.dumps(res, default=_jd))
    print(json.dumps({k: res[k] for k in ("variant", "level", "seed", "scores", "winner", "k", "wall_s")}, default=_jd))


if __name__ == "__main__":
    main()
