"""One in-process match for the model-free screening checks (docs/construction_zh.md step 4): a player VARIANT that
the sport's screening hooks build (sports/<sport>/screen/hooks.py), against the sport's scripted opponent (format
match) or another variant (format duel), optionally with a simulated program latency.

Runs inside the sport's image with the assembled simulator directory (tools/sportlib.assemble_sim) at /srv and the
hooks at /screen (tools/screen/batch.py starts it):

    python3 /tools/play.py --hooks /screen/hooks.py --variant V [--opp-variant W] --level L --seed S \
        [--program-latency P | --program-latency-dist FILE] --out DIR

The loop is core/local.py's real-time loop. In the live match an act takes effect at e = r + L (core 0.5.0: r the
control step at which the service admits it, L the action layer's planning budget); a program's own compute and
transport time is the program's business, so the world does not wait for it. In-process play has no such time: by
default (program latency off, P = 0) a seat observes every `--every` steps and its act takes effect at once, as in
core/local.py. A SIMULATED PROGRAM LATENCY (a tool option, not a match rule) stands for that time: with P > 0 a seat
observes when it has nothing in flight and its program is free; the act answering the observation at step k takes
effect at k + P, where the action layer lowers it (as the live service lowers an act at the boundary where it takes
effect), and the seat's next observation is at k + P whether or not it acted. P is fixed (`--program-latency P`) or
sampled per decision from a measured distribution (`--program-latency-dist FILE`: a JSON list of step counts, sampled
uniformly, or {"steps": [...], "weights": [...]} / {"values": [...]}; the sampler is seeded from --seed, so a run is
reproducible). Without either option the hooks' own `DELAY` (the sport's screening choice, default 0) is the program
latency, or `--sport-delay` (the shared [reference] hook's `delay=`, reference_hook.py) in its place; `--delay` is a
deprecated alias of `--program-latency`. No sport.toml declaration is read (the declared reaction delay D, sport.toml
[timing] reaction_delay_steps, was removed in core 0.5.0). As in core/local.py and core/realtime.py, an action layer's
per-step `tick` (a high level's controller, the skill in the loop) runs before every control step; a platform side's
commands take effect at their receipt + L (core 0.5.0 parity); a format's seats come from sport.toml
[formats.<format>] seats (default: one seat for `match`, two otherwise).

Writes DIR/result.json: the configuration, the program latency ("program_latency": mode off | fixed | dist, steps,
dist summary, source; "delay" / "delay_source" keep the fixed value or the distribution's median for older readers),
scores, winner, the sport's final fields, the hooks' summary(), wall time.
--episode also writes DIR/episode.jsonl (core 0.2.25): the replay rows (cmd, resume, end) and the diagnostic rows
(observe, act_received, effect, act_dropped, event; core/diaglog.py) of the live service, for the post-match diagnosis
(python -m core.diagnose PLUGIN DIR). The header records the screening variant ("screen", with its program latency);
a variant that changes the world (hooks prepare / patch_match: "world_patched": true) replays exactly only with the
same change (core.diagnose.load(..., build=...)).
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


def load_dist(path) -> tuple[list[int], list[float] | None]:
    """A measured program-latency distribution (JSON): a list of step counts (sampled uniformly), or {"steps": [...],
    "weights": [...]} / {"values": [...]} (weights optional). Steps are integers >= 0."""
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict):
        steps = raw.get("steps", raw.get("values"))
        weights = raw.get("weights")
    else:
        steps, weights = raw, None
    if not isinstance(steps, list) or not steps:
        raise SystemExit(f"--program-latency-dist {path}: a non-empty list of step counts (or {{\"steps\": [...]}})")
    out = []
    for v in steps:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or int(v) != v:
            raise SystemExit(f"--program-latency-dist {path}: step counts are integers >= 0, not {v!r}")
        out.append(int(v))
    if weights is not None:
        if (not isinstance(weights, list) or len(weights) != len(out)
                or any(isinstance(w, bool) or not isinstance(w, (int, float)) or w < 0 for w in weights)
                or not sum(weights) > 0):
            raise SystemExit(f"--program-latency-dist {path}: weights are numbers >= 0, one per step, not all 0")
        weights = [float(w) for w in weights]
    return out, weights


def quantiles(steps, weights=None) -> dict:
    """The median, p90 (nearest rank) and max of a program-latency distribution; with weights, of the weighted one
    (a list of distinct step counts with their counts: the median is the weighted median, not the middle value)."""
    w = [1.0] * len(steps) if weights is None else [float(v) for v in weights]
    pairs = sorted((int(s), v) for s, v in zip(steps, w) if v > 0)
    tot = sum(v for _, v in pairs)

    def rank(q):
        cum = 0.0
        for s, v in pairs:
            cum += v
            if cum >= q * tot - 1e-9:
                return s
        return pairs[-1][0]
    if weights is None:
        x = sorted(int(s) for s in steps)
        return {"median": float(np.median(x)), "p90": x[int(np.ceil(0.9 * len(x))) - 1], "max": x[-1]}
    lo, hi = rank(0.5), None
    cum = 0.0                                      # the weighted median: the mean of the two middle ranks when the
    for s, v in pairs:                             # cumulative weight hits exactly one half
        cum += v
        if cum > 0.5 * tot + 1e-9:
            hi = s
            break
    med = float(lo) if hi is None or abs(sum(v for s, v in pairs if s <= lo) - 0.5 * tot) > 1e-9 else (lo + hi) / 2
    return {"median": med, "p90": rank(0.9), "max": pairs[-1][0]}


def program_latency(fixed, dist, hooks_delay, sport_delay) -> dict:
    """The simulated program latency of a screening match (a tool option, off by default) and where it came from:
    --program-latency (or the deprecated --delay) / --program-latency-dist (an experiment), else --sport-delay (the
    [reference] hook's delay=), else the hooks' DELAY, else off. {"mode": off | fixed | dist, "steps" (fixed),
    "dist": {"file", "n", "median", "p90", "max"} and "_steps" / "_weights" (dist), "source"}."""
    if fixed is not None and dist is not None:
        raise SystemExit("give --program-latency or --program-latency-dist, not both")
    if dist is not None:
        steps, weights = load_dist(dist)
        return {"mode": "dist", "source": "--program-latency-dist", "_steps": steps, "_weights": weights,
                "dist": {"file": Path(dist).name, "n": len(steps), **quantiles(steps, weights),
                         "weighted": weights is not None}}
    for v, src in ((fixed, "--program-latency"), (sport_delay, "--sport-delay"), (hooks_delay, "hooks DELAY")):
        if v is not None:
            v = int(v)
            if v < 0:
                raise SystemExit(f"{src}: a program latency is >= 0 control steps, not {v}")
            return {"mode": "fixed" if v else "off", "steps": v, "source": src}
    return {"mode": "off", "steps": 0, "source": "default"}


def latency_sampler(pl: dict, seed: int):
    """() -> the program latency of the next decision in control steps (a distribution: sampled with a Generator
    seeded from the match seed, so a run is reproducible)."""
    if pl["mode"] != "dist":
        steps = int(pl.get("steps") or 0)
        return lambda: steps
    rng = np.random.default_rng([int(seed), 0x5C1EE7])
    steps = np.asarray(pl["_steps"], dtype=int)
    w = pl.get("_weights")
    p = None if w is None else np.asarray(w, dtype=float) / float(np.sum(w))
    return lambda: int(rng.choice(steps, p=p))


def nominal_steps(pl: dict) -> int:
    """The single number a hooks' make_player gets as `delay`: the fixed P, or the distribution's median rounded."""
    return int(round(pl["dist"]["median"])) if pl["mode"] == "dist" else int(pl.get("steps") or 0)


def public(pl: dict) -> dict:
    """The record of the program latency (result.json, the episode header): without the sampler's internals."""
    return {k: v for k, v in pl.items() if not k.startswith("_")}


def platform_latency(fixed, dist, mode: str, seed: int):
    """A simulated program latency for the in-world platform side (an experiment, off by default; Chi 10-29 open item:
    a side inside the world, core/parity.PlatformLink, decides and acts in the same step, a seat's program does
    not). Installs it on core.parity.PlatformLink.submit in this process and returns its record (None when off):
    busy (default): the side's program is busy for P steps after a decision, decisions meanwhile are dropped (as a seat
    observes only when free); pipe: every decision is delayed by P, in order. A decision at k takes effect at k + L + P.
    P is fixed or sampled per decision from a measured distribution (seeded from the match seed and the side)."""
    if fixed is None and dist is None:
        return None
    if fixed is not None and dist is not None:
        raise SystemExit("give --platform-latency or --platform-latency-dist, not both")
    if mode not in ("busy", "pipe"):
        raise SystemExit(f"--platform-latency-mode busy or pipe, not {mode!r}")
    import zlib
    from core import parity
    if dist is not None:
        steps, weights = load_dist(dist)
        rec = {"mode": mode, "source": "--platform-latency-dist",
               "dist": {"file": Path(dist).name, "n": len(steps), **quantiles(steps, weights)}}
    else:
        if int(fixed) < 0:
            raise SystemExit("--platform-latency: >= 0 control steps")
        steps, weights = [int(fixed)], None
        rec = {"mode": mode, "source": "--platform-latency", "steps": int(fixed)}
    p = None if weights is None else np.asarray(weights, float) / float(np.sum(weights))
    rec["sides"] = {}

    def submit(self, k, cmds, info=None):
        st = self.__dict__.get("_screen_lat")
        if st is None:
            st = self._screen_lat = {"free": None, "last": None, "rng": np.random.default_rng(
                [int(seed), zlib.crc32(str(self.side).encode()), 0x0FF1A7])}
            rec["sides"][str(self.side)] = {"decisions": 0, "accepted": 0, "latency": {}}
        r = rec["sides"][str(self.side)]
        r["decisions"] += 1
        k = int(k)
        if mode == "busy" and st["free"] is not None and k < st["free"]:
            return                                  # its program is still busy: this decision never happens
        lat = int(st["rng"].choice(steps, p=p)) if len(steps) > 1 else int(steps[0])
        st["free"] = k + max(1, lat)
        r["accepted"] += 1
        r["latency"][str(lat)] = r["latency"].get(str(lat), 0) + 1
        self.stats.decision(k, dict(self.last) if info is None else info)
        eff = k + self.lead + lat if st["last"] is None else max(k + self.lead + lat, st["last"])
        st["last"] = eff
        for c in cmds or ():
            self.seq += 1
            self.pending.append([eff, self.seq, c, k])
        self.pending.sort(key=lambda x: (x[0], x[1]))

    parity.PlatformLink.submit = submit
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hooks", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--opp-variant", default=None, help="format duel: the other seat's variant")
    ap.add_argument("--format", default=None)
    ap.add_argument("--level", type=int, default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--first", default=None, help="format duel: the first mover / server")
    ap.add_argument("--program-latency", type=int, default=None,
                    help="simulated program latency in control steps (a tool option; default: the hooks' DELAY, else "
                         "off): an act takes effect this many steps after the observation it answers")
    ap.add_argument("--program-latency-dist", default=None,
                    help="a JSON file of measured program latencies (steps) to sample per decision (seeded by --seed)")
    ap.add_argument("--delay", type=int, default=None, help="deprecated alias of --program-latency")
    ap.add_argument("--sport-delay", type=int, default=None,
                    help="the hooks' default program latency from its caller (the [reference] hook's delay=)")
    ap.add_argument("--platform-latency", type=int, default=None,
                    help="experiment: a simulated program latency (steps) for the in-world platform side (PlatformLink)")
    ap.add_argument("--platform-latency-dist", default=None,
                    help="experiment: the platform side's program latency sampled from a measured distribution (JSON)")
    ap.add_argument("--platform-latency-mode", default="busy", help="busy (default) or pipe (platform_latency())")
    ap.add_argument("--every", type=int, default=5,
                    help="observation period (steps) without a program latency (core/local.py's loop)")
    ap.add_argument("--action-level", default=None)
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--opt", action="append", default=[], help="KEY=VALUE options for the hooks (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episode", action="store_true", help="also write DIR/episode.jsonl (replay + diagnostic rows)")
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
    decl = spec_mod.load(plugin)
    if a.delay is not None and a.program_latency is not None and a.delay != a.program_latency:
        raise SystemExit("--delay is an alias of --program-latency: give one of them")
    pl = program_latency(a.program_latency if a.program_latency is not None else a.delay, a.program_latency_dist,
                         getattr(H, "DELAY", None), a.sport_delay)
    sample = latency_sampler(pl, a.seed)
    delay = nominal_steps(pl)                     # what the hooks' make_player gets (and result.json's legacy "delay")
    alevel = a.action_level or getattr(H, "ACTION_LEVEL", "high")
    fdecl = (decl.get("formats") or {}).get(fmt) or {}
    seats = tuple(fdecl["seats"]) if fdecl.get("seats") else (("A",) if fmt == "match" else ("A", "B"))
    kw = dict(sport=sport.name, format=fmt, seats=seats, seed=a.seed, action_level=alevel)
    if level is not None:
        kw["level"] = level
    if a.first:
        kw["first"] = a.first
    cfg = MatchConfig(**kw)
    from core import parity as parity_mod        # core 0.4.7: a platform side plays under the seat's timing
    cfg = parity_mod.with_timing(cfg, decl, None, sport.protocol or "realtime")
    plat_lead, plat_hold, plat_n = parity_mod.seat_timing(cfg, decl).lead(), [], [0]
    if hasattr(H, "prepare"):                     # process-wide settings of a variant (before the world is built)
        H.prepare(a.variant, opts)
    plat_lat = platform_latency(a.platform_latency, a.platform_latency_dist, a.platform_latency_mode, a.seed)
    m = sport.build(cfg)
    if hasattr(H, "patch_match"):                 # an opponent change of a variant (e.g. a planted weakness)
        H.patch_match(m, a.variant, opts)
    layer = sport.action_layer(alevel)
    views = local.Views(sport, cfg, m, decl, True, plugin)
    from core.diaglog import jsonable, safe
    log = lambda ev, **row: None                  # noqa: E731
    if a.episode:
        from core import VERSION
        from core.episode import Episode
        (out / "episode.jsonl").unlink(missing_ok=True)
        ep = Episode(out / "episode.jsonl")
        ep.write("header", cfg=cfg.to_json(), sport=sport.name, revision=sport.revision, protocol=sport.protocol,
                 source_sha=None, versions={"core": VERSION, "sport": sport.revision}, local=True,
                 timing={"effect_delay_steps": 0},
                 screen={"variant": a.variant, "opp_variant": a.opp_variant, "opts": opts,
                         "program_latency": public(pl), "every": a.every,
                         "world_patched": hasattr(H, "prepare") or hasattr(H, "patch_match")})
        log = ep.write
        views.log = safe(ep.write)
    dlog = safe(log)
    variants = {s: (a.variant if s == "A" else a.opp_variant or a.variant) for s in seats}   # every seat (4-car race)
    players = {s: H.make_player(v, local.seat_spec(sport, cfg, s, plugin=plugin), s, a.seed, delay, opts)
               for s, v in variants.items()}
    plan = {s: sport.worker_init("plan", s, cfg) for s in seats} if getattr(layer, "worker", None) else {}
    pending: dict = {}                            # seat -> (k_eff, cmd, act_id)
    free_at = {s: 0 for s in seats}               # P > 0: the step at which the seat's program is free to observe
    refused = {s: 0 for s in seats}
    rejected = {s: 0 for s in seats}
    n_act = {s: 0 for s in seats}
    t0 = time.time()

    def effect(seat, cmd, act_id=None):
        job = layer.snapshot(seat, cmd, m, m.k)
        prepared = None
        if job is not None:
            prepared = sport.worker_call(plan[seat], "plan", job) if plan else layer.prepare(job)
        low, info = layer.lower(seat, cmd, prepared, m)
        log("cmd", k=m.k, seat=seat, cmd=low)
        res = m.apply(seat, low) or {}
        if "rejected" in res:
            rejected[seat] += 1
        dlog("effect", seat=seat, act_id=act_id, k=m.k, **({"rejected": True} if "rejected" in res else {}))
        if hasattr(players[seat], "on_reply"):
            try:
                players[seat].on_reply(layer.reply(seat, cmd, info, m))
            except Exception:  # noqa: BLE001  (a reply the player cannot use changes nothing)
                pass

    while m.phase().state != FINISHED and m.k < a.max_steps:
        if m.phase().state == UNIT_OVER:
            for seat, x in pending.items():
                dlog("act_dropped", seat=seat, act_id=x[2], k=m.k, why="unit_over")
            pending.clear()
            log("resume", k=m.k)
            m.resume()
        tick = getattr(layer, "tick", None)       # a layer's per-step command (core/realtime.py apply_pending, as
        if tick is not None:                      # core/local.py: e.g. a high level's controller, the skill in the loop)
            for seat in seats:
                low = tick(seat, m)
                if low is not None:
                    log("cmd", k=m.k, seat=seat, cmd=low)
                    if "rejected" in (m.apply(seat, low) or {}):
                        rejected[seat] += 1
        plat = getattr(m, "platform_commands", None)   # core 0.4.1: the platform side's commands due now (an in-world
        for side, low in (plat(m.k, wait=True) or ()) if plat is not None else ():   # opponent's planned strokes),
            low, decided, _info = parity_mod.split(low)   # held until its receipt + L (core 0.5.0), as the Host does
            plat_n[0] += 1
            plat_hold.append((m.k if decided is None else m.k + plat_lead, plat_n[0], side, low))
        due = sorted((x for x in plat_hold if x[0] <= m.k), key=lambda x: (x[0], x[1]))
        plat_hold[:] = [x for x in plat_hold if x[0] > m.k]
        for _e, _n, side, low in due:
            log("cmd", k=m.k, seat=side, cmd=low)      # applied and recorded after the tick, as the Host does
            m.apply(side, low)                         # (core/acts.py apply_due)
        for seat in seats:
            if seat in pending and pending[seat][0] <= m.k:
                _, cmd, act_id = pending.pop(seat)
                effect(seat, cmd, act_id)
        for seat in seats:
            if seat in pending:
                continue
            if pl["mode"] == "off":
                if m.k % a.every != 0:            # core/local.py's loop
                    continue
            elif m.k < free_at[seat]:             # its program is still busy with the last observation
                continue
            lat = sample() if pl["mode"] != "off" else 0
            free_at[seat] = m.k + lat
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
            act_id = views.acts.new(seat)
            dlog("act_received", seat=seat, k=m.k, act_id=act_id, obs_id_last=views.acts.last_obs.get(seat),
                 seen=m.k, entity=(cmd.get("entity") if isinstance(cmd, dict) else None), decision=cmd)
            if lat:
                pending[seat] = (m.k + lat, cmd, act_id)
            else:
                effect(seat, cmd, act_id)
        events = m.step()
        if events and a.episode:
            dlog("event", k=m.k, events=jsonable(events))
    for seat, x in pending.items():
        dlog("act_dropped", seat=seat, act_id=x[2], k=m.k, why="match_over")

    finished = m.phase().state == FINISHED
    log("end", k=m.k, reason="match_over" if finished else "unfinished")
    oc = decide(m, None, None, cfg.side_list(), cfg.side_of)
    ff = m.final_fields()
    res = {"sport": sport.name, "revision": sport.revision, "variant": a.variant, "opp_variant": variants.get("B"),
           "format": fmt, "level": level, "seed": a.seed, "first": a.first,
           "program_latency": public(pl), "delay": delay, "delay_source": pl["source"], "action_level": alevel,
           "platform_latency": plat_lat, "opts": opts, "finished": finished, "k": int(m.k), "wall_s": round(time.time() - t0, 1),
           "scores": m.scores(), "winner": oc.winner, "decided_by": oc.decided_by, "refused": refused,
           "rejected": rejected, "acts": n_act, "final_fields": ff}
    if hasattr(H, "summary"):
        res["summary"] = H.summary(res, players)
    (out / "result.json").write_text(json.dumps(res, default=_jd))
    print(json.dumps({k: res[k] for k in ("variant", "level", "seed", "scores", "winner", "k", "wall_s")}, default=_jd))


if __name__ == "__main__":
    main()
