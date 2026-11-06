"""tools/check stage 5 (docs/screening/README.md "Reference check") of flag football: the Engineer reference (the release
track's oracle, builtin_players.JointReference) against the scripted levels, with the x1 seat loop's timing.

The shared hook (tools/screen/play.py) gives a seat one act per observation; the Engineer reference needs a row for every
robot every control step (five robots: a traj per robot in turn would leave each robot four steps on old rows). So this
file plays its own loop, the x1 program's (builtin_players.JointMixin.play) in process:

  every control step   the newest state (the joint-level observation), one joints act per robot (batch()), taking
                       effect at the boundary of that step (LAG 0: the x1 duel FREF1, 11-03, measured the effect step
                       equal to the answered state's step for 99.6 % of the batches) or LAG steps later (rows planned
                       from the robot simulator's prediction)
  every 0.1 s          the decisions (the playbook on the robot's own perception): the camera variant on the head-camera
                       images of that step, the truth variant on the true state (hooks.augment_view)

  match(format, level, seed, perception) -> {"won", "scores", "report", "perception"}   (sport.toml [reference])

`match_high` is the shared hook on the Athlete variants (the skill layer: reference / truth), kept for the optional
Athlete track.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRV = "/srv"
LAG = int(os.environ.get("FF_REF_LAG", "0"))   # control steps from the state a batch answers to its effect: 0, as the
                                               # FREF1 x1 duel measured (99.6 % of the batches; 1 = a slower program)
DECIDE_EVERY = 5                       # control steps between decisions (0.1 s; the x1 perception thread's cadence)

try:                                   # the shared hook (tools/check stage 5 puts it next to its runner)
    from reference_hook import hook as _hook
    match_high = _hook("hooks.py", camera="reference", truth="truth")
except ImportError:                    # a loop of this file alone (e.g. a batch with only the sport's directory)
    match_high = None


def _setup(srv):
    for p in (srv, os.path.join(srv, "sport"), HERE):
        if p not in sys.path:
            sys.path.insert(0, p)


def play_joint(variant: str, fmt: str = "match", level=None, seed: int = 1, *, srv: str = SRV, max_steps: int = 10 ** 7,
               opp_variant: str | None = None, log=None, lag: int = LAG) -> dict:
    """One in-process match of a joint-level variant of hooks.py (seat A; in a duel seat B plays opp_variant) with the
    x1 loop's timing. Returns play.py's result fields (scores, winner, final_fields, summary) and the loop's counters."""
    _setup(srv)
    import importlib.util
    from core.episode import load_plugin
    from core import local
    from core import parity as parity_mod
    from core import spec as spec_mod
    from core.outcome import decide
    from core.sport import FINISHED, UNIT_OVER, MatchConfig, Refused, parse_action

    plugin = os.path.join(srv, "sport", "plugin.py")
    sport = load_plugin(plugin)
    spec_ = importlib.util.spec_from_file_location("ff_screen_hooks", os.path.join(HERE, "hooks.py"))
    H = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(H)
    decl = spec_mod.load(plugin)
    seats = ("A",) if fmt == "match" else ("A", "B")
    kw = dict(sport=sport.name, format=fmt, seats=seats, seed=int(seed), action_level="low")
    if level is not None and fmt == "match":
        kw["level"] = int(level)
    cfg = parity_mod.with_timing(MatchConfig(**kw), decl, None, sport.protocol or "realtime")
    m = sport.build(cfg)
    layer = sport.action_layer("low")
    views = local.Views(sport, cfg, m, decl, True, plugin)
    variants = {"A": variant, "B": opp_variant or variant}
    players = {s: H.make_player(variants[s], local.seat_spec(sport, cfg, s, plugin=plugin), s, int(seed), 0, {})
               for s in seats}
    for p in players.values():
        p.START = lag
    cams = {s: bool(H.wants_images(players[s], m, s)) for s in seats}
    pending = {s: [] for s in seats}
    refused = {s: 0 for s in seats}
    n_act = {s: 0 for s in seats}
    renders = 0
    passes = []                                           # diagnostics: seat A's passes
    last_air = [None]
    t0 = time.time()

    def apply(seat, body):
        try:
            cmd = parse_action(layer, seat, body, m, {})
        except Refused:
            refused[seat] += 1
            return
        job = layer.snapshot(seat, cmd, m, m.k)
        prepared = layer.prepare(job) if job is not None else None
        low, _info = layer.lower(seat, cmd, prepared, m)
        m.apply(seat, low)
        n_act[seat] += 1

    while m.phase().state != FINISHED and m.k < max_steps:
        if m.phase().state == UNIT_OVER:
            pending = {s: [] for s in seats}
            m.resume()
        n_ev = len(m.w.events)
        for s in seats:                                   # the batches answering the last step's state act now
            for body in pending[s]:
                apply(s, body)
            pending[s] = []
        k = m.k
        n_ev0 = len(m.w.events)
        for s in seats:
            pl = players[s]
            extra = {"phase": "running", "world": "running", "step": k, "t_sim": k * m.dt, "done": False}
            decide_now = k % DECIDE_EVERY == 0
            views.render = bool(decide_now and cams[s])
            v = views.view(s, extra)
            if views.render:
                renders += 1
            if hasattr(H, "augment_view"):
                H.augment_view(v, m, s, pl)
            if decide_now:
                pl.update_cmds(v)
            pending[s] = pl.batch(v["state"])
            if lag == 0:                                  # the batch takes effect at this boundary (x1 as measured)
                for body in pending[s]:
                    apply(s, body)
                pending[s] = []
        if lag == 0:
            n_ev = n_ev0
        m.step()
        for e in m.w.events[n_ev:]:                       # the passes of seat A's team: aim, launch, outcome
            if e["ev"] == "pass" and e.get("team") == "A":
                n = e["robot"][1:]
                c = (players["A"].cmd.get(n) or {})
                bv = m.w.ball_v()
                passes.append(dict(k=m.k, by=e["robot"], aim=c.get("to"), xy=[round(float(x), 2) for x in m.w.rob[e["robot"]].xy(m.w.d)],
                                   v=[round(float(x), 2) for x in bv], speed=e.get("speed")))
            elif e["ev"] in ("catch", "incomplete", "interception") and passes and "out" not in passes[-1]:
                at = last_air[0] if last_air[0] is not None else m.w.ball_pos()
                near = sorted((round(float(np.hypot(*(np.asarray(m.w.rob[o].xy(m.w.d))[:2] - np.asarray(at)[:2]))), 2), o)
                              for o in m.w.rob if o[0] == "A")[:2]
                passes[-1].update(out=e["ev"], at=[round(float(x), 2) for x in at], robot=e.get("robot"), near=near)
        if getattr(m.w, "ball_state", None) == "air":                     # the ball's last position in flight
            last_air[0] = m.w.ball_pos().tolist()
        elif last_air[0] is not None and not any(e["ev"] == "pass" for e in m.w.events[n_ev:]):
            last_air[0] = None
        if log is not None and m.k % 3000 == 0:
            log(f"k {m.k} score {m.w.score} wall {time.time() - t0:.0f} s")
    finished = m.phase().state == FINISHED
    oc = decide(m, None, None, cfg.side_list(), cfg.side_of)
    res = {"sport": sport.name, "revision": sport.revision, "variant": variant, "opp_variant": variants.get("B"),
           "format": fmt, "level": level, "seed": int(seed), "action_level": "low", "loop": "x1 (rows act at s + 1)",
           "finished": finished, "k": int(m.k), "wall_s": round(time.time() - t0, 1), "scores": m.scores(),
           "winner": oc.winner, "decided_by": oc.decided_by, "refused": refused, "acts": n_act, "renders": renders,
           "final_fields": m.final_fields(), "passes_A": passes}
    res["summary"] = H.summary(res, players)
    return res


def read(res: dict) -> dict:
    sm = res.get("summary") or {}
    return {"won": bool(sm.get("won")), "scores": [float(x) for x in sm.get("scores") or []],
            "report": dict(sm.get("report") or {})}


def match(format: str = "match", level=None, seed: int = 1, perception: str = "truth") -> dict:
    """[reference] match: the Engineer reference (camera: joint_reference; truth: joint_truth) with the x1 timing."""
    if perception not in ("truth", "camera"):
        raise ValueError(f"perception must be truth or camera, not {perception!r}")
    variant = "joint_truth" if perception == "truth" else "joint_reference"
    res = play_joint(variant, format, level, seed)
    if not res.get("finished"):
        raise RuntimeError(f"the match did not finish ({res.get('k')} control steps)")
    out = read(res)
    out["perception"] = perception
    return out


if __name__ == "__main__":             # python3 reference.py VARIANT FORMAT LEVEL SEED OUT.json [OPP_VARIANT]
    a = sys.argv[1:]
    r = play_joint(a[0], a[1], None if a[2] in ("-", "0") else int(a[2]), int(a[3]),
                   opp_variant=a[5] if len(a) > 5 else None, log=lambda s: print(s, flush=True))
    with open(a[4], "w") as fh:
        json.dump(r, fh, default=str)
    print(json.dumps({k: r[k] for k in ("variant", "level", "seed", "scores", "winner", "k", "wall_s")}, default=str))
