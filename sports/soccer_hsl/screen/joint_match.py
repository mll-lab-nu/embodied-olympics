"""In-process matches at the joint level (Engineer track) for the feasibility evidence: a built-in joint-level player
(default builtin_players.JointReference) on seat A (format match: against the scripted level; format duel: on both
seats, the mirror match) with the timing of the live service at the official slowdown modelled in game steps:

  - the state (`game status`) every control step, the act batch taking effect DELAY steps after the state it answers
    (0 = the next boundary, the live service's rule for a program that answers within one control step);
  - the camera images every CAM_EVERY steps, each delivered LATENCY steps after the step it shows (the declared camera
    latency, sport.toml [observation] latency_steps).

    python3 screen/joint_match.py --format match --level 1 --seed 1 [--delay 1] [--half-s 600] [--json OUT]

Run in the simulator image with the sport directory as the working directory (PYTHONPATH=.:<repo>). Prints and writes
{"scores", "winner", "k", "falls", "penalties", ...}. No HTTP and no wall clock: the result is a function of the seed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
for p in (SPORT_DIR, os.path.dirname(os.path.dirname(SPORT_DIR))):
    if p not in sys.path:
        sys.path.insert(0, p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="match", choices=["match", "duel", "team"])
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default="A")
    ap.add_argument("--player", default="JointReference")
    ap.add_argument("--player-b", default=None)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--cam-every", type=int, default=5)
    ap.add_argument("--latency", type=int, default=5)
    ap.add_argument("--half-s", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=10 ** 7)
    ap.add_argument("--json", default=None)
    ap.add_argument("--trace", type=int, default=0, help="print the robots, the ball and the state every N steps")
    a = ap.parse_args(argv)
    if a.half_s:
        os.environ["SOCCER_HALF_S"] = str(a.half_s)
    from core import spec as spec_mod
    from core.local import Views, seat_spec
    from core.observe import filter_fields
    from core.channel import TeamChannel
    from core.sport import FINISHED, UNIT_OVER, MatchConfig, parse_action, Refused
    import builtin_players as bp
    import plugin as P

    sport = P.SPORT
    seats = tuple(P.FORMAT_SEATS[a.format])
    cfg = MatchConfig(sport="soccer_hsl", format=a.format, seats=seats, seed=a.seed, first=a.first,
                      level=a.level if a.format == "match" else None, action_level="low",
                      sides=P.FORMAT_SIDES.get(a.format))
    plugin_path = os.path.join(SPORT_DIR, "plugin.py")
    decl = spec_mod.load(plugin_path)
    m = sport.build(cfg)
    layer = sport.action_layer("low")
    channel = TeamChannel(cfg, decl.get("team_channel"))     # the team format: teammates only, the HSL limits
    views = Views(sport, cfg, m, decl, True, plugin_path, channel)
    names = {s: (a.player_b or a.player) if s[0] == "B" else a.player for s in seats}
    players = {s: getattr(bp, names[s])(seat_spec(sport, cfg, s, m=m, plugin=plugin_path), s, cfg.seed) for s in seats}
    pending_img = {s: [] for s in seats}          # (deliver_at_step, observation)
    queue = []                                    # (effect_step, seat, body)
    refused = {s: 0 for s in seats}
    t0 = time.time()

    def apply_due(k):
        for item in [q for q in queue if q[0] <= k]:
            queue.remove(item)
            s, body = item[1], item[2]
            for one in body.get("acts", [body]):
                try:
                    cmd = parse_action(layer, s, one, m, {})
                except Refused:
                    refused[s] += 1
                    continue
                low, _ = layer.lower(s, cmd, None, m)
                m.apply(s, low)

    while m.phase().state != FINISHED and m.k < a.max_steps:
        if m.phase().state == UNIT_OVER:
            queue.clear()
            for s in seats:
                pending_img[s].clear()
                if hasattr(players[s], "review"):
                    players[s].review({})
            m.resume()
            continue
        k = m.k
        apply_due(k)                             # acts due at this boundary
        for s in seats:
            core = {"phase": "running", "world": "running", "step": k, "t_sim": k * m.dt, "done": False}
            if k % a.cam_every == 0:
                v = views.view(s, core)
                # soccer-rc-16: the frame carries its step, and the player keeps its recent states (remember), so the
                # camera reference projects a frame with the state of the step it was taken (as over HTTP); up to
                # soccer-rc-15 with the state at delivery, `latency` steps later (a moving head: metres off)
                pending_img[s].append((k + a.latency, dict(v["observation"], frames=[{"step": k}])))
            obs = {}
            while pending_img[s] and pending_img[s][0][0] <= k:
                obs = pending_img[s].pop(0)[1]
            state, _ = filter_fields(m.observe(s), views.allowed)
            if channel.enabled:
                state["team_messages"], state["team_seq"] = channel.messages(s, m.k, m.dt or 1.0)
            view = {"state": {"seat": s, **core, **state}, "observation": obs}
            if hasattr(players[s], "remember"):
                if getattr(players[s], "hist", None) is None:
                    from collections import OrderedDict
                    players[s].hist = OrderedDict()
                players[s].remember(players[s].localize(view["state"]))
            body = players[s].act(view)
            if body is not None:
                queue.append((k + a.delay, s, body))
            say = getattr(players[s], "message", None)
            text = say(view) if (say is not None and channel.enabled) else None
            if text:
                channel.say(s, text, m.k, m.dt or 1.0)
        if a.delay == 0:                          # the next boundary: this step
            apply_due(k)
        m.step()
        if a.trace and m.k % a.trace == 0:
            w = m.w
            pos = {r: [round(float(v), 2) for v in w.rob[r].xy(w.d)] + [int(w.fallen[r] is not None)] for r in w.rob}
            print(f"k {m.k} {w.state} ball {[round(float(v), 2) for v in w.ball_xy()]} {pos} {dict(w.score)}",
                  flush=True)
        if m.k % 3000 == 0:
            print(f"k {m.k} score {m.w.score} {time.time() - t0:.0f}s", flush=True)
    w = m.w
    st = w.stats
    out = {"format": a.format, "level": a.level, "seed": a.seed, "first": a.first, "delay": a.delay,
           "scores": dict(w.score), "winner": w.winner, "end": w.end_reason, "k": m.k,
           "pso": w.pso_score() if w.pso else None, "refused": refused, "wall_s": round(time.time() - t0, 1),
           "falls": {t: sum(int(v.get("falls", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "penalties": {t: sum(int(v.get("penalties", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "touches": {t: sum(int(v.get("touches", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "offenses": {r: list(v.get("offenses", [])) for r, v in st.items()},
           "kicks_A": dict(getattr(players.get("A"), "stats", {}) or {})}
    print(json.dumps(out), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f)
    return out


if __name__ == "__main__":
    main()
