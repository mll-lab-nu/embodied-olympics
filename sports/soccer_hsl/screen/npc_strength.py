"""The practice NPC's strength check (sport.toml [devworld.npc] strength): in-process matches of the black-box practice
NPC (npc/team.py) against the official scripted levels and the camera reference players, with the act timing of the
practice service (a high-level seat observes every 5 control steps and sends one act; a joint-level seat reads its
state every step and its camera images every 5 steps, delivered 5 steps late; D = 0).

    python3 screen/npc_strength.py --vs L1 --seed 1 [--half-s 180]       NPC (team A, high level) vs the scripted L1
    python3 screen/npc_strength.py --vs L3 --player reference --seed 1    the camera Reference (A) vs the scripted L3
    python3 screen/npc_strength.py --vs reference --seed 1                 the camera Reference (A) vs the NPC (B)
    python3 screen/npc_strength.py --vs joint_reference --seed 1           JointReference (A, joint level) vs the NPC
                                                                           (B, high level): the Engineer practice world
Run in the simulator image from the sport directory (PYTHONPATH=.:<repo>). Prints one JSON line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
for p in (SPORT_DIR, os.path.dirname(os.path.dirname(SPORT_DIR)), os.path.join(SPORT_DIR, "npc")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--vs", default="L1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default="A")
    ap.add_argument("--half-s", type=float, default=None)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--latency", type=int, default=5)
    ap.add_argument("--player", default="npc", choices=("npc", "reference"),
                    help="--vs Ln: the team A player (npc, or the camera Reference: the level's strength vs a seat)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if a.half_s:
        os.environ["SOCCER_HALF_S"] = str(a.half_s)
    from core import spec as spec_mod
    from core.local import Views, seat_spec
    from core.observe import filter_fields
    from core.sport import FINISHED, UNIT_OVER, MatchConfig, Refused, parse_action
    import builtin_players as bp
    import plugin as P
    import team as npc_team

    sport = P.SPORT
    plugin_path = os.path.join(SPORT_DIR, "plugin.py")
    if a.vs.startswith("L"):
        cfg = MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=a.seed, first=a.first,
                          level=int(a.vs[1:]), action_level="high")
        levels = {"A": "high"}
    else:
        low = a.vs == "joint_reference"
        cfg = MatchConfig(sport="soccer_hsl", format="duel", seats=("A", "B"), seed=a.seed, first=a.first,
                          action_level="low" if low else "high",
                          params={"practice": {"opponent": "npc", "seat": "A", "levels": {"B": "high"}}} if low else {})
        levels = {"A": "low" if low else "high", "B": "high"}
    decl = spec_mod.load(plugin_path)
    m = sport.build(cfg)
    import soccer as S_
    if S_.SCRIPTED_GAIT == "nat" and a.player == "npc":   # the NPC's gait as in practice (plugin: head "camera")
        m.w.use_nat_gait("A" if a.vs.startswith("L") else "B", "camera")
    views = Views(sport, cfg, m, decl, True, plugin_path, None)
    layers = {s: sport.action_layer(lv) for s, lv in levels.items()}

    def spec_for(s):
        import dataclasses
        return seat_spec(sport, dataclasses.replace(cfg, action_level=levels[s]), s, m=m, plugin=plugin_path)

    players = {}
    if a.vs.startswith("L") and a.player == "reference":
        players["A"] = bp.Reference(spec_for("A"), "A", a.seed)
    elif a.vs.startswith("L"):
        players["A"] = npc_team.Practice(spec_for("A"), "A", a.seed)
    else:
        players["A"] = (bp.JointReference if a.vs == "joint_reference" else bp.Reference)(spec_for("A"), "A", a.seed)
        players["B"] = npc_team.Practice(spec_for("B"), "B", a.seed)
    pending = {s: [] for s in players}
    refused = {s: 0 for s in players}
    t0 = time.time()

    def apply(s, body):
        for one in body.get("acts", [body]):
            try:
                cmd = parse_action(layers[s], s, one, m, {})
            except Refused:
                refused[s] += 1
                continue
            low, _ = layers[s].lower(s, cmd, None, m)
            m.apply(s, low)

    ball_err = []
    while m.phase().state != FINISHED:
        if m.phase().state == UNIT_OVER:
            for s in players:
                pending[s].clear()
            m.resume()
            continue
        k = m.k
        for s, pl in players.items():
            core = {"phase": "running", "world": "running", "step": k, "t_sim": k * m.dt, "done": False}
            if levels[s] == "low":
                if k % a.every == 0:
                    pending[s].append((k + a.latency, views.view(s, core)["observation"]))
                obs = {}
                while pending[s] and pending[s][0][0] <= k:
                    obs = pending[s].pop(0)[1]
                state, _ = filter_fields(m.observe(s), views.allowed)
                body = pl.act({"state": {"seat": s, **core, **state}, "observation": obs})
            elif k % a.every == 0:
                body = pl.act(views.view(s, core))
                if isinstance(pl, npc_team.Practice) and pl.ball is not None and abs(pl.ball[1] - k * m.dt) < 1e-6:
                    import soccer as S_                      # the NPC's fresh ball estimate against the truth
                    tb = S_.to_team(s[0], m.w.ball_xy())
                    ball_err.append(float(np.hypot(*(np.asarray(pl.ball[0]) - tb))))
            else:
                body = None
            if body is not None:
                apply(s, body)
        m.step()
    w = m.w
    st = w.stats
    out = {"vs": a.vs, "seed": a.seed, "first": a.first, "half_s": float(os.environ.get("SOCCER_HALF_S", 600)),
           "scores": dict(w.score), "winner": w.winner, "end": w.end_reason, "k": m.k,
           "npc_team": None if a.player == "reference" else "A" if a.vs.startswith("L") else "B", "player": a.player, "refused": refused, "wall_s": round(time.time() - t0, 1),
           "falls": {t: sum(int(v.get("falls", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "penalties": {t: sum(int(v.get("penalties", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "kicks": {t: sum(int(v.get("kicks", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "touches": {t: sum(int(v.get("touches", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "offenses": {r: list(v.get("offenses", [])) for r, v in st.items()},
           "npc_stats": next((p.stats for p in players.values() if isinstance(p, npc_team.Practice)), None),
           "npc_ball_err_m": None if not ball_err else {q: round(float(np.percentile(ball_err, q)), 3) for q in (50, 90)}}
    print(json.dumps(out), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f)
    return out


if __name__ == "__main__":
    main()
