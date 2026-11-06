"""The practice player's strength against the official levels (sport.toml [devworld.practice_player] strength; "the
practice NPC" until the framework's rename of 10-30; the record's keys keep the npc_ prefix; screen/: not part of a
task's simulator): an official format-match world at level L (sim/platform_side.py: the trained player on robot B,
its process, wait=True) and the practice player on seat A through its path (core/practice_player.py Local: begin /
act with the view a practice service gives it: the match's observation state + the PNG of the frames a seat's observe delivers,
camera_latency_steps old; its act parsed by the joint layer, held one act in flight, in effect at its receipt + L
(L = 0: the step it observed, as core/practice.py's synchronous practice world takes it; core 0.5.0, no reaction
delay), every [devworld.practice_player] every steps), whole games. Per point it records the NPC's serves with their kinds
(flat / lob: practice_player/partner.json serve.kinds); the table counts them per kind, with the level's returns of each.

    MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 python -B sports/tennis_g1/screen/npc_strength.py --level 1 --seed 11 \
        --games 2 --out G.json        then: python3 sports/tennis_g1/screen/npc_strength.py table G.json ...
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import time
import tomllib
from pathlib import Path

SPORT = Path(__file__).resolve().parents[1]
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(SPORT), str(SPORT / "sim"), str(SPORT / "practice_player")]


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 3), round(c + h, 3)]


def play_game(level: int, seed: int) -> dict:
    import numpy as np
    import plugin as P
    import referee as RF
    from core import practice_player as npc_mod
    from core.local import seat_spec
    from core.sport import MatchConfig
    from core import parity
    from levels import outcomes
    decl = tomllib.loads((SPORT / "sport.toml").read_text())
    nd = decl["devworld"]["practice_player"]
    every = int(nd.get("every", 5))
    mod, _, cls = nd["player"].partition(":")
    npc = npc_mod.Local(getattr(__import__(mod), cls))
    cfg = MatchConfig(sport="tennis_g1", format="match", seats=("A",), seed=seed, first="A", level=level,
                      action_level="low")
    cfg = parity.with_timing(cfg, decl, None, "realtime")
    m = P.SPORT.build(cfg)
    g = m.g
    D = 0                                    # core 0.5.0: in effect at r + L, L = 0 (r: the step it observed)
    lat = int(decl["observation"]["latency_steps"])
    sp = seat_spec(P.SPORT, cfg, "A", m, str(SPORT / "plugin.py"))
    sp["action"] = {"layer_delay_steps": D}       # what core/practice.py pp_spec gives the practice player
    npc.begin("w", "A", seed, json.loads(json.dumps(sp, default=float)))
    layer = P.SPORT.action_layer("low")
    view = P.View("A")
    ev = []
    orig = g._scan

    def scan(events, orig=orig):
        ev.extend({k: e.get(k) for k in ("kind", "side", "x", "y") if k in e} for e in events
                  if e.get("kind") != "net_touch")
        return orig(events)
    g._scan = scan
    pending, points, acts, refused = [], [], 0, 0
    t0 = time.time()
    while not g.done and g.k < 200000:
        k = g.k
        for side, c in m.platform_commands(k, wait=True):
            m.apply(side, {x: v for x, v in c.items() if x not in ("decided_step", "info_steps")})
        for e in [x for x in pending if x[0] <= k]:
            m.apply("A", e[1])
        pending = [x for x in pending if x[0] > k]
        if k % every == 0 and not pending and m.phase().state == "playing":   # (core/practice.py pp_step)
            st = dict(m.observe("A"), seat="A", step=k, world="running")
            hist = [h for h in g.hist if h["k"] <= k - lat]
            ob = {}
            if hist:
                sel = [hist[max(0, len(hist) - 1 - b)] for b in reversed(RF.VIEW_BACK)]
                snaps = [{"qpos": np.asarray(h["qpos"], float), "ball": tuple(h["ball"]), "k": int(h["k"]),
                          "played_k": int(h["played_k"])} for h in sel]
                ob = {"image_png_b64": base64.b64encode(view.draw(snaps)).decode(),
                      "view_steps": [s["k"] for s in snaps], "image_layout": P.IMAGE_LAYOUT}
            body = npc.act("w", "A", {"state": st, "observation": ob}).get("act")
            if body is not None:
                try:
                    cmd = layer.parse("A", body, m, {})
                    pending.append((k + D, cmd))
                    acts += 1
                except Exception:  # noqa: BLE001  (refused as in a match)
                    refused += 1
        for e in [x for x in pending if x[0] <= k]:          # due now (L = 0): before the step, as pp_step's second
            m.apply("A", e[1])                               # apply_due
        pending = [x for x in pending if x[0] > k]
        n = len(g.points)
        m.step()
        if len(g.points) > n:
            p = g.points[-1]
            sl = [x for x in g.serve_log if x.get("point") == p["point"] - 1]
            sh = outcomes(ev, P.CO.COURT_X, P.CO.COURT_Y)
            good = any(x.get("verdict") == "good" for x in sl)
            kinds = getattr(npc.players.get(("w", "A")), "serve_kinds", {}) or {}
            points.append({"server": p["server"], "winner": p["winner"], "let": bool(p["let"]), "hits": p["hits"],
                           "how": p["how"][:70], "serve_good": good,
                           "npc_serves": [x.get("verdict") for x in sl] if p["server"] == "A" else [],
                           "npc_serve_kinds": ([kinds.get((p["point"], x.get("serve_no"))) for x in sl]
                                               if p["server"] == "A" else []),
                           "return_in": (any(x[0] == 2 and x[2] == "in" for x in sh) if good else None),
                           "npc_hits": sum(1 for x in sh if x[1] == "A")})
            ev.clear()
            pending = []
        if m.phase().state == "unit_over":
            m.resume()
    return {"level": level, "seed": seed, "score": dict(g.score), "winner": g.winner, "decided_by": g.decided_by,
            "level_end": bool(g.level),                       # a level game (10:10 / a level bound): never a win
            "points": points, "npc_acts": acts, "npc_refused": refused, "k": g.k, "wall_s": round(time.time() - t0, 1)}


def table(files):
    from collections import defaultdict
    T = defaultdict(lambda: defaultdict(int))
    for f in files:
        for gm in json.loads(Path(f).read_text())["games"]:
            X = T[gm["level"]]
            X["games"] += 1
            X["games_won"] += gm["winner"] == "A"
            X["games_level"] += bool(gm.get("level_end"))
            for p in gm["points"]:
                if p["let"]:
                    X["lets"] += 1
                    continue
                X["decided"] += 1
                X["won"] += p["winner"] == "A"
                if p["server"] == "A":
                    X["serves"] += len([v for v in p["npc_serves"] if v in ("good", "fault")])
                    X["serves_good"] += len([v for v in p["npc_serves"] if v == "good"])
                    kinds = p.get("npc_serve_kinds") or [None] * len(p["npc_serves"])
                    for v, kd in zip(p["npc_serves"], kinds):
                        if kd is not None and v in ("good", "fault"):
                            X[f"serves_{kd}"] += 1
                            X[f"serves_good_{kd}"] += v == "good"
                    if p["serve_good"] and kinds and kinds[-1] is not None:   # the level's return of the good one
                        X[f"lv_ret_n_{kinds[-1]}"] += 1
                        X[f"lv_ret_in_{kinds[-1]}"] += bool(p["return_in"])
                elif p["serve_good"]:
                    X["ret_n"] += 1
                    X["ret_in"] += bool(p["return_in"])
                X["npc_hits"] += p["npc_hits"]
    out = {}
    for lv, X in sorted(T.items()):
        out[f"L{lv}"] = {"games": [X["games_won"], X["games"]], "games_level": X["games_level"],
                         "points": [X["won"], X["decided"]],
                         "points_wilson95": wilson(X["won"], X["decided"]), "lets": X["lets"],
                         "npc_serves_good": [X["serves_good"], X["serves"]],
                         "npc_returns_of_serve": [X["ret_in"], X["ret_n"]], "npc_hits": X["npc_hits"]}
        for kd in ("flat", "lob"):                       # the partner's two serves (practice_player/partner.json serve.kinds)
            if X[f"serves_{kd}"]:
                out[f"L{lv}"][f"npc_serves_good_{kd}"] = [X[f"serves_good_{kd}"], X[f"serves_{kd}"]]
                out[f"L{lv}"][f"level_returns_in_of_{kd}"] = [X[f"lv_ret_in_{kd}"], X[f"lv_ret_n_{kd}"]]
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["table"]:
        print(json.dumps(table(sys.argv[2:]), indent=1))
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    games = []
    for i in range(a.games):
        games.append(play_game(a.level, a.seed + i))
        gm = games[-1]
        print(f"L{a.level} seed {gm['seed']}: score {gm['score']} winner {gm['winner']} ({gm['decided_by']}) points "
              f"{len(gm['points'])} npc acts {gm['npc_acts']} refused {gm['npc_refused']} wall {gm['wall_s']} s",
              flush=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "games": games}, indent=1))
