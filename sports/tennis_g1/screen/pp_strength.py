"""The practice player's strength (sport.toml [devworld.practice_player] strength; tennis_g1-9; screen/: not part of a
task's simulator): whole games, in process, of a practice player (the default, a variant, or module:Class in
practice_player/) on seat A through its own path (core/practice_player.py Local: /begin with the spec a practice
service gives it, /act on its seat's view; its act parsed by the joint layer, one in flight, in effect at its receipt
+ L with L = 0, every [devworld.practice_player] `every` steps, as core/practice.py's synchronous practice world runs
it; its robot keeps its walker and, when it declares truth_state, its seat reads the true ball, as practice_config
sets a practice world up) against

  L1 .. L4   an official format-match world at that level (sim/platform_side.py on robot B as in a match: its own
             process, wait=True; its commands 2 steps after its decision), the practice player serving first (the
             match's rule);
  ref        our camera reference program on seat B of the duel's world (builtin_players.TrainedReference, the L3
             program on a seat's interface: its observe's frames camera_latency_steps old, screen/hooks.py
             delivered; every 2 control steps), the first server alternating with the seed.

    MUJOCO_GL=osmesa python3 -B sports/tennis_g1/screen/pp_strength.py --pp practice_player --opp L4 --seed 1 \\
        --games 2 --out G.json             then: python3 sports/tennis_g1/screen/pp_strength.py table G.json ...
    (the scripted partner reads the images: --pp scripted draws its frames, as the practice world does)
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import time
import tomllib
from collections import defaultdict
from pathlib import Path

SPORT = Path(__file__).resolve().parents[1]
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(SPORT), str(SPORT / "sim"), str(SPORT / "practice_player"), str(SPORT / "screen")]


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 3), round(c + h, 3)]


def pp_decl(decl: dict, name: str) -> dict:
    """The practice player's declaration (its variant's keys over it), or an explicit module:Class (every 2, no
    truth unless --truth)."""
    base = {k: v for k, v in decl["devworld"]["practice_player"].items() if k != "variants"}
    if name == "practice_player":
        return base
    v = (decl["devworld"]["practice_player"].get("variants") or {}).get(name)
    if v is not None:
        return {**base, **v}
    if ":" in name:
        return {**base, "player": name}
    raise SystemExit(f"--pp {name!r}: practice_player, a variant of sport.toml or module:Class")


def frames_png(view, g, k, lat):
    """The observation a seat's observe delivers at k: the PNG of the frames camera_latency_steps or more old."""
    import numpy as np
    import plugin as P
    import referee as RF
    from hooks import delivered
    hist = delivered(g.hist, k, lat) if g.hist else []
    if not hist:
        return {}
    sel = [hist[max(0, len(hist) - 1 - b)] for b in reversed(RF.VIEW_BACK)]
    snaps = [{"qpos": np.asarray(h["qpos"], float), "ball": tuple(h["ball"]), "k": int(h["k"]),
              "played_k": int(h["played_k"])} for h in sel]
    return {"image_png_b64": base64.b64encode(view.draw(snaps)).decode(), "view_steps": [s["k"] for s in snaps],
            "image_layout": P.IMAGE_LAYOUT}


def play_game(pp: str, opp: str, seed: int, truth: bool | None = None) -> dict:
    import plugin as P
    from core import practice_player as pp_mod
    from core.local import seat_spec
    from core.sport import MatchConfig
    from core import parity
    decl = tomllib.loads((SPORT / "sport.toml").read_text())
    nd = pp_decl(decl, pp)
    every = int(nd.get("every", 5))
    mod, _, cls = nd["player"].partition(":")
    images = mod == "partner"                    # the scripted partner reads its cameras' images; the others none
    reads_truth = bool(nd.get("truth_state")) if truth is None else truth
    player = pp_mod.Local(getattr(__import__(mod), cls))
    lat = int(decl["observation"]["latency_steps"])
    params = {"walk_off_seats": [] if opp != "ref" else ["B"],          # its robot keeps its walker (practice_config)
              **({"pp_truth_seats": ["A"]} if reads_truth else {})}
    if opp == "ref":
        first = "A" if seed % 2 else "B"
        cfg = MatchConfig(sport="tennis_g1", format="duel", seats=("A", "B"), seed=seed, first=first,
                          action_level="low", params=params)
    else:
        first = "A"
        cfg = MatchConfig(sport="tennis_g1", format="match", seats=("A",), seed=seed, first="A",
                          level=int(opp.lstrip("L")), action_level="low", params=params)
    cfg = parity.with_timing(cfg, decl, None, "realtime")
    m = P.SPORT.build(cfg)
    g = m.g
    sp = seat_spec(P.SPORT, cfg, "A", m, str(SPORT / "plugin.py"))
    sp["action"] = {"layer_delay_steps": 0}      # what core/practice.py pp_seat_spec gives the practice player (L = 0)
    player.begin("w", "A", seed, json.loads(json.dumps(sp, default=float)))
    layer = P.SPORT.action_layer("low")
    view_a = P.View("A") if images else None
    ref = view_b = None
    if opp == "ref":
        import builtin_players as bp
        spb = json.loads(json.dumps(seat_spec(P.SPORT, cfg, "B", m, str(SPORT / "plugin.py")), default=float))
        ref = bp.TrainedReference(spb, "B", seed)
        view_b = P.View("B")
    acts = refused = ref_acts = ref_refused = 0
    points = []
    t0 = time.time()
    while not g.done and g.k < 200000:
        k = g.k
        if m.platform is not None:
            for side, c in m.platform_commands(k, wait=True):
                m.apply(side, {x: v for x, v in c.items() if x not in ("decided_step", "info_steps")})
        playing = m.phase().state == "playing"
        if ref is not None and k % 2 == 0 and playing:
            stb = dict(m.observe("B"), seat="B", step=k, world="running")
            body = ref.act({"state": stb, "observation": frames_png(view_b, g, k, lat)})
            if body is not None:
                try:
                    m.apply("B", layer.parse("B", body, m, {}))
                    ref_acts += 1
                except Exception:  # noqa: BLE001  (refused as in a match)
                    ref_refused += 1
        if k % every == 0 and playing:           # (core/practice.py pp_step; L = 0: nothing of it is in flight now)
            st = dict(m.observe("A"), seat="A", step=k, world="running")
            ob = frames_png(view_a, g, k, lat) if images else {}
            body = player.act("w", "A", {"state": json.loads(json.dumps(st)), "observation": ob}).get("act")
            if body is not None:
                try:
                    m.apply("A", layer.parse("A", body, m, {}))
                    acts += 1
                except Exception:  # noqa: BLE001
                    refused += 1
        n = len(g.points)
        m.step()
        if len(g.points) > n:
            p = g.points[-1]
            sl = [x for x in g.serve_log if x.get("point") == p["point"] - 1]
            points.append({"server": p["server"], "winner": p["winner"], "let": bool(p["let"]), "hits": p["hits"],
                           "how": p["how"][:80],
                           "serves": [x.get("verdict") for x in sl], "serve_good": any(x.get("verdict") == "good"
                                                                                     for x in sl)})
        if m.phase().state == "unit_over":
            m.resume()
    pl = player.players.get(("w", "A"))
    return {"pp": pp, "opp": opp, "seed": seed, "first": first, "score": dict(g.score), "winner": g.winner,
            "decided_by": g.decided_by, "level_end": bool(g.level), "won": g.winner == "A" and not g.level,
            "points": points, "pp_acts": acts, "pp_refused": refused, "ref_acts": ref_acts,
            "ref_refused": ref_refused, "pp_stats": dict(getattr(pl, "stats", {}) or {}), "k": g.k,
            "wall_s": round(time.time() - t0, 1)}


def table(files):
    T = defaultdict(lambda: defaultdict(int))
    seeds = defaultdict(set)
    for f in files:
        for ln in Path(f).read_text().splitlines():
            if not ln.strip():
                continue
            gm = json.loads(ln)
            key = (gm["pp"], gm["opp"])
            if gm["seed"] in seeds[key]:
                continue
            seeds[key].add(gm["seed"])
            X = T[key]
            X["games"] += 1
            X["won"] += bool(gm["won"])
            X["level"] += bool(gm["level_end"])
            X["lost"] += (not gm["won"]) and not gm["level_end"]
            for p in gm["points"]:
                if p["let"]:
                    continue
                X["decided"] += 1
                X["pts"] += p["winner"] == "A"
                if p["server"] == "A":
                    X["srv"] += 1
                    X["srv_won"] += p["winner"] == "A"
                else:
                    X["rcv"] += 1
                    X["rcv_won"] += p["winner"] == "A"
                    X["ret_n"] += bool(p["serve_good"])
                    X["ret_in"] += bool(p["serve_good"]) and p["hits"] >= 2
            X["refused"] += gm["pp_refused"]
    out = {}
    for (pp, opp), X in sorted(T.items()):
        out[f"{pp} vs {opp}"] = {"games": X["games"], "won": X["won"], "lost": X["lost"], "level": X["level"],
                                 "games_won_wilson95": wilson(X["won"], X["games"]),
                                 "points": [X["pts"], X["decided"]],
                                 "point_share": round(X["pts"] / max(X["decided"], 1), 3),
                                 "points_wilson95": wilson(X["pts"], X["decided"]),
                                 "on_its_serve": [X["srv_won"], X["srv"]], "on_receive": [X["rcv_won"], X["rcv"]],
                                 "returns_of_good_serves": [X["ret_in"], X["ret_n"]], "refused_acts": X["refused"],
                                 "seeds": sorted(seeds[(pp, opp)])}
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["table"]:
        print(json.dumps(table(sys.argv[2:]), indent=1))
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp", default="practice_player")
    ap.add_argument("--opp", required=True, help="L1 .. L4 or ref")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--out", required=True, help="JSON lines, one per game (appended)")
    a = ap.parse_args()
    for i in range(a.games):
        gm = play_game(a.pp, a.opp, a.seed + i)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(gm, default=float) + "\n")
        print(f"{a.pp} vs {a.opp} seed {gm['seed']}: score {gm['score']} won {gm['won']} level {gm['level_end']} "
              f"({gm['decided_by']}) points {len(gm['points'])} acts {gm['pp_acts']} refused {gm['pp_refused']} "
              f"wall {gm['wall_s']} s", flush=True)
