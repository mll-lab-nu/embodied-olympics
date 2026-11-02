"""The practice player's strength (sport.toml [devworld.practice_player] strength): the low tasks' oracle, the
reference under open robot control (builtin_players.OpenReference: the camera-only reference's decisions lowered by
lowlevel/reference/throw.py), plays
  pp   the practice player in the practice world (core/practice.PracticeWorld, opponent practice_player, in process:
       PRACTICE_PLAYER_LOCAL = player:Player), the reference on seat A; practice seed S, odd S: the reference throws
       first in end 1, even S: the practice player does;
  l1 .. l4   the scripted team at that level (4: the BOSS) in the match format at the low level (as refcheck.py, camera
       perception: the reference reviews the reply image of each of its throws), seed S;
one match per seed, one JSON row per match.

    python3 sports/curling_g1/screen/practice_player_strength.py pp --seeds 1-40 --out pp.jsonl
    python3 sports/curling_g1/screen/practice_player_strength.py l2 --seeds 1-40 --out l2.jsonl
    python3 sports/curling_g1/screen/practice_player_strength.py summary pp.jsonl l*.jsonl
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "practice_player"), str(HERE.parents[1])]
PLUGIN = str(HERE / "plugin.py")
CLOCK_S = 3600.0


def seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def pp_match(seed: int) -> dict:
    os.environ["PRACTICE_PLAYER_LOCAL"] = "player:Player"
    from core import practice, taskspec
    from core.local import seat_spec
    from core.sport import MatchConfig
    import builtin_players as B
    taskspec.reset()
    cfg = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    w = practice.PracticeWorld(PLUGIN, cfg, "A", "practice_player", seed, first="you" if seed % 2 else "opponent")
    spec = json.loads(json.dumps(seat_spec(w.sport, w.cfg, "A", w.m, w.plugin), default=float))
    ref = B.OpenReference(spec, "A", seed)
    pp = next(iter(w.pp.players.values()))
    act, times = pp.act, []

    def timed(view):
        t = time.time()
        out = act(view)
        times.append(time.time() - t)
        return out
    pp.act = timed
    r, n = None, 0
    while w.phase != "over":
        r = w.step({"acts": [ref.act(w.pp_view("A"))]})
        n += 1
        res = r["results"][0]
        if "error" in res:
            raise RuntimeError(f"seed {seed}: the reference's act refused: {res['error']}")
        if r.get("waiting_for"):
            raise RuntimeError(f"seed {seed}: the practice player did not act: {r.get('practice_player')}")
        if not r["done"]:
            ref.review(res)
    out = r["result"]
    kd = w.truth_of()["kd"]
    w.close()
    sc = out["scores"]
    return {"mode": "pp", "seed": seed, "ref_won": out["winner"] == "A", "winner": out["winner"],
            "scores": [sc["A"], sc["B"]], "ref_first": seed % 2 == 1, "kd": kd, "pp_kd": pp.kd, "pp_fits": [round(f, 4) for f in pp.fits],
            "ref_kd": ref.ref.ice.kd, "pp_info": r.get("practice_player"), "ref_throws": n,
            "pp_act_s": [round(min(times), 2), round(sum(times) / max(1, len(times)), 2), round(max(times), 2)]}


def level_match(seed: int, level: int) -> dict:
    from core import local
    from core.episode import load_plugin
    from core.observe import CameraWorker, players_scene, reply_job
    from core.outcome import decide
    from core.sport import FINISHED, MatchConfig, parse_action
    import builtin_players as B
    sport = load_plugin(PLUGIN)
    from core import spec as spec_mod
    decl = spec_mod.load(PLUGIN)
    cfg = MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=seed, first="A", action_level="low",
                      level=level)
    m = sport.build(cfg)
    layer = sport.action_layer("low")
    views = local.Views(sport, cfg, m, decl, True, PLUGIN)
    ref = B.OpenReference(local.seat_spec(sport, cfg, "A", plugin=PLUGIN), "A", seed)
    cam = None
    while m.phase().state != FINISHED:
        v = views.view("A", {"phase": "play", "turn": "you", "your_turn": True, "awaiting_review": False,
                             "done": False, "clock_left_s": CLOCK_S})
        cmd = parse_action(layer, "A", ref.act(v), m, {"clock_left_s": {"A": CLOCK_S}})
        low, info = layer.lower("A", cmd, None, m)
        applied = m.apply("A", low) or {}
        if m.phase().state == FINISHED:
            break
        reply = layer.reply("A", cmd, {**applied, **info}, m)
        job = reply_job(m, m.reply_views("A", low, applied), views.columns)
        if cam is None:
            cam = CameraWorker(players_scene(sport, PLUGIN, cfg), cfg.renderer)
        img = cam.draw_job(job)
        reply["observation"] = {"image_png_b64": base64.b64encode(img["png"]).decode(), "tiles": img["tiles"]}
        ref.review(reply)
    oc = decide(m, None, None, cfg.side_list(), cfg.side_of)
    sc = m.scores()
    return {"mode": f"l{level}", "seed": seed, "ref_won": oc.winner == "A", "winner": oc.winner,
            "scores": [sc["A"], sc["opponent"]], "ref_hammer_end_1": m.hammer1 == 0, "kd": m.g.kd,
            "ref_kd": ref.ref.ice.kd}


def summary(paths):
    rows = [json.loads(x) for p in paths for x in Path(p).read_text().splitlines() if x.strip()]
    for mode in ("pp", "l1", "l2", "l3", "l4"):
        R = [r for r in rows if r["mode"] == mode]
        if not R:
            continue
        n, w = len(R), sum(r["ref_won"] for r in R)
        ties = sum(r["winner"] not in ("A", "B", "opponent") for r in R)
        p = w / n
        se = math.sqrt(p * (1 - p) / n)
        pts = [sum(r["scores"][0] for r in R), sum(r["scores"][1] for r in R)]
        print(f"{mode}: the reference won {w}/{n} = {100 * p:.1f} % (+-{196 * se:.1f} pp, 95 %), no winner {ties}; "
              f"points {pts[0]}:{pts[1]}; seeds {min(r['seed'] for r in R)}-{max(r['seed'] for r in R)}")
        if mode == "pp":
            err = [abs(r["pp_kd"] - r["kd"]) for r in R]
            print(f"   the practice player's ice estimate at the end: mean |kd error| {sum(err) / n:.4f}; "
                  f"its faults {sum(r['pp_info']['faults'] for r in R)}, refused {sum(r['pp_info']['refused'] for r in R)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pp", "l1", "l2", "l3", "l4", "summary"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--seeds", default="1-40")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode == "summary":
        return summary(a.files)
    for s in seeds(a.seeds):
        t = time.time()
        row = pp_match(s) if a.mode == "pp" else level_match(s, int(a.mode[1]))
        row["wall_s"] = round(time.time() - t, 1)
        line = json.dumps(row, default=float)
        print(line, flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(line + "\n")


if __name__ == "__main__":
    main()
