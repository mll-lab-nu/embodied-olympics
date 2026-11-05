"""The platform's wall time while no chess clock runs (sport.toml [termination] max_platform_s): the chess clock runs
on a seat's own turn without the service time of its calls (core/seats.py), so the worst-case wall time of a match
is the preparation, the clocks and this time. Per act of the player: its G1 delivery and stone run (Match.apply), in
the match format the scripted team's throws inside it (each: its plan and its G1 delivery), and the reply image.

    python3 sports/curling_g1/screen/platform_time.py match --levels 1,2,3,4 --players reference,random \\
        --seeds 1-10 --out rows.jsonl       matches in process (as refcheck.py: the high level, true perception), one
                                            row per act: player_s (the player's delivery and run), opp_s (the scripted
                                            team's throws inside the act), opp_max_s (its slowest throw), render_s
                                            (the reply image), sim_s (the stones' run and the delivery, simulated)
    python3 sports/curling_g1/screen/platform_time.py delivery --out rows.jsonl
                                            the low level's deliveries over the push-off range (the slowest legal
                                            ones slide longest): wall and simulated seconds, then the stone's run
    python3 sports/curling_g1/screen/platform_time.py summary rows.jsonl ...   the maxima and the bound

The official world's own code (the Python stepping loop, never the screening speedup). Run on the host that is to be
bounded (HPC cluster CPU: 2-4 times slower a core than the local host)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

N_ACTS = 35                                   # 7 ends x 5 stones per team (sport.toml [termination] max_units)


def _seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def match_rows(level: int, player: str, seed: int):
    """One match against the scripted team of `level`: a row per act (see the module doc)."""
    import base64  # noqa: F401  (refcheck's reply path)
    import refcheck as R
    import builtin_players as B
    from core import local
    from core import spec as spec_mod
    from core.episode import load_plugin
    from core.observe import CameraWorker, players_scene, reply_job
    from core.sport import FINISHED, MatchConfig, parse_action
    sport = load_plugin(R.PLUGIN)
    decl = spec_mod.load(R.PLUGIN)
    cfg = MatchConfig(sport="curling_g1", format="match", seats=("A",), seed=seed, first="A", action_level="high",
                      level=level)
    t0 = time.perf_counter()
    m = sport.build(cfg)                      # the scripted team's stones before the player's first
    yield {"kind": "build", "level": level, "seed": seed, "player": player, "s": time.perf_counter() - t0}
    layer = sport.action_layer("high")
    views = local.Views(sport, cfg, m, decl, False, R.PLUGIN)
    spec = local.seat_spec(sport, cfg, "A", plugin=R.PLUGIN)
    p = R.Truth(spec, "A", seed) if player == "reference" else B.Random(spec, "A", seed)
    cam = CameraWorker(players_scene(sport, R.PLUGIN, cfg), cfg.renderer)
    g = m.g
    inner = g.opponent_throw
    opp: list = []

    def timed():
        t = time.perf_counter()
        r = inner()
        opp.append((time.perf_counter() - t, r))
        return r
    g.opponent_throw = timed
    n = 0
    while m.phase().state != FINISHED:
        v = views.view("A", {"phase": "play", "turn": "you", "your_turn": True, "awaiting_review": False,
                             "done": False, "clock_left_s": R.CLOCK_S})
        v["observation"] = {"_stones": R._stones(m.render_state())}
        cmd = parse_action(layer, "A", p.act(v), m, {"clock_left_s": {"A": R.CLOCK_S}})
        opp.clear()
        t = time.perf_counter()
        low, info = layer.lower("A", cmd, None, m)
        applied = m.apply("A", low) or {}
        act_s = time.perf_counter() - t
        t = time.perf_counter()
        cam.draw_job(reply_job(m, m.reply_views("A", low, applied), views.columns))
        render_s = time.perf_counter() - t
        opp_s = sum(x for x, _ in opp)
        rec = applied["rec"]
        n += 1
        yield {"kind": "act", "level": level, "seed": seed, "player": player, "n": n, "end": rec["end"],
               "player_s": act_s - opp_s, "opp_s": opp_s, "opp_n": len(opp),
               "opp_max_s": max((x for x, _ in opp), default=0.0), "render_s": render_s,
               "sim_s": rec["t"] + float((rec.get("release") or {}).get("t_release") or 0.0),
               "opp_sim_max_s": max((r["t"] + float((r.get("release") or {}).get("t_release") or 0.0)
                                     for _, r in opp if "release" in r), default=0.0)}
        if m.phase().state == FINISHED:
            break
        reply = layer.reply("A", cmd, {**applied, **info}, m)
        reply["observation"] = {"image_png_b64": "-", "tiles": [{"camera": "house"}],
                                "_stones": R._stones(applied["after"])}
        if hasattr(p, "review"):              # the reference learns the ice; the random player reviews nothing
            p.review(reply)
    yield {"kind": "match", "level": level, "seed": seed, "player": player, "acts": n, "ends": len(g.ends),
           "score": list(g.score)}


def delivery_rows():
    """The low level's deliveries (no scatter) over the push-off range at angles -5, 0, 5 deg, with the standard turn
    of the platform's skill as the plan: wall and simulated seconds of the delivery, then of the stone's run; then
    the slow pushes that never let go (the longest deliveries: the held stone stops or reaches the hog line)."""
    import curling as C
    import delivery as DV
    import skill as SK
    d = DV.shared()
    base = SK.command(2.0, 0.0, "ccw")
    for angle in (-5.0, 0.0, 5.0):
        for i in range(48):
            push = round(1.20 + 0.05 * i, 3)
            if push > DV.PUSH_OFF_MAX:
                break
            cmd = {**base, "accel": DV.push_rows(push), "angle": angle}
            t = time.perf_counter()
            r = d.deliver(cmd)
            wall = time.perf_counter() - t
            row = {"kind": "delivery", "push_off": push, "angle": angle, "wall_s": wall, "fault": r["fault"],
                   "t_release": r["t_release"], "speed": r["speed"]}
            if not r["fault"]:
                sh = C.Sheet(C.KD_RANGE[0])       # the least deceleration: the longest run
                t = time.perf_counter()
                ev = sh.throw_rules(0, 0, None, None, None, True, state=r)
                row.update(run_wall_s=time.perf_counter() - t, run_sim_s=ev["t"])
            yield row
    for push in (1.0, 1.2, 1.3, 1.4, 1.5, 1.6):  # never let go (release_s T_MAX): the held stone slides until it stops
        cmd = {**base, "accel": DV.push_rows(push), "release_s": DV.T_MAX}  # or reaches the hog line, the longest
        t = time.perf_counter()
        r = d.deliver(cmd)
        yield {"kind": "delivery", "push_off": push, "angle": 0.0, "wall_s": time.perf_counter() - t,
               "fault": r["fault"], "t_release": r["t_release"], "speed": r["speed"]}


def summary(files: list[str]) -> dict:
    rows = [json.loads(x) for f in files for x in Path(f).read_text().splitlines() if x.strip()]
    acts = [r for r in rows if r["kind"] == "act"]
    dl = [r for r in rows if r["kind"] == "delivery"]
    out = {"matches": sum(r["kind"] == "match" for r in rows), "acts": len(acts)}
    if acts:
        def mx(key, rs=acts):
            return round(max(r[key] for r in rs), 3)
        per = {}
        for lv in sorted({r["level"] for r in acts}):
            rs = [r for r in acts if r["level"] == lv]
            per[lv] = {"acts": len(rs), "player_s": mx("player_s", rs), "opp_max_s": mx("opp_max_s", rs),
                       "opp_act_s": mx("opp_s", rs), "render_s": mx("render_s", rs),
                       "act_total_s": round(max(r["player_s"] + r["opp_s"] + r["render_s"] for r in rs), 3),
                       "match_platform_s": round(max(sum(r["player_s"] + r["opp_s"] + r["render_s"]
                                                         for r in rs if (r["seed"], r["player"]) == k)
                                                     for k in {(r["seed"], r["player"]) for r in rs}), 1)}
        out["per_level"] = per
        out["ends_max"] = max(r["ends"] for r in rows if r["kind"] == "match")
        out["sim_max_s"] = max(mx("sim_s"), mx("opp_sim_max_s"))
        out["build_max_s"] = round(max(r["s"] for r in rows if r["kind"] == "build"), 3)
    if dl:
        ok = [r for r in dl if not r["fault"]]
        out["delivery"] = {"rows": len(dl), "wall_max_s": round(max(r["wall_s"] for r in dl), 3),
                           "t_release_max_s": round(max(r["t_release"] for r in ok), 3) if ok else None,
                           "run_wall_max_s": round(max(r["run_wall_s"] for r in ok), 3) if ok else None,
                           "run_sim_max_s": round(max(r["run_sim_s"] for r in ok), 3) if ok else None}
    if acts and dl:                           # the worst act of the player: its slowest delivery and run, either level
        player = max(max(r["player_s"] for r in acts), out["delivery"]["wall_max_s"] + out["delivery"]["run_wall_max_s"])
        render = max(r["render_s"] for r in acts)
        opp = max(r["opp_max_s"] for r in acts)
        out["bound"] = {"player_act_s": round(player, 3), "render_s": round(render, 3), "scripted_throw_s": round(opp, 3),
                        "match_s": round(N_ACTS * (player + render) + N_ACTS * opp + out["build_max_s"], 1),
                        "duel_s": round(2 * N_ACTS * (player + render), 1)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["match", "delivery", "summary"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--levels", default="1,2,3,4")
    ap.add_argument("--players", default="reference,random")
    ap.add_argument("--seeds", default="1-4")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.what == "summary":
        print(json.dumps(summary(a.files), indent=1))
        return 0
    out = open(a.out, "a") if a.out else sys.stdout
    rows = (delivery_rows() if a.what == "delivery" else
            (r for lv in _seeds(a.levels) for pl in a.players.split(",") for sd in _seeds(a.seeds)
             for r in match_rows(lv, pl, sd)))
    for r in rows:
        out.write(json.dumps(r, default=float) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    sys.exit(main())
