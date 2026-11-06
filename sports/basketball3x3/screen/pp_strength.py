"""The practice player's strength (sport.toml [devworld.practice_player] strength; STANDARDS C3-strong): whole games in
process (core/local.py), the practice player (practice_player/team.py PracticeTeam, mode truth unless --mode camera) on
team A, its robots on FALCON (the platform side's, as in its practice world), against

  L1, L2, L3  the official scripted team (format match, the platform side, coach.ScriptedTeam: camera-only, its brain
              drawing its head cameras), the practice player as seat A in the study mode (MatchConfig.params walker =
              the sport's walker), the ball's true position given to it as its practice world gives it
              (referee.practice_truth, devworld.pp_truth)
  ref         the camera reference coach (builtin_players.CoachReference: its head cameras, its own walker, plain robots)
              in the practice world's own configuration (devworld.config(duel, seat B, practice_player)): the practice
              player on team A exactly as a practice world serves it (the plugin's practice_truth, the walker offered)
  truthref    the same with the truth reference (screen/hooks.py CoachTruth: the ball's true position; stage 5's)

The first check ball alternates with the seed (odd: the practice player's team A, even: the opponent), as stage 5's
hook (screen/reference.py). `won` excludes a game the coin toss decided or a draw (plugin.level_end). One JSON line a
game. Not part of the simulator.

    python3 pp_strength.py TREE OUT.jsonl --games L3:1,L3:2,ref:1 [--jobs 2] [--mode camera]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time


def one(tree, opp, seed, mode="truth"):
    mode, _, every = mode.partition("@")   # "truth@5": called every 5 world steps (low-18's cadence) instead of its own
    # (practice_player/team.py EVERY: low-19 every world step)
    sd = tree + "/sports/basketball3x3"
    sys.path[:0] = [tree, tree + "/framework", sd, sd + "/practice_player"]
    from core import local
    from core.episode import load_plugin
    from core.sport import MatchConfig, Refused

    import devworld
    import team as PT
    import world as W

    P = sd + "/plugin.py"
    S = load_plugin(P)
    tap = {}

    class Tap:  # the sport, with the match it builds kept (the truth's source)
        def __getattr__(self, name):
            return getattr(S, name)

        def build(self, cfg):
            tap["m"] = S.build(cfg)
            return tap["m"]

    first = "A" if int(seed) % 2 else "B"
    calls = []  # the practice player's call times (s): its cost a call

    def timed(f, view):
        t = time.perf_counter()
        try:
            return f(view)
        finally:
            calls.append(time.perf_counter() - t)

    if opp in ("L1", "L2", "L3"):
        cfg = MatchConfig(sport="basketball3x3", format="match", seats=("A",), seed=int(seed), first=first,
                          level=int(opp[1]), action_level="low", params={"walker": W.WALKER})
        spec = local.seat_spec(S, cfg, "A", plugin=P)
        if mode != "truth":
            spec = {**spec, "practice_player": {"mode": mode}}
        pp = PT.PracticeTeam(spec, "A", int(seed))
        if every:
            pp.local_every_s = int(every) * float(W.CONTROL_DT)

        class Fed:  # the practice world's referee.practice_truth (plugin.BasketballMatch.observe for its seat)
            def __getattr__(self, name):
                return getattr(pp, name)

            def act(self, view):
                if mode == "truth":
                    st = dict(view.get("state") or {})
                    st["referee"] = dict(st.get("referee") or {}, practice_truth=devworld.pp_truth(tap["m"].w))
                    view = dict(view, state=st)
                return timed(pp.act, view)

        players, render = {"A": Fed()}, mode != "truth"
    else:
        import builtin_players as BP

        base = MatchConfig(sport="basketball3x3", format="duel", seats=("A", "B"), seed=1, first="A", level=None,
                           action_level="low")
        sc = {"practice_player": mode} if mode != "truth" else None
        cfg = devworld.config(base, "B", "practice_player", 0, sc,
                              first="opponent" if first == "A" else "you", refused=Refused)
        cfg = __import__("dataclasses").replace(cfg, seed=int(seed))   # the world seed = the game's seed
        spec_a = local.seat_spec(S, cfg, "A", plugin=P)
        spec_b = local.seat_spec(S, cfg, "B", plugin=P)
        pp = PT.PracticeTeam(spec_a, "A", int(seed))
        if every:
            pp.local_every_s = int(every) * float(W.CONTROL_DT)
        if opp == "ref":
            other, render = BP.Reference(spec_b, "B", int(seed)), True
        else:
            from screen import hooks as H

            coach = H.CoachTruth(spec_b, "B", int(seed))

            class Truth:
                def __getattr__(self, name):
                    return getattr(coach, name)

                def act(self, view):
                    return coach.act(dict(view, truth_ball=[float(x) for x in tap["m"].w.ball_pos()]))

            other, render = Truth(), mode != "truth"
        pp_act = pp.act
        pp.act = lambda view: timed(pp_act, view)  # its calls timed
        players = {"A": pp, "B": other}
    t0 = time.time()
    r = local.play(Tap(), cfg, players, plugin=P, render=render)
    sc_ = r["scores"]
    a = float(sc_.get("A", 0))
    b = float(sum(v for k, v in sc_.items() if k != "A"))
    lvl = r.get("decided_by") in ("coin_toss", "draw")
    w = tap["m"].w
    st = w.stats
    return {"opp": opp, "seed": int(seed), "mode": mode + (f"@{every}" if every else ""), "first": first, "scores": [a, b], "winner": r.get("winner"),
            "decided_by": r.get("decided_by"), "pp_won": r.get("winner") == "A" and not lvl, "level": lvl,
            "k": r.get("k"), "wall_s": round(time.time() - t0, 1),
            "fga": [sum(st[x]["fga"] for x in w.robots if x[0] == t) for t in ("A", "B")],
            "fgm": [sum(st[x]["fgm"] for x in w.robots if x[0] == t) for t in ("A", "B")],
            "falls": [sum(st[x]["falls"] for x in w.robots if x[0] == t) for t in ("A", "B")],
            "fouls": dict(w.team_fouls), "pp_every_s": getattr(pp, "local_every_s", None),
            "pp_calls": len(calls), "pp_call_ms": {q: round(1000 * float(__import__("numpy").percentile(calls, x)), 2)
                                                   for q, x in (("p50", 50), ("p99", 99), ("max", 100))} if calls else None}


def main():
    if sys.argv[1] == "--one":
        print(json.dumps(one(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])), flush=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("out")
    ap.add_argument("--games", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--mode", default="truth")
    ap.add_argument("--nice", type=int, default=19)
    a = ap.parse_args()
    work = [(g.split(":")[0], int(g.split(":")[1])) for g in a.games.split(",") if g]
    done = set()
    if os.path.exists(a.out):
        done = {(r["opp"], r["seed"], r.get("mode", "truth")) for r in map(json.loads, open(a.out)) if "error" not in r}
    work = [w for w in work if (w[0], w[1], a.mode) not in done]
    running = []
    with open(a.out, "a") as fh:
        while work or running:
            while work and len(running) < a.jobs:
                opp, s = work.pop(0)
                log = open(f"{a.out}.{opp}_{s}_{a.mode}.log", "w")
                pr = subprocess.Popen(["nice", "-n", str(a.nice), sys.executable, os.path.abspath(__file__), "--one",
                                       a.tree, opp, str(s), a.mode], stdout=subprocess.PIPE, stderr=log, text=True)
                running.append(((opp, s), pr))
            time.sleep(2)
            for item in list(running):
                key, pr = item
                if pr.poll() is None:
                    continue
                running.remove(item)
                out = (pr.stdout.read() or "").strip().splitlines()
                try:
                    r = json.loads(out[-1])
                except (IndexError, ValueError):
                    r = {"opp": key[0], "seed": key[1], "mode": a.mode, "error": f"exit {pr.returncode}"}
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
