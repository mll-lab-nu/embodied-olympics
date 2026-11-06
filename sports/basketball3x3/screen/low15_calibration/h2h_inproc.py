"""low-15 head-to-head of the scripted levels (the coordinator 11-04: L1 < L2 < L3 must still hold): level LA's players as
seat A (a coach seat of coach.robot_player(LA) robots, one act a call every 5 steps as the levels decide) against the
platform's level LB, in process (core/local.py), the study mode for seat A (MatchConfig.params walker = the sport's
walker: its robots on FALCON as the scripted team's; a level has no walker of its own). Both directions of a pair over
the seeds cancel the seat asymmetry (seat A's commands take effect at once, the platform side's after its lead).
One JSON line a game. usage: h2h_inproc.py TREE OUT.jsonl --pairs 1-2,2-3 --seeds 1-10 --jobs 4"""
import argparse, json, os, subprocess, sys, time

def one(tree, la, lb, seed):
    sys.path[:0] = [tree, tree + "/framework", tree + "/sports/basketball3x3"]
    from core import local
    from core.episode import load_plugin
    from core.sport import MatchConfig
    P = tree + "/sports/basketball3x3/plugin.py"
    S = load_plugin(P)
    import builtin_players as BP
    import coach
    import world as W
    first = "A" if seed % 2 else "B"
    cfg = MatchConfig(sport="basketball3x3", format="match", seats=("A",), seed=seed, first=first, level=lb,
                      action_level="low", params={"walker": W.WALKER})
    spec = local.seat_spec(S, cfg, "A", plugin=P)
    players = {n: coach.robot_player(la, {**spec, "your_robot": n}, f"A{n}", seed) for n in (1, 2, 3)}
    seat = BP.CoachReference(spec, "A", seed, players=players)
    assert not seat.batch
    t0 = time.time()
    r = local.play(S, cfg, {"A": seat}, plugin=P)
    sc = r["scores"]
    a, b = float(sc.get("A", 0)), float(sum(v for k, v in sc.items() if k != "A"))
    lvl = r.get("decided_by") in ("coin_toss", "draw")
    return {"la": la, "lb": lb, "seed": seed, "first": first, "scores": [a, b], "winner": r.get("winner"),
            "decided_by": r.get("decided_by"), "a_won": r.get("winner") == "A" and not lvl, "level": lvl,
            "k": r.get("k"), "wall_s": round(time.time() - t0, 1)}

def main():
    if sys.argv[1] == "--one":
        print(json.dumps(one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))), flush=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("tree"); ap.add_argument("out")
    ap.add_argument("--pairs", default="1-2,2-3"); ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--nice", type=int, default=19)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    work = []
    for pr in a.pairs.split(","):
        x, y = (int(v) for v in pr.split("-"))
        work += [(x, y, s) for s in range(lo, hi + 1)] + [(y, x, s) for s in range(lo, hi + 1)]
    done = set()
    if os.path.exists(a.out):
        done = {(r["la"], r["lb"], r["seed"]) for r in map(json.loads, open(a.out))}
    work = [w for w in work if w not in done]
    running = []
    with open(a.out, "a") as fh:
        while work or running:
            while work and len(running) < a.jobs:
                la, lb, s = work.pop(0)
                pr = subprocess.Popen(["nice", "-n", str(a.nice), sys.executable, os.path.abspath(__file__), "--one", a.tree,
                                       str(la), str(lb), str(s)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                running.append(((la, lb, s), pr))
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
                    r = {"la": key[0], "lb": key[1], "seed": key[2], "error": f"exit {pr.returncode}"}
                fh.write(json.dumps(r) + "\n"); fh.flush()
                print(json.dumps(r), flush=True)

if __name__ == "__main__":
    main()
