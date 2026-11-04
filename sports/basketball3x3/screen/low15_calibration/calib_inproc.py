"""low-15 calibration (the coordinator: the reference must still beat L1 and keep the level order): in-process coach
matches (core/local.py, core 0.5.21: the reference's batch every world step) of the camera reference against the
scripted levels, seeds x levels, N at a time. One JSON line per match in OUT.
usage: calib_inproc.py TREE OUT.jsonl --levels 1,2,3 --seeds 1-20 --jobs 8 [--first A|B|both]"""
import argparse, json, os, sys, time
import subprocess

def one(args):
    tree, level, seed, first = args
    sys.path[:0] = [tree, tree + "/framework", tree + "/sports/basketball3x3"]
    from core import local
    from core.episode import load_plugin
    from core.sport import MatchConfig
    P = tree + "/sports/basketball3x3/plugin.py"
    S = load_plugin(P)
    cfg = MatchConfig(sport="basketball3x3", format="match", seats=("A",), seed=seed, first=first, level=level,
                      action_level="low")
    t0 = time.time()
    try:
        r = local.play(S, cfg, local.make_players(S, cfg, {"A": "reference"}, plugin=P), plugin=P)
    except Exception as exc:  # noqa: BLE001
        return {"level": level, "seed": seed, "first": first, "error": repr(exc)[:400], "wall_s": round(time.time() - t0, 1)}
    ff = r.get("final_fields") or {}
    st = ff.get("stats") or {}
    return {"level": level, "seed": seed, "first": first, "scores": r["scores"], "winner": r["winner"],
            "decided_by": r.get("decided_by"), "k": r["k"], "finished": r["finished"], "rejected": r.get("rejected"),
            "walker_refused": ff.get("walker_refused"), "getting_up": ff.get("getting_up"),
            "falls": {k: v for k, v in st.items() if "fall" in k} if isinstance(st, dict) else None,
            "wall_s": round(time.time() - t0, 1)}

def main():
    if sys.argv[1] == "--one":  # one match in this process (its scripted team's brain may start a process of its own)
        tree, level, seed, first = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        print(json.dumps(one((tree, level, seed, first))), flush=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("tree"); ap.add_argument("out")
    ap.add_argument("--levels", default="1,2,3"); ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--first", default="both")
    ap.add_argument("--nice", type=int, default=19)
    a = ap.parse_args()
    lv = [int(x) for x in a.levels.split(",")]
    lo, hi = (int(x) for x in a.seeds.split("-")) if "-" in a.seeds else (int(a.seeds), int(a.seeds))
    firsts = ("A", "B") if a.first == "both" else (a.first,)
    work = [(l, s, f) for s in range(lo, hi + 1) for l in lv for f in firsts]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line); done.add((r["level"], r["seed"], r["first"]))
    work = [w for w in work if w not in done]
    running = []
    with open(a.out, "a") as fh:
        while work or running:
            while work and len(running) < a.jobs:
                l, s_, f = work.pop(0)
                pr = subprocess.Popen(["nice", "-n", str(a.nice), sys.executable, os.path.abspath(__file__), "--one",
                                       a.tree, str(l), str(s_), f], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      text=True)
                running.append(((l, s_, f), pr))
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
                    r = {"level": key[0], "seed": key[1], "first": key[2], "error": f"exit {pr.returncode}"}
                fh.write(json.dumps(r) + "\n"); fh.flush()
                print(json.dumps({k: r.get(k) for k in ("level", "seed", "first", "scores", "winner", "error", "wall_s")}),
                      flush=True)

if __name__ == "__main__":
    main()
