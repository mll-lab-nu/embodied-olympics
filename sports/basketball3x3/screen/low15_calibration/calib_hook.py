"""low-15 recheck through the sport's stage-5 hook (sport.toml [reference] match = "screen.reference:match"): the truth
reference against L1-L3, seeds 1..N per level (the first check ball alternates with the seed), N at a time, one
subprocess a match. One JSON line a match: the hook's result plus level and seed.
usage: calib_hook.py TREE OUT.jsonl --levels 1,2,3 --seeds 1-20 --jobs 12 [--perception truth]"""
import argparse, json, os, subprocess, sys, time

def one(tree, level, seed, perception):
    sys.path[:0] = [tree, tree + "/framework", tree + "/sports/basketball3x3"]
    from screen import reference
    t0 = time.time()
    try:
        r = reference.match(format="match", level=level, seed=seed, perception=perception)
    except Exception as exc:  # noqa: BLE001
        return {"level": level, "seed": seed, "error": repr(exc)[:400], "wall_s": round(time.time() - t0, 1)}
    return {"level": level, "seed": seed, **r, "wall_s": round(time.time() - t0, 1)}

def main():
    if sys.argv[1] == "--one":
        print(json.dumps(one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])), flush=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("tree"); ap.add_argument("out")
    ap.add_argument("--levels", default="1,2,3"); ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--perception", default="truth")
    ap.add_argument("--nice", type=int, default=19)
    a = ap.parse_args()
    lv = [int(x) for x in a.levels.split(",")]
    lo, hi = (int(x) for x in a.seeds.split("-"))
    work = [(l, s) for s in range(lo, hi + 1) for l in lv]
    done = set()
    if os.path.exists(a.out):
        done = {(r["level"], r["seed"]) for r in map(json.loads, open(a.out))}
    work = [w for w in work if w not in done]
    running = []
    with open(a.out, "a") as fh:
        while work or running:
            while work and len(running) < a.jobs:
                l, s = work.pop(0)
                pr = subprocess.Popen(["nice", "-n", str(a.nice), sys.executable, os.path.abspath(__file__), "--one", a.tree,
                                       str(l), str(s), a.perception], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                running.append(((l, s), pr))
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
                    r = {"level": key[0], "seed": key[1], "error": f"exit {pr.returncode}"}
                fh.write(json.dumps(r) + "\n"); fh.flush()
                print(json.dumps({k: r.get(k) for k in ("level", "seed", "first", "won", "scores", "decided_by", "error", "wall_s")}), flush=True)

if __name__ == "__main__":
    main()
