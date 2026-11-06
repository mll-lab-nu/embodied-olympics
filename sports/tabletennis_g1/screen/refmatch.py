"""Reference matches: the sport's reference player (builtin_players.OpenReference: camera images only, the learned
striker) against the platform opponent at each level, in-process (core/local.py, as the golden recordings and the
checks play them), or the reference against itself (format duel). Runs in the assembled simulator directory (/srv).

    python3 /srv/sport/screen/refmatch.py OUT.json LEVELS SEEDS [part n]     LEVELS: e.g. 1,2,3 (0 = a duel)
    env EVERY (2): the seats act every EVERY control steps. The reference's live control loop sends its joint targets
    at 50 Hz (every 2 steps); core/local.py's default (5, as the golden recordings play) holds them 50 ms.
"""
import json
import os
import sys
import time

sys.path.insert(0, "/srv")
from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

P = "/srv/sport/plugin.py"
EVERY = int(os.environ.get("EVERY", "2"))


def main(a):
    out = a[0]
    levels = [int(x) for x in a[1].split(",")]
    seeds = [int(x) for x in a[2].split(",")]
    part, n = (int(a[3]), int(a[4])) if len(a) > 4 else (0, 1)
    S = load_plugin(P)
    jobs = [(lv, s) for lv in levels for s in seeds][part::n]
    rows = []
    for lv, seed in jobs:
        t0 = time.time()
        if lv == 0:
            cfg = MatchConfig.from_json(dict(sport="tabletennis_g1", format="duel", seats=["A", "B"], seed=seed,
                                             first="A" if seed % 2 else "B", action_level="low", sides=None))
            names = {"A": "reference", "B": "reference"}
        else:
            cfg = MatchConfig.from_json(dict(sport="tabletennis_g1", format="match", seats=["A"], seed=seed,
                                             first="A", action_level="low", sides=None, level=lv))
            names = {"A": "reference"}
        r = local.play(S, cfg, local.make_players(S, cfg, names, plugin=P), plugin=P, every=EVERY)
        f = r["final_fields"]
        rows.append(dict(level=lv, seed=seed, every=EVERY, scores=r["scores"], winner=r["winner"], k=r["k"],
                         wall=round(time.time() - t0, 1), hits=f.get("hits"),
                         points=[{k: p.get(k) for k in ("winner", "how", "hits", "server", "let")} for p in f["points"]],
                         robots=f.get("robots")))
        print(lv, seed, r["scores"], [p["hits"] for p in f["points"]], rows[-1]["wall"], flush=True)
        json.dump(rows, open(out, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
