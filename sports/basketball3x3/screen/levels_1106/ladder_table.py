"""basketball3x3 levels 11-06: the ladder table from the raw one-game JSON files (cluster B, portable mode, seeds 301-320; head to head 301-310 in both seats).
usage: python3 ladder_table.py RAWDIR|results.jsonl [OUT.json]   (RAWDIR: one JSON file a game; results.jsonl here holds them, one line each, with its file name)
  h2h_<la>_<lb>_<seed>.json  level la's players as seat A vs the platform's level lb (h2h_inproc.py; both directions)
  ref_L<l>_<seed>.json       the truth reference coach vs level l (stage 5's hook, calib_hook.py)
  pp1_<opp>_<seed>.json      the practice player (low-20: every world step) vs opp (pp_strength.py)
  pp5_L3_<seed>.json         the same at low-18's cadence (every 5 steps) vs L3
Wins: a coin-toss game or a draw is level (no win); Wilson 95 % on wins / games. Point share: by-game bootstrap
(4000 resamples, seed 0) of the mean of own / (own + other) (0.5 at 0:0)."""
import glob, json, math, os, sys
import numpy as np

def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

def boot(sh, rng):
    sh = np.asarray(sh, float)
    b = [rng.choice(sh, len(sh)).mean() for _ in range(4000)]
    return float(sh.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def load(d, pat):
    out, bad = [], []
    if d.endswith(".jsonl"):  # results.jsonl: one game a line, its file name in "file"
        import fnmatch
        for r in map(json.loads, open(d)):
            if fnmatch.fnmatch(r.get("file", ""), pat):
                (bad.append(r["file"]) if "error" in r else out.append(r))
        return out, bad
    for f in sorted(glob.glob(os.path.join(d, pat))):
        try:
            r = json.loads(open(f).read().strip().splitlines()[-1])
        except Exception:
            bad.append(os.path.basename(f)); continue
        if "error" in r:
            bad.append(os.path.basename(f)); continue
        out.append(r)
    return out, bad

def row(name, games, rng):
    """games: [(own, other, won, level)]"""
    n = len(games)
    w = sum(1 for g in games if g[2]); lv = sum(1 for g in games if g[3]); l = n - w - lv
    lo, hi = wilson(w, n)
    sh = [g[0] / (g[0] + g[1]) if g[0] + g[1] > 0 else 0.5 for g in games]
    m, a, b = boot(sh, rng) if n else (float("nan"),) * 3
    pts = (sum(g[0] for g in games), sum(g[1] for g in games))
    return {"pair": name, "n": n, "won": w, "lost": l, "level": lv, "win_rate": w / n if n else None,
            "win_ci95": [round(lo, 3), round(hi, 3)], "points": [int(pts[0]), int(pts[1])],
            "point_share": round(m, 3), "share_ci95": [round(a, 3), round(b, 3)]}

def main():
    d = sys.argv[1]; rng = np.random.default_rng(0); rows = []; bad_all = []
    h2h, bad = load(d, "h2h_*.json"); bad_all += bad
    for hi_, lo_ in ((2, 1), (3, 2), (3, 1)):
        g = []
        for r in h2h:
            a, b = r["scores"]
            if (r["la"], r["lb"]) == (hi_, lo_):
                g.append((a, b, r["a_won"], r["level"]))
            elif (r["la"], r["lb"]) == (lo_, hi_):
                g.append((b, a, (not r["level"]) and not r["a_won"], r["level"]))
        rows.append({**row(f"L{hi_} vs L{lo_} (head to head, both seats)", g, rng), "kind": "h2h",
                     "seeds": sorted({r["seed"] for r in h2h if {r["la"], r["lb"]} == {hi_, lo_}})})
    ref, bad = load(d, "ref_L*.json"); bad_all += bad
    for lv in (1, 2, 3):
        rr = [r for r in ref if r["level"] == lv]
        g = [(r["scores"][0], r["scores"][1], r["won"], r.get("decided_by") in ("coin_toss", "draw")) for r in rr]
        rows.append({**row(f"reference (truth) vs L{lv}", g, rng), "kind": "reference"})
    for tag, opps in (("pp1", ("L1", "L2", "L3", "ref")), ("pp5", ("L3",))):
        pp, bad = load(d, f"{tag}_*.json"); bad_all += bad
        for o in opps:
            rr = [r for r in pp if r["opp"] == o]
            g = [(r["scores"][0], r["scores"][1], r["pp_won"], r["level"]) for r in rr]
            nm = {"pp1": "practice player (low-20)", "pp5": "practice player at low-18's cadence"}[tag]
            on = "the camera reference coach" if o == "ref" else o
            x = row(f"{nm} vs {on}", g, rng)
            ms = [r["pp_call_ms"] for r in rr if r.get("pp_call_ms")]
            if ms:
                x["pp_call_ms_median_of_games"] = {k: round(float(np.median([m[k] for m in ms])), 2) for k in ("p50", "p99", "max")}
                x["pp_calls_per_game_median"] = int(np.median([r["pp_calls"] for r in rr]))
            x["fg"] = [int(np.sum([r["fgm"][0] for r in rr])), int(np.sum([r["fga"][0] for r in rr])),
                       int(np.sum([r["fgm"][1] for r in rr])), int(np.sum([r["fga"][1] for r in rr]))]
            rows.append({**x, "kind": tag})
    # paired: the practice player's share vs L3, low-20 minus low-18 cadence, same seeds
    a = {r["seed"]: r for r in load(d, "pp1_L3_*.json")[0]}; b = {r["seed"]: r for r in load(d, "pp5_L3_*.json")[0]}
    common = sorted(set(a) & set(b))
    if common:
        sh = lambda r: r["scores"][0] / (r["scores"][0] + r["scores"][1]) if sum(r["scores"]) else 0.5
        diff = [sh(a[s]) - sh(b[s]) for s in common]
        m, lo, hi = boot(diff, rng)
        rows.append({"pair": "practice player vs L3: share at low-20's cadence minus low-18's (paired by seed)",
                     "kind": "paired", "n": len(common), "diff": round(m, 3), "diff_ci95": [round(lo, 3), round(hi, 3)]})
    for x in rows:
        if x.get("kind") == "paired":
            print(f"{x['pair']}: n {x['n']}, {x['diff']:+.3f} [{x['diff_ci95'][0]:+.3f}, {x['diff_ci95'][1]:+.3f}]")
            continue
        extra = f"; FG {x['fg'][0]}/{x['fg'][1]} vs {x['fg'][2]}/{x['fg'][3]}" if "fg" in x else ""
        extra += f"; call ms p50/p99/max {x['pp_call_ms_median_of_games']}" if "pp_call_ms_median_of_games" in x else ""
        print(f"{x['pair']}: n {x['n']}, won {x['won']} lost {x['lost']} level {x['level']}; win rate "
              f"{x['win_rate'] if x['win_rate'] is None else round(x['win_rate'], 3)} [{x['win_ci95'][0]}, {x['win_ci95'][1]}]; points "
              f"{x['points'][0]}:{x['points'][1]}; point share {x['point_share']} [{x['share_ci95'][0]}, {x['share_ci95'][1]}]{extra}")
    if bad_all:
        print("missing / failed:", bad_all)
    if len(sys.argv) > 2:
        json.dump({"rows": rows, "failed": bad_all}, open(sys.argv[2], "w"), indent=1)

main()
