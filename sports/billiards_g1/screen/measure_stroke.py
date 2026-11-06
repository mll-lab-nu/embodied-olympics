"""Step 0 of billiards_g1: how fast and how accurately does the G1 stroke the cue (stage.py + skill.py), per bridge.

    PYTHONPATH=<repo> python3 sports/billiards_g1/screen/measure_stroke.py [--quick] [--out DIR]

(a) V_max: a reference shot at rising commanded speeds; V_max is the largest speed at the contact of a straight
    stroke (contact, |dphi| <= 0.3 deg, lateral tip speed <= 25 % of V0, no fall, the plan accepted). The pairs
    commanded -> measured become the skill's speed calibration (sports/billiards_g1/stroke_calibration.json).
(b) accuracy: shots the template can reach on the table (skill.feasible), speeds in {0.5, 1, 2, 3, V_max} (capped
    at V_max), spins (a, b) in {0, +-0.3}, through skill.plan (calibrated) and stage.run: |dV|/V, dphi, da, db, theta,
    the lateral tip speed, touches, falls.
(c) wall time per model build, per plan and per stroke; determinism (the same shot twice here and once in a fresh
    process, compared bit for bit).
Writes DIR/step0/{results.json, summary.md, step0.png} (and DIR/phase1, DIR/roundY, DIR/caps for the other steps); DIR is
--out, default ./out/billiards_g1 in the working directory. Not in the simulator (screen/).
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
ROOT = SPORT.parents[1]
sys.path[:0] = [str(ROOT), str(SPORT)]

import numpy as np  # noqa: E402

import eightball as E8  # noqa: E402  (D21's threshold)
import skill as SK  # noqa: E402
import stage as ST  # noqa: E402

OUT_BASE = (Path(sys.argv[sys.argv.index("--out") + 1]).resolve() if "--out" in sys.argv
            else Path.cwd() / "out" / "billiards_g1")      # --out DIR: where the measurements are written
OUT = OUT_BASE / "step0"
REF = {"cue": (-2.0, -2.0), "3": (-1.2, -1.7), "11": (-1.5, -2.6)}    # the reference shot, on the open floor
OPEN = (-2.6, -2.6)                  # open-floor shots (the robot's dynamics do not depend on where the table is)
REF_PHI = 0.0
SWEEP = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75, 4.0)
STRAIGHT = {"dphi_deg": 0.3, "lateral": 0.25}


def wrap(x):
    return (x + 180.0) % 360.0 - 180.0


def one(bridge, pos, phi, V_cmd, a=0.0, b=0.0, record=False):
    """plan (uncalibrated: V_cmd as commanded) + run; the outcome with the errors against the request."""
    t0 = time.perf_counter()
    try:
        p = SK.stroke(bridge, pos["cue"], phi, V_cmd, a, b)
    except SK.Infeasible as e:
        return {"infeasible": str(e)}
    t1 = time.perf_counter()
    out = ST.run(pos, bridge, p["stance"], p["rows"], qd=p["qd"], kp=p["kp"], kd=p["kd"], tau=p["tau"],
                 cap_s=p["t_contact_s"] + 0.5, record=record)
    t2 = time.perf_counter()
    return result(out, p, phi, a, b, t1 - t0, t2 - t1)


def result(out, p, phi, a, b, t_plan, t_run, V=None):
    r = {k: out[k] for k in ("contact", "t_contact_s", "V0", "phi", "theta", "a", "b", "v_lateral", "touched", "fell",
                             "refused")}
    r.update(theta_cmd=p["theta"], plan_s=round(t_plan, 3), run_s=round(t_run, 3),
             address_ik_mm=round(p["address"]["error"] * 1000, 2))
    if out["contact"]:
        r.update(dphi_deg=wrap(out["phi"] - phi), da=out["a"] - a, db=out["b"] - b)
        if V is not None:
            r["dV_rel"] = (out["V0"] - V) / V
    if out.get("frames"):
        r["pelvis_yaw_change_deg"] = pelvis_yaw_change(p, out)
    return r


def pelvis_yaw_change(p, out):
    """The pelvis's yaw change (deg) from the start of the forward stroke to the end of the run: the feet slipping
    under the stroke's reaction (the stance holds the yaw only by the feet's friction)."""
    W = ST.world("hand")
    fr = np.array(out["frames"])
    k0 = int((p["t_contact_s"] - 0.2) / 0.01)
    yaw = [math.degrees(2 * math.atan2(f[W.root + 6], f[W.root + 3])) for f in fr[[max(0, k0), -1]]]
    return round(wrap(yaw[1] - yaw[0]), 3)


def straight(r):
    return bool(r.get("contact") and not r.get("fell") and not r.get("refused") and abs(r["dphi_deg"]) <=
                STRAIGHT["dphi_deg"] and r["v_lateral"] <= STRAIGHT["lateral"] * r["V0"])


def sweep(bridge, speeds):
    rows = []
    for V in speeds:
        r = one(bridge, REF, REF_PHI, V, record=True)
        r["V_cmd"] = V
        rows.append(r)
        print(f"  {bridge} V_cmd {V}: V0 {r.get('V0')} dphi {r.get('dphi_deg')} vlat {r.get('v_lateral')} "
              f"yaw slip {r.get('pelvis_yaw_change_deg')} {r.get('infeasible') or r.get('refused') or ''}", flush=True)
    ok = [r for r in rows if straight(r)]
    v_max = max((r["V0"] for r in ok), default=None)
    return rows, v_max


def calibrate(bridge, rows, v_max):
    """commanded -> measured, monotone, up to the last straight stroke."""
    pts = sorted((r["V_cmd"], r["V0"]) for r in rows if straight(r))
    cmd, meas = [], []
    for c, m in pts:
        if not meas or m > meas[-1]:
            cmd.append(c)
            meas.append(m)
    return {"commanded": cmd, "measured": [round(m, 4) for m in meas], "v_max": None if v_max is None else
            round(v_max, 3)}


def table_spots():
    """Shots on the table that the template reaches (skill.feasible): cue balls along the four cushions, directions
    within 30 degrees of the perpendicular."""
    spots = []
    for d in np.arange(0.03, 0.5, 0.01):
        for t in (0.25, 0.5, 0.75):
            for phi, xy in ((0.0, (d, t * ST.L)), (180.0, (ST.W - d, t * ST.L)), (90.0, (t * ST.W, d)),
                            (270.0, (t * ST.W, ST.L - d))):
                for dphi in (-30.0, -15.0, 0.0, 15.0, 30.0):
                    pos = {"cue": (float(xy[0]), float(xy[1]))}
                    if SK.feasible(pos, phi + dphi, "hand"):
                        spots.append((pos, phi + dphi))
    return spots


def accuracy_shots(v_max, quick=False):
    """Open-floor shots in six directions (no table shot is reachable, see table_spots), speeds and spins."""
    spots = []
    for k, phi in enumerate((0.0, 60.0, 120.0, 180.0, 240.0, 300.0)):
        cue = (OPEN[0] - 0.4 * k, OPEN[1] + 0.25 * (k % 3))
        spots.append(({"cue": cue, "5": (cue[0] + 0.6 * math.cos(math.radians(phi)) + 0.1, cue[1] + 0.6 *
                                         math.sin(math.radians(phi)))}, phi))
    speeds = [v for v in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0) if v < v_max] + [v_max]
    spins = [(0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.0, 0.3), (0.0, -0.3)]
    shots = []
    i = 0
    for V in speeds:
        for a, b in spins:
            pos, phi = spots[(7 * i) % len(spots)]
            shots.append((pos, phi, V, a, b))
            i += 1
    return shots[:12] if quick else shots, len(spots)


def run_shot(pos, phi, V, a, b):
    t0 = time.perf_counter()
    try:
        p = SK.plan(pos, phi, V, a, b, "hand")
    except SK.Infeasible as e:
        return {"infeasible": str(e)}
    t1 = time.perf_counter()
    out = ST.run(pos, "hand", p["stance"], p["rows"], qd=p["qd"], kp=p["kp"], kd=p["kd"], tau=p["tau"],
                 cap_s=p["t_contact_s"] + 0.5)
    return result(out, p, phi, a, b, t1 - t0, time.perf_counter() - t1, V=V)


def digest(r):
    keep = {k: r[k] for k in ("V0", "phi", "theta", "a", "b", "v_lateral", "t_contact_s")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def stats(xs):
    xs = np.abs(np.asarray([x for x in xs if x is not None], float))
    if not len(xs):
        return None
    return {"median": round(float(np.median(xs)), 4), "p95": round(float(np.percentile(xs, 95)), 4),
            "max": round(float(xs.max()), 4), "n": int(len(xs))}


def figure(path, sweep_rows, shots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ok = [r for r in sweep_rows if r.get("contact")]
    c = ["#1b7837" if straight(r) else "#b2182b" for r in ok]
    ax[0].plot([0, 4.2], [0, 4.2], color="#999", lw=1, ls="--", label="measured = commanded")
    ax[0].scatter([r["V_cmd"] for r in ok], [r["V0"] for r in ok], c=c, zorder=3)
    for r in ok:
        ax[0].annotate(f"{r['dphi_deg']:+.2f}°", (r["V_cmd"], r["V0"]), textcoords="offset points", xytext=(4, -10),
                       fontsize=8)
    ax[0].set(xlabel="commanded speed (m/s)", ylabel="V0 at contact (m/s)",
              title="(a) hand bridge: speed sweep (green: straight)")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[1].scatter([r["V_cmd"] for r in ok], [abs(r.get("pelvis_yaw_change_deg") or 0) for r in ok], c=c)
    ax[1].set(xlabel="commanded speed (m/s)", ylabel="pelvis yaw change in the stroke (deg)",
              title="(a) the feet slipping in yaw")
    good = [s for s in shots if s.get("contact")]
    V = np.array([s["V_req"] for s in good])
    for key, lab, col in (("dphi_deg", "|dphi| (deg)", "#2166ac"), ("da", "|da|", "#e08214"),
                          ("db", "|db|", "#8073ac")):
        ax[2].scatter(V + {"dphi_deg": -0.05, "da": 0.0, "db": 0.05}[key], np.abs([s[key] for s in good]), s=14,
                      color=col, label=lab)
    ax[2].axhline(0.3, color="#999", ls=":", lw=1)
    ax[2].set(xlabel="requested speed (m/s)", ylabel="absolute error", title="(b) accuracy shots (plan + run)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def table(rows, cols):
    head = "| " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(f(r) for _, f in cols) + " |\n" for r in rows)


def fmt(x, d=3):
    return "–" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)


# ---------------------------------------------------------------- round 2 (2026-10-21): the rest as the main bridge
OUT2 = OUT / "round2"
D_BANDS = ((0.0, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.2), (1.2, 3.0))


def back_distance(x, y, phi):
    """The cue ball's distance back along the shot to the cushion-nose line (where the robot must reach from)."""
    ux, uy = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    tx = x / ux if ux > 1e-12 else (ST.W - x) / -ux if ux < -1e-12 else math.inf
    ty = y / uy if uy > 1e-12 else (ST.L - y) / -uy if uy < -1e-12 else math.inf
    return min(tx, ty)


def scatter(rng, n, avoid):
    """n balls at uniform random places on the cloth, none overlapping (2.2 R apart) another or `avoid`."""
    out = []
    while len(out) < n:
        p = (float(rng.uniform(ST.R, ST.W - ST.R)), float(rng.uniform(ST.R, ST.L - ST.R)))
        if all(math.dist(p, q) > 2.2 * ST.R for q in out + [avoid]):
            out.append(p)
    return {str(i + 1): p for i, p in enumerate(out)}


def coverage(n=400, seed=7):
    """(a) The share of (cue-ball position, direction) pairs, uniform on the table, the robot can play: the rest
    (its reach model), the hand (round 1's template), either; on the empty table and with 15 scattered balls."""
    rng = np.random.default_rng(seed)
    shots = [((float(rng.uniform(ST.R, ST.W - ST.R)), float(rng.uniform(ST.R, ST.L - ST.R))),
              float(rng.uniform(0.0, 360.0))) for _ in range(n)]
    rows = []
    for cue, phi in shots:
        balls = scatter(rng, 15, cue)
        r = {"cue": list(cue), "phi": phi, "D": back_distance(*cue, phi)}
        for label, pos in (("empty", {"cue": cue}), ("balls", dict(balls, cue=cue))):
            for br in ("rest", "hand"):
                r[f"{br}_{label}"] = bool(SK.feasible(pos, phi, br))
        rows.append(r)
    share = lambda key: round(100.0 * float(np.mean([r[key] for r in rows])), 1)
    out = {"n": n, "seed": seed}
    for label in ("empty", "balls"):
        out[label] = {"rest": share(f"rest_{label}"), "hand": share(f"hand_{label}"),
                      "either": round(100.0 * float(np.mean([r[f"rest_{label}"] or r[f"hand_{label}"]
                                                              for r in rows])), 1)}
    D = np.array([r["D"] for r in rows])
    out["by_D"] = [{"band": list(b), "n": int(((D >= b[0]) & (D < b[1])).sum()),
                    "rest_empty": round(100.0 * float(np.mean([r["rest_empty"] for r in rows if b[0] <= r["D"] < b[1]]
                                                              or [0])), 1)} for b in D_BANDS]
    big = np.random.default_rng(0)
    xs, ys = big.uniform(ST.R, ST.W - ST.R, 20000), big.uniform(ST.R, ST.L - ST.R, 20000)
    DD = np.array([back_distance(x, y, p) for x, y, p in zip(xs, ys, big.uniform(0, 360, 20000))])
    out["needed"] = {f"[{a}, {b}]": round(100.0 * float(np.mean((DD >= a) & (DD <= b))), 1)
                     for a, b in ((0.3, 1.0), (0.15, 1.0), (0.15, 1.2), (0.1, 1.2), (0.15, 1.4), (0.06, 1.1))}
    out["window_perpendicular"] = {f"{t['grip']}/{t['xi_g']}/{t['support']}": window(t) for t in SK.reach("rest")
                                   if t["v_bound"] >= SK.V_BOUND_MIN}
    return out, rows


def window(t):
    """A template's reach for a shot square to the long cushion at mid-table: the D it can play (min, max)."""
    ok = [round(float(d), 2) for d in np.arange(0.04, 1.9, 0.02)
          if SK.template_ok(t, {"cue": (ST.W / 2, d)}, 90.0) is None]
    return [min(ok), max(ok)] if ok else None


def rest_strokes():
    """A few rest strokes through skill.plan and stage.run (the stroke's state when step 0 stopped)."""
    out = []
    for cue, phi, V in (((0.6, 1.0), 0.0, 1.0), ((0.6, 1.0), 0.0, 2.0), ((0.5, 0.7), 90.0, 1.0)):
        pos = {"cue": cue}
        t0 = time.perf_counter()
        try:
            p = SK.plan(pos, phi, V, 0.0, 0.0, "rest")
        except SK.Infeasible as e:
            out.append({"cue": cue, "phi": phi, "V": V, "infeasible": str(e)})
            continue
        t1 = time.perf_counter()
        o = ST.run(pos, "rest", p["stance"], p["rows"], qd=p["qd"], kp=p["kp"], kd=p["kd"], tau=p["tau"],
                   grip_m=p["grip_m"], cap_s=p["t_contact_s"] + 0.5)
        r = {"cue": cue, "phi": phi, "V": V, "template": p["template"], "plan_s": round(t1 - t0, 2),
             "run_s": round(time.perf_counter() - t1, 2)}
        r.update({k: o[k] for k in ("contact", "V0", "theta", "a", "b", "v_lateral", "touched", "fell")})
        if o["contact"]:
            r["dphi_deg"] = wrap(o["phi"] - phi)
        out.append(r)
    return out


def round2():
    OUT2.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    cov, rows = coverage()
    res = {"coverage": cov, "coverage_s_per_pair": round((time.perf_counter() - t) / cov["n"] / 4, 4),
           "templates": [{k: v for k, v in tpl.items() if k in ("grip", "xi_g", "support", "theta", "v_bound")}
                         for tpl in SK.reach("rest")], "rest_strokes": rest_strokes()}
    (OUT2 / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    fig_coverage(OUT2 / "coverage.png", cov, rows)
    (OUT2 / "summary.md").write_text(summary2(res))
    print(json.dumps(cov["empty"]), json.dumps(cov["balls"]))


def fig_coverage(path, cov, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    b = cov["by_D"]
    x = np.arange(len(b))
    ax.bar(x, [r["n"] / cov["n"] * 100 for r in b], color="#d1d1d1", label="share of all shots in the band")
    ax.bar(x, [r["n"] / cov["n"] * r["rest_empty"] for r in b], color="#2166ac", label="of which the rest reaches")
    ax.set_xticks(x, [f"{lo:g}-{hi:g}" if hi < 3 else f">{lo:g}" for lo, hi in (r["band"] for r in b)])
    ax.set(xlabel="cue ball back to the cushion along the shot, D (m)", ylabel="% of all shots",
           title=f"rest coverage {cov['empty']['rest']} % (empty table), {cov['balls']['rest']} % (15 balls); "
                 "target 80 %")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def summary2(res):
    cov = res["coverage"]
    lines = ["# billiards_g1 step 0, round 2: the rest as the main bridge\n",
             f"**Stop: rest coverage {cov['empty']['rest']} % on the empty table and {cov['balls']['rest']} % with 15 "
             f"scattered balls, against the 80 % the user set.** {cov['n']} (cue-ball position, direction) pairs, "
             f"uniform on the table (seed {cov['seed']}).\n",
             "| table | rest | hand | either |\n|---|---|---|---|",
             *[f"| {k} | {cov[k]['rest']} % | {cov[k]['hand']} % | {cov[k]['either']} % |" for k in ("empty", "balls")],
             "\n## Where the rest reaches (empty table)\n",
             "| D (m) | share of shots | rest reaches |\n|---|---|---|",
             *[f"| {r['band'][0]}–{r['band'][1]} | {100 * r['n'] / cov['n']:.0f} % | {r['rest_empty']} % |"
               for r in cov["by_D"]],
             "\nWhat a reach window [D_min, D_max] can give at best (uniform shots, any direction):\n",
             "| window (m) | share |\n|---|---|",
             *[f"| {k} | {v} % |" for k, v in cov["needed"].items()],
             "\nEach template's window for a shot square to a long cushion (grip m / groove m / support):\n",
             "| template | D window (m) |\n|---|---|",
             *[f"| {k} | {v} |" for k, v in cov["window_perpendicular"].items()],
             "\n## Rest strokes (skill.plan + stage.run)\n",
             "| cue | phi | V | contact | V0 | dphi ° | note |\n|---|---|---|---|---|---|---|",
             *[f"| {r['cue']} | {r['phi']} | {r['V']} | {r.get('contact')} | {fmt(r.get('V0'), 2)} | "
               f"{fmt(r.get('dphi_deg'), 2)} | {r.get('infeasible', '')} |" for r in res["rest_strokes"]],
             f"\nfeasible() costs {res['coverage_s_per_pair'] * 1000:.1f} ms per (shot, bridge, table).\n",
             "![coverage](coverage.png)\n"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- round 3: either bridge, extender, look-and-correct
OUT3 = OUT / "round3"
POSTURES = ("rest", "rest+extender", "hand rail")
LANDS = {"dphi_deg": 1.0, "ab": 0.6}             # a stroke lands: contact, no fall, |dphi| <= 1 deg, |a|, |b| <= 0.6
V_SWEEP = (1.0, 1.5, 2.0, 2.5, 2.7, 3.0)
STROKE_V = (0.8, 1.2, 1.6)
IMAGE = "ghcr.io/mll-lab-nu/eai-olympiad-billiards-g1:0.1.0"


def posture(bridge, t):
    return "hand rail" if bridge == "hand" else "rest+extender" if t["ext"] > 0 else "rest"


def playable(pos, phi):
    """The postures whose reach model has a template for this shot (template_ok, the speed bound kept)."""
    out = set()
    for br in ("rest", "hand"):
        for t in SK.reach(br):
            if t["v_bound"] >= SK.V_BOUND_MIN and posture(br, t) not in out and SK.template_ok(t, pos, phi) is None:
                out.add(posture(br, t))
    return out


def coverage3(n=400, seed=7):
    """Round 2's protocol (the same shots and 15-ball scatters): the share each posture can play, and either."""
    rng = np.random.default_rng(seed)
    shots = [((float(rng.uniform(ST.R, ST.W - ST.R)), float(rng.uniform(ST.R, ST.L - ST.R))),
              float(rng.uniform(0.0, 360.0))) for _ in range(n)]
    rows = []
    for cue, phi in shots:
        balls = scatter(rng, 15, cue)
        rows.append({"cue": list(cue), "phi": phi, "D": back_distance(*cue, phi),
                     "empty": sorted(playable({"cue": cue}, phi)),
                     "balls": sorted(playable(dict(balls, cue=cue), phi))})
    pct = lambda xs: round(100.0 * float(np.mean(xs)), 1) if len(xs) else None
    out = {"n": n, "seed": seed}
    for label in ("empty", "balls"):
        out[label] = {k: pct([k in r[label] for r in rows]) for k in POSTURES}
        out[label]["either"] = pct([bool(r[label]) for r in rows])
    bands = ((0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.1), (1.1, 1.3), (1.3, 3.0))
    out["by_D"] = []
    for lo, hi in bands:
        sel = [r for r in rows if lo <= r["D"] < hi]
        out["by_D"].append({"band": [lo, hi], "n": len(sel),
                            **{k: pct([k in r["empty"] for r in sel]) for k in POSTURES},
                            "either": pct([bool(r["empty"]) for r in sel])})
    return out, rows


def stroke3(pos, phi, V, bridge, a=0.0, b=0.0, replan=True):
    """plan (V as commanded) + stage.run with the look-and-correct; the outcome against the request."""
    t0 = time.perf_counter()
    try:
        p = SK.plan(pos, phi, V, a, b, bridge)
    except SK.Infeasible as e:
        return {"infeasible": str(e), "plan_s": round(time.perf_counter() - t0, 2), "V_req": V, "lands": False}
    t1 = time.perf_counter()
    o = ST.run(pos, bridge, p["stance"], p["rows"], qd=p["qd"], kp=p["kp"], kd=p["kd"], tau=p["tau"],
               grip_m=p["grip_m"], ext_m=p["ext_m"], cap_s=p["t_contact_s"] + 0.5,
               controller=p["controller"] if replan else None)
    r = {"posture": posture(bridge, p["template"]), "template": p["template"], "V_req": V,
         "plan_s": round(t1 - t0, 2), "run_s": round(time.perf_counter() - t1, 2), "replan": dict(p["controller_log"]),
         **{k: o[k] for k in ("contact", "V0", "theta", "a", "b", "v_lateral", "fell", "refused")},
         "touched": [f"{e['by']}:{e['ball']}" for e in o["touched"]], "theta_cmd": round(p["theta"], 2)}
    if o["contact"]:
        r.update(dV_rel=(o["V0"] - V) / V, dphi_deg=wrap(o["phi"] - phi), da=o["a"] - a, db=o["b"] - b)
    r["lands"] = bool(o["contact"] and not o["fell"] and abs(r["dphi_deg"]) <= LANDS["dphi_deg"]
                      and abs(r["da"]) <= LANDS["ab"] and abs(r["db"]) <= LANDS["ab"]) if o["contact"] else False
    return r


def strokes3(n_per=10, seed=7, log=print):
    """Uniform table shots (the rest first, else the hand) until n_per per posture, at speeds cycling STROKE_V."""
    rng = np.random.default_rng([seed, 3])
    count, out, i = dict.fromkeys(POSTURES, 0), [], 0
    while min(count.values()) < n_per and i < 60 * n_per:
        i += 1
        cue = (float(rng.uniform(ST.R, ST.W - ST.R)), float(rng.uniform(ST.R, ST.L - ST.R)))
        phi = float(rng.uniform(0.0, 360.0))
        pos = {"cue": cue}
        for br in ("rest", "hand"):
            c = SK.candidates(pos, phi, br, first=True)
            if c:
                break
        if not c or count[posture(br, c[0])] >= n_per:
            continue
        V = STROKE_V[sum(count.values()) % len(STROKE_V)]
        r = stroke3(pos, phi, V, br)
        r.update(cue=list(cue), phi=phi, bridge=br, D=back_distance(*cue, phi))
        r.setdefault("posture", posture(br, c[0]))
        count[r["posture"]] += 1
        out.append(r)
        log(f"  {r['posture']:13s} D {r['D']:.2f} V {V}: lands {r['lands']} dV {fmt(r.get('dV_rel'))} dphi "
            f"{fmt(r.get('dphi_deg'), 2)} a {fmt(r.get('da'), 2)} b {fmt(r.get('db'), 2)} {r.get('infeasible', '')}"
            f"{' fell' if r.get('fell') else ''}")
    return out


def stroke_stats(rows):
    out = {}
    for k in POSTURES + ("all",):
        sel = [r for r in rows if k in ("all", r.get("posture"))]
        hit = [r for r in sel if r.get("contact")]
        out[k] = {"n": len(sel), "infeasible": sum("infeasible" in r for r in sel), "contact": len(hit),
                  "lands": sum(bool(r.get("lands")) for r in sel), "falls": sum(bool(r.get("fell")) for r in sel),
                  "dV_rel": stats([r["dV_rel"] for r in hit]), "dphi_deg": stats([r["dphi_deg"] for r in hit]),
                  "da": stats([r["da"] for r in hit]), "db": stats([r["db"] for r in hit]),
                  "theta_err_deg": stats([r["theta"] - r["theta_cmd"] for r in hit]),
                  "plan_s": stats([r["plan_s"] for r in sel]),
                  "run_s": stats([r["run_s"] for r in sel if "run_s" in r])}
    return out


REF3 = {"rest": ({"cue": (0.6, 1.0)}, 0.0, "rest"), "rest+extender": ({"cue": (0.36, 1.17)}, 84.7, "rest"),
        "hand rail": ({"cue": (0.5, 0.15)}, 90.0, "hand")}


def vmax3(log=print):
    """Per posture: a reference shot at rising commanded speeds; V_max = the fastest V0 of a stroke that lands."""
    out = {}
    for k, (pos, phi, br) in REF3.items():
        rows = []
        for V in V_SWEEP:
            r = stroke3(pos, phi, V, br)
            r["V_cmd"] = V
            rows.append(r)
            log(f"  {k} V {V}: V0 {fmt(r.get('V0'), 2)} lands {r['lands'] if 'lands' in r else None} dphi "
                f"{fmt(r.get('dphi_deg'), 2)} a {fmt(r.get('da'), 2)} {r.get('infeasible', '')}")
        best = max((r for r in rows if r.get("lands")), key=lambda r: r["V0"], default=None)
        out[k] = {"rows": rows, "v_max": best and best["V0"], "v_cmd": best and best["V_cmd"]}
    return out


def break3(vmax, log=print):
    """The robot breaks from the kitchen at its top speed: the cue ball where a posture reaches (the hand on the rail
    close to the head cushion, the rest further up), aimed at the foot spot, each posture at the commanded speed of
    its V_max; the fastest stroke that lands, then 40 racks in the sport's image (eightball.simulate): legal breaks
    and breaks that pot."""
    apex = (ST.W / 2, 3 * ST.L / 4)
    tried = []
    for bridge, k, ys in (("hand", "hand rail", (0.15, 0.2, 0.25)), ("rest", "rest", (0.40, 0.35, 0.45))):
        V = vmax[k]["v_cmd"]
        if V is None:
            continue
        for y in ys:
            cue = (ST.W / 2, y)
            phi = math.degrees(math.atan2(apex[1] - y, apex[0] - cue[0]))
            r = stroke3({"cue": cue}, phi, V, bridge)
            r.update(cue=list(cue), phi=phi, bridge=bridge)
            log(f"  break, {k} from {cue} at {V}: lands {r.get('lands')} V0 {fmt(r.get('V0'), 2)} "
                f"{r.get('infeasible', '')}")
            tried.append(r)
            if r.get("lands"):
                break
    landed = [r for r in tried if r.get("lands")]
    if not landed:
        return {"stroke": tried[-1] if tried else {}, "tried": len(tried)}
    r = max(landed, key=lambda r: r["V0"])
    cue = r["cue"]
    shot = {"V0": r["V0"], "dphi": r["dphi_deg"], "theta": r["theta"], "a": r["a"], "b": r["b"], "cue_y": cue[1]}
    return {"stroke": r, "shot": shot, "racks": racks(shot)}


def racks(shot, n=40):
    """The break shot (measured V0, aim error, theta, a, b; the cue ball at (W/2, cue_y) aimed at the foot spot) on n
    racks (eightball.rack(seed)) in the sport's image: how many are legal (a ball potted or four to a cushion, the cue
    ball not pocketed) and how many pot a ball."""
    script = (
        "import json, math, sys; sys.path.insert(0, '/w/sports/billiards_g1'); import eightball as E\n"
        f"s = {json.dumps(shot)}\n"
        "legal = pot = 0\n"
        f"for seed in range({n}):\n"
        "    pos = E.rack(seed); pos['cue'] = (E.W / 2, s['cue_y'])\n"
        "    ax, ay = E.FOOT_SPOT\n"
        "    phi = math.degrees(math.atan2(ay - pos['cue'][1], ax - pos['cue'][0])) + s['dphi']\n"
        "    sy, out, _ = E.simulate_guarded(pos, phi, s['V0'], s['a'], s['b'], s['theta'])\n"
        "    if sy is None: continue\n"
        "    potted = [b for b in out['pocketed'] if b != 'cue']\n"
        "    pot += bool(potted)\n"
        "    legal += ('cue' not in out['pocketed']) and (bool(potted) or len(out['object_balls_to_cushion']) >= 4)\n"
        f"print(json.dumps({{'racks': {n}, 'legal': legal, 'pot': pot}}))\n")
    cmd = f"docker run --rm -i --network none -v {ROOT}:/w:ro {IMAGE} python3 -"
    t = time.perf_counter()
    res = subprocess.run(["sg", "docker", "-c", cmd], input=script, capture_output=True, text=True)
    sim = json.loads(res.stdout.strip().splitlines()[-1]) if res.returncode == 0 else {"error": res.stderr[-400:]}
    sim["docker_s"] = round(time.perf_counter() - t, 1)
    return sim


def write_calibration(vmax: dict) -> dict:
    """skill's speed calibration per posture (stroke_calibration.json) from vmax3's sweeps: commanded -> measured
    (the strokes that met the ball), V_max."""
    cal = {}
    for post, k in (("rest", "rest"), ("extender", "rest+extender"), ("hand", "hand rail")):
        ok = [r for r in vmax[k]["rows"] if r.get("contact")]
        cal[post] = {"commanded": [r["V_cmd"] for r in ok], "measured": [round(r["V0"], 4) for r in ok],
                     "v_max": vmax[k]["v_max"]}
    SK.CALIBRATION.write_text(json.dumps(cal, indent=1) + "\n")
    return cal


def round3():
    OUT3.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(m, flush=True)
    SK.calibration = lambda: {}                       # the speeds as commanded (the calibration is written at the end)
    res = {"lands": LANDS}
    t = time.perf_counter()
    cov, rows = coverage3()
    res["coverage"], res["coverage_s_per_pair"] = cov, round((time.perf_counter() - t) / cov["n"] / 2, 4)
    log(f"(a) coverage empty {cov['empty']} balls {cov['balls']}")
    res["templates"] = {br: len(SK.reach(br)) for br in ("rest", "hand")}
    log("(b) strokes")
    res["strokes"] = strokes3(log=log)
    res["stroke_stats"] = stroke_stats(res["strokes"])
    log("(c) V_max per posture")
    res["vmax"] = vmax3(log=log)
    log("(d) the break")
    res["break"] = break3(res["vmax"], log=log)
    res["calibration"] = write_calibration(res["vmax"])
    (OUT3 / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    fig3(OUT3, res, rows)
    (OUT3 / "summary.md").write_text(summary3(res))
    log(f"wrote {OUT3}")


def fig3(out, res, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cov = res["coverage"]
    fig, ax = plt.subplots(figsize=(8, 4))
    b = cov["by_D"]
    x = np.arange(len(b))
    ax.bar(x, [r["n"] / cov["n"] * 100 for r in b], color="#d1d1d1", label="all shots in the band")
    ax.bar(x, [r["n"] / cov["n"] * (r["either"] or 0) for r in b], color="#2166ac", label="either bridge plays")
    ax.set_xticks(x, [f"{lo:g}-{hi:g}" if hi < 3 else f">{lo:g}" for lo, hi in (r["band"] for r in b)])
    ax.set(xlabel="cue ball back to the cushion along the shot, D (m)", ylabel="% of all shots",
           title=f"either bridge: {cov['empty']['either']} % (empty table), {cov['balls']['either']} % (15 balls)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "coverage.png", dpi=110)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    colors = {"rest": "#2166ac", "rest+extender": "#b2182b", "hand rail": "#1b7837"}
    for k in POSTURES:
        hit = [r for r in res["strokes"] if r.get("posture") == k and r.get("contact")]
        axs[0].scatter([r["V_req"] for r in hit], [r["dphi_deg"] for r in hit], c=colors[k], s=16, label=k)
        axs[1].scatter([r["da"] for r in hit], [r["db"] for r in hit], c=colors[k], s=16)
        sw = [r for r in res["vmax"][k]["rows"] if r.get("contact")]
        axs[2].plot([r["V_cmd"] for r in sw], [r["V0"] for r in sw], "o-", c=colors[k])
    axs[0].set(xlabel="V requested (m/s)", ylabel="dphi (deg)", title="aim error")
    axs[0].axhspan(-LANDS["dphi_deg"], LANDS["dphi_deg"], color="#eeeeee", zorder=0)
    axs[0].legend(fontsize=7)
    axs[1].set(xlabel="da", ylabel="db", title="tip offset error (ball radii)")
    axs[1].add_patch(matplotlib.patches.Rectangle((-0.6, -0.6), 1.2, 1.2, color="#eeeeee", zorder=0))
    axs[2].plot([0, 3], [0, 3], ":", c="#999999")
    axs[2].set(xlabel="V commanded (m/s)", ylabel="V0 measured (m/s)", title="speed sweep (reference shots)")
    fig.tight_layout()
    fig.savefig(out / "strokes.png", dpi=110)
    plt.close(fig)


def summary3(res):
    cov, st, vm, br = res["coverage"], res["stroke_stats"], res["vmax"], res["break"]
    s = lambda d, k: "–" if not d.get(k) else f"{d[k]['median']} / {d[k]['p95']}"
    lines = ["# billiards_g1 step 0, round 3: either bridge, the cue extender, look-and-correct\n",
             f"Coverage (either bridge): **{cov['empty']['either']} %** on the empty table, "
             f"**{cov['balls']['either']} %** "
             f"with 15 scattered balls ({cov['n']} shots, seed {cov['seed']}; bar 80 %).\n",
             "| table | rest | rest+extender | hand rail | either |\n|---|---|---|---|---|",
             *[f"| {k} | " + " | ".join(f"{cov[k][p]} %" for p in POSTURES) + f" | {cov[k]['either']} % |"
               for k in ("empty", "balls")],
             "\n| D (m) | shots | rest | rest+ext | hand rail | either |\n|---|---|---|---|---|---|",
             *[f"| {r['band'][0]}–{r['band'][1]} | {r['n']} | " + " | ".join(f"{r[p]}" for p in POSTURES)
               + f" | {r['either']} |" for r in cov["by_D"]],
             f"\n## Strokes (plan + stage.run with the look-and-correct; lands = contact, no fall, |dphi| <= "
             f"{LANDS['dphi_deg']} deg, |da|, |db| <= {LANDS['ab']})\n",
             "| posture | shots | planned | contact | lands | falls | abs dV/V med/p95 | abs dphi ° | abs da | "
             "abs db | "
             "abs dtheta ° |\n|---|---|---|---|---|---|---|---|---|---|---|",
             *[f"| {k} | {v['n']} | {v['n'] - v['infeasible']} | {v['contact']} | {v['lands']} | {v['falls']} | "
               f"{s(v, 'dV_rel')} | {s(v, 'dphi_deg')} | {s(v, 'da')} | {s(v, 'db')} | {s(v, 'theta_err_deg')} |"
               for k, v in st.items()],
             "\n## V_max per posture (reference shot, rising commanded speed)\n",
             f"| posture | V_max (m/s) | V0 at {' / '.join(f'{v:g}' for v in V_SWEEP)} m/s commanded (✗: does not "
             "land) |\n|---|---|---|",
             *[f"| {k} | {fmt(v['v_max'], 2)} | " + " / ".join(
                 f"{fmt(r.get('V0'), 2)}{'' if r.get('lands') else '✗'}" for r in v["rows"]) + " |"
               for k, v in vm.items()],
             "\n## The break (from the kitchen at the top speed; 40 racks in the sport image)\n",
             "stroke: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in br["stroke"].items()
                                     if k in ("bridge", "cue", "V_req", "V0", "dphi_deg", "theta", "a", "b", "lands",
                                              "infeasible")}),
             f"\nracks: {json.dumps(br.get('racks'))}\n",
             f"\nTable shots that are playable and whose stroke lands: about {cov['empty']['either']} % x "
             f"{st['all']['lands']}/{st['all']['n']} = "
             f"{cov['empty']['either'] * st['all']['lands'] / st['all']['n']:.0f} % "
             "(empty table).\n",
             f"\nCost: plan {s(st['all'], 'plan_s')} s, stroke run {s(st['all'], 'run_s')} s (median / p95); "
             f"coverage check {res['coverage_s_per_pair'] * 1000:.1f} ms per (shot, table).\n",
             "![coverage](coverage.png)\n", "![strokes](strokes.png)\n"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- phase 1: landing on match-like shots
OUT_P1 = OUT_BASE / "phase1"
STRICT = {"dphi_deg": 0.5, "dV_rel": 0.05, "ab": 0.15}   # a stroke lands: contact, no touch, no fall, within these


def draws(n, seed, caps, quota=None):
    """Shots drawn as the matches draw them: the cue ball and the direction uniform, 15 scattered balls, a bridge
    that feasible() accepts (the matches' order: the cloth, the hand, the rest), V
    uniform in [0.5, the shot's cap: caps[posture plan would choose], or less if skill.max_speed is (a short
    backswing)], spins uniform in [-0.4, 0.4]. quota: at most this many per posture (draws past it are skipped)."""
    rng = np.random.default_rng([seed, 1])
    out, count = [], {}
    while len(out) < n:
        cue = (float(rng.uniform(ST.R, ST.W - ST.R)), float(rng.uniform(ST.R, ST.L - ST.R)))
        phi = float(rng.uniform(0.0, 360.0))
        pos = dict(scatter(rng, 15, cue), cue=cue)
        br = next((b for b in ("cloth", "hand", "rest") if SK.feasible(pos, phi, b)), None)
        if br is None:
            continue
        post = SK.posture(br, SK.candidates(pos, phi, br, first=True)[0])
        cap = min(caps.get(post, 1.5), SK.max_speed(pos, phi, br))
        V = float(rng.uniform(0.5, cap))
        a, b = (float(v) for v in rng.uniform(-0.4, 0.4, 2))
        if quota and count.get(post, 0) >= quota:
            continue
        count[post] = count.get(post, 0) + 1
        out.append({"pos": pos, "phi": phi, "V": V, "a": a, "b": b, "bridge": br, "posture": post, "cap": cap})
    return out


def shoot(d, log=print):
    """plan (timed) and stage.run (with the plan's controller) of a draw: the outcome against the request; does it
    land (STRICT)?"""
    pos, phi, V, a, b, br = (d[k] for k in ("pos", "phi", "V", "a", "b", "bridge"))
    r = {"cue": list(pos["cue"]), "phi": phi, "V": V, "a": a, "b": b, "bridge": br, "posture": d["posture"],
         "D": back_distance(*pos["cue"], phi), "cap": d.get("cap")}
    t = time.perf_counter()
    try:
        p = SK.plan(pos, phi, V, a, b, br)
    except SK.Infeasible as e:
        p, r["infeasible"] = None, str(e)
    r["plan_s"] = round(time.perf_counter() - t, 3)
    if p is not None:
        t = time.perf_counter()
        o = ST.run(pos, br, p["stance"], p["rows"], qd=p["qd"], kp=p["kp"], kd=p["kd"], tau=p["tau"],
                   grip_m=p["grip_m"], ext_m=p["ext_m"], cap_s=p["t_contact_s"] + 0.5, controller=p["controller"])
        r.update(run_s=round(time.perf_counter() - t, 3), posture=p["posture"], template=p["template"],
                 xi_b=p["controller"].ctx["xi"][2],
                 contact=o["contact"], fell=o["fell"], touched=[f"{e['by']}:{e['ball']}" for e in o["touched"]],
                 controller=dict(p["controller_log"]), replans=o.get("replans"))
        if o["contact"]:
            r.update(V0=o["V0"], dV_rel=(o["V0"] - V) / V, dphi_deg=wrap(o["phi"] - phi), da=o["a"] - a,
                     db=o["b"] - b, theta=o["theta"], in_groove=o.get("in_groove"),
                     bridge_load_n=o.get("bridge_load_n"))
    r["lands"] = bool(r.get("contact") and not r.get("fell") and not r.get("touched")
                      and r.get("in_groove") and r.get("bridge_load_n", 0.0) >= E8.BRIDGE_LOAD_MIN_N   # D21
                      and abs(r["dphi_deg"]) <= STRICT["dphi_deg"] and abs(r["dV_rel"]) <= STRICT["dV_rel"]
                      and abs(r["da"]) <= STRICT["ab"] and abs(r["db"]) <= STRICT["ab"])
    log(f"  {r['posture']:9s} D {r['D']:.2f} V {V:.2f}: lands {r['lands']} dV {fmt(r.get('dV_rel'), 3)} dphi "
        f"{fmt(r.get('dphi_deg'), 2)} da {fmt(r.get('da'), 2)} db {fmt(r.get('db'), 2)} plan {r['plan_s']:.1f} s "
        f"{r.get('infeasible', '')}{' touched ' + str(r.get('touched')) if r.get('touched') else ''}")
    return r


def phase1(n=60, seed=2, log=print):
    """Phase 1's protocol: n draws (seed), V up to V_MAX, each shot."""
    return [shoot(d, log) for d in draws(n, seed, SK.V_MAX)]


def phase1_main():
    OUT_P1.mkdir(parents=True, exist_ok=True)
    rows = phase1(log=lambda m: print(m, flush=True))
    st = {}
    for k in ("rest", "extender", "hand", "all"):
        sel = [r for r in rows if k in ("all", r["posture"])]
        hit = [r for r in sel if r.get("contact")]
        st[k] = {"n": len(sel), "planned": sum("infeasible" not in r for r in sel), "contact": len(hit),
                 "lands": sum(r["lands"] for r in sel), "touched": sum(bool(r.get("touched")) for r in sel),
                 **{f"{q}_mean_sd": [round(float(np.mean([r[q] for r in hit])), 3) if hit else None,
                                     round(float(np.std([r[q] for r in hit])), 3) if hit else None]
                    for q in ("dphi_deg", "da", "db", "dV_rel")},
                 "plan_s": stats([r["plan_s"] for r in sel]), "run_s": stats([r["run_s"] for r in sel if "run_s" in r])}
    res = {"strict": STRICT, "stats": st, "shots": rows}
    (OUT_P1 / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: {q: v[q] for q in ("n", "planned", "contact", "lands")} for k, v in st.items()}))


# ---------------------------------------------------------------- round Y: the closed-loop stroke under STRICT
OUT_Y = OUT_BASE / "roundY"
CAPS_Y = {"rest": 1.3, "hand": 1.65, "cloth": 2.0}   # m/s: the speed caps measured under STRICT (round 3's: 2.33, 2.75;
                                                  # the hand's: what the break's backswing allows, skill.run_cap)


def robust_line(x, y):
    """[c0, c1] of y = c0 + c1 x, refitted without the points more than 2.5 sd off the first fit."""
    c = np.polyfit(x, y, 1)
    res = y - np.polyval(c, x)
    keep = np.abs(res) <= 2.5 * res.std() + 1e-12
    return [round(float(v), 4) for v in np.polyfit(x[keep], y[keep], 1)[::-1]]


def robust_mean(y):
    """The mean of y without the points more than 2.5 sd off it."""
    keep = np.abs(y - y.mean()) <= 2.5 * y.std() + 1e-12
    return round(float(y[keep].mean()), 4)


TEMPLATE_MIN = 3                                   # shots: a template's own b offset fitted from this many


def calibrate_y(n_per=20, seed=5, log=print, caps=CAPS_Y):
    """The speed and b calibration per posture (stroke_calibration.json) from n_per match-like draws per posture
    (another seed than the measurement's), planned uncalibrated (V as commanded, b as aimed): measured V0 =
    k1 V + k2 V^2 (least squares through 0) tabulated, the offset of b as c0 + c1 V (robust_line: the tip rises
    with the stroke's speed) and of phi (deg) as a constant (robust_mean: its slope on 20 shots is noise); a player's
    also of a as a constant (its step's slip moves the body ~3 mm one way) and of b per template with TEMPLATE_MIN
    shots or more (the median of what the line leaves: its templates strike up to 0.15 R high or low, each its own
    way) (fit_calibration), as skill.aim_bias reads them; v_max = caps (the draws' speeds reach them)."""
    ds = calibration_draws(n_per, seed, caps)
    with uncalibrated(caps):
        rows = [shoot(d, log) for d in ds]
    cal = fit_calibration(rows, caps, seed)
    SK.CALIBRATION.write_text(json.dumps(cal, indent=1) + "\n")
    SK.V_MAX.clear()
    SK.V_MAX.update({k: v["v_max"] for k, v in cal.items()})
    return {"cal": cal, "shots": rows}


def calibration_draws(n_per, seed, caps):
    """calibrate_y's draws, to be shot uncalibrated: shoot() each inside uncalibrated(caps)."""
    with uncalibrated(caps):
        return draws(len(caps) * n_per, seed, caps, quota=n_per)


class uncalibrated:
    """A context: skill plans with no calibration (V as commanded, b as aimed) and the caps as V_MAX."""

    def __init__(self, caps):
        self.caps = caps

    def __enter__(self):
        self.real, self.vmax = SK.calibration, dict(SK.V_MAX)
        SK.calibration = lambda: {}
        SK.V_MAX.update(self.caps)

    def __exit__(self, *exc):
        SK.calibration = self.real
        SK.V_MAX.clear()
        SK.V_MAX.update(self.vmax)


def fit_calibration(rows, caps, seed) -> dict:
    """calibrate_y's fit of its shots: per posture the speed table, the b and phi offsets, v_max = caps; a player's
    (skill.PLAYER: it steps into its stance) also the a offset and b's per template (the rest stands where it is
    put: its 18 shots' a scatter 0.3, and these moved it off 10 of its 68 landings)."""
    cal = {}
    for post, cap in caps.items():
        hit = [r for r in rows if r["posture"] == post and r.get("contact")]
        V, V0 = (np.array([r[k] for r in hit]) for k in ("V", "V0"))
        k1, k2 = np.linalg.lstsq(np.c_[V, V * V], V0, rcond=None)[0]
        grid = np.round(np.arange(0.5, cap + 0.51, 0.25), 2)
        cal[post] = {"commanded": grid.tolist(), "measured": np.round(k1 * grid + k2 * grid ** 2, 4).tolist(),
                     "v_max": cap, "b_bias": robust_line(V, np.array([r["db"] for r in hit])),
                     "phi_bias": [robust_mean(np.array([r["dphi_deg"] for r in hit])), 0.0], "n": len(hit),
                     "seed": seed}
        if post not in SK.PLAYER:
            continue
        cal[post]["a_bias"] = [robust_mean(np.array([r["da"] for r in hit])), 0.0]
        c0, c1 = cal[post]["b_bias"]
        res = {}
        for r in hit:
            res.setdefault(r["template"].get("id"), []).append(r["db"] - c0 - c1 * r["V"])
        cal[post]["b_template"] = {str(i): round(float(np.median(v)), 4) for i, v in sorted(res.items(), key=str)
                                   if i is not None and len(v) >= TEMPLATE_MIN}
    return cal


def posture_stats(rows):
    """Landing per posture (and all): drawn, planned, contact, landed, touched, the errors' mean and sd, times."""
    st = {}
    for k in tuple(CAPS_Y) + ("all",):
        sel = [r for r in rows if k in ("all", r["posture"])]
        hit = [r for r in sel if r.get("contact")]
        st[k] = {"n": len(sel), "planned": sum("infeasible" not in r for r in sel), "contact": len(hit),
                 "lands": sum(r["lands"] for r in sel), "touched": sum(bool(r.get("touched")) for r in sel),
                 "fell": sum(bool(r.get("fell")) for r in sel),
                 **{f"{q}_mean_sd": [round(float(np.mean([r[q] for r in hit])), 3) if hit else None,
                                     round(float(np.std([r[q] for r in hit])), 3) if hit else None]
                    for q in ("dphi_deg", "da", "db", "dV_rel")},
                 "plan_s": stats([r["plan_s"] for r in sel]), "run_s": stats([r["run_s"] for r in sel if "run_s" in r])}
        st[k]["lands_pct"] = round(100.0 * st[k]["lands"] / max(st[k]["n"], 1), 1)
    return st


def false_yes(n=200, seed=4, log=print):
    """feasible() against plan(): n draws feasible() accepts (V up to the cap), planned only; the share plan()
    refuses, and the plan times."""
    rows = []
    for d in draws(n, seed, CAPS_Y):
        t = time.perf_counter()
        try:
            SK.plan(d["pos"], d["phi"], d["V"], d["a"], d["b"], d["bridge"])
            why = None
        except SK.Infeasible as e:
            why = str(e)
        rows.append({"cue": list(d["pos"]["cue"]), "phi": d["phi"], "bridge": d["bridge"], "V": d["V"],
                     "plan_s": round(time.perf_counter() - t, 3), "refused": why})
        if why:
            log(f"  false yes: {d['bridge']} {d['pos']['cue']} phi {d['phi']:.1f}: {why}")
    bad = [r for r in rows if r["refused"]]
    return {"n": n, "seed": seed, "false_yes": len(bad), "pct": round(100.0 * len(bad) / n, 1),
            "plan_s": stats([r["plan_s"] for r in rows]), "rows": rows}


def digest_y(r):
    keep = {k: r.get(k) for k in ("V0", "dphi_deg", "da", "db", "theta")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def one_y(i):
    """The determinism check's shot: draw i of the measurement (seed 2)."""
    return shoot(draws(i + 1, 2, CAPS_Y)[i], log=lambda m: None)


def break_y(log=print):
    """The opponent's break: the hand bridge, the cue ball at (W/2, 0.15), phi 90 deg, at the hand's cap."""
    d = {"pos": {"cue": (ST.W / 2, 0.15)}, "phi": 90.0, "V": SK.speed_cap("hand"), "a": 0.0, "b": 0.0,
         "bridge": "hand", "posture": "hand"}
    return {"feasible": SK.feasible(d["pos"], 90.0, "hand"), **shoot(d, log)}


def round_y(log=lambda m: print(m, flush=True)):
    OUT_Y.mkdir(parents=True, exist_ok=True)
    res = {"strict": STRICT, "caps": CAPS_Y}
    log("(0) calibration (seed 5)")
    res["calibration"] = calibrate_y(log=log)
    log("(1) landing: 60 match-like shots (seed 2)")
    rows = [shoot(d, log) for d in draws(60, 2, CAPS_Y)]
    res["landing"], res["shots"] = posture_stats(rows), rows
    log("(2) at the caps: 10 shots per posture at V = the shot's cap (seed 3)")
    at = [dict(d, V=d["cap"]) for d in draws(20, 3, CAPS_Y, quota=10)]
    res["at_cap"] = posture_stats([shoot(d, log) for d in at])
    log("(3) feasible() vs plan(): 200 draws (seed 4)")
    res["false_yes"] = false_yes(log=log)
    log("(4) the break")
    res["break"] = break_y(log)
    log("(5) determinism")
    d0 = [digest_y(rows[i]) for i in range(3)]
    d1 = [digest_y(one_y(i)) for i in range(3)]
    d2 = [subprocess.run([sys.executable, __file__, "--oneY", str(i)], capture_output=True, text=True).stdout.strip()
          for i in range(3)]
    res["determinism"] = {"same_process": d0 == d1, "fresh_process": d0 == d2, "digests": d0}
    plans = [r["plan_s"] for r in rows] + [r["plan_s"] for r in res["false_yes"]["rows"]]
    res["timing"] = {"plan_s": stats(plans), "run_s": stats([r["run_s"] for r in rows if "run_s" in r])}
    (OUT_Y / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (OUT_Y / "summary.md").write_text(summary_y(res))
    log(json.dumps({k: {q: v[q] for q in ("n", "planned", "contact", "lands", "lands_pct")}
                    for k, v in res["landing"].items()}))


def seeds_y(seeds=(6, 7), log=lambda m: print(m, flush=True)):
    """The landing on more draws (round Y's protocol, other seeds; the calibration as it stands): seeds.json."""
    out = {}
    for sd in seeds:
        log(f"seed {sd}")
        out[sd] = posture_stats([shoot(d, log) for d in draws(60, sd, CAPS_Y)])
    (OUT_Y / "seeds.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    log(json.dumps({sd: v["all"]["lands_pct"] for sd, v in out.items()}))


def summary_y(res):
    L, A, F, T = res["landing"], res["at_cap"], res["false_yes"], res["timing"]
    row = lambda k, S: (f"| {k} | {S[k]['n']} | {S[k]['planned']} | {S[k]['contact']} | {S[k]['lands']} "
                        f"({S[k]['lands_pct']} %) | {S[k]['touched']} | {S[k]['fell']} | "
                        f"{S[k]['dphi_deg_mean_sd']} | {S[k]['da_mean_sd']} | {S[k]['db_mean_sd']} | "
                        f"{S[k]['dV_rel_mean_sd']} |")
    head = ("| posture | shots | planned | contact | lands | touched | fell | dphi ° mean, sd | da mean, sd | "
            "db mean, sd | dV/V mean, sd |\n|---|---|---|---|---|---|---|---|---|---|---|")
    cal = res["calibration"]["cal"]
    s = ["# billiards_g1 round Y: the closed-loop stroke\n",
         f"Strict landing (contact, no touch, no fall, |dphi| <= {STRICT['dphi_deg']} deg, |dV|/V <= "
         f"{STRICT['dV_rel']}, |da|, |db| <= {STRICT['ab']}): **{L['all']['lands']}/{L['all']['n']} "
         f"({L['all']['lands_pct']} %)** on 60 match-like shots (phase 1's protocol: seed 2, feasible() yes, the rest "
         f"first, 15-ball scatter, spins +-0.4, V up to the shot's cap: the posture's {CAPS_Y}, lower where "
         f"skill.max_speed is).\n",
         "## Landing (60 shots, the rest first)\n", head, *(row(k, L) for k in L), "",
         "## At the caps (V = the shot's cap)\n", head, *(row(k, A) for k in A), "",
         f"## feasible() vs plan()\n\n{F['false_yes']} of {F['n']} draws feasible() accepts are refused by plan() "
         f"({F['pct']} %).\n",
         f"## Timing\n\nplan {T['plan_s']}; run {T['run_s']} (s).\n",
         f"## Break\n\nfeasible {res['break']['feasible']}, lands {res['break']['lands']}, V {res['break']['V']:.2f}, "
         f"V0 {fmt(res['break'].get('V0'), 3)}.\n",
         f"## Determinism\n\n{res['determinism']}\n",
         "## Calibration (seed 5)\n",
         "| posture | b_bias c0, c1 | phi_bias c0, c1 (deg) | a_bias c0, c1 | measured at commanded |",
         "|---|---|---|---|---|",
         *(f"| {k} | {v['b_bias']} | {v['phi_bias']} | {v.get('a_bias', '-')} | "
           f"{dict(zip(v['commanded'], v['measured']))} |"
           for k, v in cal.items())]
    seeds = OUT_Y / "seeds.json"
    if seeds.exists():
        more = json.loads(seeds.read_text())
        s += ["\n## More draws (the same protocol, other seeds)\n", head,
              *(row(k, v).replace(f"| {k} |", f"| seed {sd} {k} |", 1) for sd, v in more.items() for k in v)]
    table = SK.reach_table()
    if table:
        s += ["\n## skill.reach_table()\n", f"Agreement with feasible() over {table['n_check']} random shots (%): "
              f"{table['agreement_pct']}.\n", table["ball_rule"]]
    return "\n".join(s) + "\n"


# ---------------------------------------------------------------- the speed caps under STRICT (the typical rest)
OUT_C = OUT_BASE / "caps"
CAP_SPEEDS = (1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75)    # m/s searched
CAP_N = 24                                            # shots per speed and bridge


def cap_draws(bridge, V, n=CAP_N, seed=21):
    """n shots for one bridge at speed V: the cue ball and phi uniform, 15 scattered balls, feasible() for the
    bridge and a template that strokes V (skill.max_speed: its backswing), spins uniform in [-0.4, 0.4] (fewer if
    none of 600 feasible draws allows V); and the share of the feasible draws that allow V (%)."""
    rng = np.random.default_rng([seed, int(round(V * 100)), BRIDGE_CODE[bridge]])
    out, feas = [], 0
    while len(out) < n and (feas < 600 or out):
        cue = (float(rng.uniform(ST.R, ST.W - ST.R)), float(rng.uniform(ST.R, ST.L - ST.R)))
        phi = float(rng.uniform(0.0, 360.0))
        pos = dict(scatter(rng, 15, cue), cue=cue)
        a, b = (float(v) for v in rng.uniform(-0.4, 0.4, 2))
        if not SK.feasible(pos, phi, bridge):
            continue
        feas += 1
        if SK.max_speed(pos, phi, bridge) >= V:
            out.append({"pos": pos, "phi": phi, "V": V, "a": a, "b": b, "bridge": bridge, "posture": bridge})
    return out, round(100.0 * len(out) / max(feas, 1), 1)


BRIDGE_CODE = {"rest": 0, "hand": 1, "cloth": 2}
REACH_REFUSALS = ("no template", "refit", "stance", "the way to the address", "address")   # the plan found no posture


def planned(rows):
    """The strokes a cap counts: all but the ones the plan refused for its reach (REACH_REFUSALS: a player then takes
    another bridge; a refusal for the speed or the stroke counts as a miss)."""
    return [r for r in rows if not str(r.get("infeasible", "")).startswith(REACH_REFUSALS)]


def why_not(r):
    """Why a stroke missed the strict bar (the first reason)."""
    if r["lands"]:
        return None
    if "infeasible" in r:
        return "refused: speed" if r["infeasible"].startswith("speed") else "refused: " + r["infeasible"][:24]
    if r.get("fell"):
        return "fell"
    if r.get("touched"):
        return "touched a ball"
    if not r.get("contact"):
        return "no contact"
    for k, lim, name in (("dV_rel", STRICT["dV_rel"], "speed off"), ("da", STRICT["ab"], "sideways (a)"),
                         ("db", STRICT["ab"], "height (b)"), ("dphi_deg", STRICT["dphi_deg"], "direction")):
        if abs(r[k]) > lim:
            return name
    return "?"


def caps_main(log=lambda m: print(m, flush=True)):
    """The typical rest's landing (seeds 2, 6, 7, round Y's protocol, the calibration as it stood), a calibration
    over the whole speed range, the landing per speed and bridge (CAP_SPEEDS), the caps (the fastest speed at which,
    and at every slower one, >= 90 % of the planned strokes land), stroke_calibration.json's v_max, and the break at
    the caps."""
    OUT_C.mkdir(parents=True, exist_ok=True)
    rest = {"head_friction": ST.REST_HEAD_MU, "rest_kg": ST.BRIDGE_M["rest"], "head_kg": ST.REST_HEAD_M}
    res = {"rest": rest, "strict": STRICT}
    old = OUT_C / "results.json"
    if old.exists() and json.loads(old.read_text()).get("rest") == rest:      # (a run cut short: what it measured)
        res = json.loads(old.read_text())
    save = lambda: (OUT_C / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    if "landing" not in res:
        log("(1) landing at the typical rest values (caps as in round Y)")
        res["landing"] = {sd: posture_stats([shoot(d, log) for d in draws(60, sd, CAPS_Y)]) for sd in (2, 6, 7)}
        save()
    top = {p: CAP_SPEEDS[-1] for p in ("rest", "hand", "cloth")}
    if "calibration" not in res:
        log("(2) calibration up to 2.75 m/s (seed 5)")
        res["calibration"] = calibrate_y(n_per=25, seed=5, log=log, caps=top)["cal"]
        save()
    log("(3) landing per speed")
    SK.V_MAX.update(top)
    res.setdefault("sweep", {})
    for br in ("rest", "hand", "cloth"):
        res["sweep"].setdefault(br, [])
        for V in CAP_SPEEDS:
            if any(st["V"] == V for st in res["sweep"][br]):
                continue
            ds, share = cap_draws(br, V)
            rows = [shoot(d, log) for d in ds]
            why = {}
            for r in rows:
                w = why_not(r)
                if w:
                    why[w] = why.get(w, 0) + 1
            dv = [r["dV_rel"] for r in rows if r.get("contact")]
            st = {"V": V, "n": len(rows), "lands": sum(r["lands"] for r in rows), "share_of_shots_pct": share,
                  "misses": why, "dV_rel_mean": round(float(np.mean(dv)), 4) if dv else None,
                  "planned": len(planned(rows))}
            st["lands_pct"] = round(100.0 * st["lands"] / st["planned"], 1) if st["planned"] else 0.0
            res["sweep"][br].append(st)
            log(f"  {br} V {V}: {st['lands']}/{st['n']} ({share} % of its shots allow it) misses {why}")
            save()
    caps = {}
    for br, steps in res["sweep"].items():
        cap = None
        for st in steps:
            if st["lands_pct"] < 90.0:
                break
            cap = st["V"]
        caps[br] = cap if cap is not None else CAP_SPEEDS[0]
    res["caps"] = caps
    cal = json.loads(SK.CALIBRATION.read_text())
    for br, cap in caps.items():
        cal[br]["v_max"] = cap
    SK.CALIBRATION.write_text(json.dumps(cal, indent=1) + "\n")
    SK.V_MAX.clear()
    SK.V_MAX.update(caps)
    save()
    log(f"caps {caps}")
    log("(4) the break")
    res["break"] = break_c(caps, log)
    save()
    (OUT_C / "summary.md").write_text(summary_c(res))


def break_c(caps, log):
    """The hand's break from (W/2, 0.15) toward the foot spot at the hand's cap (lower if the shot's backswing caps
    it: skill.max_speed); a rest break from the kitchen (x = W/2) if it strokes faster; each stroke's measured cue
    state over 40 racks in the sport's image (racks)."""
    out = []
    apex = (ST.W / 2, 3 * ST.L / 4)
    hand_pos = {"cue": (ST.W / 2, 0.15)}
    v_hand = min(caps["hand"], SK.max_speed(hand_pos, 90.0, "hand"))
    tries = [("hand", 0.15, v_hand)]
    best_rest = max(((y, min(caps["rest"], SK.max_speed({"cue": (ST.W / 2, y)}, 90.0, "rest")))
                     for y in np.arange(0.15, ST.L / 4 + 1e-9, 0.025)), key=lambda t: t[1])
    if best_rest[1] > v_hand:
        tries.append(("rest", float(best_rest[0]), float(best_rest[1])))
    if "cloth" in caps:                              # a player's break: the closed bridge on the cloth, from the
        best = max(((y, min(caps["cloth"], SK.max_speed({"cue": (ST.W / 2, y)}, 90.0, "cloth")))   # kitchen
                    for y in np.arange(0.3, ST.L / 4 + 1e-9, 0.025)), key=lambda t: t[1])
        if best[1] > max(v for _, _, v in tries):
            tries.append(("cloth", float(best[0]), float(best[1])))
    for br, y, V in tries:
        cue = (ST.W / 2, y)
        phi = math.degrees(math.atan2(apex[1] - y, apex[0] - cue[0]))
        r = shoot({"pos": {"cue": cue}, "phi": phi, "V": V, "a": 0.0, "b": 0.0, "bridge": br, "posture": br}, log)
        b = {"bridge": br, "cue": list(cue), "V_req": V, "hand_cap": caps["hand"], **{k: r.get(k) for k in (
            "lands", "contact", "V0", "dV_rel", "dphi_deg", "da", "db", "theta", "infeasible")}}
        if r.get("contact"):
            shot = {"V0": r["V0"], "dphi": r["dphi_deg"], "theta": r["theta"], "a": r["da"], "b": r["db"],
                    "cue_y": y}
            b["racks"] = racks(shot)
        log(f"  break {br} from y {y:.3f} at {V:.2f}: V0 {b.get('V0')} racks {b.get('racks')}")
        out.append(b)
    return out


def summary_c(res):
    L = res["landing"]
    s = ["# billiards_g1: the speed caps under the strict bar (the typical rest)\n",
         f"The rest: head friction on the cloth {res['rest']['head_friction']}, {res['rest']['rest_kg']} kg "
         f"(head {res['rest']['head_kg']} kg).\n",
         "## Landing (round Y's protocol, its caps)\n", "| seed | rest | hand | all |", "|---|---|---|---|",
         *(f"| {sd} | {v['rest']['lands']}/{v['rest']['n']} | {v['hand']['lands']}/{v['hand']['n']} | "
           f"{v['all']['lands']}/{v['all']['n']} ({v['all']['lands_pct']} %) |" for sd, v in L.items()),
         "\n## Landing per speed\n", "| bridge | V m/s | lands | share of its shots allowing V | misses |",
         "|---|---|---|---|---|",
         *(f"| {br} | {st['V']} | {st['lands']}/{st['n']} ({st['lands_pct']} %) | {st['share_of_shots_pct']} % | "
           f"{st['misses']} |" for br, steps in res["sweep"].items() for st in steps),
         f"\nCaps (the fastest speed at which, and at every slower one, >= 90 % land): {res['caps']}.\n",
         "## Break\n", *(f"- {b['bridge']} from {b['cue']} at {b['V_req']:.2f} m/s: V0 {fmt(b.get('V0'), 3)}, "
                         f"racks {b.get('racks')}" for b in res["break"])]
    return "\n".join(s) + "\n"


def main():
    if "--reachtable" in sys.argv:                   # build skill's reach table (reach_table.npz)
        t = time.perf_counter()
        pct = SK.build_reach_table(log=lambda m: print(m, flush=True))
        print("agreement %", pct, f"({time.perf_counter() - t:.0f} s)")
        return
    if "--caps" in sys.argv:                         # the typical rest's landing, the caps, the break
        caps_main()
        return
    if "--summaryY" in sys.argv:                     # round Y's summary again (with seeds.json, the reach table)
        (OUT_Y / "summary.md").write_text(summary_y(json.loads((OUT_Y / "results.json").read_text())))
        return
    if "--seedsY" in sys.argv:
        seeds_y()
        return
    if "--roundY" in sys.argv:
        round_y()
        return
    if "--oneY" in sys.argv:                          # round Y's determinism check, a fresh process
        print(digest_y(one_y(int(sys.argv[sys.argv.index("--oneY") + 1]))))
        return
    if "--phase1" in sys.argv:
        phase1_main()
        return
    if "--round3" in sys.argv:
        round3()
        return
    if "--summary3" in sys.argv:                     # the summary again from round 3's results.json
        res = json.loads((OUT3 / "results.json").read_text())
        (OUT3 / "summary.md").write_text(summary3(res))
        return
    if "--round2" in sys.argv:
        round2()
        return
    quick = "--quick" in sys.argv
    if "--one" in sys.argv:                          # the determinism check's fresh process
        print(digest(one("hand", REF, REF_PHI, 2.0)))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"stage": "billiards_g1 step 0", "grip": {"hand": ST.GRIP["hand"], "rest": ST.GRIP["rest"],
                                                     "cue_in_hand": ST.CUE_IN_HAND, "palm": ST.PALM},
           "templates": SK.TEMPLATES, "straight": STRAIGHT}
    # (c) build times
    t = time.perf_counter(); ST.World("hand"); res["build_s"] = {"stage_world": round(time.perf_counter() - t, 3)}
    SK.kin_model.cache_clear(); t = time.perf_counter(); SK.kin_model("hand")
    res["build_s"]["kin_model"] = round(time.perf_counter() - t, 3)
    t = time.perf_counter(); SK.cloud.cache_clear(); SK.cloud("hand"); res["build_s"]["reach_cloud"] = round(
        time.perf_counter() - t, 3)
    # (a) the speed sweep and the calibration
    print("(a) speed sweep, hand bridge", flush=True)
    rows, v_max = sweep("hand", SWEEP[2:6] if quick else SWEEP)
    res["sweep"] = {"hand": rows}
    res["v_max"] = {"hand": v_max}
    print("(a) rest bridge", flush=True)
    rest_rows = []
    for V in (1.0, 2.0):
        r = one("rest", {"cue": (0.6, 1.0)}, REF_PHI, V)
        r["V_cmd"] = V
        rest_rows.append(r)
        print(f"  rest V_cmd {V}: {r.get('V0')} dphi {r.get('dphi_deg')} {r.get('infeasible') or ''}", flush=True)
    res["sweep"]["rest"] = rest_rows
    res["v_max"]["rest"] = max((r["V0"] for r in rest_rows if straight(r)), default=None)
    cal = {"hand": calibrate("hand", rows, v_max), "rest": calibrate("rest", rest_rows, res["v_max"]["rest"])}
    SK.CALIBRATION.write_text(json.dumps(cal, indent=1) + "\n")
    res["calibration"] = cal
    # (b) accuracy
    shots, _ = accuracy_shots(v_max or 2.0, quick)
    tab = table_spots()
    res["reach"] = {"table_spots_feasible": len(tab), "table_spots_examples": [[s[0]["cue"], s[1]] for s in tab[:5]],
                    "hand_window_m_body_only": reach_window()}
    print(f"(b) {len(shots)} accuracy shots; table spots the template reaches: {len(tab)}", flush=True)
    acc = []
    for pos, phi, V, a, b in shots:
        r = run_shot(pos, phi, V, a, b)
        r.update(V_req=V, a_req=a, b_req=b, phi_req=phi, cue=list(pos["cue"]))
        acc.append(r)
        print(f"  V {V:.2f} a {a:+.1f} b {b:+.1f} phi {phi:6.1f}: dV {r.get('dV_rel')} dphi {r.get('dphi_deg')} "
              f"da {r.get('da')} db {r.get('db')} {r.get('infeasible') or ''}", flush=True)
    res["accuracy"] = acc
    good = [r for r in acc if r.get("contact")]
    res["accuracy_stats"] = {"n": len(acc), "contact": len(good),
                             "dV_rel": stats([r["dV_rel"] for r in good]),
                             "dphi_deg": stats([r["dphi_deg"] for r in good]),
                             "da": stats([r["da"] for r in good]), "db": stats([r["db"] for r in good]),
                             "theta_deg": stats([r["theta"] for r in good]),
                             "v_lateral": stats([r["v_lateral"] for r in good]),
                             "touches": sum(len(r.get("touched") or []) for r in acc),
                             "falls": sum(1 for r in acc if r.get("fell")),
                             "infeasible": sum(1 for r in acc if "infeasible" in r),
                             "plan_s": stats([r["plan_s"] for r in good]), "run_s": stats([r["run_s"] for r in good])}
    # (c) determinism
    d1, d2 = digest(one("hand", REF, REF_PHI, 2.0)), digest(one("hand", REF, REF_PHI, 2.0))
    d3 = subprocess.run([sys.executable, __file__, "--one"], capture_output=True, text=True).stdout.strip()
    res["determinism"] = {"same_process": d1 == d2, "fresh_process": d1 == d3, "digest": d1}
    print("determinism", res["determinism"], flush=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    figure(OUT / "step0.png", rows, acc)
    (OUT / "summary.md").write_text(summary(res))
    print("wrote", OUT)


def reach_window():
    """Where the body alone could play from: the cue ball's distances from the cushion behind a perpendicular shot at
    which the robot and the bridge clear the table (skill.feasible without the cue)."""
    ok = [round(float(x), 3) for x in np.arange(0.02, 0.8, 0.01)
          if SK.feasible({"cue": (x, 1.0)}, 0.0, "hand", cue=False)]
    return [min(ok), max(ok)] if ok else None


FINDINGS = """
## Findings

- **Stop rule met.** No shot on the table is reachable (below), the rest bridge makes no stroke, and the hand
  bridge's straight stroke ends at about 2.7 m/s, so step 0 stops here.
- **Speed is limited by the feet's friction, not by the motors.** Above ~2.7 m/s the stroke's reaction (the arm and
  the cue accelerate 0.3 m beside the feet) twists the robot on its feet (pelvis yaw 2.8 deg at 2.67 m/s, 4.9 deg at
  3.3 m/s) and the cue swings sideways at the contact (1-1.5 m/s). The motors are not the limit: the feed-forward
  torques stay within 61 % of their limits at a commanded 3 m/s. A brace would help (the bridge hand pressing on the
  cloth or the rail, the body against the rail).
- **Up to 2.7 m/s the stroke is straight.** With the calibrated speed, the speed error has a median of 0.5 % and
  phi a median of 0.04 deg. The spin errors are systematic: a grows with the speed (+0.02 to +0.24), and b is
  +0.26 to +0.48 (the tip about 1 cm high; theta is 4.2 deg against the 6 deg commanded). The cause: the groove's
  contact load bends the right arm by ~0.003 rad, which the 0.75 m from the grip to the tip turns into ~1 cm. A
  correction table per speed would remove most of it; it was not built.
- **Reach: no table shot.** The table is at the G1's waist (shoulder 1.08 m, rail top 0.78 m). Its forearms and
  hands stay at rail height, so standing outside the table the body fits only when the cue ball is at most 0.16 m
  from the cushion behind the shot. There, the cue at 6 deg passes through the rail. It needs about 17 deg, which
  is another posture.
- **Rest bridge:** the robot cannot hold the rest's head on the cue line and still stroke (the stroke path is
  9.3 mm off). Held at its butt, the 1.2 m rest also turns every left-wrist error into a 1.2x larger error at the
  head.
- **How the grip was chosen.** Grips were screened by the right arm's joint rates along a straight stroke. With
  the cue through the fist, the stroke is planar, but the wrist pitch turns at 9 rad per metre of stroke, which caps
  the speed at 1.7 m/s (the wrist motors give full torque only up to 15.3 rad/s). With the cue across the palm and
  the body turned towards the cue line, every joint stays under 4-7 rad/m (speed cap 3.3-3.8 m/s); that is the
  template. With a stiff gain, the 10 ms zero-order-hold targets put about 20 N m of ripple on the 5 N m wrists, so
  the stroking arm runs at low gains with torque feed-forward (stage.run's tau).
"""


def summary(res):
    A = res["accuracy_stats"]
    sw = res["sweep"]["hand"]
    s = ["# billiards_g1 step 0: the G1's stroke\n",
         f"V_max (straight stroke) — hand bridge: **{fmt(res['v_max']['hand'], 2)} m/s**; rest: "
         f"**{fmt(res['v_max']['rest'], 2)} m/s**. Accuracy over {A['contact']}/{A['n']} hand-bridge shots: "
         f"median |dphi| {fmt(A['dphi_deg'] and A['dphi_deg']['median'])} deg (open-floor shots). Table shots the "
         f"hand template reaches: {res['reach']['table_spots_feasible']} (the body alone fits with the cue ball "
         f"{res['reach']['hand_window_m_body_only']} m from the cushion behind the shot; there the cue at "
         f"{SK.TEMPLATES['hand']['theta']} deg cannot clear the rail).\n",
         FINDINGS,
         "## (a) Speed sweep (reference shot on the open floor, hand bridge, no calibration)\n",
         table(sw, [("V cmd", lambda r: fmt(r["V_cmd"], 2)), ("V0", lambda r: fmt(r.get("V0"), 3)),
                    ("dphi °", lambda r: fmt(r.get("dphi_deg"), 3)), ("da", lambda r: fmt(r.get("da"), 3)),
                    ("db", lambda r: fmt(r.get("db"), 3)), ("θ °", lambda r: fmt(r.get("theta"), 2)),
                    ("v lat m/s", lambda r: fmt(r.get("v_lateral"), 3)),
                    ("pelvis yaw Δ °", lambda r: fmt(r.get("pelvis_yaw_change_deg"), 2)),
                    ("straight", lambda r: "yes" if straight(r) else "no"),
                    ("note", lambda r: r.get("infeasible") or (r.get("refused") or {}).get("why", "") or
                     ("" if r.get("contact") else "no contact"))]),
         "\n## (a) Rest bridge\n",
         table(res["sweep"]["rest"], [("V cmd", lambda r: fmt(r["V_cmd"], 2)), ("V0", lambda r: fmt(r.get("V0"), 3)),
                                      ("dphi °", lambda r: fmt(r.get("dphi_deg"), 3)),
                                      ("da", lambda r: fmt(r.get("da"), 3)),
                                      ("address IK mm", lambda r: fmt(r.get("address_ik_mm"), 1)),
                                      ("note", lambda r: r.get("infeasible") or ("" if r.get("contact") else
                                                                                   "no contact"))]),
         "\n## (b) Accuracy (hand bridge: skill.plan, calibrated speed, stage.run)\n",
         table([dict(k=k, **(A[k] or {})) for k in ("dV_rel", "dphi_deg", "da", "db", "theta_deg", "v_lateral")],
               [("error", lambda r: r["k"]), ("median |x|", lambda r: fmt(r.get("median"), 4)),
                ("95th pct", lambda r: fmt(r.get("p95"), 4)), ("max", lambda r: fmt(r.get("max"), 4)),
                ("n", lambda r: fmt(r.get("n")))]),
         f"\nTouches {A['touches']}, falls {A['falls']}, infeasible {A['infeasible']} of {A['n']}. Legacy cue machine "
         "for scale: sigma phi 0.06 deg, speed 2 %, spin 0.01.\n",
         "\n## (c) Cost and determinism\n",
         f"Model builds: stage world {res['build_s']['stage_world']} s, kin model {res['build_s']['kin_model']} s, "
         f"reach cloud {res['build_s']['reach_cloud']} s. Per stroke: plan median "
         f"{fmt(A['plan_s'] and A['plan_s']['median'], 2)} s, "
         f"run median {fmt(A['run_s'] and A['run_s']['median'], 2)} s (machine at load ~30/32). Determinism: "
         f"{res['determinism']}.\n",
         "\n![step0](step0.png)\n"]
    return "\n".join(s)


if __name__ == "__main__":
    main()
