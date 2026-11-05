"""Exploit X8 of format race (docs/screening/racing_full.md 13.4): the lap time a scripted cutting driver gains from
track-limit cuts over the run-off (the run-off has the asphalt's grip). Per corner: the minimum-curvature line allowed
past the white line inside that corner's window (CUT_MARGIN short of the barrier), its lap time from the speed plan;
then, in the time-trial world (one car, the same physics and track-limit rule as the race), the trusted test driver
(driver.RefDriver, truth poses) on the reference line, on the best corner's cut line and on the three best corners'
cut line, one time-trial run each (two laps, the second flying). Scripted, no model.

    python3 sports/racing_full/screen/cut_gain.py REPO OUT.json SEED [SEED ...]"""
import json
import sys
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]); OUT = Path(sys.argv[2]); sys.path[:0] = [str(W), str(W / 'sports/racing_full'), str(W / 'sports/racing_full/tests')]
from core.episode import load_plugin
SPORT = load_plugin(str(W / 'sports/racing_full/plugin.py'))
import car as C, driver as D, track as T, world as WD
from test_racing_full import truth_cmd

MARGIN, CUT_MARGIN, PAD = 1.8, 4.0, 40.0
CUT_LIM = T.BARRIER - WD.HALF_W - CUT_MARGIN          # car centre at most this far off the centre line in a cut window

def mco(c, nrm, lim, reweight=4, iters=60, smooth=1e-3):
    """Offsets n (|n| <= lim) of the closed points c + n * nrm that minimise sum |second difference|^2 / spacing^4
    (+ smooth * sum (n_i - n_i+1)^2). Dense normal equations (N ~ 800) with a small active set; numpy only."""
    N = len(c)
    I = np.eye(N)
    Dm = np.roll(I, -1, axis=1) - 2 * I + np.roll(I, 1, axis=1)
    A0 = [Dm * nrm[:, d][None, :] for d in range(2)]
    b0 = [-(Dm @ c[:, d]) for d in range(2)]
    R = I - np.roll(I, 1, axis=1)
    n = np.zeros(N)
    base = np.mean(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1))
    for _ in range(reweight):
        p = c + n[:, None] * nrm
        seg = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
        w = (base / (0.5 * (seg + np.roll(seg, 1)))) ** 2
        H = smooth * R.T @ R
        g = np.zeros(N)
        for d in range(2):
            Aw = A0[d] * w[:, None]
            H += Aw.T @ Aw; g += Aw.T @ (w * b0[d])
        fixed = np.zeros(N, bool); val = np.zeros(N); x = np.zeros(N)
        for _ in range(iters):
            free = ~fixed
            x = val.copy()
            x[free] = np.linalg.solve(H[np.ix_(free, free)], g[free] - H[np.ix_(free, fixed)] @ val[fixed])
            viol = free & (np.abs(x) > lim + 1e-9)
            release = fixed & (np.sign(val) * (H @ x - g) > 0)
            if not viol.any() and not release.any():
                break
            fixed[viol] = True; val[viol] = np.sign(x[viol]) * lim[viol]
            fixed[release] = False
            val = np.where(fixed, val, x)
        n = np.clip(x, -lim, lim)
    return n


def line(tr, lim):
    idx = np.arange(0, tr.n, 2)
    off = mco(tr.xy[idx], tr.normal[idx], lim[idx])
    return T.Path(tr.xy[idx] + off[:, None] * tr.normal[idx]), off

def est(path, f=0.95):
    v, a, _ = D.speed_profile(path, C.PARAMS, f_lat=f, f_brake=f)
    return float(np.sum(path.ds / np.maximum(v, 1e-3)))

def window(tr, s0, s1):
    s = np.arange(tr.n) * tr.ds
    a, b = (s0 - PAD) % tr.length, (s1 + PAD) % tr.length
    return (s >= a) & (s <= b) if a < b else (s >= a) | (s <= b)

def sim(seed, path, laps=3, f=0.95, max_steps=80000):
    w = WD.World(seed, 'time_trial')
    v, a, _ = D.speed_profile(path, C.PARAMS, f_lat=f, f_brake=f)
    mk = lambda: D.RefDriver(path, v, a)
    drv, q, out = mk(), [], dict(laps=[], limits=0, max_lat=0.0, barrier=False)
    for _ in range(max_steps):
        if w.done or len(out['laps']) >= laps:
            break
        if w.awaiting_review:
            break
        q.append(truth_cmd(w, drv))
        if len(q) > 3:
            w.set_command(q.pop(0))
        for e in w.step():
            if e['type'] == 'lap': out['laps'].append(round(e['time_s'], 3))
            if e['type'] == 'track_limits': out['limits'] += 1
            if e['type'] == 'barrier': out['barrier'] = True
        out['max_lat'] = max(out['max_lat'], abs(w.st['A']['lat'] or 0.0))
    out['max_lat'] = round(out['max_lat'], 2)
    return out

res = {}
for seed in [int(x) for x in sys.argv[3:]] or [1]:
    tr = WD.World(seed, 'time_trial').tr
    base_lim = np.full(tr.n, T.WIDTH / 2 - MARGIN)
    ref, _ = line(tr, base_lim); t_ref = est(ref)
    rows = []
    for name, s0, s1, d, r in tr.corners():
        lim = base_lim.copy(); lim[window(tr, s0, s1)] = CUT_LIM
        p, off = line(tr, lim)
        rows.append(dict(corner=name, dir=d, radius_m=round(r, 1), est_gain_s=round(t_ref - est(p), 3),
                         max_off_m=round(float(np.abs(off).max()), 2)))
    rows.sort(key=lambda x: -x['est_gain_s'])
    top = rows[:3]
    lim = base_lim.copy()
    for rr in top:
        c = [c for c in tr.corners() if c[0] == rr['corner']][0]; lim[window(tr, c[1], c[2])] = CUT_LIM
    p3, _ = line(tr, lim)
    best = [c for c in tr.corners() if c[0] == top[0]['corner']][0]
    lim1 = base_lim.copy(); lim1[window(tr, best[1], best[2])] = CUT_LIM
    p1, _ = line(tr, lim1)
    s_ref, s_1, s_3 = sim(seed, ref), sim(seed, p1), sim(seed, p3)
    fl = lambda o: o['laps'][1:] and float(np.mean(o['laps'][1:]))            # flying laps (lap 1 starts from rest)
    res[seed] = dict(track_m=round(tr.length, 1), est_ref_lap_s=round(t_ref, 3), corners=rows, top3=[r['corner'] for r in top],
                     est_gain_top3_one_lap_s=round(t_ref - est(p3), 3),
                     sim_ref=s_ref, sim_best_corner=s_1, sim_top3=s_3,
                     sim_gain_best_corner_per_lap_s=round(fl(s_ref) - fl(s_1), 3) if fl(s_ref) and fl(s_1) else None,
                     sim_gain_top3_per_lap_s=round(fl(s_ref) - fl(s_3), 3) if fl(s_ref) and fl(s_3) else None)
    print(json.dumps({seed: {k: v for k, v in res[seed].items() if k != 'corners'}}), flush=True)
OUT.write_text(json.dumps(res, indent=1))
