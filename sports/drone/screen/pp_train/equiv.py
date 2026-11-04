"""Open-loop equivalence: race.Race (MuJoCo CPU) vs dronevec.Physics (torch) with the same acro commands and gusts.

A simple geometric controller flies race.Race closed-loop (figure-eight waypoints at speed, decisions every 3 control
steps, effect 3 steps later, duration 0.05 s: the peer protocol); its commands and the per-step gusts are recorded
and replayed open-loop in the vectorised physics. Prints the position / velocity / attitude / rotor / battery errors
over the horizon."""
import json
import math
import sys

import numpy as np
import torch

import race as R
import dronevec as DV


def ctrl(st, target, vt):
    """Acro command toward a target point with feed-forward velocity (truth state)."""
    p, v = np.array(st["position"]), np.array(st["velocity"])
    q = np.array(st["quaternion_wxyz"])
    w, x, y, z = q
    Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    a = 2.0 * (target - p) + 2.5 * (vt - v) + np.array([0, 0, R.G])
    a[2] = max(a[2], 2.0)
    n = np.linalg.norm(a)
    if n > 35:
        a *= 35 / n
    zb = a / np.linalg.norm(a)
    err = np.cross(Rm[:, 2], zb)
    rates = 12.0 * (Rm.T @ err)
    rates[2] = 1.5 * (-math.atan2(Rm[1, 0], Rm[0, 0]) * 0.0)
    rates = np.clip(rates, -R.RATE_MAX + 1e-6, R.RATE_MAX - 1e-6)
    thr_n = R.M * float(np.linalg.norm(a)) * max(0.3, float(Rm[:, 2] @ zb))
    vtm = st["battery_v"]
    full = 4 * R.K_F * (R.VEHICLE["rotor_speed_max_rad_s"] * vtm / R.VEHICLE["v_ref_V"]) ** 2
    thr = float(np.clip(math.sqrt(thr_n / full), 0.0, 1.0))
    return {"throttle": thr, "rates": [float(r) for r in rates], "duration": DV.CMD_DURATION}


def fly_race(seed, level, steps, speed, wind_level=None):
    r = R.Race(seed, level, 1)
    start = r.crafts["A"].start.copy()
    centre = np.array([20.0, 0.0, 6.9])
    if wind_level:
        r.cfg = R.LEVELS[wind_level]
    pending, log, gusts, cmds = None, [], [], []
    for k in range(steps):
        if k % DV.D_STEPS == 0:
            if pending is not None:
                r.act(pending)
                cmds.append((k, pending))
            st = r.status(truth=True)["robot"]
            t = k * R.DT
            om = speed / 9.0
            tgt = centre + np.array([14 * math.sin(om * t), 8 * math.sin(2 * om * t), 0.3 * math.sin(0.7 * t)])
            vt = np.array([14 * om * math.cos(om * t), 16 * om * math.cos(2 * om * t), 0.21 * math.cos(0.7 * t)])
            if t < 1.0:
                tgt = start + (tgt - start) * t
            pending = ctrl(st, tgt, vt)
        r.step()
        gusts.append(r.gust.copy())
        c = r.crafts["A"]
        log.append(np.r_[c.pos(), c.vel(), r.data.qpos[c.qa + 3:c.qa + 7], r.data.qvel[c.va + 3:c.va + 6],
                         c.omega, c.v_term, c.soc])
        if r.done:
            break
    return r, np.array(log), np.array(gusts), cmds


def replay(r, gusts, cmds, n_steps, dt=torch.float64):
    ph = DV.Physics(1, "cpu", dt)
    c = r.crafts["A"]
    ph.pos[0] = torch.as_tensor(c.start, dtype=dt)
    ph.init_hover(torch.tensor([0]))
    ph.wind_phase[0] = torch.as_tensor(r.wind_phase, dtype=dt)
    ph.wind_amp[0] = r.cfg["wind"]
    ph.gust_sigma[0] = r.cfg["gust"]
    thr = ph.duty[0, 0].clone().reshape(1)
    rates = torch.zeros(1, 3, dtype=dt)
    until = 0
    cm = dict(cmds)
    out = []
    for k in range(n_steps):
        if k in cm:
            a = cm[k]
            thr = torch.tensor([a["throttle"]], dtype=dt)
            rates = torch.tensor([a["rates"]], dtype=dt)
            until = k + max(1, math.ceil(a["duration"] / R.DT - 1e-9))
        ph.gust = torch.as_tensor(gusts[k], dtype=dt)[None]
        rr = rates if k < until else torch.zeros_like(rates)
        for _ in range(DV.SUB):
            ph.substep(thr, rr)
        out.append(torch.cat([ph.pos[0], ph.vel[0], ph.quat[0], ph.w[0], ph.omega[0], ph.v_term, ph.soc]).numpy())
    return np.array(out)


def qerr(a, b):
    d = np.abs((a * b).sum(-1)).clip(0, 1)
    return np.degrees(2 * np.arccos(d))


if __name__ == "__main__":
    res = []
    for seed, level, steps, speed, wl in [(11, 1, 3000, 12.0, None), (11, 1, 3000, 16.0, 2), (11, 1, 3000, 20.0, 3), (21, 1, 6000, 8.0, 3)]:
        r, log, gusts, cmds = fly_race(seed, level, steps, speed, wl)
        n = len(log) - (1 if r.done else 0)
        for dt in (torch.float64, torch.float32):
            rep = replay(r, gusts, cmds, n, dt)
            row = dict(seed=seed, level=level, wind_level=wl or level, steps=n, end=r.crafts["A"].reason, dtype=str(dt).split(".")[-1],
                       vmax=round(float(np.linalg.norm(log[:, 3:6], axis=1).max()), 1))
            for T in (100, 500, 1000, 3000, n):
                T = min(T, n)
                e = rep[:T] - log[:T]
                row[f"pos_{T}"] = float(np.linalg.norm(e[:, :3], axis=1).max())
                row[f"vel_{T}"] = float(np.linalg.norm(e[:, 3:6], axis=1).max())
                row[f"att_deg_{T}"] = float(qerr(rep[:T, 6:10], log[:T, 6:10]).max())
                row[f"rotor_{T}"] = float(np.abs(e[:, 13:17]).max())
                row[f"vbat_{T}"] = float(np.abs(e[:, 17]).max())
            res.append(row)
            print(json.dumps(row), flush=True)
    if len(sys.argv) > 1:
        json.dump(res, open(sys.argv[1], "w"), indent=1)
