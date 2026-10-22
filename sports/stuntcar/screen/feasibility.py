"""stuntcar: feasibility numbers of the official thruster hardware (10-17): the gas, 0-60 mph, a flat-ground hop over four
cars, hover, a roll from flat ground, the air budget per manoeuvre. In the sport image, repo root:

    python3 sports/stuntcar/screen/feasibility.py [--out FILE.json]

The car is flown by the platform's skills (skills.Platform, every control step), on the flat run-up of a bigair L1
course (no kicker under the car), with the hidden errors, the noise and the wind off (calm): the hardware's own limits.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

import course as C  # noqa: E402
import skills as K  # noqa: E402
import stunt as S  # noqa: E402

MPH60 = 26.8224
ROW = dict(length=10.7, height=1.70)        # four parked cars crosswise (1.85-2.0 m each, 1 m apart), the tallest 1.70 m


def calm():
    S.GAS.update(bias_sd=0.0, noise_sd=0.0, misalign_deg=0.0, reg_scale=(1.0, 1.0))
    S.INS.update(pos_m=0.0, vel_m_s=0.0, att_deg=0.0, rate_deg_s=0.0, tank_bar=0.0)


def new_run(m_air=250.0, seed=1):
    course = C.generate(seed, 1, "bigair")
    rng = np.random.default_rng(0)
    cond = dict(m_air=m_air, T_fill=293.0, wind=(0.0, 0.0), gust=0.0, mu=1.0, y0=0.0, yaw0=0.0)
    run = S.Run(course, 1, cond, np.random.default_rng(1), np.random.default_rng(2), np.random.default_rng(3))
    plat = K.Platform(S.public_spec(course))
    return run, plat, course


def step(run, plat):
    ins = run.ins()
    u, w, st = plat.command(ins, run.k * S.DT)
    run.set_command(u, w, 0.02, st)
    run.step()


def gas_numbers():
    out = {}
    for p_bar in (430, 690):
        out[f"Z_{p_bar}bar"] = round(S.z_air(p_bar * 1e5), 3)
    for m in (250.0, 330.0):
        t = S.Tanks(m, 293.0)
        out[f"fill_{int(m)}kg"] = {c: dict(kg=round(tk.m, 1), bar=round(tk.p / 1e5, 1)) for c, tk in t.by.items()}
    full = S.Tanks.at_pressure(S.P_RATED / 1e5, 293.0)    # the rated 690 bar (a fill above it is refused since 10-18)
    out["fill_690bar"] = {c: dict(kg=round(tk.m, 1), bar=round(tk.p / 1e5, 1)) for c, tk in full.by.items()}
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            tk.m = tk.m0 = mid
            if tk.p > S.P_RATED:
                hi = mid
            else:
                lo = mid
        out.setdefault("at_690bar_kg", {})[c] = round(lo, 1)
    # exhaust speed and flow at the regulated 100 bar, a full tank (Joule-Thomson cooling across the regulator)
    t = S.Tanks(250.0, 293.0)
    th = S.Thrusters(t, np.random.default_rng(0))
    u = np.zeros(S.NN)
    u[S.GROUPS["lift"]] = 1.0
    for _ in range(200):
        F, dm = th.step(u, 1e-3)
    ve = float(F.sum()) / (th.dm_by["flight"] / 1e-3)
    out["exhaust_speed_m_s"] = round(ve, 1)
    out["lift_full"] = dict(thrust_kN=round(float(F.sum()) / 1e3, 1), flow_kg_s=round(th.dm_by["flight"] / 1e-3, 1))
    u = np.zeros(S.NN)
    u[S.GROUPS["main"]] = 1.0
    t = S.Tanks(250.0, 293.0)
    th = S.Thrusters(t, np.random.default_rng(0))
    for _ in range(200):
        F, dm = th.step(u, 1e-3)
    out["main_full"] = dict(thrust_kN=round(float(F.sum()) / 1e3, 1), flow_kg_s=round(th.dm_by["thrust"] / 1e-3, 1))
    # supply limit of each circuit at its fill pressure and at half
    for c in ("thrust", "flight"):
        for frac in (1.0, 0.5):
            tk = S.Tanks(250.0 * frac, 293.0).by[c]
            out.setdefault("supply_kg_s", {})[f"{c}_{int(frac * 100)}%"] = round(
                tk.p * S.GAS["supply_area"] * S.GAM_FN / math.sqrt(S.R_AIR * tk.T), 1)
    return out


def hover():
    """Air per second to hold the car's weight (2.35 t full, lift = weight), at a full and at a half flight tank."""
    out = {}
    for frac in (1.0, 0.5):
        t = S.Tanks(250.0 * frac, 293.0)
        th = S.Thrusters(t, np.random.default_rng(0))
        m = S.CAR["m_dry"] + t.m
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            th2 = S.Thrusters(S.Tanks(250.0 * frac, 293.0), np.random.default_rng(0))
            u = np.zeros(S.NN)
            u[S.GROUPS["lift"]] = mid
            for _ in range(100):
                F, _ = th2.step(u, 1e-3)
            if F.sum() < m * S.G:
                lo = mid
            else:
                hi = mid
        u = np.zeros(S.NN)
        u[S.GROUPS["lift"]] = hi
        for _ in range(100):
            F, dm = th.step(u, 1e-3)
        out[f"flight_tank_{int(frac * 100)}%"] = dict(opening=round(hi, 3), thrust_kN=round(float(F.sum()) / 1e3, 1),
                                                      air_kg_s=round(th.dm_by["flight"] / 1e-3, 1))
    out["hover_s_on_a_full_flight_tank"] = round(S.Tanks(250.0, 293.0).by["flight"].m / out["flight_tank_100%"]["air_kg_s"], 1)
    return out


def zero_to_60(m_air=250.0):
    out = {}
    for mode in ("wheels", "wheels+main", "main"):
        run, plat, course = new_run(m_air)
        plat.request({"type": "drive", "speed": 30.0}, 0.0)
        if "main" in mode:
            plat.request({"type": "main", "duration": 3.0}, 0.0)
        if mode == "main":
            plat.request({"type": "drive", "speed": 0.0}, 0.0)
            plat.speed = None                          # wheels free
        air0 = run.tank.by["thrust"].m
        t60 = None
        for _ in range(400):
            step(run, plat)
            if run.d.qvel[0] >= MPH60:
                t60 = run.k * S.DT
                break
        out[mode] = dict(t_s=t60, main_air_kg=round(air0 - run.tank.by["thrust"].m, 1),
                         thrust_tank_left_kg=round(run.tank.by["thrust"].m, 1))
    return out


def hop(v, tb, roll=None, settle_x=-80.0, m_air=250.0):
    """Flat-ground hop: drive at v, then the corner nozzles full for tb, the landing law (sink 0.8 m/s); optionally a
    roll of `roll` = (turns, duration) after the boost. The row of cars is placed where the car is above it longest."""
    run, plat, course = new_run(m_air)
    plat.request({"type": "drive", "speed": v}, 0.0)
    plat.request({"type": "line", "y": 0.0}, 0.0)
    for _ in range(3000):
        step(run, plat)
        if run.d.qpos[0] > settle_x and abs(run.d.qvel[0] - v) < 0.3:
            break
    t0 = run.k * S.DT
    air0, flight0 = run.tank.m, run.tank.by["flight"].m
    plat.request({"type": "boost", "duration": tb}, t0)
    plat.request({"type": "land", "sink": 0.8, "decel": 0.4}, t0)
    if roll:
        plat.request({"type": "roll", "turns": roll[0], "duration": roll[1]}, t0 + tb + 0.05)
    traj, acc, airborne, touched = [], [], False, None
    vz_prev = run.d.qvel[2]
    roll_acc, phi_end = 0.0, None
    for _ in range(800):
        step(run, plat)
        d = run.d
        tyre, _ = run.contacts()
        roll_acc += float(d.qvel[3]) * S.DT
        a = (d.qvel[2] - vz_prev) / S.DT / S.G + 1.0
        vz_prev = d.qvel[2]
        if not any(tyre):
            airborne = True
        traj.append((float(d.qpos[0]), float(d.qpos[2]), run.k * S.DT))
        if airborne and any(tyre) and touched is None:
            touched = dict(t=run.k * S.DT - t0, x=float(d.qpos[0]), sink=float(d.qvel[2]))
            phi_end = math.degrees(roll_acc)
        if touched is not None:
            acc.append(a)
            if run.k * S.DT - t0 > touched["t"] + 0.6:
                break
    z_rest = S.CAR["h_cg"]
    rise = max(z for _, z, _ in traj) - z_rest
    # the longest stretch with the car's underside (CG - 0.55 m) at least 0.3 m above the row's top
    clear = [x for x, z, _ in traj if z - 0.55 >= ROW["height"] + 0.3]
    span = (max(clear) - min(clear)) if clear else 0.0
    peak = max(acc[:12]) if acc else None
    return dict(fill_kg=m_air, v=v, tb=tb, roll=roll, rise_m=round(rise, 2), clear_span_m=round(span, 1), clears_row=span >= ROW["length"],
                airtime_s=round(touched["t"], 2) if touched else None, touchdown_sink_m_s=round(touched["sink"], 2) if touched else None,
                landing_peak_g=round(peak, 2) if peak else None, air_used_kg=round(air0 - run.tank.m, 1),
                flight_tank_left_kg=round(run.tank.by["flight"].m, 1), turns=round((phi_end or 0.0) / 360.0, 2) if roll else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    calm()
    out = dict(gas=gas_numbers(), hover=hover())
    # fills: 250 kg as stated on stage (both tanks ~422 bar) and both tanks at the rated 690 bar (~330 kg)
    for fill in (250.0, 330.0):
        key = f"fill_{int(fill)}"
        r = out[key] = dict(zero_to_60=zero_to_60(fill))
        hops = [hop(v, tb, m_air=fill) for v in (12.0, 16.0, 20.0) for tb in (0.3, 0.4, 0.5, 0.6)]
        r["hops"] = hops
        good = [h for h in hops if h["clears_row"]]
        r["hop_best"] = min(good, key=lambda h: h["air_used_kg"]) if good else None
        r["rolls"] = [hop(16.0, tb, roll=(1.0, dur), m_air=fill) for tb in (0.4, 0.45, 0.5, 0.6) for dur in (1.2, 1.4)]
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
