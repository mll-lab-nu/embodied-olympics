"""Sim-to-sim parity: the same open-loop RobotCommand sequences (scenarios.py) in the official world and in the twin.

    python3 -m ssltwin.parity official OUT.json [--noise]        # the match's python: MuJoCo world (no torch)
    /opt/train/bin/python -m ssltwin.parity twin OUT.json REF.json # the twin, then the comparison table

Recorded per control step: robot poses and velocities, the ball's position and velocity, the beam, the grip.
Compared: the robots' and the ball's position errors (RMS and final), the ball's speed after kicks, when the ball
stops, kicks / catches / losses of the ball (event times). Kick noise is off in both by default (--noise: on).
"""
from __future__ import annotations

import json
import math
import sys
import time

from . import params as P
from . import scenarios as SC


def run_official(out, noise=False):
    from .official import OfficialWorld
    p = P.load()
    res = {}
    for sc in SC.scenarios(p.x_ball_rest):
        t0 = time.time()
        ow = OfficialWorld(sc["n_blue"], sc["n_yellow"], seed=0, kick_noise=noise)
        ow.set_robots(sc["robots"])
        bx, by, bz, vx, vy, vz = sc["ball"]
        ow.set_ball(bx, by, bz, (vx, vy, vz))
        rec = []
        for k in range(sc["steps"]):
            ow.command(sc["cmd"](k))
            ow.step()
            s = ow.state()
            rec.append(dict(rob=s["robots"].round(6).tolist(), rv=s["robot_vel"].round(5).tolist(),
                            ball=s["ball"].round(6).tolist(), bv=s["ball_vel"].round(5).tolist(), beam=s["beam"],
                            grip=s["grip"]))
        res[sc["name"]] = dict(what=sc["what"], rec=rec, wall_s=round(time.time() - t0, 3))
        print(sc["name"], res[sc["name"]]["wall_s"], file=sys.stderr, flush=True)
    json.dump(res, open(out, "w"))


def run_twin(out, ref_path=None, noise=False, device="cpu", params=None):
    res = twin_records(params or P.load(), noise=noise, device=device)
    json.dump(res, open(out, "w"))
    if ref_path:
        rows = compare(json.load(open(ref_path)), res)
        json.dump(rows, open(out.replace(".json", "_table.json"), "w"), indent=1)
        print(table(rows))
    return res


def twin_records(p, names=None, noise=False, device="cpu"):
    import torch
    from .world import TwinWorld
    res = {}
    for sc in SC.scenarios(p.x_ball_rest):
        if names is not None and sc["name"] not in names:
            continue
        t0 = time.time()
        nb, ny = sc["n_blue"], sc["n_yellow"]
        w = TwinWorld(1, nb, ny, device=device, dtype=torch.float64, seed=0, kick_noise=noise, params=p)
        e = torch.tensor([0], device=w.device)
        w.set_robots(e, torch.tensor([sc["robots"]], dtype=torch.float64))
        bx, by, bz, vx, vy, vz = sc["ball"]
        w.set_ball(e, torch.tensor([[bx, by, p.ball_r if bz is None else bz]], dtype=torch.float64),
                   torch.tensor([[vx, vy, vz]], dtype=torch.float64),
                   roll_vel=None if bz is None else torch.zeros(1, 2, dtype=torch.float64))
        R = nb + ny
        rec = []
        for k in range(sc["steps"]):
            cmds = sc["cmd"](k)
            send = torch.tensor([[c is not None for c in cmds]])
            vals = torch.tensor([[list(c) if c is not None else [0.0] * 6 for c in cmds]], dtype=torch.float64)
            w.command(send, *(vals[..., i] for i in range(6)))
            w.step()
            vw = w.robot_vel_world()
            rob = torch.cat([w.rp, w.ryaw.unsqueeze(-1)], -1)[0]
            c, s = torch.cos(w.ryaw[0]), torch.sin(w.ryaw[0])
            d = w.bp[0, None, :2] - w.rp[0]
            bxr, byr = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
            rr = math.sqrt(max(0.0, p.ball_r ** 2 - (float(w.bp[0, 2]) - p.beam_h) ** 2))
            beam = ((byr.abs() < p.cavity_hw) & ((bxr - p.beam_x).abs() < rr)).tolist()
            rec.append(dict(rob=rob.tolist(), rv=torch.cat([vw[0], w.aw[0].unsqueeze(-1)], -1).tolist(),
                            ball=w.bp[0].tolist(), bv=w.bv[0].tolist(), beam=beam, grip=w.grip[0].tolist()))
        res[sc["name"]] = dict(what=sc["what"], rec=rec, wall_s=round(time.time() - t0, 3))
    return res


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _first(seq, pred):
    for i, x in enumerate(seq):
        if pred(x):
            return i
    return None


def compare(ref, twin):
    rows = []
    for name, R in ref.items():
        if name not in twin:
            continue
        T = twin[name]
        a, b = R["rec"], T["rec"]
        n = min(len(a), len(b))
        nr = len(a[0]["rob"])
        rp = [max(math.hypot(a[k]["rob"][i][0] - b[k]["rob"][i][0], a[k]["rob"][i][1] - b[k]["rob"][i][1])
                  for i in range(nr)) for k in range(n)]
        ry = [max(abs(_wrap(a[k]["rob"][i][2] - b[k]["rob"][i][2])) for i in range(nr)) for k in range(n)]
        bp = [math.hypot(a[k]["ball"][0] - b[k]["ball"][0], a[k]["ball"][1] - b[k]["ball"][1]) for k in range(n)]
        bz = [abs(a[k]["ball"][2] - b[k]["ball"][2]) for k in range(n)]
        sp = lambda r: math.hypot(r["bv"][0], r["bv"][1])  # noqa: E731
        # ball events: the peak speed after a kick, the time the ball stops, the first beam / grip
        peak_a, peak_b = max(sp(r) for r in a[:n]), max(sp(r) for r in b[:n])
        stop_a = _first(a[:n], lambda r: sp(r) < 0.02 and r is not a[0])
        stop_b = _first(b[:n], lambda r: sp(r) < 0.02 and r is not b[0])
        grip_a = _first(a[:n], lambda r: any(r["grip"]))
        grip_b = _first(b[:n], lambda r: any(r["grip"]))
        zmax_a, zmax_b = max(r["ball"][2] for r in a[:n]), max(r["ball"][2] for r in b[:n])
        rows.append(dict(
            name=name, what=R["what"], steps=n,
            robot_pos_rms_m=round(math.sqrt(sum(x * x for x in rp) / n), 4), robot_pos_final_m=round(rp[-1], 4),
            robot_pos_max_m=round(max(rp), 4), robot_yaw_max_rad=round(max(ry), 4),
            ball_pos_rms_m=round(math.sqrt(sum(x * x for x in bp) / n), 4), ball_pos_final_m=round(bp[-1], 4),
            ball_z_max_err_m=round(max(bz), 4), ball_peak_speed=[round(peak_a, 3), round(peak_b, 3)],
            ball_zmax=[round(zmax_a, 4), round(zmax_b, 4)],
            ball_stop_s=[None if stop_a is None else round(0.01 * (stop_a + 1), 2),
                         None if stop_b is None else round(0.01 * (stop_b + 1), 2)],
            grip_first_s=[None if grip_a is None else round(0.01 * (grip_a + 1), 2),
                          None if grip_b is None else round(0.01 * (grip_b + 1), 2)],
            grip_steps=[sum(1 for r in a[:n] if any(r["grip"])), sum(1 for r in b[:n] if any(r["grip"]))],
            final_ball=[[round(x, 3) for x in a[n - 1]["ball"]], [round(x, 3) for x in b[n - 1]["ball"]]],
            final_robot=[[round(x, 3) for x in a[n - 1]["rob"][0]], [round(x, 3) for x in b[n - 1]["rob"][0]]],
            wall_s=[R["wall_s"], T["wall_s"]]))
    return rows


def table(rows):
    h = ("| scenario | robot pos RMS / final (m) | yaw max (rad) | ball pos RMS / final (m) | ball peak speed off / twin "
         "| ball stops off / twin (s) | grip steps off / twin |\n|---|---|---|---|---|---|---|")
    out = [h]
    for r in rows:
        out.append(f"| {r['name']} | {r['robot_pos_rms_m']} / {r['robot_pos_final_m']} | {r['robot_yaw_max_rad']} | "
                   f"{r['ball_pos_rms_m']} / {r['ball_pos_final_m']} | {r['ball_peak_speed'][0]} / "
                   f"{r['ball_peak_speed'][1]} | {r['ball_stop_s'][0]} / {r['ball_stop_s'][1]} | "
                   f"{r['grip_steps'][0]} / {r['grip_steps'][1]} |")
    return "\n".join(out)


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    noise = "--noise" in sys.argv
    if mode == "official":
        run_official(out, noise)
    else:
        ref = next((a for a in sys.argv[3:] if not a.startswith("--")), None)
        run_twin(out, ref, noise)
