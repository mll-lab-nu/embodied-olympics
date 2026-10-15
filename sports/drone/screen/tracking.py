"""The platform's fly controller (flyskill.FlyController) on the toolkit's vehicle model (seat/lib/quad_model.py, the
simulator's free flight to < 1e-5 m): velocity steps from hover, turns at speed, climbs. The basis of the fly limit
(docs/screening/drone.md section 4). Run in the sport's image from the repository root:

    python3 sports/drone/screen/tracking.py
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "sports/drone"), str(ROOT / "sports/drone/seat/lib")]
import numpy as np  # noqa: E402

import flyskill as F  # noqa: E402
import plugin as P  # noqa: E402
import quad_model as QM  # noqa: E402

SPEC = P.skill_spec()


def state(q, k):
    return {"step": k, "robot": {"position": q.pos.tolist(), "quaternion_wxyz": q.quat.tolist(),
                                 "velocity": q.vel.tolist(), "angular_velocity_body": q.omega_body.tolist(),
                                 "battery_v": q.v_term, "rotor_speed_rad_s": q.rotor.tolist()}}


def fly(targets, T, z0=3.0):
    """targets(t) -> (vx, vy, vz); a fly call every 0.1 s (held 0.3 s), step() every 20 ms, as the high level."""
    q = QM.Quad(SPEC)
    q.pos = np.array([0.0, 0.0, z0])
    c = F.FlyController(SPEC)
    rows, cmd = [], None
    for k in range(int(T / 0.01)):
        st = state(q, k)
        if k % 10 == 0:
            cmd = c.fly(*targets(k * 0.01), 0.0, 0.3, st)
        elif k % 2 == 0:
            cmd = c.step(st)
        q.step(cmd["throttle"], cmd["rates"])
        R = QM.quat_matrix(q.quat)
        rows.append((k * 0.01, *q.vel, q.pos[2], math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))))
    return np.array(rows)


def step_from_hover(V, T=8.0):
    a = fly(lambda t: (V, 0.0, 0.0), T)
    t90 = next((r[0] for r in a if r[1] >= 0.9 * V), None)
    last = a[a[:, 0] >= T - 2]
    return dict(test="step", V=V, t90_s=t90, v_end=round(float(last[:, 1].mean()), 2),
                err_end=round(float(abs(last[:, 1] - V).mean()), 3), alt_dev_m=round(float(abs(a[:, 4] - 3).max()), 2),
                tilt_max_deg=round(float(a[:, 5].max()), 1))


def turn(V, angle):
    T1 = 2.5 + V / 6
    d2 = np.array([0.0, 1.0]) if angle == 90 else np.array([-1.0, 0.0])
    a = fly(lambda t: (V, 0.0, 0.0) if t < T1 else (*(V * d2), 0.0), T1 + 6.0, z0=4.0)
    after = a[a[:, 0] >= T1]
    along = after[:, 1:3] @ d2
    t90 = next((r[0] - T1 for r, al in zip(after, along) if al >= 0.9 * V), None)
    acc = np.linalg.norm(np.diff(after[:, 1:3], axis=0), axis=1) / 0.01
    return dict(test="turn", V=V, angle_deg=angle, t90_s=None if t90 is None else round(t90, 2),
                peak_acc=round(float(acc.max()), 1), alt_loss_m=round(float(4.0 - a[:, 4].min()), 2))


def climb(vz, T=6.0):
    a = fly(lambda t: (0.0, 0.0, vz), T)
    last = a[a[:, 0] >= T - 2]
    return dict(test="climb", vz=vz, err_end=round(float(abs(last[:, 3] - vz).mean()), 3))


if __name__ == "__main__":
    for V in (8, 12, 16, 20, 24, 26, 28):
        print(json.dumps(step_from_hover(V)), flush=True)
    for V in (8, 12, 16, 20):
        for ang in (90, 180):
            print(json.dumps(turn(V, ang)), flush=True)
    for vz in (3, 5, -3, -5):
        print(json.dumps(climb(vz)), flush=True)
