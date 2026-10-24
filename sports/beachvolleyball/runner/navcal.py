"""The navigator's model of the runner (runner.py WALKING, LAG, ACCEL), calibrated in the match's world: one robot of
the platform's alone (world.py World, no looks; World.give for the runner) walks to a goal by the world's navigation
(a walk_plan goal: navigate.py Navigator), facing +x all the way (hold_face, as a receiver facing the net), from
standing, DISTS away in DIRS. Per dash: the time until within 20 and 10 cm and until there (within navigate.ARRIVED,
stopped: the navigator done), the overshoot past the goal, a fall. The robot starts at x = X0, in its own half
(revision 15's net, 1.56 m, bottom 0.56 m, stands at x = 0 and stops a robot placed there; the dashes measure
relative motion only).

    python3 navcal.py dash [--walker runner|falcon] [--accel A] [--lag F,B,S] [--jobs N] [--out OUT.json]
    python3 navcal.py fit OUT.json        the lags (and vy_gain) whose first-order model (navigate.rows) follows the
                                          logged dashes best

Run in the sport's directory with the repository on the path (PYTHONPATH=../..:../../framework)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2]), str(HERE.parents[2] / "framework")]   # the sport first:
                                                     # `runner` is then the package (runner.runner)

DISTS = (1.0, 2.0, 4.0)
DIRS = (0.0, 45.0, 90.0, -90.0, 135.0, 180.0)        # deg from +x (the way the robot faces)
T_MAX = 15.0                                         # s
X0 = -5.0                                            # m: the start (a 4 m dash forward ends at x = -1, short of the net)


def dash(job) -> dict:
    """One dash (dist m towards ang deg) by `walker` with the runner's model overridden by `model` (accel, lag)."""
    dist, ang, walker, model = job
    import navigate as NV
    import plugin as PL
    import world as WD
    from runner import runner as RN
    for k, v in model.items():                       # the candidate model (navcal's own process)
        if k == "lag":
            RN.LAG = tuple(v)
        elif k == "accel":
            RN.WALKING = dict(RN.WALKING, accel_m_s2=v)
            RN.ACCEL = (v, v, 2 * v)
        elif k == "cap":                             # forward, backward, sideways, turn
            RN.CAP = tuple(v)
            RN.WALKING = dict(RN.WALKING, vx_max_m_s=v[0], vx_back_max_m_s=v[1], vy_max_m_s=v[2], wz_max_rad_s=v[3])
        else:
            RN.WALKING = dict(RN.WALKING, **{k: v})
    w = WD.World(PL.S, [0.0, 0.0, 0.0], [], looks=False, n=1)
    if walker == "runner":
        w.give(0, WD.RUNNER)
    w.place(0, X0, 0.0, 0.0)
    for _ in range(30):                              # settle on its feet (the match's 0.3 s)
        w.step()
    p0 = w.ground_xy(0)
    goal = p0 + dist * np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    w.command(0, {"type": "walk_plan", "goal": [float(goal[0]), float(goal[1]), None], "face": 0.0,
                  "hold_face": True})
    u = (goal - p0) / dist
    out = {"dist": dist, "ang": ang, "walker": walker, "model": model, "within": {}, "there_s": None,
           "overshoot_m": 0.0, "fell_s": None, "trace": []}
    for k in range(int(T_MAX * NV.RATE)):
        cmd = [float(x) for x in w.arbs[0].cmd]
        w.step()
        t = (k + 1) / NV.RATE
        st = w.robot_state(0)
        p = np.array([st["x"], st["y"]])
        out["trace"].append([round(t, 2), *(round(x, 4) for x in (st["x"], st["y"], st["yaw"], st["vx"], st["vy"])),
                             *(round(x, 4) for x in cmd)])
        if w.fallen(0):
            out["fell_s"] = t
            break
        e = float(np.linalg.norm(p - goal))
        out["overshoot_m"] = max(out["overshoot_m"], float((p - goal) @ u))
        for r in ("0.2", "0.1"):
            if e < float(r) and r not in out["within"]:
                out["within"][r] = t
        if out["there_s"] is None and w.goals[0] is not None and w.goals[0].done:
            out["there_s"] = t
        if out["there_s"] is not None and t > out["there_s"] + 1.0:
            break
    out["end_err_m"] = float(np.linalg.norm(w.ground_xy(0) - goal))
    return out


def summary(rows) -> dict:
    """Per distance: the median over the directions of the time to 20 cm and until there; the worst overshoot."""
    out = {}
    for d in DISTS:
        r = [x for x in rows if x["dist"] == d]
        t20 = [x["within"].get("0.2", math.inf) for x in r]
        there = [x["there_s"] if x["there_s"] is not None else math.inf for x in r]
        out[d] = {"t20_median": float(np.median(t20)), "t20_max": float(max(t20)),
                  "there_median": float(np.median(there)), "there_max": float(max(there)),
                  "overshoot_max": round(max(x["overshoot_m"] for x in r), 3),
                  "falls": sum(x["fell_s"] is not None for x in r)}
    return out


def axis_err(trace, axis, up, down, gain=1.0, horizon=100, every=25) -> float:
    """Mean squared error (m^2) of the navigator's first-order model (navigate.rows) along one axis of the robot's
    frame (0: forwards, the lag `up` while the command is ahead of the speed and `down` else; 1: sideways, at `gain` of
    the command, the lag `up`), predicting `horizon` control steps ahead from every `every`-th step of a logged dash
    (its position and speed then, the speed averaged over 0.1 s: the gait sways), driven by the logged commands (as
    the planner predicts a walk: navigate.rows)."""
    a = np.array(trace)
    h = a[0, 3]                                      # hold_face: the frame stays the start's
    c, s = math.cos(h), math.sin(h)
    pos = (a[:, 1] - a[0, 1]) * c + (a[:, 2] - a[0, 2]) * s if axis == 0 else \
        -(a[:, 1] - a[0, 1]) * s + (a[:, 2] - a[0, 2]) * c
    vel = a[:, 4] * c + a[:, 5] * s if axis == 0 else -a[:, 4] * s + a[:, 5] * c
    err, n = 0.0, 0
    for i in range(0, len(a) - horizon, every):
        p, v = pos[i], float(np.mean(vel[max(0, i - 5):i + 5]))
        for k in range(i, i + horizon):
            b = a[k, 6 + axis] * gain
            v += (b - v) / ((up if b > v or axis else down) * 100)
            p += v / 100
        err, n = err + (p - pos[i + horizon]) ** 2, n + 1
    return err / max(n, 1)


def fit(rows) -> dict:
    """The lags (s) and the sideways gain whose model follows the dashes best (each axis on the dashes along it)."""
    runner = [r for r in rows if r["fell_s"] is None]
    grid = np.round(np.arange(0.1, 0.81, 0.05), 2)
    fx = min((sum(axis_err(r["trace"], 0, u, d) for r in runner if r["ang"] in (0.0, 45.0, 135.0, 180.0)), u, d)
             for u in grid for d in grid)
    fy = min((sum(axis_err(r["trace"], 1, u, u, g) for r in runner if r["ang"] in (45.0, 90.0, -90.0, 135.0)), u, g)
             for u in grid for g in (0.8, 0.85, 0.9, 0.93, 0.96, 1.0, 1.05))
    return {"lag": [float(fx[1]), float(fx[2]), float(fy[1])], "vy_gain": fy[2],
            "rms_1s_x_m": round(math.sqrt(fx[0] / 4 / len(DISTS)), 3),
            "rms_1s_y_m": round(math.sqrt(fy[0] / 4 / len(DISTS)), 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["dash", "fit"])
    p.add_argument("file", nargs="?")
    p.add_argument("--walker", default="runner", choices=["runner", "falcon"])
    p.add_argument("--accel", type=float)
    p.add_argument("--lag")
    p.add_argument("--cap", help="forward,backward,sideways,turn")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "fit":
        print(json.dumps(fit(json.loads(Path(a.file).read_text())["rows"])))
        return
    model = {**({"accel": a.accel} if a.accel else {}), **({"lag": [float(x) for x in a.lag.split(",")]} if a.lag else {}),
             **({"cap": [float(x) for x in a.cap.split(",")]} if a.cap else {})}
    jobs = [(d, ang, a.walker, model) for d in DISTS for ang in DIRS]
    with Pool(a.jobs) as pool:
        rows = pool.map(dash, jobs, chunksize=1)
    print(json.dumps({"walker": a.walker, "model": model, "summary": summary(rows)}))
    if a.out:
        Path(a.out).write_text(json.dumps({"walker": a.walker, "model": model, "rows": rows}))


if __name__ == "__main__":
    main()
