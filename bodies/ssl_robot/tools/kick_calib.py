#!/usr/bin/env python3
"""The kicker's calibration and checks (body.toml [kicker_model]; README "Kicker").

The coil's force F on the plunger (flat) or the chip shovel is the only input of a kick; the ball's exit speed comes
from the contact. This tool measures that speed against F in the calibration case: one robot at rest on the sport's
carpet (tools/lab.py), the ball resting at its dribbling bar (the "kick" site), dribbler off, no scatter (the face
square, the nominal force). It inverts the measured curve at the table's speeds (monotone; linear between the grid
points) and prints the TOML lines; --write puts them into body.toml.

    python bodies/ssl_robot/tools/kick_calib.py [--write]     # calib_<mode>_v / calib_<mode>_f
    python bodies/ssl_robot/tools/kick_calib.py --check       # kicks through Rig.kick: speed error, angle, hop
    python bodies/ssl_robot/tools/kick_calib.py --scatter     # speed and direction scatter (play_sigma_deg)
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bodies.ssl_robot import body as SSL  # noqa: E402
from bodies.ssl_robot.tools.lab import Lab  # noqa: E402

TOML = ROOT / "bodies" / "ssl_robot" / "body.toml"
SPEEDS = {"flat": [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0,
                   8.5, 9.0, 9.5],
          "chip": [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5]}
FMIN, FMAX = 2.0, {"flat": 360.0, "chip": 300.0}


def setup(dribble=0.0, settle=0.3, seed=0, pose=(0.0, 0.0, 0.0)):
    """one robot at rest, the ball at its kick site (touching the bar and the kicker's faces)"""
    lab = Lab([("b", "blue", 0, pose)], ball=(pose[0] + 3.0, pose[1]), seed=seed)
    r = lab.rigs[0]
    x = SSL.layout(r.decl["geometry"])["x_ball_rest"]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    lab.set_ball((pose[0] + c * x, pose[1] + s * x, SSL.BALL_R))
    if dribble:
        r.dribble(dribble)
    lab.run(settle)
    return lab


def wait_kicked(lab, steps=30):
    for _ in range(steps):
        lab.step()
        ev = [e for e in lab.events if e["event"] == "kicked"]
        if ev:
            return ev[-1]
    raise RuntimeError("no kicked event")


def shot(lab, mode, F, play=0.0):
    """one discharge at force F (N) and play (rad), bypassing the command and the scatter: the event"""
    r = lab.rigs[0]
    r.assist.release("kick")
    r.kicker.start(lab.m, mode, F, play, float(lab.d.time), info=dict(mode=mode, ball=True))
    return wait_kicked(lab)


def speed_of(ev):
    return float(np.linalg.norm(ev["v_ball"])) if ev.get("touched") else 0.0


def curve(mode, n=80):
    """(F, exit speed) over a geometric grid of forces"""
    out = []
    for F in np.geomspace(FMIN, FMAX[mode], n):
        out.append((float(F), speed_of(shot(setup(), mode, F))))
    return out


def invert(meas, speeds, tol=0.01):
    """F at the table's speeds. The measured curve must rise with F; dips up to tol (relative) are smoothed out
    (the soft start's quantisation at the low end, measured 0.5 %), larger ones fail."""
    F = np.array([m[0] for m in meas])
    v = np.array([m[1] for m in meas])
    top = np.maximum.accumulate(v)
    dip = float(np.max((top - v) / np.maximum(top, 1e-9)))
    if dip > tol:
        raise RuntimeError(f"exit speed not monotone in F: a dip of {dip:.1%}")
    keep = np.r_[True, v[1:] > top[:-1]]
    F, v = F[keep], v[keep]
    if speeds[-1] > v[-1] or speeds[0] < v[0]:
        raise RuntimeError(f"table speeds outside the measured {v[0]:.3f}..{v[-1]:.3f} m/s")
    return [float(np.interp(s, v, F)) for s in speeds]


def calibrate(write=False):
    lines = {}
    for mode in ("flat", "chip"):
        meas = curve(mode)
        print(f"{mode}: F (N) -> exit speed (m/s)")
        for F, v in meas[::8]:
            print(f"  {F:9.3f} {v:7.3f}")
        Fs = invert(meas, SPEEDS[mode])
        lines[f"calib_{mode}_v"] = "[" + ", ".join(f"{s:g}" for s in SPEEDS[mode]) + "]"
        lines[f"calib_{mode}_f"] = "[" + ", ".join(f"{f:.4g}" for f in Fs) + "]"
    for k, v in lines.items():
        print(f"{k} = {v}")
    if write:
        s = TOML.read_text()
        for k, v in lines.items():
            s, n = re.subn(rf"^{k} = \[[^\]]*\]", f"{k} = {v}", s, flags=re.M)
            assert n == 1, k
        TOML.write_text(s)
        print("wrote", TOML)


def kick(mode, speed, seed=0, dribble=0.0, noise=True, run_s=0.0):
    """a kick through Rig.kick from the calibration case: (event, ball apex above rest (m), first landing x or None)"""
    lab = setup(dribble=dribble, seed=seed)
    r = lab.rigs[0]
    if not noise:
        r.kicker.sigma_rel = 0.0
        r.kicker.sigma_play = 0.0
    assert r.kick(speed, mode) in ("ok", "clipped")
    ev = wait_kicked(lab)
    zmax, land = 0.0, None
    for _ in range(int(run_s / 0.01)):
        lab.step()
        b = lab.ball_pos()
        zmax = max(zmax, b[2] - SSL.BALL_R)
        if land is None and zmax > 0.05 and b[2] < SSL.BALL_R + 0.003:
            land = float(b[0])
    return ev, zmax, land


def check():
    for mode, speeds in (("flat", (1.0, 2.0, 4.0, 6.0, 6.5, 8.5)), ("chip", (1.0, 2.0, 3.0, 4.0, 5.5))):
        for dr in (0.0, 1000.0, 3000.0):
            row = []
            for v in speeds:
                ev, z, land = kick(mode, v, dribble=dr, noise=False, run_s=0.3 if mode == "flat" else 1.6)
                u = np.array(ev["v_ball"])
                el = math.degrees(math.atan2(u[2], math.hypot(u[0], u[1])))
                row.append(f"{v:g}:{speed_of(ev) / v - 1:+.3f}/{el:.1f}d/" + (f"{z * 1000:.1f}mm" if mode == "flat"
                                                                              else f"apex{z:.2f}/land{land or 0:.2f}"))
            print(f"{mode} dribbler {dr:5.0f} rpm: " + "  ".join(row), flush=True)


def scatter(n=40):
    for mode, sp in (("flat", 6.0), ("chip", 4.0)):
        dirs, speeds = [], []
        for seed in range(n):
            ev, _, _ = kick(mode, sp, seed=seed)
            u = np.array(ev["v_ball"])
            dirs.append(math.degrees(math.atan2(u[1], u[0])))
            speeds.append(speed_of(ev))
        print(f"{mode} {sp} m/s, {n} seeds: speed mean {np.mean(speeds):.3f} sd {np.std(speeds):.3f} "
              f"({np.std(speeds) / sp:.3%}); direction mean {np.mean(dirs):+.3f} sd {np.std(dirs):.3f} deg")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    elif "--scatter" in sys.argv:
        scatter()
    else:
        calibrate("--write" in sys.argv)
