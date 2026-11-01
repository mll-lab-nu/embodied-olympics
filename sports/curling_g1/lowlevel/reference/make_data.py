"""Makes data.json of the reference skill (throw.py beside it) from the low-level toolkit alone: the toolkit's
rehearsal of a deliver command (lib/slide.py: the match's delivery, bit for bit), its model (delivery.xml) and numbers
(slide.json). Nothing of the simulator: this is what a player can do in the seat with /opt/robot.

  1  the IK tables over the handle's angle psi (PSI_DEG): the right arm's joints that turn the handle by psi about the
     stone's vertical axis (the stone in place), and the joints per metre that move the hand sideways from there;
     damped least squares on delivery.xml at its keyframe, the floating grip's height and tilt weighted low; shifted
     by the arm's sag (the pose's targets minus the settled joints), so psi = 0 is the pose's targets
  2  the side gain per spin at SIDE_PUSH push-offs: the k_side that makes the stone's sideways velocity at the release
     0 (delivery angle 0; secant steps)
  3  the tables per spin at delivery angles 0 and throw.ANGLE_NODE and NODES push-offs: release speed, direction
     offset, x offset
  4  a check: off-grid requests through throw() and the full delivery (the robot after the release too)

  python3 make_data.py [--toolkit DIR]      (DIR: /opt/robot in the seat; default: it, else the sport's seat/)
"""
import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import throw as T  # noqa: E402

PSI_DEG = (-40.0, 20.0, 2.5)          # the IK table's handle angles: from, to, step
D_SIDE = 0.02                         # m: the sideways step of the side table
IK_W = (1.0, 1.0, 0.1, 0.03, 0.03, 0.3)   # x, y, z, rotation about x, y, z: the floating grip takes height and tilt
SIDE_PUSH = (1.30, 1.50, 1.80, 2.20, 2.70, 3.45)
NODE_SPEEDS, N_NODES, LOSS = (0.42, 3.28), 11, 1.56     # release speeds of the nodes; push_off^2 - speed^2 (about)
CHECKS = [(0.6, -2.0, "ccw"), (1.37, 4.1, "cw"), (1.95, 0.7, "ccw"), (2.25, -1.3, "cw"), (2.6, 3.3, "ccw"),
          (3.1, -4.6, "cw")]


def load_slide(toolkit: Path):
    spec = importlib.util.spec_from_file_location("slide", toolkit / "lib" / "slide.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rotvec(R):
    q, v = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def ik(m, d, qa, va, body, p_t, R_t, lo, hi, iters=300):
    """Damped least squares for `body` at (p_t, R_t), errors weighted by IK_W, a pull towards the start in the null
    space, within [lo, hi]."""
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    W = np.array(IK_W)
    q0 = d.qpos[qa].copy()
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        e = np.r_[p_t - d.xpos[body], rotvec(R_t @ d.xmat[body].reshape(3, 3).T)] * W
        if np.linalg.norm(e) < 1e-9:
            break
        mujoco.mj_jacBody(m, d, jp, jr, body)
        J = np.r_[jp[:, va], jr[:, va]] * W[:, None]
        Jinv = J.T @ np.linalg.inv(J @ J.T + 1e-6 * np.eye(6))
        dq = Jinv @ e + 0.05 * (np.eye(len(qa)) - Jinv @ J) @ (q0 - d.qpos[qa])
        d.qpos[qa] = np.clip(d.qpos[qa] + np.clip(dq, -0.1, 0.1), lo, hi)
    mujoco.mj_kinematics(m, d)
    return d.qpos[qa].copy(), float(np.linalg.norm((p_t - d.xpos[body])[:2]))


def ik_tables(S, R):
    m, A = R.m, R.A
    d = mujoco.MjData(m)
    d.qpos[:] = R.q_start
    mujoco.mj_kinematics(m, d)
    mount = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_mount")
    qa, va = A.row_q[10:17], A.row_v[10:17]
    lo, hi = A.lo[10:17] + 0.02, A.hi[10:17] - 0.02
    p0, R0 = d.xpos[mount].copy(), d.xmat[mount].reshape(3, 3).copy()
    axis = d.xpos[A.stone].copy()
    q_start = d.qpos[qa].copy()
    psis = np.arange(PSI_DEG[0], PSI_DEG[1] + PSI_DEG[2] / 2, PSI_DEG[2])
    n = len(psis)
    turn, side, err = np.zeros((n, 7)), np.zeros((n, 7)), 0.0
    i0 = int(np.argmin(np.abs(psis)))
    for order in (range(i0, n), range(i0, -1, -1)):
        d.qpos[qa] = q_start
        for i in order:
            Rz = S.rotz(math.radians(psis[i]))
            turn[i], e = ik(m, d, qa, va, mount, axis + Rz @ (p0 - axis), Rz @ R0, lo, hi)
            err = max(err, e)
    for i in range(n):
        Rz = S.rotz(math.radians(psis[i]))
        d.qpos[:] = R.q_start
        d.qpos[qa] = turn[i]
        q, _ = ik(m, d, qa, va, mount, axis + Rz @ (p0 - axis) + np.array([D_SIDE, 0.0, 0.0]), Rz @ R0, lo, hi)
        side[i] = (q - turn[i]) / D_SIDE
    sag = np.array(S.K["pose_targets"])[10:17] - q_start
    return [float(v) for v in psis], (turn + sag).tolist(), side.tolist(), err


def base(S, R) -> dict:
    """The numbers throw.py needs from the toolkit (slide.json, delivery.xml)."""
    K, m, A = S.K, R.m, R.A
    mr, ms = float(m.body_subtreemass[A.pelvis]), float(m.body_subtreemass[A.stone])
    decel = float(-m.opt.gravity[2]) * (K["ice"]["mu_foot"] * mr + K["ice"]["mu_stone"] * ms) / (mr + ms)
    return {"y_release_m": T.RELEASE_Y, "stone_y0_m": float(R.q_start[A.sq + 1]), "decel_m_s2": decel,
            "row_dt_s": K["row_dt_s"], "max_rows": K["max_rows"], "pose_targets": K["pose_targets"],
            "push_off_max_m_s": K["push_off_max_m_s"], "push_accel_max_m_s2": K["push_accel_max_m_s2"],
            "angle_max_deg": K["angle_max_deg"], "start_x_max_m": K["start_x_max_m"],
            "lift_arm": K["lift_table"]["right_arm"], "lift": K["lift_table"]["lift"], "lift_s": K["lift_s"]}


def gravity(R, D):
    """Per IK table row the 17 joints' gravity torques with the right arm there (the rest at the pose's targets)."""
    rows = []
    for q in D["turn"]:
        r = np.array(D["pose_targets"], float)
        r[10:17] = q
        rows.append(r)
    return R.gravity_tau(rows)


def run(R, cmd, after_s=0.0):
    p = cmd.get("plan") or {}
    return R.run(cmd["accel"], cmd["angle"], p.get("rows"), p.get("k0", 0), cmd["start_x"], kp=p.get("kp"),
                 kd=p.get("kd"), tau=p.get("tau"), release_s=cmd["release_s"], after_s=after_s)


def side_gains(R, D):
    G = {"push_off": list(SIDE_PUSH)}
    for spin in ("ccw", "cw"):
        G[spin] = []
        k1 = -0.02 * T.SIGN[spin]
        for p in SIDE_PUSH:
            vx = lambda k: run(R, T.command(p, 0.0, 0.0, spin, D, k_side=k))["vx"]
            k0, f0 = 0.0, vx(0.0)
            f1 = vx(k1)
            for _ in range(5):
                if abs(f1) < 1e-5 or f1 == f0:
                    break
                k0, f0, k1 = k1, f1, k1 - f1 * (k1 - k0) / (f1 - f0)
                f1 = vx(k1)
            G[spin].append(float(k1))
            print(f"  side gain {spin} {p:.2f}: {k1:+.5f} m/rad (vx {f1:+.2e} m/s)", flush=True)
    return G


def tables(R, D):
    nodes = [round(float(math.sqrt(s * s + LOSS)), 4) for s in np.geomspace(*NODE_SPEEDS, N_NODES)]
    out = {}
    for spin in ("ccw", "cw"):
        out[spin] = {}
        for a in (0.0, T.ANGLE_NODE):
            tb = {"push_off": [], "speed": [], "direction_offset_deg": [], "x_offset_m": []}
            for p in nodes:
                r = run(R, T.command(p, a, 0.0, spin, D))
                if r["fault"] or r["spin"] != spin:
                    raise RuntimeError(f"node {spin} {a} {p}: fault {r['fault']}, spin {r['spin']}")
                tb["push_off"].append(p)
                tb["speed"].append(r["speed"])
                tb["direction_offset_deg"].append(r["direction_deg"] - a)
                tb["x_offset_m"].append(r["x"] - D["y_release_m"] * math.tan(math.radians(a)))
            out[spin][f"{a:g}"] = tb
            print(f"  table {spin} {a:g} deg: speeds {tb['speed'][0]:.4f}..{tb['speed'][-1]:.4f}", flush=True)
    return out


def check(R, D):
    rows = []
    for speed, angle, spin in CHECKS:
        cmd = T.throw(speed, angle, spin)
        r = run(R, cmd, after_s=None)
        x = D["y_release_m"] * math.tan(math.radians(angle))
        rows.append({"request": [speed, angle, spin], "speed_err_m_s": r["speed"] - speed,
                     "direction_err_deg": r["direction_deg"] - angle, "x_err_m": r["x"] - x, "spin": r["spin"],
                     "fault": r["fault"], "fell": r["fell"], "start_x": cmd["start_x"]})
        e = rows[-1]
        print(f"  check {speed:4.2f} {angle:+4.1f} {spin}: speed {e['speed_err_m_s']:+.5f} m/s, dir "
              f"{e['direction_err_deg']:+.4f} deg, x {1000 * e['x_err_m']:+.2f} mm, start_x "
              f"{1000 * e['start_x']:+.1f} mm, spin {e['spin']}, fault {e['fault']}, fell {e['fell']}", flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    seat = Path("/opt/robot") if Path("/opt/robot/lib/slide.py").is_file() else HERE.parents[1] / "seat"
    ap.add_argument("--toolkit", default=str(seat))
    a = ap.parse_args(argv)
    t0 = time.time()
    S = load_slide(Path(a.toolkit))
    R = S.Rehearsal()
    D = base(S, R)
    D["psi_deg"], D["turn"], D["side"], err = ik_tables(S, R)
    print(f"IK tables: worst horizontal error {1000 * err:.3f} mm", flush=True)
    D["gravity"] = gravity(R, D)
    D["side_gain"] = {"push_off": [1.0, 4.0], "ccw": [0.0, 0.0], "cw": [0.0, 0.0]}
    T._DATA = D
    D["side_gain"] = side_gains(R, D)
    D["angles_deg"] = [0.0, T.ANGLE_NODE]
    D["tables"] = tables(R, D)
    D["check"] = check(R, D)
    D["about"] = ("curling_g1 low-level reference skill's own calibration (make_data.py from the toolkit: "
                  "lib/slide.py, delivery.xml, slide.json)")
    (HERE / "data.json").write_text(json.dumps(D) + "\n")
    print(f"data.json: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
