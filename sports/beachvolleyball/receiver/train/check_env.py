"""Checks of the receiver's training env against the match's code (the training environment: mjlab, a GPU):

    python check_env.py [N_ENVS]

1. standing: zero actions for 3 s (the runner holds the robot; no fall)
2. the ball's flight: torch (ballsim) against court.Ball.fly over a service (1 ms steps)
3. the effective mass: ballsim.effective_mass against impact.effective_mass (CPU MuJoCo on the same state), at the
   palms in random arm poses, wrists on and off their stops
4. a random-action rollout: episodes end, events counted (touches, body touches, judged, good, falls)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import receiver_task as RT  # noqa: E402
import impact  # noqa: E402  (the sport's directory is on the path: receiver_task)
import mujoco  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402


def cpu_effective_mass(model, data, body, point, n, dofs, stops):
    """impact.effective_mass (the match's, MuJoCo 3.3.7: data.qM) on MuJoCo >= 3.8 (data.M): the same algorithm."""
    jac = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jac, None, np.asarray(point, float), int(body))
    jn = jac.T @ np.asarray(n, float)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    free = list(dofs)
    while True:
        dq = np.linalg.solve(M[np.ix_(free, free)], jn[free])
        react = dict(zip(free, -dq))
        push = {a for a, adr, lo, hi in stops if a in react and (data.qpos[adr] >= hi - impact.STOP_TOL and react[a] > 0
                                                                 or data.qpos[adr] <= lo + impact.STOP_TOL and react[a] < 0)}
        if not push:
            break
        free = [a for a in free if a not in push]
    out = np.zeros(model.nv)
    out[free] = dq
    return 1.0 / float(jn[free] @ dq), out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    cfg = RT.receiver_env_cfg()
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    obs, _ = env.reset()
    T = env.action_manager.get_term("rx")
    d, mjm = env.sim.data, env.sim.mj_model
    print("obs", {k: tuple(v.shape) for k, v in obs.items()}, "M", tuple(d.M.shape), "cdof", tuple(d.cdof.shape),
          "geom_xmat", tuple(d.geom_xmat.shape), "xmat", tuple(d.xmat.shape), "nv", mjm.nv, "prefix", repr(T.pre))
    # 1. standing (the ball not served: t_serve pushed out)
    T.t_serve[:] = 100.0
    T.t_seen[:] = 100.0
    zero = torch.zeros(n, 20, device=env.device)
    zero[:, 0] = -0.25 / 2.75                                  # vx = 0
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    t0 = time.time()
    for _ in range(150):
        env.step(zero)
        fell |= RT.fell(env)
    pz = env.scene["robot"].data.root_link_pos_w[:, 2]
    print(f"1 standing 3 s: fell {int(fell.sum())}/{n}; pelvis z {float(pz.min()):.3f}-{float(pz.max()):.3f}; "
          f"{150 * n / (time.time() - t0):.0f} env steps/s")
    # 2. the ball's flight
    import court
    spec = RT.SPEC
    b = court.Ball(spec)
    s = 0
    b.p, b.v = T.sv_p0[s].cpu().double().numpy().copy(), T.sv_v0[s].cpu().double().numpy().copy()
    w = T.sv_w[s].cpu().double().numpy()
    p, v = T.sv_p0[s:s + 1].clone(), T.sv_v0[s:s + 1].clone()
    for _ in range(1200):
        b.fly(0.001, w)
        p, v = T.ball.fly(p, v, T.sv_w[s:s + 1], 0.001)
    print(f"2 flight 1.2 s: |dp| {np.linalg.norm(p[0].cpu().numpy() - b.p) * 1000:.2f} mm, "
          f"|dv| {np.linalg.norm(v[0].cpu().numpy() - b.v) * 1000:.2f} mm/s")
    # 3. the effective mass at the palms
    cpu = mujoco.MjData(mjm)
    dofs = list(range(mjm.nv))
    stops = [(int(mjm.jnt_dofadr[j]), int(mjm.jnt_qposadr[j]), *map(float, mjm.jnt_range[j])) for j in range(mjm.njnt)
             if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and mjm.jnt_limited[j]]
    errs = []
    for trial in range(8):
        a = torch.randn(n, 20, device=env.device) * 0.8
        if trial % 2:
            a[:, 3 + 9] = 3.0                                  # the left wrist's yaw to its stop
        for _ in range(10):
            env.step(a)
        env.sim.forward()
        for e in range(min(n, 6)):
            cpu.qpos[:] = d.qpos[e].cpu().numpy()
            cpu.qvel[:] = d.qvel[e].cpu().numpy()
            mujoco.mj_forward(mjm, cpu)
            g = int(T.palm_g[0])
            pt = cpu.geom_xpos[g] + cpu.geom_xmat[g].reshape(3, 3)[:, 1] * 0.026
            nrm = cpu.geom_xmat[g].reshape(3, 3)[:, 1]
            m_ref, per_ref = cpu_effective_mass(mjm, cpu, int(mjm.geom_bodyid[g]), pt, nrm, dofs, stops)
            body = torch.tensor([T.palm_b[0]], device=env.device)
            cd = d.cdof[e:e + 1]
            com = d.subtree_com[e:e + 1, int(T.root_of[body][0])]
            ptt = torch.tensor(pt, dtype=torch.float32, device=env.device)[None] + 0 * com
            jp = (cd[..., 3:] + torch.cross(cd[..., :3], (ptt - com).unsqueeze(1).expand_as(cd[..., :3]), dim=-1)) \
                * T.chain[body].unsqueeze(-1)
            M = T.dense_M(torch.tensor([e], device=env.device))
            Mref = np.zeros((mjm.nv, mjm.nv))
            mujoco.mj_fullM(mjm, cpu, Mref)
            if trial == 0 and e == 0:
                print("  M parity", float(np.abs(M[0].cpu().numpy() - Mref).max()), "of", float(np.abs(Mref).max()))
            m_t, per_t = RT.effective_mass(M, jp.transpose(1, 2), torch.tensor(nrm, dtype=torch.float32,
                                                                                device=env.device)[None],
                                           T.free, T.stops, d.qpos[e:e + 1])
            errs.append((m_ref, float(m_t[0]), float(np.abs(per_t[0].cpu().numpy() - per_ref).max())))
    errs = np.array(errs)
    rel = np.abs(errs[:, 1] / errs[:, 0] - 1)
    print(f"3 effective mass: ref {np.round(np.percentile(errs[:, 0], [0, 50, 100]), 2)} kg; relative error max "
          f"{rel.max():.4f} (median {np.median(rel):.5f}); |dq| error max {errs[:, 2].max():.2e}")
    # 4. random actions
    env.reset()
    ends = {"good": 0, "palm": 0, "body": 0, "judged": 0, "landed": 0, "fell": 0, "episodes": 0}
    t0 = time.time()
    for _ in range(300):
        a = torch.randn(n, 20, device=env.device) * 0.5
        _, _, term, trunc, _ = env.step(a)
        ends["good"] += int(T.ev_good.sum())
        ends["palm"] += int(T.ev_touch.sum())
        ends["body"] += int(T.ev_body.sum())
        ends["judged"] += int(T.ev_judge.sum())
        ends["episodes"] += int((term | trunc).sum())
    print(f"4 random 6 s: {ends}; {300 * n / (time.time() - t0):.0f} env steps/s")


if __name__ == "__main__":
    main()
