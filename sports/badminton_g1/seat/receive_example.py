"""receive_example: a minimal PPO environment for receiving on the GPU twin with the shuttle (shuttle_gpu.ShuttleTwin).
An example of wiring the twin, the shuttle and rsl_rl together, not a solution: no trained policy comes with it, and
every choice below (what the policy commands, what it observes, the rewards) is one choice among many.

    cd /opt/ro/lib && /opt/train/bin/python receive_example.py --envs 4096 --minutes 20 --out /app/output/recv
    (logs, model_<it>.pt, policy.npz: the actor as numpy arrays, NumpyActor runs it without torch)

The task: your G1 stands at a stance inside its service court (the legs on one stiff row, kp 300, kd 6, as the kit's
note says holds it standing), a legal serve comes (shuttle_gpu.ShotSampler.serves into that court), the policy moves
the waist (3) and the right arm (7) every 10 ms control step (targets around the rest pose; the left arm rests) and
gets the shuttle's state as observation. An episode ends when the shuttle's flight ends (a hit: its return is judged at
once; the floor, the net or your body), when the robot falls, or after EPISODE_S.

Observation (actor, robot frame: x right, y forward): gravity and angular velocity of the pelvis, the 10 commanded
joints' positions (from rest) and speeds, the racket head's position and velocity from the pelvis, the shuttle's
position and velocity from the pelvis while it is yours to hit (zeros otherwise), where it will come down through
CONTACT_Z and in how long (shuttle_gpu.fly), the last action. The shuttle's state here is the true one: in the match
your program sees it only through the head cameras (obs_noise / obs_delay_steps add a crude error model).

Rewards: the racket head near the shuttle while it is yours (dense), the closest approach at the end, a hit, the
return going forward and up, a good return (over the net, inside the far court) and its depth; penalties for touching
the shuttle with the body, falling and jerky actions.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

LEG_KP, LEG_KD = 300.0, 6.0
ACT_IDX = list(range(12, 15)) + list(range(22, 29))     # waist (yaw, roll, pitch), right arm (7): Unitree's order
ACT_SCALE = [0.8, 0.08, 0.08] + [1.2] * 7                # rad per unit action, around the rest pose (the waist's roll
                                                         # and pitch kept small: the stiff leg row does not balance)
CONTACT_Z = 1.1                                          # m: the prediction's height
EPISODE_S = 3.0
OBS_DIM = 3 + 3 + 10 + 10 + 3 + 3 + 3 + 3 + 4 + 1 + 10


def _is_torch(x) -> bool:
    return type(x).__module__.startswith("torch")


def obs_actor(st: dict, last_action, xp=None):
    """The actor's observation from a state dict (batch first; torch tensors or numpy arrays): root_quat (wxyz),
    root_ang_vel (pelvis frame), root_pos, joint_pos, joint_vel (29, Unitree's order), rest (29), racket_pos,
    racket_vel, shuttle_pos, shuttle_vel, mine (bool: in flight and yours to hit), through (the point where it comes
    down through CONTACT_Z), t_through (s from now; <= 0 if none). The same function in the twin and in your match
    program."""
    T = _is_torch(st["root_quat"])
    if T:
        import torch
    cat = (lambda a: torch.cat(a, -1)) if T else (lambda a: np.concatenate(a, -1))
    stack = (lambda a: torch.stack(a, -1)) if T else (lambda a: np.stack(a, -1))
    q = st["root_quat"]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = (torch.atan2 if T else np.arctan2)(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = (torch.cos if T else np.cos)(yaw), (torch.sin if T else np.sin)(yaw)

    def rf(v):                                   # world -> robot frame (x right, y forward = the pelvis's x)
        return stack([s * v[:, 0] - c * v[:, 1], c * v[:, 0] + s * v[:, 1], v[:, 2]])
    # gravity in the pelvis frame: R(q)^T (0, 0, -1)
    gx = -2 * (x * z - w * y)
    gy = -2 * (y * z + w * x)
    gz = -(1 - 2 * (x * x + y * y))
    g = stack([gx, gy, gz])
    pel = st["root_pos"]
    jp = st["joint_pos"][:, ACT_IDX] - st["rest"][ACT_IDX]
    jv = st["joint_vel"][:, ACT_IDX] * 0.05
    mine = st["mine"]
    m = mine[:, None].float() if T else mine[:, None].astype(np.float32)
    rk = rf(st["racket_pos"] - pel)
    rkv = rf(st["racket_vel"]) * 0.2
    sp = rf(st["shuttle_pos"] - pel) * m
    sv = rf(st["shuttle_vel"]) * 0.2 * m
    th = rf(st["through"] - pel) * m
    tt = st["t_through"][:, None] * m
    return cat([g, st["root_ang_vel"] * 0.25, jp, jv, rk, rkv, sp, sv, th, tt, m, last_action])


def rows_of(action, rest, xp=None):
    """The 29 joint targets of an action (n, 10): rest + ACT_SCALE x action on the commanded joints."""
    if _is_torch(action):
        import torch
        r = rest.expand(action.shape[0], -1).clone()
        r[:, ACT_IDX] = r[:, ACT_IDX] + torch.as_tensor(ACT_SCALE, device=action.device) * action
        return r
    r = np.repeat(np.asarray(rest, float)[None], action.shape[0], 0)
    r[:, ACT_IDX] += np.asarray(ACT_SCALE) * action
    return r


class NumpyActor:
    """policy.npz (export()) with numpy: the observation normaliser and the MLP (ELU)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.mean, self.std, self.eps = z["norm_mean"], z["norm_std"], float(z["norm_eps"])
        self.W = []
        i = 0
        while f"W{i}" in z:
            self.W.append((z[f"W{i}"], z[f"b{i}"]))
            i += 1

    def __call__(self, obs):
        x = (np.asarray(obs, np.float64) - self.mean) / (self.std + self.eps)
        for i, (W, b) in enumerate(self.W):
            x = x @ W.T + b
            if i + 1 < len(self.W):
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


def export(run, path):
    """The actor of an rsl_rl runner as numpy arrays (NumpyActor reads them)."""
    import torch
    actor = run.alg.get_policy() if hasattr(run.alg, "get_policy") else run.alg.actor
    norm = actor.obs_normalizer
    lin = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)]
    out = {"norm_mean": norm._mean.squeeze(0).cpu().numpy(), "norm_std": norm._std.squeeze(0).cpu().numpy(),
           "norm_eps": np.array(float(norm.eps))}
    for i, m in enumerate(lin):
        out[f"W{i}"] = m.weight.detach().cpu().numpy()
        out[f"b{i}"] = m.bias.detach().cpu().numpy()
    out["meta"] = np.array(json.dumps({"obs_dim": OBS_DIM, "act_idx": ACT_IDX, "act_scale": ACT_SCALE,
                                       "contact_z": CONTACT_Z, "leg_kp": LEG_KP, "leg_kd": LEG_KD}))
    np.savez(path, **out)


def make_env(num_envs: int, device: str = "cuda:0", seed: int = 0, **kw):
    """The environment class is built here so this module imports without the GPU stack (obs_actor / rows_of /
    NumpyActor run with numpy alone)."""
    import torch
    from tensordict import TensorDict
    import shuttle_gpu as SG
    from bodies.gpu import rl as RL
    import court as C

    model = kw.pop("model", None) or _file("g1_badminton_robot_only.xml")
    chain = kw.pop("chain", None) or _file("g1_badminton_chain.json")

    class ReceiveTask(RL.TwinEnv):
        episode_s = EPISODE_S
        obs_noise = 0.0                          # m (positions; speeds 5x): a Gaussian error on the shuttle's state
        obs_delay_steps = 0                      # control steps the shuttle's state comes late

        def __init__(self, tw, seed=0, bank_n=200000, stance_sd=0.25):
            self.gen = torch.Generator(device=tw.dev)
            self.gen.manual_seed(seed)
            self.court = C.COURT
            self.stance_sd = stance_sd
            sm = SG.ShotSampler(device=tw.dev, seed=seed)
            self.bank = {True: sm.serves(bank_n // 2, right=True), False: sm.serves(bank_n // 2, right=False)}
            N, dev = tw.n_envs, tw.dev
            self.kp = tw.kp0.clone()
            self.kd = tw.kd0.clone()
            self.kp[:12], self.kd[:12] = LEG_KP, LEG_KD
            self.t_launch = torch.zeros(N, dtype=torch.long, device=dev)
            self.launched = torch.zeros(N, dtype=torch.bool, device=dev)
            self.right = torch.zeros(N, dtype=torch.bool, device=dev)
            self.pend_p = torch.zeros(N, 3, device=dev)
            self.pend_v = torch.zeros(N, 3, device=dev)
            self.through = torch.zeros(N, 3, device=dev)
            self.t_through = torch.zeros(N, device=dev)
            self.rk_prev = torch.zeros(N, 3, device=dev)
            self.rk_vel = torch.zeros(N, 3, device=dev)
            self.hist = []
            self.resolved = torch.zeros(N, dtype=torch.bool, device=dev)
            self.stats = {"n": 0, "hit": 0, "good": 0, "body": 0, "fell": 0}
            super().__init__(tw)
            self.num_actions = len(ACT_IDX)
            self.actions = torch.zeros(N, self.num_actions, device=dev)
            self.last_actions = torch.zeros_like(self.actions)
            self._obs = self.observations()

        @property
        def common_step_counter(self) -> int:
            return int(self.tw.k.max().item())

        @common_step_counter.setter
        def common_step_counter(self, v):          # the runner restores it on load: the twin keeps its own
            pass

        def _u(self, n, lo, hi):
            return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.device)

        def reset_envs(self, ids):
            k = len(ids)
            if k == 0:
                return
            c = self.court
            right = torch.rand(k, generator=self.gen, device=self.device) < 0.5
            spot_r = torch.as_tensor(c.spot(True), dtype=torch.float32, device=self.device)
            spot_l = torch.as_tensor(c.spot(False), dtype=torch.float32, device=self.device)
            xy = torch.where(right[:, None], spot_r, spot_l) + self.stance_sd * torch.randn(
                k, 2, generator=self.gen, device=self.device)
            x = torch.where(right, xy[:, 0].clamp(0.05, c.X - 0.05), xy[:, 0].clamp(-c.X + 0.05, -0.05))
            y = xy[:, 1].clamp(-c.Y + 0.05, -c.SHORT - 0.05)
            pos = torch.stack([x, y, torch.full_like(x, float(self.tw.base_z))], -1)
            yaw = SG.FACE + self._u(k, -0.05, 0.05)
            self.st = self.tw.reset(env_ids=ids, pos=pos, yaw=yaw)
            self.right[ids] = right
            b = {s: self.bank[s] for s in (True, False)}
            nb = len(b[True]["p"])
            j = torch.randint(0, nb, (k,), generator=self.gen, device=self.device)
            self.pend_p[ids] = torch.where(right[:, None], b[True]["p"][j], b[False]["p"][j])
            self.pend_v[ids] = torch.where(right[:, None], b[True]["v"][j], b[False]["v"][j])
            self.t_launch[ids] = torch.randint(10, 40, (k,), generator=self.gen, device=self.device)
            self.launched[ids] = False
            self.resolved[ids] = False
            c_, _ = self.tw.racket()
            self.rk_prev[ids] = c_[ids]
            self.rk_vel[ids] = 0.0

        def _launch_due(self):
            due = (~self.launched) & (self.episode_length_buf >= self.t_launch)
            if bool(due.any()):
                ids = due.nonzero().flatten()
                self.tw.launch(ids, self.pend_p[ids], self.pend_v[ids])
                f = SG.fly(self.pend_p[ids], self.pend_v[ids], z_through=CONTACT_Z)
                self.through[ids] = f["through"].float()
                self.t_through[ids] = f["t_through"].float()
                self.launched[ids] = True

        def state_dict_obs(self):
            tw, st = self.tw, self.st
            sp, sv = tw.shuttle_pos, tw.shuttle_vel
            if self.obs_noise > 0:
                sp = sp + self.obs_noise * torch.randn(sp.shape, generator=self.gen, device=self.device)
                sv = sv + 5 * self.obs_noise * torch.randn(sv.shape, generator=self.gen, device=self.device)
            if self.obs_delay_steps > 0:
                self.hist.append((sp, sv))
                self.hist = self.hist[-(self.obs_delay_steps + 1):]
                sp, sv = self.hist[0]
            el = (self.tw.k - self.tw.event_step).float() * tw.c.control_dt     # s since the launch
            return {"root_quat": st["root_quat"], "root_ang_vel": st["root_ang_vel"], "root_pos": st["root_pos"],
                    "joint_pos": st["joint_pos"], "joint_vel": st["joint_vel"], "rest": tw.rest,
                    "racket_pos": self.rk_prev, "racket_vel": self.rk_vel, "shuttle_pos": sp, "shuttle_vel": sv,
                    "mine": tw.live & tw.turn, "through": self.through,
                    "t_through": torch.where(self.t_through > 0, self.t_through - el, torch.zeros_like(el))}

        def observations(self):
            a = obs_actor(self.state_dict_obs(), self.actions)
            tw = self.tw
            crit = torch.cat([a, tw.shuttle_pos - self.st["root_pos"], tw.shuttle_vel * 0.2,
                              tw.d_min[:, None].clamp(max=2.0)], -1)
            return TensorDict({"actor": a, "critic": crit}, batch_size=[self.num_envs])

        def step(self, actions):
            self.last_actions = self.actions
            self.actions = torch.clamp(actions, -2.0, 2.0)
            self._launch_due()
            self.st = self.tw.step(rows_of(self.actions, self.tw.rest), kp=self.kp, kd=self.kd)
            c_, _ = self.tw.racket()
            self.rk_vel = (c_ - self.rk_prev) / self.tw.c.control_dt
            self.rk_prev = c_
            self.episode_length_buf += 1
            tw = self.tw
            low = tw.live & tw.turn & (tw.shuttle_pos[:, 2] < 0.3)              # gone below any reach: a miss
            done_shot = self.launched & ~tw.live | tw.hit_now | low
            fell = (self.st["root_pos"][:, 2] < 0.5) | (tw.tilt_deg() > 45.0)
            rew, terms = self.rewards(done_shot, fell)
            trunc = self.episode_length_buf >= self.max_episode_length
            term = done_shot | fell
            done = term | trunc
            extras = {"time_outs": trunc & ~term, "log": {f"Reward/{k}": v.mean().item() for k, v in terms.items()}}
            ids = done.nonzero().flatten()
            if len(ids):
                hit = (tw.event == SG.HIT) | tw.hit_now
                sel = done & self.launched
                self.stats["n"] += int(sel.sum())
                self.stats["hit"] += int((sel & hit).sum())
                self.stats["good"] += int((sel & hit & tw.ret["good"]).sum())
                self.stats["body"] += int((sel & (tw.event == SG.BODY)).sum())
                self.stats["fell"] += int((done & fell).sum())
                if int(sel.sum()):
                    extras["log"]["Episode/hit"] = (sel & hit).float().sum().item() / sel.float().sum().item()
                    extras["log"]["Episode/good"] = (sel & hit & tw.ret["good"]).float().sum().item() / \
                        sel.float().sum().item()
                self.reset_envs(ids)
                self.episode_length_buf[ids] = 0
                self.actions[ids] = 0.0
                self.last_actions[ids] = 0.0
                self.st = self.tw.state()
            self._obs = self.observations()
            return self._obs, rew, done.long(), extras

        def rewards(self, done_shot, fell):
            tw = self.tw
            mine = tw.live & tw.turn
            d = torch.linalg.vector_norm(self.rk_prev - tw.shuttle_pos, dim=-1)
            hit = tw.hit_now
            good = hit & tw.ret["good"]
            depth = (tw.ret["end"][:, 1] / self.court.Y).clamp(0, 1)
            vo = tw.hit["v_out"]
            a, la = self.actions, self.last_actions
            terms = {
                "near": 0.05 * mine.float() * torch.exp(-(d / 0.3) ** 2),
                "closest": (done_shot & ~hit).float() * (torch.exp(-(tw.d_min / 0.4) ** 2) +
                                                         torch.exp(-(tw.d_min / 0.12) ** 2)),
                "hit": 2.0 * hit.float(),
                "forward": 1.0 * hit.float() * ((vo[:, 1] / 6.0).clamp(-1, 1) + (vo[:, 2] / 6.0).clamp(-0.5, 0.5)),
                "good": 4.0 * good.float(),
                "deep": 2.0 * good.float() * depth,
                "body": -1.0 * (done_shot & (tw.event == SG.BODY)).float(),
                "fell": -5.0 * fell.float(),
                "act_rate": -0.002 * ((a - la) ** 2).sum(-1),
                "tilt": -0.002 * tw.tilt_deg(),
            }
            return sum(terms.values()), terms

    tw = SG.ShuttleTwin(model, chain, num_envs=num_envs, device=device, seed=seed, **kw)
    return ReceiveTask(tw, seed=seed)


def _file(name):
    for p in (os.path.join(HERE, name), f"/opt/robot/{name}"):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(name)


def runner(env, log_dir, iters, seed=0):
    """rsl_rl's runner (mjlab's), PPO with this example's settings."""
    from dataclasses import asdict
    from mjlab.rl.config import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    from mjlab.rl.runner import MjlabOnPolicyRunner
    cfg = RslRlOnPolicyRunnerCfg(
        seed=seed, num_steps_per_env=24, max_iterations=iters, save_interval=50, experiment_name="receive",
        logger="tensorboard", upload_model=False,
        actor=RslRlModelCfg(hidden_dims=(256, 256, 128), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.2,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(256, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.003, learning_rate=3e-4, schedule="adaptive",
                                       desired_kl=0.01, num_learning_epochs=5, num_mini_batches=4, gamma=0.99,
                                       lam=0.95, max_grad_norm=1.0))
    return MjlabOnPolicyRunner(env, asdict(cfg), log_dir, device=str(env.device))


def evaluate(env, n_eps: int, policy=None) -> dict:
    """Run until n_eps launched episodes ended: hit / good / body / fall shares (policy: obs -> actions; None: zeros)."""
    import torch
    env.stats = {"n": 0, "hit": 0, "good": 0, "body": 0, "fell": 0}
    obs = env.get_observations()
    while env.stats["n"] < n_eps:
        with torch.no_grad():
            act = policy(obs) if policy is not None else torch.zeros(env.num_envs, env.num_actions, device=env.device)
        obs, _, _, _ = env.step(act)
    s = env.stats
    return {k: (s[k] / s["n"] if k != "n" else s["n"]) for k in s}


def main(argv=None):
    ap = argparse.ArgumentParser(description="the receive example: PPO on the shuttle twin")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--minutes", type=float, default=20.0, help="stop after this many minutes of training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="receive_ppo")
    ap.add_argument("--resume", default=None, help="a model_<it>.pt to continue from, or 'auto' (the newest in --out)")
    ap.add_argument("--eval", type=int, default=0, help="evaluate this many episodes (with --resume: that policy)")
    a = ap.parse_args(argv)
    import torch
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    env = make_env(a.envs, a.device, a.seed)
    print(json.dumps({"setup_s": round(time.time() - t0, 1), "twin": env.tw.info()}, default=str), flush=True)
    run = runner(env, out, a.iters, a.seed)
    done = 0
    if a.resume == "auto":
        import glob
        cks = sorted(glob.glob(os.path.join(out, "model_*.pt")), key=lambda p: int(p.rsplit("_", 1)[1][:-3]))
        a.resume = cks[-1] if cks else None
    if a.resume:
        run.load(a.resume)
        done = int(a.resume.rsplit("_", 1)[1][:-3])
        run.current_learning_iteration = done
    if a.eval:
        pol = run.get_inference_policy(device=env.device) if a.resume else None
        r = evaluate(env, a.eval, (lambda o: pol(o)) if pol is not None else None)
        print(json.dumps({"eval": r, "policy": a.resume}), flush=True)
        return
    t1 = time.time()
    while done < a.iters and time.time() - t1 < 60 * a.minutes:
        env.stats = {"n": 0, "hit": 0, "good": 0, "body": 0, "fell": 0}
        run.learn(10, init_at_random_ep_len=False)
        done += 10
        s = env.stats
        row = {"iter": done, "wall_s": round(time.time() - t1, 1), "episodes": s["n"],
               **{k: round(s[k] / max(1, s["n"]), 4) for k in ("hit", "good", "body", "fell")}}
        print(json.dumps(row), flush=True)
        with open(os.path.join(out, "curve.jsonl"), "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if done % 50 == 0:
            run.save(os.path.join(out, f"model_{done}.pt"))
            export(run, os.path.join(out, "policy.npz"))
    run.save(os.path.join(out, f"model_{done}.pt"))
    export(run, os.path.join(out, "policy.npz"))
    print(json.dumps({"iters": done, "train_s": round(time.time() - t1, 1),
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}), flush=True)


if __name__ == "__main__":
    main()
