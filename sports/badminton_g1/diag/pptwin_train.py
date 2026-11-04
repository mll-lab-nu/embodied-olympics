"""G1PPTWIN (11-03), platform diagnostics (not a seat file): trains the practice player's rally controller
(practice_player/twinstroke.py) with PPO in the GPU twin with the shuttle (seat/shuttle_gpu.ShuttleTwin).

    /opt/train/bin/python diag/pptwin_train.py --out DIR --minutes 17 [--resume auto] [--bank flights.json]

One robot per world, the full G1: the platform's walking policy (rl/g1_walk.npz, frozen, every 2 control steps) on the
legs and the waist with engref's position controller towards the pelvis target, the learned policy on the target's
offset, the waist offset and the right arm (twinstroke.rows_of), every 10 ms, with the shuttle's true state.

An episode is a short rally from one side:
  * serve (SERVE_P): the robot at the practice player's receive stance (engref RECV_STANCE) of a random service court,
    standing; at once a legal serve into that court: one of the measured G1 serves (the 13 match serve types, the
    reference's 30 + 48 measured serves, sweeps; --bank, perturbed) or ShotSampler.serves;
  * rally (the third stroke and later): the robot near its serve spot (just served) or anywhere on its half, the
    policy walking from the start; after 0.4-1.2 s an incoming rally shot: from the self-play bank (this policy's own
    good returns of every world, mirrored to the far half: the shots a G1 like it plays) or ShotSampler.rally;
  * after a good return, with CONT_P, the next incoming shot (self-play bank or sampler) after the return's flight and
    0.25-0.7 s more: rallies of several strokes, walking and recovering in between; an episode ends at a miss, a bad
    return, a fall, 1 s after the last good return when no shot follows, or after EPISODE_S.
Rewards: racket near the shuttle, hit, forward / up, good return (over the net, inside the far court), deep, far from
where the incoming shot came from (the opponent), recovering upright after the hit; falls, body touches, the net zone,
tilt and action rate cost.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
for _p in (os.path.join(SPORT, "seat"), os.path.join(SPORT, "practice_player"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

EPISODE_S = 12.0
SERVE_P = 0.45
CONT_P = 0.75
BANK_P = 0.5                 # rally shots from the self-play bank (once it holds BANK_MIN)
BANK_MIN = 4000
W_DEEP, W_AWAY, W_MARGIN, W_BAD = 1.5, 1.5, 0.0, 0.0   # good-return bonuses: depth, far from the incoming shot's origin, inside the lines
REAL_SERVE_P = 0.6           # serves from the measured G1 serves (--bank) instead of ShotSampler
RECV_STANCE = {True: (0.15, 0.3), False: (-0.05, 0.0)}    # engref RECV_STANCE, from the serve spots
SPOT = {True: (0.268, -1.6), False: (-0.768, -1.6)}


def make_env(num_envs: int, device: str = "cuda:0", seed: int = 0, bank_path: str | None = None, **kw):
    import torch
    from tensordict import TensorDict
    import shuttle_gpu as SG
    from bodies.gpu import rl as RL
    import court as C
    import twinstroke as TS

    model = _file("g1_badminton_robot_only.xml")
    chain = _file("g1_badminton_chain.json")
    W = np.load(os.path.join(SPORT, "practice_player", "rl", "g1_walk.npz"), allow_pickle=False)
    wmeta = json.loads(str(W["meta"]))

    class Walker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mean = torch.as_tensor(W["norm_mean"], dtype=torch.float32)
            self.std = torch.as_tensor(W["norm_std"], dtype=torch.float32) + float(W["norm_eps"])
            self.Ws = []
            i = 0
            while f"W{i}" in W:
                self.Ws.append((torch.as_tensor(W[f"W{i}"], dtype=torch.float32),
                                torch.as_tensor(W[f"b{i}"], dtype=torch.float32)))
                i += 1

        def to_(self, dev):
            self.mean, self.std = self.mean.to(dev), self.std.to(dev)
            self.Ws = [(a.to(dev), b.to(dev)) for a, b in self.Ws]
            return self

        def __call__(self, o):
            x = (o - self.mean) / self.std
            for i, (A, b) in enumerate(self.Ws):
                x = x @ A.T + b
                if i + 1 < len(self.Ws):
                    x = torch.nn.functional.elu(x)
            return x[:, :15]

    class RallyTask(RL.TwinEnv):
        episode_s = EPISODE_S

        def __init__(self, tw, seed=0):
            dev, N = tw.dev, tw.n_envs
            self.gen = torch.Generator(device=dev)
            self.gen.manual_seed(seed)
            self.court = C.COURT
            self.sampler = SG.ShotSampler(device=dev, seed=seed)
            self.serve_bank = {r: self.sampler.serves(60000, right=r) for r in (True, False)}
            self.rally_bank = self.sampler.rally(120000, hit_z=(0.6, 1.8), speed=(3.0, 11.0))
            self.real = {True: None, False: None}
            if bank_path:
                fl = json.load(open(bank_path))
                for r in (True, False):
                    sel = [f for f in fl if bool(f["right"]) == r]
                    if sel:
                        self.real[r] = (torch.tensor([f["p0"] for f in sel], dtype=torch.float32, device=dev),
                                        torch.tensor([f["v0"] for f in sel], dtype=torch.float32, device=dev))
            self.walker = Walker().to_(dev)
            self.w_scale = float(wmeta["action_scale"])
            self.w_rest = torch.as_tensor(wmeta["rest_q"], dtype=torch.float32, device=dev)
            self.w_cmd_scale = torch.as_tensor(wmeta["cmd_scale"], dtype=torch.float32, device=dev)
            self.w_period, self.w_pmin = float(wmeta["period_s"]), float(wmeta.get("period_min_s", wmeta["period_s"]))
            self.rest = torch.as_tensor(TS.REST_Q, dtype=torch.float32, device=dev)
            z3 = lambda: torch.zeros(N, 3, device=dev)  # noqa: E731
            zb = lambda: torch.zeros(N, dtype=torch.bool, device=dev)  # noqa: E731
            zf = lambda: torch.zeros(N, device=dev)  # noqa: E731
            self.phase, self.w_act = zf(), torch.zeros(N, 15, device=dev)
            self.walk15 = self.w_rest[:15].expand(N, -1).clone()
            self.k_ctl = torch.zeros(N, dtype=torch.long, device=dev)
            self.kind = torch.zeros(N, dtype=torch.long, device=dev)          # 1 serve, 0 rally
            self.pend = zb()                                                  # a shot waiting for its step
            self.pend_k = torch.zeros(N, dtype=torch.long, device=dev)
            self.pend_p, self.pend_v = z3(), z3()
            self.n_shots = torch.zeros(N, dtype=torch.long, device=dev)       # shots launched this episode
            self.end_k = torch.full((N,), 10 ** 9, dtype=torch.long, device=dev)   # the episode's end (recovery)
            self.mine_prev = zb()
            self.thr = torch.zeros(N, len(TS.THROUGH_Z), 3, device=dev)
            self.thr_k = torch.zeros(N, dtype=torch.long, device=dev)
            self.origin = torch.zeros(N, 2, device=dev)
            self.hit_k = torch.full((N,), -1, dtype=torch.long, device=dev)
            self.sp_bank = torch.zeros(50000, 6, device=dev)
            self.sp_n = 0
            self.sp_i = 0
            self.stats = self._zero_stats()
            self.term_info = zb()
            self.kp, self.kd = tw.kp0.clone(), tw.kd0.clone()
            self.ep_shots = zf()
            self.rk_c = z3()
            self.actions = torch.zeros(N, TS.ACT_DIM, device=dev)
            self._mine, self._thr = zb(), self.thr.clone()
            super().__init__(tw)
            self.num_actions = TS.ACT_DIM
            self.actions = torch.zeros(N, TS.ACT_DIM, device=dev)
            self.last_actions = torch.zeros_like(self.actions)
            self._obs = self.observations()

        @staticmethod
        def _zero_stats():
            return {k: 0 for k in ("n_srv", "hit_srv", "good_srv", "n_ral", "hit_ral", "good_ral", "body", "fell",
                                   "eps", "rally_good", "miss_srv", "miss_ral")}

        @property
        def common_step_counter(self) -> int:
            return int(self.tw.k.max().item())

        @common_step_counter.setter
        def common_step_counter(self, v):
            pass

        def _u(self, n, lo, hi):
            return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.device)

        def _pick(self, n, P, V):
            j = torch.randint(0, P.shape[0], (n,), generator=self.gen, device=self.device)
            return P[j], V[j]

        def _serves(self, right):
            """Serves into the right (bool (k,)) courts: measured G1 serves (perturbed) or the sampler's."""
            k = len(right)
            p, v = torch.zeros(k, 3, device=self.device), torch.zeros(k, 3, device=self.device)
            for r in (True, False):
                sel = (right == r).nonzero().flatten()
                if not len(sel):
                    continue
                sb = self.serve_bank[r]
                ps, vs = self._pick(len(sel), sb["p"], sb["v"])
                if self.real[r] is not None:
                    pr, vr = self._pick(len(sel), *self.real[r])
                    vr = vr * (1 + 0.03 * torch.randn(vr.shape, generator=self.gen, device=self.device))
                    pr = pr + 0.03 * torch.randn(pr.shape, generator=self.gen, device=self.device)
                    use = (torch.rand(len(sel), generator=self.gen, device=self.device) < REAL_SERVE_P)[:, None]
                    ps, vs = torch.where(use, pr, ps), torch.where(use, vr, vs)
                p[sel], v[sel] = ps, vs
            return p, v

        def _rally_shots(self, k):
            p, v = self._pick(k, self.rally_bank["p"], self.rally_bank["v"])
            if self.sp_n >= BANK_MIN:
                bp, bv = self._pick(k, self.sp_bank[:self.sp_n, :3], self.sp_bank[:self.sp_n, 3:])
                use = (torch.rand(k, generator=self.gen, device=self.device) < BANK_P)[:, None]
                p, v = torch.where(use, bp, p), torch.where(use, bv, v)
            return p, v

        def reset_envs(self, ids):
            k = len(ids)
            if k == 0:
                return
            dev = self.device
            srv = torch.rand(k, generator=self.gen, device=dev) < SERVE_P
            right = torch.rand(k, generator=self.gen, device=dev) < 0.5
            # serve receive: the stance of that court; rally: just served (the spot) or anywhere on the half
            st_r = torch.tensor([SPOT[True][0] + RECV_STANCE[True][0], SPOT[True][1] + RECV_STANCE[True][1]], device=dev)
            st_l = torch.tensor([SPOT[False][0] + RECV_STANCE[False][0], SPOT[False][1] + RECV_STANCE[False][1]],
                                device=dev)
            xy_srv = torch.where(right[:, None], st_r, st_l) + 0.04 * torch.randn(k, 2, generator=self.gen, device=dev)
            spot = torch.where(right[:, None], torch.tensor(SPOT[True], device=dev), torch.tensor(SPOT[False], device=dev))
            anyw = torch.stack([self._u(k, -0.85, 0.85), self._u(k, -2.4, -0.8)], -1)
            just = torch.rand(k, generator=self.gen, device=dev) < 0.5
            xy_ral = torch.where(just[:, None], spot + 0.08 * torch.randn(k, 2, generator=self.gen, device=dev), anyw)
            xy = torch.where(srv[:, None], xy_srv, xy_ral)
            pos = torch.cat([xy, torch.full((k, 1), float(self.tw.base_z), device=dev)], -1)
            yaw = math.pi / 2 + self._u(k, -0.05, 0.05)
            self.st = self.tw.reset(env_ids=ids, pos=pos, yaw=yaw)
            self.kind[ids] = srv.long()
            self.phase[ids] = 0.0
            self.w_act[ids] = 0.0
            self.walk15[ids] = self.w_rest[:15]
            self.k_ctl[ids] = 0
            ps, vs = self._serves(right)
            pr, vr = self._rally_shots(k)
            self.pend[ids] = True
            self.pend_p[ids] = torch.where(srv[:, None], ps, pr)
            self.pend_v[ids] = torch.where(srv[:, None], vs, vr)
            self.pend_k[ids] = self.tw.k[ids] + torch.where(srv, torch.zeros_like(ids),
                                                             torch.randint(40, 120, (k,), generator=self.gen, device=dev))
            self.n_shots[ids] = 0
            self.end_k[ids] = 10 ** 9
            self.mine_prev[ids] = False
            self.thr[ids] = 0.0
            self.thr[ids, :, 2] = -1.0
            self.origin[ids] = 0.0
            self.hit_k[ids] = -1
            self.ep_shots[ids] = 0.0

        def _launch_due(self):
            due = self.pend & (self.tw.k >= self.pend_k)
            if bool(due.any()):
                ids = due.nonzero().flatten()
                self.tw.launch(ids, self.pend_p[ids], self.pend_v[ids])
                self.pend[ids] = False
                self.n_shots[ids] += 1

        def _shot_state(self):
            """The shuttle seen by the controller (mine: yours to hit), its descent points on a new shot."""
            tw = self.tw
            mine = tw.live & tw.turn
            new = mine & ~self.mine_prev
            if bool(new.any()):
                ids = new.nonzero().flatten()
                p, v = tw.shuttle_pos[ids], tw.shuttle_vel[ids]
                for i, z in enumerate(TS.THROUGH_Z):
                    f = SG.fly(p, v, z_through=z)
                    t = f["t_through"].float()
                    self.thr[ids, i, :2] = f["through"][:, :2].float()
                    self.thr[ids, i, 2] = torch.where(t > 0, t, torch.full_like(t, -1.0))
                self.thr_k[ids] = tw.k[ids]
                self.origin[ids] = p[:, :2]
            self.mine_prev = mine
            el = (tw.k - self.thr_k).float() * TS.DT
            thr = self.thr.clone()
            thr[:, :, 2] = torch.where(self.thr[:, :, 2] > 0, self.thr[:, :, 2] - el[:, None], torch.full_like(el[:, None], -1.0))
            return mine, thr

        def _robot(self):
            st, tw = self.st, self.tw
            q = st["root_quat"]
            w, x, y, z = q.unbind(-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            grav = RL.quat_rotate_inverse(q, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3))
            c, _ = tw.racket()
            J = tw.point_jacobian(c)
            rkv = (J * tw.qvel.float()[..., None]).sum(1)
            return yaw, grav, c, rkv

        def observations(self, mine=None, thr=None):
            if self.actions.shape[-1] != TS.ACT_DIM:              # (RL.TwinEnv's __init__: one action per joint)
                self.actions = torch.zeros(self.num_envs, TS.ACT_DIM, device=self.device)
            tw, st = self.tw, self.st
            if mine is None:
                mine, thr = self._shot_state()
            self._mine, self._thr = mine, thr
            yaw, grav, rk, rkv = self._robot()
            self._yaw, self._grav, self._rk = yaw, grav, rk
            m = mine[:, None]
            s = {"grav": grav, "gyro": st["root_ang_vel"], "vxy": st["root_lin_vel"][:, :2], "xy": st["root_pos"][:, :2],
                 "yaw": yaw, "jp": st["joint_pos"] - self.rest, "jv": st["joint_vel"], "phase": self.phase,
                 "last": self.actions, "rk": rk, "rkv": rkv, "mine": mine,
                 "sp": torch.where(m, tw.shuttle_pos, torch.zeros_like(tw.shuttle_pos)),
                 "sv": torch.where(m, tw.shuttle_vel, torch.zeros_like(tw.shuttle_vel)),
                 "thr": thr, "origin": self.origin}
            a = TS.obs_of(s)
            dt_pend = torch.where(self.pend, (self.pend_k - tw.k).float() * TS.DT, torch.zeros_like(self.phase))
            crit = torch.cat([a, (tw.shuttle_pos - st["root_pos"]) * m, tw.shuttle_vel * 0.2 * m,
                              tw.d_min[:, None].clamp(max=2.0), dt_pend[:, None].clamp(max=3.0),
                              self.kind[:, None].float(), st["root_pos"][:, 2:3]], -1)
            return TensorDict({"actor": a, "critic": crit}, batch_size=[self.num_envs])

        def _walker_step(self, a, mine, thr, yaw, grav):
            st = self.st
            go = (self.k_ctl % 2) == 0
            xy, vxy = st["root_pos"][:, :2], st["root_lin_vel"][:, :2]
            tx, ty, t_rem = TS.plan_target(xy[:, 0], xy[:, 1], yaw, mine, thr[:, TS.PLAN_Z, 0], thr[:, TS.PLAN_Z, 1],
                                           thr[:, TS.PLAN_Z, 2], a[:, 0], a[:, 1])
            cmd = TS.command(xy[:, 0], xy[:, 1], vxy[:, 0], vxy[:, 1], yaw, tx, ty, t_rem)
            o = TS.walker_obs(grav, st["root_ang_vel"], vxy, yaw, cmd, st["joint_pos"] - self.w_rest, st["joint_vel"],
                              self.tw.row[:, 15:29] - self.w_rest[15:29], self.w_act, self.phase,
                              torch.zeros_like(yaw), self.w_cmd_scale)
            act = torch.clamp(self.walker(o), -10.0, 10.0)
            sp = torch.clamp(cmd[:, :2].norm(dim=-1) / 2.0, 0.0, 1.0)
            period = self.w_period - (self.w_period - self.w_pmin) * sp
            g = go[:, None]
            self.w_act = torch.where(g, act, self.w_act)
            self.walk15 = torch.where(g, self.w_rest[:15] + self.w_scale * act, self.walk15)
            self.phase = torch.where(go, torch.remainder(self.phase + 0.02 / period, 1.0), self.phase)
            self.k_ctl += 1

        def step(self, actions):
            tw = self.tw
            self.last_actions = self.actions
            self.actions = torch.clamp(actions, -TS.ACT_CLIP, TS.ACT_CLIP)
            self._walker_step(self.actions, self._mine, self._thr, self._yaw, self._grav)
            self._launch_due()
            self.st = tw.step(TS.rows_of(self.rest, self.walk15, self.actions), kp=self.kp, kd=self.kd)
            self.episode_length_buf += 1
            mine_before = self._mine
            hit = tw.hit_now
            good = hit & tw.ret["good"]
            low = tw.live & tw.turn & (tw.shuttle_pos[:, 2] < 0.25)
            miss = (mine_before & ~hit & (tw.ended_now | low))
            bad = hit & ~good
            fell = (self.st["root_pos"][:, 2] < 0.5) | (tw.tilt_deg() > 50.0)
            # what follows a good return: the next shot (CONT_P) or the end after 1 s of recovery
            if bool(good.any()):
                ids = good.nonzero().flatten()
                self.hit_k[ids] = tw.k[ids]
                cont = torch.rand(len(ids), generator=self.gen, device=self.device) < CONT_P
                ret_steps = (tw.ret["t"][ids] / TS.DT).long()
                nk = tw.k[ids] + ret_steps + torch.randint(25, 70, (len(ids),), generator=self.gen, device=self.device)
                p, v = self._rally_shots(len(ids))
                c_ids = ids[cont]
                self.pend[c_ids] = True
                self.pend_k[c_ids] = nk[cont]
                self.pend_p[c_ids], self.pend_v[c_ids] = p[cont], v[cont]
                self.end_k[ids[~cont]] = tw.k[ids[~cont]] + 100
                # the self-play bank: this return as an incoming shot from the far half
                po, vo = SG.mirror(tw.hit["p_out"][ids]), SG.mirror(tw.hit["v_out"][ids])
                n = len(ids)
                j = (torch.arange(n, device=self.device) + self.sp_i) % self.sp_bank.shape[0]
                self.sp_bank[j] = torch.cat([po, vo], -1)
                self.sp_i = int((self.sp_i + n) % self.sp_bank.shape[0])
                self.sp_n = min(self.sp_bank.shape[0], self.sp_n + n)
            recovered = (tw.k >= self.end_k) & ~fell
            rew, terms = self.rewards(hit, good, miss, fell, recovered)
            term = fell | miss | bad | recovered
            trunc = self.episode_length_buf >= self.max_episode_length
            done = term | trunc
            extras = {"time_outs": trunc & ~term, "log": {f"Reward/{k}": v.mean().item() for k, v in terms.items()}}
            S = self.stats
            srv_shot = (self.n_shots == 1) & (self.kind == 1)
            S["n_srv"] += int(((hit | miss) & srv_shot).sum())
            S["hit_srv"] += int((hit & srv_shot).sum())
            S["good_srv"] += int((good & srv_shot).sum())
            S["n_ral"] += int(((hit | miss) & ~srv_shot).sum())
            S["hit_ral"] += int((hit & ~srv_shot).sum())
            S["good_ral"] += int((good & ~srv_shot).sum())
            S["body"] += int((miss & (tw.event == SG.BODY)).sum())
            S["fell"] += int(fell.sum())
            ids = done.nonzero().flatten()
            if len(ids):
                S["eps"] += len(ids)
                self.reset_envs(ids)
                self.episode_length_buf[ids] = 0
                self.actions[ids] = 0.0
                self.last_actions[ids] = 0.0
                self.st = tw.state()
            self._obs = self.observations()
            return self._obs, rew, done.long(), extras

        def rewards(self, hit, good, miss, fell, recovered):
            tw = self.tw
            mine = self._mine
            d = torch.linalg.vector_norm(self._rk - tw.shuttle_pos, dim=-1)
            depth = (tw.ret["end"][:, 1] / self.court.Y).clamp(0, 1)
            away = (torch.linalg.vector_norm(tw.ret["end"][:, :2] - self.origin, dim=-1) / 2.0).clamp(0, 1)
            e = tw.ret["end"]
            margin = (torch.minimum(self.court.X - e[:, 0].abs(), self.court.Y - e[:, 1]) / 0.25).clamp(0, 1)
            vo = tw.hit["v_out"]
            a, la = self.actions, self.last_actions
            y = self.st["root_pos"][:, 1]
            terms = {
                "near": 0.03 * mine.float() * torch.exp(-(d / 0.3) ** 2),
                "closest": miss.float() * (torch.exp(-(tw.d_min / 0.4) ** 2) + torch.exp(-(tw.d_min / 0.12) ** 2)),
                "hit": 2.0 * hit.float(),
                "forward": 1.0 * hit.float() * ((vo[:, 1] / 6.0).clamp(-1, 1) + (vo[:, 2] / 6.0).clamp(-0.5, 0.5)),
                "good": 5.0 * good.float(),
                "deep": W_DEEP * good.float() * depth,
                "away": W_AWAY * good.float() * away,
                "margin": W_MARGIN * good.float() * margin,
                "bad": -W_BAD * (hit & ~good).float(),
                "recover": 1.0 * recovered.float(),
                "body": -1.0 * (miss & (tw.event == SG.BODY)).float(),
                "fell": -6.0 * fell.float(),
                "netzone": -0.05 * (y > -0.45).float(),
                "act_rate": -0.002 * ((a - la) ** 2).sum(-1),
                "tilt": -0.002 * tw.tilt_deg(),
            }
            return sum(terms.values()), terms

    tw = SG.ShuttleTwin(model, chain, num_envs=num_envs, device=device, seed=seed, **kw)
    return RallyTask(tw, seed=seed)


def _file(name):
    for p in (os.path.join(SPORT, "seat", name), f"/opt/robot/{name}"):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(name)


def runner(env, log_dir, iters, seed=0, init_std=0.3, lr=3e-4):
    from dataclasses import asdict
    from mjlab.rl.config import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    from mjlab.rl.runner import MjlabOnPolicyRunner
    cfg = RslRlOnPolicyRunnerCfg(
        seed=seed, num_steps_per_env=32, max_iterations=iters, save_interval=50, experiment_name="pptwin",
        logger="tensorboard", upload_model=False,
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": init_std,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.003, learning_rate=lr, schedule="adaptive",
                                       desired_kl=0.01, num_learning_epochs=5, num_mini_batches=4, gamma=0.99,
                                       lam=0.95, max_grad_norm=1.0))
    return MjlabOnPolicyRunner(env, asdict(cfg), log_dir, device=str(env.device))


def export(run, path):
    import torch
    import twinstroke as TS
    actor = run.alg.get_policy() if hasattr(run.alg, "get_policy") else run.alg.actor
    norm = actor.obs_normalizer
    lin = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)]
    out = {"norm_mean": norm._mean.squeeze(0).cpu().numpy(), "norm_std": norm._std.squeeze(0).cpu().numpy(),
           "norm_eps": np.array(float(norm.eps))}
    for i, m in enumerate(lin):
        out[f"W{i}"] = m.weight.detach().cpu().numpy()
        out[f"b{i}"] = m.bias.detach().cpu().numpy()
    out["meta"] = np.array(json.dumps({"schema": "g1twinstroke/1", "obs_dim": TS.OBS_DIM, "act_dim": TS.ACT_DIM,
                                       "through_z": TS.THROUGH_Z, "trainer": "diag/pptwin_train.py"}))
    np.savez(path, **out)


def summarize(S):
    f = lambda a, b: round(S[a] / max(1, S[b]), 4)  # noqa: E731
    return {"srv_n": S["n_srv"], "srv_hit": f("hit_srv", "n_srv"), "srv_good": f("good_srv", "n_srv"),
            "ral_n": S["n_ral"], "ral_hit": f("hit_ral", "n_ral"), "ral_good": f("good_ral", "n_ral"),
            "fell_per_ep": f("fell", "eps"), "body": S["body"], "eps": S["eps"]}


def evaluate(env, steps, policy):
    import torch
    env.stats = env._zero_stats()
    obs = env.get_observations()
    for _ in range(steps):
        with torch.no_grad():
            act = policy(obs)
        obs, _, _, _ = env.step(act)
    return summarize(env.stats)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--minutes", type=float, default=17.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bank", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--eval", type=int, default=0, help="evaluate this many control steps (deterministic)")
    ap.add_argument("--init-std", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--serve-p", type=float, default=None)
    ap.add_argument("--real-serve-p", type=float, default=None)
    ap.add_argument("--cont-p", type=float, default=None)
    ap.add_argument("--w-deep", type=float, default=None)
    ap.add_argument("--w-away", type=float, default=None)
    ap.add_argument("--w-margin", type=float, default=None)
    ap.add_argument("--w-bad", type=float, default=None)
    ap.add_argument("--init-from", default=None, help="a model_<it>.pt of another run: its weights, a fresh run here")
    a = ap.parse_args(argv)
    global SERVE_P, REAL_SERVE_P, CONT_P, W_DEEP, W_AWAY, W_MARGIN, W_BAD
    W_BAD = W_BAD if a.w_bad is None else a.w_bad
    W_DEEP = W_DEEP if a.w_deep is None else a.w_deep
    W_AWAY = W_AWAY if a.w_away is None else a.w_away
    W_MARGIN = W_MARGIN if a.w_margin is None else a.w_margin
    SERVE_P = SERVE_P if a.serve_p is None else a.serve_p
    REAL_SERVE_P = REAL_SERVE_P if a.real_serve_p is None else a.real_serve_p
    CONT_P = CONT_P if a.cont_p is None else a.cont_p
    import torch
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    env = make_env(a.envs, a.device, a.seed, a.bank)
    print(json.dumps({"setup_s": round(time.time() - t0, 1), "obs": env._obs["actor"].shape[-1]}), flush=True)
    run = runner(env, out, a.iters, a.seed, a.init_std, a.lr)
    done = 0
    if a.resume == "auto":
        import glob
        cks = sorted(glob.glob(os.path.join(out, "model_*.pt")), key=lambda p: int(p.rsplit("_", 1)[1][:-3]))
        a.resume = cks[-1] if cks else None
    if a.init_from and not a.resume:
        run.load(a.init_from)
        print(json.dumps({"init_from": a.init_from}), flush=True)
    if a.resume:
        run.load(a.resume)
        done = int(a.resume.rsplit("_", 1)[1][:-3])
        run.current_learning_iteration = done
        bk = os.path.join(out, "spbank.pt")
        if os.path.exists(bk):
            b = torch.load(bk, map_location=env.device)
            env.sp_bank[:len(b)] = b
            env.sp_n = len(b)
    if a.eval:
        pol = run.get_inference_policy(device=env.device)
        print(json.dumps({"eval": evaluate(env, a.eval, lambda o: pol(o)), "policy": a.resume}), flush=True)
        return
    t1 = time.time()
    last_save = done
    while done < a.iters and time.time() - t1 < 60 * a.minutes:
        env.stats = env._zero_stats()
        run.learn(10, init_at_random_ep_len=False)
        done += 10
        row = {"iter": done, "wall_s": round(time.time() - t1, 1), "bank": env.sp_n, **summarize(env.stats)}
        print(json.dumps(row), flush=True)
        with open(os.path.join(out, "curve.jsonl"), "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if done - last_save >= 50:
            last_save = done
            run.save(os.path.join(out, f"model_{done}.pt"))
            export(run, os.path.join(out, "policy.npz"))
            torch.save(env.sp_bank[:env.sp_n].clone(), os.path.join(out, "spbank.pt"))
    run.save(os.path.join(out, f"model_{done}.pt"))
    export(run, os.path.join(out, "policy.npz"))
    torch.save(env.sp_bank[:env.sp_n].clone(), os.path.join(out, "spbank.pt"))
    print(json.dumps({"iters": done, "train_s": round(time.time() - t1, 1),
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}), flush=True)


if __name__ == "__main__":
    main()
