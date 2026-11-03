"""Closed-loop parity of the PRACTICE RACER (PPTRAIN): the trained policy flies race.Race (MuJoCo, the match world's
physics and referee) through the deployment code (practice_player/racer.py: observe + Policy, decision every 3 steps,
effect at once, as the practice service applies it: every 3, L = 0); the same commands and gusts are replayed in the
training env (float64, effect delay d = 0). Compares: the observation (deployment vs training env), positions, gate
crossings and the end of the flight (contact model: the training env's 0.19 m sphere vs MuJoCo's geoms).

python parity.py POLICY.npz OUT.json [seeds...]"""
import json
import math
import sys

import numpy as np
import torch

import race as R
import racer as RP
import rlenv
import dronevec as DV


def truth_world(r):
    """plugin.Drone.truth_world's course part for a single-player race.Race."""
    return {"gates": [{"center": g.center.tolist(), "yaw": float(g.yaw)} for g in r.gates],
            "panels": [{"center": p.center.tolist(), "yaw": float(p.yaw)} for p in r.panels],
            "shutters": [{"gate": int(h.gate.number), "amplitude": float(h.amplitude), "width": float(h.width),
                          "period": float(h.period), "phase": float(h.phase)} for h in r.shutters],
            "wind_mean_m_s": float(r.cfg["wind"]), "others": []}


def fly_race(seed, level, policy, max_steps=9000):
    r = R.Race(seed, level, 1)
    course = RP.Course(truth_world(r))
    c = r.crafts["A"]
    pending = np.array([2 * c.command["throttle"] - 1, 0, 0, 0.0])
    acts, gusts, obs, poss = [], [], [], []
    queue = None
    phys = dict(duty_max=0, duty_idle=0, n=0, w_max=0.0, speed_max=0.0, acc_max=0.0, tilt_max=0.0, cross=[],
                rate_sat=0, n_cmd=0, thr_full=0)
    prev_v = c.vel().copy()
    for k in range(max_steps):
        if k % 3 == 0:
            st = r.status(truth=True)
            o = RP.observe(course, st["robot"], st["gates_passed"], st["time_s"], pending)
            a = policy(o)
            queue = RP.command_of(a)
            # the exact action the command stands for (the env maps action -> command without rounding)
            acts.append(np.array([2 * queue["throttle"] - 1, *(np.array(queue["rates"]) / R.RATE_MAX)]))
            phys["n_cmd"] += 1
            phys["rate_sat"] += int(np.any(np.abs(a[1:]) >= 0.999))
            phys["thr_full"] += int(a[0] >= 0.999)
            pending = a
            r.act({x: queue[x] for x in ("throttle", "rates", "duration")})   # at once (L = 0)
            obs.append(o)
            poss.append(c.pos().copy())
        before = c.passed
        r.step()
        gusts.append(r.gust.copy())
        d = c.duty
        phys["n"] += 1
        phys["duty_max"] += int((d >= 1.0 - 1e-9).any())
        phys["duty_idle"] += int((d <= R.FC["idle_duty"] + 1e-9).any())
        w = r.data.qvel[c.va + 3:c.va + 6]
        phys["w_max"] = max(phys["w_max"], float(np.abs(w).max()))
        v = c.vel().copy()
        phys["speed_max"] = max(phys["speed_max"], float(np.linalg.norm(v)))
        if not r.done:
            phys["acc_max"] = max(phys["acc_max"], float(np.linalg.norm(v - prev_v)) / R.DT)
        prev_v = v
        q = r.data.qpos[c.qa + 3:c.qa + 7]
        zb = RP.quat_mat(q)[:, 2]
        phys["tilt_max"] = max(phys["tilt_max"], float(np.degrees(np.arccos(np.clip(zb[2], -1, 1)))))
        if c.passed > before and c.passed <= c.total:
            g = r.gates[(c.passed - 1) % r.n]
            lp = g.local(c.pos())
            phys["cross"].append([float(lp[1]), float(lp[2])])
        if r.done:
            break
    return r, acts, gusts, obs, poss, phys


def replay(r, seed, level, acts, gusts):
    bank = DV.make_bank([(seed, level)])
    env = rlenv.Env(bank, 1, "cpu", torch.float64, cfg=dict(p_startline=1.0, p_other=0.0, max_steps=10 ** 6,
                                                            level_p=tuple(float(L == level) for L in (1, 2, 3))))
    ph = env.ph
    c = r.crafts["A"]
    ph.pos[0] = torch.as_tensor(c.start, dtype=torch.float64)
    ph.vel[0], ph.w[0] = 0, 0
    ph.quat[0] = torch.tensor([1.0, 0, 0, 0], dtype=torch.float64)
    ph.init_hover(torch.tensor([0]))
    ph.t[0] = 0
    ph.wind_phase[0] = torch.as_tensor(r.wind_phase)
    ph.wind_amp[0], ph.gust_sigma[0] = r.cfg["wind"], r.cfg["gust"]
    for i, s in enumerate(r.shutters):
        env.sh_per[0, i], env.sh_pha[0, i] = s.period, s.phase
        env.E["per"][0, i], env.E["pha"][0, i] = s.period, s.phase
    env.passed[0] = 0
    env.cmd_thr[0], env.cmd_left[0] = ph.duty[0, 0], 0
    env.cmd_rates[0] = 0
    env.pend[0] = torch.tensor([2 * float(ph.duty[0, 0]) - 1, 0, 0, 0], dtype=torch.float64)
    env.has_pend[0] = False
    env.delay[0] = 0
    env.o_on[0] = False
    env.o_crash[0] = -1
    it = iter(list(gusts) + [gusts[-1]] * 3)       # the step that ends the race: the env runs its whole decision

    def fake_gust(noise=None):
        ph.gust = torch.as_tensor(next(it), dtype=torch.float64)[None]
    ph.update_gust = fake_gust
    env.reset = lambda idx: None                     # no auto-reset: we stop at the first end
    obs, poss, events = [env.observe()[0].numpy()], [], []
    for j, a in enumerate(acts):
        poss.append(ph.pos[0].numpy().copy())
        try:
            o, rew, d, tr, of, info = env.step(torch.as_tensor(a)[None])
        except StopIteration:
            break
        obs.append(o[0].numpy())
        if bool(d[0]):
            events.append(dict(decision=j, crash=bool(info["crash"][0]), finished=bool(info["finished"][0]),
                               passed=int(info["passed"][0]), t=float(info["t"][0])))
            break
    return obs, poss, events, int(env.passed[0])


def main():
    pol = RP.Policy(sys.argv[1])
    seeds = [int(x) for x in sys.argv[3:]] or list(range(1, 11))
    rows = []
    for level in (1, 2, 3):
        for seed in seeds:
            r, acts, gusts, obs_d, pos_d, phys = fly_race(seed, level, pol)
            cr = np.abs(np.array(phys["cross"])) if phys["cross"] else np.zeros((1, 2))
            phys_row = dict(duty_full_share=round(phys["duty_max"] / phys["n"], 4),
                            duty_idle_share=round(phys["duty_idle"] / phys["n"], 4),
                            thr_cmd_full_share=round(phys["thr_full"] / max(1, phys["n_cmd"]), 4),
                            rate_cmd_sat_share=round(phys["rate_sat"] / max(1, phys["n_cmd"]), 4),
                            w_max_deg_s=round(float(np.degrees(phys["w_max"])), 1),
                            speed_max=round(phys["speed_max"], 2), acc_max_g=round(phys["acc_max"] / 9.81, 2),
                            tilt_max_deg=round(phys["tilt_max"], 1),
                            cross_abs_max=[round(float(x), 3) for x in cr.max(0)],
                            cross_abs_mean=[round(float(x), 3) for x in cr.mean(0)])
            c = r.crafts["A"]
            obs_e, pos_e, ev, passed_e = replay(r, seed, level, acts, gusts)
            n = min(len(obs_d), len(obs_e), len(pos_e))
            dob = max(float(np.abs(obs_d[i] - obs_e[i]).max()) for i in range(n))
            dpos = max(float(np.linalg.norm(pos_d[i] - pos_e[i])) for i in range(n))
            row = dict(level=level, seed=seed, race_reason=c.reason, race_hit=c.hit, race_passed=c.passed,
                       race_time=float(r.data.time), race_finish=c.gate_times[-1] if c.reason == "finished" else None,
                       env_events=ev, env_passed=passed_e, obs_maxdiff=dob, pos_maxdiff=dpos, decisions=n,
                       physics=phys_row)
            rows.append(row)
            print(json.dumps(row), flush=True)
    json.dump(rows, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
