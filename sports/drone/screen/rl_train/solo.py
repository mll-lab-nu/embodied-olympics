"""Solo rounds of the RL policy in the match world (race.Race, single player) through the deployment code.
python3 solo.py POLICY.npz LEVEL SEED ROUNDS OUT.json   (run with cwd = the sim's sport dir on sys.path)"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/srv/sport")
import race as R  # noqa: E402
import rl_pilot as RP  # noqa: E402


def fly(pol, seed, level, rnd):
    r = R.Race(seed, level, rnd)
    course = RP.Course(seed, level, rnd)
    c = r.crafts["A"]
    pending = np.array([2 * c.command["throttle"] - 1, 0, 0, 0.0])
    queue = None
    duty_full = n = 0
    wmax = vmax = 0.0
    for k in range(int(180 / R.DT)):
        if k % 3 == 0:
            if queue is not None:
                r.act({x: queue[x] for x in ("throttle", "rates", "duration")})
            st = r.status(truth=True)
            a = pol(RP.observe(course, st["robot"], st["gates_passed"], st["time_s"], pending))
            queue = RP.command_of(a)
            pending = a
        r.step()
        n += 1
        duty_full += int((c.duty >= 1 - 1e-9).any())
        wmax = max(wmax, float(np.abs(r.data.qvel[c.va + 3:c.va + 6]).max()))
        vmax = max(vmax, float(np.linalg.norm(c.vel())))
        if r.done:
            break
    res = c.result()
    return dict(round=rnd, finished=res["finished"], time=res["finish_time_s"], passed=res["gates_passed"],
                total=res["gates_total"], reason=res["reason"], hit=res["hit"], duty_full=round(duty_full / n, 4),
                w_max_deg_s=round(float(np.degrees(wmax)), 1), v_max=round(vmax, 2))


if __name__ == "__main__":
    pol = RP.Policy(sys.argv[1])
    level, seed, rounds = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    t0 = time.time()
    out = dict(policy=sys.argv[1], level=level, seed=seed, rounds=[fly(pol, seed, level, k) for k in range(1, rounds + 1)])
    out["wall_s"] = round(time.time() - t0, 1)
    import os
    os.makedirs(os.path.dirname(sys.argv[5]) or ".", exist_ok=True)
    json.dump(out, open(sys.argv[5], "w"))
