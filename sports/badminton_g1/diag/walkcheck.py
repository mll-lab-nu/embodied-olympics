"""G1ENG: the platform's walking policy (walker_g1.py) in the CPU match world (world.World, joint layer: the match's
JointArbiter and physics, MuJoCo 3.3.7 float64): velocity commands, position targets, canned strokes while walking.
The policy reads the seat's state (robot_state + joint_view, as plugin.observe builds it) and its rows take effect
DELAY control steps after the state it answers (1 = the x1 HTTP loop's usual case).

    python3 diag/walkcheck.py --policy rl/g1_walk.npz --seeds 8 --out walk.json [--delay 1]
Drills (per seed): stand 4 s with two strokes; forward 1.0 m/s 3 s; back 0.7 m/s; sideways +-0.6 m/s; turn; a
random command sequence with strokes (20 s); go-to-target moves of 0.5-2 m (the reference's position controller).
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
sys.path.insert(0, os.path.join(SPORT, "practice_player"))   # the Engineer reference (G1FIX 11-02)
ROOT = os.path.abspath(os.path.join(SPORT, "..", ".."))
for p in (SPORT, ROOT, os.path.join(ROOT, "framework")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import builtin_players as BP  # noqa: E402
import robot as RB  # noqa: E402
import walker_g1 as WK  # noqa: E402
import world as W  # noqa: E402


def seat_robot(w):
    st = w.robot_state(0)
    return {**st, "joint_layer": {**w.joint_view(), "down": w.fallen(0)}}


class Sim:
    def __init__(self, policy, delay=1, seed=0):
        import match as M
        self.w = W.World(M.robot_spec(), "joint")
        self.wk = WK.Walker(policy)
        self.delay = delay
        self.rng = np.random.default_rng(seed)
        self.pending = []                      # (effect step, cmd)
        self.k = 0

    def place(self, x=0.0, y=-1.6):
        self.w.place(0, x, y, W.FACE)
        self.wk.reset()
        self.pending = []

    def send(self, cmd):
        self.pending.append((self.k + self.delay, cmd))

    def step(self):
        due = [c for k, c in self.pending if k <= self.k]
        self.pending = [(k, c) for k, c in self.pending if k > self.k]
        for c in due:
            why = self.w.command(0, {**c, "k0": self.k})
            if why:
                raise RuntimeError(why)
        world_step(self.w)
        self.k += 1

    def robot(self):
        return seat_robot(self.w)


def world_step(w):
    """One control step of a lone World (match.py's loop for one robot, without the shuttle)."""
    import rally as RL
    RL.step_all([w], RL.Shuttle())


def run(sim, cmds, swings=(), target=None, seconds=None, lean=0.0):
    """cmds: a function k -> (vx, vy, wz) (heading frame) or None with target: a function k -> pelvis target."""
    ref = BP
    rows = {"t": [], "vx": [], "vy": [], "wz": [], "cx": [], "cy": [], "cz": [], "x": [], "y": [], "fell": False}
    n = int(round(seconds / 0.01))
    sw_k = set(swings)
    arm_q = None
    for i in range(n):
        k = sim.k
        if i % 2 == 0:
            r = sim.robot()
            if r["joint_layer"]["down"]:
                rows["fell"] = True
                break
            c = cmds(i) if cmds is not None else target(i, r)
            row15 = sim.wk.step(r, c, lean) if getattr(sim.wk, "v2", False) else sim.wk.step(r, c)
            body = WK.Walker.plan(row15)
            if i in sw_k or (i + 1) in sw_k:
                q = ref.CANNED["q"]
                body = {"type": "plan", "groups": ["legs", "waist", "arms"],
                        "q": [[round(float(x), 5) for x in row15] + list(a) for a in q]}
            sim.send({"type": "plan", "groups": body["groups"], "q": body["q"]})
            yw = r["yaw"]
            c_, s_ = math.cos(yw), math.sin(yw)
            rows["t"].append(i * 0.01)
            rows["vx"].append(c_ * r["vx"] + s_ * r["vy"])
            rows["vy"].append(-s_ * r["vx"] + c_ * r["vy"])
            rows["wz"].append(r["wz"])
            rows["cx"].append(c[0])
            rows["cy"].append(c[1])
            rows["cz"].append(c[2])
            rows["x"].append(r["x"])
            rows["y"].append(r["y"])
        sim.step()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=WK.DEFAULT)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--delay", type=int, default=1)
    ap.add_argument("--out", default="walk.json")
    a = ap.parse_args()
    res = {"policy": a.policy, "delay": a.delay, "drills": {}}
    t0 = time.time()

    def drill(name, fn):
        out = []
        for s in range(a.seeds):
            sim = Sim(a.policy, a.delay, s)
            sim.place(0.0, -1.6)
            out.append(fn(sim, s))
        res["drills"][name] = out
        print(name, json.dumps(out[:2])[:400], flush=True)

    def vel(vx, vy, wz, secs=3.0, swing=(), lean=0.0):
        def f(sim, s):
            r = run(sim, lambda i: (vx, vy, wz), swings=swing, seconds=secs, lean=lean)
            tail = slice(len(r["t"]) // 2, None)
            return {"fell": r["fell"], "vx": round(float(np.mean(r["vx"][tail])), 3) if r["vx"] else None,
                    "vy": round(float(np.mean(r["vy"][tail])), 3) if r["vy"] else None,
                    "wz": round(float(np.mean(r["wz"][tail])), 3) if r["wz"] else None,
                    "moved": round(float(math.hypot(r["x"][-1] - r["x"][0], r["y"][-1] - r["y"][0])), 3)}
        return f
    drill("stand_4s_2_strokes", vel(0.0, 0.0, 0.0, 4.0, swing=(40, 220)))
    drill("forward_1.0", vel(1.0, 0.0, 0.0))
    drill("forward_0.6", vel(0.6, 0.0, 0.0))
    drill("back_0.7", vel(-0.7, 0.0, 0.0))
    drill("left_0.6", vel(0.0, 0.6, 0.0))
    drill("right_0.6", vel(0.0, -0.6, 0.0))
    drill("turn_0.8", vel(0.0, 0.0, 0.8))
    drill("left_0.6_stroke", vel(0.0, 0.6, 0.0, 3.0, swing=(100,)))
    if WK.Walker(a.policy).v2:                       # the faster walker (round 2)
        drill("forward_1.5", vel(1.5, 0.0, 0.0))
        drill("forward_2.0", vel(2.0, 0.0, 0.0))
        drill("back_1.0", vel(-1.0, 0.0, 0.0))
        drill("left_1.0", vel(0.0, 1.0, 0.0))
        drill("right_1.0", vel(0.0, -1.0, 0.0))
        drill("stand_lean_0.3_stroke", vel(0.0, 0.0, 0.0, 4.0, swing=(200,), lean=0.3))
        drill("left_0.8_lean_0.3", vel(0.0, 0.8, 0.0, 3.0, lean=0.3))

    def goto(dx, dy):
        def f(sim, s):
            ref = __import__("engref").EngReference({"court": {}}, "A", walker_path=a.policy)
            tgt = np.array([sim.robot()["x"] + dx, sim.robot()["y"] + dy])
            r0 = sim.robot()
            first = {}

            def tg(i, r):
                me = np.array([r["x"], r["y"]])
                if np.hypot(*(tgt - me)) < 0.08 and "t" not in first:
                    first["t"] = i * 0.01
                return ref.command(r, me, tgt, 1.0)
            r = run(sim, None, target=tg, seconds=4.0)
            return {"fell": r["fell"], "dist": round(float(math.hypot(dx, dy)), 2),
                    "t_within_8cm": first.get("t"),
                    "err_end": round(float(math.hypot(r["x"][-1] - tgt[0], r["y"][-1] - tgt[1])), 3)}
        return f
    for dx, dy in ((0.5, 0.0), (-1.0, 0.0), (1.5, 0.0), (0.0, 1.0), (0.0, -1.0), (-1.2, 0.8), (-1.5, -1.0), (2.0, 0.0)):
        drill(f"goto_{dx}_{dy}", goto(dx, dy))

    def random_seq(sim, s):
        rng = np.random.default_rng(100 + s)
        segs, t = [], 0.0
        while t < 20.0:
            d = float(rng.uniform(1.0, 3.0))
            c = (float(rng.uniform(-0.7, 1.0)), float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.3, 0.3)))
            if rng.uniform() < 0.25:
                c = (0.0, 0.0, 0.0)
            segs.append((t, c))
            t += d

        def cmd(i):
            tt = i * 0.01
            c = segs[0][1]
            for t0, cc in segs:
                if t0 <= tt:
                    c = cc
            return c
        sw = [int(x) for x in rng.uniform(0, 1900, 6)]
        sw = [x - x % 2 for x in sw]
        r = run(sim, cmd, swings=sw, seconds=20.0)
        return {"fell": r["fell"], "t_s": round(len(r["t"]) * 0.02, 2)}
    drill("random_20s_6_strokes", random_seq)
    res["wall_s"] = round(time.time() - t0, 1)
    summ = {}
    for k, v in res["drills"].items():
        summ[k] = {"falls": sum(1 for x in v if x.get("fell")), "n": len(v)}
        for f in ("vx", "vy", "wz", "t_within_8cm", "err_end", "moved"):
            xs = [x[f] for x in v if x.get(f) is not None and not x.get("fell")]
            if xs:
                summ[k][f] = round(float(np.mean(xs)), 3)
    res["summary"] = summ
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
