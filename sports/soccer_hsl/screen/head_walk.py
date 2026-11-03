"""Screening (HEADLOOK 10-31, soccer-rc-11): does the skill layer keep its balance and walk well while the head moves?
One robot (A2) on the field, every other robot absent, the referee's ready state held (no set), put back at the
centre at a segment's start when it walked near the field's edge or off the carpet (penalty time not measured), a seeded
schedule of walk commands (segments of SEG_S s: speeds over the walking skill's range) and one head pattern:

    hold     the head on its hold (the baseline)
    static   a new random head goal inside the range every segment
    jump     a new random head goal every JUMP_S s at the given speed cap (--speed rad/s; default the motor's limit)
    sweep    yaw and pitch swept sinusoidally over the whole range (yaw period --period s, pitch period 1.37 x that)
    track    `look at` a field point 1-4 m away that changes every segment
    pose     the head at one goal (--yaw, --pitch) for the whole run
    kick     no walking: the ball placed 0.5-2 m ahead, a kick command each segment, the head on `jump` meanwhile
             (with --speed) or held (--speed 0)

Prints one JSON line: falls, fallen time, walking quality (the trunk's velocity in the robot's frame over each
segment's last SETTLE_S s, averaged, against the command: mean absolute error per axis), the head's tracking error (actual angle
against the goal: mean, p95), peak head joint speed and torque, kicks (struck, launch speed). Run in the simulator
image from the sport directory (PYTHONPATH=.:<repo>):

    python3 screen/head_walk.py --pattern jump --speed 12 --seed 1 --seconds 120 [--obs hold|actual] [--ff on|off]
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SEG_S, SETTLE_S, JUMP_S = 4.0, 2.0, 0.5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="hold", choices=["hold", "static", "jump", "sweep", "track", "kick", "pose"])
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--pitch", type=float, default=0.3)
    ap.add_argument("--speed", type=float, default=None, help="head speed cap (rad/s); kick: 0 = head held")
    ap.add_argument("--period", type=float, default=2.0, help="sweep: the yaw period (s)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--walk", default="full", choices=["full", "slow", "still"],
                    help="walk commands: full (the walking skill's range), slow (|v| <= 0.3 of it), still (none)")
    ap.add_argument("--obs", default=None, help="SOCCER_HEAD_OBS (hold | actual)")
    ap.add_argument("--ff", default=None, help="SOCCER_HEAD_FF (on | off)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.obs:
        os.environ["SOCCER_HEAD_OBS"] = a.obs
    if a.ff:
        os.environ["SOCCER_HEAD_FF"] = a.ff
    import numpy as np
    import soccer as S
    S.READY_S = 1e9                                   # the ready state for the whole run: walking allowed, no set
    others = [r for r in S.ROBOTS if r != "A2"]
    w = S.World(level=0, seed=a.seed, absent=others)
    name, r, d = "A2", w.rob["A2"], w.d
    rng = np.random.default_rng([a.seed, 7, ["hold", "static", "jump", "sweep", "track", "kick", "pose"].index(a.pattern)])
    wrng = np.random.default_rng([a.seed, 11])        # the walk commands and the ball: the same for every head pattern
    w.place(name, 0.0, 0.0, 0.0)
    w.place_ball(30.0, 30.0) if a.pattern != "kick" else None
    lo, hi = w.head_lo, w.head_hi
    n = int(round(a.seconds / S.CONTROL_DT))
    seg_k, jump_k = int(round(SEG_S / S.CONTROL_DT)), int(round(JUMP_S / S.CONTROL_DT))
    settle_k = int(round(SETTLE_S / S.CONTROL_DT))
    v_err, cur_v, seg_v = [], np.zeros(3), []
    h_err, qd_max, tau_max = [], np.zeros(2), np.zeros(2)
    fallen_k, kicks, struck, launch, fall_ctx, replaced = 0, 0, 0, [], [], 0
    falls0 = w.stats[name]["falls"]
    t0 = time.time()
    act = [int(m) for m in r.act]
    for k in range(n):
        if k % seg_k == 0 and w.fallen[name] is None and (abs(r.xy(d)[0]) > 4.5 or abs(r.xy(d)[1]) > 2.5
                                                          or w.penalty[name] is not None):
            if w.penalty[name] is not None:              # kept on the field: back to the centre (not measured)
                w._release(name)
            w.place(name, 0.0, 0.0, float(wrng.uniform(-math.pi, math.pi)))
            replaced += 1
        if k % seg_k == 0:                            # a new segment
            if seg_v and len(seg_v) >= settle_k // 2:
                v_err.append(np.abs(np.mean(np.array(seg_v), axis=0) - cur_v))
            seg_v = []
            if a.pattern == "kick":
                if w.fallen[name] is None and w.penalty[name] is None:
                    yaw = r.yaw(d)
                    dist, side = wrng.uniform(0.5, 2.0), wrng.uniform(-0.3, 0.3)
                    p = r.xy(d)
                    c, s_ = math.cos(yaw), math.sin(yaw)
                    w.place_ball(float(p[0] + c * dist - s_ * side), float(p[1] + s_ * dist + c * side))
                    w.command(name, {"type": "kick", "speed": float(wrng.uniform(1.0, 3.5)), "aim": 0.0})
                    kicks += 1
                cur_v = None
            else:
                lim = {"full": 1.0, "slow": 0.3, "still": 0.0}[a.walk]
                v = wrng.uniform(-1, 1, 3) * lim
                if wrng.random() < 0.15:
                    v[:] = 0.0
                cur_v = S.walk_physical(v)
                if w.fallen[name] is None and w.penalty[name] is None:
                    w.command(name, {"type": "walk", "v": [float(x) for x in v]})
            if w.fallen[name] is None and a.pattern == "pose":
                w.command(name, {"type": "look", "yaw": a.yaw, "pitch": a.pitch})
            if w.fallen[name] is None and a.pattern == "static":
                w.command(name, {"type": "look", "yaw": float(rng.uniform(lo[0], hi[0])),
                                 "pitch": float(rng.uniform(lo[1], hi[1]))})
            if w.fallen[name] is None and a.pattern == "track":
                ang, dist = rng.uniform(-1.2, 1.2), rng.uniform(1.0, 4.0)
                w.command(name, {"type": "look", "at": [float(dist * math.cos(ang)), float(dist * math.sin(ang))]})
        if w.fallen[name] is None and k % jump_k == 0 and a.pattern in ("jump", "kick") and \
                not (a.pattern == "kick" and a.speed == 0):
            w.command(name, {"type": "look", "yaw": float(rng.uniform(lo[0], hi[0])),
                             "pitch": float(rng.uniform(lo[1], hi[1])),
                             **({"speed": float(a.speed)} if a.speed else {})})
        if w.fallen[name] is None and a.pattern == "sweep":
            t = k * S.CONTROL_DT
            mid, amp = (lo + hi) / 2, (hi - lo) / 2
            w.command(name, {"type": "look", "yaw": float(mid[0] + amp[0] * math.sin(2 * math.pi * t / a.period)),
                             "pitch": float(mid[1] + amp[1] * math.sin(2 * math.pi * t / (1.37 * a.period))),
                             **({"speed": float(a.speed)} if a.speed else {})})
        was_up = w.fallen[name] is None
        w.advance()
        if w.penalty[name] is not None or w.on_bench(name):
            continue                                  # off the field (it walked off the carpet): not measured
        if w.fallen[name] is not None:
            if was_up:                                # the moment of a fall: the head and the command
                fall_ctx.append(dict(t=round(k * S.CONTROL_DT, 2), head=[round(float(x), 2) for x in d.qpos[r.jq[r.head]]],
                                     goal=[round(float(x), 2) for x in w.head_goal[name]],
                                     cmd=None if cur_v is None else [round(float(x), 2) for x in cur_v]))
            fallen_k += 1
            continue
        qh, qdh = d.qpos[r.jq[r.head]], d.qvel[r.jv[r.head]]
        qd_max = np.maximum(qd_max, np.abs(qdh))
        tau_max = np.maximum(tau_max, np.abs(d.actuator_force[[act[i] for i in r.head]]))
        h_err.append(np.abs(qh - w.head_goal[name]))
        if cur_v is not None and k % seg_k >= seg_k - settle_k:
            yaw = r.yaw(d)
            vw = d.qvel[r.rv:r.rv + 2]
            c, s_ = math.cos(yaw), math.sin(yaw)
            seg_v.append([c * vw[0] + s_ * vw[1], -s_ * vw[0] + c * vw[1], d.qvel[r.rv + 5]])
        p = w.prog[name]
        if a.pattern == "kick" and p["type"] == "kick" and p.get("timed") and not p.get("_seen"):
            p["_seen"] = True
            struck += 1
            launch.append(float(np.hypot(*w.ball_v())))
    he = np.array(h_err) if h_err else np.zeros((1, 2))
    out = dict(pattern=a.pattern, speed=a.speed, period=a.period if a.pattern == "sweep" else None, seed=a.seed,
               walk=a.walk, seconds=a.seconds, body=S.BODY_NAME, obs=S.HEAD_OBS, ff=S.HEAD_FF,
               falls=w.stats[name]["falls"] - falls0, fallen_s=round(fallen_k * S.CONTROL_DT, 2),
               v_err=[round(float(x), 4) for x in (np.mean(v_err, axis=0) if v_err else [float("nan")] * 3)],
               head_err_mean=[round(float(x), 4) for x in he.mean(axis=0)],
               head_err_p95=[round(float(x), 4) for x in np.percentile(he, 95, axis=0)],
               head_qd_max=[round(float(x), 2) for x in qd_max], head_tau_max=[round(float(x), 3) for x in tau_max],
               yaw=a.yaw if a.pattern == "pose" else None, pitch=a.pitch if a.pattern == "pose" else None,
               fall_ctx=fall_ctx[:20], replaced=replaced, kicks=kicks, struck=struck, launch_mean=round(float(np.mean(launch)), 3) if launch else None,
               wall_s=round(time.time() - t0, 1))
    line = json.dumps(out)
    print(line, flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
