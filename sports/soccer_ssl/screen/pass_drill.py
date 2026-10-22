"""Pass drill (no opponents): a team's own pass machinery, the passer's turn_and_kick with the pass speed of
_pass_options and the receiver waiting on its spot and collect()ing the ball, in the world with the physical
kicker. The passer holds the ball (dribbler on) facing `turn` degrees off the receiver, turns, passes over D metres;
success = the receiver's dribbler holds the ball (break beam) within the flight time + 1.5 s. Reports the success
rate, the kicked ball's speed against the command and its direction error, the miss at the receiver.

The team is the reference in an agent's seat (worldrun.AgentSide: the declared reaction delay and the service's
observe / act timing) or a scripted level (opponents.Scripted on the truth with its own delay, every 2nd step).

    python3 sports/soccer_ssl/screen/pass_drill.py --team reference --n 40 [--division A]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
for p in (SPORT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def make_drill_team(BP, base_cls):
    class Drill(base_cls):
        """the drill's play(): robot 1 passes to robot 2 standing at `q`."""
        drill = None

        def play(self):
            d = self.drill
            v = self.v
            if d is None:
                return
            r1, r2 = v.own.get(1), v.own.get(2)
            b = v.ball
            q = d["q"]
            if d["phase"] == "pass":
                if self.has_ball(1) or BP.dist(r1.p, b) < 0.15:
                    D = BP.dist(b, q)
                    arrive = 2.6 if D > 3.0 else (2.2 if D > 2.0 else 1.6)
                    sp = BP.pass_speed_cached(D - BP.KICK_REACH, arrive=arrive, vmin=1.2)
                    d["speed"] = sp
                    tol = max(0.04, min(0.12, math.atan2(0.25, max(D, 0.5))))
                    if self.turn_and_kick(1, q, sp, "flat", tol=tol):
                        d["phase"], d["t_kick"] = "flight", v.t
                else:
                    self.move(1, r1.p, r1.yaw, avoid=False)
            # the receiver: on its spot facing the ball, dribbler on; collect() once the ball comes
            if d["phase"] == "flight" and math.hypot(*v.ball_v) > 0.3:
                self.collect(2)
            else:
                self.move(2, q, math.atan2(b[1] - q[1], b[0] - q[0]), avoid=False)
                self.dribble(2, 3000)

    return Drill


def run(team="reference", n=40, seed=1, division="A", dists=(1.8, 3.0, 4.5, 6.0), turns=(0, 45, 100)):
    import mujoco  # noqa: PLC0415

    from worldrun import AgentSide, use_division  # noqa: PLC0415

    use_division(division)
    import builtin_players as BP  # noqa: PLC0415
    import opponents as OPP  # noqa: PLC0415
    from sim import field as F  # noqa: PLC0415
    from sim.world import World  # noqa: PLC0415

    w = World(seed=seed, half_s=1e6)
    for rid in w.ids:
        if rid not in (("blue", 1), ("blue", 2)):
            w.remove_robot(rid)
    w.referee.force("RUNNING")
    rng = random.Random(seed)
    if team.startswith("L"):
        lvl = int(team[1:])
        T = make_drill_team(BP, OPP.Scripted)(level=lvl, team="blue", rng=None)
        st = dict(calls=0)

        def tick():
            st["calls"] += 1
            if (st["calls"] - 1) % 2:
                return
            view = BP.view_from_truth(w.truth_view("blue"))
            for nn, sk, a in T.update(view):
                w.execute("blue", nn, sk, a)
    else:
        side = AgentSide(team, "blue", seed)
        T = side.team = make_drill_team(BP, type(side.team))(team="blue", seed=seed)

        def tick():
            side.tick(w)
    out = []
    s = w.sign("blue")
    for i in range(n):
        D = dists[i % len(dists)]
        turn = turns[(i // len(dists)) % len(turns)] * rng.choice((-1, 1))
        a = rng.uniform(-math.pi, math.pi)
        for _ in range(100):
            px, py = rng.uniform(-F.HALF_L + 1, F.HALF_L - 1), rng.uniform(-F.HALF_W + 1, F.HALF_W - 1)
            qx, qy = px + D * math.cos(a), py + D * math.sin(a)
            if abs(qx) < F.HALF_L - 1.0 and abs(qy) < F.HALF_W - 0.6:
                break
            a = rng.uniform(-math.pi, math.pi)
        h0 = a + math.radians(turn)
        w._reset_robot(("blue", 1), (px, py, h0))
        w._reset_robot(("blue", 2), (qx, qy, a + math.pi))
        mujoco.mj_forward(w.model, w.data)
        kx, ky = w.kick_point(("blue", 1))
        w.ball.place(kx, ky)
        w.rigs[("blue", 1)].dribble(3000) if hasattr(w.rigs[("blue", 1)], "dribble") else None
        mujoco.mj_forward(w.model, w.data)
        qt = (qx * s, qy * s)  # team frame
        T.drill = dict(q=qt, phase="pass")
        T.sent_move.clear()
        T.sent_drib.clear()
        k0 = w.k
        e0 = len(w.events)
        res = dict(i=i, D=D, turn=turn)
        kicked = None
        miss = None
        while (w.k - k0) * 0.01 < 9.0:
            tick()
            w.step()
            if kicked is None:
                for e in w.events[e0:]:
                    if e.get("event") == "kicked" and e.get("robot") == "blue1":
                        kicked = e
                        res["t_kick"] = round((w.k - k0) * 0.01, 2)
            bx, by = float(w.ball.pos[0]), float(w.ball.pos[1])
            st2 = w.own_state(("blue", 2))
            if kicked is not None and miss is None:
                # the ball's distance from the receiver's spot when it is nearest
                dq = math.hypot(bx - qx, by - qy)
                res.setdefault("dmin", dq)
                res["dmin"] = min(res["dmin"], dq)
            if st2.get("ball_in_beam") and kicked is not None:
                res["ok"] = True
                res["t_recv"] = round((w.k - k0) * 0.01, 2)
                break
            if kicked is not None and (w.k - k0) * 0.01 > res["t_kick"] + D / 1.5 + 2.0:
                break
        res.setdefault("ok", False)
        if kicked is not None:
            vb = kicked.get("v_ball") or kicked.get("vel")
            res["speed_cmd"] = round(float(T.drill.get("speed", 0.0)), 2)
            res["speed"] = round(float(kicked.get("speed", 0.0)), 2)
            if vb:
                ang = math.atan2(vb[1], vb[0])
                want = math.atan2(qy - (py), qx - (px))
                res["dir_err_deg"] = round(math.degrees(BP.wrap(ang - want)), 1)
        res["dmin"] = round(res.get("dmin", -1), 3)
        out.append(res)
        w.referee.force("RUNNING")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="reference")
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--division", default="A")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    rows = run(a.team, a.n, a.seed, a.division)
    if a.v:
        for r in rows:
            print(json.dumps(r))
    ok = [r for r in rows if r["ok"]]
    kicked = [r for r in rows if "speed" in r]
    by_d = {}
    for r in rows:
        k = f"{r['D']}m"
        by_d.setdefault(k, [0, 0])
        by_d[k][0] += r["ok"]
        by_d[k][1] += 1
    de = sorted(abs(r["dir_err_deg"]) for r in kicked if "dir_err_deg" in r)
    print(json.dumps(dict(team=a.team, n=len(rows), kicked=len(kicked), ok=len(ok), rate=round(len(ok) / len(rows), 3),
                          by_distance={k: f"{v[0]}/{v[1]}" for k, v in by_d.items()},
                          speed_ratio_mean=round(sum(r["speed"] / max(r["speed_cmd"], 0.1) for r in kicked)
                                                 / max(1, len(kicked)), 3),
                          dir_err_med_deg=de[len(de) // 2] if de else None,
                          dir_err_p90_deg=de[int(0.9 * (len(de) - 1))] if de else None,
                          miss_med_m=sorted(r["dmin"] for r in kicked)[len(kicked) // 2] if kicked else None)))


if __name__ == "__main__":
    main()
