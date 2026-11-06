"""Where the official opponent's fielders fall around a throw on the runner (the coordinator's question of 2026-10-23:
runner v2 fell in 4 of 120 throws of the runner study): a fielder on the open-control arbiter with the runner at a
level's caps (match.hand_over: scripted.runner_legs, plain_hold), as a match gives it, sprints 3-8 m to a spot, stops,
settles, then throws to a random target (throwing.py: the set-up on the walker, the calibrated motion with the legs
held, their release at the plan's "back" step through the gated hand-off, g1team.legs_to_walker), then stands 3 s.

    python3 sports/baseball/screen/throwfall.py LEVEL SEED0 SEED1 OUT.json [VARIANT]

VARIANT: "plain" (throwing.py's throw alone: a fielder's throw stands on the walker), "nominal" (the
runner's height command at its nominal walking height before the throw) or "hold" (the legs held through the throw,
then handed back) or "ease" (the waist and arms eased back to the ready pose over 0.8 s after the throw's rows: the
official opponent's throw, scripted.Team.eases). OUT.json: per trial the phase of a fall (setup: the arms to the set position on
the walker; held: the throw's rows with the legs held; handoff: from the legs' release until the walker has them;
after: the walker standing) and its time from the throw's command, the stagger of the feet before the throw, the
pelvis tilt at the release of the legs, the steps the hand-off waited, the power peaks.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "framework")]
from core.episode import load_plugin  # noqa: E402

load_plugin(str(SPORT / "plugin.py"))
import numpy as np  # noqa: E402

import fielding as FD  # noqa: E402
import navigate as NV  # noqa: E402
import robots as R  # noqa: E402
import scripted as SC  # noqa: E402
import throwing as TH  # noqa: E402
from world import DT, World  # noqa: E402

I = R.PITCHER                                   # the robot under test (a fielder's glove and hand)


def trial(level: int, seed: int, variant: str = "plain") -> dict:
    rng = np.random.default_rng(seed)
    W = World(n=max(2, I + 1), looks=False)
    T = W.team
    W.place(R.BATTER, -20.0, 0.0, 0.0, bat=True)
    W.drop_bat()
    legs = SC.runner_legs(level)
    W.set_control(I, True, legs, plain_hold=True)
    x, y = rng.uniform(9.0, 15.0), rng.uniform(-5.0, 5.0)
    W.place(I, x, y, math.atan2(-y, -x), upper=R.READY[R.PITCHER], stand=False)
    W.settle()
    out = {"level": level, "seed": seed, "variant": variant, "fall": None, "phase": None}
    phase = ["stand"]
    t = [0]

    def step(n=1) -> bool:
        for _ in range(n):
            W.step()
            t[0] += 1
            if I in W.fell:
                out["fall"], out["phase"] = t[0], phase[0]
                return False
        return True

    T.command(I, {"type": "walk", "v": [0.0, 0.0, 0.0]})
    if not step(80):
        return out
    dist, ang = rng.uniform(3.0, 8.0), math.radians(rng.uniform(-120.0, 120.0))
    p0, h0 = np.asarray(T.pos(I)), T.heading(I)
    goal = p0 + dist * np.array([math.cos(h0 + ang), math.sin(h0 + ang)])
    face = math.atan2(-goal[1], -goal[0])
    nav = NV.Navigator(legs[2], *goal, speed=SC.RUNNER[level][0], face=face, hold_face=False)
    phase[0] = "sprint"
    for _ in range(2500):
        q = W.data.qpos[T.rigs[I].fqadr:T.rigs[I].fqadr + 7]
        v = W.data.qvel[T.rigs[I].fvadr:T.rigs[I].fvadr + 6]
        st = {"x": float(q[0]), "y": float(q[1]), "yaw": T.heading(I), "vx": float(v[0]), "vy": float(v[1]),
              "wz": float(v[5]), "walk": T.arbs[I].cmd.copy()}
        T.command(I, {"type": "walk", "v": [float(c) for c in nav.step(st)]})
        if not step():
            return out
        if np.linalg.norm(np.asarray(T.pos(I)) - goal) < 0.25 and np.linalg.norm(T.vel(I)) < 0.1:
            break
    phase[0] = "settle"
    T.command(I, {"type": "walk", "v": [0.0, 0.0, 0.0]})
    still = 0
    for _ in range(200):
        if not step():
            return out
        still = still + 1 if np.linalg.norm(T.vel(I)) < 0.2 and abs(T.turn_rate(I)) < 0.3 else 0
        if still >= 30:
            break
    out["stagger"] = round(float(T.staggered(I)), 3)
    if variant == "nominal":
        pol = T.arbs[I].rig.policy
        if getattr(pol, "height_nominal", None) is not None:
            pol.set_height(pol.height_nominal)
    W.hands.give(I, "glove")                                    # the ball in its glove (a fielded ball)
    TBL = TH.TABLES["fielder"]
    setup, start, n_up = TH.set_up(T, I)
    facing = T.heading(I)
    got = None
    for _ in range(8):
        sp, el = rng.uniform(6.0, 10.0), rng.uniform(5.0, 15.0)
        az = np.interp(sp, *zip(*FD.THROW_AZ)) + rng.uniform(-2.0, 2.0)
        got, why = TH.plan(sp, el, math.degrees(facing) + az, facing, T.k + n_up, T.arbs[I], start, TBL)
        if got is not None:
            break
    if got is None:
        out["phase"] = "no throw"
        return out
    plan, n, cell = got
    if variant == "hold" and plan.get("legs") is None:          # the legs held through the throw, then handed back
        rows = len(TH.lead_in(T.arbs[I], start, TH.motion(TBL["base"], TBL["swing_row"], cell["scale"], cell["tilt"],
                                                           cell["yaw"]), TBL["lead_s"])[0])
        plan = {**plan, "legs": "hold", "back": plan["k0"] + rows + TH.LEGS_BACK}
    if variant == "ease":                                       # the arms eased back to the ready pose after the rows
        Q = np.asarray(plan["rows"], float)
        plan = {**plan, "rows": np.vstack([Q, FD.ease(Q[-1], np.asarray(R.READY[R.PITCHER], float), 0.8)[1:]])}
    low, *after = TH.commands(T, I, {**plan, "now": start if setup else None})
    out["rows"] = len(low.get("q") or [])
    k_cmd = T.k
    for c in [*setup, {**low, "open": round(n * DT / 10, 3)}, *after]:
        for _ in range(3):
            why = W.command(I, c, T.k)
            if not why or not why.startswith("one plan per"):
                break
            step()
    k_held, k_back = low.get("k0", k_cmd), after[0]["k0"] if after else None
    out.update(k_held=k_held - k_cmd, k_back=None if k_back is None else k_back - k_cmd)
    n_log = len(T.handoff_log)
    p10 = p1 = 0.0
    for _ in range(int((k_back or k_held) - k_cmd + 300 + len(low.get("q") or []))):
        k = T.k
        a = T.arbs[I]
        phase[0] = ("setup" if k < k_held else "held" if k_back is None or k < k_back else
                    "handoff" if a.owner["legs"] != "walk" else "after")
        if k_back is not None and k == k_back:
            out["tilt_at_back"] = round(T.steadiness(I)[0], 3)
        if not step():
            out["from_cmd"] = T.k - k_cmd
            break
        p10, p1 = max(p10, float(W.power[I])), max(p1, float(W.power_1s()[I]))
    out["handoff"] = [list(h) for h in T.handoff_log[n_log:]]
    out["power"] = [round(p10), round(p1)]
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    variant = a[4] if len(a) > 4 else "plain"
    rows = [trial(int(a[0]), s, variant) for s in range(int(a[1]), int(a[2]) + 1)]
    Path(a[3]).write_text(json.dumps(rows))
    falls = [r for r in rows if r["fall"] is not None]
    print(len(rows), "trials", len(falls), "falls", {p: sum(r["phase"] == p for r in falls) for p in
                                                     {r["phase"] for r in falls}})
