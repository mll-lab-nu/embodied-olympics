"""The planner's ball roll and bounce (fielding.ROLL_DECEL, BOUNCE) fitted to the world: balls batted-ball-like (6-16
m/s from 1 m up, -25 to 25 deg, fair, no spin) fly, bounce and roll in the world (World(2), its robots far off); each
is predicted with tactics.path from fielding.geometry() and the three numbers (roll deceleration, the bounce's normal
restitution and tangential speed kept) are fitted by least squares on the 3D distance between the two over the first
3 s (a grid refined round by round). A ball that reaches the fence is left out from there.

    python3 sports/baseball/screen/rollfit.py [N=120] [SEED=1] [ROLL]

ROLL: hold the roll deceleration there (m/s^2) and fit the bounce's two numbers only. The three are not told apart
by 3 s of balls: a ball hops 3-6 times, each hop times the speed kept, so a high roll deceleration with little
kept and a low one with more kept predict alike (the valley is narrow and uneven: the hops are counted); the rolling
alone (the ball's speed on the ground after its hops) says 1.2-1.3 m/s^2.

Prints the mean miss (m: the distance, averaged over the 3 s and the balls; at 3 s) with the current constants and with
the fitted ones.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "framework"), str(SPORT)]
import numpy as np  # noqa: E402

import ball as BL  # noqa: E402
import fielding as FD  # noqa: E402
import field as F  # noqa: E402
import robots as R  # noqa: E402
import tactics as T  # noqa: E402
from world import DT, World  # noqa: E402

S_MAX = 3.0                                     # s: the fit's window
START = (0.2, 0.0, 1.0)                         # m: where the balls start (the bat's contact, about)


def launches(n: int, seed: int) -> list:
    g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        v, el, az = g.uniform(6.0, 16.0), math.radians(g.uniform(-25.0, 25.0)), math.radians(g.uniform(-40.0, 40.0))
        out.append((v * math.cos(el) * math.cos(az), v * math.cos(el) * math.sin(az), v * math.sin(el)))
    return out


def world_tracks(shots: list) -> list:
    """Per shot the ball's positions after 0, 1, ... control steps (to S_MAX, or the fence)."""
    w = World(2, looks=False)
    w.place(R.BATTER, -20.0, 15.0, 0.0)
    w.place(R.PITCHER, -20.0, -15.0, 0.0)
    w.settle()
    out = []
    for v in shots:
        w.put_ball(START, v)
        tr = [w.ball_pos().copy()]
        for _ in range(int(round(S_MAX / DT)) - 1):
            w.step()
            tr.append(w.ball_pos().copy())
            if math.hypot(tr[-1][0], tr[-1][1]) >= F.FENCE - 0.5:
                break
        out.append(np.array(tr))
    return out


def miss(geo: dict, shots: list, tracks: list) -> tuple[float, float, float]:
    """(sum of squared distances, mean distance over the 3 s and the balls, mean distance at the window's end)."""
    sq, d_all, d_end, n = 0.0, [], [], 0
    for v, tr in zip(shots, tracks):
        pr = np.array([p[1:4] for p in T.path(geo, START, v, S_MAX, DT)])
        pr = np.vstack([pr, np.repeat(pr[-1:], max(0, len(tr) - len(pr)), axis=0)])[:len(tr)]
        d = np.linalg.norm(pr - tr, axis=1)
        sq += float((d ** 2).sum())
        d_all.append(d)
        d_end.append(d[-1])
    return sq, float(np.concatenate(d_all).mean()), float(np.mean(d_end))


def fit(geo: dict, shots: list, tracks: list, roll: float | None = None) -> tuple[float, float, float]:
    """(roll_decel, e_normal, keep_tangential; roll_decel held at roll if given) by Nelder-Mead on the squared
    distances from several starts, each kept inside its range (see the top: the valley is narrow)."""
    lo, hi = np.array([0.0, 0.05, 0.3]), np.array([3.0, 0.95, 1.0])

    def cost(x):
        x = np.clip(x, lo, hi)
        x[0] = x[0] if roll is None else roll
        return miss({**geo, "roll_decel": x[0], "bounce": [x[1], x[2]]}, shots, tracks)[0]

    best = (math.inf, None)
    for x0 in ([geo["roll_decel"], *geo["bounce"]], [1.2, 0.4, 0.6], [1.2, 0.3, 0.9], [0.8, 0.6, 0.8]):
        x0 = [x0[0] if roll is None else roll, *x0[1:]]
        sim = np.array([x0] + [np.array(x0) + np.eye(3)[i] * (0.1, 0.1, 0.1)[i] * (1 if x0[i] < 0.9 * hi[i] else -1)
                               for i in range(3)], float)
        f = np.array([cost(x) for x in sim])
        for _ in range(120):
            o = np.argsort(f)
            sim, f = sim[o], f[o]
            c = sim[:-1].mean(axis=0)
            xr = c + (c - sim[-1])
            fr = cost(xr)
            if fr < f[0]:
                xe = c + 2 * (c - sim[-1])
                fe = cost(xe)
                sim[-1], f[-1] = (xe, fe) if fe < fr else (xr, fr)
            elif fr < f[-2]:
                sim[-1], f[-1] = xr, fr
            else:
                xc = c + 0.5 * (sim[-1] - c) if fr >= f[-1] else c + 0.5 * (xr - c)
                fc = cost(xc)
                if fc < min(fr, f[-1]):
                    sim[-1], f[-1] = xc, fc
                else:
                    sim[1:] = sim[0] + 0.5 * (sim[1:] - sim[0])
                    f[1:] = [cost(x) for x in sim[1:]]
        i = int(np.argmin(f))
        print("start", x0, "->", np.round(np.clip(sim[i], lo, hi), 3), round(f[i]))
        if f[i] < best[0]:
            best = (f[i], np.clip(sim[i], lo, hi))
    if roll is not None:
        best[1][0] = roll
    return tuple(float(v) for v in best[1])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    roll = float(sys.argv[3]) if len(sys.argv) > 3 else None
    shots = launches(n, seed)
    tracks = world_tracks(shots)
    geo = FD.geometry()
    print("current", geo["roll_decel"], geo["bounce"], "grass", geo["grass"], "miss", miss(geo, shots, tracks)[1:])
    a, e, k = fit(geo, shots, tracks, roll)
    print("fitted", round(a, 3), round(e, 3), round(k, 3), "miss", miss({**geo, "roll_decel": a, "bounce": [e, k]},
                                                                      shots, tracks)[1:])
