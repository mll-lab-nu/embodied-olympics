"""B9 (robot and mode rule 2, CONTRIBUTING.md): can the real robots receive a legal service? The upper-bound
receiver is the scripted pair at its best (BEST: the ball's and the wind's true state, a look every 50 ms, no aiming
error, every way to play the ball) on the sport's own robots, limits and planner, waiting where it chooses (WAIT); the
services are drawn over every legal service a server could make (behind its end line, any depth past the service
line and any side of the receiving half, any arc that rises at least 4 m (D12), any wind of the match), put in flight
as a service just hit. A receive is good when the receivers touch the ball first (a palm, or any part of the body:
9.2.1) and the ball then rises at least RISE m above the contact and comes down inside the court (on the receiving
half: a pass; or across the net inside the crossing space: a return).

    python3 b9.py [N] [SEED] [WAIT_X] [DEPTH_LO,HI] [APEX_LO,HI] [SET_X]   one line per service and the rate (in
                                                                            the sport's directory, the repository on
                                                                            the path)
"""
from __future__ import annotations

import math
import sys

import numpy as np

import court
import referee as R
from tactics import Flight

BEST = {"react": 5, "aim_m": 0.0, "attack": "free", "serve_apex": 3.6, "read_m": 0.0,
        "wind_m_s": 0.0, "serve_x": (2.5, 3.8), "serve_y": 1.15, "serve_aim_m": 0.0,
        "ways": [("right", False), ("left", False), ("both", False), ("both", True), ("right", True), ("left", True)]}
DEPTH = (court.SERVICE_LINE, court.HALF_L - 0.2)  # m off the net: where a service comes down (D12: past the line)
APEX = (court.SERVICE_APEX, 4.6)                 # m: its arc's highest point (D12: at least SERVICE_APEX)
CONTACT = ((0.25, 0.7), 2.4, (0.6, 0.95))        # the server's palm: this far behind the end line, |y| within, height
RISE = 0.5                                       # m: a good receive rises at least this far above the contact
WAIT = (3.6, 1.5)                                # m: where the receivers wait (off the net, either side of the middle)
STEPS = 450                                      # control steps a service is followed (4.5 s)


def services(n: int, seed: int, ball_spec, wind_max: float, depth=DEPTH, apex=APEX):
    """n legal services from the half x < 0: (start point, velocity, wind, depth, apex)."""
    g, out = np.random.default_rng(seed), []
    while len(out) < n:
        s, a = g.uniform(0.0, wind_max), g.uniform(-math.pi, math.pi)
        wind = np.array([s * math.cos(a), s * math.sin(a), 0.0])
        fl = Flight(ball_spec, wind[:2])
        p0 = np.array([-(court.HALF_L + g.uniform(*CONTACT[0])), g.uniform(-CONTACT[1], CONTACT[1]),
                       g.uniform(*CONTACT[2])])
        d, a = g.uniform(*depth), g.uniform(*apex)
        target = np.array([d, g.uniform(-court.HALF_W + 0.1, court.HALF_W - 0.1), fl.r])
        v0 = fl.launch(p0, target, a)
        if v0 is not None and legal(fl, p0, v0):
            out.append((p0, v0, wind, d, a))
    return out


def legal(fl: Flight, p0, v0) -> bool:
    """The service crosses the net inside the crossing space, rises at least SERVICE_APEX and lands in the receiving
    court past the service line (D12)."""
    path = fl.path(p0, v0, t_max=6.0)
    if max(q[1][2] for q in path) < court.SERVICE_APEX:
        return False
    crossed = False
    for (_, a, _), (_, b, _) in zip(path, path[1:]):
        c = court.crossing(a, b)
        if c is not None:
            if c[2] + fl.r < court.NET_TOP or not court.in_crossing_space(c, fl.r):
                return False
            crossed = True
    end = path[-1][1]
    return crossed and court.SERVICE_LINE <= end[0] <= court.HALF_L and abs(end[1]) <= court.HALF_W


def judge(fl: Flight, p, v, h: int) -> tuple[bool, str]:
    """(good, why) for the ball at p, v just after the receiving side's palm (it defends half h)."""
    path = fl.path(p, v, t_max=6.0)
    top = max(q[1][2] for q in path)
    if top < p[2] + RISE:
        return False, f"rose {top - p[2]:.2f} m"
    for (_, a, _), (_, b, _) in zip(path, path[1:]):
        c = court.crossing(a, b)
        if c is not None and (c[2] + fl.r < court.NET_TOP or not court.in_crossing_space(c, fl.r)):
            return False, "into the net or outside the antennae"
    end = path[-1][1]
    if abs(end[0]) > court.HALF_L or abs(end[1]) > court.HALF_W:
        return False, f"out at ({end[0]:.2f}, {end[1]:.2f})"
    return True, "pass" if end[0] * h > 0 else "return"


def receive(sport, cfg, service, wait=WAIT) -> dict:
    """One service at the upper-bound receivers (the scripted pair of a single match at BEST, waiting at `wait`)."""
    p0, v0, wind, depth, apex = service
    m = sport.build(cfg)
    m.W.wind = wind.copy()
    T = m.scripted
    for i, y in zip((0, 1), (4.5, -4.5)):                       # the serving pair out of the ball's way
        m.W.place(i, -court.HALF_L - 2.0, y, 0.0)
    h = m.side_of_robot(T.robots[0])
    for i, y in zip(T.robots, (-wait[1], wait[1])):             # the receivers where they wait, standing
        m.W.place(i, h * wait[0], y, 0.0 if h < 0 else math.pi)
    for _ in range(30):
        m.step()
    T.tech = dict(BEST)
    T.flight.wind = wind.copy()
    T.wait = 1
    m.W.ball.held, m.W.ball.p, m.W.ball.v = None, np.array(p0, float), np.array(v0, float)
    r = m.rally
    r.tossed = True
    R.start_play(r, {"robot": r.server, "t": float(m.W.data.time), "part": "palm", "side": r.serving_side})
    out = {"depth": round(float(depth), 2), "apex": round(float(apex), 2),
           "wind": round(float(np.linalg.norm(wind)), 2), "good": False}
    for k in range(STEPS):
        events = m.step()
        touch = next((e for e in events if e["kind"] == "touch"), None)
        land = next((e for e in events if e["kind"] == "land"), None)
        if touch is not None:
            if touch["robot"] not in T.robots:
                out["why"] = f"first touch: robot {touch['robot']}"
                return out
            out["part"] = touch["part"]
            for _ in range(5):                                       # both palms of one action
                m.step()
            good, why = judge(T.flight, m.W.ball.p, m.W.ball.v, h)
            out.update(good=good, why=why, t=round(float(m.W.data.time), 2))
            return out
        if land is not None:
            out["why"] = f"not reached (landed at {land['point'][0]:.2f}, {land['point'][1]:.2f})"
            return out
    out["why"] = "timeout"
    return out


def run(n: int = 100, seed: int = 9, log=None, wait=WAIT, depth=DEPTH, apex=APEX) -> float:
    from pathlib import Path

    from core.episode import load_plugin
    from core.sport import MatchConfig
    plugin = str(Path(__file__).resolve().parent / "plugin.py")
    sport = load_plugin(plugin)
    S = sport.build(MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A",
                                action_level="high", level=3)).W.spec
    good = 0
    for j, sv in enumerate(services(n, seed, S["ball"] | {"air_density_kg_m3": S["air_density_kg_m3"]},
                                    S["wind_max_m_s"], depth, apex)):
        cfg = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1000 + j, first="A",
                          action_level="high", level=3)
        res = receive(sport, cfg, sv, wait)
        good += res["good"]
        if log:
            log(j, res)
    return good / n


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    wait = (float(sys.argv[3]), WAIT[1]) if len(sys.argv) > 3 else WAIT
    if len(sys.argv) > 6:                                                                  # where the pass goes
        BEST["set_x"] = float(sys.argv[6])
    depth = tuple(map(float, sys.argv[4].split(","))) if len(sys.argv) > 4 else DEPTH      # what-ifs: a shorter court,
    apex = tuple(map(float, sys.argv[5].split(","))) if len(sys.argv) > 5 else APEX       # higher services only
    rate = run(n, int(sys.argv[2]) if len(sys.argv) > 2 else 9, log=lambda j, r: print(j, r, flush=True), wait=wait,
               depth=depth, apex=apex)
    print(f"B9: {rate:.2f} of {n} legal services received")
