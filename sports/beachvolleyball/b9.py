"""B9 (robot and mode rule 2, CONTRIBUTING.md): can the real robots receive a legal service? The upper-bound
receiver is the scripted pair at its best (BEST: the ball's and the wind's true state, a look every 50 ms, no aiming
error; a block of either arm, scripted.py) on the sport's own robots, limits and planner, its legs the platform's
running policy (LEGS: world.py World.give; or FALCON's, for comparison), waiting where it chooses (WAIT); the
services are drawn over every legal service a server could make (behind its end line, any depth past the service
line and any side of the receiving half, any arc that rises at least 4 m (D12), any wind of the match), put in flight
as a service just hit. A receive is good when the receivers touch the ball first (a palm, or any part of the body:
9.2.1) and the ball then rises at least RISE m above the contact and comes down inside the court (on the receiving
half: a pass; or across the net inside the crossing space: a return).

    python3 b9.py [N] [SEED] [WAIT_X] [DEPTH_LO,HI] [APEX_LO,HI] [LEGS]   one line per service and the rate (in the
                                                                    sport's directory, the repository on the path)
Each line also says how the receive went: the block planned last (who, arm), at its contact step how far the robot
stood from its stance (arrive_m), how fast it still moved (sway_m_s), how far its trunk leant (tilt_deg), and what
the ball met (part, the geom, its effective mass m_eff, the contact point on the palm's face from its heel: heel_m).
2026-10-22 (100 services, seed 9): the runner 95 received (97 palm touches: effective mass p10/50/90 7.1/9.1/11.6
kg, 1 cm from the heel p50); FALCON's legs 36 (36 not reached: 32 of 100 within 10 cm of their stance). Under the
official rule (no apex minimum, no service line; 250 fresh services, seeds 21-22, cluster A): 221 received (88 %; landing
within 1.5 m of the net 30 of 42); the rest mostly too far to reach in time (17) or a palm's edge (9). A receiver
falling within AFTER steps of the receive spoils it; LEAD > 0 plans as the levels do (off the world thread); receive's
level: the pair of a level (scripted.LEVELS, BOSS) on the same services, as it plays in a match (its sight, reaction
and receive in steps) for comparison.
"""
from __future__ import annotations

import math
import sys

import numpy as np

import court
import impact
import referee as R
import scripted
from plan import BLOCK_HEEL
from plugin import PIN, SERVER_ARMS
from tactics import Flight

BEST = {"react": 5, "aim_m": 0.0, "read_m": 0.0, "wind_m_s": 0.0, "touches": 2,
        "serve_x": (3.6 * court.SCALE, 5.6 * court.SCALE), "serve_y": 2.3 * court.SCALE, "serve_aim_m": 0.0,
        "serve_high": 0.2, "late": 0.15, "swing": scripted.SWING, "rise": scripted.SWING_RISE}
        # late: its block's arm planned again until 0.15 s before the contact (scripted.py block_best); swing, rise:
        # the active pass (plan.block_push; task 27's bench, 0.7 court: 38 -> 56 of 100 legal services received)
DEPTH = (court.SERVICE_LINE, court.HALF_L - 0.2)  # m off the net: where a service comes down (D12: past the line)
APEX = (court.SERVICE_APEX, 4.6)                 # m: its arc's highest point (D12: at least SERVICE_APEX)
CONTACT = ((0.25, 0.7), 2.4 * court.SCALE, (0.6, 0.95))   # the server's palm: this far behind the end line, |y|
                                                           # within, height
RISE = 0.5                                       # m: a good receive rises at least this far above the contact
WAIT = (4.0 * court.SCALE, 1.3 * court.SCALE)    # m: where the receivers wait (off the net, either side of the middle;
                                                 # D4's 3.6, 1.5: 93 of 100 received, 95 here, the runner stiller)
STEPS = 450                                      # control steps a service is followed (4.5 s)
AFTER = 100                                      # control steps after the receive a fall of a receiver spoils it
LEGS = "runner"                                  # the receivers' legs: the platform's running policy, or "falcon"
LEAD = 0                                         # control steps from a play's snapshot to its effect (0: at once; the
                                                 # levels' and the BOSS's PLAN_LEAD: planned off the world thread)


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


def contacts(W) -> list:
    """The ball's contacts with the robots from now on, as they happen: (robot, geom, effective mass, the point in the
    geom's frame) of each that pushed (World.contact wrapped)."""
    seen, contact = [], W.contact

    def wrapped(g, hit, e):
        i, point = W.owner[g], hit[2]
        m_eff = impact.effective_mass(W.model, W.data, W.model.geom_bodyid[g], point, hit[1], W.dofs[i], W.stops[i])[0]
        local = W.data.geom_xmat[g].reshape(3, 3).T @ (point - W.data.geom_xpos[g])
        pushed = contact(g, hit, e)
        if pushed:
            seen.append((i, g, m_eff, local))
        return pushed
    W.contact = wrapped
    return seen


def standing(m, T, out) -> None:
    """The block under way (scripted Team.block): who, which arm, and how far its robot stands from its stance and
    how fast it moves now (at the contact), how far its palm's face is turned off the block's normal."""
    b = T.block
    if b is None:
        return
    st = m.W.robot_state(b["who"])
    g = m.W.palms[b["who"]][0 if b["arm"] == "left" else 1]
    face = m.W.data.geom_xmat[g].reshape(3, 3)[:, 1]                 # the palm's face normal against the block's
    out["n_err_deg"] = round(math.degrees(math.acos(min(1.0, abs(float(face @ np.asarray(b["n"], float)))))), 1)
    out.update(who=b["who"], arm=b["arm"], az=b.get("az"), miss=b.get("miss"), off=b.get("off"), plan_why=b.get("why"),
               fixes=[w or "ok" for _, w in b.get("fixes", [])], late_s=round((b["k_c"] - m.k) / 100, 2),
               arrive_m=round(math.hypot(st["x"] - b["stand"][0], st["y"] - b["stand"][1]), 3),
               sway_m_s=round(math.hypot(st["vx"], st["vy"]), 3),
               tilt_deg=round(math.degrees(math.acos(math.cos(st["roll"]) * math.cos(st["pitch"]))), 1))


def after(W, robots, steps=AFTER) -> list:
    """The receivers that fall within `steps` control steps after the receive (the world alone steps on: the commands
    in force, no new play)."""
    fell = []
    for _ in range(steps):
        W.step()
        fell += [i for i in robots if i not in fell and W.fallen(i)]
    return fell


def receive(sport, cfg, service, wait=WAIT, legs=LEGS, level=None) -> dict:
    """One service at the upper-bound receivers (the scripted pair of a single match at BEST, waiting at `wait`, on
    `legs`); level: the pair of that level instead (cfg's: its tech, its sight, its reaction; scripted.LEVELS, BOSS)."""
    p0, v0, wind, depth, apex = service
    m = sport.build(cfg)
    m.W.wind = wind.copy()
    T = m.scripted
    T.lead = LEAD                                                # (the robots' bound: every play at once)
    for i in T.robots:                                           # (before their placement: the policy starts fresh)
        m.W.give(i, legs)
    for i, y in zip((0, 1), (4.5, -4.5)):                       # the serving pair out of the ball's way (the
        m.W.place(i, -court.HALF_L - 2.0, y, 0.0, SERVER_ARMS if i == m.server else None)   # server holding it)
    h = m.side_of_robot(T.robots[0])
    for i, y in zip(T.robots, (-wait[1], wait[1])):             # the receivers where they wait, standing
        m.W.place(i, h * wait[0], y, 0.0 if h < 0 else math.pi)
    for _ in range(30):
        m.step()
    if level is None:
        T.tech = dict(BEST)
    if T.peer():                                                 # (its windsocks read in this service's wind)
        T.winds = [T.eyes.socks(wind)]
        T.flight.wind = np.r_[T.winds[0], 0.0]
    else:
        T.flight.wind = wind.copy()
    T.wait = 1 if level is None else int(T.tech["react"])       # (a level reacts as in a match: react after the hit)
    m.W.ball.held, m.W.ball.p, m.W.ball.v = None, np.array(p0, float), np.array(v0, float)
    r = m.rally
    r.tossed = True
    R.start_play(r, {"robot": r.server, "t": float(m.W.data.time), "part": "palm", "side": r.serving_side})
    out = {"depth": round(float(depth), 2), "apex": round(float(apex), 2),
           "wind": round(float(np.linalg.norm(wind)), 2), "good": False}
    seen = contacts(m.W)
    for k in range(STEPS):
        for side, row in m.platform_commands(m.k) if LEAD else ():   # (a play planned off the thread takes effect)
            m.apply(side, row)
        events = m.step()
        touch = next((e for e in events if e["kind"] == "touch"), None)
        land = next((e for e in events if e["kind"] == "land"), None)
        if T.block is not None and m.k == T.block["k_c"]:
            standing(m, T, out)
        if touch is not None:
            if touch["robot"] not in T.robots:
                out["why"] = f"first touch: robot {touch['robot']}"
                return out
            out["part"], out["toucher"] = touch["part"], touch["robot"]
            standing(m, T, out)
            i, g, m_eff, local = seen[0]
            out.update(geom=m.W.model.geom(g).name[3:], m_eff=round(float(m_eff), 2))
            if g in m.W.palms[i]:                                # the palm's heel: BLOCK_HEEL towards the wrist (-x)
                out["heel_m"] = [round(float(local[0] + BLOCK_HEEL), 3), round(float(local[2]), 3)]
            for _ in range(5):                                       # both palms of one action
                m.step()
            good, why = judge(T.flight, m.W.ball.p, m.W.ball.v, h)
            out.update(good=good, why=why, t=round(float(m.W.data.time), 2))
            fell = after(m.W, T.robots)
            if fell:                                             # a receiver down after it: no good receive
                out.update(good=False, why=f"fell: robot {fell[0]} ({why})", fell=fell)
            return out
        if land is not None:
            out["why"] = f"not reached (landed at {land['point'][0]:.2f}, {land['point'][1]:.2f})"
            return out
    out["why"] = "timeout"
    return out


def run(n: int = 100, seed: int = 9, log=None, wait=WAIT, depth=DEPTH, apex=APEX, legs=LEGS, only=None,
        level=None) -> float:
    """The share of n services received (only: the services' indices played, the rest skipped; level: receive()'s)."""
    from pathlib import Path

    from core.episode import load_plugin
    from core.sport import MatchConfig
    plugin = str(Path(__file__).resolve().parent / "plugin.py")
    sport = load_plugin(plugin)
    S = sport.build(MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A",
                                action_level="high", level=3, params=PIN)).W.spec
    good = 0
    for j, sv in enumerate(services(n, seed, S["ball"] | {"air_density_kg_m3": S["air_density_kg_m3"]},
                                    S["wind_max_m_s"], depth, apex)):
        if only is not None and j not in only:
            continue
        cfg = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1000 + j, first="A",
                          action_level="high", level=level or 3, params=PIN)
        res = receive(sport, cfg, sv, wait, legs, level)
        good += res["good"]
        if log:
            log(j, res)
    return good / n


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    wait = (float(sys.argv[3]), WAIT[1]) if len(sys.argv) > 3 else WAIT
    depth = tuple(map(float, sys.argv[4].split(","))) if len(sys.argv) > 4 else DEPTH      # what-ifs: a shorter court,
    apex = tuple(map(float, sys.argv[5].split(","))) if len(sys.argv) > 5 else APEX       # higher services only
    legs = sys.argv[6] if len(sys.argv) > 6 else LEGS
    rate = run(n, int(sys.argv[2]) if len(sys.argv) > 2 else 9, log=lambda j, r: print(j, r, flush=True), wait=wait,
               depth=depth, apex=apex, legs=legs)
    print(f"B9: {rate:.2f} of {n} legal services received")
