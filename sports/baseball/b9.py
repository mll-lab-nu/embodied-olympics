"""B9, the real machine's feasibility (robot and mode rule 2): upper-bound players (they know the ball's true state and
the platform's calibrations, without the match's execution scatter) on the platform's skills under the real limits.

- pitches: a pitcher on the rubber throws at the zone's corners, edges' middles and middle at the pitching speeds: the
  share of strikes (`pitch_share`, at least PITCH_MIN);
- swings: a batter swings at machine pitches over the zone where and when the ball comes (the true flight), searching
  the platform's swings: the share it hits fair (`swing_share`, at least SWING_MIN).
And the match's scatter (D9) against the same pitcher at the zone's middle: the expected share of strikes per speed
(`strike_rates`): within STRIKES overall, fewer at the fastest speed than at the slowest (speed against control).
The fielding (reported, `fielding`), each on the platform's acts by a fielder at its station in a match:
- catch: a throw at a point of the standing glove's reach, the glove there first (`catch_share`);
- scoop: a ball at rest on the ground by the glove side, the fielder crouching (`scoop_share`);
- throw: a fielder at its station with the ball in its glove throws to the coverer on first base, whose glove waits
  on the throw's way (`throw_share`): the coverer holding it.
    python3 b9.py pitches|swings|scatter|fielding [N]
"""
from __future__ import annotations

import math
import sys

import numpy as np

import ball as BL
import batting
import field as F
import robots as R
import throwing
from referee import LIVE, Play
from world import DT, World

PITCH_MIN, SWING_MIN = 0.9, 0.9
STRIKES = (0.55, 0.75)                         # the match's share of strikes at the zone's middle (MLB: about 0.63)
BAT_STAND = F.BATTER_SPOT
SPEEDS = (7.0, 8.5, 10.0)
FAIR_DEG = 40.0                                # deg: the upper-bound batter's fair spray (fair: 45)
LAUNCH_DEG = 15.0                              # deg: and its launch, a line drive
GROUNDER_AT = (F.ZONE_X + 0.3, 0.0, 0.5)       # a ground ball's start: off the bat just in front of the plate
GROUNDER_STEPS = 3000                          # control steps a ground ball's play is followed at most (30 s)
GROUNDER_SETTLE = 50                           # control steps the batter and the pitcher stand on their walking legs
                                               # before the ground ball


def setup(n: int = 2) -> World:
    w = World(n)
    w.place(R.PITCHER, *F.MOUND)
    if n > 2:
        for i in range(2, n):
            w.place(i, -6.0, 6.0 + i, 0.0)
    w.place(R.BATTER, *BAT_STAND)
    w.settle()
    w.hands.give(R.PITCHER, "hand")
    w.stand_ready()
    return w


def pitch(w: World, speed: float, target, error=(0.0, 0.0), steps: int = 400) -> dict:
    """One pitch in world w (the pitcher holding the ball on the mound): aimed (aim), thrown (throwing.plan), its
    release scattered by `error` (D9: hands.Hands.let_go); returns where it crossed the zone's plane (None: never)."""
    team, i = w.team, R.PITCHER
    arb = team.arbs[i]
    el, az, c, miss = throwing.aim_pitch(speed, target, team.pos(i), team.heading(i))
    got, why = throwing.plan(c["speed"], el, math.degrees(az), team.heading(i), team.k, arb, arb.target()[12:29],
                             throwing.TABLES["hand"])
    if why:
        return {"why": why}
    plan, n, cell = got
    for cmd in throwing.commands(team, i, plan):
        why = team.command(i, cmd)
        if why:
            return {"why": why}
    w.release_after(i, n, plan["k0"], error)
    prev, released = w.ball_pos(), None
    for _ in range(steps):
        ev = w.step()
        if any(e["ev"] == "release" for e in ev):
            released = {"speed": round(float(np.linalg.norm(w.ball_vel())), 3)}
        p = w.ball_pos()
        if released and p[0] <= F.ZONE_X < prev[0]:
            f = (prev[0] - F.ZONE_X) / (prev[0] - p[0])
            y, z = prev[1] + f * (p[1] - prev[1]), prev[2] + f * (p[2] - prev[2])
            return {"y": round(float(y), 3), "z": round(float(z), 3), "strike": F.in_zone(y, z, BL.RADIUS),
                    **released, "cell": cell}
        prev = p
    return {"released": released, "cross": None}


def swing_at(w: World) -> dict:
    """The upper-bound batter (it knows the ball's true state and searches the feasible swings): the swings on a grid
    of heights and contact times around the ball's crossing of the swing's contact plane, each tried in a copy of the
    world; the one whose ball leaves fairest, then best launched, then fastest, swung for real."""
    tr = BL.track(w.ball_pos(), w.ball_vel())
    best = None
    for h, y, t in _grid(tr):
        hit = _try(w.copy(), h, y, t)
        if hit and (best is None or hit["key"] > best[0]["key"]):
            best = (hit, (h, y, t))
    if best is None:
        return {"why": "no swing reaches the pitch"}
    hit, (h, y, t) = best
    why = _swing(w, h, y, t)                                         # exactly the swing tried
    return {"why": why, **{k: v for k, v in hit.items() if k != "key"}, "height": round(h, 3), "y": round(y, 3),
            "t": round(t, 3)}


def _grid(track, dh=(-0.04, -0.02, 0.0, 0.02, 0.04), dy=(-0.05, 0.0, 0.05), dt=np.arange(-0.04, 0.035, 0.01)):
    """(height, y, contact time from now): the ball's height, place and time where it crosses the swing's contact
    plane, offset in height, place and time."""
    t, y, z = _crossing(track, batting.contact(float(track[0, 3]))["x"])
    t, y, z = _crossing(track, batting.contact(z, y)["x"])          # the plane of the swing that meets it there
    return [(z + a, y + c, t + b) for a in dh for c in dy for b in dt]


def _crossing(track, x: float) -> tuple[float, float, float]:
    """The track's (time, y, z) where it crosses the plane at x."""
    j = int(np.clip(np.searchsorted(-track[:, 1], -x), 1, len(track) - 1))
    f = (track[j - 1, 1] - x) / max(track[j - 1, 1] - track[j, 1], 1e-9)
    t, y, z = track[j - 1, [0, 2, 3]] + f * (track[j, [0, 2, 3]] - track[j - 1, [0, 2, 3]])
    return float(t), float(y), float(z)


def _swing(w: World, height: float, y: float, t: float) -> str | None:
    arb = w.team.arbs[R.BATTER]
    plan = batting.plan(w.team.k * DT + t, height, y, arb, arb.target()[12:29])
    return next(filter(None, (w.team.command(R.BATTER, c) for c in batting.commands(w.team, R.BATTER, plan))), None)


def _try(w: World, height: float, y: float, t: float, steps: int = 120) -> dict | None:
    """The swing in world w: the ball off the bat (exit speed, launch, spray, its point on the bat s) or None."""
    if _swing(w, height, y, t) is not None:
        return None
    for _ in range(steps):
        bat = next((e for e in w.step() if e["ev"] == "bat"), None)
        if bat:
            v = np.array(bat["exit"])
            speed = float(np.linalg.norm(v))
            launch, spray = math.degrees(math.asin(v[2] / max(speed, 1e-9))), math.degrees(math.atan2(v[1], v[0]))
            return {"exit": round(speed, 2), "launch": round(launch, 1), "spray": round(spray, 1), "s": bat["s"],
                    "key": (abs(spray) <= FAIR_DEG, -abs(launch - LAUNCH_DEG), speed)}
        if w.ball_pos()[0] < -0.5:
            return None
    return None


def at_bat(w: World, speed: float, target, error=(0.0, 0.0), steps: int = 600) -> dict:
    """A pitch and the upper-bound batter's swing at it, judged by the umpire (referee.Play) until its decision."""
    team, i = w.team, R.PITCHER
    arb = team.arbs[i]
    el, az, c, _ = throwing.aim_pitch(speed, target, team.pos(i), team.heading(i))
    (plan, n, _), why = throwing.plan(c["speed"], el, math.degrees(az), team.heading(i), team.k, arb,
                                      arb.target()[12:29], throwing.TABLES["hand"])
    for cmd in throwing.commands(team, i, plan):
        team.command(i, cmd)
    w.release_after(i, n, plan["k0"], error)
    play, swung, out = Play(team.k, 0.01), None, {}
    for _ in range(steps):
        k = team.k
        ev = w.step()
        play.step(k, w, ev)
        bat = next((e for e in ev if e["ev"] == "bat"), None)
        if bat:
            v = np.array(bat["exit"])
            out.update(exit=round(float(np.linalg.norm(v)), 2),
                       launch=round(math.degrees(math.asin(v[2] / max(np.linalg.norm(v), 1e-9))), 1),
                       spray=round(math.degrees(math.atan2(v[1], v[0])), 1), s=bat["s"])
        if play.released is not None and swung is None:
            swung = swing_at(w)
        if play.decision is not None or play.state == LIVE:
            break
    return {**out, "swing": swung, "decision": play.decision, "fair": _fair(play)}


RELEASE = (F.PITCH + 0.1, 0.45, 0.72)          # a pitch's release point (the calibrated throw's, about)


def machine(speed: float, target, frm=RELEASE):
    """The velocity of a ball leaving `frm` at `speed` that crosses the zone's plane at target (y, z), with drag (no
    spin): the elevation by bisection, the azimuth by iteration."""
    el, az = 0.0, math.atan2(target[0] - frm[1], F.ZONE_X - frm[0])
    for _ in range(4):
        lo, hi = -30.0, 45.0
        for _ in range(30):
            el = 0.5 * (lo + hi)
            hit = BL.fly_to_x(frm, _vel(speed, el, az), x_stop=F.ZONE_X)
            z = hit[1][2] if hit else -1.0
            lo, hi = (el, hi) if z < target[1] else (lo, el)
        hit = BL.fly_to_x(frm, _vel(speed, el, az), x_stop=F.ZONE_X)
        az += (hit[1][1] - target[0]) / (frm[0] - F.ZONE_X) if hit else 0.0
    return _vel(speed, el, az)


def _vel(speed, el, az):
    e = math.radians(el)
    return speed * np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])


def machine_at_bat(w: World, speed: float, target, steps: int = 400) -> dict:
    """A machine pitch (the ball put in flight from RELEASE at the zone's point `target`) and the upper-bound batter's
    swing at it, judged by the umpire until its decision: the batter's skill alone."""
    w.hands.reset()
    w.put_ball(RELEASE, machine(speed, target))
    play = Play(w.team.k, 0.01)
    play.released = w.team.k                                # the umpire's pitch has been released
    swung, out = swing_at(w), {}
    for _ in range(steps):
        k = w.team.k
        ev = w.step()
        play.step(k, w, ev)
        bat = next((e for e in ev if e["ev"] == "bat"), None)
        if bat:
            v = np.array(bat["exit"])
            out.update(exit=round(float(np.linalg.norm(v)), 2),
                       launch=round(math.degrees(math.asin(v[2] / max(np.linalg.norm(v), 1e-9))), 1),
                       spray=round(math.degrees(math.atan2(v[1], v[0])), 1), s=bat["s"])
        if play.decision is not None or play.state == LIVE:
            break
    return {**out, "swing": swung, "decision": play.decision, "fair": _fair(play), "speed": speed,
            "target": list(target)}


def _fair(play: Play) -> bool:
    """A fair ball: in play (LIVE) or decided as one (a home run)."""
    return play.state == LIVE or bool(play.decision and play.decision[0] == "play")


def swing_share(n: int = 40, seed: int = 0) -> tuple[float, list]:
    """The share of fair balls among n machine pitches over the zone (speeds SPEEDS in turn, spots uniform in the
    zone) the upper-bound batter swings at."""
    rng = np.random.default_rng(seed)
    base = setup()
    out = []
    for k in range(n):
        target = (float(rng.uniform(-F.ZONE_HALF, F.ZONE_HALF)), float(rng.uniform(F.ZONE_LO, F.ZONE_HI)))
        out.append(machine_at_bat(base.copy(), SPEEDS[k % len(SPEEDS)], target))
    return sum(r["fair"] for r in out) / n, out


def pitch_share() -> tuple[float, list]:
    """The share of strikes among pitches at the zone's 9 points (corners, edges' middles, middle) at every speed of
    SPEEDS, unscattered."""
    base = setup()
    mid = 0.5 * (F.ZONE_LO + F.ZONE_HI)
    spots = [(y, z) for z in (F.ZONE_LO, mid, F.ZONE_HI) for y in (-F.ZONE_HALF, 0.0, F.ZONE_HALF)]
    out = [{**pitch(base.copy(), s, spot), "band": s, "target": spot} for s in SPEEDS for spot in spots]
    return sum(bool(r.get("strike")) for r in out) / len(out), out


def strike_rates(draws: int = 20000, seed: int = 0) -> dict:
    """The match's expected share of strikes at the zone's middle per speed of SPEEDS: the pitch's crossing is linear
    in the scatter's two draws (D9; measured: within 2 mm), so three pitches (unscattered, one sigma up, one sigma
    across) give it for `draws` draws."""
    base = setup()
    mid = (0.0, 0.5 * (F.ZONE_LO + F.ZONE_HI))
    E = np.random.default_rng(seed).normal(size=(draws, 2))
    out = {}
    for s in SPEEDS:
        p0, pe, pa = (np.array([r["y"], r["z"]]) for r in (pitch(base.copy(), s, mid, e)
                                                          for e in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))))
        P = p0 + E[:, :1] * (pe - p0) + E[:, 1:] * (pa - p0)
        out[s] = float(np.mean((np.abs(P[:, 0]) <= F.ZONE_HALF + BL.RADIUS) & (P[:, 1] >= F.ZONE_LO - BL.RADIUS) &
                               (P[:, 1] <= F.ZONE_HI + BL.RADIUS)))
    return out


# ---------------------------------------------------------------------------------------------- fielding
def _fielding_match(seed: int):
    """A single match fielded by side A (the bottom half), placed for its pitch, its fielders standing."""
    import match as M
    from core.sport import MatchConfig
    m = M.Baseball(MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, first="A", level=1))
    m.inn.top = False
    m.reset()
    for _ in range(60):
        m.step()
    return m


def _act(m, cmd) -> None:
    import skills
    low, _ = skills.lower(m, "A", cmd)
    m.do("A", low)


def _run(m, steps: int, at: dict) -> None:
    for k in range(steps):
        if k in at:
            at[k]()
        m.step()


def _frame(w, i):
    p, h = np.asarray(w.team.pos(i), float), w.team.heading(i)
    return p, np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])


def catch_share(n: int = 24) -> tuple[float, list]:
    """Throws at points of the standing glove's reach (forward 0.3-0.5 m, left -0.1-0.3 m, 0.6-1.3 m up) from 6-10 m
    in front at 8-12 m/s, the glove there first (on the ball's flight: ball.track), open towards the ball: the share
    caught."""
    import fielding
    import tactics
    geo, out = fielding.geometry(), []
    for j in range(n):
        m, i = _fielding_match(100 + j), R.FIELDERS[j % 3]
        p, f, left = _frame(m.W, i)
        g = np.random.default_rng(j)
        to = np.r_[p + g.uniform(0.3, 0.5) * f + g.uniform(-0.1, 0.3) * left, g.uniform(0.6, 1.3)]
        frm = np.r_[p + g.uniform(6.0, 10.0) * f, 1.3]
        sp, el, az = tactics.throw_to(geo, frm, to, g.uniform(8.0, 12.0))
        e, a = math.radians(el), math.radians(az)
        v = sp * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        path = BL.track(frm, v, x_end=-20.0)[:, 1:]                # the true flight: the glove where it passes
        to = path[int(np.argmin(np.linalg.norm(path - to, axis=1)))]
        ent = ("fielder1", "fielder2", "fielder3")[j % 3]
        face = [float(x) for x in -v / np.linalg.norm(v)]            # the opening towards the ball coming
        _run(m, 250, {1: lambda: _act(m, {"type": "glove", "entity": ent, "x": to[0], "y": to[1], "z": to[2],
                                          "face": face}),
                      50: lambda: m.W.put_ball(frm, v)})
        out.append({"ok": m.W.hands.holder == (i, "glove"), "speed": round(sp, 1), "z": round(float(to[2]), 2)})
    return sum(r["ok"] for r in out) / n, out


def scoop_share(n: int = 24) -> tuple[float, list]:
    """Balls at rest by the glove side (forward 0.25-0.5 m, left 0.22-0.36 m of the pelvis), the fielder crouching:
    the share scooped."""
    out = []
    for j in range(n):
        m, i = _fielding_match(200 + j), R.FIELDERS[j % 3]
        p, f, left = _frame(m.W, i)
        g = np.random.default_rng(1000 + j)
        at = p + g.uniform(0.25, 0.5) * f + g.uniform(0.22, 0.36) * left
        ent = ("fielder1", "fielder2", "fielder3")[j % 3]
        _run(m, 320, {1: lambda: m.W.put_ball((*at, BL.RADIUS), (0.0, 0.0, 0.0)),
                      5: lambda: _act(m, {"type": "scoop", "entity": ent, "x": float(at[0]), "y": float(at[1])})})
        out.append({"ok": m.W.hands.holder == (i, "glove"), "fallen": m.W.fallen(i)})
    return sum(r["ok"] for r in out) / n, out


def throw_share(n: int = 24) -> tuple[float, list]:
    """A fielder 0.375-1 base length (3.75-10 m) from first base in fair territory (a direct throw's reach) with the
    ball in its glove, turned for the throw (tactics.throw_heading), throws to the coverer on the bag (fielder1, its
    glove waiting on the throw's way at chest height, then meeting the throw on its way as the scripted team's does:
    scripted.meet) at the slowest speed rising at most scripted.THROW_EL: the share the coverer holds."""
    import fielding
    import scripted
    import tactics
    geo, out = fielding.geometry(), []
    for j in range(n):
        m = _fielding_match(300 + j)
        w = m.W
        bag, _ = tactics.first_base_spots(geo)
        bag = np.asarray(bag, float)
        g = np.random.default_rng(2000 + j)
        while True:                                  # that far from the bag, fair, inside the bases
            d, a = g.uniform(0.375, 1.0) * F.BASE, g.uniform(0.0, 2 * math.pi)
            frm = bag + d * np.array([math.cos(a), math.sin(a)])
            if frm[0] > abs(frm[1]) + 1.0 and math.hypot(*frm) < F.BASE * 1.6:
                break
        i, ent = (R.FIELDERS[1], "fielder2") if j % 2 else (R.FIELDERS[2], "fielder3")
        to = bag - scripted.CATCH_OUT * (bag - frm) / np.linalg.norm(bag - frm)
        team = scripted.Team(m, "A", 2)
        speed = team.throw_speed(tuple(frm), tuple(to))
        face = tactics.throw_heading(geo, frm, to, speed)
        w.team.place(i, float(frm[0]), float(frm[1]), face)
        w.team.place(R.FIELDERS[0], bag[0], bag[1], math.atan2(frm[1] - bag[1], frm[0] - bag[0]))
        w.hands.give(i, "glove")
        _run(m, 120, {})
        frm = np.asarray(w.team.pos(i), float)
        thr = team.throw_for(tuple(frm), tuple(to), w.team.heading(i), speed)
        if thr is None:
            out.append({"ok": False, "why": "no calibrated throw", "dist": round(float(np.linalg.norm(bag - frm)), 1)})
            continue
        sp, el, az = thr
        glove = {"type": "glove", "entity": "fielder1", "x": float(to[0]), "y": float(to[1]), "z": scripted.CATCH_Z,
                 "face": [float(x) for x in np.r_[frm - to, scripted.OPEN_UP * np.linalg.norm(frm - to)] /
                          np.linalg.norm(np.r_[frm - to, scripted.OPEN_UP * np.linalg.norm(frm - to)])]}
        _run(m, 2, {1: lambda: _act(m, glove)})
        _act(m, {"type": "throw", "entity": ent, "speed": sp, "elevation": el, "azimuth": az})
        for k in range(400):                         # the coverer's glove meets the throw on its way (scripted)
            if w.hands.holder is None and k % scripted.REPLAN == 0:
                _act(m, scripted.meet(geo, w, "fielder1"))
            m.step()
        out.append({"ok": w.hands.holder == (R.FIELDERS[0], "glove"), "speed": round(sp, 1),
                    "dist": round(float(np.linalg.norm(bag - frm)), 1)})
    return sum(r["ok"] for r in out) / n, out


def ground_out_share(n: int = 24) -> tuple[float, list]:
    """The whole chain against the clock (ground_out): the share of n ground balls the play itself ends in an out."""
    out = [ground_out(j) for j in range(n)]
    return sum(r["ok"] for r in out) / n, out


def ground_out(j: int) -> dict:
    """Case j of the whole chain against the clock: a ground ball off the bat (5-9 m/s, 2-8 deg down, over the
    infield's fair +-35 deg) from just in front of the plate, the batter-runner off to first at once; the reference's
    fielding (the scripted team's, level 2) from the stations: the chase, the scoop, the stand, the throw to the
    coverer on the bag. Whether the play itself (referee.Play) ends in an out; when a fielder first held the ball,
    whether one threw it, which fell."""
    import referee
    import scripted
    m = _fielding_match(400 + j)
    team, w = scripted.Team(m, "A", 2), m.W
    g = np.random.default_rng(3000 + j)
    sp, el, az = g.uniform(5.0, 9.0), math.radians(g.uniform(-8.0, -2.0)), math.radians(g.uniform(-35.0, 35.0))
    w.drop_bat()
    for i in (R.BATTER, R.PITCHER):                 # as after the pitch and the swing: on their walking legs
        w.team.command(i, {"type": "release", "group": "legs"})
    _run(m, GROUNDER_SETTLE, {})
    w.put_ball(GROUNDER_AT, sp * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]))
    m.play.released = m.play.hit_k = m.k
    m.play.state = referee.BATTED
    n_log, held, thrown, fell = len(m.log), None, False, set()
    for k in range(GROUNDER_STEPS):
        if len(m.log) > n_log:
            break
        team.act()
        ev = m.step()
        held = held if held is not None or w.hands.holder is None else round(k * DT, 1)
        thrown = thrown or any(e["ev"] == "release" and e["robot"] != R.BATTER for e in ev)
        fell |= {e["robot"] for e in ev if e["ev"] == "fall" and e["robot"] != R.BATTER}
    e = m.log[n_log] if len(m.log) > n_log else {}
    return {"ok": e.get("reached") == 0, "result": e.get("result"), "speed": round(sp, 1),
            "spray": round(math.degrees(az)), "held_s": held, "thrown": thrown, "fell": sorted(fell),
            "s": round(k * DT, 1)}


def fielding_shares(n: int = 24) -> dict:
    return {name: f(n)[0] for name, f in (("catch", catch_share), ("scoop", scoop_share), ("throw", throw_share),
                                          ("ground_out", ground_out_share))}


def by_band(results: list) -> dict:
    """The strike share of each speed band."""
    return {b: round(float(np.mean([bool(r.get("strike")) for r in results if r["band"] == b])), 3) for b in SPEEDS}


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "fielding":
        for name, f in (("catch", catch_share), ("scoop", scoop_share), ("throw", throw_share)):
            share, res = f(int(sys.argv[2]) if len(sys.argv) > 2 else 24)
            print(name, round(share, 3), res)
        sys.exit()
    if what == "scatter":
        rates = strike_rates()
        print("strike rates", {s: round(r, 3) for s, r in rates.items()}, "overall", round(float(np.mean(list(
            rates.values()))), 3))
        sys.exit()
    share, res = pitch_share() if what == "pitches" else swing_share(int(sys.argv[2]) if len(sys.argv) > 2 else 24)
    print(what, "share", share, by_band(res) if what == "pitches" else "")
    for r in res:
        print({k: v for k, v in r.items() if k != "cell"})
