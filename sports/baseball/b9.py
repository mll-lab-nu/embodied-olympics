"""B9, the real machine's feasibility (robot and mode rule 2): upper-bound players (they know the ball's true state and
the platform's calibrations, without the match's execution scatter) on the platform's skills under the real limits,
their pitcher and batter a peer level's robots as in a match (calibrate.peer_world: the open-control arbiter, its joint
sensing on), each share pooled over the sensing's seeds SENSES (the coordinator's decision, 2026-11-01).

- pitches: a pitcher on the rubber throws at the zone's corners, edges' middles and middle at the pitching speeds: the
  share of strikes (`pitch_share`, at least PITCH_MIN);
- swings: a batter swings at machine pitches over the zone where and when the ball comes (the true flight), searching
  the platform's swings: the share it hits fair (`swing_share`, at least SWING_MIN).
And the match's scatter (D9: the release's timing) against the same pitcher at the zone's middle: the expected share
of strikes per speed (`strike_rates`): within STRIKES overall, fewer at the fastest speed than at the slowest (speed
against control).
The fielding (reported, `fielding`), each on the platform's acts by a fielder at its station in a match:
- catch: a throw at a point of the standing glove's reach, the glove there first (`catch_share`);
- scoop: a ball at rest on the ground by the glove side, the fielder crouching (`scoop_share`);
- throw: a fielder at its station with the ball in its glove throws to the coverer on first base, whose glove waits
  on the throw's way (`throw_share`): the coverer holding it.
And the scripted catcher (catching.py) against the platform's pitches with the match's scatter at the zone's 9 points:
per speed the share of strikes held 1 s after the catch without a fall, and touching the bat (`catcher_share`).
    python3 b9.py swings|fielding|catcher [N]
    python3 b9.py pitches|scatter [exact|platform|SEED] # one sensing's seed, or none ("exact"), or the platform's
                                                        # robots (calibrate.platform_world); default: SENSES pooled
    python3 b9.py catcher N PART PARTS OUT.json   # an array's part of the catcher's trials
"""
from __future__ import annotations

import math
import sys

import numpy as np

import ball as BL
import batting
import field as F
import hands
import robots as R
import simplify
import throwing
from world import FENCE, GROUND, NET
from world import DT, SUB, World

PITCH_MIN, SWING_MIN = 0.5, 0.75               # the pitches': the joint sensing scatters a release's crossing by up
                                               # to 0.2-0.4 m across the plate at the zone's corners and edges
                                               # (pitch_share 0.59-0.70 per seed, 0.66 over SENSES, 2026-11-01; 0.9
                                               # with the sensing off before); the swings': swings.json of
                                               # 2026-11-01 (every swing within the limits on the platform),
                                               # swing_share(16, first=True) 0.75-0.875 per seed of SENSES
SENSES = (1, 2, 3, 4)                          # the joint sensing's seeds the shares pool over (setup)
STRIKES = (0.55, 0.75)                         # the match's share of strikes at the zone's middle (MLB: about 0.63)
BAT_STAND = F.BATTER_SPOT
SPEEDS = (8.0, 8.75, 9.5)                      # m/s: the pitching speeds from the 6.5 m rubber (the hand table's
                                               # strike releases reach 9.5 m/s since main #489: its base motion
                                               # faster turns the wrist past its speed limit; 10.5 before)
FAIR_DEG = 40.0                                # deg: the upper-bound batter's fair spray (fair: 45)
LAUNCH_DEG = 15.0                              # deg: and its launch, a line drive
GROUNDER_AT = (F.ZONE_X + 0.3, 0.0, 0.5)       # a ground ball's start: off the bat just in front of the plate
GROUNDER_STEPS = simplify.steps(30.0)          # control steps a ground ball's play is followed at most (30 s)
GROUNDER_SETTLE = simplify.steps(0.5)          # control steps the batter and the pitcher stand on their walking legs
                                               # before the ground ball


def setup(n: int = 2, sense=SENSES[0]) -> World:
    """A world of n robots as the scripted team has them (the runner on the legs), the pitcher and the batter a peer
    level's (calibrate.peer_world: their joint sensing seeded `sense`, or "exact"; None: the platform's robots,
    calibrate.platform_world), the pitcher on the rubber with a new ball and the batter in the box, placed for a
    pitch."""
    import calibrate
    w = calibrate.platform_world(n) if sense is None else calibrate.peer_world(n, sense, (R.PITCHER, R.BATTER))
    w.place(R.PITCHER, *F.MOUND)
    if n > 2:
        for i in range(2, n):
            w.place(i, -6.0, 6.0 + i, 0.0)
    w.place(R.BATTER, *BAT_STAND)
    w.settle()
    w.hands.give(R.PITCHER, "hand")
    w.stand_ready()
    return w


def phys_steps(n: int) -> int:
    """A throwing table's release offset n (its 1 ms rows: throwing.SUB per control step) in the world's physics steps
    (RCB_BB_PHYS_MS, simplify.py; the match converts a plan's `open`, in seconds, the same way: World.command)."""
    return n if SUB == throwing.SUB else int(round(n * SUB / throwing.SUB))


def pitch(w: World, speed: float, target, error: float = 0.0, steps: int = 400) -> dict:
    """One pitch in world w (the pitcher holding the ball on the mound): aimed (aim), thrown (throwing.plan), its
    release off by `error` x hands.SIGMA_T (D9: hands.Hands.schedule_release); returns where it crossed the zone's
    plane (None: never)."""
    team, i = w.team, R.PITCHER
    arb = team.arbs[i]
    T = throwing.hand(arb.sense is not None)        # the peers' table with the joint sensing on, else the platform's
    el, az, c, miss = throwing.aim_pitch(speed, target, team.pos(i), team.heading(i), T=T)
    got, why = throwing.plan(c["speed"], el, math.degrees(az), team.heading(i), team.k, arb, arb.target()[12:29], T)
    if why:
        return {"why": why}
    plan, n, cell = got
    for cmd in throwing.commands(team, i, plan):
        why = team.command(i, cmd)
        if why:
            return {"why": why}
    w.release_after(i, phys_steps(n), plan["k0"], error)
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


def swing_at(w: World, first: bool = False) -> dict:
    """The upper-bound batter (it knows the ball's true state and searches the feasible swings): the swings on a grid
    of heights and contact times around the ball's crossing of the swing's contact plane, each tried in a copy of the
    world (nearest the crossing first); the one whose ball leaves fairest, then best launched, then fastest, swung for
    real (first: the first fair one: whether a fair swing exists, at a few tries' cost)."""
    tr = BL.track(w.ball_pos(), w.ball_vel())
    best = None
    for h, y, t in _grid(tr):
        hit = _try(w.copy(), h, y, t)
        if hit and (best is None or hit["key"] > best[0]["key"]):
            best = (hit, (h, y, t))
            if first and hit["key"][0]:
                break
    if best is None:
        return {"why": "no swing reaches the pitch"}
    hit, (h, y, t) = best
    why = _swing(w, h, y, t)                                         # exactly the swing tried
    return {"why": why, **{k: v for k, v in hit.items() if k != "key"}, "height": round(h, 3), "y": round(y, 3),
            "t": round(t, 3)}


def _grid(track, dh=(-0.04, -0.02, 0.0, 0.02, 0.04), dy=(-0.05, 0.0, 0.05), dt=np.arange(-0.04, 0.035, 0.01)):
    """(height, y, contact time from now): the ball's height, place and time where it crosses the swing's contact
    plane, offset in height, place and time (the nearest first, in steps of the offsets)."""
    t, y, z = _crossing(track, batting.contact(float(track[0, 3]))["x"])
    t, y, z = _crossing(track, batting.contact(z, y)["x"])          # the plane of the swing that meets it there
    offsets = sorted(((a, c, b) for a in dh for c in dy for b in dt),
                     key=lambda o: abs(o[0]) / 0.02 + abs(o[1]) / 0.05 + abs(o[2]) / 0.01)
    return [(z + a, y + c, t + b) for a, c, b in offsets]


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


def at_bat(w: World, speed: float, target, error: float = 0.0, steps: int = 1200) -> dict:
    """A pitch and the upper-bound batter's swing at it, judged by the umpire (referee.Play) until its decision."""
    team, i = w.team, R.PITCHER
    arb = team.arbs[i]
    T = throwing.hand(arb.sense is not None)
    el, az, c, _ = throwing.aim_pitch(speed, target, team.pos(i), team.heading(i), T=T)
    (plan, n, _), why = throwing.plan(c["speed"], el, math.degrees(az), team.heading(i), team.k, arb,
                                      arb.target()[12:29], T)
    for cmd in throwing.commands(team, i, plan):
        team.command(i, cmd)
    w.release_after(i, phys_steps(n), plan["k0"], error)
    judge, swung, out, released = Judge(), None, {}, False
    for _ in range(steps):
        ev = w.step()
        released = released or any(e["ev"] == "release" for e in ev)
        judge.step(w, ev)
        bat = next((e for e in ev if e["ev"] == "bat"), None)
        if bat:
            out.update(_exit(bat))
        if released and swung is None:
            swung = swing_at(w)
        if judge.decision is not None:
            break
    return {**out, "swing": swung, "decision": judge.decision, "fair": judge.decision == "fair"}


def _exit(bat: dict) -> dict:
    v = np.array(bat["exit"])
    return {"exit": round(float(np.linalg.norm(v)), 2),
            "launch": round(math.degrees(math.asin(v[2] / max(np.linalg.norm(v), 1e-9))), 1),
            "spray": round(math.degrees(math.atan2(v[1], v[0])), 1), "s": bat["s"]}


class Judge:
    """A pitch's batted ball judged fair or foul as the umpire does (referee.Umpire._batted, without the rules engine
    or the fielders): decision "fair", "foul", "miss" (past the batter untouched) or None until then."""

    def __init__(self):
        self.hit, self.touched, self.decision = False, False, None

    def step(self, w, events):
        p, v = w.ball_pos(), w.ball_vel()
        for e in events:
            if e["ev"] == "bat":
                self.hit = True
            elif self.hit and e["ev"] == "touch":
                self.touched = True
                if e["what"] == NET or p[0] < 0.0:
                    self.decision = "foul"
                elif e["what"] in (GROUND, FENCE) and math.hypot(p[0], p[1]) >= F.BASE or 0 <= e["what"] < R.N:
                    self.decision = "fair" if F.fair(p[0], p[1]) else "foul"
                if self.decision:
                    return
        if not self.hit:
            if p[0] < -0.5:
                self.decision = "miss"
            return
        if not F.in_play_area(p[0], p[1]):
            self.decision = "fair" if F.fair(p[0], p[1]) else "foul"
        elif self.touched and (math.hypot(p[0], p[1]) >= F.BASE or np.linalg.norm(v) < 0.05):
            self.decision = "fair" if F.fair(p[0], p[1]) else "foul"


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


def machine_at_bat(w: World, speed: float, target, steps: int = 1200, first: bool = False) -> dict:
    """A machine pitch (the ball put in flight from RELEASE at the zone's point `target`) and the upper-bound batter's
    swing at it, judged by the umpire until its decision: the batter's skill alone."""
    w.hands.reset()
    w.put_ball(RELEASE, machine(speed, target))
    judge, out = Judge(), {}
    swung = swing_at(w, first)
    for _ in range(steps):
        ev = w.step()
        judge.step(w, ev)
        bat = next((e for e in ev if e["ev"] == "bat"), None)
        if bat:
            out.update(_exit(bat))
        if judge.decision is not None:
            break
    return {**out, "swing": swung, "decision": judge.decision, "fair": judge.decision == "fair", "speed": speed,
            "target": list(target)}


def swing_share(n: int = 40, seed: int = 0, senses=SENSES, first: bool = False) -> tuple[float, list]:
    """The share of fair balls among n machine pitches over the zone (speeds SPEEDS in turn, spots uniform in the
    zone, the sensing's seeds of senses in turn: setup) the upper-bound batter swings at (first: swing_at's)."""
    rng = np.random.default_rng(seed)
    bases = [setup(sense=x) for x in senses]
    out = []
    for k in range(n):
        target = (float(rng.uniform(-F.ZONE_HALF, F.ZONE_HALF)), float(rng.uniform(F.ZONE_LO, F.ZONE_HI)))
        out.append(machine_at_bat(bases[k % len(bases)].copy(), SPEEDS[k % len(SPEEDS)], target, first=first))
    return sum(r["fair"] for r in out) / n, out


def pitch_share(senses=SENSES) -> tuple[float, list]:
    """The share of strikes among pitches at the zone's 9 points (corners, edges' middles, middle) at every speed of
    SPEEDS, unscattered, in the world of each of senses (setup)."""
    mid = 0.5 * (F.ZONE_LO + F.ZONE_HI)
    spots = [(y, z) for z in (F.ZONE_LO, mid, F.ZONE_HI) for y in (-F.ZONE_HALF, 0.0, F.ZONE_HALF)]
    out = []
    for x in senses:
        base = setup(sense=x)
        out += [{**pitch(base.copy(), s, spot), "band": s, "target": spot, "sense": x}
                for s in SPEEDS for spot in spots]
    return sum(bool(r.get("strike")) for r in out) / len(out), out


OFFSETS_MS = np.arange(-8.0, 8.01, 1.0)        # ms: the releases' timing errors flown (strike_rates: +-5.3 sigma)


def strike_curve(base: World, speed: float, target) -> np.ndarray:
    """Where pitches at `speed` aimed at `target` cross the zone's plane (y, z; nan: never) with their release
    OFFSETS_MS off (D9's timing error; the release interpolated within the physics step, so the crossing moves
    smoothly with it)."""
    out = []
    for ms in OFFSETS_MS:
        r = pitch(base.copy(), speed, target, ms / (1000.0 * hands.SIGMA_T))
        out.append((r["y"], r["z"]) if "y" in r else (np.nan, np.nan))
    return np.array(out)


def strike_rates(draws: int = 20000, seed: int = 0, senses=SENSES) -> dict:
    """The match's expected share of strikes at the zone's middle per speed of SPEEDS: each pitch's crossing at its
    release's timing error (strike_curve), interpolated at `draws` draws of N(0, hands.SIGMA_T), averaged over the
    worlds of senses (setup). A draw whose nearest flown error never crossed the plane (the ball hit the batter) is
    no strike; the others interpolated between the errors that crossed (a never-crossing one inside the
    interpolation counted the draws of both its neighbouring millisecond intervals as no strike, 11-03)."""
    mid = (0.0, 0.5 * (F.ZONE_LO + F.ZONE_HI))
    t = np.clip(np.random.default_rng(seed).normal(size=draws) * 1000.0 * hands.SIGMA_T, OFFSETS_MS[0], OFFSETS_MS[-1])
    near = np.abs(t[:, None] - OFFSETS_MS[None]).argmin(axis=1)
    out = {s: 0.0 for s in SPEEDS}
    for x in senses:
        base = setup(sense=x)
        for s in SPEEDS:
            C = strike_curve(base, s, mid)
            ok = ~np.isnan(C[:, 0])
            if not ok.any():
                continue
            y, z = np.interp(t, OFFSETS_MS[ok], C[ok, 0]), np.interp(t, OFFSETS_MS[ok], C[ok, 1])
            out[s] += float(np.mean(ok[near] & (np.abs(y) <= F.ZONE_HALF + BL.RADIUS) & (z >= F.ZONE_LO - BL.RADIUS) &
                                    (z <= F.ZONE_HI + BL.RADIUS))) / len(senses)
    return out


# ---------------------------------------------------------------------------------------------- fielding
def _fielding_match(seed: int):
    """A single match fielded by side A (the bottom half), placed for its pitch, its fielders standing."""
    import match as M
    from core.sport import MatchConfig
    import scripted
    m = M.Baseball(MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, first="A", level=1))
    m.platform_legs["A"] = scripted.runner_legs(3)  # A's fielders on the scripted team's legs (the runner)
    m.game.top = False                              # the bottom half: side A fields
    m.game.batter = m.game.next_batter()
    m.scripted.side = m.batting()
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


def catch_share(n: int = 24, start: int = 0) -> tuple[float, list]:
    """Throws at points of the standing glove's reach (forward 0.3-0.5 m, left -0.1-0.3 m, 0.6-1.3 m up) from 6-10 m
    in front at 8-12 m/s, the glove there first (on the ball's flight: ball.track), open towards the ball: the share
    caught."""
    import fielding
    import tactics
    geo, out = fielding.geometry(), []
    for j in range(n):
        m, i = _fielding_match(100 + start + j), R.FIELDERS[(start + j) % 3]
        p, f, left = _frame(m.W, i)
        g = np.random.default_rng(start + j)
        to = np.r_[p + g.uniform(0.3, 0.5) * f + g.uniform(-0.1, 0.3) * left, g.uniform(0.6, 1.3)]
        frm = np.r_[p + g.uniform(6.0, 10.0) * f, 1.3]
        sp, el, az = tactics.throw_to(geo, frm, to, g.uniform(8.0, 12.0))
        e, a = math.radians(el), math.radians(az)
        v = sp * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        path = BL.track(frm, v, x_end=-20.0)[:, 1:]                # the true flight: the glove where it passes
        to = path[int(np.argmin(np.linalg.norm(path - to, axis=1)))]
        ent = ("first", "short", "centre")[j % 3]
        face = [float(x) for x in -v / np.linalg.norm(v)]            # the opening towards the ball coming
        _run(m, 250, {1: lambda: _act(m, {"type": "glove", "entity": ent, "x": to[0], "y": to[1], "z": to[2],
                                          "face": face}),
                      50: lambda: m.W.put_ball(frm, v)})
        out.append({"ok": m.W.hands.holder == (i, "glove"), "speed": round(sp, 1), "z": round(float(to[2]), 2)})
    return sum(r["ok"] for r in out) / n, out


def scoop_share(n: int = 24, start: int = 0) -> tuple[float, list]:
    """Balls at rest by the glove side (forward 0.25-0.5 m, left 0.22-0.36 m of the pelvis), the fielder (on the
    scripted team's runner, standing at its station: the runner staggers its feet) squaring its stance (skills
    square: FALCON stands it) and crouching: the share scooped, and the falls."""
    import scripted
    out = []
    for j in range(n):
        m, i = _fielding_match(200 + start + j), R.FIELDERS[(start + j) % 3]
        ent = ("first", "short", "centre")[(start + j) % 3]
        sq = abs(m.W.team.staggered(i)) > scripted.STAGGER_M
        if sq:
            _act(m, {"type": "square", "entity": ent})
            _run(m, int(round(scripted.SQUARE_S / DT)), {})
        p, f, left = _frame(m.W, i)
        g = np.random.default_rng(1000 + start + j)
        at = p + g.uniform(0.25, 0.5) * f + g.uniform(0.22, 0.36) * left
        fell = []
        m.W.put_ball((*at, BL.RADIUS), (0.0, 0.0, 0.0))
        _act(m, {"type": "scoop", "entity": ent, "x": float(at[0]), "y": float(at[1])})
        for _ in range(320):
            fell += [e for e in m.step() if e["ev"] == "fall" and e["robot"] == i]
        out.append({"ok": m.W.hands.holder == (i, "glove") and not fell, "fallen": bool(fell), "squared": sq})
    return sum(r["ok"] for r in out) / n, out


def throw_share(n: int = 24, start: int = 0) -> tuple[float, list]:
    """A fielder 0.375-1 base length (3.75-10 m) from first base in fair territory (a direct throw's reach) with the
    ball in its glove, turned for the throw (tactics.throw_heading), throws to the coverer on the bag (first, its
    glove waiting on the throw's way at chest height, then meeting the throw on its way as the scripted team's does:
    scripted.meet) at the slowest speed rising at most scripted.THROW_EL: the share the coverer holds."""
    import fielding
    import scripted
    import tactics
    geo, out = fielding.geometry(), []
    for j in range(n):
        m = _fielding_match(300 + start + j)
        w = m.W
        bag, _ = tactics.first_base_spots(geo)
        bag = np.asarray(bag, float)
        g = np.random.default_rng(2000 + start + j)
        while True:                                  # that far from the bag, fair, inside the bases
            d, a = g.uniform(0.375, 1.0) * F.BASE, g.uniform(0.0, 2 * math.pi)
            frm = bag + d * np.array([math.cos(a), math.sin(a)])
            if frm[0] > abs(frm[1]) + 1.0 and math.hypot(*frm) < F.BASE * 1.6:
                break
        i, ent = (R.FIELDERS[1], "short") if j % 2 else (R.FIELDERS[2], "centre")
        to = bag - scripted.CATCH_OUT * (bag - frm) / np.linalg.norm(bag - frm)
        team = scripted.Team(m, "A", 2)
        speed = team.throw_speed(tuple(frm), tuple(to))
        face = tactics.throw_heading(geo, frm, to, speed)
        w.team.place(i, float(frm[0]), float(frm[1]), face)
        w.team.place(R.FIELDERS[0], bag[0], bag[1], math.atan2(frm[1] - bag[1], frm[0] - bag[0]))
        w.hands.give(i, "glove")
        _run(m, 120, {})
        for _ in range(300):                         # still first, as the scripted team throws (scripted.THROW_STILL:
            if math.hypot(*w.team.vel(i)) <= scripted.THROW_STILL[0] and \
                    abs(w.team.turn_rate(i)) <= scripted.THROW_STILL[1]:   # the set-up's arms on the move went over
                break                                                      # the power cap)
            m.step()
        frm = np.asarray(w.team.pos(i), float)
        thr = team.throw_for(tuple(frm), tuple(to), w.team.heading(i), speed)
        if thr is None:
            out.append({"ok": False, "why": "no calibrated throw", "dist": round(float(np.linalg.norm(bag - frm)), 1)})
            continue
        sp, el, az = thr
        glove = {"type": "glove", "entity": "first", "x": float(to[0]), "y": float(to[1]), "z": scripted.CATCH_Z,
                 "face": [float(x) for x in np.r_[frm - to, scripted.OPEN_UP * np.linalg.norm(frm - to)] /
                          np.linalg.norm(np.r_[frm - to, scripted.OPEN_UP * np.linalg.norm(frm - to)])]}
        _run(m, 2, {1: lambda: _act(m, glove)})
        _act(m, {"type": "throw", "entity": ent, "speed": sp, "elevation": el, "azimuth": az})
        for k in range(400):                         # the coverer's glove meets the throw on its way (scripted)
            if w.hands.holder is None and k % scripted.REPLAN == 0:
                _act(m, scripted.meet(geo, w, "first"))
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
    infield's fair +-35 deg) from just in front of the plate, the batter-runner off to first at once (the scripted
    batting side's running); the scripted team's fielding (level 2) from the stations: the chase, the scoop, the stand,
    the throw to the coverer on the bag. Whether the play (referee.Umpire, rules.py) puts the batter-runner out; when a
    fielder first held the ball, whether one threw it, which fell."""
    import rules
    import scripted
    m = _fielding_match(400 + j)
    team, w, g = scripted.Team(m, "A", 2), m.W, m.game
    rng = np.random.default_rng(3000 + j)
    sp, el, az = rng.uniform(5.0, 9.0), math.radians(rng.uniform(-8.0, -2.0)), math.radians(rng.uniform(-35.0, 35.0))
    batter, slot = g.batter, m.batter_slot()
    for i in (slot, R.PITCHER):                     # as after the pitch and the swing: on their walking legs
        w.team.command(i, {"type": "release", "group": "legs"})
    _run(m, GROUNDER_SETTLE, {})
    w.hands.reset()
    w.put_ball(GROUNDER_AT, sp * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]))
    u = m.ump                                       # the umpire: the pitch released and met by the bat
    u.released = u.crossed = m.k
    m.report(round(m.k * DT, 3), "pitch_released")
    u.reached, u.judged, u.batted, m.stage = True, True, True, "play"
    m.report(round(m.k * DT, 3), "pitch_result", "in_play")
    n_log, held, thrown, fell = len(g.log), None, False, set()
    for k in range(GROUNDER_STEPS):
        if any(d["kind"] == "out" and d["who"] == batter or d["kind"] == "base" for d in g.log[n_log:]) or \
                any(r["rid"] == batter and r["base"] >= 1 for r in g.runners()) or m.stage != "play":
            break
        team.act()
        ev = m.step()
        held = held if held is not None or w.hands.holder is None else round(k * DT, 1)
        thrown = thrown or any(e["ev"] == "release" and e["robot"] in R.DEFENCE for e in ev)
        fell |= {e["robot"] for e in ev if e["ev"] == "fall" and e["robot"] in R.DEFENCE}
    out = next((d for d in g.log[n_log:] if d["kind"] == "out" and d["who"] == batter), None)
    return {"ok": out is not None, "result": out["text"] if out else "safe", "speed": round(sp, 1),
            "spray": round(math.degrees(az)), "held_s": held, "thrown": thrown, "fell": sorted(fell),
            "s": round(k * DT, 1), "phase": g.phase if g.phase != rules.LIVE else "live"}


def fielding_shares(n: int = 24) -> dict:
    return {name: f(n)[0] for name, f in (("catch", catch_share), ("scoop", scoop_share), ("throw", throw_share),
                                          ("ground_out", ground_out_share))}


CATCHER_FOLLOW_S = (1.0, 4.0)                  # s after the catch: still held then (a catch and hold); not fallen
                                               # by then (the arm brought in, the catcher stood up, its legs walking)
CATCHER_STEPS = simplify.steps(8.0)            # control steps a pitch is followed at most from its send


def catcher_match(seed: int = 1):
    """A single match placed for its first pitch: the scripted team (level 1) fielding, the seat's side batting idle
    (its batter in the box never swings); its pitch's time (the next pitch's placing) left out, so the play goes on
    after the pitch's result."""
    import match as M
    from core.sport import MatchConfig
    m = M.Baseball(MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, first="A", level=1))
    m.reset = lambda: None
    return m


def catcher_pitch(base, speed: float, target, draw: int) -> dict:
    """One pitch at `speed` aimed at `target` (y, z at the zone's plane) in a copy of `base` (catcher_match) with the
    match's release scatter (D9: the pitching side's stream seeded by `draw`), the scripted catcher catching it
    (scripted.Team.catch: catching.py): where it crossed (a strike: field.in_zone), whether the catcher caught it,
    still held it CATCHER_FOLLOW_S[0] after, fell by CATCHER_FOLLOW_S[1], its power (peak, 1 s mean), and whether its
    body (hulls and glove) touched the bat of the platform's swing at the pitch (catching.swing_for its crossing) timed
    to that crossing before it."""
    import copy
    import catching
    import skills
    m = copy.deepcopy(base, {id(mod): mod for mod in list(sys.modules.values()) if mod is not None})
    W, side = m.W, m.scripted.side
    m.scatter[side] = np.random.default_rng(draw)
    m.step()                                       # the scripted team's unit begun: its own pitch left out
    m.scripted.done.add("pitch")
    team = W.team
    el, az, c, _ = throwing.aim_pitch(speed, target, team.pos(R.PITCHER), team.heading(R.PITCHER),
                                      T=throwing.hand(team.arbs[R.PITCHER].sense is not None))
    low, _ = skills.lower(m, side, {"type": "pitch", "speed": c["speed"], "elevation": el, "azimuth": math.degrees(az)})
    m.do(side, low)
    hull, bodies = catching.world_hull(W), []
    out = {"speed": speed, "target": [round(float(x), 3) for x in target], "draw": draw, "caught": False, "held": False,
           "fell": False, "hit_bat": False, "strike": False, "cross": None}
    prev, cross, caught, power = W.ball_pos(), None, None, (0.0, 0.0)
    for k in range(CATCHER_STEPS):
        m.step()
        p = W.ball_pos()
        if m.ump.released is not None and cross is None:
            if p[0] <= F.ZONE_X < prev[0]:
                f = (prev[0] - F.ZONE_X) / (prev[0] - p[0])
                cross = (k - 1 + f, prev[1] + f * (p[1] - prev[1]), prev[2] + f * (p[2] - prev[2]))
            else:
                bodies.append((k, hull.points(W.data)))
        prev = p
        out["fell"] = out["fell"] or W.fallen(R.CATCHER) or W.down(R.CATCHER)
        power = (max(power[0], float(W.power[R.CATCHER])), max(power[1], float(W.power_1s()[R.CATCHER])))
        if caught is None and any(e["ev"] == "catch" and e["robot"] == R.CATCHER for e in W.events):
            caught = k
        if caught is not None and k - caught == round(CATCHER_FOLLOW_S[0] / DT):
            out["held"] = W.hands.holder == (R.CATCHER, "glove") and not out["fell"]
        if caught is not None and k - caught >= round(CATCHER_FOLLOW_S[1] / DT) or \
                caught is None and cross is not None and (p[0] < F.CATCHER[0] - 0.6 or p[2] < BL.RADIUS + 0.003):
            break
    if cross is not None:
        sid = catching.swing_for(cross[1], cross[2])
        out.update(strike=bool(F.in_zone(cross[1], cross[2], BL.RADIUS)), cross=[round(float(x), 3) for x in cross[1:]],
                   hit_bat=any(catching.bat_gap(sid, (kb - cross[0]) * DT, B) <= catching.TOUCH_M for kb, B in bodies))
    out["caught"] = caught is not None
    out["power_w"] = [round(x, 1) for x in power]          # the catcher's peak and largest 1 s mean (W.meter_power)
    return out


def catcher_trials(n: int) -> list:
    """(speed, target, draw) of n pitches at each of the zone's 9 points (corners, edges' middles, middle) at every
    speed of SPEEDS."""
    mid = 0.5 * (F.ZONE_LO + F.ZONE_HI)
    spots = [(y, z) for z in (F.ZONE_LO, mid, F.ZONE_HI) for y in (-F.ZONE_HALF, 0.0, F.ZONE_HALF)]
    return [(s, spot, 1000 * k + j) for k, s in enumerate(SPEEDS) for spot in spots for j in range(n)]


def catcher_rates(results: list) -> dict:
    """Per speed, of the strikes: their number, the share held CATCHER_FOLLOW_S[0] after the catch without a fall,
    the share whose catcher fell, the share touching the swing's bat."""
    out = {}
    for s in SPEEDS:
        k = [r for r in results if r["speed"] == s and r["strike"]]
        out[s] = {"strikes": len(k), **{f: round(float(np.mean([r[f] for r in k])), 3) if k else None
                                        for f in ("held", "fell", "hit_bat")}}
    return out


def catcher_share(n: int = 10) -> tuple[dict, list]:
    """The scripted catcher against the platform's pitches with the match's scatter (catcher_trials, catcher_pitch):
    per speed the share of strikes held (catcher_rates)."""
    base = catcher_match()
    res = [catcher_pitch(base, s, spot, draw) for s, spot, draw in catcher_trials(n)]
    return catcher_rates(res), res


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
    if what == "catcher":                       # catcher N [PART PARTS OUT.json]: an array's part, its trials
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        if len(sys.argv) > 5:
            import json
            part, parts, base = int(sys.argv[3]), int(sys.argv[4]), catcher_match()
            res = [catcher_pitch(base, s, spot, draw) for k, (s, spot, draw) in enumerate(catcher_trials(n))
                   if k % parts == part]
            with open(sys.argv[5], "w") as f:
                json.dump(res, f)
            sys.exit()
        rates, res = catcher_share(n)
        print("catcher (strikes)", rates)
        sys.exit()
    one = {"exact": "exact", "platform": None}
    senses = SENSES if len(sys.argv) <= 2 or what not in ("pitches", "scatter") else \
        (one[sys.argv[2]] if sys.argv[2] in one else int(sys.argv[2]),)
    if what == "scatter":
        rates = strike_rates(senses=senses)
        print("strike rates", {s: round(r, 3) for s, r in rates.items()}, "overall", round(float(np.mean(list(
            rates.values()))), 3))
        sys.exit()
    share, res = pitch_share(senses) if what == "pitches" else \
        swing_share(int(sys.argv[2]) if len(sys.argv) > 2 else 24)
    print(what, "share", share, by_band(res) if what == "pitches" else "")
    for r in res:
        print({k: v for k, v in r.items() if k != "cell"})
