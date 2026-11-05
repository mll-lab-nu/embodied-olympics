"""billiards_g1 practice player: the shot choice, with its own look-ahead (pp_sim: pooltool from the balls where its
eyes put them). Every candidate is played out at NOISE draws (its aim and speed errors) and valued:

    a called pot    its pot rate x (1 + POS_W x the next pot's chance from where the cue ball stops: position play),
                    + WIN_V x its rate of winning on the 8, - LOSE_C x losing (the 8 down illegally), - FOUL_C x a foul,
                    - MISS_C x its miss rate x the opponent's chance on the table a miss leaves
    a safety        SAFE_W x (1 - the opponent's chance left) x its legal rate, - the same costs

A chance is the next shot played out too (chance(): its best few pots at the aim errors), so it looks two shots
ahead: its own and the next one (its own after a pot, the opponent's after a miss or a safety).

Pots: each legal ball into each pocket by the ghost ball, its pot window searched on the table (aim offsets), three
speeds. Safeties: each legal ball hit full or thinner either side, two speeds; with neither, kicks (every direction
played out, the legal ones). Ball in hand: the cue ball placed behind
the ghost ball of each pot (straight and slightly cut) and on a coarse grid. Only shots the robot can stand for
(pp_stroke.reachable). rank() -> the candidates, best first.
"""
from __future__ import annotations

import math
import time

import numpy as np

import pp_eyes as E
import pp_sim as S
import pp_stroke as K

W, L, R = E.W, E.L, E.R
# where a pocketed ball goes: a point a little inside each pocket's mouth
POCKETS = {"lb": (0.014, 0.014), "lc": (-0.012, L / 2), "lt": (0.014, L - 0.014),
           "rb": (W - 0.014, 0.014), "rc": (W + 0.012, L / 2), "rt": (W - 0.014, L - 0.014)}
POCKET_CLEAR = 0.065 + R                            # m: a placed cue ball this far from a pocket's centre at least
HEAD_STRING_Y = L / 4
MAX_CUT = 75.0                                      # deg
V_MIN, V_MAX = 0.6, 1.25                            # m/s: the rest's cap is 1.3 (/spec bridges.speed_cap_m_s)
SOLIDS, STRIPES = [str(i) for i in range(1, 8)], [str(i) for i in range(9, 16)]

AIM_ERR, SPEED_ERR = 0.25, 0.04                     # deg, relative: its errors (eyes and rehearsed stroke)
NOISE = ((0.0, 1.0), (AIM_ERR, 1.0), (-AIM_ERR, 1.0), (0.0, 1.0 + SPEED_ERR), (0.0, 1.0 - SPEED_ERR))
WINDOW = tuple(np.round(np.arange(-1.0, 1.001, 0.25), 3))   # deg: aim offsets of the pot window search
SPEEDS = (0.7, 0.95, 1.2)
SAFE_SPEEDS = (0.75, 1.1)
SAFE_FRACS = (-0.75, -0.4, 0.0, 0.4, 0.75)          # of the half-angle that still hits the ball
POTS_MAX, SAFE_MAX = 10, 6
KICK_STEP, KICK_SPEED = 2.0, 1.2                    # deg, m/s: the kick search
POS_W, SAFE_W, WIN_V, LOSE_C, FOUL_C, MISS_C = 0.8, 0.5, 3.0, 10.0, 1.0, 0.6
SWEEP_C = 1.0                                       # a shot with a ball where the cue or the rest sweeps: tried later
NEXT_SHOTS = 3                                      # the next shot's look-ahead: its best geometric pots played out
NEXT_NOISE = ((0.0, 1.0), (AIM_ERR, 1.0), (-AIM_ERR, 1.0))
EASE_REF = 0.5                                      # a geometric shot score worth ease 1


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _clear(a, b, balls, skip, width=2 * R):
    """No ball of balls (but skip) within width of the segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = float(d @ d)
    for k, p in balls.items():
        if k in skip:
            continue
        t = 0.0 if n < 1e-12 else min(1.0, max(0.0, float((np.asarray(p) - a) @ d) / n))
        if np.linalg.norm(a + t * d - p) < width:
            return False
    return True


def _behind_clear(cue, u, balls):
    """The cue and the rest behind the cue ball clear of the other balls (the cue's line back 0.65 m, the rest's head
    0.2-0.5 m back and 0.12 m to each side)."""
    lat = np.array([-u[1], u[0]])
    for k, p in balls.items():
        if k == "cue":
            continue
        r = np.asarray(p) - cue
        x, y = float(r @ u), float(r @ lat)
        if -0.65 < x < 0.0 and abs(y) < 2 * R + 0.012:
            return False
        if -0.5 < x < -0.2 and abs(y) < 0.12 + R:
            return False
    return True


def _line_clear(cue, u, balls):
    """The cue's shaft behind the cue ball clear of the other balls (their centres more than R + CUE_SHAFT off its
    line, 0.8 m back): the line itself, whatever the stance."""
    lat = np.array([-u[1], u[0]])
    for k, p in balls.items():
        if k == "cue":
            continue
        r = np.asarray(p) - cue
        if -0.8 < float(r @ u) < 0.0 and abs(float(r @ lat)) < R + CUE_SHAFT:
            return False
    return True


def _sweep_clear(cue, u, balls):
    """Where the cue swings in (to its right) and the rest lies (to its left) on the way in clear of the other balls:
    the zone where its rehearsals touched balls (screen runs, 11-02: the cue up to 0.24 m right, the rest up to 0.16 m
    left, 0.09-0.61 m back). A shot with a ball there is tried after the others (SWEEP_C)."""
    lat = np.array([-u[1], u[0]])
    for k, p in balls.items():
        if k == "cue":
            continue
        r = np.asarray(p) - cue
        x, y = float(r @ u), float(r @ lat)
        if -0.62 < x < -0.08 and -0.25 < y < 0.17:
            return False
    return True


def _swept(cue, aim, pos):
    """SWEEP_C if a ball lies where the cue or the rest sweeps on the way in, else 0."""
    u = np.array([math.cos(math.radians(aim)), math.sin(math.radians(aim))])
    return 0.0 if _sweep_clear(np.asarray(cue, float), u, pos) else SWEEP_C


def group(name, left):
    """The balls a group name (/state your_group, opponent_group) may hit first, of those left on the table."""
    g = str(name or "open")
    if "on the 8" in g:
        return ["8"]
    pool = SOLIDS if g.startswith("solids") else STRIPES if g.startswith("stripes") else SOLIDS + STRIPES
    out = [b for b in pool if b in left]
    if "may shoot the 8" in g:
        out.append("8")
    return out or ["8"]


def targets(state) -> list[str]:
    """The balls the player may call: the 8 when it is on it, else its group's (any but the 8 on an open table)."""
    if state.get("on_the_8"):
        return ["8"]
    return group(state.get("your_group"), [str(b) for b in state.get("balls_on_table") or []])


def shots(cue, balls, legal):
    """Called shots by the ghost ball, best first: [(score, ball, pocket, aim_deg, speed)]."""
    out = []
    for b in legal:
        if b not in balls:
            continue
        t = np.asarray(balls[b], float)
        for pk, a in POCKETS.items():
            to_pocket = np.asarray(a) - t
            ghost = t - 2 * R * _unit(to_pocket)
            to_ghost = ghost - cue
            d1, d2 = float(np.linalg.norm(to_ghost)), float(np.linalg.norm(to_pocket))
            if d1 < 0.02:
                continue
            u = to_ghost / d1
            cut = math.degrees(math.acos(max(-1.0, min(1.0, float(u @ _unit(to_pocket))))))
            if cut > MAX_CUT:
                continue
            if not (_clear(cue, ghost, balls, {"cue", b}) and _clear(t, a, balls, {"cue", b})
                    and _behind_clear(cue, u, balls)):
                continue
            score = math.cos(math.radians(cut)) ** 2 / (1.0 + d1 + 1.5 * d2)
            v = float(np.clip(0.45 + 0.45 * (d1 + d2 / max(0.3, math.cos(math.radians(cut)))), V_MIN, V_MAX))
            out.append((score, b, pk, math.degrees(math.atan2(u[1], u[0])) % 360.0, v))
    return sorted(out, reverse=True)


def placements(balls, kitchen):
    """Where to put the cue ball in hand: a grid of the legal places (above the head string in the kitchen)."""
    return [p for x in np.arange(0.10, W - 0.05, 0.08)
            for y in np.arange(0.10, (HEAD_STRING_Y - 0.02) if kitchen else L - 0.05, 0.08)
            for p in [np.array([x, y])] if spot_ok(p, balls, kitchen)]


def spot_ok(p, balls, kitchen):
    """A legal, clear place for the cue ball in hand."""
    if not (R + 0.01 < p[0] < W - R - 0.01 and R + 0.01 < p[1] < L - R - 0.01):
        return False
    if kitchen and p[1] > HEAD_STRING_Y - 0.02:
        return False
    if any(np.linalg.norm(p - np.asarray(q)) < 2 * R + 0.01 for k, q in balls.items() if k != "cue"):
        return False
    return all(math.hypot(p[0] - (0.0 if k[0] == "l" else W), p[1] - {"b": 0.0, "c": L / 2, "t": L}[k[1]]) >=
               POCKET_CLEAR for k in POCKETS)


def pot_spots(balls, legal, kitchen):
    """Ball in hand: the cue ball behind the ghost ball of each pot, straight and cut 15 degrees either way:
    [(place, [the ball it is for])]."""
    out = []
    for b in legal:
        if b not in balls:
            continue
        t = np.asarray(balls[b], float)
        for a in POCKETS.values():
            n = _unit(np.asarray(a) - t)
            ghost = t - 2 * R * n
            for turn in (0.0, 15.0, -15.0):
                c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
                back = np.array([c * n[0] - s * n[1], s * n[0] + c * n[1]])
                for d in (0.15, 0.3):
                    p = ghost - d * back
                    if spot_ok(p, balls, kitchen):
                        out.append((p, [b]))
    return out


def tilt_of(cue, aim):
    """The cue's elevation (deg) and the tip's height on the ball (radii) of the shot's stroke (its bridge's
    geometry, pp_stroke)."""
    return K.cue_tilt(cue, aim)


def ease(cue, balls, legal):
    """How easy the best pot from cue is (0-1, by its geometric score), of those the robot can stand for."""
    for sc, b, pk, aim, v in shots(cue, balls, legal)[:6]:
        if K.reachable(cue, aim):
            return min(1.0, sc / EASE_REF)
    return 0.0


def chance(rest, legal, reach=True):
    """The next shot's chance from a table (rest: the balls where they stopped, the cue ball in it): of its
    NEXT_SHOTS best geometric pots (reach: only those the robot can stand for), the best pot rate played out at the
    aim errors (the 8 legally down counts as a pot)."""
    if "cue" not in rest:
        return 1.0                                   # a scratch: ball in hand for the next player
    cue = np.asarray(rest["cue"], float)
    pos = {k: p for k, p in rest.items() if k != "cue"}
    on_8 = legal == ["8"]
    best, n = 0.0, 0
    for sc, b, pk, aim, v in shots(cue, rest, legal):
        if n >= NEXT_SHOTS:
            break
        if reach and not K.reachable(cue, aim):
            continue
        n += 1
        r = _rates(outcomes(pos, cue, aim, v, legal, (b, pk), on_8, noise=NEXT_NOISE))
        best = max(best, r["pot"] + r["win"])
    return best


def outcomes(pos, cue, aim, v, legal, call, on_8, noise=NOISE, theta=None, a=0.0, b=0.0):
    """[(judgement, outcome)] of the shot at the noise draws (aim offset deg, speed factor)."""
    p = dict(pos)
    p["cue"] = (float(cue[0]), float(cue[1]))
    th, b = tilt_of(cue, aim) if theta is None else (theta, b)
    out = []
    for da, sv in noise:
        o = S.play(p, aim + da, v * sv, th, a, b)
        out.append((S.judge(o, legal, call, on_8), o))
    return out


def _rates(res):
    n = len(res)
    k = [j for j, _ in res]
    return {x: k.count(x) / n for x in ("pot", "win", "lose", "foul", "miss")}


class Cand:
    def __init__(self, cue, call, aim, v, value, rates):
        self.cue, self.call, self.aim, self.v, self.value, self.rates = cue, call, aim, v, value, rates

    def __repr__(self):
        return f"{self.call}@{self.aim:.2f}/{self.v:.2f}={self.value:.2f}"


def rank(state, balls):
    """The candidates of this turn, best first (ball in hand: their cue ball placed)."""
    legal = targets(state)
    on_8 = legal == ["8"]
    bih = state.get("ball_in_hand")
    kitchen = bool(bih) and not str(bih).startswith("anywhere")
    pos = {k: tuple(p) for k, p in balls.items() if k != "cue"}
    if bih:
        hit = [b for b in legal if not kitchen or (b in pos and pos[b][1] > HEAD_STRING_Y)]   # out of the kitchen
        starts = pot_spots(pos, hit, kitchen)
        grid = placements(pos, kitchen)
        safe_starts = grid[::max(1, len(grid) // 8)]
    else:
        hit = legal
        safe_starts = [np.asarray(balls["cue"], float)] if "cue" in balls else []
        starts = [(c, hit) for c in safe_starts]
    cands = _pots(pos, starts, legal, on_8, state) + _safeties(pos, safe_starts, hit, legal, on_8, state)
    if not any(c.value > 0 for c in cands):          # no pot, no safety on a clear line: kicks too
        cands += _kicks(pos, safe_starts[:2], legal, on_8, state)
    return sorted(cands, key=lambda c: -c.value)


def _next_legal(state, call, rest, legal):
    """The balls it may hit first after potting call (an open table takes the called ball's group)."""
    left = [k for k in rest if k != "cue"]
    if legal == ["8"]:
        return ["8"]
    g = str(state.get("your_group") or "open")
    if g.startswith("open"):
        g = "solids" if call[0] in SOLIDS else "stripes"
    return group(g, left)


def _opp_legal(state, rest):
    """The balls the opponent may hit first on that table."""
    return group(state.get("opponent_group"), [k for k in rest if k != "cue"])


def _pots(pos, starts, legal, on_8, state):
    geo = []
    for cue, balls_for in starts:
        here = dict(pos, cue=tuple(cue))
        geo += [(sc, cue, b, pk, aim, v) for sc, b, pk, aim, v in shots(cue, here, balls_for)]
    geo.sort(key=lambda g: -g[0])
    out, seen, searched = [], set(), 0
    for sc, cue, b, pk, aim, v0 in geo:
        if len(seen) >= POTS_MAX or searched >= 2 * POTS_MAX:
            break
        if not K.reachable(cue, aim):
            continue
        searched += 1
        call = (b, pk)
        res = outcomes(pos, cue, aim, v0, legal, call, on_8, noise=[(d, 1.0) for d in WINDOW])
        ok = [d for (d, _), (j, _) in zip([(d, 1.0) for d in WINDOW], res) if j in ("pot", "win")]
        if not ok:
            continue
        seen.add((b, pk, tuple(np.round(cue, 3))))
        run, best = [ok[0]], [ok[0]]                 # the longest run of pots: its centre
        for d in ok[1:]:
            run = run + [d] if abs(d - run[-1] - 0.25) < 1e-6 else [d]
            best = run if len(run) > len(best) else best
        aim_c = aim + float(np.mean(best))
        top = None
        for v in sorted({*SPEEDS, round(v0, 2)}):
            res = outcomes(pos, cue, aim_c, v, legal, call, on_8)
            r = _rates(res)
            nxt = opp = 0.0
            pot = next((o for j, o in res if j == "pot" and o is not None), None)
            if pot is not None:                      # position: the next pot's chance from where the cue ball stops
                nxt = chance(pot["rest"], _next_legal(state, call, pot["rest"], legal))
            miss = next((o for j, o in res if j == "miss" and o is not None), None)
            if miss is not None:                     # a miss: what it leaves the opponent
                opp = chance(miss["rest"], _opp_legal(state, miss["rest"]), reach=False)
            value = r["pot"] * (1.0 + POS_W * nxt) + WIN_V * r["win"] - LOSE_C * r["lose"] - FOUL_C * r["foul"] \
                - MISS_C * r["miss"] * opp
            if top is None or value > top.value:
                top = Cand(cue, f"{b}:{pk}", aim_c, v, value, r)
        top.value -= _swept(cue, aim_c, pos)
        out.append(top)
    return out


def _safeties(pos, starts, hit, legal, on_8, state):
    nominal = []
    for cue in starts:
        here = dict(pos, cue=tuple(cue))
        for b in hit:
            if b not in pos:
                continue
            c = np.asarray(pos[b]) - cue
            d = float(np.linalg.norm(c))
            if d < 2 * R + 0.01:
                continue
            half = math.asin(min(1.0, 2 * R / d))
            for frac in SAFE_FRACS:
                ang = math.atan2(c[1], c[0]) + frac * half
                u = np.array([math.cos(ang), math.sin(ang)])
                along = float(c @ u)
                off = math.sqrt(max(0.0, d * d - along * along))
                ghost = cue + (along - math.sqrt(max(0.0, 4 * R * R - off * off))) * u
                aim = math.degrees(ang) % 360.0
                if not (_clear(cue, ghost, here, {"cue", b}) and _behind_clear(cue, u, here)
                        and K.reachable(cue, aim)):
                    continue
                for v in SAFE_SPEEDS:
                    (j, o), = outcomes(pos, cue, aim, v, legal, None, on_8, noise=[(0.0, 1.0)])
                    if j in ("foul", "lose") or o is None or "cue" not in o["rest"]:
                        continue
                    rest = o["rest"]
                    nominal.append((SAFE_W * (1.0 - ease(np.asarray(rest["cue"]), rest, _opp_legal(state, rest))),
                                    cue, aim, v))
    nominal.sort(key=lambda n: -n[0])
    best = {}                                        # one speed a line (the stroke fails or not by its line)
    for n in nominal:
        best.setdefault((round(float(n[1][0]), 3), round(float(n[1][1]), 3), round(n[2], 2)), n)
    out = []
    for val, cue, aim, v in list(best.values())[:SAFE_MAX]:
        res = outcomes(pos, cue, aim, v, legal, None, on_8)
        r = _rates(res)
        o = res[0][1]
        opp = chance(o["rest"], _opp_legal(state, o["rest"]), reach=False) if o is not None else 1.0
        legal_rate = 1.0 - r["foul"] - r["lose"]
        out.append(Cand(cue, "safety", aim, v, SAFE_W * (1.0 - opp) * legal_rate - LOSE_C * r["lose"]
                        - FOUL_C * r["foul"] - _swept(cue, aim, pos), r))
    return out


def _kicks(pos, starts, legal, on_8, state):
    """Every KICK_STEP degrees the robot can stand for, played out: those that hit a legal ball first and are legal."""
    out = []
    for cue in starts:
        for aim in np.arange(0.0, 360.0, KICK_STEP):
            u = np.array([math.cos(math.radians(aim)), math.sin(math.radians(aim))])
            if not (_behind_clear(cue, u, dict(pos, cue=tuple(cue))) and K.reachable(cue, aim)):
                continue
            (j, o), = outcomes(pos, cue, aim, KICK_SPEED, legal, None, on_8, noise=[(0.0, 1.0)])
            if j in ("foul", "lose") or o is None or "cue" not in o["rest"]:
                continue
            rest = o["rest"]
            out.append((SAFE_W * (1.0 - ease(np.asarray(rest["cue"]), rest, _opp_legal(state, rest))), cue,
                        float(aim)))
    out.sort(key=lambda n: -n[0])
    cands = []
    for val, cue, aim in out[:SAFE_MAX]:
        r = _rates(outcomes(pos, cue, aim, KICK_SPEED, legal, None, on_8, noise=NOISE[1:]))
        cands.append(Cand(cue, "safety", aim, KICK_SPEED, val * (1.0 - r["foul"] - r["lose"]) - LOSE_C * r["lose"]
                          - FOUL_C * r["foul"] - _swept(cue, aim, pos), r))
    return cands


RESCUE_FRACS = tuple(np.round(np.linspace(-0.9, 0.9, 13), 3))   # of the half-angle that still hits the ball
RESCUE_SPEEDS = (0.8, 1.15)
RESCUE_KICK_SPEEDS = (0.9, 1.25)
RESCUE_MAX = 12
CUE_SHAFT = 0.010                                   # m: the cue shaft's radius and a margin (the rescue's line test)
RESCUE_DIRS = 4                                     # directions of legal direct lines below which kicks are tried too
RESCUE_APART = 3.0                                  # deg: the rescue's lines from one place at least this far apart


def rescue(state, balls, starts, deadline=None):
    """Any legal hit, when the ranked candidates give nothing to send: each legal ball hit at RESCUE_FRACS of its
    half-angle, and with legal ones in fewer than RESCUE_DIRS directions every degree around at two speeds too
    (kicks), the lines the robot can stand for with the shaft's line clear (_line_clear; the rest's place and the
    way in: the rehearsal decides), played out at the aim and speed errors; those legal in every draw, the least chance left to the opponent first (a held stroke
    is a foul: ball in hand for the opponent), the best of each RESCUE_APART of direction. It stops looking at the
    deadline (time.monotonic()) and ranks what it found."""
    legal = targets(state)
    on_8 = legal == ["8"]
    pos = {k: tuple(p) for k, p in balls.items() if k != "cue"}
    nominal = []
    for cue in starts:
        cue = np.asarray(cue, float)
        lines = []
        for b in legal:
            if b not in pos:
                continue
            c = np.asarray(pos[b]) - cue
            d = float(np.linalg.norm(c))
            if d < 2 * R + 0.005:
                continue
            half = math.asin(min(1.0, 2 * R / d))
            lines += [(math.degrees(math.atan2(c[1], c[0]) + f * half) % 360.0, v) for f in RESCUE_FRACS
                      for v in RESCUE_SPEEDS]
        n0 = len(nominal)
        for kick in (False, True):                  # few legal direct lines (unreachable or blocked): kicks too
            if kick:
                if len({round(n[2] / RESCUE_APART) for n in nominal[n0:]}) >= RESCUE_DIRS:
                    break
                lines = [(float(aim), v) for aim in np.arange(0.0, 360.0, 1.0) for v in RESCUE_KICK_SPEEDS]
            for aim, v in lines:
                if deadline is not None and time.monotonic() > deadline:
                    break
                u = np.array([math.cos(math.radians(aim)), math.sin(math.radians(aim))])
                if not (_line_clear(cue, u, pos) and K.reachable(cue, aim)):
                    continue
                (j, o), = outcomes(pos, cue, aim, v, legal, None, on_8, noise=[(0.0, 1.0)])
                if j in ("foul", "lose") or o is None or "cue" not in o["rest"]:
                    continue
                rest = o["rest"]
                nominal.append((1.0 - ease(np.asarray(rest["cue"]), rest, _opp_legal(state, rest)), cue, aim, v))
    nominal.sort(key=lambda n: -n[0])
    picked = []                                     # the best of each direction (a stroke that cannot be built or
    for n in nominal:                               # touches a ball fails for its neighbours too)
        if not any(n[1] is p[1] and abs((n[2] - p[2] + 180.0) % 360.0 - 180.0) < RESCUE_APART for p in picked):
            picked.append(n)
    out = []
    for val, cue, aim, v in picked[:3 * RESCUE_MAX]:
        r = _rates(outcomes(pos, cue, aim, v, legal, None, on_8))
        legal_rate = 1.0 - r["foul"] - r["lose"]
        out.append(Cand(cue, "safety", aim, v, SAFE_W * val * legal_rate - LOSE_C * r["lose"] - FOUL_C * r["foul"]
                        - _swept(cue, aim, pos), r))
    return sorted(out, key=lambda c: -c.value)[:RESCUE_MAX]


SPIN_MAX = 0.5                                      # the tip's offset (radii) the table clips to (/spec rules: miscue)
EXACT_NOISE = ((0.0, 1.0), (0.03, 1.0), (-0.03, 1.0))   # deg: about the exact play-out (the sent rows' rounding)


def at_contact(out, scatter):
    """The rehearsed stroke's cue state at contact as the table will play it: the measured one plus its own scatter
    (truth.scatter, mode strong) -> (phi, V0, theta, a, b)."""
    a, b = out.get("a", 0.0) + scatter["a"], out.get("b", 0.0) + scatter["b"]
    r = math.hypot(a, b)
    if r > SPIN_MAX:
        a, b = a * SPIN_MAX / r, b * SPIN_MAX / r
    return (out["phi"] + scatter["phi_deg"], out["V0"] * (1.0 + scatter["speed_rel"]), out.get("theta", 0.0), a, b)


def exact(c, out, pos, state, scatter):
    """The rehearsed stroke played out as the table will play it (at_contact; three draws a hair apart): (ok, value).
    ok: a pot in 2 of 3 (a safety: legal in all 3); value: a pot 1 + POS_W x the next pot's chance from where the
    cue ball stops (+ WIN_V on the 8), a safety SAFE_W x (1 - the opponent's chance it leaves)."""
    legal = targets(state)
    call = None if c.call == "safety" else tuple(c.call.split(":"))
    phi, v, th, a, b = at_contact(out, scatter)
    res = outcomes(pos, c.cue, phi, v, legal, call, legal == ["8"], noise=EXACT_NOISE, theta=th, a=a, b=b)
    js = [j for j, _ in res]
    o = res[0][1]
    if call is None:
        if any(j in ("foul", "lose") for j in js) or o is None:
            return False, 0.0
        return True, SAFE_W * (1.0 - chance(o["rest"], _opp_legal(state, o["rest"]), reach=False))
    if sum(j in ("pot", "win") for j in js) < 2 or js[0] not in ("pot", "win"):
        return False, 0.0
    if js[0] == "win":
        return True, 1.0 + WIN_V
    return True, 1.0 + POS_W * chance(o["rest"], _next_legal(state, call, o["rest"], legal))


def exact_legal(c, out, pos, state, scatter):
    """The rehearsed stroke played out as the table will play it (exact's draws): legal in each (no foul, the 8 not
    lost), whatever it pots: a stroke to send rather than a held one (a foul)."""
    legal = targets(state)
    call = None if c.call in (None, "safety") else tuple(c.call.split(":"))
    phi, v, th, a, b = at_contact(out, scatter)
    res = outcomes(pos, c.cue, phi, v, legal, call, legal == ["8"], noise=EXACT_NOISE, theta=th, a=a, b=b)
    return res[0][1] is not None and all(j not in ("foul", "lose") for j, _ in res)


def break_legal(out, pos, scatter):
    """The break's rehearsed stroke played out on this rack as the table will play it: a ball potted (not the cue
    ball) or at least 4 object balls at a cushion -> (legal, a ball potted)."""
    phi, v, th, a, b = at_contact(out, scatter)
    o = S.play(dict(pos), phi, v, th, a, b)
    if o is None or "cue" in o["potted"]:
        return False, False
    potted = [k for k in o["potted"] if k != "cue"]
    return bool(potted) or len(o["cushioned"]) >= 4, bool(potted) and "8" not in potted


def confirm(c, out, pos, state, legal_only=False):
    """The rehearsed stroke's measured cue state (pp_stroke.plan_shot's report) played out: does it still do what the
    candidate was chosen for (a pot: 2 of 3 draws pot; a safety, or legal_only: all legal)?"""
    legal = targets(state)
    call = None if c.call == "safety" else tuple(c.call.split(":"))
    res = outcomes(pos, c.cue, out["phi"], out["V0"], legal, call, legal == ["8"],
                   noise=((0.0, 1.0), (0.12, 1.0), (-0.12, 1.0)), theta=out.get("theta", 0.0),
                   a=out.get("a", 0.0), b=out.get("b", 0.0))
    js = [j for j, _ in res]
    if call is None or legal_only:
        return all(j not in ("foul", "lose") for j in js)
    return sum(j in ("pot", "win") for j in js) >= 2
