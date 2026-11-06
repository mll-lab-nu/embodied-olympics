"""billiards_g1's scripted opponent (the `eightball` format's player 1): its levels (LEVELS: levels 1-3 the peers, 4 the
BOSS), its shot planner (pots, position, safeties, kick safeties, the call of the 8), the BOSS's trial strokes and its
reading of the player's aim error. Private (sport.toml [package] private_official): the official world and the
scripted opponent's platform seat import it (eightball.Match, plugin.py), never the practice sandbox or a seat. Split
out of eightball.py (billiards_g1-11), unchanged: the same decisions and draws; eightball's names are read through
the module (E8.*) so that the hooks plugin.py sets there (REACH, PERCEIVE, V_RANGE) and the table (simulate) are the
ones in use."""
from __future__ import annotations

import copy
import math

import numpy as np

import eightball as E8

REFUSED: list = []   # billiards_g1-3: (cue_xy, phi_deg) of the strokes the platform refused at this opponent shot
REFUSED_NEAR = (0.01, 3.0)   # m, deg: a refused stroke rules out the strokes this near it (Match.decide)
REDECIDE = 3                 # a level 1-3 opponent's re-decisions after refused strokes, then it plays the last one


def reachable(cue, phi: float, balls: dict) -> bool:
    if any(math.dist(cue, c) < REFUSED_NEAR[0] and abs((phi - a + 180.0) % 360.0 - 180.0) < REFUSED_NEAR[1]
           for c, a in REFUSED):
        return False
    return E8.REACH is None or bool(E8.REACH((float(cue[0]), float(cue[1])), float(phi) % 360.0, balls))


LEVELS = {   # the scripted opponent (single player); who breaks is the seed's coin toss (plugin.breaker), not the level.
    # billiards-3: every level plays plan_decision (safeties, ball in hand, defence of the 8); level 1 plays no
    # position (it takes the plain stroke of its best pot, never minding where the cue ball stops), levels 2 and 3 do;
    # level 3 aims more precisely and searches its safeties more widely (WIDE). billiards-2's levels 1 and 2 ("easiest"
    # / "safe": the easiest direct pot, a firm hit when there is none) lost most racks to the greedy player and are no
    # longer levels (the code paths stay, unused). A larger aiming error lets the greedy player win (about 0.3 degrees).
    # After the step-5 fixes (every stroke judged by the rules and its own scatter) level 1 at 0.2 degrees lost about
    # half its racks to the greedy player reading the true positions (52 %, 200 racks); at 0.15 degrees 38.5 %.
    # billiards_g1 (calibration 10-22, ~40 racks a level against the reference player): the robot's own error weighs on
    # both sides and flattens billiards' levels (round 1: the reference won 38-42 % at level 1 (0.15 degrees); round 2
    # at 0.35 degrees 50-54 %), so the levels are spread: level 1 aims coarsely and plays no safety planning (a firm hit
    # on its nearest ball when it has no pot), level 2 plays position, level 3 aims finely and searches widely.
    1: {"aim_sigma_deg": 0.6, "speed_err": 0.05, "select": "plan", "search": "base", "position": False,
        "safety": "simple"},
    2: {"aim_sigma_deg": 0.35, "speed_err": 0.03, "select": "plan", "search": "base"},
    3: {"aim_sigma_deg": 0.15, "speed_err": 0.03, "select": "plan", "search": "wide"},
    # billiards_g1: levels 1-3 are peers: they plan on the table they perceive in four looks of the player's head camera
    # (PERCEIVE) and the robot strokes at the table they perceive; level 4 is the BOSS, privileged: the true positions,
    # the platform's stroke on the true table, the wide search, a finer aim, and trials: it strokes its planner's
    # best few decisions for real (the platform's skill on the true table) and plays the one whose outcome scores
    # best (boss_decision). "rehearse": each stroke corrected first by a dry run's measured miss (plugin.corrected);
    # with the trials it no longer pays (16 positions: the best trial's value 0.71 without it, 0.67 with it, at twice
    # the strokes), so it is off.
    4: {"aim_sigma_deg": 0.05, "speed_err": 0.02, "select": "plan", "search": "wide", "boss": True, "trials": 6,
        "rehearse": False},
}


def view_of(g, level: int):
    """The game as the scripted opponent of this level sees it: a peer's perceived table (a shallow copy of g with the
    perceived positions), the BOSS's true one (g itself)."""
    if LEVELS[level].get("boss") or E8.PERCEIVE is None:
        return g
    v = copy.copy(g)
    v.pos = E8.PERCEIVE(g.pos)
    return v




def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def scratch_risk(ghost, d, u) -> bool:
    t = d - np.dot(d, u) * u
    dirs = [d] if np.linalg.norm(t) < 0.03 else [t / np.linalg.norm(t), (t / np.linalg.norm(t) + 0.5 * d)]
    for e in dirs:
        e = e / np.linalg.norm(e)
        for c in E8.POCKET_AIM.values():
            w = c - ghost
            along = float(np.dot(w, e))
            if 0.0 < along < 1.3 and abs(float(e[0] * w[1] - e[1] * w[0])) < 0.07:
                return True
    return False


def pot_options(cue, balls: dict, targets, margin: float = 0.005, avoid_scratch: bool = False) -> list[dict]:
    """Direct ghost-ball pots of any target ball, easiest first; blocked paths removed.
    balls: id -> (x, y) of the object balls on the table; targets: the ids that may be hit first."""
    cue = np.asarray(cue, dtype=float)
    obs = {k: np.asarray(v, dtype=float) for k, v in balls.items()}
    opts = []
    for bid in targets:
        if bid not in obs:
            continue
        ob = obs[bid]
        for pk, tgt in E8.POCKET_AIM.items():
            d2v = tgt - ob; d2 = float(np.linalg.norm(d2v)); u = d2v / d2
            ghost = ob - 2 * E8.R * u
            d1v = ghost - cue; d1 = float(np.linalg.norm(d1v))
            if d1 < 1e-6:
                continue
            cosc = float(np.dot(d1v / d1, u))
            if cosc < math.cos(math.radians(70)):
                continue
            if pk in ("lc", "rc") and (abs(u[0]) < math.cos(math.radians(45)) or (u[0] > 0) != (pk == "rc")):
                continue
            if any(_seg_dist(q, cue, ghost) < 2 * E8.R + margin or _seg_dist(q, ob, tgt) < 2 * E8.R + margin
                   for oid, q in obs.items() if oid != bid):
                continue
            diff = (d1 + 1.6 * d2) / max(cosc, 0.2) ** 1.5
            if avoid_scratch and scratch_risk(ghost, d1v / d1, u):
                diff += 10.0
            V = float(np.clip(0.9 + 0.55 * d1 + 0.9 * d2 / max(cosc, 0.35), 1.0, 4.5))
            if not reachable(cue, math.degrees(math.atan2(d1v[1], d1v[0])), balls):
                continue
            opts.append({"ball": bid, "pocket": pk, "phi": math.degrees(math.atan2(d1v[1], d1v[0])) % 360.0, "V": V,
                         "cut_deg": math.degrees(math.acos(min(1.0, cosc))), "difficulty": diff, "d1": d1, "d2": d2})
    opts.sort(key=lambda o: o["difficulty"])
    return opts


def place_for_pot(balls: dict, targets, kitchen: bool = False):
    """Ball in hand: a cue position for a straight pot of a target ball, (xy, option) or None."""
    best = None
    for bid in targets:
        if bid not in balls:
            continue
        ob = np.asarray(balls[bid], dtype=float)
        for pk, tgt in E8.POCKET_AIM.items():
            u = (tgt - ob) / np.linalg.norm(tgt - ob)
            for back in (0.25, 0.4, 0.15, 0.6):
                xy = ob - (2 * E8.R + back) * u
                if E8.placement_error(balls, xy, kitchen):
                    continue
                opts = [o for o in pot_options(xy, balls, [bid]) if o["pocket"] == pk]
                if opts and (best is None or opts[0]["difficulty"] < best[1]["difficulty"]):
                    best = ((float(xy[0]), float(xy[1])), opts[0])
                break
    return best


def safety(cue, balls: dict, targets) -> dict:
    """No pot: a firm hit on the nearest target ball with a clear path (so that a cushion is reached), full if the
    robot can play it. billiards_g1-3: the first stroke reachable() allows, nearest ball first (the clear ones, then
    the others), each from the full hit out to a thin one (HIT_CONE); none: the full hit on the nearest clear one."""
    cue = np.asarray(cue, dtype=float)
    obs = {k: np.asarray(v, dtype=float) for k, v in balls.items()}
    order = sorted((t for t in targets if t in obs), key=lambda t: float(np.linalg.norm(obs[t] - cue)))
    clear = [t for t in order if all(_seg_dist(q, cue, obs[t]) >= 2 * E8.R + 0.002 for oid, q in obs.items() if oid != t)]
    if not order:
        return {"phi": 90.0, "V": 2.0, "plan": "no target"}
    pick = None
    for t in clear + [t for t in order if t not in clear]:
        d = obs[t] - cue
        full = math.degrees(math.atan2(d[1], d[0]))
        half = math.degrees(math.asin(min(1.0, 2 * E8.R / max(float(np.linalg.norm(d)), 2 * E8.R))))
        pick = next(((t, (full + f * half) % 360.0) for f in HIT_CONE if reachable(cue, full + f * half, balls)), None)
        if pick is not None:
            break
    if pick is None:
        t = (clear or order)[0]
        pick = (t, math.degrees(math.atan2(obs[t][1] - cue[1], obs[t][0] - cue[0])) % 360.0)
    return {"phi": pick[1], "V": 2.2, "plan": f"safety on {pick[0]}", "ball": pick[0]}


HIT_CONE = (0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75)   # safety(): the aims tried on a ball, in parts of the angle
                                                        # within which the cue ball still hits it (full to thin)


# ----------------------------------------------------------------------------- levels 1-3: a planning opponent
# The planning opponent (every level since billiards-3) looks ahead with the physics itself: every candidate stroke is
# simulated (simulate(), noise-free, from the current resting positions; never Game.shoot, which would change the game)
# and judged by the table it leaves. It plays position (the pot whose cue ball stops where its next pot is easiest),
# real safeties (the legal hit that leaves the other player the hardest best pot), clears from ball in hand (the
# placement and stroke with the best pot and leave) and defends when the other player is on the 8 (it pots only
# near-certain balls, else plays safe). Every stroke it plays is judged by the rules (verdict(): a legal hit, a foul,
# the 8 lost) at its own execution scatter as well (risk(): the stroke again with the aim and speed off by one and two
# sigma of its aiming error and the declared execution scatter); when it has neither a pot nor a safety on a clear
# path it searches every direction for a legal kick (kick_safety()) and, if there is none, the least bad foul (never
# one that loses the rack when another does not).
EXEC_AIM_DEG = E8.EXEC_SIGMA["phi_deg"]
POCKET_TOL = {"lb": 0.028, "rb": 0.028, "lt": 0.028, "rt": 0.028, "lc": 0.022, "rc": 0.022}   # metres, see pot_prob
PLAN_STROKES = ((1.0, 0.0), (0.7, 0.0), (1.4, 0.0), (1.0, -0.35), (1.0, 0.35), (1.4, -0.35), (0.7, 0.35))
PLAN = {"pots": 3, "places": 4, "place_strokes": 4, "safety_balls": 3, "safety_cuts": (-0.8, -0.4, 0.0, 0.4, 0.8),
        "safety_speeds": (0.8, 1.6), "gamma": 0.7, "pot_min": 0.55, "pot_min_defend": 0.8}
WIDE = {"safety_cuts": (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9), "safety_speeds": (0.6, 1.0, 1.6), "robust": 6,
        "perturb_deg": 0.3}                       # the safety search of the stronger levels (search = "wide")
# The execution risk of a stroke (risk()): (aim offset, speed offset) in units of the opponent's own sigmas (its aiming
# error and the execution scatter combined) and the weight of each point (about the normal mass of a half-sigma bin
# around each aim offset; two points vary the speed alone); the cost of an outcome: the rack lost (as much as a won
# rack is worth, 10, see _judge_pot) or a foul (ball in hand for the other player). Billiards is chaotic at this scale
# (a few hundredths of a degree turn a pot into a scratch), so this lowers the risk but cannot remove it.
RISK_POINTS = ((0.5, 1.0, 0.175), (-0.5, -1.0, 0.175), (1.0, -1.0, 0.121), (-1.0, 1.0, 0.121), (1.5, 1.0, 0.066),
               (-1.5, -1.0, 0.066), (2.0, -1.0, 0.028), (-2.0, 1.0, 0.028), (0.0, 1.5, 0.06), (0.0, -1.5, 0.06))
RISK_COST = {"lose": 10.0, "foul": 0.6}
RISK_CHECKS = 4                                   # strokes checked per choice, best noise-free value first
SAFETY_FLOOR = -0.25                              # a safety whose value net of its risk is lower: the kick search instead
KICK = {"step_deg": 1.0, "speed": 1.5, "speeds": (1.0, 2.2), "top": 6, "robust": 12}   # kick_safety's sweep


def pot_prob(o: dict, sigma_deg: float) -> float:
    """Chance that a direct pot option (pot_options) goes in, from geometry alone: an aim error e of the cue ball turns
    the object ball by about e d1 / (2R cos(cut)); the object ball must stay within POCKET_TOL of the pocket's aim
    point after rolling d2 (a floor of 0.004 rad for throw and the speed error)."""
    cosc = max(math.cos(math.radians(o["cut_deg"])), 0.2)
    s_ob = math.radians(sigma_deg) * o["d1"] / (2 * E8.R * cosc) + 0.004
    tol = POCKET_TOL[o["pocket"]] / max(o["d2"], 0.05)
    return float(math.erf(tol / (math.sqrt(2.0) * s_ob)))


def best_pot_prob(cue, balls: dict, targets, sigma_deg: float) -> float:
    if cue is None or not targets:
        return 0.0
    opts = pot_options(cue, balls, targets, avoid_scratch=True)[:6]
    return max((pot_prob(o, sigma_deg) for o in opts), default=0.0)


def _sim(pos: dict, phi: float, V: float, b: float):
    try:
        return E8.simulate(pos, phi, float(np.clip(V, *E8.V_RANGE)), 0.0, b)[1]
    except Exception:  # noqa: BLE001  (an engine failure: the stroke is not considered)
        return None


def _next_targets(g: E8.Game, p: int, ball: str, newpos: dict):
    """p's targets after legally potting `ball` (None: the 8, the game is won)."""
    if ball == "8":
        return None
    grp = g.group[p] or ("solids" if ball in E8.SOLIDS else "stripes")
    left = [b for b in E8.GROUPS[grp] if b in newpos]
    return left if left else (["8"] if "8" in newpos else [])


def _opp_targets(g: E8.Game, p: int, newpos: dict):
    q = 1 - p
    if g.group[q] is None:
        return [b for b in newpos if b not in ("cue", "8")]
    left = [b for b in E8.GROUPS[g.group[q]] if b in newpos]
    return left if left else (["8"] if "8" in newpos else [])


def verdict(g: E8.Game, p: int, out, call=None, targets=None, pos0=None) -> str:
    """How Game.shoot's rules would judge a simulated outcome (not the break): "lose" (the 8 down or off the table when
    that loses the rack), "win" (the 8 legally in the called pocket), "foul" (scratch, a ball off the table, no ball or
    a wrong ball hit first, no cushion after the contact and nothing down; with pos0 given and the cue ball in hand
    above the head string, the head-string rule of WPA 3.11 too) or "ok". out: simulate()'s outcome (None: the engine
    failed, counted as a foul); call: (ball, pocket) or None (safety); targets: the balls p may hit first (default
    g.targets(p))."""
    if out is None:
        return "foul"
    pk = out["pocket_of"]
    targets = g.targets(p) if targets is None else targets
    off = [x for x in out["pocketed"] if x != "cue" and pk.get(x) == "off_table"]
    potted = [x for x in out["pocketed"] if x != "cue" and x not in off]
    first = out["first_hit"]
    foul = ("cue" in out["pocketed"] or bool(off) or first is None or first not in targets
            or (not potted and not out["cushion_after_first"]))
    if not foul and pos0 is not None and out.get("crossed_head_string") is not None:
        foul = pos0[first][1] < E8.HEAD_STRING_Y and not out["crossed_head_string"]
    if "8" in off:
        return "lose"
    if "8" in potted:
        ok8 = not foul and g.on_the_8(p) and call is not None and call[0] == "8" and pk["8"] == call[1]
        return "win" if ok8 else "lose"
    return "foul" if foul else "ok"


def _sigmas(lv: dict | None) -> tuple:
    """The opponent's own execution sigmas: aim (degrees) and relative speed, its error and the declared scatter."""
    lv = lv or {}
    return (math.hypot(lv.get("aim_sigma_deg", 0.2), EXEC_AIM_DEG),
            math.hypot(lv.get("speed_err", 0.03), E8.EXEC_SIGMA["speed_rel"]))


def risk(g: E8.Game, p: int, pos: dict, dec: dict, lv: dict | None, targets=None) -> float:
    """The expected cost of the stroke's execution scatter: the stroke simulated again at the RISK_POINTS (aim and
    speed off by up to two of the opponent's own sigmas), each outcome judged by verdict(); a lost rack costs
    RISK_COST["lose"] (as much as the won rack is worth), a foul RISK_COST["foul"], weighted by the points'
    weights."""
    sa, sv = _sigmas(lv)
    c = E8.parse_call(dec.get("call"))
    call = None if c in (None, "safety") else c
    cost = 0.0
    for ka, kv, w in RISK_POINTS:
        out = _sim(pos, dec["aim_deg"] + ka * sa, dec["speed"] * (1.0 + kv * sv), dec.get("spin_y", 0.0))
        v = verdict(g, p, out, call, targets)
        cost += w * RISK_COST.get(v, 0.0)
    return cost


def _robust(g: E8.Game, p: int, pos: dict, cands: list, lv: dict | None, targets=None, limit: int = RISK_CHECKS):
    """The best of (value, ..., dec) candidates after risk(): best noise-free value first, at most `limit` checked,
    stopping once no unchecked candidate can beat the best adjusted value (risk only lowers a value)."""
    best = None
    for c in sorted(cands, key=lambda r: -r[0])[:limit]:
        if best is not None and c[0] <= best[0]:
            break
        adj = c[0] - (risk(g, p, pos, c[-1], lv, targets) if c[0] > 0 else 0.0)
        if best is None or adj > best[0]:
            best = (adj,) + tuple(c[1:])
    return best


def _judge_pot(g, p, o, out, p0, sigma, gamma=None):
    """The value of a pot stroke from its noise-free outcome: p0 x (1 + gamma x the next pot's chance)."""
    if out is None:
        return -1.0
    pk = out["pocket_of"]
    if "cue" in out["pocketed"] or any(v == "off_table" for v in pk.values()):
        return -1.0
    if out["first_hit"] != o["ball"]:
        return 0.05 * p0
    if "8" in pk and o["ball"] != "8":
        return -1.0
    if pk.get(o["ball"]) != o["pocket"]:
        return 0.1 * p0
    newpos = {k: v for k, v in out["positions"].items() if k != "cue"}
    nxt = _next_targets(g, p, o["ball"], newpos)
    if nxt is None:
        return 10.0 * p0
    nq = best_pot_prob(out["positions"].get("cue"), newpos, nxt, sigma)
    return p0 * (1.0 + (PLAN["gamma"] if gamma is None else gamma) * nq)


def _plan_pots(g, p, cue, balls, targets, sigma, opts=None, lv=None, rng=None):
    """The best pot stroke from this cue position: (value, p0, decision fields) or None; the value net of the
    stroke's execution risk (risk(): the 8 lost or a foul at the opponent's own scatter). lv may weaken it: gamma (the
    weight of the leave), position=False (the plain stroke only; a shot at the 8 still tries every stroke, to keep the
    cue ball out of the pockets), mistake (the chance of taking the second-best ball and pocket instead of the best;
    drawn from rng)."""
    pos = dict(balls, cue=tuple(cue))
    per, every = _pot_strokes(g, p, cue, balls, targets, sigma, opts, lv)
    if not per:
        return None
    per.sort(key=lambda r: -r[0])
    if (lv or {}).get("mistake", 0.0) > 0 and len(per) > 1 and per[1][0] > 0 and rng is not None \
            and float(rng.random()) < lv["mistake"]:
        return _robust(g, p, pos, [per[1]], lv, targets)
    return _robust(g, p, pos, every, lv, targets)


def _pot_strokes(g, p, cue, balls, targets, sigma, opts=None, lv=None):
    """The pot strokes _plan_pots chooses from: the best few balls and pockets by their chance (PLAN["pots"]), each
    with the strokes of PLAN_STROKES judged noise-free (_judge_pot). (per: the best stroke of each ball and pocket,
    every: each stroke judged), as (value, p0, decision fields)."""
    lv = lv or {}
    gamma = lv.get("gamma", PLAN["gamma"])
    pos = dict(balls, cue=tuple(cue))
    opts = opts if opts is not None else pot_options(cue, balls, targets, avoid_scratch=True)
    opts = sorted(opts, key=lambda o: -pot_prob(o, sigma))[:PLAN["pots"]]
    per, every = [], []                             # the best stroke of each ball and pocket; every stroke judged
    for o in opts:
        p0 = pot_prob(o, sigma)
        best = None
        eight = o["ball"] == "8"
        strokes = PLAN_STROKES if lv.get("position", True) or eight else PLAN_STROKES[:1]
        for k, (vm, b) in enumerate(strokes):
            u = _judge_pot(g, p, o, _sim(pos, o["phi"], o["V"] * vm, b), p0, sigma, gamma)
            r = (u, p0, {"aim_deg": o["phi"], "speed": float(np.clip(o["V"] * vm, *E8.V_RANGE)), "spin_y": b,
                         "call": f"{o['ball']}:{o['pocket']}"})
            every.append(r)
            if best is None or u > best[0]:
                best = r
            if not eight and best[0] >= p0 * (1.0 + gamma):
                break
        per.append(best)
    return per, every


def _placements(balls: dict, targets, kitchen: bool, sigma: float) -> list:
    """Ball in hand: candidate cue positions behind each target ball for each pocket (straight and cut by 20 degrees,
    at three distances), the best few by the pot's chance (one per ball and pocket)."""
    cands = []
    for bid in targets:
        if bid not in balls:
            continue
        ob = np.asarray(balls[bid], dtype=float)
        for pk, tgt in E8.POCKET_AIM.items():
            u = (tgt - ob) / np.linalg.norm(tgt - ob)
            best = None
            for ang in (0.0, 20.0, -20.0):
                c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                w = np.array([c * u[0] - s_ * u[1], s_ * u[0] + c * u[1]])
                for back in (0.2, 0.35, 0.12):
                    xy = ob - 2 * E8.R * u - back * w
                    if E8.placement_error(balls, xy, kitchen):
                        continue
                    opts = [o for o in pot_options(xy, balls, [bid], avoid_scratch=True) if o["pocket"] == pk]
                    if opts:
                        q = pot_prob(opts[0], sigma)
                        if best is None or q > best[0] + 1e-9:
                            best = (q, (float(xy[0]), float(xy[1])), opts[0])
            if best is not None:
                cands.append(best)
    cands.sort(key=lambda c: -c[0])
    return cands


def _leave_value(g, p, out, sigma):
    """1 - the other player's best pot chance from the table a stroke leaves."""
    newpos = {k: v for k, v in out["positions"].items() if k != "cue"}
    return 1.0 - best_pot_prob(out["positions"].get("cue"), newpos, _opp_targets(g, p, newpos), sigma)


def _safety_value(g, p, pos, t, phi, V, sigma):
    """1 - the other player's best pot chance after the safety stroke, or None if it is not legal (first hit not t, a
    scratch, a ball off the table, the 8 down, nothing down and no cushion after the first contact)."""
    out = _sim(pos, phi, V, 0.0)
    if out is None or out["first_hit"] != t or "cue" in out["pocketed"]:
        return None
    if any(v == "off_table" for v in out["pocket_of"].values()) or "8" in out["pocket_of"]:
        return None
    potted = [x for x in out["pocketed"] if x != "cue"]
    if not potted and not out["cushion_after_first"]:
        return None
    return _leave_value(g, p, out, sigma)


def _plan_safety(g, p, cue, balls, targets, sigma, wide: bool = False, lv=None):
    """The safety that leaves the other player the hardest best pot: hits on the nearest target balls with a clear
    path, full and cut, soft and firm; only legal outcomes (_safety_value). wide (level 3): more cuts and speeds
    (WIDE), and the best few judged again with the aim off by +-WIDE["perturb_deg"] (the worst counts, a foul -0.5).
    Then the best few net of their execution risk (risk()). (value, decision fields) or None."""
    cands = _safety_cands(g, p, cue, balls, targets, sigma, wide)
    if not cands:
        return None
    pos = dict(balls, cue=(float(cue[0]), float(cue[1])))
    return _robust(g, p, pos, [(val, {"aim_deg": phi, "speed": V, "spin_y": 0.0, "call": "safety"})
                               for val, t, phi, V in cands], lv, targets)


def _safety_cands(g, p, cue, balls, targets, sigma, wide: bool = False) -> list:
    """_plan_safety's candidates before the risk: [(value, ball, phi, V)] (wide: the best few, judged again off the
    aim)."""
    cue = np.asarray(cue, dtype=float)
    pos = dict(balls, cue=(float(cue[0]), float(cue[1])))
    obs = {k: np.asarray(v, dtype=float) for k, v in balls.items()}
    order = sorted((t for t in targets if t in obs), key=lambda t: float(np.linalg.norm(obs[t] - cue)))
    clear = [t for t in order if all(_seg_dist(q, cue, obs[t]) >= 2 * E8.R + 0.002 for oid, q in obs.items() if oid != t)]
    cuts, speeds = (WIDE["safety_cuts"], WIDE["safety_speeds"]) if wide else (PLAN["safety_cuts"], PLAN["safety_speeds"])
    cands = []
    for t in clear[:PLAN["safety_balls"]]:
        d = obs[t] - cue
        n = np.linalg.norm(d)
        perp = np.array([-d[1], d[0]]) / n
        for c in cuts:
            aim = obs[t] + c * 2 * E8.R * perp - cue
            phi = math.degrees(math.atan2(aim[1], aim[0])) % 360.0
            if not reachable(cue, phi, balls):
                continue
            for V in speeds:
                val = _safety_value(g, p, pos, t, phi, V, sigma)
                if val is not None:
                    cands.append((val, t, phi, V))
    if cands and wide:
        rob = []
        for val, t, phi, V in sorted(cands, key=lambda c: -c[0])[:WIDE["robust"]]:
            vals = [val] + [_safety_value(g, p, pos, t, phi + da, V, sigma) for da in (WIDE["perturb_deg"], -WIDE["perturb_deg"])]
            rob.append((min(-0.5 if x is None else x for x in vals), t, phi, V))
        cands = rob
    return cands


def kick_safety(g: E8.Game, p: int, cue, balls: dict, targets, sigma: float, lv=None, kitchen: bool = False,
                keep: list | None = None) -> dict:
    """No pot and no safety on a clear path (snookered): every direction (KICK["step_deg"]) at one speed, then the
    best legal ones at more speeds; the legal hit (verdict "ok") that leaves the other player the hardest best pot,
    net of its execution risk. With none legal, the least bad stroke: a foul that does not lose the rack (the one
    leaving the hardest pot), and only if every direction loses, the first one. Kicks are long and chaotic, so the
    risk of KICK["robust"] candidates is checked; if every checked legal kick still risks the rack (adjusted value
    below -1), the stroke with the lowest risk among the legal kicks and the fouls is played. kitchen: the cue ball in hand above
    the head string (the head-string rule of WPA 3.11 is judged too). Decision fields (call safety)."""
    pos = dict(balls, cue=(float(cue[0]), float(cue[1])))

    def run(phi, V):
        if kitchen:
            try:
                return E8.simulate(pos, phi, float(np.clip(V, *E8.V_RANGE)), 0.0, 0.0, head_check=True)[1]
            except Exception:  # noqa: BLE001
                return None
        return _sim(pos, phi, V, 0.0)

    seen = []
    for phi in np.arange(0.0, 360.0, KICK["step_deg"]):
        if not reachable(cue, float(phi), balls):
            continue
        out = run(float(phi), KICK["speed"])
        v = verdict(g, p, out, None, targets, pos if kitchen else None)
        seen.append((v, float(phi), KICK["speed"], out))
    legal = [(_leave_value(g, p, o, sigma), phi, V) for v, phi, V, o in seen if v == "ok"]
    if legal:
        more = []
        for _, phi, _V in sorted(legal, key=lambda c: -c[0])[:KICK["top"]]:
            for V in KICK["speeds"]:
                out = run(phi, V)
                if verdict(g, p, out, None, targets, pos if kitchen else None) == "ok":
                    more.append((_leave_value(g, p, out, sigma), phi, V))
        cands = [(val, {"aim_deg": phi, "speed": V, "spin_y": 0.0, "call": "safety"}) for val, phi, V in legal + more]
        if keep is not None:                            # (the BOSS's candidates: every legal kick)
            keep.extend(cands)
        best = _robust(g, p, pos, cands, lv, targets, limit=KICK["robust"])
        if best[0] > -RISK_COST["lose"] * 0.1:          # else every checked kick risks the rack: the safest foul below
            return dict(best[-1], plan="kick safety (legal)")
    fouls = [(_leave_value(g, p, o, sigma) if o is not None else 0.0, phi, V) for v, phi, V, o in seen if v == "foul"]
    if legal:                                           # the legal kicks compete with the fouls on risk alone
        fouls += [(val - 1.0, phi, V) for val, phi, V in legal]
    if fouls:                                           # the least bad: the lowest risk (of losing the rack above all)
        ranked = sorted(fouls, key=lambda c: -c[0])[:KICK["robust"]]
        pick = min(ranked, key=lambda c: (risk(g, p, pos, {"aim_deg": c[1], "speed": c[2], "call": "safety"}, lv,
                                                targets), -c[0]))
        return {"aim_deg": pick[1], "speed": pick[2], "spin_y": 0.0, "call": "safety",
                "plan": "no safe legal hit: the least risky stroke"}
    first = seen[0][1] if seen else 90.0                # (no reachable direction at all: the stroke will foul)
    return {"aim_deg": first, "speed": KICK["speed"], "spin_y": 0.0, "call": "safety", "plan": "every hit loses"}


def _call_the_8(g: E8.Game, p: int, pos: dict, dec: dict, lv: dict | None) -> str:
    """On the 8 a stroke called safety loses the rack if the 8 drops; called into a pocket it wins if it drops there
    and is otherwise the same miss. So a safety or kick of a player on the 8 calls the pocket the 8 most often
    reaches over the stroke and its RISK_POINTS (if it reaches none: the pocket nearest the 8)."""
    sa, sv = _sigmas(lv)
    hits: dict = {}
    for ka, kv, w in ((0.0, 0.0, 0.2),) + RISK_POINTS:
        out = _sim(pos, dec["aim_deg"] + ka * sa, dec["speed"] * (1.0 + kv * sv), dec.get("spin_y", 0.0))
        pk = None if out is None else out["pocket_of"].get("8")
        if pk and pk != "off_table":
            hits[pk] = hits.get(pk, 0.0) + w
    if hits:
        pk = max(sorted(hits), key=lambda k: hits[k])
    else:
        e = np.asarray(pos["8"], dtype=float)
        pk = min(E8.POCKET_IDS, key=lambda k: float(np.linalg.norm(E8.POCKETS[k] - e)))
    return f"8:{pk}"


def plan_decision(g: E8.Game, p: int, lv: dict, rng: np.random.Generator, keep: list | None = None) -> dict:
    """The planning opponent (levels 1-3; everything but the break, which opponent_decision plays). keep: a list that
    gathers the legal kicks it weighs when it kicks (the BOSS's candidates)."""
    sigma = math.hypot(lv["aim_sigma_deg"], EXEC_AIM_DEG)
    balls = {k: v for k, v in g.pos.items() if k != "cue"}
    targets = g.targets(p)
    kitchen = g.ball_in_hand == "kitchen"
    if kitchen:
        targets = [t for t in targets if balls[t][1] >= E8.HEAD_STRING_Y]
    cue = g.pos.get("cue")
    dec = {"type": "shoot", "spin_x": 0.0, "spin_y": 0.0}
    defend = lv.get("defend", True) and g.group[1 - p] is not None and g.on_eight(1 - p) and not g.on_eight(p)
    pot_min = PLAN["pot_min_defend"] if defend else lv.get("pot_min", PLAN["pot_min"])
    mode = lv.get("safety", "plan")                 # plan | simple (a firm hit on the nearest ball) | none
    pot, place = None, None
    if g.ball_in_hand and targets:
        for q, xy, o in _placements(balls, targets, kitchen, sigma)[:PLAN["places"]]:
            r = _plan_pots(g, p, xy, balls, targets, sigma, opts=[o], lv=lv)
            if r is not None and (pot is None or r[0] > pot[0]):
                pot, place = r, xy
        if place is None:
            cue = cue if cue is not None and not E8.placement_error(balls, cue, kitchen) else (
                E8.kitchen_spot(balls) if kitchen else E8.free_spot(balls, *E8.HEAD_SPOT))
            place = cue
        cue = place
        dec["cue_xy"] = (float(place[0]), float(place[1]))
    elif targets:
        pot = _plan_pots(g, p, cue, balls, targets, sigma, lv=lv, rng=rng)
    if not targets:            # in hand above the head string with all its balls above it: a kick from the kitchen
        cue = E8.kitchen_spot(balls)
        dec["cue_xy"] = cue
        dec.update({k: v for k, v in kick_safety(g, p, cue, balls, g.targets(p), sigma, lv, kitchen=True,
                                                 keep=keep).items() if k != "plan"})
    elif pot is not None and pot[0] > 0 and (pot[1] >= pot_min or mode == "none"):
        dec.update(pot[2])
    else:
        sf = _plan_safety(g, p, cue, balls, targets, sigma, wide=lv.get("search") == "wide", lv=lv) \
            if mode == "plan" else None
        if sf is not None and sf[0] > SAFETY_FLOOR and (pot is None or pot[0] <= 0 or sf[0] > pot[1]):
            dec.update(sf[1])
        elif pot is not None and pot[0] > 0 and mode != "simple":
            dec.update(pot[2])
        elif mode == "simple":
            s0 = safety(cue, balls, targets)
            dec.update(aim_deg=s0["phi"], speed=s0["V"], call="safety")
        else:                   # snookered, or every pot and safety risks the rack: the kick search
            dec.update({k: v for k, v in kick_safety(g, p, cue, balls, targets, sigma, lv, keep=keep).items()
                        if k != "plan"})
    if dec.get("call") == "safety" and g.on_the_8(p) and "8" in g.pos:     # never a safety on the 8 (_call_the_8)
        dec["call"] = _call_the_8(g, p, dict(balls, cue=tuple(dec.get("cue_xy") or cue)), dec, lv)
    dec["aim_deg"] = (dec["aim_deg"] + float(rng.normal(0.0, lv["aim_sigma_deg"]))) % 360.0
    dec["speed"] = float(np.clip(dec["speed"] * (1.0 + rng.normal(0.0, lv["speed_err"])), *E8.V_RANGE))
    return dec


# ----------------------------------------------------------------------------- the BOSS: candidate trials
# billiards_g1: the BOSS (LEVELS[4], "trials") does not trust its planner's noise-free prediction (no cue elevation,
# no tip offset, the request met exactly): it takes the planner's best few decisions (boss_candidates), strokes each
# for real on the true table (Game.execute: plugin.py's platform stroke with the rehearsal correction; deterministic,
# so the stroke it then plays is the one it tried), plays the measured cue state on pooltool at a few fixed scatter
# draws (TRIAL_SCATTER, in units of EXEC_SIGMA) and keeps the decision whose outcomes score best (trial_value: the
# rules' verdict, a made call's continuation, a pass's leave).
TRIAL_SCATTER = ((0.0, 0.0, 0.4), (1.0, 0.0, 0.15), (-1.0, 0.0, 0.15), (0.0, 1.0, 0.15), (0.0, -1.0, 0.15))
TRIAL_SCORE = {"win": 10.0, "lose": -10.0, "foul": -1.0, "pass": 0.6}   # a pass: this times its leave value


def boss_candidates(g: E8.Game, p: int, lv: dict, rng: np.random.Generator) -> list[dict]:
    """The planner's best few decisions for p: plan_decision's own first, then the best stroke of each pot it weighs
    (from each of its placements with ball in hand), its best safeties, its legal kicks when it kicks, and the pots'
    other strokes; each aimed with the level's error (rng), near-duplicates left out."""
    kicks: list = []
    first = plan_decision(g, p, lv, rng, keep=kicks)
    sigma = math.hypot(lv["aim_sigma_deg"], EXEC_AIM_DEG)
    balls = {k: v for k, v in g.pos.items() if k != "cue"}
    targets = g.targets(p)
    kitchen = g.ball_in_hand == "kitchen"
    if kitchen:
        targets = [t for t in targets if balls[t][1] >= E8.HEAD_STRING_Y]
    here = first.get("cue_xy") or g.pos.get("cue")
    place = {"cue_xy": (float(here[0]), float(here[1]))} if g.ball_in_hand else {}
    kicks = [(v, dict(d, **place)) for v, d in sorted(kicks, key=lambda c: -c[0])]
    if not targets:                                 # the kick from the kitchen
        return _distinct(g, p, lv, rng, first, kicks, here)
    spots = ([(xy, o) for _, xy, o in _placements(balls, targets, kitchen, sigma)[:PLAN["places"]]]
             if g.ball_in_hand else [(g.pos["cue"], None)])
    pots, others = [], []
    for xy, o in spots:
        per, every = _pot_strokes(g, p, xy, balls, targets, sigma, None if o is None else [o], lv)
        at = {"cue_xy": (float(xy[0]), float(xy[1]))} if g.ball_in_hand else {}
        pots += [(u, dict(d, **at)) for u, _, d in per if u > 0]
        others += [(u, dict(d, **at)) for u, _, d in every if u > 0]
    safes = [(v, dict({"aim_deg": phi, "speed": V, "spin_y": 0.0, "call": "safety"}, **place))
             for v, _, phi, V in _safety_cands(g, p, here, balls, targets, sigma, lv.get("search") == "wide")
             if v > SAFETY_FLOOR]
    pots, safes, others = (sorted(x, key=lambda c: -c[0]) for x in (pots, safes, others))
    return _distinct(g, p, lv, rng, first, pots[:3] + safes[:2] + kicks[:3] + pots[3:] + safes[2:] + others, here)


def _distinct(g: E8.Game, p: int, lv: dict, rng: np.random.Generator, first: dict, cands: list, here) -> list[dict]:
    """first, then the candidates ((value, decision fields)) that differ from those before them (the call, the
    placement, the aim by 0.2 deg or the speed by 0.05 m/s), aimed with the level's error, up to lv["trials"]."""
    out = [first]
    for _, d in cands:
        if len(out) >= lv["trials"]:
            break
        if any(d.get("call") == c.get("call") and tuple(d.get("cue_xy") or ()) == tuple(c.get("cue_xy") or ())
               and abs((d["aim_deg"] - c["aim_deg"] + 180.0) % 360.0 - 180.0) < 0.2
               and abs(d["speed"] - c["speed"]) < 0.05 for c in out):
            continue
        d = dict(d)
        if d.get("call") == "safety" and g.on_the_8(p) and "8" in g.pos:
            d["call"] = _call_the_8(g, p, dict({k: v for k, v in g.pos.items() if k != "cue"},
                                               cue=tuple(d.get("cue_xy") or here)), d, lv)
        out.append(dict(d, type="shoot", spin_x=0.0,
                        aim_deg=(d["aim_deg"] + float(rng.normal(0.0, lv["aim_sigma_deg"]))) % 360.0,
                        speed=float(np.clip(d["speed"] * (1.0 + rng.normal(0.0, lv["speed_err"])), *E8.V_RANGE))))
    return out


def trial_value(g: E8.Game, p: int, dec: dict, lv: dict, read: list | None = None) -> float:
    """The BOSS's trial of a decision: the stroke made for real on the true table (Game.execute, rehearsed as the
    BOSS strokes), its measured cue state on pooltool at the TRIAL_SCATTER draws, each outcome scored (TRIAL_SCORE;
    a made call: 1 + gamma x its next pot's chance; otherwise the table it leaves, judged with the other player's aim
    error as read from its strokes, read_sigma), weighted."""
    pos = g.table_for(dec)
    st = g.execute(p, pos, dict(dec, rehearse=lv.get("rehearse", True)))
    if E8.stroke_fault(st):
        return TRIAL_SCORE["foul"]
    sigma = math.hypot(lv["aim_sigma_deg"], EXEC_AIM_DEG)
    other = sigma if read is None else math.hypot(read_sigma(read), EXEC_AIM_DEG)
    kitchen = g.ball_in_hand == "kitchen"
    c = E8.parse_call(dec.get("call"))
    call = None if c in (None, "safety") else c
    a, b = st["a"], st["b"]
    r = math.hypot(a, b)
    if r > E8.SPIN_MAX:
        a, b = a * E8.SPIN_MAX / r, b * E8.SPIN_MAX / r
    total = 0.0
    for ka, kv, w in TRIAL_SCATTER:
        try:
            out = E8.simulate(pos, st["phi"] + ka * E8.EXEC_SIGMA["phi_deg"],
                           float(np.clip(st["V0"] * (1.0 + kv * E8.EXEC_SIGMA["speed_rel"]), 0.01, E8.TABLE_V_MAX)),
                           a, b, theta=st["theta"], head_check=kitchen)[1]
        except Exception:  # noqa: BLE001  (an engine failure: judged a foul)
            out = None
        v = verdict(g, p, out, call, None, pos if kitchen else None)
        if v != "ok":
            score = TRIAL_SCORE[v]
        elif call is not None and out["pocket_of"].get(call[0]) == call[1]:
            newpos = {k: x for k, x in out["positions"].items() if k != "cue"}
            score = 1.0 + PLAN["gamma"] * best_pot_prob(out["positions"].get("cue"), newpos,
                                                        _next_targets(g, p, call[0], newpos) or [], sigma)
        else:
            score = TRIAL_SCORE["pass"] * _leave_value(g, p, out, other)
        total += w * score
    return total


# billiards_g1: the BOSS reads the player's strokes (10-22: a BOSS may read its opponent's commands; levels 1-3 do
# not). After each of the player's shots (Match.shot) it reads the shot's call (ball and pocket) and the cue direction
# the player's joint command produced (the stroke stage's measurement, before the execution scatter), finds on the
# true table the aims that pot the called ball in the called pocket with that stroke's speed, spin and elevation
# (pooltool, no scatter; aim_window) and keeps the player's aim error from their centre (read_error). Its trials then
# judge the table they leave the player with that player's error (read_sigma), not with the BOSS's own.
READ_PRIOR = (0.35, 4)       # deg, shots: the estimate starts at LEVELS[2]'s aim error, worth 4 shots
READ_CAP = 2.0               # deg: one shot's error counts at most this much (a wild stroke does not swamp the rest)
READ_SEARCH = (0.3, 4)       # deg, steps: a potting aim searched from the ghost-ball aim, this far apart, each side
READ_EDGE = (1.5, 4)         # deg, halvings: each edge of the potting aims bisected within this bracket


def aim_window(table: dict, ball: str, pocket: str, st: dict) -> tuple | None:
    """(lo, hi) in degrees: the aims that pot ball in pocket on table with st's speed, spin and elevation, around the
    potting aim nearest the ghost-ball aim (st's own first, if it pots); None when no aim within READ_SEARCH pots."""
    a, b = float(st["a"]), float(st["b"])
    r = math.hypot(a, b)
    if r > E8.SPIN_MAX:
        a, b = a * E8.SPIN_MAX / r, b * E8.SPIN_MAX / r

    def pots(phi: float) -> bool:
        try:
            out = E8.simulate(table, phi % 360.0, float(st["V0"]), a, b, theta=float(st.get("theta") or 0.0))[1]
        except Exception:  # noqa: BLE001  (an engine failure: not a potting aim)
            return False
        return out["pocket_of"].get(ball) == pocket

    ob, cue = np.asarray(table[ball], dtype=float), np.asarray(table["cue"], dtype=float)
    u = E8.POCKET_AIM[pocket] - ob
    gv = ob - 2 * E8.R * u / float(np.linalg.norm(u)) - cue
    ghost = math.degrees(math.atan2(gv[1], gv[0]))
    step, n = READ_SEARCH
    tries = [float(st["phi"])] + [ghost + s * k * step for k in range(n + 1) for s in ((1,) if k == 0 else (1, -1))]
    c = next((x for x in tries if pots(x)), None)
    if c is None:
        return None
    span, halvings = READ_EDGE
    edges = []
    for s in (-1, 1):
        inside, outside = c, c + s * span
        for _ in range(halvings):
            mid = 0.5 * (inside + outside)
            inside, outside = (mid, outside) if pots(mid) else (inside, mid)
        edges.append(0.5 * (inside + outside))
    return edges[0], edges[1]


def read_error(table: dict, rec: dict) -> float | None:
    """The player's aim error (deg) in a shot record rec made on table (the balls as its stroke found them): its
    measured cue direction less the centre of the aims that pot its call (aim_window); None for a break, a void shot,
    a safety, a stroke that never met the cue ball, or a call no nearby aim pots."""
    st, call = rec.get("stroke") or {}, rec.get("call")
    if rec.get("break") or rec.get("void") or call in (None, "safety") or not st.get("contact") or "cue" not in table:
        return None
    ball, pocket = call.split(":")
    win = aim_window(table, ball, pocket, st)
    if win is None:
        return None
    return round((float(st["phi"]) - 0.5 * (win[0] + win[1]) + 180.0) % 360.0 - 180.0, 4)


def read_sigma(read: list) -> float:
    """The player's aim error (deg, 1 sigma) from the errors read so far, starting from READ_PRIOR."""
    s0, n0 = READ_PRIOR
    return math.sqrt((n0 * s0 ** 2 + sum(min(abs(e), READ_CAP) ** 2 for e in read)) / (n0 + len(read)))


def boss_decision(g: E8.Game, p: int, lv: dict, rng: np.random.Generator, read: list | None = None) -> dict:
    """The BOSS's decision: the best of its candidates (boss_candidates, at most lv["trials"]) by trial_value, with
    the other player's aim errors read so far (read); the planner's own without a stroke to try (Game.execute None:
    the cue machine)."""
    cands = boss_candidates(g, p, lv, rng)[:lv["trials"]]
    if g.execute is None or len(cands) == 1:
        return cands[0]
    vals = [trial_value(g, p, d, lv, read) for d in cands]
    return cands[int(np.argmax(vals))]


def opponent_decision(g: E8.Game, p: int, level: int, rng: np.random.Generator, read: list | None = None) -> dict:
    """The scripted opponent's decision for player p: the break; with ball in hand a cue position for a straight pot;
    the easiest legal pot, called (ball and pocket); with no pot, a firm hit on its nearest ball. Level 1 then still
    calls that ball into the pocket nearest to it; level 2 calls safety, avoids shots whose cue ball heads for a pocket,
    and also plays safe when its best pot is a hard one (but on the 8 it calls the 8 into its nearest pocket, like level
    1). select "plan" (every level since billiards-3): plan_decision() after the break."""
    lv = LEVELS[level]
    balls = {k: v for k, v in g.pos.items() if k != "cue"}
    targets = g.targets(p)
    dec = {"type": "shoot", "spin_x": 0.0, "spin_y": 0.0}
    cue = g.pos.get("cue")
    if not g.break_done:
        apex = min(balls.items(), key=lambda kv: kv[1][1])[1]
        cue = (E8.W / 2 + float(rng.normal(0.0, 0.01)), E8.BREAK_CUE_Y)
        d = np.asarray(apex) - np.asarray(cue)
        dec.update(cue_xy=cue, aim_deg=math.degrees(math.atan2(d[1], d[0])) % 360.0 + float(rng.normal(0, lv["aim_sigma_deg"])),
                   speed=E8.V_RANGE[1])
        return dec
    if lv.get("trials"):
        return boss_decision(g, p, lv, rng, read)
    if lv["select"] == "plan":
        return plan_decision(g, p, lv, rng)
    kitchen = g.ball_in_hand == "kitchen"
    if kitchen:                    # WPA 3.11: only balls on or below the head string may be hit first directly
        reachable = [t for t in targets if balls[t][1] >= E8.HEAD_STRING_Y]
        if not reachable:          # all its balls lie above the head string: go down the table and back
            cue = E8.kitchen_spot(balls)
            dec.update(cue_xy=cue, aim_deg=(90.0 + float(rng.normal(0.0, lv["aim_sigma_deg"]))) % 360.0, speed=2.6,
                       call="safety")
            return dec
        targets = reachable
    if g.ball_in_hand:
        pl = place_for_pot(balls, targets, kitchen=kitchen)
        if pl is not None:
            cue = pl[0]
            dec["cue_xy"] = cue
        elif cue is None or E8.placement_error(balls, cue, kitchen):
            cue = E8.kitchen_spot(balls) if kitchen else E8.free_spot(balls, *E8.HEAD_SPOT)
            dec["cue_xy"] = cue
    safe = lv["select"] == "safe"
    opts = pot_options(cue, balls, targets, avoid_scratch=safe)
    if opts and not (safe and opts[0]["difficulty"] > 9.0):
        o = opts[0]
        phi, V = o["phi"], o["V"]
        dec["call"] = f"{o['ball']}:{o['pocket']}"
    else:
        sf = safety(cue, balls, targets)
        phi, V = sf["phi"], sf["V"]
        b = sf.get("ball") or (targets[0] if targets else "8")
        near = min(E8.POCKET_AIM, key=lambda k: float(np.linalg.norm(E8.POCKET_AIM[k] - np.asarray(balls.get(b, (E8.W / 2, E8.L / 2))))))
        dec["call"] = "safety" if safe and b != "8" else f"{b}:{near}"   # billiards-3: level 2 no longer plays a
        # firm "safety" on the 8 (it sank the 8 uncalled and lost: random shots beat level 2 in 60% of racks)
    dec["aim_deg"] = (phi + float(rng.normal(0.0, lv["aim_sigma_deg"]))) % 360.0
    dec["speed"] = float(np.clip(V * (1.0 + rng.normal(0.0, lv["speed_err"])), *E8.V_RANGE))
    return dec
