"""The official opponent of curling_g1's match format: the scripted red team's levels and its planner (moved out of
curling.py unchanged, as sports/curling did on main for fw-v1, so that the world module holds no opponent policy).
Private (sport.toml [package] private_official): the official world builds it (curling.Match with a level), the seat's
practice sandbox and the practice service never hold it.

    ScriptedTeam(level)     the red team of a match (curling.Match(level, kd) builds it): params = LEVELS[level] (its
                            default instance's seed and its planner's settings), plan(...) = opponent_plan

Levels 1-4 (curling_g1-12, UPDATE_v0.1 section 2: levels 1-3 differ only in their decisions; every level throws with
the player's execution error, curling.PLAYER_NOISE, through the same skill and robot): level 1 a one-step greedy plan
on a few draws and plain takeouts (the warm-up level); level 2 the situation planner (plan_l3: the hammer, guards, the
match's win chance, hit-and-roll lines) one ply deep; level 3 the BOSS's search (boss.plan: more shot kinds, the
player's best reply under the player's execution error) without the BOSS's two privileges (curling_g1-13); level 4,
the BOSS (boss.py, deviation D11). The planners aim and simulate on the true ice (sheet.kd;
deviation D8) with the world's own physics (curling.Sheet, plan_to_throw)."""
from __future__ import annotations

from curling import (BACK_Y, FGZ_STONES, HOG_Y, HOUSE_R, MAX_EXTRA_ENDS, N_ENDS, N_STONES, TEE_Y, R, Sheet, dist_tee,
                     in_house, plan_to_throw, score_end)

LEVELS = {   # seed: the level's default; a match replaces it with its own seed (plugin.py, cfg.seed)
    # curling_g1-12 (2026-11-01): no level has its own execution error any more (levels 1 / 2 / 3 were 0.020 m/s,
    # 0.08 deg / 0.010, 0.05 / the player's); level 2 is level 3's planner one ply deep (was level 3's planner with a
    # larger error)
    1: {"seed": 7101, "guards": False},
    # curling-4 (2026-10-12): level 2 is level 3's planner with a larger execution error (until curling-3 it was
    # level 1's one-step greedy plan with more candidates, which a takeout-only program beat 16 times in 20).
    # 2026-10-21 (opponents rework): w_guard 0.3 -> 0.8 at levels 2 and 3, so without the hammer they play centre
    # guards (at 0.3 a draw into the house always ranked above a guard, so no guard reached the lookahead, and the
    # takeout-only program won 46 % / 42 % of levels 2 / 3: ideal release, true stones, seeds 1-400)
    2: {"seed": 7202, "guards": True, "lookahead": True,
        "plies": 1, "top": 3, "reply": "greedy", "phi0": 0.3, "w_close": 0.2, "w_guard": 0.8, "w_house": 0.1},
    # curling_g1-13 (2026-11-01): level 3 is the BOSS's search without its privileges (its throws keep their
    # scatter, it reads none of the player's commands). Was level 2's planner two plies deep (the player's greedy
    # reply to its best 3), which the reference beat as often as level 2 (seeds 1-600: 69 % / 68 %, the paired point
    # share difference +0.006, 95 % CI -0.014 to +0.026); this one 60 % (seeds 1-200; paired with level 2 the win
    # difference +0.115, CI +0.033 to +0.197), the BOSS 9 %
    3: {"seed": 7303, "guards": True, "boss": True, "cancels_noise": False, "reads_commands": False, "min_reads": 5,
        "top": 6, "budget": 800, "phi0": 0.3, "w_close": 0.2, "w_guard": 0.8, "w_house": 0.1},
    # the BOSS (2026-10-21, boss.py): privileged, the strongest; its scatter is drawn at the player's size and
    # cancelled (it reads the draw before it throws: Match._throw); curling_g1-9 (10-23): it reads the player's issued
    # commands (Match.player_spins) and, after 5 of the player's stones, answers only in the spins the player uses
    # (HPC cluster, ideal release, seeds 1-120: the reference 24 wins as before, 117 of 120 the same score; a ccw-only
    # takeout program 5 -> 1 win; a speed range as well cost 4-6 of the reference's wins, so it reads the spin only)
    4: {"seed": 7404, "guards": True, "boss": True, "cancels_noise": True,
        "reads_commands": True, "min_reads": 5, "top": 6, "budget": 800, "phi0": 0.3, "w_close": 0.2, "w_guard": 0.8, "w_house": 0.1},
}

class ScriptedTeam:
    """The red team of a match at `level`: its parameters (params: seed, planner settings) and its
    shot for the coming throw (plan). Plain data, so a match's clone() copies it."""

    def __init__(self, level: int):
        if level not in LEVELS:
            raise ValueError(f"opponent level must be one of {sorted(LEVELS)}")
        self.level = level
        self.params = dict(LEVELS[level])

    def plan(self, sheet: Sheet, is_last: bool, sid: int, fgz: bool = False, ctx: dict | None = None) -> dict:
        return opponent_plan(sheet, self.level, is_last, sid, fgz=fgz, ctx=ctx)


def _value(sheet: Sheet, team: int) -> float:
    """The end's score from `team`'s side if it ended now, plus a small bonus for its closest stone."""
    t, p = score_end(sheet)
    v = float(p if t == team else -p if t >= 0 else 0)
    own = [dist_tee(s["x"], s["y"]) for s in sheet.stones if s["team"] == team and in_house(s["x"], s["y"])]
    return v + (0.2 * (1.0 - min(own) / (HOUSE_R + R)) if own else 0.0)


def opponent_candidates(sheet: Sheet, level: int, is_last: bool) -> list[dict]:
    c = []
    for (x, dy) in ((0.0, 0.0), (-0.45, 0.0), (0.45, 0.0), (0.0, -0.5), (0.0, 0.45), (-0.9, 0.3), (0.9, 0.3)):
        for sp in ("ccw", "cw"):
            c.append({"kind": "draw", "target": (x, TEE_Y + dy), "v_at": 0.0, "spin": sp})
    for s in sheet.stones:
        if s["team"] == 0 and dist_tee(s["x"], s["y"]) < HOUSE_R + R + 0.6:
            for sp in ("ccw", "cw"):
                if LEVELS[level]["guards"]:      # level 2: also hit-and-roll / double-takeout lines (off-centre hits)
                    for off in (-0.08, 0.0, 0.08):
                        for va in (1.6, 2.4):    # firm 2.4 m/s (curling: 2.6, which needs ~3.3 m/s at the release,
                                                 # above the robot's 3.2 m/s top: V_MAX)
                            c.append({"kind": "takeout", "target": (s["x"] + off, s["y"]), "v_at": va, "spin": sp})
                else:
                    c.append({"kind": "takeout", "target": (s["x"], s["y"]), "v_at": 1.6, "spin": sp})
    if LEVELS[level]["guards"] and not is_last:
        house = sorted((dist_tee(s["x"], s["y"]), s["team"], s) for s in sheet.stones if in_house(s["x"], s["y"]))
        if house and house[0][1] == 1:
            sh = house[0][2]
            for sp in ("ccw", "cw"):
                c.append({"kind": "guard", "target": (sh["x"] * 0.9, TEE_Y - HOUSE_R - 2.2), "v_at": 0.0, "spin": sp})
    return c


def opponent_plan(sheet: Sheet, level: int, is_last: bool, sid: int = 2 * N_STONES - 1, fgz: bool = False,
                  ctx: dict | None = None) -> dict:
    """The opponent's shot (deterministic). Level 1: it tries each candidate (draws around the button, takeouts of
    the player's stones near the house) on a copy of the sheet with its nominal release, and picks the one that
    leaves it the best end score if the end ended now (ties: the first candidate). It does not know its own execution
    noise, and it does not look ahead. It aims and simulates on the true ice (sheet.kd; deviation D8). Level 2
    (LEVELS[level]["lookahead"], with the match context `ctx`, Match.context()): plan_l3 one ply deep (curling_g1-12;
    until curling-3 level 2 was level 1's greedy choice among more candidates, the `guards` branch of
    opponent_candidates, kept for a level without lookahead). Levels 3 and 4 (LEVELS[level]["boss"]): boss.plan, whose
    plan carries its throw ("throw": speed, angle, spin); level 4, the BOSS, with its privileges (cancels_noise,
    reads_commands), level 3 without (curling_g1-13)."""
    if LEVELS[level].get("boss") and ctx is not None:
        import boss                                    # level 4 only (it imports the reference's model of the laws)
        return boss.plan(sheet, ctx, fgz, LEVELS[level])
    if LEVELS[level].get("lookahead") and ctx is not None:
        return plan_l3(sheet, ctx, sid, fgz, LEVELS[level])
    best, bv = None, -1e9
    for cand in opponent_candidates(sheet, level, is_last):
        a = plan_to_throw(cand, sheet.kd)
        if a is None:                                  # needs more than V_MAX: dropped
            continue
        v, ang, sp = a
        t = sheet.copy()
        t.throw_rules(sid, 1, v, ang, sp, fgz)
        val = _value(t, 1) + (0.05 if cand["kind"] == "guard" else 0.0)
        if val > bv + 1e-9:
            best, bv = cand, val
    return best


# ------------------------------------------------------------------- level 3: two plies, the hammer, guards
# The points of the end for the team with the hammer (>= 3 pooled; 5 stones a team), a rough model from the validity
# pilot's games (the reference against level 2, both hammer sides pooled): the level-3 team's match value.
HAMMER_END = {3: 0.20, 2: 0.17, 1: 0.43, 0: 0.05, -1: 0.12, -2: 0.02, -3: 0.01}
_WP: dict = {}


def wp_scripted(d: int, end_next: int, hammer: int) -> float:
    """The scripted team's chance to win the match from the start of end `end_next` (0-based) with lead d and the
    hammer (1) or not (0), under the match format's rules: 4 ends, extra ends while tied (at most 3), a tie after them
    goes to the scripted team; the team that scores gives the hammer away, a blank end keeps it."""
    d = max(-12, min(12, int(d)))
    key = (d, end_next, hammer)
    if key not in _WP:
        if end_next >= N_ENDS and d != 0:
            r = 1.0 if d > 0 else 0.0
        elif end_next >= N_ENDS + MAX_EXTRA_ENDS:
            r = 1.0
        else:
            r = 0.0
            for j, p in HAMMER_END.items():
                pts = j if hammer else -j                     # the scripted team's points
                h2 = (1 - hammer) if j > 0 else hammer          # the team that scores gives the hammer away
                r += p * wp_scripted(d + pts, end_next + 1, h2)
        _WP[key] = r
    return _WP[key]


def _centre_guard(s: dict) -> bool:
    return HOG_Y + 0.5 < s["y"] < TEE_Y - HOUSE_R - R and abs(s["x"]) < 0.75


def value_l3(stones: list[dict], ctx: dict, k_last: int, cfg: dict | None = None) -> float:
    """The level-3 team's value of the stones after the throw k_last (0-based) of the end. The end is over: its
    chance to win the match (wp_scripted). Mid-end, in points: the end's score if it ended now and the closest stones
    (weighted by phi, from phi0 after the first stone to 1 at the last: early stones in the house get hit), and the
    hammer's tactics: without the hammer centre guards of its own are worth something (they protect stones it
    will draw behind); with the hammer it wants the centre and the house clear of the player's stones (it plays for
    two or a blank)."""
    sh = Sheet()
    sh.stones = stones
    t, p = score_end(sh)
    j = p if t == 1 else -p if t == 0 else 0
    if k_last >= 2 * N_STONES - 1:
        h2 = 0 if j > 0 else 1 if j < 0 else ctx["hammer"]
        return wp_scripted(ctx["d"] + j, ctx["end"] + 1, h2)
    cfg = cfg or {}
    wc, wg, wh = cfg.get("w_close", 0.2), cfg.get("w_guard", 0.3), cfg.get("w_house", 0.1)
    phi0 = cfg.get("phi0", 1.0)                 # early in the end a stone in the house is worth less (it will be hit)
    # tuned against the reference (research/rerun/curling_v3, 2026-10-11): w_guard >= 0.5 makes it guard about twice
    # a match and the reference then wins ~12%; top 5 with the minimax reply ~26%; this setting ~51% (both hammer
    # orders, 80 matches), 27.5% with the official hammer order (level 2: 45%, 37.5%). 2026-10-21: levels 2 and 3
    # take w_guard 0.8 (LEVELS), against the strengthened reference of builtin_players (its search plays around guards)
    phi = phi0 + (1.0 - phi0) * (k_last + 1) / (2 * N_STONES)
    own = [dist_tee(s["x"], s["y"]) for s in stones if s["team"] == 1 and in_house(s["x"], s["y"])]
    opp = [dist_tee(s["x"], s["y"]) for s in stones if s["team"] == 0 and in_house(s["x"], s["y"])]
    v = phi * (float(j) + wc * ((1.0 - min(own) / (HOUSE_R + R)) if own else 0.0)
               - wc * ((1.0 - min(opp) / (HOUSE_R + R)) if opp else 0.0))
    if ctx["hammer"]:
        v -= wg * sum(1 for s in stones if s["team"] == 0 and _centre_guard(s))
        v -= wh * len(opp)
    else:
        v += wg * min(2, sum(1 for s in stones if s["team"] == 1 and _centre_guard(s)))
        v += wh * len(own)
    return v


def l3_candidates(sheet: Sheet, ctx: dict, is_last: bool, fgz: bool) -> list[dict]:
    c = []
    for (x, dy) in ((0.0, 0.0), (-0.45, 0.0), (0.45, 0.0), (0.0, -0.5), (0.0, 0.45), (-0.9, 0.3), (0.9, 0.3),
                    (-0.3, -0.9), (0.3, -0.9)):
        for sp in ("ccw", "cw"):
            c.append({"kind": "draw", "target": (x, TEE_Y + dy), "v_at": 0.0, "spin": sp})
    if not is_last:
        house = sorted(((dist_tee(s["x"], s["y"]), s["team"], s) for s in sheet.stones if in_house(s["x"], s["y"])),
                       key=lambda t: t[0])
        spots = [(0.0, TEE_Y - HOUSE_R - 1.0), (0.0, TEE_Y - HOUSE_R - 2.2), (-0.6, TEE_Y - HOUSE_R - 0.6),
                 (0.6, TEE_Y - HOUSE_R - 0.6)]
        if house and house[0][1] == 1:
            spots.append((house[0][2]["x"] * 0.9, TEE_Y - HOUSE_R - 1.2))
        for gx, gy in spots:
            for sp in ("ccw", "cw"):
                c.append({"kind": "guard", "target": (gx, gy), "v_at": 0.0, "spin": sp})
    for s in sheet.stones:
        if s["team"] != 0:
            continue
        near = dist_tee(s["x"], s["y"]) < HOUSE_R + R + 0.6
        if near or (s["y"] > HOG_Y and not (fgz and sheet.in_fgz(s))):       # guards too, once the FGZ allows
            for sp in ("ccw", "cw"):
                for off in ((-0.08, 0.0, 0.08) if near else (-0.06, 0.0, 0.06)):
                    for va in (1.6, 2.4):
                        c.append({"kind": "takeout" if near else "peel", "target": (s["x"] + off, s["y"]),
                                  "v_at": va, "spin": sp})
    if is_last and ctx["hammer"]:                      # a throw-away: blank the end and keep the hammer
        for tx in (-1.6, 0.0, 1.6):
            for sp in ("ccw", "cw"):
                c.append({"kind": "through", "target": (tx, BACK_Y + 0.6), "v_at": 0.0, "spin": sp})
    return c


def l3_replies(sheet: Sheet) -> list[dict]:
    """The player's replies as the level-3 team models them: draws around the button, takeouts of its stones in or
    near the house, peels of its centre guards."""
    c = []
    for (x, dy) in ((0.0, 0.0), (-0.45, 0.0), (0.45, 0.0), (0.0, -0.5), (0.0, 0.45)):
        for sp in ("ccw", "cw"):
            c.append({"target": (x, TEE_Y + dy), "v_at": 0.0, "spin": sp})
    mine = sorted(((dist_tee(s["x"], s["y"]), s) for s in sheet.stones if s["team"] == 1), key=lambda t: t[0])
    for d, s in mine[:3]:
        if d < HOUSE_R + R + 0.6 or _centre_guard(s):
            for sp in ("ccw", "cw"):
                for va in (1.6, 2.4):
                    c.append({"target": (s["x"], s["y"]), "v_at": va, "spin": sp})
    return c


def plan_l3(sheet: Sheet, ctx: dict, sid: int, fgz: bool, cfg: dict) -> dict:
    """Level 3: every candidate (l3_candidates) on a planning copy of the sheet (the fast free flight of Sheet.throw,
    true ice, no noise) valued by value_l3; with cfg["plies"] = 2, unless its stone ends the end, the best cfg["top"]
    distinct ones are looked at one ply deeper, against the player's reply among l3_replies: the one worst for the
    level-3 team (cfg["reply"] = "min", minimax) or the player's greedy one (the best end score for the player if the
    end ended then, "greedy"). Ties: the first candidate."""
    k = ctx["k"]
    is_last = k == 2 * N_STONES - 1
    kd = sheet.kd
    ones = []
    for cand in l3_candidates(sheet, ctx, is_last, fgz):
        a = plan_to_throw(cand, kd)
        if a is None:                                  # needs more than V_MAX: dropped
            continue
        v, ang, sp = a
        t = sheet.copy()
        t.throw_rules(sid, 1, v, ang, sp, fgz, fast=True)
        ones.append((value_l3(t.stones, ctx, k, cfg), cand, t))
    if is_last or ctx["left_opp"] <= 0 or cfg.get("plies", 2) < 2 or k < cfg.get("from_k", 0):
        best = max(ones, key=lambda o: o[0])           # max() keeps the first of equal values
        return best[1]
    order = sorted(range(len(ones)), key=lambda i: -ones[i][0])
    top, seen = [], set()
    for i in order:
        key = (round(ones[i][0], 6), ones[i][1]["kind"])
        if key in seen:
            continue
        seen.add(key)
        top.append(ones[i])
        if len(top) >= cfg.get("top", 5):
            break
    rsid = N_STONES - ctx["left_opp"]                  # the player's next stone id (team 0: 0..4)
    rfgz = k + 1 < FGZ_STONES
    best, bv = top[0][1], -1e9
    greedy = cfg.get("reply", "min") == "greedy"
    for _v1, cand, t in top:
        worst, pbest = 1e9, -1e9
        for r in l3_replies(t):
            a = plan_to_throw(r, kd)
            if a is None:
                continue
            v, ang, sp = a
            t2 = t.copy()
            t2.throw_rules(rsid, 0, v, ang, sp, rfgz, fast=True)
            if greedy:
                pv = _value(t2, 0)
                if pv > pbest + 1e-9:
                    pbest, worst = pv, value_l3(t2.stones, ctx, k + 1, cfg)
            else:
                worst = min(worst, value_l3(t2.stones, ctx, k + 1, cfg))
        if worst > bv + 1e-9:
            best, bv = cand, worst
    return best
