"""Scripted level 4, the BOSS: the strongest scripted team, a simulator plugin with privileged information.

Its privileges (sport.toml deviation D11):
  the true ice    it plans on the match's kd (as levels 2 and 3, deviation D8)
  its execution   it reads its own execution scatter's draw before it throws and cancels it (curling.Match._throw: the
                  delivery gets no scatter), so its stones leave as planned, up to the platform skill's accuracy
  the player      it models the player's replies with the player's documented execution scatter, among the shots
                  the player has thrown: before each of its throws it reads every command the player has issued in
                  the match, replayed by the world's delivery without the scatter (curling.Match.player_shots: the
                  speed and spin each command makes), and answers its candidates only with replies of a spin the
                  player has used within cfg["speed_margin"] of the speeds it has thrown (all replies before the
                  player's first stone, or when none is left); with cfg["unseen_weight"] w > 0 the reply's value is
                  (1 - w) x that + w x the worst among all replies
The search (plan): builtin_players' model of the laws (model_throw: the FCV1 ice times kd, the collision law, the hog
line and free guard zone rules; event-driven, about 1 ms a throw, within a few mm of curling.Sheet) and its candidate
shots (shots: draws, guards, freezes, come-arounds, taps, hits from a tap to a firm takeout, a throw-away; both
spins), valued as levels 2 and 3 value a position (curling_opponent.value_l3 with the level's weights: a finished end
by the chance to win the match, mid-end the score if it ended now, the closest stones, guards and the hammer's tactics).
Every candidate is thrown once; the best of each kind and then the best cfg["top"] are answered by the player's
reply: the one worst for the BOSS among the player's candidates (builtin_players.shots "reply": draws, guards, hits of
the BOSS's stones nearest the tee and of its centre guards), then under the player's scatter, within cfg["budget"]
model throws a plan (about 1 ms each on an unloaded core). Deterministic (no clock, no random draw; ties: the first
candidate). It reads the sheet, the score, the end, the hammer, its own draw and the player's issued commands
(curling.Match), never the player's noise stream or program.
"""
from __future__ import annotations

import curling as C
import curling_opponent as O
import builtin_players as B


def _value(st, ctx, n, cfg):
    """curling_opponent.value_l3 of a model position st [(x, y, t)] (t 0 = the BOSS) after n stones of the end."""
    return O.value_l3([{"team": 1 if t == 0 else 0, "x": x, "y": y} for x, y, t in st], ctx, n - 1, cfg)


def _reply(st, shots, ctx, n, fgz, kd, cfg, sig):
    """The player's reply to st among `shots` as the BOSS models it: the shot worst for the BOSS thrown without
    error, then its scatter (sigma points along the speed); the BOSS's expected value."""
    outs = [(_value(B.model_throw(st, 1, s, fgz, kd), ctx, n + 1, cfg), i, s) for i, (_kind, s) in enumerate(shots)]
    if not outs:
        return _value(st, ctx, n, cfg)
    bv, _, best = min(outs)
    return sum(w * (bv if sn is best else _value(B.model_throw(st, 1, sn, fgz, kd), ctx, n + 1, cfg))
               for w, sn in B.scatter(best, sig))


def thrown(shots, played, margin, least=1):
    """`shots` [(kind, (speed, angle, spin))] the player could reply with, kept to the ones it has thrown: a spin of
    `played` [(speed, spin)] (curling.Match.player_shots) within `margin` m/s of its speeds; all when `played` has
    fewer than `least` throws or nothing is kept."""
    if len(played) < max(1, least):
        return shots
    spins = {sp for _, sp in played}
    lo, hi = min(v for v, _ in played) - margin, max(v for v, _ in played) + margin
    kept = [(k, s) for k, s in shots if s[2] in spins and lo <= s[0] <= hi]
    return kept or shots


def plan(sheet: C.Sheet, ctx: dict, fgz: bool, cfg: dict) -> dict:
    """The BOSS's shot: {"kind", "throw": (speed, angle, spin)} (curling.Match.opponent_throw)."""
    kd = sheet.kd
    stones = [(s["x"], s["y"], 0 if s["team"] == 1 else 1) for s in sheet.stones]     # builtin_players: 0 = mine
    k, left_me, left_opp = int(ctx["k"]), int(ctx["left_me"]), int(ctx["left_opp"])
    last = left_me == 1 and left_opp == 0
    one = []
    for kind, s in B.shots(stones, 0, fgz, last, kd):
        st1 = B.model_throw(stones, 0, s, fgz, kd)
        one.append((_value(st1, ctx, k + 1, cfg), kind, s, st1))
    if left_opp <= 0:
        best = max(one, key=lambda o: o[0])           # max() keeps the first of equal values
        return {"kind": best[1], "throw": best[2]}
    order = sorted(range(len(one)), key=lambda i: -one[i][0])   # sorted() keeps the first of equal values
    firsts, kinds = [], set()                           # the best of each kind first, then the best cfg["top"]
    for i in order:
        if one[i][1] not in kinds:
            firsts.append(i)
            kinds.add(one[i][1])
    pick = firsts + [i for i in order[:cfg.get("top", 6)] if i not in firsts]
    rfgz = k + 1 < C.FGZ_STONES
    rlast = left_opp == 1 and left_me == 1
    sig = (C.PLAYER_NOISE["speed"], C.PLAYER_NOISE["angle_deg"])
    budget = cfg.get("budget", 10 ** 9) - len(one)      # model throws left for the replies (deterministic)
    best, bv = None, -1e9
    for i in pick:
        _, kind, s, st1 = one[i]
        every = B.shots(st1, 1, rfgz, rlast, kd, "reply")
        replies = thrown(every, ctx.get("player_shots") or [], cfg.get("speed_margin", 0.0), cfg.get("min_reads", 1))
        w = cfg.get("unseen_weight", 0.0) if replies is not every else 0.0
        need = len(replies) + 2 + (len(every) + 2 if w else 0)
        if best is not None and need > budget:
            break
        budget -= need
        v = _reply(st1, replies, ctx, k + 1, rfgz, kd, cfg, sig)
        if w:                                           # the shots it has not thrown count with this weight
            v = (1.0 - w) * v + w * _reply(st1, every, ctx, k + 1, rfgz, kd, cfg, sig)
        if v > bv + 1e-9:
            best, bv = (kind, s), v
    return {"kind": best[0], "throw": best[1]}
