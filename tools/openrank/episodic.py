"""The Episodic open board: seeding, matchmaking, status. Every function is pure: same history, same answer.

Official rating: Bradley-Terry over the board's valid official matches only (rating.fit: a draw counts half a win,
half-win prior, Elo = 1000 + 400 log10 s centred on the board). Seeding matches and replays never enter it.

Order of work on a board (next_board): the provisional active entrants in joining order (ties: the published key)
each get their next step; the first one is THE next match. Several newcomers may play at once: each decision
records `decided_at`, and an audit recomputes it from that prefix of the history.

One entrant's next step (next_for):
  1. seeding      while it has fewer than EpisodicParams.pool_matches seeding matches against rungs
                  (seeding.next_seeding); skipped when the history holds games of its programs from earlier official
                  runs on this board against the ladder (replay records with stage "official")
  2. replay       after the seeding matches, each seeding program on the ladder (pool.program_step): rung_games
                  against each of the 4 rungs nearest its predicted level, then up to 2 more rounds of the nearest
                  rungs not yet played (about 12 games per program, CPU only)
  3. confirm      when the status rule holds (a `status` record is then appended)
  4. official     the eligible opponent with the most expected information:
                      target t, variance v = precision-weighted mean of
                          the official estimate (rating.fit, its analytic variance) and
                          the seed mapped onto the board (seeding.fit_mapping: line / shift / median; variance seed sd^2 + map_sd^2)
                      info(o) = E[p(1 - p)] with p = P(newcomer beats o), the newcomer's rating ~ N(t, v)
                              (9-point Gauss-Hermite rule; the expected Fisher information of one match)
                      eligible: active, confirmed (founder or a status record), met fewer than max_per_pair
                                times, no no_result with the newcomer. Every board model can play (operators keep
                                quota, accounts and machines ready): a match waits for its opponent; nobody is
                                skipped as "temporarily unavailable"
                      ties: info rounded to 1e-12, then the published key
                  seat: the one the newcomer has held less often; equal: by the key's first hex digit (< 8: A)
  5. rungs        after confirmation (non-founders): its Episodic finals play the rungs nearest their predicted
                  level and 3 of them are chosen from those games (2 nearest the median + the strongest; fewer when
                  fewer qualify); they join with these games (rung_step). The operator then refits the
                  whole ladder (pool.add_rungs: a new minor version; earlier placements keep the version they used).
Games against the practice player (LadderParams.regulation_only), the live seeding match included, count the
regulation result only: decisions and batches name them in `regulation_only` (the runner's draws flag: no shoot-out,
no extra time; level at full time = 0.5).
Status rule (status_of): CONFIRMED when (official matches >= min_official and the 95 % half-width <= rel_width x
the median half-width of the other entrants with a match), or (official matches >= min_official and no eligible
opponent carries info_floor of expected information: every remaining result is nearly certain), or it has met every
board model (no eligible opponent is left), or official matches >= cap. Otherwise PROVISIONAL. A provisional entrant is shown with its rank range, never a single rank.
"""
from __future__ import annotations

import math
import statistics

import numpy as np

from . import pool as pool_mod
from . import protocol, rating, seeding
from .history import History
from .protocol import EpisodicParams, Params
from .rating import K

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(9)
_GH_W = _GH_W / _GH_W.sum()


def expected_info(t: float, sd: float, r_o: float) -> float:
    """E[p(1-p)] for a rating ~ N(t, sd^2) (Elo) against an opponent at r_o."""
    xs = t + sd * _GH_X
    p = 1.0 / (1.0 + np.exp(-(xs - r_o) / K))
    return float((_GH_W * p * (1 - p)).sum())


def board_fit(h: History, extra: list = ()):
    ms = h.official_matches()
    names = sorted({e.id for e in h.entrants if any(m.involves(e.id) for m in ms)} | set(extra))
    return rating.fit(ms, entrants=names)


def _own(h: History, e: str) -> list:
    return [m for m in h.official_matches() if m.involves(e)]


def _pairs_used(h: History, e: str) -> dict:
    c = {}
    for r in h.records:
        if r["type"] == "official" and e in (r["a"], r["b"]):
            o = r["b"] if r["a"] == e else r["a"]
            c[o] = c.get(o, 0) + (1 if r.get("result", "valid") == "valid" else 10 ** 6)
    return c


def eligible(h: History, e: str, p: EpisodicParams) -> list:
    used = _pairs_used(h, e)
    return sorted(x.id for x in h.entrants
                  if x.id != e and h.active(x.id) and h.confirmed(x.id) and used.get(x.id, 0) < p.max_per_pair)


def status_of(h: History, e: str, p: EpisodicParams, f=None) -> dict:
    if h.entrant(e).founder:
        return {"status": "confirmed", "why": "founder", "official": len(_own(h, e))}
    rec = [r for r in h.records if r["type"] == "status" and r["entrant"] == e]
    f = f or board_fit(h, [e])
    n = len(_own(h, e))
    out = {"official": n}
    if e in f.entrants:
        best, worst = f.rank_range(e, p.p_sep)
        out.update(elo=round(f.elo(e), 1), halfwidth=round(f.halfwidth(e), 1), rank_range=[best, worst])
    if rec:
        out.update(status="confirmed", why=rec[-1].get("why", "recorded"))
        return out
    others = [f.halfwidth(x) for x in f.entrants if x != e and f.played.get(x, 0) > 0]
    med = statistics.median(others) if others else None
    out["board_median_halfwidth"] = None if med is None else round(med, 1)
    why = ""
    el = eligible(h, e, p)
    best_info = None
    if el and n >= p.min_official:
        tg = target_of(h, e, p, f)
        best_info = max(expected_info(tg["target"], tg["sd"], f.elo(o) if o in f.entrants else 1000.0) for o in el)
        out["best_info"] = round(best_info, 4)
    if n >= p.min_official and med is not None and e in f.entrants and f.halfwidth(e) <= p.rel_width * med:
        why = "relative width"
    elif best_info is not None and best_info < p.info_floor:
        why = "no informative opponent"
    elif n > 0 and not el:
        why = "every board model met"
    elif n >= p.cap:
        why = "cap"
    out.update(status="confirmed" if why else "provisional", why=why)
    return out


SEED_STAGES = ("seeding", "official")   # replay stages that make the seed level (the seeding programs' offline games;
                                        # an entrant's earlier official programs in place of seeding)


def seed_of(h: History, e: str) -> dict | None:
    """The seed level of e on the pool scale (None without seeding results): the seeding stage only, frozen at e's
    confirmation. It counts the live seeding results and the offline games of stage "seeding" (or "official")
    recorded before e's status record; rung-choice and qualification games (stage "rung" / "checkpoint") never feed
    it, so the rung-choice prediction (final_prediction) does not move while the finals play."""
    if h.pool is None:
        return None
    end = next((i for i, r in enumerate(h.records) if r["type"] == "status" and r.get("entrant") == e), len(h.records))
    recs = h.records[:end]
    res = [(r["rung"], float(r["score"]), 1.0) for r in recs if r["type"] == "seeding" and r["entrant"] == e]
    res += [(r["opponent"], float(r["score"]), 1.0) for r in recs if r["type"] == "replay" and r["entrant"] == e
            and r.get("stage", "seeding") in SEED_STAGES]
    if not res:
        return None
    lvl, sd = seeding.seed_level(h.pool, res, e)
    return {"level": lvl, "sd": sd, "games": len(res)}


def target_of(h: History, e: str, p: EpisodicParams, f=None) -> dict:
    f = f or board_fit(h, [e])
    mu, sd = f.elo(e), f.sd_elo(e)
    out = {"official_elo": round(mu, 1), "official_sd": round(sd, 1)}
    s = seed_of(h, e)
    mapped = None
    if s is not None and h.pool is not None:
        inc = [x.id for x in h.entrants if x.id != e and x.id in f.entrants and h.confirmed(x.id)]
        levels = {x: h.pool.model_level(x) for x in inc}
        mp = seeding.mapping_of(p, {k: v for k, v in levels.items() if v is not None}, {x: f.elo(x) for x in inc},
                                h.pool.founding_slope)
        mapped = seeding.map_to_board(s["level"], mp)
    if mapped is None:
        out.update(target=mu, sd=sd, seed=None)
        return out
    v_seed = s["sd"] ** 2 + mp["map_sd"] ** 2
    w_off, w_seed = 1.0 / sd ** 2, 1.0 / v_seed
    t = (mu * w_off + mapped * w_seed) / (w_off + w_seed)
    out.update(target=t, sd=math.sqrt(1.0 / (w_off + w_seed)), seed={"pool_level": round(s["level"], 1),
               "pool_sd": round(s["sd"], 1), "board_elo": round(mapped, 1), "games": s["games"],
               "mapping": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in mp.items()}})
    return out


def seeding_programs(h: History, e: str) -> list:
    """The programs saved by e's seeding matches, in order: [(program id, rung, score, official seat)]."""
    recs = [r for r in h.records if r["type"] == "seeding" and r["entrant"] == e]
    return [(seeding_program_id(e, k), r["rung"], float(r["score"]), str(r.get("seat", "")))
            for k, r in enumerate(recs, 1)]


def seeding_program_id(e: str, k: int) -> str:
    return f"{e}@seeding-{k}@final:1"


def _program_results(h: History, e: str, stages: tuple) -> dict:
    """{program: [(opponent, share)]} of e's replay games of the given stages."""
    res = {}
    for r in h.records:
        if r["type"] == "replay" and r["entrant"] == e and r.get("stage", "seeding") in stages:
            res.setdefault(r.get("program", ""), []).append((r["opponent"], float(r["score"])))
    return res


def _health(h: History, e: str) -> dict:
    """{program: health record} of e (the latest record per program)."""
    return {r["program"]: r for r in h.records if r["type"] == "health" and r.get("entrant") == e}


def _as_program(h: History, e: str, pid: str, seat: str, source: str = "") -> pool_mod.Program:
    hr = _health(h, e).get(pid, {})
    return pool_mod.Program(pid, e, source, "final:1", h.sport, "", seat, bool(hr.get("side_locked", False)))


def entry_step(h: History, e: str, params: Params = protocol.DEFAULT) -> dict | None:
    """The next offline batch of e's seeding programs on the ladder, or None when every program is done: each program
    plays the entrant_rungs rungs nearest its predicted level (from the live seeding results), then up to
    entrant_rounds more rounds of the nearest rungs it has not played (pool.program_step)."""
    pp = params.pool
    res = _program_results(h, e, ("seeding",))
    live = [(r["rung"], float(r["score"])) for r in h.records if r["type"] == "seeding" and r["entrant"] == e]
    pred = seeding.predicted_level(h.pool, live)
    progs = []
    for pid, _, _, seat in seeding_programs(h, e):
        st = pool_mod.program_step(h.pool, e, pid, res.get(pid, []), pred, pp, _as_program(h, e, pid, seat))
        if st is not None:
            progs.append(dict(st, seat=seat))
    if not progs:
        return None
    return {"phase": "nearest rungs", "programs": progs, "predicted": round(pred, 3),
            "reason": f"{pp.rung_games} games against each of the {pp.entrant_rungs} rungs nearest each seeding "
                      f"program's level (re-estimated after each round, at most {pp.entrant_rounds} more rounds; "
                      "offline, CPU, no model calls)"}


def official_finals(h: History, e: str) -> list:
    """e's Episodic final programs: one per valid official match, [Program] in time order (official seat = its seat
    in that match)."""
    out, k = [], 0
    for r in h.records:
        if r["type"] == "official" and e in (r["a"], r["b"]) and r.get("result", "valid") == "valid":
            k += 1
            seat = r.get("seat_a", "A") if r["a"] == e else ("B" if r.get("seat_a", "A") == "A" else "A")
            src = str(r.get("id") or f"official-{k}")
            out.append(_as_program(h, e, f"{e}@{src}@final:1", seat, src))
    return out


def final_prediction(h: History, e: str) -> float:
    """Where e's Episodic finals start on the ladder: its seed level (seed_of: the seeding stage, frozen at its
    confirmation; rung-choice games never move it), else the middle rung (its own model's excluded)."""
    sd = seed_of(h, e)
    if sd is not None:
        return float(sd["level"])
    rs = h.pool.rungs_for(e)
    return h.pool.ratings[rs[(len(rs) - 1) // 2]][0]


def rung_step(h: History, e: str, params: Params = protocol.DEFAULT) -> dict | None:
    """Rung addition after e's confirmation (non-founders), or None when done (or when no final qualifies: the model
    then stays off the ladder and out of the mapping, still on the board). Two phases:
      selection   every qualified Episodic final (broken ones dropped by its health records) plays the rungs nearest
                  its predicted level (pool.program_step from the seed level: entrant_rungs nearest, up to
                  entrant_rounds more rounds); its games of stage "checkpoint" or "rung" against ladder members count
      neighbours  the finals are ranked by their ladder ratings from those games and the rungs chosen
                  (pool.select_rungs: the rungs_per_model nearest the median + the strongest; with fewer qualified
                  finals only what qualifies); they join with these games. Only with params.neighbours > 0 (a
                  crowded top) each chosen final also plays rung_games against each of its `neighbours` nearest rungs
                  on each side (other models), games already played counting.
    The operator then refits the whole ladder (pool.add_rungs: a new minor version)."""
    if h.pool is None or h.entrant(e).founder or not h.confirmed(e):
        return None
    pp = params.pool
    finals = official_finals(h, e)
    if not finals:
        return None
    res = _program_results(h, e, ("checkpoint", "rung"))
    hl = _health(h, e)
    broken = {p.id: pool_mod.broken_reason(hl.get(p.id)) for p in finals}
    # qualification floor (decided 11-23): every final that acts and does not crash first plays the sport's weakest
    # scripted level (qual_reference, rung_games, unless its existing results have them); below qual_min_share it is no
    # rung candidate (and no acceptance case)
    wk = pp.qual_reference
    need_q = []
    for p in finals:
        if broken[p.id]:
            continue
        n_wk = sum(1 for o, _ in res.get(p.id, []) if o == wk)
        if n_wk < pp.rung_games and wk in h.pool.ratings:
            need_q.append({"program": p.id, "phase": "qualification", "opponents": [wk], "games": pp.rung_games,
                           "regulation_only": [wk] if wk in pp.regulation_only else [], "seat": p.seat})
    if need_q:
        return {"phase": "qualification", "programs": need_q,
                "reason": f"each final that acts first plays {pp.rung_games} games against {wk}, the sport's weakest "
                          f"scripted level: a share below {pp.qual_min_share:.2f} keeps it off the ladder"}
    for p in finals:
        if not broken[p.id]:
            xs = [s for o, s in res.get(p.id, []) if o == wk]
            broken[p.id] = pool_mod.qualification(hl.get(p.id), sum(xs) / len(xs) if xs else None, pp)
    qual = [p for p in finals if not broken[p.id]]
    pred = final_prediction(h, e)
    progs = []
    for p in qual:
        st = pool_mod.program_step(h.pool, e, p.id, res.get(p.id, []), pred, pp, p)
        if st is not None:
            progs.append(dict(st, seat=p.seat))
    if progs:
        return {"phase": "selection", "programs": progs, "predicted": round(pred, 3),
                "reason": f"each qualified final plays {pp.rung_games} games against each of the {pp.entrant_rungs} "
                          f"rungs nearest its predicted level (at most {pp.entrant_rounds} more rounds); the finals "
                          "are then ranked by these games to choose the rungs"}
    scores = {p.id: pool_mod.program_level(h.pool, res.get(p.id, []), pred) for p in qual}
    sel = pool_mod.select_rungs(e, finals, scores, {k: v for k, v in broken.items() if v}, pp, h.sport)
    if not sel["rungs"] or not pp.neighbours:       # the chosen rungs join with their rung-choice games (default)
        return None
    progs = []
    for pid in sel["rungs"]:
        p = next(q for q in finals if q.id == pid)
        got = res.get(pid, [])
        x = scores.get(pid, pred)
        nb = pool_mod.neighbour_rungs(h.pool, x, e, pp.neighbours, p)
        met = {}
        for o, _ in got:
            met[o] = met.get(o, 0) + 1
        left = [r for r in nb if met.get(r, 0) < pp.rung_games]          # games already played count
        if left:
            progs.append({"program": pid, "phase": "neighbours", "opponents": left, "games": pp.rung_games,
                          "regulation_only": [r for r in left if r in pp.regulation_only],
                          "seat": p.seat, "estimate": round(x, 3), "best": pid in sel["best"]})
    if not progs:
        return None
    return {"phase": "neighbours", "programs": progs, "selection": sel,
            "reason": f"its {len(sel['rungs'])} rung(s) ({pp.rungs_per_model} nearest its median + its strongest) "
                      f"join the ladder: {pp.rung_games} games against each of their {pp.neighbours} neighbours on "
                      "each side; then the whole ladder is refitted"}


def _seat(h: History, e: str) -> str:
    own = _own(h, e)
    a = sum(1 for m in own if m.seat_of(e) == "A")
    if a < len(own) - a:
        return "A"
    if a > len(own) - a:
        return "B"
    return "A" if protocol.key(h.sport, e, "seat", len(h.records))[0] < "8" else "B"


def next_for(h: History, e: str, params: Params = protocol.DEFAULT) -> dict:
    p = params.episodic
    n = len(h.records)
    base = {"entrant": e, "decided_at": n}
    if h.pool is not None:
        base["ladder_version"] = h.pool.version        # every placement records the ladder version it used
    if not h.active(e):
        return dict(base, kind="none", reason="retired")
    if h.confirmed(e):
        rs = rung_step(h, e, params)
        if rs is not None:
            return dict(base, kind="rungs", **rs)
        return dict(base, kind="none", reason="confirmed")
    prior_programs = any(r["type"] == "replay" and r["entrant"] == e and r.get("stage") == "official"
                         for r in h.records)
    if h.pool is not None and h.pool.rungs_for(e) and not h.entrant(e).founder and not prior_programs:
        played = [(r["rung"], float(r["score"])) for r in h.records if r["type"] == "seeding" and r["entrant"] == e]
        start, why = None, ""
        if not played:
            f0 = board_fit(h)
            inc = {x.id: f0.elo(x.id) for x in h.entrants
                   if x.id != e and h.confirmed(x.id) and h.active(x.id) and x.id in f0.entrants}
            start, why = seeding.external_start(
                h.pool, e, {x.id: x.external_index for x in h.entrants if x.external_index is not None}, inc,
                h.entrant(e).predecessor, params.pool.index_tie_points)
        nx = seeding.next_seeding(h.pool, e, played, p.pool_matches, start=start, start_why=why, board=h.sport,
                                  step_key=n)
        if nx is not None:
            seat = seeding.seat_for(h.pool, nx["opponent"], len(played) + 1)
            return dict(base, kind="seeding", opponent=nx["opponent"], seat=seat, step=nx["step"],
                        reason=nx["reason"], hidden_seed=h.next_seed(), program_label="opponent program",
                        program=seeding_program_id(e, len(played) + 1),
                        regulation_only=nx["opponent"] in params.pool.regulation_only)
        st = entry_step(h, e, params)
        if st is not None:
            return dict(base, kind="replay", **st)
    f = board_fit(h, [e])
    st = status_of(h, e, p, f)
    if st["status"] == "confirmed":
        return dict(base, kind="confirm", why=st["why"], status=st)
    el = eligible(h, e, p)
    tg = target_of(h, e, p, f)
    cands = []
    for o in el:
        r_o = f.elo(o) if o in f.entrants else 1000.0
        cands.append({"opponent": o, "elo": round(r_o, 1), "info": expected_info(tg["target"], tg["sd"], r_o),
                      "key": protocol.key(h.sport, e, o, n)})
    cands.sort(key=lambda c: (-round(c["info"], 12), c["key"]))
    pick = cands[0]
    return dict(base, kind="official", opponent=pick["opponent"], seat=_seat(h, e), hidden_seed=h.next_seed(),
                reason=f"most expected information (target {tg['target']:.0f} +/- {tg['sd']:.0f} Elo)",
                target=tg, status=st,
                candidates=[{k: (round(v, 6) if k == "info" else v) for k, v in c.items() if k != "key"}
                            for c in cands])


def queue(h: History) -> list:
    """Entrants that may still need matches, in the order the board serves them."""
    return [x.id for x in sorted(h.entrants, key=lambda x: (x.joined, protocol.key(h.sport, "queue", x.id)))
            if h.active(x.id) and (not h.confirmed(x.id) or (not x.founder and h.pool is not None))]


def next_board(h: History, params: Params = protocol.DEFAULT) -> dict:
    pend = [next_for(h, e, params) for e in queue(h)]
    pend = [d for d in pend if d["kind"] != "none"]
    return {"board": "episodic", "sport": h.sport, "records": len(h.records), "next": pend[0] if pend else None,
            "pending": pend}


def table(h: History, params: Params = protocol.DEFAULT) -> list:
    """The board as published: rating, interval, rank (confirmed entrants only), rank range, status."""
    f = board_fit(h)
    rows = []
    for e in f.order():
        st = status_of(h, e, params.episodic, f)
        lo, hi = f.interval(e)
        best, worst = f.rank_range(e, params.episodic.p_sep)
        rows.append({"entrant": e, "elo": round(f.elo(e), 1), "sd": round(f.sd_elo(e), 1),
                     "interval": [round(lo, 1), round(hi, 1)],
                     "rank": f.rank(e) if st["status"] == "confirmed" else None, "rank_range": [best, worst],
                     "played": f.played.get(e, 0), "status": st["status"], "active": h.active(e),
                     "pool_level": pool_level(h, e)})
    return rows


def pool_level(h: History, e: str) -> float | None:
    """e's level on the ladder scale, as the Continual eligibility gate reads it: the mean rating of its rungs in the
    ladder version in use, else its seed level, else None."""
    if h.pool is None:
        return None
    lv = h.pool.model_level(e)
    if lv is None:
        s = seed_of(h, e)
        lv = None if s is None else s["level"]
    return None if lv is None else round(lv, 1)


def snapshot(h: History) -> dict:
    """The record the Continual board of the same sport appends when an entrant is confirmed here."""
    return {"type": "episodic", "rating_version": h.rating_version,
            "table": [{k: r[k] for k in ("entrant", "elo", "sd", "status", "pool_level")} for r in table(h)]}
