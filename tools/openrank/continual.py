"""The Continual open board: official head-to-head series, series rating, eligibility after Episodic, status.

UNIT. An official series is K = `series_len` matches (K = 7, odd) between two live agents. Both start the series from the defined
initial state (a fresh workspace with the sport's release kit) and keep their own workspace from match to match
inside the series; both revise their systems between matches under the same budget and receive the same
information (the verdict, the match statistics and the replay of the match just played). Match k uses the next seed
the board draws. SEATS: seats alternate match by match; the side in seat A for match 1 also holds it in matches 3,
5 and 7, so it has one A seat more (4 A, 3 B). The newcomer (entrant `a`) takes seat A in match 1 of its 1st, 3rd, ...
series on the board and seat B in match 1 of its 2nd, 4th, ... series, so two series give it 7 A and 7 B; in a
founding series the first entrant of the pair starts in A.

SERIES SCORE of a: s = sum_k w_k r_k / sum_k w_k over the valid matches (r_k = 1 / 0.5 / 0). The protocol uses
w_k = 1 ("flat": the share of the series' points); "linear" (w_k = k) and "late" (second half only) are kept for
analysis. A series counts when at least K - 1 of its matches are valid (otherwise it is void and replayed from
the fresh state). A level result the sport leaves level counts half; a series whose share is exactly 0.5 (for
example 3 wins, 1 draw, 3 losses) stays level: no tie-break.

RATING. Bradley-Terry over series (rating.fit_comparisons): each series is one comparison (a, b, s, w) with
w = discount x n_eff, n_eff = (sum w_k)^2 / sum w_k^2 (the information of a weighted mean of L results), and
`discount` for the dependence between matches of one series (both sides learn, so results are not independent).
Same scale and prior as the Episodic board (half-win prior, centred, Elo).

ELIGIBILITY (after Episodic). The Continual history carries the sport's Episodic table as published (record type
"episodic", appended whenever an entrant is confirmed there). A non-founder is eligible once its Episodic status is
confirmed and its ladder level (the `pool_level` of its Episodic row: the mean rating of its rungs, else its seed
level) is at least the gate: the pool rating of the reference `gate_reference` (L1, the lowest
scripted level) in the ladder version in use, plus `gate_margin_elo`. Otherwise it is listed as "waiting for Episodic
confirmation" or "below the Continual gate". There is no calibration series. FOUNDING: the eligible entrants,
strongest first, in the plan `founding` (founding_plan).

NEXT SERIES. Eligible opponents: active, confirmed, no series with the newcomer in this rating version. Most expected
information (episodic.expected_info) at the target = precision-weighted mean of the series-rating estimate and the
newcomer's Episodic board rating mapped onto this board (seeding.fit_mapping over the incumbents that have both an
Episodic rating and a series rating: a line with >= 4 of them, else a shift; variance = Episodic sd^2 + map_sd^2). Before its first series the series
estimate is only the prior, so the Episodic rating chooses the first opponent; every series result then moves the
target. At least `min_series` series against different opponents; then until the status rule holds.

PUBLISHED BESIDE THE RATING (never in it): the per-match curve of every series, the cross-play of the saved versions
(crossplay_plan) and the transfer test: the series' final programs, measured against the ladder (the references and
the rungs nearest them, never the series opponent's rungs; series_final_level). They never join the ladder.
"""
from __future__ import annotations

import math
import statistics

from . import protocol, rating, seeding
from .episodic import expected_info
from .history import History
from .protocol import ContinualParams, Params


def weights(L: int, mode: str) -> list:
    if mode == "linear":
        return [float(k) for k in range(1, L + 1)]
    if mode == "flat":
        return [1.0] * L
    if mode == "late":
        return [1.0 if k > L / 2 else 0.0 for k in range(1, L + 1)]
    raise ValueError(f"unknown weights {mode!r}")


def series_score(results: dict, L: int, mode: str) -> tuple:
    """results {k: r of a} -> (s, n_eff). Missing k are skipped."""
    w = weights(L, mode)
    ks = sorted(k for k in results if 1 <= k <= L and w[k - 1] > 0)
    sw = sum(w[k - 1] for k in ks)
    if sw == 0:
        raise ValueError("no weighted match in the series")
    s = sum(w[k - 1] * results[k] for k in ks) / sw
    n_eff = sw ** 2 / sum(w[k - 1] ** 2 for k in ks)
    return s, n_eff


def _flip(seat: str) -> str:
    return "B" if seat == "A" else "A"


def series_of(h: History) -> dict:
    """{series id: {"a", "b", "results": {k: score_a}, "seats": {k: seat_a}, "no_result": n, "start": seat of a in
    match 1}} in first-record order."""
    out = {}
    for r in h.records:
        if r["type"] != "series":
            continue
        if r["series"] not in out:
            k0, s0 = int(r["k"]), r.get("seat_a", "A")
            out[r["series"]] = {"a": r["a"], "b": r["b"], "results": {}, "seats": {}, "no_result": 0,
                                "start": s0 if k0 % 2 == 1 else _flip(s0)}
        s = out[r["series"]]
        if (s["a"], s["b"]) != (r["a"], r["b"]):
            raise ValueError(f"series {r['series']}: entrants change between records")
        k = int(r["k"])
        if r.get("result", "valid") == "valid":
            s["results"][k] = float(r["score_a"])
            s["seats"][k] = r.get("seat_a", "A")
        else:
            s["no_result"] += 1
    return out


def _done(s: dict, L: int) -> bool:
    return len(s["results"]) + s["no_result"] >= L


def comparisons(h: History, p: ContinualParams) -> list:
    out = []
    for sid, s in series_of(h).items():
        if _done(s, p.series_len) and len(s["results"]) >= p.series_len - 1:
            sc, ne = series_score(s["results"], p.series_len, p.weights)
            out.append((s["a"], s["b"], sc, p.discount * ne))
    return out


def board_fit(h: History, p: ContinualParams, extra: list = ()):
    comps = comparisons(h, p)
    names = sorted({x for c in comps for x in (c[0], c[1])} | set(extra))
    return rating.fit_comparisons(comps, entrants=names)


def _opponents(h: History, e: str) -> list:
    return sorted({(s["b"] if s["a"] == e else s["a"]) for s in series_of(h).values() if e in (s["a"], s["b"])})


def eligible(h: History, e: str) -> list:
    met = set(_opponents(h, e))
    return sorted(x.id for x in h.entrants if x.id != e and h.active(x.id) and h.confirmed(x.id) and x.id not in met)


def status_of(h: History, e: str, p: ContinualParams, f=None) -> dict:
    done = [s for s in series_of(h).values() if e in (s["a"], s["b"]) and _done(s, p.series_len)]
    opps = {(s["b"] if s["a"] == e else s["a"]) for s in done}
    if h.entrant(e).founder:
        return {"status": "confirmed", "why": "founder", "series": len(done), "opponents": len(opps)}
    rec = [r for r in h.records if r["type"] == "status" and r["entrant"] == e]
    f = f or board_fit(h, p, [e])
    out = {"series": len(done), "opponents": len(opps)}
    if e in f.entrants:
        out.update(elo=round(f.elo(e), 1), halfwidth=round(f.halfwidth(e), 1),
                   rank_range=list(f.rank_range(e, p.p_sep)))
    if rec:
        out.update(status="confirmed", why=rec[-1].get("why", "recorded"))
        return out
    others = [f.halfwidth(x) for x in f.entrants if x != e and f.played.get(x, 0) > 0]
    med = statistics.median(others) if others else None
    in_progress = any(e in (s["a"], s["b"]) and not _done(s, p.series_len) for s in series_of(h).values())
    why = ""
    if not in_progress:
        if len(opps) >= p.min_series and med is not None and f.halfwidth(e) <= p.rel_width * med:
            why = "relative width"
        elif len(done) >= p.max_series:
            why = "cap"
        elif done and not eligible(h, e):
            why = "every board model met"
    out.update(status="confirmed" if why else "provisional", why=why)
    return out


def series_final_level(h: History, e: str) -> float | None:
    """The transfer test: mean pool level of e's final programs of official series, from their offline replays
    (stage 'series') against the ladder (never the series opponent's rungs, never e's own)."""
    if h.pool is None:
        return None
    by = {}
    for r in h.records:
        if r["type"] == "replay" and r["entrant"] == e and r.get("stage") == "series":
            by.setdefault(r["program"], []).append((r["opponent"], float(r["score"]), 1.0))
    lv = [seeding.seed_level(h.pool, v, e)[0] for _, v in sorted(by.items()) if v]
    return sum(lv) / len(lv) if lv else None


def target_of(h: History, e: str, p: ContinualParams, f=None) -> dict:
    f = f or board_fit(h, p, [e])
    mu, sd = f.elo(e), f.sd_elo(e)
    out = {"series_elo": round(mu, 1), "series_sd": round(sd, 1)}
    rows = h.episodic_rows()
    me = rows.get(e)
    mapped = None
    if me is not None and me.get("elo") is not None:
        inc = [x.id for x in h.entrants if x.id != e and x.id in f.entrants and h.confirmed(x.id)
               and rows.get(x.id, {}).get("elo") is not None]
        mp = seeding.mapping_of(p, {x: float(rows[x]["elo"]) for x in inc}, {x: f.elo(x) for x in inc})
        mapped = seeding.map_to_board(float(me["elo"]), mp)
    if mapped is None:
        out.update(target=mu, sd=sd, episodic=None)
        return out
    v2 = float(me.get("sd") or 0.0) ** 2 + mp["map_sd"] ** 2
    w1, w2 = 1 / sd ** 2, 1 / v2
    out.update(target=(mu * w1 + mapped * w2) / (w1 + w2), sd=math.sqrt(1 / (w1 + w2)),
               episodic={"elo": float(me["elo"]), "sd": float(me.get("sd") or 0.0), "board_elo": round(mapped, 1)})
    return out


def next_for(h: History, e: str, params: Params = protocol.DEFAULT) -> dict:
    p = params.continual
    n = len(h.records)
    base = {"entrant": e, "decided_at": n}
    if not h.active(e):
        return dict(base, kind="none", reason="retired")
    # a series in progress always goes first
    for sid, s in series_of(h).items():
        if e in (s["a"], s["b"]) and not _done(s, p.series_len):
            k = 1 + len(s["results"]) + s["no_result"]
            return dict(base, kind="series", series=sid, a=s["a"], b=s["b"], k=k,
                        seat_a=s["start"] if k % 2 == 1 else _flip(s["start"]),
                        hidden_seed=h.next_seed(), reason=f"match {k} of {p.series_len} of a started series")
    if h.confirmed(e):
        return dict(base, kind="none", reason="confirmed")
    if not h.entrant(e).founder:
        gt = passes_gate(h, e, p)
        if gt["passes"] is None:
            return dict(base, kind="none", reason="not yet eligible: " + gt["why"], gate=gt)
        if not gt["passes"]:
            return dict(base, kind="none", reason="below the Continual gate: " + gt["why"], gate=gt)
    f = board_fit(h, p, [e])
    st = status_of(h, e, p, f)
    if st["status"] == "confirmed":
        return dict(base, kind="confirm", why=st["why"], status=st)
    el = eligible(h, e)
    if not el:
        return dict(base, kind="none", reason="no eligible opponent")
    tg = target_of(h, e, p, f)
    cands = []
    for o in el:
        r_o = f.elo(o) if o in f.entrants else 1000.0
        cands.append({"opponent": o, "elo": round(r_o, 1), "info": expected_info(tg["target"], tg["sd"], r_o),
                      "distance": abs(r_o - tg["target"]), "key": protocol.key(h.sport, e, o, n)})
    # decided 11-23: a newcomer plays one series against each of its 2 nearest Continual models (nearest to its target)
    cands.sort(key=lambda c: (round(c["distance"], 9), c["key"]))
    sid = f"S{len(series_of(h)) + 1}"
    earlier = sum(1 for x in series_of(h).values() if e in (x["a"], x["b"]))
    return dict(base, kind="series", series=sid, a=e, b=cands[0]["opponent"], k=1,
                seat_a="A" if earlier % 2 == 0 else "B",
                hidden_seed=h.next_seed(), workspace="both sides start fresh",
                reason=f"new series: the nearest Continual model not yet met (target {tg['target']:.0f} +/- {tg['sd']:.0f})",
                target=tg, status=st,
                candidates=[{k: (round(v, 6) if k in ("info", "distance") else v) for k, v in c.items() if k != "key"}
                            for c in cands])


def queue(h: History) -> list:
    return [x.id for x in sorted(h.entrants, key=lambda x: (x.joined, protocol.key(h.sport, "queue", x.id)))
            if h.active(x.id)]


def next_board(h: History, params: Params = protocol.DEFAULT) -> dict:
    pend = [next_for(h, e, params) for e in queue(h)]
    pend = [d for d in pend if d["kind"] != "none"]
    seen, uniq = set(), []
    for d in pend:                                  # a started series appears once (for both of its entrants)
        k = (d.get("series"), d.get("k")) if d["kind"] == "series" and d.get("k", 1) > 1 else (id(d),)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(d)
    return {"board": "continual", "sport": h.sport, "records": len(h.records), "next": uniq[0] if uniq else None,
            "pending": uniq}


def founding_plan(order: list, scheme="skip2") -> list:
    """Founding series of a cohort ordered strongest first.
        "chain"  (i, i+1): N - 1 series, connected
        "cycle"  the chain plus (last, first) when N >= 3: N series, 2-connected (3 founders: a triangle)
        "skip2"  (i, i+1) and (i, i+2): 2N - 3 series, 2-connected
        "all"    every pair: N (N - 1) / 2 series
    An integer scheme k means every entrant against the next k below it (1 = "chain", 2 = "skip2")."""
    n = len(order)
    if isinstance(scheme, int):
        return [(order[i], order[i + d]) for i in range(n) for d in range(1, scheme + 1) if i + d < n]
    if scheme == "chain":
        return founding_plan(order, 1)
    if scheme == "skip2":
        return founding_plan(order, 2)
    if scheme == "cycle":
        return founding_plan(order, 1) + ([(order[-1], order[0])] if n >= 3 else [])
    if scheme == "all":
        return [(order[i], order[j]) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(f"unknown founding scheme {scheme!r}")


def gate_value(h: History, p: ContinualParams) -> float | None:
    """The Continual entry gate on the pool scale (None when the pool has no such reference: no gate)."""
    if h.pool is None or p.gate_reference not in h.pool.ratings:
        return None
    return h.pool.ratings[p.gate_reference][0] + p.gate_margin_elo


def gate_level(h: History, e: str) -> tuple:
    """(level, source) used by the gate: the pool level published with e's Episodic row, else the mean rating of
    its rungs in the ladder, else (None, "")."""
    row = h.episodic_rows().get(e) or {}
    if row.get("pool_level") is not None:
        return float(row["pool_level"]), "pool level from the Episodic board"
    if h.pool is not None:
        lv = h.pool.model_level(e)
        if lv is not None:
            return lv, "ladder level of its rungs"
    return None, ""


def passes_gate(h: History, e: str, p: ContinualParams) -> dict:
    """Eligibility of a non-founder: Episodic status confirmed (latest Episodic table in the history) and pool level
    at or above the gate. passes: True / False / None (not yet decidable: Episodic not confirmed, or no level)."""
    rows = h.episodic_rows()
    row = rows.get(e)
    g = gate_value(h, p)
    if row is None or row.get("status") != "confirmed":
        return {"passes": None, "gate": None if g is None else round(g, 1), "level": None,
                "why": "waiting for Episodic confirmation (Continual entry comes after the Episodic board)"}
    rank = episodic_rank(rows, e)
    if rank is not None and rank > p.entry_top:          # decided 11-23: only the Episodic top models enter
        return {"passes": False, "gate": None if g is None else round(g, 1), "level": None, "episodic_rank": rank,
                "why": f"did not enter: Episodic rank {rank} is outside the top {p.entry_top}"}
    lv, src = gate_level(h, e)
    if g is None:
        return {"passes": True, "gate": None, "level": lv, "why": "Episodic confirmed; no gate (the pool has no gate reference)"}
    if lv is None:
        return {"passes": None, "gate": round(g, 1), "level": None, "why": "Episodic confirmed; no pool level yet"}
    ok = lv >= g
    return {"passes": ok, "gate": round(g, 1), "level": round(lv, 1),
            "why": f"Episodic confirmed; {src} {lv:.0f} {'>=' if ok else '<'} gate {g:.0f} ({p.gate_reference}"
                   f"{' + %.0f' % p.gate_margin_elo if p.gate_margin_elo else ''})"}


def episodic_rank(rows: dict, e: str) -> int | None:
    """e's rank on the Episodic table as published (1 + the confirmed rows rated higher), None without a rating."""
    me = rows.get(e) or {}
    if me.get("elo") is None:
        return None
    return 1 + sum(1 for k, r in rows.items() if k != e and r.get("status") == "confirmed" and r.get("elo") is not None
                   and round(float(r["elo"]), 1) > round(float(me["elo"]), 1))


def founding_top(rows: dict, p: ContinualParams = ContinualParams(), board: str = "") -> list:
    """The Continual founders (decided 11-23): the top `founders_top` confirmed models of the Episodic table as
    published once pending entrants are confirmed, strongest first (ties: the published key); they play the founding
    plan (a triangle for 3). Every lower model did not enter."""
    ok = [e for e, r in rows.items() if r.get("status") == "confirmed" and r.get("elo") is not None]
    ok.sort(key=lambda e: (-round(float(rows[e]["elo"]), 9), protocol.key(board, "founding", e)))
    return ok[:p.founders_top]


def founding_cohort(levels: dict, gate: float | None, board: str = "") -> list:
    """Founders strongest first: the entrants whose level passes the gate (ties: the published key)."""
    ok = [e for e, v in levels.items() if v is not None and (gate is None or v >= gate)]
    return sorted(ok, key=lambda e: (-round(levels[e], 9), protocol.key(board, "founding", e)))


def crossplay_checkpoints(p: ContinualParams = ContinualParams()) -> list:
    return [c.replace("{K}", str(p.series_len)) for c in p.crossplay_checkpoints]


def crossplay_plan(series_id: str, a: str, b: str, p: ContinualParams = ContinualParams(), units: list | None = None) -> list:
    """Offline cross-play of the saved versions of one series: every checkpoint of a x every checkpoint of b x unit x
    seat (CPU, no model calls; 3 x 3 x 3 x 2 = 54 games, for any K)."""
    units = units or [f"u{i}" for i in range(p.crossplay_units)]
    cps = crossplay_checkpoints(p)
    jobs = []
    for ca in cps:
        for cb in cps:
            for u in units:
                for seat in ("A", "B"):
                    jobs.append({"series": series_id, "a": f"{a}@{ca}", "b": f"{b}@{cb}", "unit": u, "seat_a": seat})
    return jobs


def table(h: History, params: Params = protocol.DEFAULT) -> list:
    p = params.continual
    f = board_fit(h, p)
    rows = []
    for e in f.order():
        st = status_of(h, e, p, f)
        lo, hi = f.interval(e)
        tl = series_final_level(h, e)
        rows.append({"entrant": e, "elo": round(f.elo(e), 1), "interval": [round(lo, 1), round(hi, 1)],
                     "rank": f.rank(e) if st["status"] == "confirmed" else None,
                     "rank_range": list(f.rank_range(e, p.p_sep)), "series": st.get("series"),
                     "status": st["status"], "transfer_level": None if tl is None else round(tl, 1)})
    for x in h.entrants:
        if x.id in f.entrants:
            continue
        gt = passes_gate(h, x.id, p)
        rows.append({"entrant": x.id, "elo": None, "interval": None, "rank": None, "rank_range": None, "series": 0,
                     "status": "below the Continual gate" if gt["passes"] is False else (
                         "eligible, no series yet" if gt["passes"] else "waiting for Episodic confirmation"),
                     "gate": gt})
    return rows


def matrix(h: History, p: ContinualParams = ContinualParams()) -> list:
    """Every completed series: both entrants, the score, per-match results (the published series matrix)."""
    out = []
    for sid, s in series_of(h).items():
        if _done(s, p.series_len) and s["results"]:
            sc, ne = series_score(s["results"], p.series_len, p.weights)
            out.append({"series": sid, "a": s["a"], "b": s["b"], "score_a": round(sc, 4),
                        "results_a": [s["results"].get(k) for k in range(1, p.series_len + 1)]})
    return out


def cycles(h: History, p: ContinualParams = ContinualParams(), margin: float = 0.1) -> list:
    """Non-transitive triples among completed series: a beat b, b beat c, c beat a, each by more than margin."""
    beat = {}
    for row in matrix(h, p):
        if row["score_a"] > 0.5 + margin:
            beat[(row["a"], row["b"])] = True
        elif row["score_a"] < 0.5 - margin:
            beat[(row["b"], row["a"])] = True
    names = sorted({x for k in beat for x in k})
    out = []
    for i, a in enumerate(names):
        for b in names:
            for c in names:
                if len({a, b, c}) == 3 and a == min(a, b, c) and beat.get((a, b)) and beat.get((b, c)) and beat.get((c, a)):
                    out.append([a, b, c])
    return out
