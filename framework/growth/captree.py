"""The capability tree (framework/growth): 8 nodes per sport in 4 layers x 2 (1 body, 2 task basics, 3 match play,
4 beating opponents), each judged at every checkpoint of a line from the re-test's own evidence:

  record  a metric of the checkpoint's re-test matches (sports/<sport>/retest_metrics.py features()):
          per match (default): the node passes when at least `games` (default 2/3) of the matches where the metric
          is defined meet `op value`; no match defines it -> untested
          pooled (pool = true; num / den feature names): sum(num) / sum(den) over the matches, untested when
          sum(den) < min_n (e.g. get-up success over at least 3 falls)
          `tier` limits the matches to one opponent tier (default: all the checkpoint's matches)
  drill   a drill feature pooled over the checkpoint's drill jobs (drill_features()), `op value`
  score   the checkpoint's mean score share against the opponent tier `tier` (duel) or the mean ratio to the
          reference (solo), `op value`
A node is pass / fail / untested (not examined: no evidence either way, e.g. no fall to get up from) / unavailable
(its drill or opponent does not exist yet). DEPTH = the number of the highest node reached from the bottom with no
failure below it (untested and unavailable nodes are skipped, not counted): 0..8, nodes in layer order.
"""
from __future__ import annotations

from . import config as C

PASS, FAIL, UNTESTED, UNAVAILABLE = "pass", "fail", "untested", "unavailable"


def _cmp(v, op, value) -> bool:
    return C.OPS[op](float(v), float(value))


def node_status(n: dict, rows: list, summ: dict, cfg: dict) -> dict:
    op, value = n.get("op", ">="), n.get("value")
    src = n.get("source")
    if n.get("metric_error"):                   # a node whose metric reads the wrong field: no judgement, listed for the owner
        return {"status": UNAVAILABLE, "why": f"metric error: {n['metric_error']}"}
    if value is None:
        return {"status": UNAVAILABLE, "why": "no pass line"}
    if src == "record":
        ms = [x for x in rows if x["kind"] == "replay" and x.get("valid") and x.get("features") is not None
              and (not n.get("tier") or x.get("tier") == n["tier"])]
        if n.get("pool"):
            num = sum(float((x["features"] or {}).get(n["num"]) or 0) for x in ms)
            den = sum(float((x["features"] or {}).get(n["den"]) or 0) for x in ms)
            if den < float(n.get("min_n", 1)) or den == 0:
                return {"status": UNTESTED, "n": den, "why": f"{n['den']} {den:g} < {n.get('min_n', 1)}"}
            v = num / den
            return {"status": PASS if _cmp(v, op, value) else FAIL, "value": round(v, 4), "n": den}
        vals = [(x["features"] or {}).get(n["metric"]) for x in ms]
        vals = [v for v in vals if isinstance(v, (int, float, bool))]
        if not vals:
            return {"status": UNTESTED, "n": 0, "why": "no re-test match defines it"}
        k = sum(1 for v in vals if _cmp(v, op, value))
        frac = k / len(vals)
        need = float(n.get("games", C.DEFAULT_GAMES))
        return {"status": PASS if frac >= need - 1e-9 else FAIL, "value": round(frac, 4), "k": k, "n": len(vals),
                "median": sorted(vals)[len(vals) // 2]}
    if src == "drill":
        d = next((d for d in cfg.get("drill") or [] if d["id"] == n["drill"]), {})
        if not d.get("available", True):
            return {"status": UNAVAILABLE, "why": d.get("why") or "drill not available"}
        ds = [x for x in rows if x["kind"] == "drill" and x.get("drill") == n["drill"] and x.get("valid")]
        num = sum(float((x.get("drill_features") or {}).get(n["num"]) or 0) for x in ds) if n.get("num") else None
        if n.get("num"):
            den = sum(float((x.get("drill_features") or {}).get(n["den"]) or 0) for x in ds)
            if den == 0:
                return {"status": UNTESTED, "n": 0, "why": "no drill unit"}
            v = num / den
            return {"status": PASS if _cmp(v, op, value) else FAIL, "value": round(v, 4), "n": den}
        vals = [(x.get("drill_features") or {}).get(n["metric"]) for x in ds]
        vals = [v for v in vals if isinstance(v, (int, float))]
        if not vals:
            return {"status": UNTESTED, "n": 0, "why": "no drill result"}
        v = sum(vals) / len(vals)
        return {"status": PASS if _cmp(v, op, value) else FAIL, "value": round(v, 4), "n": len(vals)}
    if src == "score":
        if summ is None:
            return {"status": UNTESTED, "why": "no score"}
        if cfg["kind"] == "duel":
            ids = [o["id"] for o in C.opponents(cfg, False) if o["tier"] == n.get("tier")]
            avail = [o["id"] for o in C.opponents(cfg) if o["tier"] == n.get("tier")]
            if not avail:
                return {"status": UNAVAILABLE, "why": f"no {n.get('tier')} opponent in a platform seat yet"}
            per = [summ.get("per_opponent", {}).get(i) for i in ids]
            per = [p for p in per if p and p.get("mean") is not None]
            if not per:
                return {"status": UNTESTED, "why": f"no re-test against the {n.get('tier')} tier"}
            v = sum(p["mean"] for p in per) / len(per)
            return {"status": PASS if _cmp(v, op, value) else FAIL, "value": round(v, 4),
                    "n": sum(p["n"] for p in per)}
        ov = summ.get("overall") or {}
        if ov.get("mean") is None:
            return {"status": UNTESTED, "why": "no ratio (no reference result)"}
        return {"status": PASS if _cmp(ov["mean"], op, value) else FAIL, "value": round(ov["mean"], 4),
                "n": ov.get("n")}
    return {"status": UNAVAILABLE, "why": f"source {src!r}"}


def ordered(cfg: dict) -> list:
    return sorted(cfg.get("node") or [], key=lambda n: (n.get("layer", 9), (cfg.get("node") or []).index(n)))


def depth(statuses: list) -> int:
    d = 0
    for i, st in enumerate(statuses, 1):
        if st == FAIL:
            break
        if st == PASS:
            d = i
    return d


def evaluate(rows: list, summ: dict, cfg: dict) -> dict:
    """{line: {cp: {"nodes": {id: status dict}, "depth": d}}} over the checkpoints in `summ['order']`."""
    out = {}
    nodes = ordered(cfg)
    for line, cps in (summ.get("order") or {}).items():
        out[line] = {}
        for cp in cps:
            mine = [x for x in rows if x["line"] == line and x["cp"] == cp]
            sc = (summ.get("scores") or {}).get(line, {}).get(cp)
            st = {n["id"]: node_status(n, mine, sc, cfg) for n in nodes}
            out[line][cp] = {"nodes": st, "depth": depth([st[n["id"]]["status"] for n in nodes])}
    return out
