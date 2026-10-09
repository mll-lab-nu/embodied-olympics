"""athletics' part of reward.json (the common part is core/grading.py): numbers only, from final.json alone (the
verifier has no simulator)."""


def evaluate(d):
    f = d.get("sport_fields") or {}
    results = f.get("results") or []
    out = {"races": len(results), "hurdles": 1 if f.get("event") == "110mh" else 0}
    for seat, side in (d.get("sides") or {}).items():
        mine = [r[side] for r in results if side in r]
        best = (f.get("best_time") or {}).get(side)
        out[seat + "_best_time_s"] = float(best) if best is not None else 0.0
        out[seat + "_finished"] = sum(r["status"] == "finished" for r in mine)
        out[seat + "_disqualified"] = sum(r["status"] == "dq" for r in mine)
        out[seat + "_false_starts"] = sum(r["status"] == "dq" and str(r.get("reason", "")).startswith("TR16")
                                          for r in mine)
        out[seat + "_did_not_finish"] = sum(r["status"] == "dnf" for r in mine)
        out[seat + "_best_progress_m"] = float((f.get("best_progress_m") or {}).get(side) or 0.0)
        out[seat + "_hurdles_down"] = sum(int(r.get("hurdles_down") or 0) for r in mine)
        if f.get("race_wins"):
            out[seat + "_race_wins"] = int(f["race_wins"].get(side, 0))
    return out
