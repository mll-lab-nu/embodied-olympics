"""javelin's part of reward.json (the common part is core/grading.py): numbers only, from final.json alone (the
verifier has no simulator)."""


def evaluate(d):
    f = d.get("sport_fields") or {}
    trials, bibs = f.get("trials") or [], f.get("bibs") or {}
    rank = {row["bib"]: row["rank"] for row in f.get("standings") or []}
    out = {"trials": len(trials), "fouls": sum(t["foul"] is not None for t in trials)}
    for seat, side in (d.get("sides") or {s: s for s in d["cfg"]["seats"]}).items():
        b = bibs.get(side)
        mine = [t for t in trials if t["bib"] == b]
        marks = [t["mark"] for t in mine if t["mark"] is not None]
        out[seat + "_best_m"] = max(marks) if marks else 0.0
        out[seat + "_valid_trials"] = len(marks)
        out[seat + "_rank"] = int(rank.get(b, 0))
    return out
