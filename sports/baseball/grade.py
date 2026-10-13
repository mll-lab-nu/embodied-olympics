"""baseball's part of reward.json (the common part is core/grading.py): numbers only, from final.json alone (the
verifier has no simulator)."""

ON_BASE = ("walk", "hbp", "single", "double", "triple", "home run")   # innings.ON_BASE (the grader runs alone)


def evaluate(d):
    f = d.get("sport_fields") or {}
    log, inn, runs = f.get("log") or [], f.get("innings") or {}, f.get("runs") or {}
    out = {"pitches": len(log), "plate_appearances": sum(bool(x.get("result")) for x in log),
           "innings": inn.get("inning", 0)}
    for seat, side in (d.get("sides") or {s: s for s in d["cfg"]["seats"]}).items():
        bat = [x for x in log if x.get("batting") == side]
        pa = [x for x in bat if x.get("result")]
        out[seat + "_runs"] = runs.get(side, 0)
        out[seat + "_plate_appearances"] = len(pa)
        out[seat + "_on_base"] = sum(x["result"] in ON_BASE for x in pa)
        out[seat + "_strikeouts"] = sum(x["result"] == "strikeout" for x in pa)
    return out
