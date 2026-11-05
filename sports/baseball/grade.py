"""baseball's part of reward.json (the common part is core/grading.py): numbers only, from final.json alone (the
verifier has no simulator): the match's stats (match.Baseball.stats) per side."""


def evaluate(d):
    f = d.get("sport_fields") or {}
    stats, runs, game = f.get("stats") or {}, f.get("runs") or {}, f.get("game") or {}
    out = {"pitches": sum(s.get("pitches", 0) for s in stats.values()),
           "plate_appearances": sum(s.get("plate_appearances", 0) for s in stats.values()),
           "innings": game.get("inning", 0)}
    for seat, side in (d.get("sides") or {s: s for s in d["cfg"]["seats"]}).items():
        s = stats.get(side) or {}
        out[seat + "_runs"] = runs.get(side, 0)
        out[seat + "_plate_appearances"] = s.get("plate_appearances", 0)
        out[seat + "_hits"] = s.get("hits", 0)
        out[seat + "_on_base"] = s.get("hits", 0) + s.get("walks", 0) + s.get("hbp", 0)
        out[seat + "_strikeouts"] = (s.get("outs") or {}).get("strikeout", 0)
    return out
