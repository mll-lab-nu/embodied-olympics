"""tennis_g1's part of reward.json (the common part is core/grading.py): numbers only, from final.json alone (the
verifier has no simulator)."""


def evaluate(d):
    f = d.get("sport_fields") or {}
    points = f.get("points") or []
    score = f.get("score") or {}
    robots = f.get("robots") or {}
    serves = f.get("serves") or []
    out = {"points_played": sum(not p.get("let") for p in points), "replays": sum(bool(p.get("let")) for p in points),
           "hits": int(f.get("hits") or 0),
           "serves": sum(str(s.get("verdict")) in ("good", "fault", "let") for s in serves),
           "serves_in": sum(str(s.get("verdict")) == "good" for s in serves),
           "service_faults": sum(str(s.get("verdict")) == "fault" for s in serves),
           "game_time_s": float(f.get("game_time_s") or 0.0)}
    for side, n in score.items():
        out[f"{side}_points"] = int(n or 0)
    for side, r in robots.items():
        out[f"{side}_falls"] = int(r.get("falls") or 0)
        out[f"{side}_reflexes"] = int(r.get("reflexes") or 0)
        out[f"{side}_selfcol_events"] = int(r.get("selfcol_events") or 0)
    for side, v in (f.get("max_racket_speed_at_hit") or {}).items():
        out[f"{side}_max_racket_speed"] = float(v or 0.0)
    if f.get("level") is not None:               # format match only (a duel has no level opponent; a final.json of
        out["opponent_level"] = int(f["level"])   # the olympiad planner may carry level None)
    return out
