"""amfootball's part of reward.json (the common part is core/grading.py): numbers only, from final.json alone (the
verifier has no simulator)."""

TEAM_SIZE = 8                          # the release's 8 v 8 (afconst.TEAM_SIZE; the summary's own robots win if it differs)
ROBOTS = tuple(f"{t}{i}" for t in "AB" for i in range(1, TEAM_SIZE + 1))
ROBOT_KEYS = ("carries", "passes", "completions", "interceptions", "catches", "touchdowns", "tackles", "fumbles",
              "recoveries", "falls", "fouls", "injured")
TEAM_KEYS = ("plays", "first_downs", "passes", "completions", "penalties", "turnovers", "fumbles", "safeties",
             "touchdowns", "tries", "tries_good", "field_goals", "punts")


def evaluate(d):
    f = d.get("sport_fields") or {}
    summ = f.get("summary") or {}
    score = f.get("score") or {"A": 0, "B": 0}
    lag = d.get("sim_lag") or {}
    seats = (d.get("cfg") or {}).get("seats") or []
    out = {"A_points": int(score.get("A", 0)), "B_points": int(score.get("B", 0)),
           "level": int(f.get("level") or 0), "steps": int(d.get("steps") or 0),
           "overtime": int(str(f.get("end_reason") or "").startswith("overtime")),
           "coin_toss": int(f.get("end_reason") == "coin_toss"),
           "n_reviews": len(d.get("reviews") or []),
           "sim_lag_late_max_s": float(lag.get("late_max_s") or 0.0),
           "sim_lag_late_p99_s": float(lag.get("late_p99_s") or 0.0)}
    valid = bool(d.get("valid_trial"))
    win = d.get("match_winner") if valid else None
    if len(seats) == 1:
        side = (d.get("sides") or {}).get(seats[0], seats[0])
        out["won"] = int(valid and win == side)
    else:
        side = d.get("sides") or {s: s for s in seats}
        for t in ("A", "B"):
            out[f"{t}_won"] = int(valid and win is not None and any(side.get(s) == win for s in seats if s[0] == t))
    for t, st in (summ.get("team_stats") or {}).items():
        for k in TEAM_KEYS:
            out[f"{t}_{k}"] = int((st or {}).get(k, 0))
    stats = summ.get("stats") or {}
    robots = sorted((r for r in stats if isinstance(r, str) and r[:1] in "AB" and r[1:].isdigit()),
                    key=lambda r: (r[0], int(r[1:]))) or ROBOTS
    for rb in robots:
        st = stats.get(rb) or {}
        for k in ROBOT_KEYS:
            out[f"{rb}_{k}"] = int(st.get(k, 0))
        out[f"{rb}_run_m"] = round(float(st.get("run_m", 0.0)), 2)
    return out
