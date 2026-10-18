"""basketball3x3's part of reward.json (the common part is core/grading.py): numbers only, from final.json alone (the
verifier has no simulator)."""

TEAMS = ("A", "B")
ROBOT_KEYS = (
    "points",
    "fga",
    "fgm",
    "two_pa",
    "two_pm",
    "passes",
    "catches",
    "steals",
    "blocks",
    "rebounds",
    "turnovers",
    "fouls",
    "falls",
    "dribbles",
    "slips",
)


def evaluate(d):
    f = d.get("sport_fields") or {}
    summ = f.get("summary") or {}
    score = f.get("score") or {}
    stats = summ.get("stats") or {}
    out = {
        "end_overtime": int(f.get("end_reason") == "overtime"),
        "end_coin_toss": int(f.get("end_reason") == "coin_toss"),
        "end_score_limit": int(f.get("end_reason") == "score_limit"),
        "steps": int(summ.get("steps") or 0),
        "stoppages": len(summ.get("stops") or []),
    }
    for t in TEAMS:
        out[f"{t}_points"] = int(score.get(t, 0))
        rows = [v for r, v in stats.items() if r[0] == t]
        for k in ROBOT_KEYS:
            out[f"{t}_{k}"] = int(sum(int(v.get(k, 0)) for v in rows))
        out[f"{t}_fg_pct"] = round(out[f"{t}_fgm"] / out[f"{t}_fga"], 4) if out[f"{t}_fga"] else 0.0
    for r, v in stats.items():
        for k in ("points", "fga", "fgm", "falls"):
            out[f"{r}_{k}"] = int(v.get(k, 0))
    for r, n in (f.get("refused_commands") or {}).items():
        out[f"{r}_refused"] = int(n)
    return out
