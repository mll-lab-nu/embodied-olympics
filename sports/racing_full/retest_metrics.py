"""racing_full (card f1full): the growth re-test's record metrics (framework/growth; retest.toml [[node]] metric names).

features(final, events, seat) reads world/final.json sport_fields `results` of the time trial: one row per run (two
runs), each with its `why` (two laps | stopped | barrier (DNF) | wrong way (DNF) | time limit), `laps`
[{time_s, valid}], `dnf`, `track_limits` and `progress_m`. Run 2 has the double-yellow sector: a lap with a
yellow-flag speed violation is not valid. Never imported by the simulator (tools/sportlib.py NOT_IN_SIM); imports nothing of the framework.
"""
from __future__ import annotations

NEEDS_EVENTS = False


def features(final: dict, events: list, seat: str) -> dict:
    sf = final.get("sport_fields") or {}
    runs = [r for r in sf.get("results") or [] if r.get("kind", "run") == "run"]
    if not runs:
        return {}
    clean = [r for r in runs if not r.get("dnf") and not int(r.get("track_limits") or 0)]
    with_lap = [r for r in runs if any(x.get("valid") for x in r.get("laps") or [])]
    finished = [r for r in clean if r.get("why") == "two laps"]
    run2 = runs[1] if len(runs) > 1 else None
    return {
        "units": len(runs), "clean_units": len(clean), "units_with_lap": len(with_lap),
        "starts": all(float(r.get("progress_m") or 0) >= 100.0 for r in runs),
        "clean_race": len(runs) >= 2 and len(finished) == len(runs),
        "yellow_kept": bool(run2 and run2.get("why") == "two laps" and run2.get("laps")
                            and all(x.get("valid") for x in run2["laps"])),
        "best_valid_s": min([r["best_valid_s"] for r in runs if r.get("best_valid_s")] or [None],
                            key=lambda v: v if v is not None else 1e9),
    }
