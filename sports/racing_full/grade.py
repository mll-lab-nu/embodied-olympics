"""racing_full's part of reward.json (the common part is core/grading.py): numbers only, from final.json alone (the
verifier has no simulator). official_config: an [official] seed (sport.toml) or a hidden official seed, which the core
records as seed = -1 (core 0.2.14; core/grading.py then requires the seed's registration, core 0.2.19), and an
official level."""

OFFICIAL_SEEDS = {1, 2, 3, 101, 111, 121, 202, 212, 222, 303, 313, 323, 404, 414, 424}   # sport.toml [official] seeds
OFFICIAL_LEVELS = {1, 2, 3}


def evaluate(d):
    f = d.get("sport_fields") or {}
    seat = d["cfg"]["seats"][0]
    cont = f.get("continuous")         # a number (time trial, passing) or per seat (race: this hook reads the first seat)
    st = (d.get("seats") or {}).get(seat, {})
    res = f.get("results") or []
    laps = [x for r in res for x in (r.get("laps") or [])]
    valid = [x["time_s"] for x in laps if x.get("valid")]
    out = {"sim_error": int(bool(d.get("errors"))), "replay_error": int(not d.get("deterministic")),
           "meter_error": int(bool((d.get("meter_error") or {}).get(seat))),
           "proxy_error": int(bool((d.get("proxy_error") or {}).get(seat))), "finalized": int(bool(d.get("finalized"))),
           "started": int(bool((d.get("started") or {}).get(seat))), "level": int(f.get("level") or 0),
           "units": len(res), "continuous": float((cont.get(seat) if isinstance(cont, dict) else cont) or 0.0),
           "reference_lap_s": float(f.get("t_plan_s") or 0.0), "laps": len(laps), "valid_laps": len(valid),
           "best_valid_lap_s": float(min(valid)) if valid else 0.0,
           "dnf": sum(1 for r in res if r.get("dnf") or r.get("why") == "barrier"),
           "track_limits": sum(int(r.get("track_limits") or 0) for r in res),
           "passed": int(bool(f.get("passed"))),
           "official_config": int((int(d.get("seed") or 0) == -1 or int(d.get("seed") or 0) in OFFICIAL_SEEDS)
                                  and (int(f.get("level") or 1) in OFFICIAL_LEVELS)),
           "contacts": sum(1 for r in res for c in (r.get("calls") or []) if c.get("type") == "contact"),
           "clock_used_s": float((d.get("clock_used_s") or {}).get(seat, 0.0)), "elapsed_s": float(d.get("elapsed_s") or 0.0),
           "transient_api_errors": int((d.get("transient_api_errors") or {}).get(seat, 0)),
           "unrecovered_api_errors": int((d.get("unrecovered_api_errors") or {}).get(seat, 0))}
    for k in ("n_reviews", "n_act", "n_observe", "refused_busy", "refused_not_model"):
        out[k] = int(st.get(k, 0))
    out["n_act"] = out["n_act"] or int(st.get("applied", 0))       # the core's per-seat counter
    out["n_reviews"] = out["n_reviews"] or len(d.get("reviews") or [])
    return out
