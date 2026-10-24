"""stuntcar's part of reward.json (the common part is core/grading.py): numbers only, from final.json alone (the
verifier has no simulator)."""


def evaluate(d):
    f = d.get("sport_fields") or {}
    res = f.get("results") or []
    scored = [r for r in res if not r.get("practice")]
    jumps = [j for r in res for j in (r.get("jumps") or [])]
    out = {"level": int(f.get("level") or 0), "runs": len(res), "scored_runs": len(scored),
           "event_over": int(bool(f.get("event_over"))), "total_points": float(f.get("total") or 0.0),
           "success_line": int(f.get("success") or 0),
           "landed_runs": sum(1 for r in scored if not r.get("fail")),
           "crashes": sum(1 for r in res if r.get("end") == "crash"),
           "best_run_points": max([float(r.get("points") or 0.0) for r in scored] or [0.0]),
           "rolls_landed": sum(int(j.get("turns") or 0) for j in jumps if not j.get("fail")),
           "air_used_kg_mean": round(sum(float(r.get("air_used_kg") or 0) for r in res) / len(res), 3) if res else 0.0,
           "replay_error": int(not d.get("deterministic")), "slowdown": float(d.get("slowdown") or 0.0)}
    st = (d.get("seats") or {}).get("A") or {}
    out["A_n_actions"] = int(st.get("applied", 0))
    out["A_n_observe"] = int(st.get("observations", 0))
    return out
