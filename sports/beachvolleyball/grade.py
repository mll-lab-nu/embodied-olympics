"""beachvolleyball's part of reward.json (the common part is core/grading.py): numbers only, from final.json alone
(the verifier has no simulator)."""


def evaluate(d):
    f = d.get("sport_fields") or {}
    points, order = f.get("points") or [], f.get("order") or []
    out = {"rallies": len(points),
           "service_faults": len(f.get("serve_faults") or []) + sum(bool(p.get("service_fault")) for p in points),
           "net_faults": sum(p["rule"] == "11.3.1" for p in points)}
    sides = d.get("sides") or {s: s for s in d["cfg"]["seats"]}
    final = points[-1]["score"] if points else {}
    for seat, side in sides.items():
        out[seat + "_points"] = int(final.get(side, 0))
    if len(order) == 2 and "scripted" in order:
        out["opponent_points"] = int(final.get("scripted", 0))
    return out
