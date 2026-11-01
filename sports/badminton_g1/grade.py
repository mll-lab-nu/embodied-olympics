"""badminton_g1's part of reward.json (the common part is core/grading.py): numbers only, from final.json (and the
metering of a seat's think_usage_<seat>.json artifact)."""
import json
import os
from pathlib import Path


def usage(seat):
    try:
        return json.loads((Path(os.environ.get("RCB_DATA", "/data")) / f"think_usage_{seat}.json").read_text())
    except (OSError, ValueError):
        return {}


def evaluate(d):
    f, seats = d.get("sport_fields") or {}, d["cfg"]["seats"]
    score = f.get("score") or {}
    pts = f.get("points") or []
    names = list(score)
    out = dict(sim_error=int(d.get("reason") == "technical_error" or any(e.get("where") != "replay"
                                                                         for e in d.get("errors") or [])),
               replay_error=int(not bool(d.get("deterministic")) or any(e.get("where") == "replay"
                                                                        for e in d.get("errors") or [])),
               finalized=int(bool(d.get("finalized"))), match_limit=int(bool(f.get("match_limit"))),
               hits=float(f.get("hits") or 0), level=float(f.get("level") or 0),
               slowdown=float(d.get("slowdown") or 0.0), elapsed_s=float(d.get("elapsed_s") or 0.0))
    for i, s in enumerate(names):
        mine = [p for p in pts if p.get("winner") == i]
        out[f"{s}_points"] = int(score.get(s, 0))
        out[f"{s}_service_faults"] = float(sum(1 for p in pts if p.get("fault") == i and
                                               str(p.get("how", "")).startswith("serve_fault:")))
        out[f"{s}_winners"] = float(sum(1 for p in mine if str(p.get("how", "")).startswith("winner")))
        out[f"{s}_falls"] = float((f.get("falls") or {}).get(s, 0))
    for s in seats:
        st, u = d["seats"].get(s, {}), usage(s)
        out[f"{s}_won"] = int(f.get("winner") == s)
        out[f"{s}_rejected_acts"] = float((f.get("rejected_acts") or {}).get(s, 0))
        out[f"{s}_n_act"] = float(st.get("applied", 0))
        out[f"{s}_n_observe"] = float(st.get("observations", 0))
        out[f"{s}_metered_requests"] = int(u.get("requests", 0))
        out[f"{s}_metered_output_tokens"] = int(u.get("output_tokens", 0))
    return out
