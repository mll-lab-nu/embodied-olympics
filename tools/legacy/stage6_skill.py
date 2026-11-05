"""tools/check stage 6 of the legacy framework (fw-v1): the post-match skill evaluation of a skill-contract low task
([modes.low] official = "skill"; task.toml legacy = true). Moved unchanged from tools/check.py stage_modes (a pure move):
the B9 feasibility test, the isolation probe and the post-match evaluator (tools/skill_eval.py, each in its own
isolated container) on our implementation (every hidden request feasible, the contract's checks), on the reference
skill (API test >= reference_min, deterministic) and on the boundary baseline (API test <= boundary_max).

tools/check.py runs it only for a sport whose [modes.low] official is "skill"; open robot control has the five checks
of the new framework (physical interface, legal control, real limits, solvable, isolation) instead.
"""
from __future__ import annotations


def run(sport: str, R, lo: dict, in_image, skill_eval, sportlib, diag: bool = False):
    """The skill evaluation rows of stage 6 into the report R. in_image: tools/check.py in_image (the sport's image);
    skill_eval: tools/skill_eval.py; diag: the success-rate thresholds are reported only (rows pass)."""
    S = "6 modes"
    th = lo.get("thresholds") or {}
    rmin, bmax = th.get("reference_min", 1.0), th.get("boundary_max", 0.0)

    def gate(name, ok, detail):
        R.add(S, ("diagnostic (reported): " if diag else "") + name, True if diag else ok,
              (("met; " if ok else "NOT met; ") if diag else "") + str(detail))
    b9 = (sportlib.decl(sport).get("modes") or {}).get("b9_test")
    r = in_image(sport, ["/srv/sport/plugin.py", str(b9), "--json", "/out/res.json"], module="skilleval.runtest")
    R.add(S, f"B9 feasibility test {b9} (robot and mode rule 2)", bool(r.rows) and all(x["ok"] for x in r.rows),
          (r.rows[0]["detail"] if r.rows else (r.stderr or r.stdout)[-600:]))
    t = sportlib.stage_timeout(sport)                   # each evaluation container, like every in-image stage
    pr = skill_eval.run(sport, "probe", timeout=t)
    R.add(S, "isolation probe: the skill reads no simulator file or hidden request, writes nothing, has no network",
          bool(pr.get("valid")), skill_eval.summary(pr))
    for who in ("platform", "reference", "boundary"):
        r = skill_eval.run(sport, who, checks=who == "platform", timeout=t)
        rate = (r.get("api_test") or {}).get("success_rate", 0.0)
        R.add(S, f"{who}: the evaluator ran (API test + competition test)", bool(r.get("valid")), skill_eval.summary(r))
        if who == "platform":
            gate(f"platform: every hidden request feasible (API test >= reference_min {rmin})", rate >= rmin, rate)
            for c in r.get("checks", []):
                R.add(S, f"platform: {c['name']}", c["ok"], "" if c["ok"] else c["detail"])
        elif who == "reference":
            gate(f"reference skill (toolkit only): API test >= {rmin} (rule 4)", rate >= rmin, rate)
            R.add(S, "reference skill: deterministic (rule 10)",
                  (r.get("determinism") or {}).get("deterministic") is True, r.get("determinism"))
        else:
            gate(f"boundary baseline: API test <= {bmax} (core-skill boundary, rule 5)", rate <= bmax, rate)
