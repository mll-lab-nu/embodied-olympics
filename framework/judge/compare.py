"""Old verdict (the core 0.3.0 verifier's verdict.json, archived in a Harbor trial) against the new one, with the
rule behind each difference. Used by `eo judge --compare` and the 10-20 re-judging report."""
from __future__ import annotations

import json
from pathlib import Path

from .project import LEGACY_CLASS

NEW_TO_OLD = dict(LEGACY_CLASS)


def _of_v1(v: dict, source: str) -> dict:
    """An eo-verdict/1 (a Run's own verdict.json, e.g. the Runner's interim judge) in the old verdict's terms."""
    voids = [f for f in v.get("faults") or [] if f.get("effect") != "recorded"]
    agent = [f for f in v.get("faults") or [] if f.get("class") == "agent"]
    cls = NEW_TO_OLD.get(voids[0].get("class"), voids[0].get("class")) if voids and not v.get("valid") else (
        "agent" if agent and v.get("valid") else "none")
    return {"status": "decided" if v.get("valid") else "void", "class": cls,
            "reason": voids[0].get("code") if voids and not v.get("valid") else None,
            "sides": {s: {"status": "decided" if x.get("valid", v.get("valid")) else "void"}
                      for s, x in (v.get("sides") or {}).items()},
            "source": f"{source} ({(v.get('judge') or {}).get('name')})"}


def old_verdict(trial: Path) -> dict | None:
    """The archived verdict of a legacy trial (verifier/verdict.json), else what matchrun.json recorded; for a Run
    directory, its own verdict.json."""
    trial = Path(trial)
    if (trial / "run.json").is_file() and (trial / "verdict.json").is_file():
        try:
            v = json.loads((trial / "verdict.json").read_text())
        except ValueError:
            v = None
        if isinstance(v, dict) and v.get("schema") == "eo-verdict/1":
            return _of_v1(v, "verdict.json")
    for p in (trial / "verifier" / "verdict.json",):
        if p.exists():
            try:
                v = json.loads(p.read_text())
            except ValueError:
                continue
            if v.get("schema") == "eo-verdict/1":
                return None
            return {"status": v.get("status"), "class": (v.get("failure") or {}).get("class"),
                    "reason": (v.get("failure") or {}).get("reason"), "sides": v.get("sides"), "source": "verdict"}
    mr = trial / "matchrun.json"
    if mr.exists():
        try:
            m = json.loads(mr.read_text())
        except ValueError:
            return None
        f = m.get("failure") or {}
        return {"status": (m.get("result") or {}).get("status"), "class": f.get("class"), "reason": f.get("reason"),
                "sides": None, "source": "matchrun"}
    return None


def old_result(trial: Path) -> dict:
    """The archived world result: scores, winner (final.json) and the old reward's validity."""
    trial = Path(trial)
    out = {}
    for p in (trial / "artifacts" / "data" / "final.json", trial / "verifier" / "final.json",
              trial / "world" / "final.json"):
        if p.exists():
            try:
                d = json.loads(p.read_text())
            except ValueError:
                continue
            out = {"reason": d.get("reason"), "scores": d.get("scores"), "winner": d.get("match_winner"),
                   "valid_trial": d.get("valid_trial")}
            break
    return out


def explain(old: dict | None, new: dict) -> dict:
    """{"same_validity", "same_class", "differences": [text], "rules": [rule ids]}."""
    diffs, rules = [], []
    new_valid = bool(new["valid"])
    rule_of = dict(zip(map(id, new["faults"]), (new.get("diagnostics") or {}).get("fault_rules") or []))
    voids = [dict(f, rule=rule_of.get(id(f), "?")) for f in new["faults"] if f["effect"] != "recorded"]
    agent = [f for f in new["faults"] if f["class"] == "agent"]
    new_cls = NEW_TO_OLD[voids[0]["class"]] if voids and not new_valid else (
        "agent" if agent and new_valid and any(f["code"] in ("no_show", "clock", "resigned", "nocode_violation")
                                               for f in agent) else "none")
    if old is None:
        return {"same_validity": None, "same_class": None, "differences": ["no old verdict"], "rules": [],
                "old": None, "new_class": new_cls}
    old_valid = old.get("status") == "decided"
    same_v = old_valid == new_valid
    if not same_v:
        if new_valid:
            diffs.append("void -> valid")
        else:
            diffs.append("valid -> void")
        rules += sorted({f["rule"] for f in voids}) if not new_valid else []
    if old.get("class") != new_cls:
        diffs.append(f"class {old.get('class')} -> {new_cls}")
    if not new_valid and voids:
        first = voids[0]
        if old.get("reason") != first["code"]:
            diffs.append(f"reason {old.get('reason')} -> {first['code']}")
        rules += [first["rule"]]
    if new_valid and not old_valid:                 # what took away the old reason to void
        api = (new.get("diagnostics") or {}).get("model_api") or {}
        if any(k.startswith("agent/") for r in api.values() for k in r.get("errors_by_cause") or {}):
            rules.append("R-API-CAUSE")
        if any(r.get("after_match_end") for r in api.values()):
            rules.append("R-API-OUTAGE")
        if not rules:
            rules.append("R-API-OUTAGE" if old.get("class") == "external_provider" else "R-COMPLETE")
    if not new_valid and any(f.get("scope") in ("side", "seat") and f["effect"] == "void_match" for f in voids) \
            and len(new["sides"]) > 2:
        rules.append("R-SCOPE")                     # a side's fault voids the whole match (not declared separable)
    if old.get("sides") and len(new["sides"]) > 2:
        for side, x in sorted(new["sides"].items()):
            o = (old["sides"] or {}).get(side) or {}
            if o and (o.get("status") == "decided") != bool(x["valid"]):
                diffs.append(f"side {side}: {o.get('status')} -> {'valid' if x['valid'] else 'void'}")
    return {"same_validity": same_v, "same_class": old.get("class") == new_cls, "differences": diffs,
            "rules": sorted(set(rules)), "old": old, "new_class": new_cls}
