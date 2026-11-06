"""The verifier (separate sandbox, no network, no simulator): reads what the sim wrote (/data/final.json,
/data/replay_check.json), checks the fresh-process replay agrees with the live match, applies the one validity rule
(technical failures void the trial; a player's own problems are a valid loss, among them a side that never started
in its start window or before the player sessions ended: reason no_show, no_show = 1, <seat>_no_show = 1, core 0.2.7;
and a single side whose session ended after the start and before the end of the match: reason abandoned, abandoned =
1; core 0.2.6) and the no-code audit of
direct play,
and writes reward.json = common fields + the sport's own fields (tests/sport_grade.py: evaluate(final) -> numbers).
The task's formats and official configurations come from tests/contract.json (generated from sport.toml).

Hidden official seeds (core 0.2.14, core/seeds.py): once the sport registers a hidden seed set (contract official
hidden_seeds: sha256, counts and commitments per cell = format x level), official_config needs the match seed to be
one of its cell: the commitment the sim recorded (final.json seed_proof; the replay must give the same one) must be in
the registered cell (hidden_seed = 1, hidden_seed_index = its position; else 0 and -1). A hidden seed is never written:
seed = -1 here and in every record. The public [official] seeds then no longer count as official.
Core 0.2.19: this holds over the sport's own official_config too (tests/sport_grade.py may replace the core's value
with a legacy per-format rule): with a registered set, official_config = 1 needs hidden_seed = 1 and the sport's
value 1, so the sport's rule can only lower it and a public-seed match is never official.
Continuous score (core 0.2.14, core/score.py): final.json continuous.by_side (the replay must agree) becomes
<seat>_continuous_score per seat and, for a single-side format, continuous_score; larger is better.

success: duel / team / multi -> the trial is valid (who won is in <seat>_won / <seat>_place);
         one side against a scripted opponent -> valid and the seat's side won;
         one side without an opponent (solo) -> valid, complete and the score reaches the success line.

Verdict (core 0.3.0, fw-v1): reward.json holds numbers only; the verifier's reading of the trial goes to verdict.json
    {"status": "decided" | "void", "valid_trial", "failure": {"class": "none" | "agent" | "infrastructure" |
     "external_provider", "reason", "evidence": [...]}, "taskspec_sha256", "overrides"}
(verdict_of: match_over -> decided / none; no_show, ready_timeout, clock, abandoned -> decided / agent; errors of the
world, the replay, the metering or the gate, or a grader crash -> void / infrastructure; an unrecovered model-API
failure (api.outage_rule unrecovered_or_cap: proxy_error) -> void / external_provider; collected after the start -> void
/ none, unfinished; incomplete (or collected before anyone started): a seat that never opened its session -> void /
infrastructure, else void / agent) and reward.json gets the flags failure_agent, failure_infrastructure,
failure_external, void and t0_barrier (1: the match opened at the start barrier); technical_failure stays 1 -
valid_trial. A TaskSpec with runtime overrides (final.json taskspec.overrides, core/taskspec.py) is never an official
configuration (official_config = 0)."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RCB_DATA", "/data"))
LOG = Path(os.environ.get("RCB_LOG", "/logs/verifier"))
COMPLETE = ("match_over", "ready_timeout", "clock", "abandoned", "no_show", "resigned")   # resigned: core 0.4.0 (impl/core)
FORFEITS = ("ready_timeout", "clock", "abandoned", "no_show", "resigned")
FAILURE_CLASSES = ("none", "agent", "infrastructure", "external_provider")


def _load(name):
    p = HERE / f"{name}.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


try:                                   # core/seeds.py; in a task, its copy next to this file (tests/seeds.py)
    from . import seeds as seedset
except ImportError:
    seedset = _load("seeds")


def hidden_index(d, contract) -> int | None:
    """The match seed's position in its cell (format x level) of the sport's registered hidden official seed set
    (core 0.2.14, core/seeds.py): the commitment the sim recorded (final.json seed_proof; the seed and its salt are
    never written) must be in that cell's registered commitments. None if it is not one."""
    reg = (contract.get("official") or {}).get("hidden_seeds")
    proof = d.get("seed_proof") or {}
    if not reg or seedset is None:
        return None
    return seedset.index(contract.get("sport", ""), d.get("format") or "", (d.get("cfg") or {}).get("level"),
                         proof.get("commitment"), reg)


def official(d, contract) -> bool:
    """An official configuration: the seed (a registered hidden seed once the sport has a hidden set, else one of the
    public [official] seeds), the slowdown, the first player and the level."""
    off = contract.get("official", {})
    if ((contract.get("formats") or {}).get(d.get("format") or "") or {}).get("preview"):
        return False                           # a preview format ([formats.<f>] preview = true; core 0.2.21) is never official
    ok = True
    if off.get("hidden_seeds"):
        ok &= hidden_index(d, contract) is not None
    elif "seeds" in off:
        ok &= int(d.get("seed") or 0) in off["seeds"]
    if "slowdowns" in off:
        ok &= float(d.get("slowdown") or 0) in off["slowdowns"].get(d.get("play", "program"), [])
    if off.get("first_any"):
        ok &= d.get("first") in d["cfg"]["seats"] or d.get("first") in (d.get("sides") or {}).values()
    if "levels" in off and d["cfg"].get("level") is not None:
        ok &= int(d["cfg"]["level"]) in off["levels"]
    return bool(ok)


def line_ok(score, line: dict) -> bool:
    if "score_at_least" in line:
        return score >= line["score_at_least"]
    if "score_at_most" in line:
        return score <= line["score_at_most"]
    return False


def grade(d, r, contract, evaluate, audits=None):
    seats = d["cfg"]["seats"]
    side = d.get("sides") or {s: s for s in seats}
    cont = (d.get("continuous") or {}).get("by_side")
    replay = bool(d.get("deterministic") and r.get("state_sha") == d["state_sha"] and r.get("scores") == d["scores"]
                  and r.get("winner") == d["match_winner"] and r.get("commands_sha") == d["commands_sha"]
                  and r.get("source_sha") == d["source_sha"] and r.get("k") == d["steps"]
                  and (cont is None or r.get("continuous") == cont)
                  and (not d.get("seed_proof") or r.get("seed_commitment") == d["seed_proof"].get("commitment")))
    solo = bool(d.get("solo"))
    single = len(set(side.values())) == 1
    draw = d.get("decided_by") == "draw" and d.get("reason") == "match_over" and d.get("match_winner") is None
    complete = d.get("reason") in COMPLETE and (single or d.get("match_winner") in side.values() or draw)
    errors = bool(d.get("errors") or any(d["meter_error"].values()) or any(d["proxy_error"].values()))
    valid = bool(d.get("valid_trial") and d.get("finalized") and replay and complete and not errors)
    direct = d.get("play") == "direct"
    audits = audits or {}
    bad = {s: bool(direct and d["player_modes"].get(s) == "model" and audits.get(s, (0, []))[1]) for s in seats}
    winner = d["match_winner"]
    if any(bad.values()):                      # a no-code violation loses the match (all of them: nobody wins)
        rest = sorted({side[s] for s in seats if not bad[s]})
        winner = rest[0] if len(rest) == 1 and not single else None
    fmt = (contract.get("formats") or {}).get(d.get("format") or "", {})
    if solo:
        score = d["scores"].get(side[seats[0]], 0)
        success = valid and d.get("reason") == "match_over" and not any(bad.values()) and \
            line_ok(score, fmt.get("success", {}))
    elif single:
        success = valid and winner == side[seats[0]]
    else:
        success = valid
    out = dict(success=int(success), valid_trial=int(valid), technical_failure=int(not valid), grader_error=0,
               missing_log=0, deterministic=int(replay), match_over=int(d.get("reason") == "match_over"),
               seed=int(d.get("seed") or 0), official_config=int(official(d, contract)),
               video_rendered=int(bool(d.get("video")) or (DATA / "replay.mp4").exists()), direct_play=int(direct),
               lowlevel_actions=int(d.get("action_level") == "low"), solo=int(solo),
               no_show=int(d.get("reason") == "no_show"), abandoned=int(d.get("reason") == "abandoned"),
               draw=int(valid and draw and not any(bad.values())))    # core 0.5.2: a draw the fixture allows
    hidx = hidden_index(d, contract)
    out.update(hidden_seed=int(hidx is not None), hidden_seed_index=hidx if hidx is not None else -1)
    if cont is not None:                       # the continuous score (core 0.2.14): larger is better
        worst = float((contract.get("score") or {}).get("forfeit", 0.0))
        for s in seats:
            out[s + "_continuous_score"] = worst if bad[s] else float(cont.get(side[s], worst))
        if single:
            out["continuous_score"] = out[seats[0] + "_continuous_score"]
    ranking = d.get("ranking") or []
    for s in seats:
        out[s + "_won"] = int(valid and winner == side[s] and not bad[s])
        out[s + "_no_show"] = int(d.get("reason") == "no_show" and not (d.get("joined") or {}).get(s, True))
        if len(set(side.values())) > 2:
            out[s + "_place"] = ranking.index(side[s]) + 1 if valid and side[s] in ranking else 0
        out[s + "_transient_api_errors"] = int(d["transient_api_errors"].get(s, 0))
        out[s + "_unrecovered_api_errors"] = int(d["unrecovered_api_errors"].get(s, 0))
        out[s + "_api_retries"] = int((d.get("api_retries") or {}).get(s, 0))           # recorded only
        out[s + "_api_wait_s"] = float((d.get("api_wait_s") or {}).get(s, 0.0))
        if direct:
            out[s + "_nocode_tool_calls"] = int(audits.get(s, (0, []))[0])
            out[s + "_nocode_violations"] = len(audits.get(s, (0, []))[1])
            out[s + "_nocode_forfeit"] = int(bad[s])
    out.update(evaluate(d))
    if ((d.get("taskspec") or {}).get("overrides")):
        out["official_config"] = 0             # core 0.3.0: an experiment (runtime overrides) is never official
    v = verdict_of(d, out)                     # core 0.3.0: the failure class as numbers (verdict.json: the text)
    if v["status"] == "void" and out["valid_trial"]:   # a no_show without a session: void, never a result
        out.update(valid_trial=0, technical_failure=1, success=0, **{s + "_won": 0 for s in seats})
    out.update(failure_agent=int(v["failure"]["class"] == "agent"),
               failure_infrastructure=int(v["failure"]["class"] == "infrastructure"),
               failure_external=int(v["failure"]["class"] == "external_provider"), void=int(v["status"] == "void"),
               t0_barrier=int((d.get("t0") or {}).get("source") == "barrier"))
    if v.get("sides"):                         # FWRACE 10-20: each side's own class (more than two sides)
        for s in seats:
            x = v["sides"].get(side[s])
            if x is None:
                continue
            out[s + "_failure_agent"] = int(x["failure"]["class"] == "agent")
            out[s + "_failure_infrastructure"] = int(x["failure"]["class"] == "infrastructure")
            out[s + "_side_void"] = int(x["status"] == "void")
            if x["status"] == "void" and s + "_place" in out:
                out[s + "_place"] = 0          # a side that never played has no place
    if (contract.get("official") or {}).get("hidden_seeds"):
        # core 0.2.19: once the sport registered a hidden seed set (frozen), only a match on a registered hidden seed of
        # its cell is official, whatever the sport's own official_config says (its legacy public-seed rule); the
        # sport's rule (e.g. its slowdowns) can only lower the value
        out["official_config"] = int(out.get("official_config") == 1 and hidx is not None)
    return out


def verdict_of(d, out, error: str | None = None) -> dict:
    """verdict.json (core 0.3.0; module text): the status and failure class of the trial from final.json `d` and the
    reward fields `out` (grade); `error`: the grader crashed (void / infrastructure). With more than two sides it also
    has `sides` (sides_of: each side's own status and failure class) and the trial's evidence names every side that
    dropped out (FWRACE 10-20)."""
    v = _verdict_of(d, out, error)
    if d and len(set((d.get("sides") or {}).values())) > 2:
        v["sides"] = sides_of(d, v)
        ev = v["failure"]["evidence"]
        for side, x in v["sides"].items():
            if x["failure"]["class"] != "none" and v["status"] == "decided":
                ev.append(f"side {side}: {x['result']} {x['status']} / {x['failure']['class']} ({x['failure']['reason']})")
        v["failure"]["evidence"] = ev[:20]
    return v


def _verdict_of(d, out, error: str | None = None) -> dict:
    """The trial's status and failure class (verdict_of without `sides`)."""
    ts = (d or {}).get("taskspec") or {}
    base = {"taskspec_sha256": ts.get("sha256"), "overrides": ts.get("overrides") or {}}

    def verdict(status, cls, reason, evidence=()):
        return {"status": status, "valid_trial": status == "decided", "failure": {"class": cls, "reason": reason,
                                                                                   "evidence": list(evidence)[:20]},
                **base}
    if error is not None or not d:
        return verdict("void", "infrastructure", "grader_error", [str(error)[:300]] if error else [])
    seats = (d.get("cfg") or {}).get("seats") or []
    valid = bool(out.get("valid_trial"))
    reason = d.get("reason")
    if d.get("errors"):
        return verdict("void", "infrastructure", str(d["errors"][0].get("where") or "error"),
                       [f"{e.get('where')}: {str(e.get('error'))[:200]}" for e in d["errors"]])
    meter = sorted(s for s, x in (d.get("meter_error") or {}).items() if x)
    if meter:
        return verdict("void", "infrastructure", "metering", [f"no metering: seat {s}" for s in meter])
    proxy = sorted(s for s, x in (d.get("proxy_error") or {}).items() if x)
    if proxy:
        why = d.get("api_failure_reason") or {}
        return verdict("void", "external_provider", "proxy_error", [f"seat {s}: {why.get(s)}" for s in proxy])
    if not d.get("finalized"):
        return verdict("void", "infrastructure", "not_finalized")
    if reason in COMPLETE and not out.get("deterministic"):
        return verdict("void", "infrastructure", "replay", ["the fresh-process replay does not match the match"])
    joined = d.get("joined") or {}
    if reason == "incomplete" or (reason == "collected" and seats and not any(joined.get(s) for s in seats)):
        t0 = d.get("t0") or {}
        missing = [s for s in seats if s not in (t0.get("arrivals") or {})] if t0 else []
        if missing:
            return verdict("void", "infrastructure", "no_session", [f"seat {s} never opened its session"
                                                                    for s in missing])
        return verdict("void", "agent", "nobody_started", [f"seat {s} never sent start" for s in seats
                                                            if not joined.get(s)])
    if reason == "collected":
        return verdict("void", "none", "unfinished", ["the player sessions ended before the match"])
    if valid and reason == "match_over":
        bad = sorted(s for s in seats if out.get(f"{s}_nocode_forfeit"))
        if bad:
            return verdict("decided", "agent", "nocode_violation", [f"seat {s}" for s in bad])
        return verdict("decided", "none", None)
    t0 = d.get("t0") or {}
    if reason == "no_show" and t0.get("source") in ("barrier", "barrier_timeout"):
        # a seat that never opened its session (the harness adapter opens it before the agent starts): the harness or
        # its container never came up, not the agent's failure (the coordinator's decision of 2026-10-19). A seat that
        # opened its session and never started stays the agent's no_show.
        never = [s for s in seats if not joined.get(s, True) and s not in (t0.get("arrivals") or {})]
        if never:
            return verdict("void", "infrastructure", "no_session", [f"seat {s} never opened its session" for s in never])
    if valid and reason in FORFEITS:
        return verdict("decided", "agent", reason, [f"seat {d.get('forfeiting')}"] if d.get("forfeiting") else [])
    return verdict("void", "infrastructure", str(reason or "invalid"), [f"reason {reason}, valid_trial 0"])


def sides_of(d, v) -> dict:
    """verdict.json `sides` (FWRACE 10-20): each side's own reading in a match of more than two sides, where one side
    can drop out while the others play on (a race: Match.retire). From final.json side_outcome and t0 and the trial's
    verdict `v`: a void trial voids every side with the trial's class; a side that retired (dnf) or forfeited because
    a seat of it never opened its session (no_show and not in t0.arrivals: its harness or container never came up) is
    void / infrastructure, reason no_session (the coordinator's decision of 2026-10-19, per side); any other dnf or
    forfeit (it opened its session, then missed a review, ran out of time, stopped, was disqualified) is decided /
    agent with the side's own reason; a ranked, won, lost or solo side is decided / none.
    {side: {"result", "place", "status", "failure": {"class", "reason"}}}; {} without side_outcome (older cores)."""
    so = (d or {}).get("side_outcome") or {}
    t0 = d.get("t0") or {}
    arrivals = t0.get("arrivals") or {}
    barrier = t0.get("source") in ("barrier", "barrier_timeout")
    seat_side = d.get("sides") or {}
    out = {}
    for side, o in so.items():
        seats = [s for s, x in seat_side.items() if x == side] or [side]
        res, why = o.get("result"), o.get("why")
        if v["status"] == "void" or res == "void":
            st, cls, rsn = "void", v["failure"]["class"], v["failure"]["reason"]
        elif res in ("dnf", "forfeit"):
            if why == "no_show" and barrier and any(s not in arrivals for s in seats):
                st, cls, rsn = "void", "infrastructure", "no_session"
            else:
                st, cls, rsn = "decided", "agent", why
        else:
            st, cls, rsn = "decided", "none", None
        out[side] = {"result": res, "place": o.get("place") if st == "decided" else None, "status": st,
                     "failure": {"class": cls, "reason": rsn}}
    return out


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    try:
        contract = json.loads((HERE / "contract.json").read_text())
        evaluate = _load("sport_grade").evaluate
        d, r = (json.loads((DATA / f).read_text()) for f in ("final.json", "replay_check.json"))
        audits = None
        if d.get("play") == "direct":
            nmod = _load("nocode_audit")                     # the players' no-code audit (players/nocode/)
            # calls the gateway blocked never reached the agent, so they are not judged (direct-native/1.1 rule)
            audits = {s: nmod.nocode_audit(DATA / f"think_calls_{s}.jsonl",
                                           skip_ids=nmod.gate_blocked_ids(DATA / f"direct_gate_{s}.jsonl"))
                      for s in d["cfg"]["seats"]}
            (LOG / "nocode_audit.json").write_text(json.dumps({s: dict(tool_calls=a[0], violations=a[1][:50])
                                                               for s, a in audits.items()}, indent=1))
        out = grade(d, r, contract, evaluate, audits)
        verdict = verdict_of(d, out)
        hs = (contract.get("official") or {}).get("hidden_seeds") or {}
        (LOG / "versions.json").write_text(json.dumps({
            "versions": d.get("versions"), "renderer": d.get("renderer"),
            "seed_set": {"sha256": hs.get("sha256"), "counts": hs.get("counts"), "index": hidden_index(d, contract)}
            if hs else None,
            "continuous_score": {k: (d.get("continuous") or {}).get(k) for k in ("name", "from", "higher_is_better")}
            if d.get("continuous") else None}))
        for f in ("final.json", "replay_check.json", "episode.jsonl", "replay.mp4"):
            if (DATA / f).exists():
                shutil.copy(DATA / f, LOG / f)
    except Exception as e:  # noqa: BLE001
        print(type(e).__name__, str(e))
        out = dict(success=0, valid_trial=0, technical_failure=1, grader_error=1,
                   missing_log=int(not (DATA / "final.json").exists()), failure_agent=0, failure_infrastructure=1,
                   failure_external=0, void=1, t0_barrier=0)
        verdict = verdict_of(None, out, f"{type(e).__name__}: {e}")
    assert all(isinstance(v, (int, float)) for v in out.values())
    (LOG / "verdict.json").write_text(json.dumps(verdict))       # core 0.3.0: the verifier's reading (text)
    (LOG / "reward.json").write_text(json.dumps(out))
    (LOG / "reward.txt").write_text(str(out["success"]) + "\n")
    print(out)


if __name__ == "__main__":
    sys.exit(main())
