"""The growth re-test's results (framework/growth): jobs + their result files -> RES (eo-growth/1).

Per job (a re-test match): valid (the verdict valid, or valid_waived = only under_resourced, the CPU seat), the value
    duel   the program side's score share against the opponent (score.share of the World's scores)
    solo   the program's score on the unit; the RATIO to the reference's score on the same unit and seed
    drill  the World's drill rows (final.json drill.rows), reduced by the sport's drill_features()
and the record features of the match (sports/<sport>/retest_metrics.py features(final, events, seat)).
Per line and checkpoint: per opponent the mean share with its seed-bootstrap 95 % interval; overall the mean over
the opponents (seeds resampled jointly); solo the mean ratio over units x seeds; the paired difference of each
checkpoint against the line's first (same opponents and seeds only). Then the capability tree (captree.evaluate).

Invalid jobs, jobs whose program never acted, and jobs with a model call (the gateway not cut) are left out and
counted under `excluded`; gpu_needed lists the checkpoints to re-run in a GPU slot.

A team re-test job (kind team, plan.plan_team) gives one row per side line, kind replay as a duel re-test row: the
side's score share against the other side (opponent = the other side's line, tier `peer`), the side's record
features; a side whose programs never acted is left out (never_acted) as a duel program would be, the other side's
row stands (its opponent's frozen programs failing is part of what the other side met, as a duel's opponent).
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

from . import captree, config as C, record, score as S
from .queue import check_plan, jobs_of, waived


def _side(r: dict, me: str) -> str:
    return (r.get("sides") or {}).get(me, me)


def _scores(r: dict) -> dict:
    return r.get("wscores") or r.get("scores") or {}


def job_value(job: dict, r: dict, final: dict | None = None) -> float | None:
    sc = _scores(r)
    side = _side(r, job.get("plays_as") or "A")
    own = sc.get(side)
    if job["kind"] == "replay" and job.get("opponent") is not None:
        if len(sc) == 1 and final:              # a World whose scores name only the seat (beach volleyball vs its scripted
            cont = (((((final.get("result") or {}).get("sides") or {}).get(side) or {}).get("metrics") or {}).get("continuous"))
            if isinstance(cont, (int, float)):  # pair): the result's own share, never own / (own + 0)
                return float(cont)
        other = sum(v for k, v in sc.items() if k != side and isinstance(v, (int, float)))
        return S.share(own, other)
    return float(own) if isinstance(own, (int, float)) else None


def side_jobs(j: dict) -> list:
    """A team job as one duel-shaped job per side line (the side plays as `plays_as`, its opponent is the other
    side); any other job as it is."""
    if j.get("kind") != "team":
        return [j]
    out = []
    sides = j.get("sides") or {}
    for side, sp in sorted(sides.items()):
        if not sp.get("line"):
            continue
        other = [o for o in sorted(sides) if o != side]
        opp = ",".join(sides[o].get("line") or o for o in other)
        out.append(dict(j, id=f"{j['id']}:{side}", res_id=j["id"], kind="replay", team_side=side, plays_as=side,
                        line=sp["line"], label=sp.get("label") or sp["line"], cp=sp.get("cp"), match=sp.get("match"),
                        opponent=opp, tier=C.PEER))
    return out


def rows_of(jobs: list, work: Path, cfg: dict, events: bool = True) -> tuple[list, dict]:
    check_plan(work, jobs)                  # a result counts only for the job it records (queue.PLAN_KEYS)
    rows, excluded = [], defaultdict(list)
    sport = C.dir_of(cfg)                   # the sport directory of its retest_metrics.py (config `dir`)
    ev_needed = events and record.needs_events(sport)
    jobs = [x for j in jobs for x in side_jobs(j)]
    for j in jobs:
        f = Path(work) / "res" / f"{j.get('res_id') or j['id']}.json"
        if not f.is_file():
            excluded["missing"].append(j["id"])
            continue
        r = json.loads(f.read_text())
        row = {k: j.get(k) for k in ("id", "kind", "line", "label", "cp", "match", "opponent", "tier", "seed", "unit",
                                     "drill", "case", "which", "state", "state_flag", "world_image")}
        row["slowdown"] = (j.get("env") or {}).get("RCB_SLOWDOWN")
        wv = waived(r)
        row.update(valid=bool(r.get("valid") or wv), waived=bool(wv and not r.get("valid")), faults=r.get("faults"), error=(r.get("error") or "")[:300] or None,
                   gpu_needed=bool(r.get("gpu_needed")), gateway_cut_ok=r.get("gateway_cut_ok"),
                   program_acted=r.get("program_acted"), run_dir=r.get("run_dir"), site=r.get("site"),
                   wall_s=(r.get("ended", 0) - r.get("started", 0)) or None)
        me = j.get("plays_as") or "A"
        mine = (r.get("seats") or {}).get(me) or {}
        row["gateway"] = mine.get("gateway_requests")
        if j.get("team_side"):                  # the side's seats' gateway logs, summed
            gs = [((r.get("seats") or {}).get(s) or {}).get("gateway_requests")
                  for s in ((j.get("sides") or {}).get(j["team_side"]) or {}).get("seats") or {}]
            gs = [g for g in gs if g]
            row["gateway"] = {k: sum(int(g.get(k) or 0) for g in gs) for k in ("requests", "model_calls", "refused")} \
                if gs else None
            tcs = r.get("team_copy") or {}            # the side's restored team workspace copies (runjob)
            row["team_copy"] = {s: (tcs.get(s) or {}).get("state")
                                for s in ((j.get("sides") or {}).get(j["team_side"]) or {}).get("seats") or {}} \
                if tcs else None
        if r.get("error") or not row["valid"]:
            excluded["invalid"].append(j["id"])
            rows.append(row)
            continue
        if r.get("no_play"):                    # a "valid" game nobody played (0 world steps, a seat never joined)
            excluded["no_play"].append(j["id"])
            row["valid"] = False
            rows.append(row)
            continue
        acted = (r.get("sides_acted") or {}).get(j["team_side"]) if j.get("team_side") else r.get("program_acted")
        if j["kind"] != "reference" and not acted:
            excluded["never_acted"].append(j["id"])
            row["valid"] = False
            rows.append(row)
            continue
        if j["kind"] != "reference" and r.get("gateway_cut_ok") is False:
            excluded["model_called"].append(j["id"])
            row["valid"] = False
            rows.append(row)
            continue
        row["value"] = job_value(j, r)
        if r.get("run_dir") and Path(r["run_dir"]).is_dir():
            final, evs = record.load(r["run_dir"], events=ev_needed and j["kind"] != "drill")
            row["value"] = job_value(j, r, final)
            row["features"] = record.features(sport, final, evs, _side(r, me))
            if j["kind"] == "drill":
                mod = record.metrics_module(sport)
                drows = ((final.get("drill") or {}).get("rows")) or ((r.get("drill") or {}).get("rows")) or []
                row["drill_rows"] = len(drows)
                row["drill_features"] = (mod.drill_features(j.get("drill"), drows)
                                         if mod and hasattr(mod, "drill_features") else {})
        rows.append(row)
    return rows, dict(excluded)


def summarise(rows: list, cfg: dict) -> dict:
    kind = cfg["kind"]
    ok = [x for x in rows if x.get("valid") and x.get("value") is not None and x["kind"] in ("replay", "reference")]
    ref = {(x["unit"], x["seed"]): x["value"] for x in ok if x["kind"] == "reference"}
    r = cfg["retest"]
    out = defaultdict(dict)
    order = defaultdict(list)
    for x in rows:
        if x["kind"] in ("replay", "drill") and x["cp"] not in order[x["line"]]:
            order[x["line"]].append(x["cp"])
    for line, cps in order.items():
        order[line] = sorted(cps, key=lambda c: (int(c.split(":")[1]), c.split(":")[0] != "kickoff"))
    tables = {}
    for line, cps in order.items():
        for cp in cps:
            mine = [x for x in ok if x["line"] == line and x["cp"] == cp and x["kind"] == "replay"]
            if kind == "duel":
                tab = defaultdict(dict)
                for x in mine:
                    tab[x["opponent"]][x["seed"]] = x["value"]
                per = {o: S.boot(v) for o, v in tab.items()}
                tables[(line, cp)] = {o: dict(v) for o, v in tab.items()}
                out[line][cp] = {"per_opponent": per, "overall": S.boot_joint(tab),
                                 "tiers": {x["opponent"]: x["tier"] for x in mine}}
            else:
                vals = {}
                raw = {}
                for x in mine:
                    rr = S.ratio(x["value"], ref.get((x["unit"], x["seed"])), r.get("direction", "higher"),
                                 r.get("dnf", 0.0))
                    raw[f"{x['unit']}|{x['seed']}"] = x["value"]
                    if rr is not None:
                        vals[f"{x['unit']}|{x['seed']}"] = rr
                tables[(line, cp)] = {"ratio": vals}
                out[line][cp] = {"overall": S.boot(vals), "raw": S.boot(raw),
                                 "reference_units": sum(1 for v in ref.values() if v is not None)}
    paired = defaultdict(dict)
    for line, cps in order.items():
        if not cps:
            continue
        a = tables.get((line, cps[0]))
        for cp in cps[1:]:
            b = tables.get((line, cp))
            if not a or not b:
                continue
            if kind == "duel":
                per = {o: S.paired(a[o], b[o]) for o in a if o in b}
                mean_a = {s: sum(a[o][s] for o in a if s in a[o] and s in b.get(o, {})) for s in
                          {s for o in a for s in a[o]}}
                ov = {}
                for s in mean_a:
                    pairs = [(a[o][s], b[o][s]) for o in a if s in a[o] and o in b and s in b[o]]
                    if pairs:
                        ov[s] = (sum(p[0] for p in pairs) / len(pairs), sum(p[1] for p in pairs) / len(pairs))
                paired[line][cp] = {"per_opponent": per,
                                    "overall": S.paired({s: v[0] for s, v in ov.items()},
                                                        {s: v[1] for s, v in ov.items()})}
            else:
                paired[line][cp] = {"overall": S.paired(a["ratio"], b["ratio"])}
    return {"scores": dict(out), "paired": dict(paired), "order": dict(order)}


def collect(job_files, work, cfg, events: bool = True) -> dict:
    jobs = jobs_of(job_files)
    team = any(j.get("kind") == "team" for j in jobs)
    if team and cfg.get("format") != "team":
        cfg = C.team_view(cfg) or cfg            # the team format's re-test: the duel's, with the team task
    rows, excluded = rows_of(jobs, Path(work), cfg, events)
    sm = summarise(rows, cfg)
    labels = {}
    for j in (x for j in jobs for x in side_jobs(j)):
        labels.setdefault(j["line"], j.get("label") or j["line"])
    tree = captree.evaluate(rows, sm, cfg)
    gw = [x for x in rows if x["kind"] != "reference" and x.get("gateway") is not None]
    return {"schema": "eo-growth/1", "sport": cfg["sport"], "kind": cfg["kind"], "config": cfg.get("_path"),
            **({"format": "team", "task": cfg["retest"].get("task")} if team else {}),
            "names": {"en": cfg.get("en") or cfg["sport"], **C.lang_fields(cfg)},
            "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "labels": labels, "rows": rows, "excluded": excluded,
            **sm, "tree": tree,
            "gateway": {"replayed_jobs_with_log": len(gw),
                        "model_calls": sum(int((x["gateway"] or {}).get("model_calls") or 0) for x in gw),
                        "requests": sum(int((x["gateway"] or {}).get("requests") or 0) for x in gw),
                        "refused": sum(int((x["gateway"] or {}).get("refused") or 0) for x in gw)},
            "gpu_needed": sorted({f"{x['line']} {x['cp']}" for x in rows if x.get("gpu_needed")}),
            "tiers": {o["id"]: o["tier"] for o in C.opponents(cfg, False)}}
