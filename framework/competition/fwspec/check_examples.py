#!/usr/bin/env python3
"""Check the framework spec v1 draft: every schema is valid draft-07 JSON Schema, every example record validates
against the schema its `schema` field names, and the cross-record rules hold (digest chain, slots, fixtures, runs,
verdicts, ledgers). Example digests are the first 8 hex characters of the real sha256 (see common.schema.yaml).

    python3 check_examples.py            # check; exit 1 on any error
    python3 check_examples.py --fill     # also rewrite wrong digest values in examples/*.yaml (textual, to a fixpoint)
    python3 check_examples.py --fill --only B_round_robin.yaml   # rewrite only the named file(s) (repeatable)

Digest rule (task-release.schema.yaml): digest(x) = sha256(JCS(x)); JCS is approximated by sorted keys, no spaces,
integral floats written as integers. Standard library + PyYAML + jsonschema only.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict

import jsonschema
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "examples")
DIGEST_LEN = 8
ERRORS: list[str] = []
WARNINGS: list[str] = []
FINDINGS: list[str] = []          # spec findings the examples surface on purpose (reported, not errors)


def err(msg):
    ERRORS.append(msg)


def warn(msg):
    WARNINGS.append(msg)


# ------------------------------------------------------------------ canonical JSON and digests
def _norm(x):
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("non-finite number")
        return int(x) if x.is_integer() else x
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    return x


def jcs(x) -> bytes:
    return json.dumps(_norm(x), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def dg(x) -> str:
    return "sha256:" + hashlib.sha256(jcs(x)).hexdigest()[:DIGEST_LEN]


def without(rec, *keys):
    return {k: v for k, v in rec.items() if k not in keys}


# ------------------------------------------------------------------ schemas
def load_schemas():
    by_id, by_type = {}, {}
    for f in sorted(glob.glob(os.path.join(HERE, "*.schema.yaml"))):
        s = yaml.safe_load(open(f, encoding="utf-8"))
        try:
            jsonschema.Draft7Validator.check_schema(s)
        except jsonschema.SchemaError as e:
            err(f"{os.path.basename(f)}: not a valid draft-07 schema: {e.message}")
        by_id[s["$id"]] = s
        if s.get("title", "").startswith("eo-"):
            by_type[s["title"]] = s
    return by_id, by_type


def validator(schema, store):
    resolver = jsonschema.RefResolver(base_uri=schema["$id"], referrer=schema, store=store)
    return jsonschema.Draft7Validator(schema, resolver=resolver)


# ------------------------------------------------------------------ examples
def load_examples():
    recs = []                                  # (file, index, record)
    for f in sorted(glob.glob(os.path.join(EX, "*.yaml"))):
        try:
            docs = list(yaml.safe_load_all(open(f, encoding="utf-8")))
        except yaml.YAMLError as e:
            err(f"{os.path.basename(f)}: YAML error: {e}")
            continue
        for i, d in enumerate(docs):
            if d is None:
                continue
            if not isinstance(d, dict) or "schema" not in d:
                err(f"{os.path.basename(f)}#{i}: a record must be a mapping with a `schema` field")
                continue
            recs.append((os.path.basename(f), i, d))
    return recs


def where(f, i, r):
    key = (r.get("run_id") or r.get("fixture_id") or r.get("entry_id") or r.get("task_key") or r.get("competition_id")
           or r.get("season_id") or r.get("backend_id") or r.get("title") or "")
    return f"{f}#{i} {r['schema']} {key}"


def bad_keys(x, path=""):
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            if not isinstance(k, str):
                out.append(f"{path}/{k!r}")
            out += bad_keys(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out += bad_keys(v, f"{path}[{i}]")
    return out


# ------------------------------------------------------------------ cross-record checks
def derive_format(ts) -> str:
    sides = ts["slots"]["sides"]
    entrant_seats = sum(len(s.get("seats") or []) for s in sides if s["kind"] == "entrant")
    entrant_sides = [s for s in sides if s["kind"] == "entrant"]
    if len(sides) > 2:
        return "multi"
    if any(len(s.get("seats") or []) > 1 for s in entrant_sides):
        return "team"
    if len(entrant_sides) == 2:
        return "duel"
    if entrant_seats == 1:                       # named by what the sport is (Chi 11-05; framework/task/spec.py)
        fmt = ((ts.get("world") or {}).get("params") or {}).get("format")
        if fmt == "solo":
            return "solo"
        return "match" if (fmt or "").startswith("match") or any(s["kind"] == "platform" for s in sides) else "solo"
    return "?"


def entrant_seats(ts) -> dict:
    """seat -> side for every entrant seat."""
    out = {}
    for s in ts["slots"]["sides"]:
        for seat in s.get("seats") or []:
            out[seat["id"]] = s["id"]
    return out


def check_taskspec(w, ts):
    sl = ts["slots"]
    robots = [r["id"] for r in sl["robots"]]
    if len(set(robots)) != len(robots):
        err(f"{w}: robot ids repeat")
    seen = []
    side_ids = [s["id"] for s in sl["sides"]]
    if len(set(side_ids)) != len(side_ids):
        err(f"{w}: side ids repeat")
    seat_ids = []
    for s in sl["sides"]:
        seen += s["robots"]
        if s["kind"] == "entrant":
            mine = [r for seat in s["seats"] for r in seat["robots"]]
            if sorted(mine) != sorted(s["robots"]):
                err(f"{w}: side {s['id']}: its seats' robots {mine} are not exactly its robots {s['robots']}")
            seat_ids += [seat["id"] for seat in s["seats"]]
    if sorted(seen) != sorted(robots):
        err(f"{w}: every robot must belong to exactly one side (sides have {sorted(seen)}, robots {sorted(robots)})")
    if len(set(seat_ids)) != len(seat_ids):
        err(f"{w}: seat ids repeat")
    if not set(sl["first"]["choices"]) <= set(side_ids):
        err(f"{w}: first.choices {sl['first']['choices']} must be sides")
    f = derive_format(ts)
    if f != ts["format"]:
        err(f"{w}: format {ts['format']!r} but the slots give {f!r}")
    if {"athlete": "skill", "engineer": "joint"}[ts["track"]] != ts["action_layer"]:
        err(f"{w}: track {ts['track']} needs action_layer {'skill' if ts['track'] == 'athlete' else 'joint'}")
    t, a = ts["timing"], ts["action"]
    rt = ts["protocol"] == "realtime"
    if rt:
        if not t["control_dt_s"] or not t["slowdown"] or t["period_s"] is None:
            err(f"{w}: a realtime task needs control_dt_s, slowdown and period_s")
        elif abs(t["control_dt_s"] * t["slowdown"] - t["period_s"]) > 1e-9:
            err(f"{w}: period_s {t['period_s']} != control_dt_s x slowdown {t['control_dt_s'] * t['slowdown']}")
        if t["clock_s"] is not None:
            err(f"{w}: a realtime task has no chess clock (clock_s null)")
        if not a["batch"]:
            warn(f"{w}: realtime without batch acts")
    else:
        if t["clock_s"] is None:
            err(f"{w}: a turn-based task needs clock_s")
        if a["batch"]:
            err(f"{w}: turn-based tasks take no batch")
    want = a["layer_delay_steps"] + 1                       # core 0.5.0: e = r + L, no reaction delay
    if a["in_flight_per_robot"] != want:
        warn(f"{w}: in_flight_per_robot {a['in_flight_per_robot']} != layer_delay_steps + 1 = {want}")
    tm = ts["termination"]
    if tm["max_sim_s"] > tm["max_units"] * tm["max_unit_sim_s"] + 1e-9:
        err(f"{w}: max_sim_s exceeds max_units x max_unit_sim_s")
    if rt:
        bound = (t["prepare_s"] + t["start_barrier"]["lead_s"] + tm["max_units"] * ts["review"]["window_s"]
                 + tm["max_sim_s"] * t["slowdown"])
        if abs(bound - tm["wall_bound_s"]) > 1:
            err(f"{w}: wall_bound_s {tm['wall_bound_s']} but prepare + lead + units x review + sim x slowdown = {bound:g}")
        if tm["wall_bound_s"] > t["wall_cap_s"]:
            err(f"{w}: wall_bound_s {tm['wall_bound_s']:g} > wall_cap_s {t['wall_cap_s']:g}: legal play can hit the "
                "platform cap")
    v = ts["validity"]
    if v["unit"] == "side" and not (v["separable_results"] and v["separable_test_ref"]):
        err(f"{w}: validity.unit side needs separable_results true and a separable_test_ref")
    if v["unit"] == "match" and v["separable_results"]:
        warn(f"{w}: separable results but match-level voiding")
    p = ts["practice"]
    if p["access"] != "throughout" or p["package"] != "open":
        warn(f"{w}: practice {p['access']} / {p['package']}: research variant only, never an official task")
    for s in sl["sides"]:
        if s["kind"] == "platform" and not s["controller"].get("category"):
            warn(f"{w}: platform side {s['id']} has no controller.category (the agent-facing opponent category)")
        if s["kind"] == "platform" and s["controller"]["ref"] not in ("opponent_l1", "opponent_l2", "opponent_l3",
                                                                       "opponent_l4", "opponent", "reference"):
            warn(f"{w}: platform controller ref {s['controller']['ref']!r} (expected a lock private entry name)")


def main(fill=False, only=()):
    store, by_type = load_schemas()
    recs = load_examples()
    for f, i, r in recs:
        for k in bad_keys(r):
            err(f"{f}#{i}: non-string key {k} (a YAML 1.1 boolean such as on / off / yes / no?)")
        s = by_type.get(r["schema"])
        if s is None:
            err(f"{where(f, i, r)}: no schema named {r['schema']!r}")
            continue
        for e in sorted(validator(s, store).iter_errors(r), key=lambda e: list(e.absolute_path)):
            path = "/".join(str(p) for p in e.absolute_path)
            err(f"{where(f, i, r)}: {path}: {e.message[:300]}")

    by = defaultdict(list)
    for f, i, r in recs:
        by[r["schema"]].append((where(f, i, r), r))

    def one(kind, key, val):
        got = [r for _, r in by[kind] if r.get(key) == val]
        return got[0] if len(got) == 1 else None

    fixes: dict[str, str] = {}             # old digest value -> computed value

    def expect(w, field, have, want):
        if have != want:
            err(f"{w}: {field} is {have} but should be {want}")
            if isinstance(have, str) and have.startswith("sha256:"):
                if fixes.get(have, want) != want:
                    err(f"fill conflict: {have} would become both {fixes[have]} and {want}")
                fixes[have] = want

    # entries
    entries = {}
    for w, e in by["eo-entry/1"]:
        expect(w, "entry_digest", e["entry_digest"], dg(without(e, "entry_digest")))
        if e["entry_id"] != f"{e['entrant']}@v{e['version']}":
            err(f"{w}: entry_id must be entrant@v<version>")
        if e["entry_id"] in entries and entries[e["entry_id"]] != e:
            err(f"{w}: two different records for {e['entry_id']}")
        entries[e["entry_id"]] = e
    # task specs, locks, releases
    specs, releases = {}, {}
    for w, ts in by["eo-taskspec/1"]:
        check_taskspec(w, ts)
        specs.setdefault(ts["task_key"], []).append(ts)
    locks = {}
    for w, lk in by["eo-task-lock/1"]:
        cand = specs.get(lk["task_key"]) or []
        if len(cand) != 1:
            err(f"{w}: needs exactly one TaskSpec with task_key {lk['task_key']} (found {len(cand)})")
        else:
            expect(w, "taskspec.digest", lk["taskspec"]["digest"], dg(cand[0]))
        locks.setdefault(lk["task_key"], []).append(lk)
    for w, rel in by["eo-task-release/1"]:
        lk = (locks.get(rel["task_key"]) or [None])[0]
        ts = (specs.get(rel["task_key"]) or [None])[0]
        if lk is None or ts is None:
            err(f"{w}: no lock / TaskSpec for {rel['task_key']}")
            continue
        pre = rel["preimage"]
        expect(w, "preimage.taskspec", pre["taskspec"], dg(ts))
        expect(w, "preimage.instruction", pre["instruction"], lk["instruction"]["digest"])
        expect(w, "preimage.lock", pre["lock"], dg(without(lk, "provenance")))
        expect(w, "release", rel["release"], dg({"schema": "eo-task-release/1", **pre}))
        if rel["status"] == "frozen" and not rel["frozen_at"]:
            err(f"{w}: a frozen release needs frozen_at")
        releases[rel["release"]] = (rel, ts, lk)
    # fixtures
    fixtures, aliases = {}, defaultdict(dict)          # competition -> entrant -> code
    for w, fx in by["eo-fixture/1"]:
        expect(w, "fixture_digest", fx["fixture_digest"], dg(without(fx, "fixture_digest")))
        if fx["fixture_id"] in fixtures:
            err(f"{w}: fixture id repeats")
        fixtures[fx["fixture_id"]] = fx
        got = releases.get(fx["task"]["release"])
        if got is None:
            err(f"{w}: task release {fx['task']['release']} not among the example releases")
            continue
        rel, ts, lk = got
        if rel["task_key"] != fx["task"]["key"]:
            err(f"{w}: task key {fx['task']['key']} but the release is {rel['task_key']}")
        if fx["kind"] == "official" and rel["status"] != "frozen":
            err(f"{w}: an official fixture needs a frozen release")
        seats = entrant_seats(ts)
        if set(fx["seats"]) != set(seats):
            err(f"{w}: seats {sorted(fx['seats'])} must be exactly the task's entrant seats {sorted(seats)}")
        if set(fx["codes"]) != set(fx["seats"]):
            err(f"{w}: codes must name every seat")
        for seat, ref in fx["seats"].items():
            e = entries.get(ref["entry"])
            if e is None:
                err(f"{w}: entry {ref['entry']} not among the example entries")
                continue
            expect(w, f"seats.{seat}.entry_digest", ref["entry_digest"], e["entry_digest"])
            if fx["kind"] == "official" and e["kind"] != "agent":
                err(f"{w}: a built-in player in an official fixture")
            if fx["competition"]:
                code = fx["codes"].get(seat)
                prev = aliases[fx["competition"]].setdefault(e["entrant"], code)
                if prev != code:
                    err(f"{w}: entrant {e['entrant']} has code {code} here and {prev} elsewhere in "
                        f"{fx['competition']}")
        if len(set(fx["codes"].values())) != len(fx["codes"]) and \
                len({r["entry"] for r in fx["seats"].values()}) == len(fx["seats"]):
            err(f"{w}: two different entries share a code")
        if fx["first"] not in ts["slots"]["first"]["choices"]:
            err(f"{w}: first {fx['first']} not in {ts['slots']['first']['choices']}")
        sd = fx["seed"]
        if sd["kind"] == "dev" and sd["value"] not in ts["seeds"]["dev"]:
            err(f"{w}: dev seed {sd['value']} not in the task's public dev seeds {ts['seeds']['dev']}")
        if sd["kind"] == "hidden" and f"/{ts['seeds']['cell']}/" not in sd["ref"]:
            err(f"{w}: hidden seed {sd['ref']} is not from the task's cell {ts['seeds']['cell']}")
        if fx["continuity"] != ts["continuity"]:
            err(f"{w}: continuity {fx['continuity']} but the task release is the {ts['continuity']} variant")
        if set(fx["carry_in"]) != set(fx["seats"]):
            err(f"{w}: carry_in must name every seat")
        for seat, c in fx["carry_in"].items():
            if (fx["continuity"] == "fresh") != (c == "none"):
                err(f"{w}: carry_in.{seat} {c!r} does not fit continuity {fx['continuity']}")
    # evidence and verdicts
    reports = {wr["run_id"]: wr for _, wr in by["eo-world-report/1"]}
    evidence = {}
    for w, ev in by["eo-evidence/1"]:
        for it in ev["items"]:
            if it["name"] == "world_report" and ev["run_id"] in reports:
                expect(w, "items.world_report.digest", it["digest"], dg(reports[ev["run_id"]]))
        expect(w, "evidence_digest", ev["evidence_digest"], dg({"items": ev["items"], "missing": ev["missing"]}))
        evidence[ev["run_id"]] = ev
    verdicts = {}
    for w, v in by["eo-verdict/1"]:
        verdicts[v["run_id"]] = v
        ev = evidence.get(v["run_id"])
        if ev is None:
            err(f"{w}: no evidence record for {v['run_id']}")
        else:
            expect(w, "evidence_digest", v["evidence_digest"], ev["evidence_digest"])
        fx = fixtures.get(v["fixture_id"])
        if fx is None:
            err(f"{w}: unknown fixture")
            continue
        _, ts, lk = releases.get(fx["task"]["release"], (None, None, None))
        if ts is None:
            continue
        expect(w, "task_release", v["task_release"], fx["task"]["release"])
        expect(w, "judge.rules", v["judge"]["rules"], lk["artifacts"]["judge"]["digest"])
        sides = {s["id"]: s for s in ts["slots"]["sides"]}
        if set(v["sides"]) != set(sides):
            err(f"{w}: sides {sorted(v['sides'])} must be the task's sides {sorted(sides)}")
        for sid, sv in v["sides"].items():
            s = sides.get(sid)
            if s is None:
                continue
            if sv["kind"] != s["kind"]:
                err(f"{w}: side {sid} kind {sv['kind']} but the task says {s['kind']}")
            if s["kind"] == "entrant":
                want = {seat["id"]: fx["seats"][seat["id"]]["entry"] for seat in s["seats"]}
                if sv.get("entries") != want:
                    err(f"{w}: side {sid} entries {sv.get('entries')} but the fixture has {want}")
            elif sv.get("entries"):
                err(f"{w}: platform side {sid} has entries")
            if not v["valid"] and sv["valid"] and ts["validity"]["unit"] == "match":
                err(f"{w}: side {sid} valid in a void match (validity unit match)")
            if v["valid"] and sv["status"] == "void":
                err(f"{w}: side {sid} void in a valid match")
        if not v["valid"]:
            for sid, sv in v["sides"].items():
                if (sv["status"], sv["score"], sv["rank"]) != ("void", None, None) and ts["validity"]["unit"] == "match":
                    err(f"{w}: void verdict: side {sid} must be status void with score and rank null")
        failing = sorted(k for k, x in v["checks"].items() if x == "fail")
        if v["valid"] and failing and "waived_requirements" not in v["official"]["blockers"]:
            err(f"{w}: valid with failing checks {failing}: only a dev run with waived requirements may be valid like that")
        if not v["valid"] and not failing and not v["faults"]:
            err(f"{w}: void but no failing check and no fault")
        voids = [x for x in v["faults"] if x["effect"] == "void_match"]
        if v["valid"] and voids:
            err(f"{w}: valid but a fault voids the match")
        if not v["valid"] and not voids and v["termination"] not in ("wall_cap", "aborted", "not_started"):
            err(f"{w}: void without a void_match fault")
        if not v["valid"] and v["rerun"]["recommended"] and not any(
                x["class"] in fx["rerun"]["on_faults"] for x in v["faults"]):
            err(f"{w}: rerun recommended for a fault class the fixture does not rerun on")
        if v["valid"]:
            ranks = {s: x["rank"] for s, x in v["sides"].items()}
            order = sorted(ranks, key=lambda s: (ranks[s] is None, ranks[s] or 0))
            if v["ranking"] and v["ranking"] != order:
                err(f"{w}: ranking {v['ranking']} does not follow the ranks {ranks}")
            firsts = [s for s, r in ranks.items() if r == 1]
            if ts["scoring"]["result"] in ("winner", "ranking"):
                if v["winner"] != (firsts[0] if len(firsts) == 1 else None):
                    err(f"{w}: winner {v['winner']} but rank 1 is {firsts}")
            elif v["winner"] is not None:
                err(f"{w}: a score task has no winner")
        else:
            if v["winner"] is not None or v["ranking"]:
                err(f"{w}: a void verdict has no winner and no ranking")
            if v["official"]["eligible"]:
                err(f"{w}: a void verdict cannot be official")
        blockers = set(v["official"]["blockers"])
        if fx["kind"] == "adhoc" and not {"adhoc_fixture", "dev_seed"} <= blockers:
            err(f"{w}: an ad-hoc fixture's verdict must list adhoc_fixture and dev_seed as blockers")
        if v["official"]["eligible"] == bool(blockers):
            err(f"{w}: official.eligible must be true exactly when there are no blockers")
    # world reports: the world's own account; a valid verdict carries result() through unchanged
    for w, wr in by["eo-world-report/1"]:
        v = verdicts.get(wr["run_id"])
        if v is None:
            err(f"{w}: no verdict for {wr['run_id']}")
            continue
        expect(w, "task_release", wr["task_release"], v["task_release"])
        if set(wr["result"]["sides"]) != set(v["sides"]):
            err(f"{w}: result() sides {sorted(wr['result']['sides'])} differ from the verdict's {sorted(v['sides'])}")
        elif v["valid"]:
            for s, x in wr["result"]["sides"].items():
                y = v["sides"][s]
                if (x["score"], x["rank"], x["status"]) != (y["score"], y["rank"], y["status"]):
                    err(f"{w}: side {s}: result() {x['score']}/{x['rank']}/{x['status']} but the verdict says "
                        f"{y['score']}/{y['rank']}/{y['status']}")
        for ex in wr["exits"]:
            y = v["sides"].get(ex["side"])
            if y is not None and v["valid"] and y["exit"] != ex["kind"]:
                err(f"{w}: side {ex['side']} exit {ex['kind']} but the verdict says {y['exit']}")
    # runs
    runs = defaultdict(list)
    for w, r in by["eo-run/1"]:
        fx = fixtures.get(r["fixture"]["id"])
        if fx is None:
            err(f"{w}: unknown fixture {r['fixture']['id']}")
            continue
        runs[fx["fixture_id"]].append((w, r))
        if not r["run_id"].startswith(fx["fixture_id"] + "/run-") or \
                int(r["run_id"].rsplit("-", 1)[1]) != r["attempt"]:
            err(f"{w}: run_id must be <fixture>/run-<attempt>")
        expect(w, "fixture.digest", r["fixture"]["digest"], fx["fixture_digest"])
        expect(w, "task_release", r["task_release"], fx["task"]["release"])
        got = releases.get(fx["task"]["release"])
        if got:
            lk = got[2]
            for k in ("official_runtime", "seat_runtime"):
                expect(w, f"execution_fingerprint.images.{k}", r["execution_fingerprint"]["images"][k],
                       lk["artifacts"][k]["digest"])
        ev = evidence.get(r["run_id"])
        if ev:
            expect(w, "evidence.digest", r["evidence"]["digest"], ev["evidence_digest"])
        v = verdicts.get(r["run_id"])
        if r["state"] == "judged":
            if v is None or r["verdict"] is None:
                err(f"{w}: judged without a verdict record")
            else:
                expect(w, "verdict.digest", r["verdict"]["digest"], dg(without(v, "meta")))
                if r["verdict"]["valid"] != v["valid"] or r["outcome"]["valid"] != v["valid"]:
                    err(f"{w}: verdict / outcome validity differ from the verdict record")
        if set(r["carry"]) != set(fx["seats"]):
            err(f"{w}: carry must name every seat")
        for seat, c in r["carry"].items():
            ci = fx["carry_in"].get(seat)
            want = "none" if ci == "none" else (ci or {}).get("snapshot")
            if c["in"] != want:
                err(f"{w}: carry.{seat}.in {c['in']} but the fixture carries in {want}")
            if fx["continuity"] == "fresh" and c["out_candidate"] is not None:
                err(f"{w}: a fresh run has no carry-out")
    for fid, lst in runs.items():
        lst.sort(key=lambda x: x[1]["attempt"])
        for n, (w, r) in enumerate(lst, 1):
            if r["attempt"] != n:
                err(f"{w}: attempts of {fid} must be 1..n")
            want = None if n == 1 else lst[n - 2][1]["run_id"]
            if r["rerun_of"] != want:
                err(f"{w}: rerun_of {r['rerun_of']} but the previous run is {want}")
            if n > fixtures[fid]["rerun"]["max_runs"]:
                err(f"{w}: more runs than rerun.max_runs")
            if n < len(lst):
                v = verdicts.get(r["run_id"])
                if v and v["valid"]:
                    err(f"{w}: a valid run was rerun")
                if r["outcome"]["rerun"] != "scheduled" or r["outcome"]["next_run"] != lst[n][1]["run_id"]:
                    err(f"{w}: outcome must say rerun scheduled, next_run {lst[n][1]['run_id']}")
    # competitions and ledgers
    comps = {c["competition_id"]: (w, c) for w, c in by["eo-competition/1"]}
    for w, c in comps.values():
        for t in c["tasks"]:
            got = releases.get(t["ref"]["release"])
            if got is None:
                err(f"{w}: task release {t['ref']['release']} not among the examples")
            elif c["official"] and got[0]["status"] != "frozen":
                err(f"{w}: an official competition needs frozen releases")
        for en in c["entrants"]:
            e = entries.get(en["entry"]["entry"])
            if e is None:
                err(f"{w}: entrant entry {en['entry']['entry']} not among the examples")
            else:
                expect(w, f"entrants.{en['entrant']}.entry_digest", en["entry"]["entry_digest"], e["entry_digest"])
                if e["entrant"] != en["entrant"]:
                    err(f"{w}: entrant {en['entrant']} but the entry is {e['entrant']}")
        if (c["continuity"]["mode"] == "persistent") != ("persistent" in c["continuity"]):
            err(f"{w}: persistent rules exactly when the mode is persistent")
    for w, lg in by["eo-competition-ledger/1"]:
        cid = lg["competition_id"]
        if cid not in comps:
            err(f"{w}: unknown competition {cid}")
            continue
        _, comp = comps[cid]
        codes = {a["entrant"]: a["code"] for a in lg["aliases"]}
        if len(set(codes.values())) != len(codes):
            err(f"{w}: two entrants share a code")
        for entrant, code in aliases.get(cid, {}).items():
            if codes.get(entrant) != code:
                err(f"{w}: the fixtures give {entrant} code {code}, the ledger {codes.get(entrant)}")
        for row in lg["fixtures"]:
            fx = fixtures.get(row["fixture_id"])
            if fx is None:
                continue                      # a planned fixture not written out in full
            if fx["competition"] != cid:
                err(f"{w}: fixture {row['fixture_id']} belongs to {fx['competition']}")
            have = [r["run_id"] for _, r in sorted(runs.get(row["fixture_id"], []), key=lambda x: x[1]["attempt"])]
            if have and row["runs"] != have:
                err(f"{w}: fixture {row['fixture_id']} runs {row['runs']} but the run records are {have}")
            fr = row["final_run"]
            if row["status"] == "resolved":
                v = verdicts.get(fr)
                if fr is None or fr != row["runs"][-1]:
                    err(f"{w}: a resolved fixture's final run is its last run")
                elif v is not None and not v["valid"]:
                    err(f"{w}: final run {fr} is void")
        if comp["continuity"]["mode"] == "persistent":
            seeds_by_line = defaultdict(list)
            for ln in lg["lines"]:
                last = "empty"
                for n, cm in enumerate(ln["commits"], 1):
                    if cm["position"] != 1 + sum(1 for x in ln["commits"][:n - 1] if x["committed"]):
                        err(f"{w}: line {ln['line']}: row {n} position {cm['position']} must be 1 + the committed "
                            "rows before it (a void run and its rerun share a position)")
                    if cm["carry_in"] != last:
                        err(f"{w}: line {ln['line']} position {cm['position']}: carry_in {cm['carry_in']} but the "
                            f"last committed snapshot is {last}")
                    v = verdicts.get(cm["run_id"])
                    if v is not None and v["valid"] != cm["committed"]:
                        err(f"{w}: line {ln['line']}: {cm['run_id']} committed={cm['committed']} but valid={v['valid']}")
                    if cm["committed"]:
                        last = cm["carry_out"]
                        if cm.get("seed_ref"):
                            seeds_by_line[ln["line"]].append(cm["seed_ref"])
                    fx = fixtures.get(cm["fixture_id"])
                    if fx:
                        seat = next((s for s, ref in fx["seats"].items()
                                     if entries.get(ref["entry"], {}).get("entrant") == ln["entrant"]), None)
                        ci = fx["carry_in"].get(seat) if seat else None
                        if isinstance(ci, dict) and ci["snapshot"] != cm["carry_in"]:
                            err(f"{w}: {cm['fixture_id']} carries in {ci['snapshot']} for {ln['entrant']}, the line "
                                f"says {cm['carry_in']}")
                        for _, r in runs.get(cm["fixture_id"], []):
                            if r["run_id"] == cm["run_id"] and seat:
                                expect(w, f"lines.{ln['line']}.{cm['run_id']}.carry_out", cm["carry_out"],
                                       r["carry"][seat]["out_candidate"])
            for line, ss in seeds_by_line.items():
                if len(set(ss)) != len(ss):
                    err(f"{w}: line {line} repeats a hidden seed")
    for w, s in by["eo-season/1"]:
        for cid in s["competitions"]:
            if cid not in comps:
                err(f"{w}: competition {cid} not among the examples")
            elif comps[cid][1]["season"] != s["season_id"]:
                err(f"{w}: {cid} names season {comps[cid][1]['season']}")
    # preflights
    for w, pf in by["eo-preflight/1"]:
        fid = pf["run_id"].split("/run-")[0]
        fx = fixtures.get(fid)
        if fx is None:
            err(f"{w}: unknown fixture {fid}")
            continue
        got = releases.get(fx["task"]["release"])
        if got and pf["request"]["seats"] != len(entrant_seats(got[1])):
            err(f"{w}: request.seats {pf['request']['seats']} but the task has {len(entrant_seats(got[1]))} entrant seats")
        unmet = [c["name"] for c in pf["checks"] if not c["ok"]]
        if pf["result"] == "accept" and unmet:
            if pf["mode"] != "dev":
                err(f"{w}: official mode accepted with unmet checks {unmet}")
            elif not all(c.get("waived") for c in pf["checks"] if not c["ok"]):
                err(f"{w}: dev mode: every unmet check must be waived")
        if pf["result"] == "refuse" and pf["reservation"] is not None:
            err(f"{w}: a refused preflight reserves nothing")
        for _, r in runs.get(fid, []):
            if r["run_id"] == pf["run_id"] and r["preflight"]["result"] != pf["result"]:
                err(f"{w}: the run records preflight {r['preflight']['result']}")
    # seat exchanges: effect step, limits, spec contents
    import math as _m
    for w, x in by["eo-seat-exchange/1"]:
        spec = next((m["reply"] for m in x["messages"] if m["endpoint"] == "spec" and m["status"] == 200), None)
        if spec is None:
            continue
        got = releases.get(spec["task"]["release"])
        if got is None:
            err(f"{w}: spec names release {spec['task']['release']}, not among the examples")
            continue
        ts = got[1]
        a, t = ts["action"], ts["timing"]
        lag = a["layer_delay_steps"]
        n = len(next(seat["robots"] for s in ts["slots"]["sides"] for seat in (s.get("seats") or [])
                     if seat["id"] == x["seat"]))
        K = a["in_flight_per_robot"]
        if ts["protocol"] == "realtime":
            want = {"rate_per_s": max(20, _m.ceil(round(1.25 * n / t["period_s"], 9)) + 10), "open_requests": max(4, n * K + 3)}
        else:
            want = {"rate_per_s": 20, "open_requests": 4}
        lim = spec["request_limits"]
        if {k: lim["data"][k] for k in want} != want:
            err(f"{w}: spec data limits {lim['data']} but the formula gives {want}")
        if {k: lim["control"][k] for k in ("rate_per_s", "open_requests")} != {"rate_per_s": 5, "open_requests": 2}:
            err(f"{w}: control-plane limits must be 5 / s and 2 open")
        if spec["continuity"]["mode"] != ts["continuity"]:
            err(f"{w}: spec continuity {spec['continuity']['mode']} but the task is {ts['continuity']}")
        if spec["track"] != ts["track"] or spec["action_layer"] != ts["action_layer"]:
            err(f"{w}: spec track / action_layer differ from the task")
        for o in spec["slots"]["opponents"]:
            side = next((s for s in ts["slots"]["sides"] if s["id"] == o["side"]), None)
            if side is None or side["kind"] != o["kind"]:
                err(f"{w}: opponent side {o['side']} does not match the task's slots")
            elif o["kind"] == "platform" and o.get("category") != side["controller"].get("category"):
                err(f"{w}: platform opponent category must be the task's controller.category")
        for m in x["messages"]:
            rp = m["reply"]
            if m["endpoint"] == "act" and m["status"] == 200 and "received_step" in rp:
                eff = [rp["effect_step"]] if "effect_step" in rp else [z["effect_step"] for z in rp.get("results", [])
                                                                           if "effect_step" in z]
                for e in eff:
                    if e != rp["received_step"] + lag:
                        err(f"{w}: act received at {rp['received_step']} takes effect at {e}, not r + L = "
                            f"{rp['received_step'] + lag}")
    # persistent fixtures against the ledger lines
    for w, lg in by["eo-competition-ledger/1"]:
        for ln in lg["lines"]:
            done = [c for c in ln["commits"] if c["committed"]]
            for cm in ln["commits"]:
                fx = fixtures.get(cm["fixture_id"])
                if not fx:
                    continue
                for seat, ci in fx["carry_in"].items():
                    if isinstance(ci, dict) and ci["line"] == ln["line"]:
                        prev = [c for c in done if c["position"] < cm["position"]]
                        want_from = prev[-1]["run_id"] if prev else None
                        if ci["position"] != cm["position"] or ci["from_run"] != want_from:
                            err(f"{w}: {fx['fixture_id']} seat {seat}: carry_in position / from_run "
                                f"{ci['position']} / {ci['from_run']} but the line says {cm['position']} / {want_from}")
                        if ci["of"] < ci["position"]:
                            err(f"{w}: {fx['fixture_id']} seat {seat}: carry_in.of < position")
    # write fixes
    if fill and fixes:
        n = 0
        for f in sorted(glob.glob(os.path.join(EX, "*.yaml"))):
            if only and os.path.basename(f) not in only:
                continue
            text = open(f, encoding="utf-8").read()
            new = text
            for old, want in fixes.items():
                new = re.sub(re.escape(old) + r"(?![0-9a-f])", want, new)
            if new != text:
                open(f, "w", encoding="utf-8").write(new)
                n += 1
        print(f"--fill: rewrote {len(fixes)} digest value(s) in {n} file(s); run again until clean")
    kinds = defaultdict(int)
    for _, _, r in recs:
        kinds[r["schema"]] += 1
    print(f"schemas: {len(by_type)}; example records: {len(recs)} "
          + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    for m in WARNINGS:
        print("WARN ", m)
    for m in ERRORS:
        print("ERROR", m)
    print(f"{len(ERRORS)} error(s), {len(WARNINGS)} warning(s)")
    return 1 if ERRORS else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    only = tuple(args[i + 1] for i, a in enumerate(args) if a == "--only" and i + 1 < len(args))
    sys.exit(main(fill="--fill" in args, only=only))
