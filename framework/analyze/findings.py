"""Plain-language findings (one-line findings): candidates with a salience, the top ones kept. Pure functions of the analysis
dict (one Run) or of a list of them (a series)."""
from __future__ import annotations

MAX_FINDINGS = 5


def _s(x) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.0f}" if abs(x) >= 10 else f"{x:.1f}".rstrip("0").rstrip(".")
    return str(x)


def _sc(p) -> str:
    return f"{p[0]}:{p[1]}" if p else "—"


def _seq(xs) -> str:
    return "→".join(_s(x) for x in xs)


def _seat_candidates(a: dict, seat: str, x: dict, multi: bool) -> list:
    who = f"{seat} ({x['entry']}): " if multi else ""
    out = []

    def add(sal, kind, text):
        out.append({"salience": sal, "kind": kind, "seat": seat, "text": (who + text) if who else text})

    sc, dep, prep, rev, los = x.get("score"), x["programs"], x["prep"], x["reviews"], x.get("losses")
    res = x["result"]
    final = (sc["for"], sc["against"]) if sc else None
    # comebacks and blown leads
    if sc and res == "won" and sc["max_deficit"] >= 2:
        t = f"came back from {_sc(sc['deficit_at'])} down to win {_sc(final)}"
        if dep["switches_in_match"] >= 2:
            t += f"; switched programs {dep['switches_in_match']} times in the match ({dep['versions']} versions)"
            if dep.get("switches_while_trailing"):
                t += f", {dep['switches_while_trailing']} of them while trailing"
            if dep["score_at_last_switch"]:
                t += f", the last at {_sc(dep['score_at_last_switch'])}"
        add(92, "comeback", t)
    if sc and res == "lost" and sc["max_lead"] >= 2:
        add(88, "blown_lead", f"led {_sc(sc['lead_at'])}, lost {_sc(final)}")
    # where the lost units went
    if los and los["lost"] >= 3 and los["by_class"]:
        top = los["by_class"][0]
        share = top["n"] / los["lost"]
        if top["n"] >= 2 and share >= 0.4 and top["class"] not in ("other", "opponent_scored"):
            fams = [f"{f['family']} ×{f['n']}" for f in top["families"][:3] if f["family"] != "?"]
            t = f"{top['n']} of {los['lost']} lost units were {top['label']}"
            parts = [f"technique {top['technique']}, delay {top['delay']}"] if top.get("delay") else []
            if fams:
                parts.append(", ".join(fams))
            if parts:
                t += " (" + "; ".join(parts) + ")"
            add(round(60 + 35 * share), "loss_concentration", t)
    # reviews
    n = rev["submitted"]
    srcs = rev["sources"]
    if n >= 2 and srcs.get("program", 0) == n:
        t = f"reviews {n}/{n} submitted by the program"
        if rev["template"]:
            t += f", {rev['template']} of them templates (Judge rule)"
        if rev["distinct_plans"] <= max(1, n // 3):
            t += f", only {rev['distinct_plans']} distinct PLAN text(s)"
        add(78, "reviews_by_program", t)
    elif n >= 2 and srcs.get("agent", 0) == n:
        ch = rev["follow"].get("changed_program", 0)
        t = f"all {n} reviews written by the model itself"
        t += (f"; after {ch} of them the program changed before the next unit ended (heuristic)" if ch
              else "; the program never changed after them (heuristic)")
        add(62, "reviews_by_agent", t)
    elif n >= 2:
        add(55, "reviews_mixed", "review sources: " + ", ".join(f"{k} {v}" for k, v in sorted(srcs.items())))
    if rev["missing"] or rev["refused"]:
        add(74, "reviews_missing", f"reviews missing {rev['missing']}, refused {rev['refused']} (due {rev['due']})")
    # preparation
    p, lim = prep["prep_s"], prep["prepare_limit_s"]
    carried = (prep.get("carry_in") or {}).get("snapshot") == "carried"
    if p is not None and (p < 60 or (lim and p / lim < 0.05)):
        t = f"prepared for only {_s(p)} s" + (f" (limit {_s(lim)} s)" if lim else "")
        fd = prep.get("first_deploy_s")
        if fd is not None and fd - p > 30:
            t += f", first program deployed {_s(fd)} s after the start"
        if carried:
            t += ", started with the previous match's snapshot"
        if dep["switches_in_match"] == 0:
            t += ", no program switch in the match"
        add(72 if res != "won" else 60, "short_prep", t)
    elif p is not None and lim and p / lim >= 0.9:
        add(50, "long_prep", f"prepared for {_s(p)} s, {round(100 * p / lim)}% of the limit")
    # program switches in the match
    cfg_only = ((dep.get("controllers") or {}).get("in_match") or {}).get("config_only") or 0
    if dep["switches_in_match"] + cfg_only >= 4 and not any(c["kind"] == "comeback" for c in out):
        t = (f"switched programs {dep['switches_in_match']} times in the match ({dep['count']} deploys, "
             f"{dep['versions']} versions)")
        if cfg_only:
            t += f", plus {cfg_only} edits of only the config/data files the program reads"
        if dep["switches_in_first_quarter"]:
            t += (f", {dep['switches_in_first_quarter']} in the first quarter of the match"
                  + (" (sim time)" if dep.get("quarter_clock") == "sim" else ""))
        if dep["after_last_switch"]:
            t += f"; {dep['after_last_switch'][0]}:{dep['after_last_switch'][1]} after the last switch"
        add(70, "many_switches", t)
    elif dep["switches_in_match"] == 0 and sc and len(sc["units"]) >= 5 and res == "lost" \
            and not any(c["kind"] == "short_prep" for c in out):
        add(58, "static_program", f"one program version for all {len(sc['units'])} units, no change in the match")
    # runs
    if sc:
        for side, word in (("self", "won"), ("other", "lost")):
            best = max((r for r in sc["runs"] if r["side"] == side), key=lambda r: r["n"], default=None)
            if best and best["n"] >= 4:
                add(50 if side == "self" else 52, f"run_{side}",
                    f"{word} {best['n']} in a row ({_sc(best['from'])} → {_sc(best['to'])})")
    # incidents (falls)
    for inc in x.get("incidents") or []:
        if inc["ev"] in ("fall", "fallen", "fell") and inc["self"] >= 3:
            add(54, "falls", f"own falls {inc['self']}, opponent's {inc['other']}")
    # model service, harness exit
    api = (a["platform"]["model_api"] or {}).get(seat) or {}
    if (api.get("wait_s") or 0) >= 30:
        thr = api.get("threshold_s")
        add(80, "model_wait", f"model service lost {_s(api['wait_s'])} s" + (f" (threshold {_s(thr)} s)" if thr else "")
            + f", {api.get('errors') or 0} errors")
    ex = (a["platform"]["harness_exits"] or {}).get(seat)
    if ex and ex["vs_match_end_s"] is not None and ex["vs_match_end_s"] < -30:
        if (a.get("outcome") or {}).get("kicked_off") is False:     # a no-show: there was no match to play on
            add(76, "early_exit", f"the agent process exited in the preparation, {_s(-ex['vs_match_end_s'])} s "
                "before the preparation deadline; the match never kicked off")
        else:
            add(76, "early_exit", f"the agent process exited {_s(-ex['vs_match_end_s'])} s before the match ended; "
                "the program played on")
    ses = (a["platform"].get("sessions") or {}).get(seat) or {}
    if ses.get("provider_blocks"):
        at = [f"{t / 60:.0f}" for t in ses.get("block_t_s") or [] if t is not None]
        add(77, "provider_block", f"the model provider blocked {ses['provider_blocks']} replies "
            "(content / safety filter)"
            + (f" at minute {', '.join(at)} after t0" if at else "")
            + (f"; the seat was woken again {ses['woken']} time(s)" if ses.get("woken") else ""))
    cr = [c for c in a["platform"].get("crash_artifacts") or [] if c.get("seat") == seat]
    if cr:
        gb = sum(c.get("bytes") or 0 for c in cr) / 1e9
        add(72, "core_dump", f"a crash of the seat's program left {len(cr)} core dump(s) ({gb:.1f} GB in all, not collected): "
            + ", ".join(str(c.get("path", "?")).rsplit("/", 1)[-1] for c in cr[:3]) + (", ..." if len(cr) > 3 else ""))
    return out


def findings(a: dict) -> list:
    cands = []
    pf = a["platform"]
    if pf.get("valid") is False:
        t = "this Run is void (" + ", ".join(pf["faults"] or ["?"]) + "); the World's score does not count"
        cands.append({"salience": 100, "kind": "void", "seat": None, "text": t})
    if pf.get("voids_before"):
        cands.append({"salience": 66, "kind": "reruns", "seat": None,
                      "text": f"start {pf['voids_before'] + 1} of this Fixture, re-run after {pf['voids_before']} void start(s)"})
    over = [r for r in pf.get("integrity") or [] if r["over"]]
    if over and pf.get("valid") is not False:
        cands.append({"salience": 66, "kind": "integrity", "seat": None,
                      "text": "integrity readings over tolerance: " + ", ".join(
                          f"{r['reading']} {_s(r['value'])} > {_s(r['tolerance'])}" for r in over)})
    world_cr = [c for c in pf.get("crash_artifacts") or [] if not c.get("seat")]
    if world_cr:
        cands.append({"salience": 72, "kind": "core_dump", "seat": None,
                      "text": f"a crash of a World or platform process left {len(world_cr)} core dump(s) (not collected): "
                      + ", ".join(str(c.get("path", "?")) for c in world_cr[:3])})
    if a.get("outcome_text"):
        cands.append({"salience": 98, "kind": "forfeit", "seat": None, "text": a["outcome_text"]})
    multi = len(a["seats"]) > 1
    if len(a["seats"]) > 2 and a.get("ranking"):
        who = {s: x["entry"] for s, x in a["seats"].items()}
        for side, sv in (a.get("sides") or {}).items():          # a team's side: its seats' entries
            if side not in who and sv.get("entries"):
                es = sv["entries"]
                who[side] = es[0] + (f" ×{len(es)}" if len(set(es)) == 1 and len(es) > 1 else "") \
                    if len(set(es)) == 1 else "+".join(es)
        cands.append({"salience": 86, "kind": "ranking", "seat": None,
                      "text": "ranking: " + ", ".join(f"{r} ({who.get(r, '?')})" for r in a["ranking"])})
    for seat, x in a["seats"].items():
        cands += _seat_candidates(a, seat, x, multi)
    cands.sort(key=lambda c: -c["salience"])
    return cands[:MAX_FINDINGS]


def series_findings(rows: list) -> list:
    """Findings over a series (rows: compare.row() of each Run, in order)."""
    out = []
    if not rows:
        return out

    def add(sal, kind, text):
        out.append({"salience": sal, "kind": kind, "text": text})

    valid = [r for r in rows if r["valid"] is not False]
    wins = sum(1 for r in valid if r["result"] == "won")
    f = sum(r["for"] or 0 for r in valid)
    ag = sum(r["against"] or 0 for r in valid)
    add(90, "record", f"{wins} won of {len(valid)} valid Runs, points {f}:{ag}"
        + (f"; {len(rows) - len(valid)} more void" if len(rows) > len(valid) else ""))
    # the loss class with the most lost units over the series, and its trend
    tot = {}
    for r in valid:
        for k, v in (r["loss_classes"] or {}).items():
            tot[k] = tot.get(k, 0) + v
    for k in sorted(tot, key=lambda k: -tot[k])[:2]:
        if k == "other":
            continue
        seq = [(r["loss_classes"] or {}).get(k, 0) for r in valid]
        if len(set(seq)) > 1 and len(seq) > 1:
            name = next(r["loss_label"][k] for r in valid if k in (r["loss_label"] or {}))
            t = f"lost units by {name} {_seq(seq)} (per Run)"
            if k == "own_serve_fault":
                dl = [(r.get("serve_delay") or 0) for r in valid]
                if any(dl):
                    t += f", of them delay {_seq(dl)}, technique {_seq([a - b for a, b in zip(seq, dl)])}"
            add(82 if seq[-1] < seq[0] else 76, f"loss_{k}", t)
    prep = [r["prep_s"] for r in valid]
    if len(prep) > 1 and all(p is not None for p in prep) and prep[0] and (prep[-1] / prep[0] <= 0.5 or
                                                                          prep[-1] / prep[0] >= 2):
        add(70, "prep_trend", f"preparation time {_seq(prep)} s")
    calls = [r["calls"] for r in valid]
    if len(calls) > 1 and all(c for c in calls) and (calls[-1] / calls[0] <= 0.5 or calls[-1] / calls[0] >= 2):
        add(62, "calls_trend", f"model calls {_seq(calls)}")
    srcs = [r["review_source"] for r in valid]
    if len(set(srcs)) > 1:
        add(75, "review_source", f"review source per Run: {_seq(srcs)}")
    tmpl = [r["templates"] for r in valid]
    if any(tmpl):
        add(64, "templates", f"template reviews per Run {_seq(tmpl)}")
    sw = [r["switches"] for r in valid]
    if len(set(sw)) > 1:
        add(56, "switch_trend", f"program switches in the match per Run {_seq(sw)}")
    out.sort(key=lambda c: -c["salience"])
    return out[:MAX_FINDINGS]
