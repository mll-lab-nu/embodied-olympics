"""analysis.md (numbers first) from the analysis dict."""
from __future__ import annotations

from .findings import _s, _sc

PHASE_NAMES = {"prep": "preparation", "match": "match", "review": "review window", "post": "after the match",
               "unknown": "?"}
FOLLOW_NAMES = {"changed_program": "changed the program", "edited_files": "edited files (not redeployed)",
                "kept_as_planned": "kept as planned", "no_change": "no change"}


def _cell(t, n=70) -> str:
    t = str(t or "").replace("|", "/").replace("\n", " ")
    return t if len(t) <= n else t[: n - 1] + "…"


def _g(v) -> str:
    return _s(v) if abs(v) >= 0.1 else f"{v:.3g}"


def _k(n) -> str:
    if n is None:
        return "—"
    n = float(n)
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e3 else f"{n:.0f}"


def _score_lines(x) -> list:
    sc = x.get("score")
    fo = {"won": " by forfeit (the opponent did not play)", "forfeited": " by forfeit"}.get(x.get("forfeit") or "", "")
    if not sc:
        return [f"- Result: {x['result']}{fo}. This match has no per-unit score record."]
    units = sc["units"]
    trail = " ".join(f"{u['for']}:{u['against']}" for u in units)
    L = [f"- Final **{sc['for']}:{sc['against']}** ({x['result']}{fo}), {len(units)} scoring units"
         + (f", counted for side {x['side']}" if x.get("side") not in (None, "") and x.get("side") != x.get("_seat")
            else "") + ".",
         f"- Course: {trail}",
         f"- Largest lead {sc['max_lead']} ({_sc(sc['lead_at'])}), largest deficit {sc['max_deficit']} "
         f"({_sc(sc['deficit_at'])}), lead changes {sc['lead_changes']}.",
         f"- Longest run won {sc['longest_run']['self']}, longest run lost {sc['longest_run']['other']}"
         + (f"; after unit {sc['decided_at_unit']} the leader was never caught." if sc.get("decided_at_unit") else ".")]
    runs = [r for r in sc["runs"] if r["n"] >= 3]
    if runs:
        L.append("- Runs of 3 or more: " + "; ".join(
            f"{'won' if r['side'] == 'self' else 'lost'} {r['n']} ({_sc(r['from'])}→{_sc(r['to'])})" for r in runs))
    return L


def _program_lines(x) -> list:
    p = x["programs"]
    if not p["count"]:
        return ["- No deploy record."]
    ph = ", ".join(f"{PHASE_NAMES.get(k, k)} {v}" for k, v in p["by_phase"].items())
    c = p.get("controllers")
    ctl = ([f"- Controller snapshots (program + the config/data files it reads + weights count as one version): "
            f"**{c['versions']}** versions, {c['versions_in_match']} new in the match; in the match the program changed "
            f"{c['in_match']['program']} times, config/data files {c['in_match']['config']} times "
            f"({c['in_match']['config_only']} of them config only, invisible in the deploy record), weights "
            f"{c['in_match']['weights']} times."] if c else [])
    pm = p.get("post_match")
    if pm:
        ctl = ctl + [f"- Post-match step (not scored): controller.toml "
                     f"{'submitted' if pm['submitted'] == 'submitted' else pm['submitted']}"
                     + (f" ({'written after the match' if pm.get('written') == 'post_match' else 'written during the match'})"
                        if pm.get("written") else "")
                     + (f"; playable when restarted from it: {pm['playable']}" + (f" ({pm['reason']})" if pm.get("reason")
                        and pm["reason"] != "ok" else "") if pm.get("submitted") == "submitted" else "")
                     + (f"; fallback to the last deployed program, playable: {pm['fallback_playable']}"
                        if pm.get("fallback") else "")
                     + (f"; harness at full time: {'exited' if pm['harness_at_end'] == 'exited' else 'still running'}"
                        if pm.get("harness_at_end") else "")
                     + (", woken at full time" if pm.get("asked") == "woken" else "") + "."]
    L = ctl + [f"- **{p['count']}** deploys, **{p['versions']}** distinct versions ({ph}); **{p['switches_in_match']}** "
               f"program switches in the match"
         + (f", {p['switches_in_first_quarter']} of them in the first quarter of the match "
            f"({'sim' if p.get('quarter_clock') == 'sim' else 'wall-clock'} time)"
            if p["switches_in_first_quarter"] else "")
         + (f", {p['switches_while_trailing']} while trailing" if p.get("switches_while_trailing") else "") + ".",
         f"- First deploy: {_s(p['first_deploy_s'])} s after the start."
         + (f" Score at the last program switch {_sc(p['score_at_last_switch'])}, {p['after_last_switch'][0]}:"
            f"{p['after_last_switch'][1]} after it." if p.get("after_last_switch") else ""),
         "", "| # | s after start | match clock s | sim s | phase | version | score then | for:against while live |",
         "|---|---|---|---|---|---|---|---|"]
    rows = p["deploys"]
    if len(rows) > 30:
        rows = rows[:15] + [None] + rows[-14:]
    for d in rows:
        if d is None:
            L.append("| … | | | | | | | |")
            continue
        L.append(f"| {d['n']} | {_s(d['t'])} | {_s(d['t_match'])} | {_s(d['sim_t'])} | {PHASE_NAMES.get(d['phase'], d['phase'])} "
                 f"| `{(d['sha'] or '?')[:8]}`{'' if d['new'] else ' (repeat)'} | {_sc(d['score_at'])} "
                 f"| {d['won_while_live']}:{d['lost_while_live'] if d['score_at'] else '—'} |")
    return L


def _prep_lines(x) -> list:
    p = x["prep"]
    cp = p["calls_by_phase"]
    L = [f"- Preparation **{_s(p['prep_s'])} s**" + (f" / limit {_s(p['prepare_limit_s'])} s ({round(100 * p['prep_share'])}%)"
                                                     if p.get("prep_share") is not None else "")
         + f"; first deploy {_s(p['first_deploy_s'])} s after the start.",
         f"- Model calls: {p['calls']} in all (preparation {cp.get('prep', 0)}, match {cp.get('match', 0)}, review "
         f"windows {cp.get('review', 0)}, after the match {cp.get('post', 0)}); {p['failed_calls']} failed.",
         f"- Tokens: input {_k(p['input_tokens'])} (cached {_k(p['cached_input_tokens'])}), output {_k(p['output_tokens'])}; "
         f"output in preparation {_k(p['output_tokens_by_phase'].get('prep', 0))}"
         + (f", input in preparation {_k((p['input_tokens_by_phase'] or {}).get('prep', 0))} ({p['input_join']['joined']}/"
            f"{p['input_join']['calls']} calls matched to the agent log)" if p.get("input_tokens_by_phase") else
            ", input in preparation not attributable (the agent log has no per-call usage)") + "."]
    ci = p.get("carry_in")
    if ci:
        L.append(f"- Match {ci.get('position')}/{ci.get('of')} of the line, carried in: "
                 f"{'the previous match snapshot' if ci['snapshot'] == 'carried' else 'nothing'}"
                 + (f" ({ci['from_run']})" if ci.get("from_run") else "")
                 + (f"; session resumed {p['resume'].get('resumed')}" if p.get("resume") else "") + ".")
    extra = []
    if p.get("compactions"):
        extra.append(f"context compactions {p['compactions']}")
    if p.get("rate_limit"):
        extra.append(f"quota reading {p['rate_limit']['first']} → {p['rate_limit']['last']}")
    if p.get("subscription_used_percent") is not None:
        extra.append(f"subscription used {p['subscription_used_percent']}%")
    if extra:
        L.append("- " + "; ".join(extra) + ".")
    return L


def _review_lines(x) -> list:
    r = x["reviews"]
    src = ", ".join(f"{k} {v}" for k, v in sorted(r["sources"].items())) or "—"
    fol = ", ".join(f"{FOLLOW_NAMES.get(k, k)} {v}" for k, v in r["follow"].items()) or "—"
    L = [f"- Due **{r['due']}**, submitted {r['submitted']}, missing {r['missing']}, refused {r['refused']}, "
         f"empty {r['empty']}, template {r['template']}; sources: {src}; {r['distinct_plans']} distinct PLAN texts"
         + (f"; rule submitter={r['rule']}" if r.get("rule") else "") + ".",
         f"- Followed up (heuristic: program changed before the next unit ended / the agent wrote files / the PLAN "
         f"itself says keep): {fol}."]
    bh, wk = r.get("by_how") or {}, r.get("wakes") or {}
    if bh:
        L.append(f"- How submitted: in session {bh.get('in_session', 0)}, after a wake {bh.get('woken', 0)}, "
                 f"missed {bh.get('missed', 0)}.")
    if wk.get("count"):
        per = wk.get("per_wake") or []
        def _tok(t):
            return "—" if not t else f"input {t['in'] / 1000:.0f}k (cached {t['cached'] / 1000:.0f}k), output {t['out']}"
        L.append(f"- Wakes {wk['count']} (review {wk.get('review', 0)}, full time {wk.get('full_time', 0)}"
                 + (f", in the preparation {wk['prepare']}" if wk.get("prepare") else "") + "), "
                 f"reviews submitted after a wake {wk.get('review_sent', 0)}.")
        L += ["", "| # | reason | duration s | calls | tokens | ended | review submitted |", "|---|---|---|---|---|---|---|"]
        for w in per[:20]:
            L.append(f"| {w.get('n')} | {w.get('why')} | {w.get('s')} | {w.get('calls')} | {_tok(w.get('tokens'))} | "
                     f"{w.get('stopped') or 'ended by itself'} | {w.get('review_sent')} |")
        L.append("")
    if r["items"]:
        L += ["", "| unit | source | how submitted | WHY | PLAN | after |", "|---|---|---|---|---|---|"]
        for it in r["items"][:20]:
            how = {"woken": "after a wake", "in_session": "in session"}.get(it.get("how"), "—")
            L.append(f"| {it['unit']} | {it['source']} | {how} | {_cell(it['why'])} | {_cell(it['plan'])} | "
                     f"{FOLLOW_NAMES.get(it['follow'], it['follow'])} |")
        if len(r["items"]) > 20:
            L.append(f"| … {len(r['items']) - 20} more | | | | | |")
    return L


def _loss_lines(x) -> list:
    los = x.get("losses")
    if not los:
        return ["- No per-unit record of lost units."]
    L = [f"- Lost **{los['lost']}**, won {los['won']}."]
    if los["by_class"]:
        L += ["", "| class (heuristic) | lost | main `how` prefixes |", "|---|---|---|"]
        for c in los["by_class"]:
            fams = ", ".join(f"{f['family']} ×{f['n']}" for f in c["families"])
            n = f"{c['n']} (technique {c['technique']} + delay {c['delay']})" if "delay" in c else c["n"]
            L.append(f"| {c['label']} | {n} | {_cell(fams, 90)} |")
        L += ["", "Lost units as recorded (numbers normalised): "
              + "; ".join(f"{_cell(b['label'], 80)} ×{b['n']}" for b in los["by_label"][:5])]
    if los["won_by_family"]:
        L.append("Points won by: " + "; ".join(f"{w['family']} ×{w['n']}" for w in los["won_by_family"]))
    sc = los.get("scorers") or {}
    if sc.get("self") or sc.get("other"):
        L.append("Scorers: own " + (", ".join(f"{k} {v}" for k, v in sc["self"].items()) or "—") + "; opponent "
                 + (", ".join(f"{k} {v}" for k, v in sc["other"].items()) or "—"))
    inc = x.get("incidents") or []
    if inc:
        L += ["", "| World event | own | opponent |", "|---|---|---|"]
        L += [f"| {i['ev']} | {i['self']} | {i['other']} |" for i in inc[:8]]
    return L


def _valid_word(v) -> str:
    return "valid" if v else "void" if v is False else "?"


def _platform_lines(a) -> list:
    p = a["platform"]
    L = [f"- Verdict: {_valid_word(p['valid'])}, termination {p['termination']}"
         + (f", faults {', '.join(p['faults'])}" if p["faults"] else ", no fault")
         + (f"; re-run advised: {p['rerun'].get('reason')}" if isinstance(p.get("rerun"), dict) and p["rerun"].get("reason") else "")
         + "."]
    if p["attempts"]:
        L.append("- Other starts of the same Fixture: " + "; ".join(
            f"{x['run']} {'valid' if x['valid'] else 'void' if x['valid'] is False else x['state']}"
            + (f" ({', '.join(x['faults'])})" if x["faults"] else "") for x in p["attempts"]))
    if p["integrity"]:
        L.append("- Integrity: " + ", ".join(
            f"{r['reading']} {_g(r['value'])}"
            + (f" / {r['tolerance']}" if r["tolerance"] is not None else "") + (" **over**" if r["over"] else "")
            for r in p["integrity"])
                 + (f"; late actions {p['late_acts']}, late observations {p['late_observations']}"
                    if p.get("late_acts") is not None else "") + ".")
    for s, m in (p["model_api"] or {}).items():
        L.append(f"- Model service {s}: calls {m['calls']}, errors {m['errors']} (recovered {m['transient']}, "
                 f"unrecovered {m['unrecovered']}), wait {_s(m['wait_s'])} s"
                 + (f" / threshold {_s(m['threshold_s'])} s" if m.get("threshold_s") else "")
                 + (f", errors after the match {m['after_match_end']}" if m.get("after_match_end") else "") + ".")
    for s, e in (p["harness_exits"] or {}).items():
        L.append(f"- {s}'s agent process exited {_s(e['vs_match_end_s'])} s relative to the match end (code {e['code']}).")
    for s, x in (p.get("sessions") or {}).items():
        if not (x.get("in_prepare") or x.get("provider_blocks")):
            continue
        at = [f"{t / 60:.1f} min" for t in x.get("block_t_s") or [] if t is not None]
        L.append(f"- {s}'s agent sessions: {x['ended']} ended ({x['abnormal']} abnormally), {x['in_prepare']} in the "
                 f"preparation ({x['before_start']} before its start), {x['woken']} woke the seat again"
                 + (f"; the provider blocked {x['provider_blocks']} model replies (content / safety filter"
                    + (f", at {', '.join(at)} after t0" if at else "") + ")" if x.get("provider_blocks") else "")
                 + ".")
    for c in p.get("crash_artifacts") or []:
        L.append(f"- core dump (not collected): {c.get('seat') or 'World/platform'} {c.get('path')}, "
                 f"{_g((c.get('bytes') or 0) / 1e9)} GB, {c.get('kind')}.")
    L.append(f"- Match wall clock {_s(p['match_wall_s'])} s, of which {_s(p['paused_in_reviews_s'])} s paused in "
             f"review windows.")
    v = p.get("video")
    if v:
        L.append("- Video: " + ("recorded (world/replay.mp4" + (", complete)" if v.get("complete") else ", NOT complete)")
                                if v.get("video") == "recorded" else f"none ({v.get('reason') or '?'})")
                 + (", render job available (platform/video.json)" if v.get("render_job") else
                    "" if v.get("video") == "recorded" and v.get("complete") else ", no render job") + ".")
    return L


def markdown(a: dict) -> str:
    seats = a["seats"]
    who = ", ".join(f"{s}={x['entry']}" for s, x in seats.items())
    fs = a.get("final_scores") or {}
    if isinstance(fs, dict) and fs and all(v is None for v in fs.values()) and a.get("ranking"):
        fs = "ranking " + ", ".join(str(r) for r in a["ranking"])
    sn = a.get("score_name") or {}            # the sport's name for the score (e.g. course progress) and what goes beside it
    beside = sn.get("beside") or {}
    never = (a.get("outcome") or {}).get("kicked_off") is False and (a.get("outcome") or {}).get("forfeit")
    score = (f"{sn.get('label') or 'score'} " + " : ".join(f"{k} {v}" + (f" ({beside[k]})" if beside.get(k) else "")
                                                           for k, v in fs.items()) if isinstance(fs, dict) else fs)
    if never:                                 # a no-show's 0:0 is no score
        score = "no score (the match never kicked off)"
    L = [f"# Post-match analysis: {a['run_id']}", "",
         f"{a.get('task') or a.get('taskspec')} · seed {a.get('seed')} · {a.get('continuity') or '?'} · {who} · "
         f"{score} · {_valid_word(a['platform']['valid'])}"
         + (f" · tag {a['label']}" if a.get("label") else ""), ""]
    if a.get("outcome_text"):            # a forfeit is never read as a played score (a no-show's 0:0 is not a draw)
        L += [f"**Result: {a['outcome_text']}.**", ""]
    L += ["## Findings", ""]
    L += [f"{i}. {f['text']}" for i, f in enumerate(a["findings"], 1)] or ["(not enough data)"]
    multi = len(seats) > 1
    sections = (("1. Score course", _score_lines), ("2. Program version timeline", _program_lines),
                ("3. How the preparation was used", _prep_lines), ("4. Reviews", _review_lines),
                ("5. Where the lost units went", _loss_lines))
    for title, fn in sections:
        L += ["", f"## {title}"]
        for s, x in seats.items():
            if multi:
                L += ["", f"### Seat {s} ({x['entry']})" + (f", side {x['side']}" if x.get("side") not in (None, s)
                                                              else "")]
            L += [""] + fn({**x, "_seat": s})
    L += ["", "## 6. Platform and integrity", ""] + _platform_lines(a)
    ga = a.get("goal_attribution")
    gl = []
    for s, x in seats.items():                 # the goals the ball's path credits differently from the referee
        for u in ((x.get("score") or {}).get("units") or []):
            g = u.get("goal")
            if not (g and g.get("kind") in ("deflected", "own_goal") and u.get("won")):
                continue
            chk = "; ".join(f"{c['robot']}: before the touch {'on target' if c.get('on_target') else 'off target'} "
                            f"({c.get('why')}" + (f", margin {c['margin_m']} m" if c.get("margin_m") is not None else "")
                            + ")" for c in g.get("checks") or [])
            gl.append(f"- t = {u.get('sim_t')} s, {u['for']}:{u['against']} ({s} scored): the referee's last touch "
                      f"{g.get('last_touch')}; " + (f"credited to {g['by']}'s shot, deflected in by "
                                                    f"{', '.join(g['deflected_by'])}"
                                                    if g["kind"] == "deflected" else f"own goal by {g['by']}")
                      + (f". {chk}" if chk else ""))
    if ga and ga.get("rejected"):
        L += ["", "## 7. Goal attribution (by the ball's path)", "",
              f"- {ga['source']} not used: {ga['rejected']}. Goals follow the referee's last touch."]
    elif ga:
        L += ["", "## 7. Goal attribution (by the ball's path)", "",
              f"- Based on {ga['source']} ({ga['matched']}/{ga['goals']} goals matched). Rule: {ga['rule']}."]
        L += gl or ["- Every goal agrees with the referee's last touch."]
    L += ["", "---", f"Basis: {a['schema']} {a['analyzer']}; score source {a['score_source']}. Heuristics: "
          + "; ".join(a["heuristics"]) + ".", ""]
    return "\n".join(L)
