"""Plain-language findings (一句话发现): candidates with a salience, the top ones kept. Pure functions of the analysis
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
    who = f"{seat}（{x['entry']}）" if multi else ""
    out = []

    def add(sal, kind, text):
        out.append({"salience": sal, "kind": kind, "seat": seat, "text": (who + text) if who else text})

    sc, dep, prep, rev, los = x.get("score"), x["programs"], x["prep"], x["reviews"], x.get("losses")
    res = x["result"]
    final = (sc["for"], sc["against"]) if sc else None
    # comebacks and blown leads
    if sc and res == "won" and sc["max_deficit"] >= 2:
        t = f"从 {_sc(sc['deficit_at'])} 落后反超，{_sc(final)} 胜"
        if dep["switches_in_match"] >= 2:
            t += f"；比赛中换了 {dep['switches_in_match']} 次程序（{dep['versions']} 个版本）"
            if dep.get("switches_while_trailing"):
                t += f"，{dep['switches_while_trailing']} 次是在落后时换的"
            if dep["score_at_last_switch"]:
                t += f"，最后一次换在 {_sc(dep['score_at_last_switch'])}"
        add(92, "comeback", t)
    if sc and res == "lost" and sc["max_lead"] >= 2:
        add(88, "blown_lead", f"一度 {_sc(sc['lead_at'])} 领先，最后 {_sc(final)} 负")
    # where the lost units went
    if los and los["lost"] >= 3 and los["by_class"]:
        top = los["by_class"][0]
        share = top["n"] / los["lost"]
        if top["n"] >= 2 and share >= 0.4 and top["class"] not in ("other", "opponent_scored"):
            fams = [f"{f['family']} ×{f['n']}" for f in top["families"][:3] if f["family"] != "?"]
            t = f"{los['lost']} 个失分里 {top['n']} 个是{top['zh']}"
            parts = [f"技术失误 {top['technique']}，拖延 {top['delay']}"] if top.get("delay") else []
            if fams:
                parts.append("、".join(fams))
            if parts:
                t += "（" + "；".join(parts) + "）"
            add(round(60 + 35 * share), "loss_concentration", t)
    # reviews
    n = rev["submitted"]
    srcs = rev["sources"]
    if n >= 2 and srcs.get("program", 0) == n:
        t = f"复盘 {n}/{n} 由程序代交"
        if rev["template"]:
            t += f"，{rev['template']} 份是模板（Judge 规则）"
        if rev["distinct_plans"] <= max(1, n // 3):
            t += f"，PLAN 只有 {rev['distinct_plans']} 种写法"
        add(78, "reviews_by_program", t)
    elif n >= 2 and srcs.get("agent", 0) == n:
        ch = rev["follow"].get("changed_program", 0)
        t = f"复盘 {n} 份全部由模型自己写"
        t += (f"；其中 {ch} 份之后、下一个单元结束前换了程序（启发式）" if ch
              else "；之后都没有换程序（启发式）")
        add(62, "reviews_by_agent", t)
    elif n >= 2:
        add(55, "reviews_mixed", "复盘来源：" + "，".join(f"{k} {v}" for k, v in sorted(srcs.items())))
    if rev["missing"] or rev["refused"]:
        add(74, "reviews_missing", f"复盘缺交 {rev['missing']} 份、被拒 {rev['refused']} 份（应交 {rev['due']}）")
    # preparation
    p, lim = prep["prep_s"], prep["prepare_limit_s"]
    carried = (prep.get("carry_in") or {}).get("snapshot") == "carried"
    if p is not None and (p < 60 or (lim and p / lim < 0.05)):
        t = f"准备只用了 {_s(p)} s" + (f"（上限 {_s(lim)} s）" if lim else "")
        fd = prep.get("first_deploy_s")
        if fd is not None and fd - p > 30:
            t += f"，开局后 {_s(fd)} s 才部署第一版程序"
        if carried:
            t += "，带着上一场的快照开赛"
        if dep["switches_in_match"] == 0:
            t += "，比赛中没有换程序"
        add(72 if res != "won" else 60, "short_prep", t)
    elif p is not None and lim and p / lim >= 0.9:
        add(50, "long_prep", f"准备用了 {_s(p)} s，占上限的 {round(100 * p / lim)}%")
    # program switches in the match
    cfg_only = ((dep.get("controllers") or {}).get("in_match") or {}).get("config_only") or 0
    if dep["switches_in_match"] + cfg_only >= 4 and not any(c["kind"] == "comeback" for c in out):
        t = f"比赛中换了 {dep['switches_in_match']} 次程序（共 {dep['count']} 次部署，{dep['versions']} 个版本）"
        if cfg_only:
            t += f"，另有 {cfg_only} 次只改了程序读取的配置/数据文件"
        if dep["switches_in_first_quarter"]:
            t += f"，{dep['switches_in_first_quarter']} 次在比赛的前 1/4" + ("（按模拟时间）" if dep.get("quarter_clock") == "sim" else "")
        if dep["after_last_switch"]:
            t += f"；最后一次换之后 {dep['after_last_switch'][0]}:{dep['after_last_switch'][1]}"
        add(70, "many_switches", t)
    elif dep["switches_in_match"] == 0 and sc and len(sc["units"]) >= 5 and res == "lost" \
            and not any(c["kind"] == "short_prep" for c in out):
        add(58, "static_program", f"全场 {len(sc['units'])} 个单元只用一版程序，比赛中没有修改")
    # runs
    if sc:
        for side, word in (("self", "连得"), ("other", "连丢")):
            best = max((r for r in sc["runs"] if r["side"] == side), key=lambda r: r["n"], default=None)
            if best and best["n"] >= 4:
                add(50 if side == "self" else 52, f"run_{side}",
                    f"{word} {best['n']} 分（{_sc(best['from'])} → {_sc(best['to'])}）")
    # incidents (falls)
    for inc in x.get("incidents") or []:
        if inc["ev"] in ("fall", "fallen", "fell") and inc["self"] >= 3:
            add(54, "falls", f"本方摔倒 {inc['self']} 次，对方 {inc['other']} 次")
    # model service, harness exit
    api = (a["platform"]["model_api"] or {}).get(seat) or {}
    if (api.get("wait_s") or 0) >= 30:
        thr = api.get("threshold_s")
        add(80, "model_wait", f"模型服务丢了 {_s(api['wait_s'])} s" + (f"（门槛 {_s(thr)} s）" if thr else "")
            + f"，错误 {api.get('errors') or 0} 次")
    ex = (a["platform"]["harness_exits"] or {}).get(seat)
    if ex and ex["vs_match_end_s"] is not None and ex["vs_match_end_s"] < -30:
        add(76, "early_exit", f"agent 进程在比赛结束前 {_s(-ex['vs_match_end_s'])} s 退出，之后由程序打完")
    cr = [c for c in a["platform"].get("crash_artifacts") or [] if c.get("seat") == seat]
    if cr:
        gb = sum(c.get("bytes") or 0 for c in cr) / 1e9
        add(72, "core_dump", f"座位上的程序崩溃留下 {len(cr)} 个 core dump（共 {gb:.1f} GB，未收集）："
            + "、".join(str(c.get("path", "?")).rsplit("/", 1)[-1] for c in cr[:3]) + ("等" if len(cr) > 3 else ""))
    return out


def findings(a: dict) -> list:
    cands = []
    pf = a["platform"]
    if pf.get("valid") is False:
        t = "本场作废（" + "，".join(pf["faults"] or ["?"]) + "），世界比分不计成绩"
        cands.append({"salience": 100, "kind": "void", "seat": None, "text": t})
    if pf.get("voids_before"):
        cands.append({"salience": 66, "kind": "reruns", "seat": None,
                      "text": f"这是第 {pf['voids_before'] + 1} 次开赛，前 {pf['voids_before']} 次作废后重打"})
    over = [r for r in pf.get("integrity") or [] if r["over"]]
    if over and pf.get("valid") is not False:
        cands.append({"salience": 66, "kind": "integrity", "seat": None,
                      "text": "完整性读数超出容忍度：" + "，".join(f"{r['reading']} {_s(r['value'])} > {_s(r['tolerance'])}"
                                                    for r in over)})
    world_cr = [c for c in pf.get("crash_artifacts") or [] if not c.get("seat")]
    if world_cr:
        cands.append({"salience": 72, "kind": "core_dump", "seat": None,
                      "text": f"世界或平台的进程崩溃留下 {len(world_cr)} 个 core dump（未收集）：" +
                      "、".join(str(c.get("path", "?")) for c in world_cr[:3])})
    multi = len(a["seats"]) > 1
    if len(a["seats"]) > 2 and a.get("ranking"):
        who = {s: x["entry"] for s, x in a["seats"].items()}
        cands.append({"salience": 86, "kind": "ranking", "seat": None,
                      "text": "名次：" + "、".join(f"{r}（{who.get(r, '?')}）" for r in a["ranking"])})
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
    add(90, "record", f"{len(valid)} 场有效比赛 {wins} 胜，得失分 {f}:{ag}"
        + (f"；另有 {len(rows) - len(valid)} 场作废" if len(rows) > len(valid) else ""))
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
            zh = next(r["loss_zh"][k] for r in valid if k in (r["loss_zh"] or {}))
            t = f"{zh}失分 {_seq(seq)}（逐场）"
            if k == "own_serve_fault":
                dl = [(r.get("serve_delay") or 0) for r in valid]
                if any(dl):
                    t += f"，其中拖延 {_seq(dl)}、技术失误 {_seq([a - b for a, b in zip(seq, dl)])}"
            add(82 if seq[-1] < seq[0] else 76, f"loss_{k}", t)
    prep = [r["prep_s"] for r in valid]
    if len(prep) > 1 and all(p is not None for p in prep) and prep[0] and (prep[-1] / prep[0] <= 0.5 or
                                                                          prep[-1] / prep[0] >= 2):
        add(70, "prep_trend", f"准备时间 {_seq(prep)} s")
    calls = [r["calls"] for r in valid]
    if len(calls) > 1 and all(c for c in calls) and (calls[-1] / calls[0] <= 0.5 or calls[-1] / calls[0] >= 2):
        add(62, "calls_trend", f"模型调用 {_seq(calls)} 次")
    srcs = [r["review_source"] for r in valid]
    if len(set(srcs)) > 1:
        add(75, "review_source", f"复盘来源逐场：{_seq(srcs)}")
    tmpl = [r["templates"] for r in valid]
    if any(tmpl):
        add(64, "templates", f"模板复盘逐场 {_seq(tmpl)} 份")
    sw = [r["switches"] for r in valid]
    if len(set(sw)) > 1:
        add(56, "switch_trend", f"比赛中换程序逐场 {_seq(sw)} 次")
    out.sort(key=lambda c: -c["salience"])
    return out[:MAX_FINDINGS]
