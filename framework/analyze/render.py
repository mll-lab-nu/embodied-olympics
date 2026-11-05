"""analysis.md (Chinese headings, numbers first) from the analysis dict."""
from __future__ import annotations

from .findings import _s, _sc

PHASE_ZH = {"prep": "准备", "match": "比赛中", "review": "复盘窗口", "post": "赛后", "unknown": "?"}
FOLLOW_ZH = {"changed_program": "换了程序", "edited_files": "改了文件（未重新部署）", "kept_as_planned": "按计划保持",
             "no_change": "没有变化"}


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
    if not sc:
        return [f"- 结果：{x['result']}。这一场没有逐单元的比分记录。"]
    units = sc["units"]
    trail = " ".join(f"{u['for']}:{u['against']}" for u in units)
    L = [f"- 最终 **{sc['for']}:{sc['against']}**（{x['result']}），{len(units)} 个得分单元。",
         f"- 走势：{trail}",
         f"- 最大领先 {sc['max_lead']}（{_sc(sc['lead_at'])}），最大落后 {sc['max_deficit']}（{_sc(sc['deficit_at'])}），"
         f"领先易手 {sc['lead_changes']} 次。",
         f"- 最长连得 {sc['longest_run']['self']} 分，最长连丢 {sc['longest_run']['other']} 分"
         + (f"；第 {sc['decided_at_unit']} 个单元之后领先方再没被追平。" if sc.get("decided_at_unit") else "。")]
    runs = [r for r in sc["runs"] if r["n"] >= 3]
    if runs:
        L.append("- 3 分以上的连续得失：" + "；".join(
            f"{'连得' if r['side'] == 'self' else '连丢'} {r['n']}（{_sc(r['from'])}→{_sc(r['to'])}）" for r in runs))
    return L


def _program_lines(x) -> list:
    p = x["programs"]
    if not p["count"]:
        return ["- 没有部署记录。"]
    ph = "，".join(f"{PHASE_ZH.get(k, k)} {v}" for k, v in p["by_phase"].items())
    c = p.get("controllers")
    ctl = ([f"- 控制器快照（程序 + 它读取的配置/数据文件 + 权重算一个版本）：**{c['versions']}** 个版本，比赛中新出现 "
            f"{c['versions_in_match']} 个；比赛中改程序 {c['in_match']['program']} 次、改配置/数据文件 "
            f"{c['in_match']['config']} 次（其中 {c['in_match']['config_only']} 次只改了配置，部署记录里看不到）、改权重 "
            f"{c['in_match']['weights']} 次。"] if c else [])
    pm = p.get("post_match")
    if pm:
        yn = {"yes": "是", "no": "否"}
        ctl = ctl + [f"- 赛后步骤（不计分）：controller.toml {'已交' if pm['submitted'] == 'submitted' else pm['submitted']}"
                     + (f"（{'赛后写' if pm.get('written') == 'post_match' else '比赛中已写'}）" if pm.get("written") else "")
                     + (f"；按它重启可玩 {yn.get(pm['playable'], pm['playable'])}" + (f"（{pm['reason']}）" if pm.get("reason")
                        and pm["reason"] != "ok" else "") if pm.get("submitted") == "submitted" else "")
                     + (f"；回退到最后一次部署的程序，可玩 {yn.get(pm['fallback_playable'], pm['fallback_playable'])}"
                        if pm.get("fallback") else "")
                     + (f"；终场时 harness {'已退出' if pm['harness_at_end'] == 'exited' else '仍在运行'}"
                        if pm.get("harness_at_end") else "")
                     + ("，终场时被唤醒" if pm.get("asked") == "woken" else "") + "。"]
    L = ctl + [f"- 部署 **{p['count']}** 次，**{p['versions']}** 个不同版本（{ph}）；比赛中换程序 **{p['switches_in_match']}** 次"
         + (f"，其中 {p['switches_in_first_quarter']} 次在比赛的前 1/4（按{'模拟' if p.get('quarter_clock') == 'sim' else '墙钟'}时间）"
            if p["switches_in_first_quarter"] else "")
         + (f"，{p['switches_while_trailing']} 次在落后时" if p.get("switches_while_trailing") else "") + "。",
         f"- 第一次部署：开局后 {_s(p['first_deploy_s'])} s。"
         + (f" 最后一次换程序时比分 {_sc(p['score_at_last_switch'])}，之后 {p['after_last_switch'][0]}:"
            f"{p['after_last_switch'][1]}。" if p.get("after_last_switch") else ""),
         "", "| # | 开局后 s | 比赛时钟 s | 模拟 s | 阶段 | 版本 | 当时比分 | 这版在场时 得:失 |", "|---|---|---|---|---|---|---|---|"]
    rows = p["deploys"]
    if len(rows) > 30:
        rows = rows[:15] + [None] + rows[-14:]
    for d in rows:
        if d is None:
            L.append("| … | | | | | | | |")
            continue
        L.append(f"| {d['n']} | {_s(d['t'])} | {_s(d['t_match'])} | {_s(d['sim_t'])} | {PHASE_ZH.get(d['phase'], d['phase'])} "
                 f"| `{(d['sha'] or '?')[:8]}`{'' if d['new'] else '（重复）'} | {_sc(d['score_at'])} "
                 f"| {d['won_while_live']}:{d['lost_while_live'] if d['score_at'] else '—'} |")
    return L


def _prep_lines(x) -> list:
    p = x["prep"]
    cp = p["calls_by_phase"]
    L = [f"- 准备 **{_s(p['prep_s'])} s**" + (f" / 上限 {_s(p['prepare_limit_s'])} s（{round(100 * p['prep_share'])}%）"
                                             if p.get("prep_share") is not None else "")
         + f"；第一次部署在开局后 {_s(p['first_deploy_s'])} s。",
         f"- 模型调用：全场 {p['calls']} 次（准备 {cp.get('prep', 0)}，比赛中 {cp.get('match', 0)}，复盘窗口 "
         f"{cp.get('review', 0)}，赛后 {cp.get('post', 0)}）；失败 {p['failed_calls']} 次。",
         f"- token：输入 {_k(p['input_tokens'])}（缓存 {_k(p['cached_input_tokens'])}），输出 {_k(p['output_tokens'])}；"
         f"准备期输出 {_k(p['output_tokens_by_phase'].get('prep', 0))}"
         + (f"，准备期输入 {_k((p['input_tokens_by_phase'] or {}).get('prep', 0))}（{p['input_join']['joined']}/"
            f"{p['input_join']['calls']} 次调用对上了 agent 日志）" if p.get("input_tokens_by_phase") else
            "，准备期输入无法分摊（agent 日志没有逐次用量）") + "。"]
    ci = p.get("carry_in")
    if ci:
        L.append(f"- 作品线第 {ci.get('position')}/{ci.get('of')} 场，带入：{'上一场快照' if ci['snapshot'] == 'carried' else '空'}"
                 + (f"（{ci['from_run']}）" if ci.get("from_run") else "")
                 + (f"；续会话 {p['resume'].get('resumed')}" if p.get("resume") else "") + "。")
    extra = []
    if p.get("compactions"):
        extra.append(f"上下文压缩 {p['compactions']} 次")
    if p.get("rate_limit"):
        extra.append(f"额度读数 {p['rate_limit']['first']} → {p['rate_limit']['last']}")
    if p.get("subscription_used_percent") is not None:
        extra.append(f"订阅用量 {p['subscription_used_percent']}%")
    if extra:
        L.append("- " + "；".join(extra) + "。")
    return L


def _review_lines(x) -> list:
    r = x["reviews"]
    src = "，".join(f"{k} {v}" for k, v in sorted(r["sources"].items())) or "—"
    fol = "，".join(f"{FOLLOW_ZH.get(k, k)} {v}" for k, v in r["follow"].items()) or "—"
    L = [f"- 应交 **{r['due']}**，交了 {r['submitted']}，缺交 {r['missing']}，被拒 {r['refused']}，空 {r['empty']}，"
         f"模板 {r['template']}；来源：{src}；PLAN 有 {r['distinct_plans']} 种写法"
         + (f"；规则 submitter={r['rule']}" if r.get("rule") else "") + "。",
         f"- 之后有没有照做（启发式：下一个单元结束前换了程序 / agent 写了文件 / PLAN 本身说保持）：{fol}。"]
    bh, wk = r.get("by_how") or {}, r.get("wakes") or {}
    if bh:
        L.append(f"- 怎么交的：会话里 {bh.get('in_session', 0)}，唤醒后 {bh.get('woken', 0)}，缺交 {bh.get('missed', 0)}。")
    if wk.get("count"):
        per = wk.get("per_wake") or []
        def _tok(t):
            return "—" if not t else f"输入 {t['in'] / 1000:.0f}k（缓存 {t['cached'] / 1000:.0f}k），输出 {t['out']}"
        L.append(f"- 唤醒 {wk['count']} 次（复盘 {wk.get('review', 0)}，终场 {wk.get('full_time', 0)}"
                 + (f"，准备期异常结束后 {wk['prepare']}" if wk.get("prepare") else "") + "），"
                 f"唤醒后交了复盘 {wk.get('review_sent', 0)} 次。")
        L += ["", "| # | 原因 | 时长 s | 调用 | token | 结束 | 交了复盘 |", "|---|---|---|---|---|---|---|"]
        for w in per[:20]:
            L.append(f"| {w.get('n')} | {w.get('why')} | {w.get('s')} | {w.get('calls')} | {_tok(w.get('tokens'))} | "
                     f"{w.get('stopped') or '自己结束'} | {w.get('review_sent')} |")
        L.append("")
    if r["items"]:
        L += ["", "| 单元 | 来源 | 怎么交的 | WHY | PLAN | 之后 |", "|---|---|---|---|---|---|"]
        for it in r["items"][:20]:
            how = {"woken": "唤醒后", "in_session": "会话里"}.get(it.get("how"), "—")
            L.append(f"| {it['unit']} | {it['source']} | {how} | {_cell(it['why'])} | {_cell(it['plan'])} | "
                     f"{FOLLOW_ZH.get(it['follow'], it['follow'])} |")
        if len(r["items"]) > 20:
            L.append(f"| … 另 {len(r['items']) - 20} 份 | | | | | |")
    return L


def _loss_lines(x) -> list:
    los = x.get("losses")
    if not los:
        return ["- 没有逐单元的失分记录。"]
    L = [f"- 失分 **{los['lost']}**，得分 {los['won']}。"]
    if los["by_class"]:
        L += ["", "| 归类（启发式） | 失分 | 主要的 how 前缀 |", "|---|---|---|"]
        for c in los["by_class"]:
            fams = "，".join(f"{f['family']} ×{f['n']}" for f in c["families"])
            n = f"{c['n']}（技术 {c['technique']} + 拖延 {c['delay']}）" if "delay" in c else c["n"]
            L.append(f"| {c['zh']} | {n} | {_cell(fams, 90)} |")
        L += ["", "失分原文（数字归一）：" + "；".join(f"{_cell(b['label'], 80)} ×{b['n']}" for b in los["by_label"][:5])]
    if los["won_by_family"]:
        L.append("得分来源：" + "；".join(f"{w['family']} ×{w['n']}" for w in los["won_by_family"]))
    sc = los.get("scorers") or {}
    if sc.get("self") or sc.get("other"):
        L.append("得分者：本方 " + ("，".join(f"{k} {v}" for k, v in sc["self"].items()) or "—") + "；对方 "
                 + ("，".join(f"{k} {v}" for k, v in sc["other"].items()) or "—"))
    inc = x.get("incidents") or []
    if inc:
        L += ["", "| 世界事件 | 本方 | 对方 |", "|---|---|---|"]
        L += [f"| {i['ev']} | {i['self']} | {i['other']} |" for i in inc[:8]]
    return L


def _platform_lines(a) -> list:
    p = a["platform"]
    L = [f"- 判定：{'有效' if p['valid'] else '作废' if p['valid'] is False else '?'}，termination {p['termination']}"
         + (f"，故障 {', '.join(p['faults'])}" if p["faults"] else "，没有故障")
         + (f"；重打建议 {p['rerun'].get('reason')}" if isinstance(p.get("rerun"), dict) and p["rerun"].get("reason") else "")
         + "。"]
    if p["attempts"]:
        L.append("- 同一 Fixture 的其他开赛：" + "；".join(
            f"{x['run']} {'有效' if x['valid'] else '作废' if x['valid'] is False else x['state']}"
            + (f"（{', '.join(x['faults'])}）" if x["faults"] else "") for x in p["attempts"]))
    if p["integrity"]:
        L.append("- 完整性：" + "，".join(
            f"{r['reading']} {_g(r['value'])}"
            + (f" / {r['tolerance']}" if r["tolerance"] is not None else "") + (" **超出**" if r["over"] else "")
            for r in p["integrity"])
                 + (f"；迟到动作 {p['late_acts']}，迟到观测 {p['late_observations']}" if p.get("late_acts") is not None
                    else "") + "。")
    for s, m in (p["model_api"] or {}).items():
        L.append(f"- 模型服务 {s}：调用 {m['calls']}，错误 {m['errors']}（可恢复 {m['transient']}，未恢复 {m['unrecovered']}），"
                 f"等待 {_s(m['wait_s'])} s" + (f" / 门槛 {_s(m['threshold_s'])} s" if m.get("threshold_s") else "")
                 + (f"，赛后错误 {m['after_match_end']}" if m.get("after_match_end") else "") + "。")
    for s, e in (p["harness_exits"] or {}).items():
        L.append(f"- {s} 的 agent 进程退出：相对比赛结束 {_s(e['vs_match_end_s'])} s（code {e['code']}）。")
    for c in p.get("crash_artifacts") or []:
        L.append(f"- core dump（未收集）：{c.get('seat') or '世界/平台'} {c.get('path')}，{_g((c.get('bytes') or 0) / 1e9)} GB，"
                 f"{c.get('kind')}。")
    L.append(f"- 比赛墙钟 {_s(p['match_wall_s'])} s，其中复盘窗口暂停 {_s(p['paused_in_reviews_s'])} s。")
    return L


def markdown(a: dict) -> str:
    seats = a["seats"]
    who = "，".join(f"{s}={x['entry']}" for s, x in seats.items())
    fs = a.get("final_scores") or {}
    if isinstance(fs, dict) and fs and all(v is None for v in fs.values()) and a.get("ranking"):
        fs = "名次 " + "、".join(str(r) for r in a["ranking"])
    sn = a.get("score_name") or {}            # the sport's name for the score (e.g. 赛道进度) and what goes beside it
    beside = sn.get("beside_zh") or {}
    score = (f"{sn.get('label_zh') or '比分'} " + " : ".join(f"{k} {v}" + (f"（{beside[k]}）" if beside.get(k) else "")
                                                             for k, v in fs.items()) if isinstance(fs, dict) else fs)
    L = [f"# 赛后分析：{a['run_id']}", "",
         f"{a.get('task') or a.get('taskspec')} · 种子 {a.get('seed')} · {a.get('continuity') or '?'} · {who} · "
         f"{score} · "
         f"{'有效' if a['platform']['valid'] else '作废' if a['platform']['valid'] is False else '?'}"
         + (f" · 标签 {a['label']}" if a.get("label") else ""), "", "## 一句话发现", ""]
    L += [f"{i}. {f['text']}" for i, f in enumerate(a["findings"], 1)] or ["（没有足够的数据）"]
    multi = len(seats) > 1
    sections = (("1. 比分走势", _score_lines), ("2. 程序版本时间线", _program_lines), ("3. 准备期怎么用的", _prep_lines),
                ("4. 复盘", _review_lines), ("5. 失分归因", _loss_lines))
    for title, fn in sections:
        L += ["", f"## {title}"]
        for s, x in seats.items():
            if multi:
                L += ["", f"### 座位 {s}（{x['entry']}）"]
            L += [""] + fn(x)
    L += ["", "## 6. 平台和完整性", ""] + _platform_lines(a)
    ga = a.get("goal_attribution")
    gl = []
    for s, x in seats.items():                 # the goals the ball's path credits differently from the referee
        for u in ((x.get("score") or {}).get("units") or []):
            g = u.get("goal")
            if not (g and g.get("kind") in ("deflected", "own_goal") and u.get("won")):
                continue
            chk = "；".join(f"{c['robot']} 触球前{'在门框内' if c.get('on_target') else '不进门'}（{c.get('why')}"
                           + (f"，余量 {c['margin_m']} m" if c.get("margin_m") is not None else "") + "）"
                           for c in g.get("checks") or [])
            gl.append(f"- t = {u.get('sim_t')} s，{u['for']}:{u['against']}（{s} 得分）：裁判记最后触球 "
                      f"{g.get('last_touch')}；" + (f"计入 {g['by']} 的射门，被 {'、'.join(g['deflected_by'])} 碰进"
                                                   if g["kind"] == "deflected" else f"乌龙 {g['by']}")
                      + (f"。{chk}" if chk else ""))
    if ga and ga.get("rejected"):
        L += ["", "## 7. 进球归属（按球路）", "", f"- 没有采用 {ga['source']}：{ga['rejected']}。进球按裁判记的最后触球。"]
    elif ga:
        L += ["", "## 7. 进球归属（按球路）", "",
              f"- 依据 {ga['source']}（{ga['matched']}/{ga['goals']} 球对上）。规则：{ga['rule']}。"]
        L += gl or ["- 每个进球都和裁判记的最后触球一致。"]
    L += ["", "---", f"口径：{a['schema']} {a['analyzer']}；比分来源 {a['score_source']}。启发式："
          + "；".join(a["heuristics"]) + "。", ""]
    return "\n".join(L)
