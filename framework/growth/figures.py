"""The growth re-test's figures (framework/growth), zh and en, from RES files (collect):

  growth(res, out, lang)   the growth curve of one sport: x = the checkpoints (line start, after match 1 / 3 / 5,
                           the last), one line per model with its 95 % band; duel: the mean score share over the
                           opponent tiers (0.5 dashed = even), thin lines per tier; solo: the ratio to the reference
                           (1.0 dashed = the reference)
  climb(res, cfg, out, lang)   the capability-tree climb: per line a grid of the 8 nodes (rows, bottom = layer 1) x
                           checkpoints (pass / fail / untested / unavailable), and the depth of every line over the
                           checkpoints
matplotlib is imported here only (the rest of the package needs nothing installed).
"""
from __future__ import annotations

from pathlib import Path

from . import config as C

COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cc2", "#5c5c5c"]
INK, SEC, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
ST_COL = {"pass": "#1baf7a", "fail": "#f2c4b0", "untested": "#ffffff", "unavailable": "#e4e4e4"}
TXT = {
    "zh": {"duel": "得分占比（对固定对手，0.5 = 打平）", "solo": "相对参考程序（1.0 = 参考）", "even": "打平",
           "ref": "参考程序", "kickoff": "开赛", "final": "终场", "m": "第 {k} 场", "title": "{sport}：成长曲线",
           "sub": "固定对手、固定种子，冻结程序、0 次模型调用；阴影 = 95 % CI（种子自助法）",
           "climb": "{sport}：能力树攀爬", "depth": "深度（从底往上连续通过的最高节点）",
           "pass": "通过", "fail": "未通过", "untested": "未考到", "unavailable": "暂不可测",
           "tiers": {"middle": "中等", "strong": "强", "strongest": "最强"}, "mean": "三档平均"},
    "en": {"duel": "score share vs fixed opponents (0.5 = even)", "solo": "ratio to the reference (1.0 = reference)",
           "even": "even", "ref": "reference", "kickoff": "kick-off", "final": "full time", "m": "M{k}",
           "title": "{sport}: growth curve",
           "sub": "fixed opponents and seeds, frozen programs, 0 model calls; band = 95 % CI (seed bootstrap)",
           "climb": "{sport}: capability-tree climb", "depth": "depth (highest node reached from the bottom)",
           "pass": "pass", "fail": "fail", "untested": "not examined", "unavailable": "not measurable yet",
           "tiers": {"middle": "middle", "strong": "strong", "strongest": "strongest"}, "mean": "mean of tiers"},
}


def _plt():
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib import font_manager as fm  # noqa: PLC0415
    names = {f.name for f in fm.fontManager.ttflist}
    for cand in ("Noto Sans CJK SC", "Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei"):
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams.update({"axes.edgecolor": SEC, "axes.labelcolor": INK, "xtick.color": SEC, "ytick.color": SEC,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def cp_label(cp: str, lang: str) -> str:
    t = TXT[lang]
    kind, _, k = cp.partition(":")
    m = t["m"].format(k=k)
    return f"{m} {t['kickoff']}" if kind == "kickoff" else (f"{m} {t['final']}" if lang == "zh" else f"{m} final")


def _xs(res) -> list:
    cps = []
    for line in (res.get("order") or {}).values():
        for c in line:
            if c not in cps:
                cps.append(c)
    return sorted(cps, key=lambda c: (int(c.split(":")[1]), c.split(":")[0] != "kickoff"))


def growth(res: dict, out: Path, lang: str = "zh", title: str | None = None) -> Path:
    plt = _plt()
    t = TXT[lang]
    xs = _xs(res)
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=150)
    duel = res["kind"] == "duel"
    for i, (line, cps) in enumerate(sorted((res.get("scores") or {}).items())):
        c = COL[i % len(COL)]
        pts = [(xs.index(cp), v["overall"]) for cp, v in cps.items() if v["overall"].get("mean") is not None]
        pts.sort()
        if not pts:
            continue
        x = [p[0] for p in pts]
        ax.plot(x, [p[1]["mean"] for p in pts], "-o", color=c, lw=2, ms=5,
                label=(res.get("labels") or {}).get(line, line) + ("" if not duel else f" ({t['mean']})"))
        band = [(p[0], p[1]["lo"], p[1]["hi"]) for p in pts if p[1].get("lo") is not None]
        if band:
            ax.fill_between([b[0] for b in band], [b[1] for b in band], [b[2] for b in band], color=c, alpha=0.15,
                            lw=0)
        if duel:
            tiers = res.get("tiers") or {}
            for j, opp in enumerate(sorted({o for v in cps.values() for o in v.get("per_opponent", {})})):
                pp = sorted((xs.index(cp), v["per_opponent"][opp]["mean"]) for cp, v in cps.items()
                            if opp in v.get("per_opponent", {}) and v["per_opponent"][opp].get("mean") is not None)
                if pp:
                    ax.plot([p[0] for p in pp], [p[1] for p in pp], ls=(0, (2, 2 + j)), color=c, lw=0.9, alpha=0.8)
                    ax.annotate(f"{opp} {t['tiers'].get(tiers.get(opp), '')}", (pp[-1][0], pp[-1][1]),
                                xytext=(4, 0), textcoords="offset points", fontsize=7, color=c, va="center")
    ax.axhline(0.5 if duel else 1.0, color=SEC, ls="--", lw=1)
    ax.text(len(xs) - 0.5, 0.5 if duel else 1.0, t["even"] if duel else t["ref"], fontsize=8, color=SEC,
            va="bottom", ha="right")
    if duel:
        ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([cp_label(c, lang) for c in xs], fontsize=8)
    ax.set_xlim(-0.3, max(len(xs) - 0.7, 0.7))
    ax.set_ylabel(t["duel"] if duel else t["solo"], fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title((title or t["title"].format(sport=(res.get("names") or {}).get(lang, res["sport"]))) + "\n", fontsize=11, color=INK, loc="left")
    ax.text(0, 1.02, t["sub"], transform=ax.transAxes, fontsize=7.5, color=SEC)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def climb(res: dict, cfg: dict, out: Path, lang: str = "zh", title: str | None = None) -> Path:
    plt = _plt()
    from matplotlib.patches import Patch, Rectangle  # noqa: PLC0415
    t = TXT[lang]
    nodes = [n for n in sorted(cfg.get("node") or [], key=lambda n: n.get("layer", 9))]
    lines = sorted((res.get("tree") or {}).keys())
    xs = _xs(res)
    nl = max(len(lines), 1)
    fig = plt.figure(figsize=(3.0 * nl + 4.4, 4.8), dpi=150)
    gs = fig.add_gridspec(1, nl + 1, width_ratios=[1.0] * nl + [1.25], wspace=0.08)
    for i, line in enumerate(lines):
        ax = fig.add_subplot(gs[0, i])
        tr = res["tree"][line]
        for cx, cp in enumerate(xs):
            for ny, n in enumerate(nodes):
                st = ((tr.get(cp) or {}).get("nodes") or {}).get(n["id"], {}).get("status")
                if st is None:
                    continue
                ax.add_patch(Rectangle((cx, ny), 0.92, 0.88, color=ST_COL[st], ec=SEC if st == "untested" else
                                       "none", lw=0.5, hatch="///" if st == "untested" else None))
        ax.set_xlim(0, len(xs))
        ax.set_ylim(0, len(nodes))
        ax.set_xticks([x + 0.46 for x in range(len(xs))])
        ax.set_xticklabels([cp_label(c, lang) for c in xs], rotation=60, fontsize=7, ha="right")
        ax.set_yticks([y + 0.44 for y in range(len(nodes))])
        ax.set_yticklabels([f"L{n['layer']} {n.get(lang) or n['id']}" for n in nodes] if i == 0 else [], fontsize=7.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title((res.get("labels") or {}).get(line, line), fontsize=9, color=INK)
    ax = fig.add_subplot(gs[0, nl])
    for i, line in enumerate(lines):
        tr = res["tree"][line]
        pts = [(xs.index(cp), v["depth"]) for cp, v in tr.items()]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=COL[i % len(COL)], lw=2, ms=5,
                label=(res.get("labels") or {}).get(line, line))
    ax.set_ylim(-0.3, len(nodes) + 0.3)
    ax.set_yticks(range(len(nodes) + 1))
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([cp_label(c, lang) for c in xs], rotation=60, fontsize=7, ha="right")
    ax.yaxis.tick_right()
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(t["depth"], fontsize=8.5, color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.legend(handles=[Patch(color=ST_COL[k], label=t[k]) for k in ("pass", "fail")] +
               [Patch(facecolor="white", edgecolor=SEC, hatch="///", label=t["untested"]),
                Patch(color=ST_COL["unavailable"], label=t["unavailable"])],
               loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.suptitle(title or t["climb"].format(sport=(res.get("names") or {}).get(lang, res["sport"])), fontsize=11, x=0.02, ha="left", color=INK)
    fig.subplots_adjust(bottom=0.27, top=0.86, left=0.17, right=0.95)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
