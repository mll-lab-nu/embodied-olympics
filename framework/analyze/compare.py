"""A series of Runs (a persistent line, or a set of fresh Runs): one row per Run for one seat, trends, findings."""
from __future__ import annotations

from .findings import _s, _seq, series_findings
from .render import _k


def row(a: dict, seat: str | None = None) -> dict:
    seat = seat if seat in a["seats"] else next(iter(a["seats"]), None)
    x = a["seats"].get(seat) or {}
    sc, p, dep, rev, los = x.get("score"), x.get("prep") or {}, x.get("programs") or {}, x.get("reviews") or {}, \
        x.get("losses")
    srcs = rev.get("sources") or {}
    src = "—" if not srcs else max(srcs, key=srcs.get) if len(srcs) == 1 or max(srcs.values()) == sum(
        srcs.values()) else "mixed"
    fs = a.get("final_scores") or {}
    f = sc["for"] if sc else fs.get(seat)
    ag = sc["against"] if sc else None
    return {"run_id": a["run_id"], "seat": seat, "entry": x.get("entry"), "seed": a.get("seed"),
            "position": ((p.get("carry_in") or {}).get("position")), "valid": a["platform"]["valid"],
            "result": x.get("result"), "for": f, "against": ag, "prep_s": p.get("prep_s"),
            "calls": p.get("calls"), "calls_prep": (p.get("calls_by_phase") or {}).get("prep", 0),
            "input_tokens": p.get("input_tokens"), "output_tokens": p.get("output_tokens"),
            "deploys": dep.get("count"), "versions": dep.get("versions"), "switches": dep.get("switches_in_match"),
            "reviews_due": rev.get("due"), "review_source": src, "templates": rev.get("template"),
            "missing": rev.get("missing"), "refused": rev.get("refused"),
            "changed_after_review": (rev.get("follow") or {}).get("changed_program", 0),
            "lost": los["lost"] if los else None,
            "loss_classes": {c["class"]: c["n"] for c in los["by_class"]} if los else {},
            "loss_label": {c["class"]: c["label"] for c in los["by_class"]} if los else {},
            "serve_delay": next((c.get("delay", 0) for c in los["by_class"] if c["class"] == "own_serve_fault"), 0)
            if los else 0,
            "top_loss": (los["by_class"][0]["label"] + f" {los['by_class'][0]['n']}") if los and los["by_class"] else "—",
            "api_wait_s": ((a["platform"]["model_api"] or {}).get(seat) or {}).get("wait_s"),
            "faults": a["platform"]["faults"], "top_finding": (a["findings"][0]["text"] if a["findings"] else "")}


def compare(analyses: list, seat: str | None = None) -> dict:
    rows = [row(a, seat) for a in analyses]
    trends = {k: [r[k] for r in rows] for k in ("for", "against", "prep_s", "calls", "input_tokens", "switches",
                                                  "templates", "changed_after_review", "lost")}
    classes = sorted({k for r in rows for k in r["loss_classes"]})
    trends["loss_classes"] = {k: [r["loss_classes"].get(k, 0) for r in rows] for k in classes}
    trends["serve_delay"] = [r["serve_delay"] for r in rows]
    return {"schema": "eo-analysis-series/1", "seat": rows[0]["seat"] if rows else seat, "rows": rows,
            "trends": trends, "findings": series_findings(rows)}


def markdown(c: dict) -> str:
    L = [f"# Series analysis ({len(c['rows'])} Runs, seat {c['seat']})", "", "## Findings", ""]
    L += [f"{i}. {f['text']}" for i, f in enumerate(c["findings"], 1)]
    L += ["", "## Per Run", "", "| # | Run | Entry | Seed | Position | Score | Result | Valid | Prep s | Calls (prep) "
          "| Input / output | Deploys / versions / in-match switches "
          "| Reviews due / source / template / missing / refused | Switched after review | Main loss | Model wait s |",
          "|" + "---|" * 16]
    for i, r in enumerate(c["rows"], 1):
        L.append(f"| {i} | `{r['run_id']}` | {r['entry']} | {r['seed']} | {r['position'] or '—'} | {r['for']}:{r['against']} "
                 f"| {r['result']} | {'yes' if r['valid'] else 'no' if r['valid'] is False else '?'} | {_s(r['prep_s'])} "
                 f"| {r['calls']} ({r['calls_prep']}) | {_k(r['input_tokens'])} / {_k(r['output_tokens'])} "
                 f"| {r['deploys']} / {r['versions']} / {r['switches']} | {r['reviews_due']} / {r['review_source']} / "
                 f"{r['templates']} / {r['missing']} / {r['refused']} | {r['changed_after_review']} | {r['top_loss']} "
                 f"| {_s(r['api_wait_s'])} |")
    t = c["trends"]
    L += ["", "## Trends", "", f"- Score (for) {_seq(t['for'])}; (against) {_seq(t['against'])}",
          f"- Prep s {_seq(t['prep_s'])}; calls {_seq(t['calls'])}; in-match program switches {_seq(t['switches'])}",
          f"- Template reviews {_seq(t['templates'])}; program switched after a review {_seq(t['changed_after_review'])}"]
    names = {}
    for r in c["rows"]:
        names.update(r["loss_label"])
    for k, seq in t["loss_classes"].items():
        extra = ""
        if k == "own_serve_fault":
            extra = f" (technique {_seq([a - b for a, b in zip(seq, t['serve_delay'])])}, delay {_seq(t['serve_delay'])})"
        L.append(f"- Lost units, {names.get(k, k)}: {_seq(seq)}{extra}")
    L += ["", "## Top finding per Run", ""] + [f"{i}. `{r['run_id']}`: {r['top_finding']}" for i, r in
                                            enumerate(c["rows"], 1)]
    return "\n".join(L) + "\n"
