"""eo judge: re-judge archived Run evidence (offline). The normalized verdict (JCS without `meta`) is a pure function
of the evidence and the judge, so judging again must give the same bytes.

  eo judge RUN_DIR                    judge, print a summary; compare with RUN_DIR's own verdict.json when it is an
                                      eo-verdict/1 (exit 1 if the normalized bytes differ)
  eo judge RUN_DIR --out FILE         also write the verdict (canonical JSON)
  eo judge RUN_DIR --against FILE     compare with that verdict instead
  eo judge RUN_DIR --print            print the whole verdict
  eo judge RUN_DIR --compare          a legacy Harbor trial: the old verdict, the new one and the rule behind each
                                      difference
  eo judge --batch DIR... [--json F]  every trial under the directories (a directory holding result.json); a table
                                      of old and new verdicts (--json: the full comparison as JSON lines)

RUN_DIR is a Run directory (run.json + evidence.json), a Harbor trial directory (result.json, artifacts/) or a
Harbor job directory with one trial.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import canon, compare, evidence, verdict as judge_mod


def _summary(v: dict) -> str:
    sides = ", ".join(f"{s}:{x['status']}/{x['rank']}/{x['score']}" for s, x in v["sides"].items())
    rules = v["diagnostics"].get("fault_rules") or [""] * len(v["faults"])
    faults = "; ".join(f"{f['class']}/{f['code']}({f['effect']},{r})" for f, r in zip(v["faults"], rules)) or "none"
    return (f"{v['run_id']}  valid={v['valid']}  termination={v['termination']}  winner={v['winner']}\n"
            f"  sides: {sides}\n  faults: {faults}\n  rerun: {v['rerun']}\n"
            f"  normalized digest: {judge_mod.verdict_digest(v)}")


def judge_dir(path) -> dict:
    return judge_mod.judge(evidence.load(path))


def trials_under(roots) -> list:
    """Trial directories under the roots; a job marked <job>.EXCLUDED (runs the operators struck out) and runs under
    failed_netpool/ (never opened, not counted by their reports) are skipped."""
    out = []
    for r in roots:
        for res in sorted(Path(r).rglob("result.json")):
            d = res.parent
            if not ((d / "artifacts").is_dir() or (d / "verifier").is_dir() or (d / "matchrun.json").is_file()):
                continue
            if "failed_netpool" in d.parts or any(Path(str(p) + ".EXCLUDED").exists() for p in d.parents):
                continue
            out.append(d)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="eo judge", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_dir", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--against")
    ap.add_argument("--print", action="store_true", dest="show")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.batch:
        rows = []
        sink = open(a.json, "w") if a.json else None
        for t in trials_under(a.run_dir):
            try:
                v = judge_dir(t)
                again = judge_dir(t)
                stable = judge_mod.verdict_bytes(v) == judge_mod.verdict_bytes(again)
            except Exception as e:  # noqa: BLE001
                print(f"{t}: judge error {type(e).__name__}: {e}", file=sys.stderr)
                continue
            old = compare.old_verdict(t)
            x = compare.explain(old, v)
            rows.append((t, v, x, stable))
            if sink:
                sink.write(json.dumps({"trial": str(t), "old": old, "old_result": compare.old_result(t),
                                       "new": {k: v[k] for k in ("run_id", "valid", "termination", "winner",
                                                                 "ranking", "sides", "faults", "checks", "rerun")},
                                       "reviews": v["diagnostics"].get("reviews", {}).get("by_seat"),
                                       "model_api": v["diagnostics"].get("model_api"),
                                       "explain": x, "rejudge_identical": stable}) + "\n")
        if sink:
            sink.close()
        for t, v, x, stable in rows:
            o = x["old"] or {}
            print("\t".join([t.parent.name[:70], f"{o.get('status')}/{o.get('class')}/{o.get('reason')}",
                             f"{'valid' if v['valid'] else 'void'}/{x['new_class']}/"
                             + (",".join(f"{f['class']}:{f['code']}" for f in v["faults"]) or "-"),
                             "; ".join(x["differences"]) or "same", ",".join(x["rules"]),
                             "stable" if stable else "UNSTABLE"]))
        return 0 if all(r[3] for r in rows) else 1
    if len(a.run_dir) != 1:
        ap.error("give one RUN_DIR (or --batch DIR...)")
    ev = evidence.load(Path(a.run_dir[0]))
    run = ev.root
    v = judge_mod.judge(ev)
    print(_summary(v))
    if a.out:
        Path(a.out).write_bytes(canon.jcs(v) + b"\n")
    if a.show:
        print(json.dumps(v, indent=1, ensure_ascii=False))
    if a.compare:
        x = compare.explain(compare.old_verdict(run), v)
        print(json.dumps(x, indent=1, ensure_ascii=False))
    against = Path(a.against) if a.against else None
    if against is None:
        for c in (run / "verdict.json", run / "verifier" / "verdict.json"):
            if c.is_file():
                try:
                    if json.loads(c.read_text()).get("schema") == judge_mod.SCHEMA:
                        against = c
                        break
                except ValueError:
                    pass
    if against is not None:
        old = json.loads(against.read_text())
        same = judge_mod.verdict_bytes(old) == judge_mod.verdict_bytes(v)
        print(f"against {against}: {'identical' if same else 'DIFFERS'} (normalized bytes)")
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
