"""stuntcar trick show (trick / trickopen): the post-match analysis of one Run (an `eo run` run directory).

    python3 sports/stuntcar/screen/trick_analysis.py RUN_DIR [--json OUT.json]

What it counts:
  match        every run of the event (practice + scored, world/final.json sport_fields.results): its signature (the
               trick name of its jump, e.g. roll_right_1, yaw_left_180, roll_right_1+yaw_left_180, straight), points,
               failure; the number of different signatures attempted (a run without a jump: "none") and landed
               (points > 0), the signatures the reference program never flies, the event total
  preparation  the practice worlds' trick log (seats/A/output/.practice_tricks.jsonl: the plugin's practice_config
               makes every practice world append each finished run): runs and different signatures before the
               match started (world/episode.jsonl match_start), during the match (reviews) and in all; the log is
               best effort (practice worlds in the seat's sandbox write it; it is the seat's own file)
REFERENCE_SIGNATURES: what builtin_players.FlatReference flies in these formats (straight, a roll right, a roll left, an
air 180 to the right); the forced plans of the measurements add roll_right_2 and the boosted jump (straight).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

REFERENCE_SIGNATURES = {"straight", "roll_right_1", "roll_left_1", "yaw_right_180"}


def load_jsonl(p: Path):
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def match_start(run: Path):
    for r in load_jsonl(run / "world" / "episode.jsonl"):
        if r.get("ev") == "match_start":
            return float(r.get("ts", 0.0))
    return None


def analyse(run: Path) -> dict:
    fin = json.loads((run / "world" / "final.json").read_text())
    sf = fin.get("sport_fields") or {}
    results = sf.get("results") or []
    rows = []
    for r in results:
        j = (r.get("jumps") or [{}])[0]
        rows.append({"run": r["run"], "practice": r.get("practice"), "signature": j.get("trick") if r.get("jumps") else "none",
                     "points": r.get("points"), "fail": r.get("fail"), "dd": j.get("dd"), "execution": j.get("execution"),
                     "rot_deg": j.get("rot_deg"), "rise_m": j.get("rise_m"), "airtime_s": j.get("airtime_s"),
                     "peak_g": j.get("peak_g")})
    tried = Counter(x["signature"] for x in rows if x["signature"] != "none")
    landed = sorted({x["signature"] for x in rows if (x["points"] or 0) > 0})
    novel = sorted(s for s in tried if s not in REFERENCE_SIGNATURES)
    t0 = match_start(run)
    plog = []
    for name in ("output", "app/output"):
        plog = load_jsonl(run / "seats" / "A" / name / ".practice_tricks.jsonl") or plog
    prep = [x for x in plog if t0 is None or x.get("t", 0) < t0]
    during = [x for x in plog if t0 is not None and x.get("t", 0) >= t0]
    sig = lambda xs: sorted({str(x.get("trick")) for x in xs if x.get("trick")})   # noqa: E731
    return {
        "run_dir": str(run), "format": sf.get("format"), "level": sf.get("level"), "total": sf.get("total"),
        "success": sf.get("success"), "runs": rows,
        "match": {"signatures_tried": dict(tried), "n_tried": len(tried), "landed": landed, "n_landed": len(landed),
                  "not_in_reference": novel},
        "practice_worlds": {"log_lines": len(plog), "before_match": {"runs": len(prep), "signatures": sig(prep)},
                            "during_match": {"runs": len(during), "signatures": sig(during)},
                            "all": {"runs": len(plog), "signatures": sig(plog),
                                    "not_in_reference": sorted(set(sig(plog)) - REFERENCE_SIGNATURES)}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = analyse(Path(a.run))
    m, pw = out["match"], out["practice_worlds"]
    print(f"{out['format']} L{out['level']}: total {out['total']} (success {out['success']})")
    print(f"match: {m['n_tried']} signature(s) tried {m['signatures_tried']}, {m['n_landed']} landed {m['landed']}; "
          f"not flown by the reference: {m['not_in_reference'] or 'none'}")
    print(f"practice worlds: {pw['before_match']['runs']} run(s) before the match, "
          f"{len(pw['before_match']['signatures'])} signature(s) {pw['before_match']['signatures']}; "
          f"{pw['during_match']['runs']} during it; not flown by the reference: {pw['all']['not_in_reference'] or 'none'}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
