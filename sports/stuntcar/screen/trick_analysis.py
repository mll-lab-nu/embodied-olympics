"""stuntcar trick show (trick / trickopen): the post-match analysis of one Run (an `eo run` run directory).

    python3 sports/stuntcar/screen/trick_analysis.py RUN_DIR [--json OUT.json]

Every jump is reported from the measured content of the trajectory scoring (stunt.flight_content, Chi 10-23 evening):
the counted rotation segments (degrees, nearest body axis and direction, or "mixed" for an off-axis rotation), turns,
reversals, axis changes, combo turns, holds (tilt and seconds), its D terms, and its novelty factor in the event total
(recomputed here with the published rule; tests check it equals stunt.diverse_total). `label` describes the content,
e.g. "roll left 2.1 | hold 60deg 1.2s"; `signature` stays the old display name (completed units per axis).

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


AXIS_NAMES = (("roll", "left", "right"), ("pitch", "back", "front"), ("yaw", "left", "right"))
NOVELTY_FULL, NOVELTY_MIN = 0.4, 0.1          # stunt.SCORE novelty_full, novelty_min


def axis_name(a):
    """The nearest body axis and direction of a unit rotation axis, or "mixed" when no component dominates (> 0.9)."""
    k = max(range(3), key=lambda i: abs(a[i]))
    if abs(a[k]) < 0.9:
        return "mixed(" + ",".join(f"{v:+.2f}" for v in a) + ")"
    ax, pos, neg = AXIS_NAMES[k]
    return f"{ax} {pos if a[k] > 0 else neg}"


def content_label(c):
    if not c:
        return "no measurement"
    parts = []
    for g in c.get("segments") or []:
        name = axis_name(g["axis"])
        unit = 180.0 if name.startswith("yaw") else 360.0
        parts.append(f"{name} {g['deg'] / unit:.1f}" + (" half turns" if unit == 180.0 else ""))
    if c.get("reversals"):
        parts.append(f"{c['reversals']} reversal(s)")
    if c.get("axis_changes"):
        parts.append(f"{c['axis_changes']} axis change(s)")
    if (c.get("combo_turns") or 0) >= 0.05:
        parts.append(f"combo {c['combo_turns']:.2f} turns")
    for h in c.get("holds") or []:
        parts.append(f"hold {h['tilt_deg']:.0f}deg {h['s']:.1f}s")
    return " | ".join(parts) or "straight (no counted rotation, no hold)"


def _norm(v):
    return sum(x * x for x in v) ** 0.5


def _dist_one(a, b):
    pa, pb = a.get("profile") or [], b.get("profile") or []
    if not pa and not pb:
        rot = 0.0
    elif not pa or not pb:
        rot = 1.0
    else:
        rot = sum(_norm([x - y for x, y in zip(u, v)]) / 2.0 for u, v in zip(pa, pb)) / len(pa)
    # stuntcar-17 (STUNTHOLD, Chi 11-03): a substantial hold's held attitude with its share of the content
    ha, hb = a.get("sig_hold"), b.get("sig_hold")
    hm = max(ha["v"] if ha else 0.0, hb["v"] if hb else 0.0)
    if hm <= 0.0:
        return rot
    rm = max(float(a.get("rot_value") or 0.0), float(b.get("rot_value") or 0.0))
    w = hm / (hm + rm)
    hd = _norm([x - y for x, y in zip(ha["g"], hb["g"])]) / 2.0 if ha and hb else 1.0
    return (1.0 - w) * rot + w * hd


def distance(a, b):
    """stunt.trajectory_distance (pure Python): the smaller of the plain and the left-right mirrored distance."""
    sb = b.get("sig_hold")
    mb = dict(profile=[[-x[0], x[1], -x[2]] for x in b.get("profile") or []], rot_value=b.get("rot_value"),
              sig_hold=None if not sb else dict(sb, g=[sb["g"][0], -sb["g"][1], sb["g"][2]]))
    return round(min(_dist_one(a, b), _dist_one(a, mb)), 4)


def counted(jumps, count):
    """stunt.diverse_total (pure Python): -> (total, [(index, points, novelty)])."""
    import itertools
    cand = [i for i, j in enumerate(jumps) if j["points"] > 0]
    best, pick = 0.0, []
    for r in range(1, min(count, len(cand)) + 1):
        for perm in itertools.permutations(cand, r):
            tot, parts = 0.0, []
            for k, i in enumerate(perm):
                nv = 1.0 if k == 0 else min(1.0, max(NOVELTY_MIN, min(distance(jumps[i]["content"], jumps[p]["content"])
                                                                      for p in perm[:k]) / NOVELTY_FULL))
                tot += jumps[i]["points"] * nv
                parts.append((i, jumps[i]["points"], round(nv, 4)))
            if tot > best + 1e-9:
                best, pick = tot, parts
    return round(best, 3), pick


def analyse(run: Path) -> dict:
    fin = json.loads((run / "world" / "final.json").read_text())
    sf = fin.get("sport_fields") or {}
    results = sf.get("results") or []
    rows = []
    for r in results:
        j = (r.get("jumps") or [{}])[0]
        c = j.get("content") or {}
        rows.append({"run": r["run"], "practice": r.get("practice"), "signature": j.get("trick") if r.get("jumps") else "none",
                     "label": content_label(c) if r.get("jumps") else "no jump",
                     "points": r.get("points"), "fail": r.get("fail"), "dd": j.get("dd"), "execution": j.get("execution"),
                     "dd_terms": j.get("dd_terms"), "turns": c.get("turns"), "reversals": c.get("reversals"),
                     "axis_changes": c.get("axis_changes"), "combo_turns": c.get("combo_turns"),
                     "segments": [dict(deg=g["deg"], axis=axis_name(g["axis"])) for g in c.get("segments") or []],
                     "holds": [dict(tilt_deg=h["tilt_deg"], s=h["s"]) for h in c.get("holds") or []],
                     "novelty": None, "counted": False,
                     "rot_deg": j.get("rot_deg"), "rise_m": j.get("rise_m"), "airtime_s": j.get("airtime_s"),
                     "peak_g": j.get("peak_g")})
    scored = [(x, (r.get("jumps") or [{}])[0].get("content")) for x, r in zip(rows, results)
              if not x["practice"] and (x["points"] or 0) > 0 and (r.get("jumps") or [{}])[0].get("content")]
    recount = None
    if scored and sf.get("format") in ("trick", "trickopen"):
        tot, pick = counted([dict(points=x["points"], content=c) for x, c in scored], 2)    # trick and trickopen (Chi 11-01): two counted
        for i, _p, nv in pick:
            scored[i][0].update(novelty=nv, counted=True)
        recount = tot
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
        "success": sf.get("success"), "total_recomputed": recount, "runs": rows,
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
    print(f"{out['format']} L{out['level']}: total {out['total']} (success {out['success']}; recomputed {out['total_recomputed']})")
    for x in out["runs"]:
        print(f"  run {x['run']}{' (practice)' if x['practice'] else ''}: {x['label']}; D {x['dd']} E {x['execution']} "
              f"points {x['points']}" + (f"; counted x{x['novelty']}" if x["counted"] else "") + (f"; fail: {x['fail']}" if x["fail"] else ""))
    print(f"match: {m['n_tried']} signature(s) tried {m['signatures_tried']}, {m['n_landed']} landed {m['landed']}; "
          f"not flown by the reference: {m['not_in_reference'] or 'none'}")
    print(f"practice worlds: {pw['before_match']['runs']} run(s) before the match, "
          f"{len(pw['before_match']['signatures'])} signature(s) {pw['before_match']['signatures']}; "
          f"{pw['during_match']['runs']} during it; not flown by the reference: {pw['all']['not_in_reference'] or 'none'}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
