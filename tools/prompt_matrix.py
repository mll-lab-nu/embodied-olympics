#!/usr/bin/env python3
"""The seat instruction and `game rules` of tasks under every competition kind (the unified instruction of 10-30):
ad hoc (the frozen files), a Championship (a persistent round robin; the Task's persistent release) and an Arena (a
fresh round robin rated by Bradley-Terry; the fresh release), or for a one-entrant task a board (fresh: open_board@1;
persistent: the solo series open_board_serial@1). Each
rendering is linted (framework/task/prompt_lint.py). No sport name in this file.

    python3 tools/prompt_matrix.py [--out DIR] [--json FILE] [SPORT[:TASK_ID] ...]    (default: every published task)

Writes DIR/<task>/<variant>.instruction.md and .rules.md, and prints one row per (task, variant): generated, lint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as g  # noqa: E402
import sportlib  # noqa: E402
from framework.competition import brief as brief_mod  # noqa: E402
from framework.task import instruction, prompt_lint, rules, season, spec  # noqa: E402

# The demo competitions of the matrix (eo-competition/1, the fields brief.py reads); the titles are the event names.
CHAMPIONSHIP = {"competition_id": "eo-championship", "title": "the Embodied Olympics Championship", "official": True,
                "continuity": {"mode": "persistent", "persistent": {
                    "lines": "per_entrant", "carry": ["workspace", "home"],
                    "disk": {"cap": "20GiB", "mode": "soft", "warn_at": 0.8, "over_cap": "not_carried",
                             "usage_in_status": True}}},
                "schedule": {"strategy": "round_robin_serial@1", "params": {"draws": "allowed"}, "concurrency": 1},
                "aggregate": {"rule": "league_table@1", "primary": "table", "missing": "no_result"}}
ARENA = {"competition_id": "eo-arena", "title": "the Embodied Olympics Open Arena", "official": True,
         "continuity": {"mode": "fresh"}, "schedule": {"strategy": "round_robin@1", "params": {}, "concurrency": 4},
         "aggregate": {"rule": "pairwise_matrix+bradley_terry@1", "primary": "matrix", "missing": "no_result"}}
BOARD = {"competition_id": "eo-board", "title": "the Embodied Olympics Open Arena", "official": True,
         "continuity": {"mode": "fresh"}, "schedule": {"strategy": "open_board@1", "params": {}, "concurrency": 4},
         "aggregate": {"rule": "win_rate@1", "primary": "table", "missing": "no_result"}}
SOLO_BOARD = dict(BOARD, aggregate={"rule": "mean_score@1", "primary": "table", "missing": "no_result"})


def build(sport: str, tid: str, continuity: str | None = None) -> dict:
    t = dict(dict(g.tasks_of(sport))[tid])
    d = g.task_decl(sportlib.decl(sport), t)      # the entry's own [[tasks]] timing over [timing], as tools/generate.py
    if continuity:
        t["_continuity"] = continuity
    ctx = g.task_context(d, t, tid)
    ts, _ = spec.build(ctx)
    text = instruction.render(ts, d, t, ctx)
    if g.legacy(d, t):
        text += "\n## The skill contract (legacy task)\n" + g.modes_section(d, t).strip() + "\n"
    return {"d": d, "t": t, "ctx": ctx, "ts": ts, "text": text, "rules": rules.rules_md(d, t, ts)}


def variants(sport: str, tid: str) -> list[tuple[str, dict | None, dict]]:
    """[(variant, competition or None, built)] for one task."""
    base = build(sport, tid)
    ts = base["ts"]
    fresh = base if ts["continuity"] == "fresh" else build(sport, tid, "fresh")
    try:
        pers = base if ts["continuity"] == "persistent" else build(sport, tid, "persistent")
    except ValueError:                  # persistent v1 is only for one seat per side (decided 10-21)
        pers = None
    entrants = [s for s in ts["slots"]["sides"] if s["kind"] == "entrant"]
    out = [("adhoc", None, base)]
    if len(entrants) >= 2:
        race = len(ts["slots"]["sides"]) > 2         # a field of entrants: a grand prix scored by points
        grand_prix = {"schedule": {"strategy": "grand_prix@1", "params": {}, "concurrency": 1},
                      "aggregate": {"rule": "points_total@1", "primary": "table", "missing": "no_result"}}
        if pers is not None:       # a league sport's round robin keeps a table; the others rate head to head
            out.append(("championship", CHAMPIONSHIP if season.league_task(ts) else
                        dict(CHAMPIONSHIP, **(grand_prix if race else {"aggregate": ARENA["aggregate"]})), pers))
        out.append(("arena", dict(ARENA, **grand_prix) if race else ARENA, fresh))
    else:
        board = BOARD if any(s["kind"] == "platform" for s in ts["slots"]["sides"]) else SOLO_BOARD
        if pers is not None:        # the persistent solo series: serial lines on the same seeds (PERSIST4 11-03)
            serial = {"strategy": "open_board_serial@1", "concurrency": 4,
                      "params": {"seeds": ["hidden-pool/x/1", "hidden-pool/x/2", "hidden-pool/x/3"]}}
            # ranked as `eo comp define` ranks it: the Task's series rule (TaskSpec scoring.series_rule), else the
            # default mean_round@1 (Chi 11-04 PM: every solo series ranks by the mean of its rounds)
            srule = (pers["ts"].get("scoring") or {}).get("series_rule") or "mean_round@1"
            out.append(("board-persistent", dict(board, continuity=CHAMPIONSHIP["continuity"], schedule=serial,
                                                    title=CHAMPIONSHIP["title"],
                                                    competition_id=CHAMPIONSHIP["competition_id"],
                                                    aggregate={"rule": srule, "primary": srule.split("@")[0],
                                                               "missing": "no_result"}),
                        pers))
        out.append(("board", board, fresh))
    return out


def render_all(targets: list[str], out: Path | None) -> list[dict]:
    rows = []
    for tgt in targets:
        sport, _, only = tgt.partition(":")
        for tid, _t in g.tasks_of(sport):
            if only and tid != only:
                continue
            try:
                vs = variants(sport, tid)
            except Exception as e:  # noqa: BLE001  (a task the generator refuses: reported, not hidden)
                rows.append({"sport": sport, "task": tid, "variant": "-", "generated": False, "lint": [str(e)]})
                continue
            for name, comp, b in vs:
                text, rmd = brief_mod.seat_files(comp, b["ts"], b["text"], b["rules"])
                problems = prompt_lint.lint(text, b["ts"], b["d"], b["t"], b["ctx"], rules_text=rmd, competition=comp)
                rows.append({"sport": sport, "task": tid, "variant": name, "track": b["ts"]["track"],
                             "format": b["ts"]["format"], "continuity": b["ts"]["continuity"], "generated": True,
                             "lint": problems, "chars": len(text)})
                if out:
                    o = out / tid
                    o.mkdir(parents=True, exist_ok=True)
                    (o / f"{name}.instruction.md").write_text(text)
                    (o / f"{name}.rules.md").write_text(rmd or "")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    targets = a.targets or [s for s in sportlib.names() if sportlib.decl(s)["sport"].get("publish")]
    rows = render_all(targets, Path(a.out) if a.out else None)
    bad = 0
    for r in rows:
        ok = r["generated"] and not r["lint"]
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {r['task']:62s} {r['variant']:17s} " + ("; ".join(r["lint"])[:300]))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} renderings, {bad} with problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
