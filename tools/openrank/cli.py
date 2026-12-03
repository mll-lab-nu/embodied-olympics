#!/usr/bin/env python3
"""Open Ranking Protocol from the command line (every key containing "seed" is dropped from every input file while
it is parsed, so a hidden seed value can never reach a decision or the output).

    python -m tools.openrank next  --board episodic|continual --sport S --history H.json [--entrant E]
                                   the uniquely defined next match of the board (or of entrant E) and why
    python -m tools.openrank table --history H.json        the board as published (rank only when confirmed)
    python -m tools.openrank audit --history H.json [--summary | --verbose]
                                   recompute every scheduled decision decided under this protocol version (records
                                   with an earlier "protocol" are counted apart); exit 1 on a difference
    python -m tools.openrank rungs --finals F.json                 rung selection: F = [{"model", "programs":
                                   [{"id", "seat", "score" (mean share v the references), "broken", "side_locked",
                                     "weakest_share" (share v the weakest scripted level: below 0.10 no rung),
                                     "results": [[reference, share], ...] (optional: existing results)}]}]
    python -m tools.openrank ladder-plan --finals F.json [--mirror]  the founding games of the selected rungs and the
                                   references (ordinary rungs), ordered by a joint fit of the existing results (without
                                   "results": by score, references at the bottom)
    python -m tools.openrank pool  --games G.json --board B --programs P.json   ladder version 1 from the founding
                                   games (P = the rungs as pool.Program dicts)
    python -m tools.openrank founding --order E1,E2,...    founding series of a cohort ordered strongest first
    python -m tools.openrank seed-ref --reveal R --cell C --size N --index J   committed seed reference of match J
    python -m tools.openrank params                        every number the protocol fixes

(Run from the repository root; from tools/ use python -m openrank. Match tables: tools/openrank/tablecli.py.)
Output: JSON on stdout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "openrank"

from . import audit, continual, episodic, history, pool, protocol, records  # noqa: E402


def _dump(x):
    print(json.dumps(x, indent=1, default=lambda o: o.__dict__ if hasattr(o, "__dict__") else str(o)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.openrank", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("next", "table", "audit", "pool", "rungs", "ladder-plan", "founding",
                                        "seed-ref", "params"))
    ap.add_argument("--finals")
    ap.add_argument("--mirror", action="store_true", help="the runner mirrors colours (LadderParams.mirror_colours)")
    ap.add_argument("--history")
    ap.add_argument("--summary", action="store_true", help="audit: one line of text")
    ap.add_argument("--verbose", action="store_true", help="audit: also every recomputed decision")
    ap.add_argument("--board")
    ap.add_argument("--sport")
    ap.add_argument("--entrant")
    ap.add_argument("--games")
    ap.add_argument("--programs")
    ap.add_argument("--references", default="L1,L2,L3,PP")
    ap.add_argument("--qual-reference", default="L1", help="the sport's weakest scripted level (qualification floor)")
    ap.add_argument("--order")
    ap.add_argument("--reveal")
    ap.add_argument("--cell")
    ap.add_argument("--size", type=int)
    ap.add_argument("--index", type=int)
    a = ap.parse_args(argv)

    if a.command == "params":
        _dump(protocol.DEFAULT.as_dict())
        return 0
    if a.command in ("rungs", "ladder-plan"):
        if not a.finals:
            ap.error("--finals is required")
        lp = protocol.LadderParams(mirror_colours=a.mirror, qual_reference=a.qual_reference)
        sel, chosen, score, existing = {}, [], {}, []
        for m in records.load_json(a.finals):
            progs = [pool.Program(x["id"], m["model"], x.get("source", ""), "final:1", a.board or "", "",
                                  x.get("seat", ""), bool(x.get("side_locked", False))) for x in m["programs"]]
            sc = {x["id"]: x.get("score") for x in m["programs"]}
            # qualification floor: "weakest_share" = a final's mean share against the sport's weakest scripted level
            br = {x["id"]: pool.qualification({"broken": x.get("broken")} if x.get("broken") else None,
                                              x.get("weakest_share"), lp) for x in m["programs"]}
            sel[m["model"]] = pool.select_rungs(m["model"], progs, sc, br, lp, a.board or "")
            chosen += [p for p in progs if p.id in sel[m["model"]]["rungs"]]
            score.update({k: v for k, v in sc.items() if v is not None})
            existing += [pool.Game(x["id"], o, float(sh)) for x in m["programs"] for o, sh in x.get("results", [])]
        if a.command == "rungs":
            _dump(sel)
        else:
            refs = [pool.reference_rung(r, a.board or "") for r in lp.references]
            if existing:
                lv = pool.initial_levels(existing)
            else:
                lv = {k: 10.0 + v for k, v in score.items()}
                lv.update({r: i / 10.0 for i, r in enumerate(lp.references)})
            _dump(pool.founding_plan(chosen + refs, lv, lp, a.board or ""))
        return 0
    if a.command == "founding":
        _dump({"series": continual.founding_plan([x for x in (a.order or "").split(",") if x])})
        return 0
    if a.command == "seed-ref":
        if None in (a.reveal, a.cell, a.size, a.index):
            ap.error("--reveal, --cell, --size and --index are required")
        _dump({"ref": protocol.seed_ref(a.reveal, a.cell, a.size, a.index), "commitment": protocol.commitment(a.reveal)})
        return 0
    if a.command in ("next", "table", "audit"):
        if not a.history:
            ap.error("--history is required")
        try:
            h = history.load(a.history)
        except OSError as e:
            ap.error(f"--history {a.history}: {e.strerror or e} (a board's published history; a sample: "
                     "tools/openrank/examples/history_episodic.json)")
        except ValueError as e:
            ap.error(f"--history {a.history}: {str(e).splitlines()[0][:200]}")
        if a.board and a.board != h.board:
            ap.error(f"the history is of the {h.board} board, not {a.board}")
        if a.sport and a.sport != h.sport:
            ap.error(f"the history is of sport {h.sport}, not {a.sport}")
        mod = continual if h.board == "continual" else episodic
        if a.command == "next":
            _dump(mod.next_for(h, a.entrant) if a.entrant else mod.next_board(h))
            return 0
        if a.command == "table":
            _dump({"board": h.board, "sport": h.sport, "rating_version": h.rating_version, "table": mod.table(h)})
            return 0
        res = audit.summary(h, verbose=a.verbose)
        if a.summary:
            print(res["summary"])
        else:
            _dump(res)
        return 1 if res["differences"] else 0
    # pool: ladder version 1 from the founding games
    if not (a.games and a.board and a.programs):
        ap.error("--games, --board and --programs are required")
    g = records.load_json(a.games)
    games = [pool.Game(x["a"], x["b"], float(x["score_a"]), x.get("seat_a", "A"), x.get("unit", "")) for x in g]
    progs = [pool.Program(**p) for p in records.load_json(a.programs)]
    refs = tuple(x for x in a.references.split(",") if x)
    _dump(pool.build_v1(a.board, progs, games, protocol.LadderParams(references=refs, mirror_colours=a.mirror)).as_dict())  # noqa: E501
    return 0


if __name__ == "__main__":
    sys.exit(main())
