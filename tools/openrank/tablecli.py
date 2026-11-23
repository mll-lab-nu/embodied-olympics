#!/usr/bin/env python3
"""Open ranking from the command line (reads a match table; hidden seeds are dropped while it is parsed).

    python3 tools/openrank/tablecli.py fit TABLE --board B [--bootstrap SEED [--reps N]]
    python3 tools/openrank/tablecli.py next TABLE --board B --entrant E [config options]
    python3 tools/openrank/tablecli.py replay TABLE --board B --entrant E [config options]

TABLE: JSON list of {board, a, b, score_a | winner, seat_a?, order?, id?}, {"matches": [...]}, or JSON Lines.
Config options: --procedure design|nearest|sprt --block N --max-per-pair N --no-extend --cap N --min-matches N
  --max-halfwidth ELO --rel-width R --max-rank-span N --p-sep P --sprt-elo D --sprt-alpha A --sprt-beta B --retired X,Y
  --pool X,Y (default: everyone else on the board, minus --retired).
Output: JSON on stdout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openrank import rating, records, schedule, simulate, status  # noqa: E402


def _cfg(a) -> schedule.Config:
    rule = status.StabilityRule(min_matches=a.min_matches, max_halfwidth_elo=a.max_halfwidth,
                                rel_width=a.rel_width, max_rank_span=a.max_rank_span, p_sep=a.p_sep, cap=a.cap)
    return schedule.Config(procedure=a.procedure, block=a.block, max_per_pair=a.max_per_pair, extend=not a.no_extend,
                           rule=rule, sprt_elo=a.sprt_elo, sprt_alpha=a.sprt_alpha, sprt_beta=a.sprt_beta)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("fit", "next", "replay"))
    ap.add_argument("table")
    ap.add_argument("--board", required=True)
    ap.add_argument("--entrant")
    ap.add_argument("--bootstrap", type=int, metavar="SEED")
    ap.add_argument("--reps", type=int, default=1000)
    d = schedule.Config()
    r = d.rule
    ap.add_argument("--procedure", default=d.procedure, choices=schedule.PROCEDURES)
    ap.add_argument("--block", type=int, default=d.block)
    ap.add_argument("--max-per-pair", type=int)
    ap.add_argument("--no-extend", action="store_true")
    ap.add_argument("--cap", type=int, default=r.cap)
    ap.add_argument("--min-matches", type=int, default=r.min_matches)
    ap.add_argument("--max-halfwidth", type=float, default=r.max_halfwidth_elo)
    ap.add_argument("--rel-width", type=float, default=r.rel_width)
    ap.add_argument("--max-rank-span", type=int, default=r.max_rank_span)
    ap.add_argument("--p-sep", type=float, default=r.p_sep)
    ap.add_argument("--sprt-elo", type=float, default=d.sprt_elo)
    ap.add_argument("--sprt-alpha", type=float, default=d.sprt_alpha)
    ap.add_argument("--sprt-beta", type=float, default=d.sprt_beta)
    ap.add_argument("--retired", default="")
    ap.add_argument("--pool", default="")
    a = ap.parse_args(argv)

    ms = records.on_board(records.load_matches(a.table), a.board)
    retired = frozenset(x for x in a.retired.split(",") if x)
    if a.command == "fit":
        f = rating.fit(ms)
        if a.bootstrap is not None:
            rating.bootstrap(ms, a.bootstrap, a.reps, base=f)
        out = {"board": a.board, "matches": len(ms),
               "table": f.table("bootstrap" if a.bootstrap is not None else "analytic", a.p_sep)}
        print(json.dumps(out, indent=1))
        return 0
    if not a.entrant:
        ap.error("--entrant is required for next and replay")
    cfg = _cfg(a)
    others = sorted({e for m in ms for e in (m.a, m.b)} - {a.entrant} - retired)
    pool = [x for x in a.pool.split(",") if x] or others
    if a.command == "next":
        dec = schedule.next_match(ms, a.entrant, pool, cfg)
        f = rating.fit(ms, entrants=pool + [a.entrant])
        st = status.status(f, a.entrant, cfg.rule, exhausted=dec.reason.startswith("exhausted"),
                           placed=dec.reason.startswith("placed"))
        print(json.dumps({"board": a.board, "entrant": a.entrant, "next": dec.__dict__, "status": st}, indent=1))
        return 0
    res = simulate.replay_as_new(ms, a.entrant, cfg, retired=retired, pool=[p for p in pool])
    print(json.dumps({"board": a.board, "entrant": a.entrant, "used": res["used"], "stop": res["stop"],
                      "trace": res["trace"], "status": res["status"],
                      "table": res["fit"].table()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
