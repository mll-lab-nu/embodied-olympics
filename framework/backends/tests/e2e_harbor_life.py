#!/usr/bin/env python3
"""The seat lifecycle on a real backend, both ways (decided rule 3: the seat lives until match end + grace whatever
its harness does): two matches of the reference player (OracleSeat on HarborBackend), real containers.

  early   the harness deploys the player and exits at once (seat kwarg detach=1): the deployed program plays the
          match on. The harness exit must be an event before the match end, the seat container must stay up until
          the match is over (no kill or exit of it before match_end), and the Run must be valid.
  linger  the harness outlives the player and the match (linger_s=3600): the seat must be reclaimed at match end +
          grace (event harness_reclaimed, neither the agent's fault nor the platform's), the Run must end long before
          the linger would, and be valid.

    HARBOR=<the pinned fork> python3 framework/backends/tests/e2e_harbor_life.py --task TASK [--grace 20] [--runs DIR]
        [--only early,linger] [--backend harbor]
TASK: a pooled task (its seats pinned through the pool ledger), e.g. a single-seat turn-based one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import make  # noqa: E402
from framework.run import canon, entries, fixture as fx, runner, tasks  # noqa: E402


def events(rd: Path) -> list:
    f = rd / "platform" / "events.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []


def one(ev: list, name: str, **kw) -> list:
    return [e for e in ev if e.get("ev") == name and all(e.get(k) == v for k, v in kw.items())]


def run_case(r, tv, mode: dict) -> tuple[dict, Path]:
    f = fx.make(tv, {s: entries.resolve("oracle") for s in tv.seats}, created_by="e2e_harbor_life",
                rerun={"max_runs": 1, "on_faults": ["platform"]})
    r.options["seat_kwargs"] = {s: dict(mode) for s in tv.seats}
    out = [x for x in r.run(f) if x["state"] != "refused"]
    assert out, "never ran"
    rec = out[-1]
    return rec, r.runs_dir / f["fixture_id"] / f"run-{rec['attempt']}"


def case_early(r, tv) -> str:
    rec, rd = run_case(r, tv, {"detach": "1"})
    ev = events(rd)
    end = (one(ev, "match_end") or [{}])[0].get("t")
    assert rec["outcome"]["valid"], (rec["outcome"], rd)
    assert end, ("no match_end", rd)
    for s in tv.seats:
        exits = one(ev, "harness_exit", seat=s)
        assert exits and exits[0]["t"] < end, (s, exits, end)              # the harness left before the match ended
        svc = tv.services[s]
        early = [e for e in ev if e.get("service") == svc and e.get("ev") in ("container_kill", "container_exit")
                 and e["t"] < end]
        assert not early, (s, early)                                       # the seat stayed until the match end
        rel = one(ev, "seat_released", seat=s)
        assert rel and rel[0]["t"] >= end, (s, rel, end)
    lead = min(e["t"] for s in tv.seats for e in one(ev, "harness_exit", seat=s))
    return f"valid; harnesses left {end - lead:.0f} s before the match end, seats kept until it  {rd}"


def case_linger(r, tv, grace: float) -> str:
    rec, rd = run_case(r, tv, {"linger_s": "3600"})
    ev = events(rd)
    end = (one(ev, "match_end") or [{}])[0].get("t")
    stop = (one(ev, "backend_exit") or [{}])[0].get("t")
    assert rec["outcome"]["valid"], (rec["outcome"], rd)
    assert end and stop, (end, stop, rd)
    for s in tv.seats:
        rc = one(ev, "harness_reclaimed", seat=s)
        assert rc, (s, "no harness_reclaimed", rd)                         # recorded as an event
    assert stop - end < grace + 300, (stop - end, grace)                   # not the linger's hour
    v = canon.read_json(rd / "verdict.json") or {}
    assert not v.get("faults"), v.get("faults")                            # neither the agent's fault nor the platform's
    return f"valid; reclaimed {stop - end:.0f} s after the match end (grace {grace:g} s)  {rd}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--backend", default="harbor")
    ap.add_argument("--grace", type=float, default=20)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--only", default="early,linger")
    a = ap.parse_args(argv)
    runner.stop_on_signals()                   # SIGTERM / SIGINT: the Run in flight is cleaned up and sealed
    runs = Path(a.runs).resolve() if a.runs else runner.runs_root()
    tv = tasks.resolve(a.task)
    r = runner.Runner(make(a.backend), runs_dir=runs, options={"grace_s": a.grace})
    bad = 0
    for name in [x for x in a.only.split(",") if x]:
        try:
            msg = case_early(r, tv) if name == "early" else case_linger(r, tv, a.grace)
            print(f"ok   {name:7} {msg}", flush=True)
        except AssertionError as e:
            bad += 1
            print(f"FAIL {name:7} {e}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
