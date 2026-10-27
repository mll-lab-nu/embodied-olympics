#!/usr/bin/env python3
"""Model entries on ComposeBackend end to end without a model: the reference player as a seat adapter (OracleSeat)
through the seat driver, on real containers. Everything a model seat goes through except the model calls: the pinned
Harbor fork's adapter class in a seat driver, the install while the seat has its install-time egress, the egress cut
before the start, the harness as the task's agent user, the backend holding the seat (decided rule 3, both ways).

  normal  every seat installed (harness_install), cut off its install network before its harness started
          (egress_cut before harness_start), the isolation probe from every seat after the cut (no internet, the
          world reachable, no other seat), every container of every seat group on internal networks, seat_runtime
          recorded; the Run valid with no fault, no leftovers, the reservation released
  early   detach=1: the harness deploys the player and exits at once; the deployed program plays the match on: the
          harness exit is an event before the match end, no seat container stops before it, the Run is valid
  linger  linger_s=3600: the harness outlives the match; at match end + grace it is reclaimed (harness_reclaimed, no
          fault) and the Run ends about the grace period after the match, valid
  setup   an adapter class that does not exist: the harness install fails, the Run is aborted (seat_setup), judged
          void as a platform fault, and leaves no container, no network and no reservation

    HARBOR=<the pinned fork> python3 framework/backends/tests/e2e_compose_model.py --task TASK [--grace 20]
        [--runs DIR] [--only normal,early,linger]
TASK: a pooled task (the Runner reserves its whole cores in the pool ledger).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from framework.backends import make, model_seats as ms  # noqa: E402
from framework.run import canon, entries, fixture as fx, runner, tasks  # noqa: E402


def events(rd: Path) -> list:
    f = rd / "platform" / "events.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []


def one(ev: list, name: str, **kw) -> list:
    return [e for e in ev if e.get("ev") == name and all(e.get(k) == v for k, v in kw.items())]


def oracle_seat_entry(runs: Path, ref: str = ms.ORACLE_SEAT, name: str = "oracle-seat"):
    """The reference player as a seat adapter: the oracle Entry with OracleSeat (or `ref`) as its harness adapter."""
    rec = dict(entries.resolve("oracle").record)
    rec.pop("entry_digest")
    rec.update(entry_id=f"{name}@v1", entrant=name, display_name=name)
    rec["harness"] = dict(rec["harness"], adapter={"ref": ref, "digest": canon.file_digest(
        REPO / "players" / "harnesses" / "oracle_seat.py")})
    p = runs / "_entry_src" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))
    ev = entries.resolve(str(p))
    entries.keep(ev, runs / "_entries")
    return ev


def run_case(r, tv, ev, mode: dict) -> tuple[dict, Path]:
    f = fx.make(tv, {s: ev for s in tv.seats}, created_by="e2e_compose_model",
                rerun={"max_runs": 1, "on_faults": ["platform"]})
    r.options["seat_kwargs"] = {s: dict(mode) for s in tv.seats}
    out = [x for x in r.run(f) if x["state"] != "refused"]
    assert out, "never ran (refused every time)"
    rec = out[-1]
    return rec, r.runs_dir / f["fixture_id"] / f"run-{rec['attempt']}"


def common(rec: dict, rd: Path, tv) -> list:
    """What every case must show: a valid Run without faults, installs, cuts before the start, no leftovers."""
    v = canon.read_json(rd / "verdict.json") or {}
    assert rec["outcome"]["valid"], (rec["outcome"], v.get("faults"), rd)
    assert not v.get("faults"), (v.get("faults"), rd)
    ev = events(rd)
    for s in tv.seats:
        assert one(ev, "harness_install", seat=s), (s, "no harness_install", rd)
        start = one(ev, "harness_start", seat=s)
        assert start, (s, "no harness_start", rd)
        cuts = one(ev, "egress_cut", seat=s)
        assert cuts and all(c["t"] <= start[0]["t"] for c in cuts), (s, cuts, start, rd)
        assert one(ev, "seat_reclaimed", seat=s), (s, "never reclaimed", rd)
    clean = one(ev, "cleanup")
    assert clean and not clean[-1].get("leftovers") and clean[-1].get("reservation_released"), (clean, rd)
    rt = canon.read_json(rd / "platform" / "seat_runtime.json") or {}
    assert all(rt.get(s, {}).get("adapter") == ms.ORACLE_SEAT for s in tv.seats), (rt, rd)
    dv = canon.read_json(rd / "platform" / "delivered.json") or {}
    for s in tv.seats:
        assert str((dv.get("seats") or {}).get(s, {}).get("network", "")).startswith("isolated"), (dv, rd)
    return ev


def case_normal(r, tv, ev) -> str:
    r.options["probe_isolation"] = True
    try:
        rec, rd = run_case(r, tv, ev, {})
    finally:
        r.options.pop("probe_isolation", None)
    common(rec, rd, tv)
    iso = canon.read_json(rd / "platform" / "isolation.json") or {}
    assert iso and all(x.get("ok") for x in iso.values()), (iso, rd)
    return f"valid; installed, cut off before the start, isolated (no internet, world reachable)  {rd}"


def case_early(r, tv, ev) -> str:
    rec, rd = run_case(r, tv, ev, {"detach": "1"})
    evs = common(rec, rd, tv)
    end = (one(evs, "match_end") or [{}])[0].get("t")
    assert end, ("no match_end", rd)
    for s in tv.seats:
        exits = one(evs, "harness_exit", seat=s)
        assert exits and exits[0]["t"] < end, (s, exits, end, rd)          # the harness left before the match ended
        svc = tv.services[s]
        early = [e for e in evs if e.get("service") == svc and e.get("ev") in ("container_kill", "container_exit")
                 and e["t"] < end]
        assert not early, (s, early, rd)                                   # the seat stayed until the match end
        rc = one(evs, "seat_reclaimed", seat=s)
        assert rc and rc[0]["t"] >= end, (s, rc, end, rd)
        assert (rd / "seats" / s / "agent" / "deployed.txt").is_file(), (s, "no deployed.txt", rd)
    lead = min(e["t"] for s in tv.seats for e in one(evs, "harness_exit", seat=s))
    return f"valid; harnesses left {end - lead:.0f} s before the match end, seats kept until it  {rd}"


def case_linger(r, tv, ev, grace: float) -> str:
    rec, rd = run_case(r, tv, ev, {"linger_s": "3600"})
    evs = common(rec, rd, tv)
    end = (one(evs, "match_end") or [{}])[0].get("t")
    clean = (one(evs, "cleanup") or [{}])[-1].get("t")
    assert end and clean, (end, clean, rd)
    for s in tv.seats:
        rc = one(evs, "harness_reclaimed", seat=s)
        assert rc and rc[0]["t"] >= end and rc[0].get("during_match") is False, (s, rc, rd)
        assert not one(evs, "harness_exit", seat=s), (s, "a reclaimed harness has no exit of its own", rd)
    assert clean - end < grace + 300, (clean - end, grace, rd)            # not the linger's hour
    return (f"valid; reclaimed at match end + grace, cleaned up {clean - end:.0f} s after the match "
            f"(grace {grace:g} s)  {rd}")


def case_setup(r, tv, runs: Path) -> str:
    bad = oracle_seat_entry(runs, "players.harnesses.oracle_seat:NoSuchSeat", "no-such-seat")
    f = fx.make(tv, {s: bad for s in tv.seats}, created_by="e2e_compose_model",
                rerun={"max_runs": 1, "on_faults": ["platform"]})
    rec = [x for x in r.run(f) if x["state"] != "refused"][-1]
    rd = r.runs_dir / f["fixture_id"] / f"run-{rec['attempt']}"
    ab = canon.read_json(rd / "platform" / "abort.json") or {}
    v = canon.read_json(rd / "verdict.json") or {}
    assert rec["state"] == "judged" and not rec["outcome"]["valid"], (rec["state"], rec["outcome"], rd)
    assert ab.get("reason") == "seat_setup" and "harness install failed" in str(ab.get("detail")), (ab, rd)
    assert any(x["class"] == "platform" for x in v.get("faults") or []), (v.get("faults"), rd)
    clean = one(events(rd), "cleanup")
    assert clean and not clean[-1].get("leftovers") and clean[-1].get("reservation_released"), (clean, rd)
    st = canon.read_json(rd / "platform" / "seats" / tv.seats[0] / "setup.json") or {}
    assert st.get("ok") is False and (st.get("error") or {}).get("type") == "AttributeError", (st, rd)
    return f"void (platform, seat_setup) as it should; nothing left  {rd}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--grace", type=float, default=20)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--only", default="normal,early,linger")
    a = ap.parse_args(argv)
    runner.stop_on_signals()                   # SIGTERM / SIGINT: the Run in flight is cleaned up and sealed
    runs = Path(a.runs).resolve() if a.runs else runner.runs_root()
    tv = tasks.resolve(a.task)
    ev = oracle_seat_entry(runs)
    r = runner.Runner(make("compose"), runs_dir=runs, options={"grace_s": a.grace})
    bad = 0
    for name in [x for x in a.only.split(",") if x]:
        try:
            msg = {"normal": lambda: case_normal(r, tv, ev), "early": lambda: case_early(r, tv, ev),
                   "linger": lambda: case_linger(r, tv, ev, a.grace),
                   "setup": lambda: case_setup(r, tv, runs)}[name]()
            print(f"ok   {name:7} {msg}", flush=True)
        except AssertionError as e:
            bad += 1
            print(f"FAIL {name:7} {e}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
