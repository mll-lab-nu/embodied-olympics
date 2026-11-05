# fwspec snapshot

A copy of the framework spec v1 draft: the 17 record schemas (JSON Schema draft-07 written in YAML), the draft's own
checker `check_examples.py`, and the draft's example records (`examples/`).

The Competition package uses it for two things: `records.Validator` checks competition, ledger, season and fixture
records against the schemas, and `checker.run` runs `check_examples.py` over exported records (with full 64-hex
digests). `$EO_FWSPEC_DIR` points both at another copy. The tests also use the examples as known answers (the round
robin's 18 fixtures, the standings, the persistent lines).

The spec is still a draft: when it gets its own place in the repository, this copy goes.

Local changes relative to the original draft:

- `world_lag_p99_s` is an optional key next to `world_lag_max_s` in the TaskSpec's integrity tolerance, the world
  report's integrity and the Run's delivered timing. The Judge judges world lag by its p99 and keeps the maximum as a
  spike bound.
- Turn-based tolerance: each timing item of the TaskSpec's integrity tolerance (world lag p99 and spike, late-step p99,
  render and plan miss fractions and floors) takes a number or `"n/a"`. A turn-based Task (protocol turn: the world
  waits for each act) writes `"n/a"` for all of them and keeps only `model_access_lost` (the default max(300 s, 5 % of
  the session), the preparation give-back aside); the Judge and the Runner's monitor apply no timing threshold to it
  (framework/judge/checks.py timing_not_applicable), and its lock declares integrity.tolerance by that rule instead of
  a full-load row.
- Persistent mode: the Entry's `persistence` takes an optional `snapshot_skip` (what the harness reinstalls every
  match: its program, runtime and package caches, left out of every snapshot and reported apart as `reinstallable`),
  and the seat protocol's `continuity.carried` takes `harness_state` (the harness's own session history and memory, in
  state directories the Entry's adapter declares in `snapshot_include`).
- The TaskSpec's `integrity.tolerance.model_access_lost` takes an optional `prep_giveback_max_s`: the model access a
  seat lost in the preparation is given back to it, at most this long (its own preparation deadline moves later by
  it; the given-back time does not count toward the model access rule).
