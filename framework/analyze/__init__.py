"""Post-match analysis of a sealed Run (`eo analyze`): what the Run's own records say about how the entrants played.

It reads only what the Run directory already holds (run.json, verdict.json, fixture.json, task/taskspec.json,
world/episode.jsonl, world/final.json, world/think_calls_<seat>.jsonl, world/think_usage_<seat>.json and the JSON
lines of seats/<seat>/agent/) and writes analysis.json + analysis.md next to the Run:

  1. score over time, runs of units, lead changes, comebacks
  2. program versions: every deploy, its phase (prep / match / review) and the score while it was live
  3. the preparation phase: its length, model calls and tokens, time to the first deploy
  4. reviews: due / written / refused / missing / template, the source, and whether a PLAN was followed by a change
  5. lost units by the World's own `how` strings, grouped (heuristic keyword classes)
  6. platform and integrity: faults, earlier void attempts, readings against the TaskSpec's tolerances, model service
  7. 3-5 plain-language findings ranked by salience

The code names no sport and no harness: sport-specific labels come only from the World's records (the `how` and
`ev` strings), harness usage only from generic JSON keys (an `assistant` message's usage, a rate-limit event).
Credential files are never opened (load.SECRET_NAME). Everything marked heuristic is labelled so in the output.
"""

SCHEMA = "eo-analysis/1"
VERSION = "0.1.0"
