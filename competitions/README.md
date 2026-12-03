# competitions/

A Competition fills the slots a Task declares with Entries, makes Fixtures, hands them to
the Runner and turns the Verdicts into one ranking that can be read on its own. A Season (`eo-season/1`) only groups
Competitions; it has no total across sports. The code is `framework/competition/`; this directory holds the
definitions and, by default, their state.

```
competitions/<competition_id>.yaml        the definition (eo-competition/1), frozen before the first plan
competitions/<competition_id>/            its state (`eo comp plan` creates it; $EO_COMPETITIONS_DIR moves it)
    competition.json                      the frozen definition (a changed definition is refused once planned)
    catalog.json                          the Task release and Entry records it was planned with
    fixtures/<fixture_id>.json            sealed Fixtures (eo-fixture/1)
    ledger.events.jsonl                   the append-only ledger
    ledger.json                           the ledger as eo-competition-ledger/1, with the standings
    standings.json                        every table: per Task equivalence class, intervals, ratings
```

The usual cycle:

```
eo comp check  competitions/<id>.yaml                 # schema, rules, strategy; nothing written
eo comp plan   competitions/<id>.yaml                 # codes drawn, fixtures planned, playable ones sealed
eo comp run    <id> [--backend compose|harbor]        # the Runner plays them (reruns are the Runner's)
eo comp status <id>                                   # planned / ready / running / resolved / no_result, lines
eo comp aggregate <id>                                # standings
eo comp close  <id>                                   # codes may now be revealed (aliasing.reveal)
```

One `eo comp run` plays a competition at a time: it holds `competitions/<id>/.lock`, and a second one is refused
with the holder's pid and host (a driver that ended, however it ended, leaves no lock). `eo comp status` says whether
a driver is running; a fixture shown `running` without one was left by a stopped driver, and the next `eo comp run`
resumes it.

`eo comp advance <id> --runs DIR` records results a Runner wrote elsewhere and makes the fixtures that became
playable (persistent lines, ladder levels). `eo comp admit <id> --entry FILE` adds an entrant to an open board.
`eo comp dryrun OUT --check` plays six demo competitions with stand-in reference players and checks every record
with the spec's checker. Without the `eo` launcher: `python3 -m framework.competition ...`.

Every definition has a layered taxonomy (framework/competition/taxonomy.py, 11-04): context (open_arena |
olympics_championship), continuity (fresh | persistent), format (solo | duel | team_duel with control coach |
distributed | race), structure (repeated_attempts, round_robin, round_robin+knockout, time_trial+heats_final,
mass_start, ladder) and ranking (mean_score, points_table, mean_round, best_round, last_round, pairwise_bradley_terry, ...; with
attempts {n, no_result}). A definition may declare it in a `taxonomy` block in place of schedule.strategy,
aggregate.rule and continuity.mode; the versioned ids stay valid and mean the same. `eo comp taxonomy DEF` prints it
(`--new-style`: the definition rewritten with the block); `eo comp status` and the standings carry it as `taxonomy`.

An official competition binds hidden seeds by reference only (`hidden-pool/<cell>/<index>`); no seed value or salt is
ever written here. A competition with `official: false` makes ad-hoc fixtures on the Task's public dev seeds.

## Seasons

A season groups competitions frozen at one set of versions (protocol, core, each sport's revision, each Entry's
configuration); results are ranked only against results of the same versions. Before a season opens, fix its seed plan,
formats, time limits and versions. This directory
replaces the former `seasons/` (its TOML season format was a proposal that `eo-season/1` and `eo-competition/1`
superseded).
