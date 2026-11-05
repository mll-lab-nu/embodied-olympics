"""The Competition layer (fw_pattern_1020.md §3.0 ③, §3.3, §3.7; fwspec competition / competition-ledger / season /
fixture schemas): the optional layer above Run(Fixture). One Competition produces one independently interpretable
ranking; a Season only groups Competitions (no total across sports). A Competition fills the slots a Task declares
with Entries, makes Fixtures (stable anonymous codes per competition, hidden seeds by reference), hands them to the
Runner (reruns are the Runner's, per Fixture), keeps an append-only ledger, carries persistent lines from valid Runs
only, and aggregates Verdicts into standings per Task.

    model       the definition, Task and Entry views, catalogs
    policies    every open rule as an explicit policy with the draft's default
    seeds       seeds by reference (hidden) or public dev seeds (unofficial)
    schedule    strategies: round_robin@1, round_robin_serial@1, round_robin_knockout_serial@1, grand_prix@1,
                open_board@1, open_board_serial@1, ladder@1, heats_final@1
    fixtures    sealed eo-fixture/1 records
    ledger      the append-only event log and its eo-competition-ledger/1 record
    persistent  lines, carry-in, commits, controls
    aggregate   results from Verdicts, pairwise matrix, Wilson intervals, Bradley-Terry, points, ladders
    runner_port what the Competition needs from the Runner, and the adapter to framework/run
    driver      plan / run / advance / aggregate / export over one state directory
    validate    checks of a definition; checker: the spec's own checker over exported records
    dryrun      stand-in reference players and a simulated Runner (no model, no simulator)
    cli         `eo comp ...`
Standard library only; YAML input and the schema check use PyYAML and jsonschema when installed.
"""
VERSION = "0.1.0"
