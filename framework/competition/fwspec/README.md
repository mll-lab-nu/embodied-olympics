# fwspec snapshot

A copy of the framework spec draft (review repository `handoff/fwspec/`, the 10-20 13:17 version): the 17 record
schemas (JSON Schema draft-07 written in YAML), the draft's own checker `check_examples.py`, and the draft's example
records (`examples/`).

The Competition package uses it for two things: `records.Validator` checks competition, ledger, season and fixture
records against the schemas, and `checker.run` runs `check_examples.py` over exported records (with full 64-hex
digests). `$EO_FWSPEC_DIR` points both at another copy. The tests also use the examples as known answers (the round
robin's 18 fixtures, the standings, the persistent lines).

The spec is still a draft: when it gets its own place in the repository, this copy goes.
