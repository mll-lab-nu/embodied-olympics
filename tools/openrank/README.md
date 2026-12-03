# tools/openrank: the Open Ranking Protocol v1.5

The reference implementation of [docs/OPEN_RANKING_PROTOCOL.md](../../docs/OPEN_RANKING_PROTOCOL.md) (protocol id
`openrank-protocol/1.5`): how a new model joins a sport's Episodic and Continual boards and how its rank is decided.
Every decision is a pure function of a board's published history; numpy only, no simulator, no docker.

```bash
python3 -m tools.openrank params                                 # every number the protocol fixes (Appendix A)
python3 -m tools.openrank next  --board episodic --sport soccer_ssl --history H.json [--entrant E]
python3 -m tools.openrank table --history H.json                 # the board as published
python3 -m tools.openrank audit --history H.json                 # recompute every scheduled decision; exit 1 on a difference
python3 -m tools.openrank --help                                 # ladder, founding and seed-reference commands
python3 tools/openrank/tests/test_protocol.py                    # tests (or: python3 -m pytest tools/openrank/tests/)
python3 tools/openrank/tests/test_openrank.py
```

Run from the repository root. The modules and what each decides: `__init__.py`. Every key containing "seed" is
dropped from every input file while it is parsed, so a hidden seed value never reaches a decision or the output.
