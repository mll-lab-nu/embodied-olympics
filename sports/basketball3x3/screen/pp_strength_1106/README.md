# The practice player's strength, low-18 (2026-11-06)

The practice player is official level 3's program (`practice_player/`, re-vendored by `screen/pp_vendor.py`), so the
levels' low-18 play (off-ball play, the ball-side slide, L3's arms-up press at 1.075 m backing off to 1.2 m after a
foul) is its play too. `screen/pp_strength.py` on a 48-vCPU CPU VM (AMD EPYC 9B45), the low-18 play code, in process, mode
truth, its robots on FALCON as in its practice world, the first check ball alternating with the seed, a coin-toss game
counted as level; seeds 1-10 against each opponent. Raw lines: `strength_vm.jsonl`; `screen/pp_strength_summary.py`:
`summary.txt`. low-16's numbers (`../pp_strength_1104/`) in brackets.

| Opponent | Won / lost / level | Points | Point share [95 %] | Field goals (practice player / opponent) |
|---|---|---|---|---|
| official L3 (the same program) | 5 / 2 / 3 (3 / 5 / 2) | 88:70 | 0.554 [0.470, 0.637] (0.489) | 44/79 / 35/80 |
| the camera reference coach (the practice world's configuration) | 10 / 0 / 0 (7 / 2 / 1) | 146:60 | 0.722 [0.646, 0.811] (0.575) | 73/82 / 30/79 |
| official L2 | 10 / 0 / 0 (10 / 0 / 0) | 140:28 | 0.841 [0.796, 0.889] (0.692) | 70/80 / 14/80 |
| official L1 | 10 / 0 / 0 (10 / 0 / 0) | 134:12 | 0.924 [0.866, 0.976] (0.847) | 67/82 / 6/80 |

The practice player is level with official L3, its own program (its interval holds 0.5), and above the reference
and every lower level (C3-strong).
