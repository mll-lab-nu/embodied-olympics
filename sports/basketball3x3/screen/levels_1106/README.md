# low-20: the level ladder and the practice player's strength (2026-11-06)

The owner's level rule of 11-06: three official levels L1 < L2 < L3, no warm-up level, L3 never the practice player's
program, the practice player our strongest program. The levels are low-18's, unchanged; the practice player now plays
level 3's players without the platform side's handicaps (`practice_player/team.py`: the true ball, no reaction delay,
asked every world step where the levels decide every 5). These runs re-measure the ladder on fresh seeds and the
practice player against every level.

None of the files here go into the simulator: tools/sportlib leaves `screen/` out, and the facts digest excludes it.

## The runs
- Machine: cluster CPU nodes (AMD EPYC 7763), the sport's image (eai-olympiad e863659cf719) under apptainer, one game a
  core, in process (core/local.py, no wall clock), portable float mode (no AVX-512 paths; never compared game by game
  with runs on other hosts). Code: low-20's practice player on low-18's referee, before D25 (this revision's .py and data; measured on 53e069f09, which
  differs from the release commit in texts and the revision marker only).
- Seeds 301-320, never used before for tuning (low-18's tuning and records used 1-20). The first check ball alternates
  with the seed (odd: team A); head to head, each pair plays both seats over seeds 301-310 (20 games a pair).
- A coin-toss game or a draw is level (no win). Wilson 95 % intervals on wins; a by-game bootstrap (4000 resamples) on
  point shares.
- Scripts: `../low15_calibration/h2h_inproc.py --one` (head to head: a level's players as seat A, one act a call every
  5 steps, its robots on FALCON, against the platform's level), `../low15_calibration/calib_hook.py --one` (stage 5's
  hook, the truth reference coach), `../pp_strength.py --one` (the practice player, mode truth, on team A; `truth@5`
  replays low-18's cadence; `ref`: the camera reference coach in the practice world's configuration). Every game's
  line: `results.jsonl` (with its file name); the table: `python3 ladder_table.py results.jsonl levels_1106.json`
  (`summary.txt`).

## The table

| Pair | Games | Won / lost / level | Win rate [95 %] | Points | Point share [95 %] |
|---|---|---|---|---|---|
| L2 vs L1 (head to head) | 20 | 18 / 2 / 0 | 0.90 [0.70, 0.97] | 146:68 | 0.699 [0.615, 0.778] |
| L3 vs L2 (head to head) | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 252:100 | 0.725 [0.681, 0.770] |
| L3 vs L1 (head to head) | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 252:28 | 0.906 [0.866, 0.945] |
| reference (truth) vs L1 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 274:36 | 0.891 [0.849, 0.930] |
| reference (truth) vs L2 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 278:154 | 0.651 [0.613, 0.691] |
| reference (truth) vs L3 | 20 | 0 / 16 / 4 | 0.00 [0.00, 0.16] | 174:266 | 0.389 [0.353, 0.425] |
| practice player vs L1 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 282:26 | 0.922 [0.887, 0.956] |
| practice player vs L2 | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 282:64 | 0.830 [0.779, 0.880] |
| practice player vs L3 | 20 | 19 / 0 / 1 | 0.95 [0.76, 0.99] | 184:70 | 0.735 [0.688, 0.785] |
| practice player vs the camera reference coach | 20 | 20 / 0 / 0 | 1.00 [0.84, 1.00] | 274:92 | 0.764 [0.708, 0.821] |
| low-18's practice player (every 5 steps) vs L3 | 20 | 13 / 2 / 5 | 0.65 [0.43, 0.82] | 154:110 | 0.579 [0.519, 0.636] |

- The order L1 < L2 < L3 holds head to head (both lower bounds above 0.5) and the reference's point share falls with
  the level (0.891, 0.651, 0.389; wins 20, 20, 0).
- The practice player beats every level and the reference; against L3 its point share is 0.735 where low-18's (L3's
  own cadence) was 0.579 on the same seeds: paired difference +0.156 [+0.082, +0.230]. Field goals against L3: 92/155
  against L3's 35/163 (low-18's cadence: 77/148 against 55/160).
- Its cost: about 8 000 calls a game (1 800 at every 5 steps); a call's time median 0.2 ms, p99 10 ms, max 0.21 s (a
  walk-in plan) against the levels; against the camera reference (the practice world's configuration) median 4.4 ms.
