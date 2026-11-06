# low-18: the scripted levels recalibrated (2026-11-06)

In low-18 the levels' robots play off the ball (`coach.LEVEL_STYLE`, agent VB): L1's and L2's mates walk to the
spacing spots, every level's robots 2 and 3 slide to the ball's side on defence, L3's presser raises its arms and
presses at 1.075 m, backing off to 1.2 m for the rest of a check ball after a foul on L3's team. The attack and the
reference are unchanged. These runs recalibrate the ladder against the reference.

None of the files here go into the simulator: tools/sportlib leaves `screen/` out, and the facts digest excludes it.

## The runs
- Machine: a 48-vCPU CPU VM (AMD EPYC 9B45, c4d-highcpu-48), the low-18 play code (the sport's code and data as in
  this revision), in the sport's image, in process (core/local.py, no wall clock).
- **Stage 5** (`tools/check` stage 5's hook `screen.reference:match`, in pieces of 4 seeds as `tools/check basketball3x3
  --stages 5` runs them): truth perception, seeds 1-20 at L1, L2 and L3; camera perception, seeds 1-5 at L1. The first
  check ball alternates with the seed; a coin-toss game or a draw is no win. Files: `stage5_truth_seeds1-20.jsonl`,
  `stage5_camera_L1_seeds1-5.jsonl`, `stage5_verdict.txt` (calibration_verdict, camera_verdict).
- **The same truth matches with a recorder** (agent VB's match recorder: the hook's match, plus the world's events and
  each robot's motion read after every world step; nothing written into the match): the 60 matches gave the same
  scores as stage 5's, match by match. Per match: `events_seeds1-20.jsonl`; the table: `events_table.md`.
  A held ball of the reference counts as knocked loose when it slips with one of the level's robots within 1.0 m.
- **The levels' head-to-head** (`../low15_calibration/h2h_inproc.py`, as in low-15): a level's players as seat A
  against the platform's level, both directions over seeds 1-10 (20 games a pair). Files: `h2h_seeds1-10.jsonl`,
  `h2h_summary.txt`.
- **The practice player's strength** (`../pp_strength.py`): `../pp_strength_1106/`.

## Stage 5 and the same matches' events (seeds 1-20 a level; low-17's stage 5 in brackets)

| | L1 | L2 | L3 |
|---|---|---|---|
| the reference's wins (level games) | 20/20 (20/20) | 19/20 (20/20) | 0/20, 0 level (5/20, 4 level) |
| the reference's point share | 0.815 (0.816) | 0.634 (0.652) | 0.365 (0.468) |
| the reference's made per check ball | 137/160 = 0.86 | 137/160 = 0.86 | 76/160 = 0.475 |
| the level's made per check ball | 31/160 = 0.19 | 79/160 = 0.49 | 132/160 = 0.82 |
| blocks / steals / the reference's held balls knocked loose, by the level | 2 / 0 / 0 | 3 / 0 / 0 | 37 / 0 / 19 |
| those per reference check ball | 0.01 | 0.02 | 0.35 |
| fouls by the level (per reference check ball; most in one check ball) | 0 | 0 | 19 (0.12; 1) |
| fouls by the reference | 0 | 0 | 1 |

- `tools/check` stage 5 verdicts (`stage5_verdict.txt`): calibration PASS (the lowest level won by the majority, the
  wins do not rise: 20, 19, 0); camera PASS (the camera reference against L1, seeds 1-5: 5/5, point share 0.88).
- L3's press at 1.075 m: agent VB's screen (seeds 1-6) gave the reference 0.54 made per check ball and a 0.400 point
  share; over seeds 1-20 0.475 and 0.365. At 1.2 m with the arms up (VB, seeds 1-6): 0.69 and 0.429.

## The levels' head-to-head (seeds 1-10, both directions, 20 games a pair; low-15's in brackets)

| Pair | Stronger level won | Weaker level won | Level games | Stronger level's points | Stronger level's point share |
|---|---|---|---|---|---|
| L2 vs L1 | 17 (16) | 1 (0) | 2 (4) | 134:50 | 0.755 [0.668, 0.837] (0.671) |
| L3 vs L2 | 19 (19) | 0 (1) | 1 (0) | 250:78 | 0.768 [0.709, 0.826] (0.673) |

The order L1 < L2 < L3 holds.
