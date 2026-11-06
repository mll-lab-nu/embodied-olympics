# low-15: the scripted levels against the reference on its own walker (2026-11-03 / 04)

In low-15 the Engineer seat lost the platform's FALCON (STANDARDS C4). The reference now walks on its own copy of FALCON, and the levels were recalibrated against it.

None of the files here go into the simulator: tools/sportlib leaves `screen/` out, and the facts digest excludes it.

## 1. First run: the camera reference, before the lever
- Run: G2 on the VM (AMD EPYC 9B45), tree bfc99cc46. 60 in-process coach matches: seeds 1-10, both first sides, `calib_inproc.py`.
- File: `calib_camera_seeds1-10.jsonl`. `winner` counts coin-toss wins.

| Level | Reference's wins | Points | Reference's point share |
|---|---|---|---|
| L1 | 20/20 | 272:52 | 0.847 [0.802, 0.897] |
| L2 | 9/20 (3 coin) | 266:276 | 0.490 [0.467, 0.516] |
| L3 | 10/20 (7 coin, 6 of them won) | 242:260 | 0.482 [0.462, 0.500] |

- Paired by seed and first side, the L2 share minus the L3 share is +0.009 [-0.021, +0.040]. L2 and L3 were level with each other.
- By the sport's rule a coin-toss game is level, not a win (`plugin.level_end`, `screen/hooks.py` summary). On that rule the reference's wins are 20 / 7 / 4.
- low-10's calibration had 20 / 11 / 10.

## 2. The lever and the recheck through stage 5's hook
- **The lever** (the coordinator's decision, 11-04): L2 throws L1's coarse aim on half its check balls (`coach.L2_COARSE_SHARE = 0.5`). The draw is made per robot and check ball from the match's seed.
- **The hook:** stage 5's own `[reference] match = "screen.reference:match"`.
  - It plays in process through core/local.py with truth perception.
  - The first check ball alternates with the seed.
  - `won` excludes coin-toss games.
- **Run:** G2 on the VM, tree a7348aa61. Seeds 1-20 per level, 60 matches, `calib_hook.py` / `calib_hook_summary.py`.
- **Files:** `calib_hook_truth_seeds1-20.jsonl`, `calib_hook_truth_summary.txt`.

| Level | Reference's wins | Level games | Points | Reference's point share |
|---|---|---|---|---|
| L1 | 20/20 | 0 | 276:66 | 0.816 [0.774, 0.853] |
| L2 | 20/20 | 0 | 284:156 | 0.652 [0.627, 0.678] |
| L3 | 5/20 | 4 | 238:268 | 0.468 [0.433, 0.503] |

- Paired point-share differences: L1 - L2 +0.164 [+0.125, +0.207]; L2 - L3 +0.183 [+0.138, +0.231].
- tools/check calibration_verdict: the lowest level is won by the majority, and wins do not rise (20, 20, 5).

## 3. Head-to-head of the levels
- **Set-up:** a level plays as seat A against the platform's level.
  - Seat A is the coach.robot_player robots under a coach that sends one act per call, every 5 steps.
  - Seat A's robots stand and walk on FALCON in the in-process study mode, since a level has no walker of its own.
  - Each pair plays both directions over seeds 1-10, which cancels the seat asymmetry. That is 20 games per pair.
- **Run:** the dev host, at most 2 games at once, under the heavy lock, nice 19. `h2h_inproc.py` / `h2h_summary.py`.
- **Files:** `h2h_seeds1-10.jsonl`, `h2h_summary.txt`.

| Pair | Stronger level won | Weaker level won | Level games | Stronger level's points | Stronger level's point share |
|---|---|---|---|---|---|
| L2 vs L1 | 16 | 0 | 4 | 130:64 | 0.671 [0.617, 0.729] |
| L3 vs L2 | 19 | 1 | 0 | 264:134 | 0.673 [0.636, 0.712] |

The order L1 < L2 < L3 holds.
