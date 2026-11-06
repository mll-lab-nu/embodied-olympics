# The practice player's strength (low-16, 2026-11-04; agent BP)

The evidence behind `sport.toml [devworld.practice_player] strength`. None of these files go into the simulator: tools/sportlib leaves `screen/` out, and the facts digest excludes it.

- **Runner:** `screen/pp_strength.py`, in process through core/local.py. The practice player is `practice_player/team.py` PracticeTeam in mode truth, its robots on FALCON as in its practice world.
- **Opponents:**
  - L1-L3: the official scripted team, format match. The practice player is seat A in the study mode and gets the true ball as its practice world gives it.
  - ref: the camera reference coach. The game uses the practice world's own configuration (`devworld.config(duel, seat B, practice_player)`), with the reference plain on its own walker.
- **Rules:** the first check ball alternates with the seed (odd: the practice player's team). A coin-toss game counts as level.
- **Summary:** `screen/pp_strength_summary.py`, point share with a 95 % bootstrap interval over the games.

| File | What |
|---|---|
| `strength_host.jsonl` | the dev host under the basketball heavy lock: L3 seeds 1-10, ref seeds 1-6 (ref 4-6 under a host load of 30-43: wall 23-31 min) |
| `strength_vm.jsonl` | G3's 48-vCPU CPU VM, batch b1: L1 1-10, L2 1-10, ref 7-10. Its reference games' wall_s include a 38.7 min freeze for BN's x1 series; the games are step-synchronous, so the results are unaffected |
| `summary.txt` | the summary of both |
