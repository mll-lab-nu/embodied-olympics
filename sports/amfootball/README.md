# amfootball: American football 8 v 8 (tackle, NFL rules, Booster T1)

Tackle American football under the NFL rules, played 8 a side (the 8-player tackle football US high schools play under
the NFHS rules) on the NFL field scaled 1/3, with sixteen simulated full Booster T1 humanoids. Design, measurements and
decisions D1-D7: review doc `amfootball` (11-05). The release row is the **Engineer duel** (nothing given, half an RTX
PRO 6000 per seat, 2 h of preparation, x1, cameras only), with its persistent version; the coach match against the
scripted levels L1-L3 serves calibration and the growth re-test. The Athlete track is not released.

## The game

| | NFL | here (1 yard = 0.3048 m) |
|---|---|---|
| players | 11 a side | 8 a side (AF-D1; at least 5 on the line at the snap), a parameter of the world |
| field | 100 yd + two 10 yd end zones, 53 1/3 yd wide | 30.5 m + two 3.05 m end zones, 16.3 m wide, 1 m of turf beyond (AF-D2) |
| downs | 4 to gain 10 yd | the same (10 yd = 3.05 m) |
| scoring | TD 6, try 1 (kick) / 2 (play from the 2), FG 3, safety 2 | the same; kicks are declared and the referee executes them (AF-D3) |
| kicks | kicked | kickoff: the receiver at its own 25; punt: 40 yd net, never inside the receiver's 20; field goal: good from the opponents' 25 or closer; 1-point try: good |
| dead ball | runner down by contact, forward progress (officials' judgement) | any part but hands and feet on the turf, or < 0.15 m of progress in 1 s while in contact with an opponent (AF-D4) |
| fumbles | live | live: an upright robot's closed arm picks it up and may advance; a downed robot covering it recovers it there |
| fouls | the rulebook | only measurable ones (AF-D5): offside / encroachment, false start, formation, delay of game, illegal forward pass, pass interference, head contact, late hits, roughing the passer; no holding |
| time | 4 x 15 min, 40 s play clock | 2 x 10 min, 25 s play clock, no timeouts (AF-D6); overtime NCAA style (AF-D7) |
| safety | | a robot down 20 s sits out a down; after a dead ball the referee separates robots still piled up |

All deviations, each with its reason, are in `sport.toml [[deviations]]` (AF-D1 on).

## Files

| file | what |
|---|---|
| `afconst.py` | the rule and field constants (no imports) |
| `af_scene.py` | the MuJoCo scene: the 1/3 NFL field, the football, 2 x 8 T1s, the hand welds |
| `af_world.py`, `af_referee.py`, `af_contact.py` | the world (robots, skill layer, physics tick), the referee (downs, dead balls, kicks, fumbles, fouls, clocks, overtime, separating piles) and the per-step contact digest |
| `plugin.py` | the sport interface (`FootballMatch`, the two action layers, observation, cameras, /spec, the practice hooks) |
| `af_playbook.py`, `af_coach.py` | the scripted levels L1-L3 and the platform seat's program |
| `builtin_players.py` | the reference players |
| `skills.py`, `skill_walk.py`, `af_skills.py`, `rl/skills/booster_t1_23dof/` | the platform's skills (walking, get-up, tackle, block, protect): the scripted levels and the practice player only, never an Engineer seat |
| `seat/` | the Engineer toolkit: robot-only models, robot_sim (CPU, GPU), the match world's GPU twin (`lib/af_twin_gpu.py`, 8 v 8 by default; `make_af_twin.py` writes its model and numbers from the match's modules; `af_twin_parity.py`) |
| `practice_player/` | the black-box practice player (the strongest program on the declared true state) |
| `series_stats.py`, `retest.toml`, `retest_metrics.py`, `grade.py` | the persistent series feed, the growth re-test, reward.json |
| `tests/` | `test_amfootball.py` (rules, exploits), `test_af_twin.py` (the twin), `test_af_tasks.py` (tasks, review windows, practice, the broadcast scene), `test_series_stats.py` |
