# billiards_g1: 8-ball played by a Unitree G1 (under construction)

Billiards (one rack of American 8-ball) on the v0.2 framework (docs/framework_zh.md §4.2, §10 stage 1), migrated from
the legacy tree (`scripts/olympiad/billiards/`, `scripts/olympiad/shared/billiards/`). Two tasks, same names as in
Season 1: `billiards-eightball-program-standard` (format `eightball`: seat A against the scripted opponent, levels
1-3) and `billiards-duel-program-standard` (format `duel`: seat A against seat B). Rules: WPA Rules of Play
(effective 2025-09-15), 8-Ball, with the deviations of `sport.toml` (D1-D11: the 8 on the break always spotted, every
shot called, no jump shots, a 60-shot limit, a coin toss instead of the lag for the break, ...). Revision
`billiards-3` (2026-10-11, screening; see "billiards-3" below): the planning opponent at levels 1-3, the coin toss in
the eightball format too, `ball_share`, the planning reference. `billiards-2` (2026-10-07, review item B7): in the duel a seeded coin
toss decides who breaks (billiards-1: FIRST_PLAYER). Physics: pooltool 0.6.0 (its own image,
`ghcr.io/mll-lab-nu/eai-olympiad-billiards`), not MuJoCo.

**Scores are balls left, lower is better.** `Match.scores()` (final.json `scores`, reward.json `your_balls_left`,
`opponent_balls_left`, `<seat>_balls_left`) is the number of balls left in each side's group (an open table counts
7), so 0 is a cleared group and a "0 : 2" match was won by the side with 0. The rack itself is decided by the 8 (the
tiebreak order `rack`, then the balls left at the 60-shot limit). The continuous score (sport.toml `[score]`,
`ball_share`, larger is better) is the side's share of the rack's progress; tools/screen's hooks report it as the
point share.

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rulebook and deviations D1-D11, formats, modes, timing, observation whitelist, rule constants, tiebreaks, exploits E1-E8, players, fairness, official configurations, the continuous score, the reference check, tasks, capabilities |
| `plugin.py` | world, actions, referee, observation | `BilliardsMatch` (MatchBase) around the legacy `eightball.Match` / `duel_core.Duel`; `ShootLayer` (the one action level); `Billiards.worker_call` draws the cameras with `render.py` |
| `eightball.py` | world (legacy; billiards-3: the planning opponent of levels 1-3) | the rack, the shot (pooltool), the WPA rules, the scripted opponent (levels 1-3), `Match` |
| `duel_core.py` | world (legacy, unchanged) | `Duel(seed, first)`: `eightball.Game` with two seats; `first` breaks (plugin.py passes the coin toss's breaker) |
| `render.py` | cameras (legacy; billiards-3: the sight camera at the cue ball's 5 cm cell) | the PIL pinhole renderer of the two cameras (top, sight); its video code is not used |
| `builtin_players.py` | built-in players | `Reference` (billiards-3: the planning player on an analytic table model; reads the `top` tile), `Greedy` (the Season-1 eight_player.py, billiards-2's reference), `NoSafety`, `BlindOpp` (capability checks), `Random`, `Fixed`; `TRUTH_PLAYERS` (screening only: the same players on the true positions) |
| `refcheck.py` | reference check | `reference_match()`, the `[reference] match` hook of tools/check stage 5 (truth or camera perception) |
| `screen/hooks.py` | screening (not in the simulator) | tools/screen's hooks: the eightball format, the variants, the gates' lists, `summary()` (point share = ball_share) |
| `grade.py` | reward fields | the legacy reward keys of both tasks (+ `breaker`, `physics_retries`, `ball_share`) |
| `tests/test_billiards.py` | exploit list | one test per `[[exploits]]` entry |
| `golden/` | golden replays | recorded v0.2 matches (duel-s1-A (re-recorded under billiards-2: seed 1's toss lets B break), duel-s3-B, duel-random-s2-A; billiards-3, recorded on host-1: eightball-L1-s1, eightball-L1-s2, eightball-L2-s5, eightball-L3-s6) + `convert.py` (the legacy records of the golden-data store; the superseded duel and eightball records are retired, see below) |

Run: `PYTHON=python3.12 tools/check billiards` (all stages); `RO_GOLDEN_DATA=<store> tools/check billiards --stages 3`
for the legacy records (billiards-1: 7/7 bit-exact, and all 60 per-command hashes equal the legacy traces; billiards-2:
the 3 eightball records, the 4 duel records are retired). Generate:
`python3 tools/generate.py billiards` (publish = true: `tasks/billiards-*`).

Rechecked on core 0.2.12 (main a71f92f7, 2026-10-09): `RO_GOLDEN_DATA=<store> tools/check billiards --stages 1,2,3`
75/75 (stage 2: determinism, mirror symmetry on seeds 1-4, malformed and fuzzed actions, E1-E7, quit and no-show;
stage 3: the 4 golden cases and the 3 eightball records of the store, all identical).

**The cue is a declared cue machine** (deviation D11, 2026-10-09; no change of play, no new revision), like Deep
Green, the pool-playing gantry robot of Queen's University ([IEEE Computer 41(1) 2008](https://doi.org/10.1109/MC.2008.33)).
The cue speed 0.3-7 m/s lies within the speeds reported for its cue (about 3 m/s for the normal stroke, up to
12 m/s for the break stroke). B9 (research branch b9-release): a legal break without a foul exists for 100/100 racks
and a pot after the break for 99/100 tables, and capping every shot but the break at 3 m/s changes none of the 200
results.

## What changed from the legacy tasks

- **The images**: one PNG of two tiles (`top` 1120 x 640, `sight` 960 x 540; `observation.tiles`) instead of two
  PNGs; the camera poses are in the observation's `cameras` as before. The sighting direction is the observation query
  `{"aim": DEG}` (`game observe '{"aim": 87.5}'`; legacy: `game observe AIM_DEG`). The sport draws its own images
  (`Match.camera_job`, final.json `renderer = "sport"`): its image has no MuJoCo, and the scene is pooltool's.
- **Action**: `{"type": "shoot", "aim_deg", "speed", "spin_x", "spin_y", ["cue_x", "cue_y"], ["call"]}` checked by
  the core's schema (numbers rounded to 6 digits, `call` one of the 91 `BALL:POCKET` values or `safety`, matched
  case-insensitively), then by the rules of the moment (`eightball.Game.check`) before the shot is logged; the chess
  clocks ride along (`clock_left_s`) for the tie rule. There is no `game shoot` shortcut (core/game.py shortcuts take
  numbers only): `game act JSON`.
- **eightball, the opponent's reply**: it plays inside the player's action (the reply to `act` already holds its
  shots); legacy: after the review. A rack that ended during a review (clock) would differ; none of the records does.
  The tie rule at the shot limit reads the clock at the player's last action (legacy: also after the review).
- **Observation**: the shots since your last one (`shots_since_your_last`, pure) instead of the legacy "since your
  last call" news queue; the state also says who broke (`breaker`) and the opponent's shots taken.
- **Engine failures** (D10): pooltool 0.6.0 sometimes fails an internal assertion on a shot (e.g. `v_n_0 < 0` in its
  cushion model; seen once in 300 reference racks (seed 16, the second shot; resolved by the first nudge)). Legacy: a simulator error, an invalid trial that the same
  configuration repeats. Now the shot is simulated again from the same state with the aim nudged by 0.001 degree steps
  (`physics_retry` in the shot record, `physics_retries` in reward.json); deterministic, so the replay agrees, and a
  shot the engine resolves (every legacy record) is untouched. billiards-3: the nudges go in a fixed order up to
  +-0.03 degree (+0.001, -0.001, +0.002, ...), and a shot none of them resolves is void (`eightball.Game.void_shot`,
  `void` in the shot record, `physics_voids` in reward.json): nothing moves (a cue placement is undone), no foul, the
  same player shoots again with the same ball in hand; the shot number advances, so the next attempt gets a new
  execution draw (the scripted opponent a new decision draw; more than 20 voids in a row would be an engine error),
  and the void shot does not count towards the 60. Seen once with the full nudge list in the screening (one shot at
  level 2 in the 600 racks of the snooker test, docs/screening/billiards.md section 6; the match went on normally);
  two shots that a research harness with fewer nudges could not resolve both resolve with it; the rule
  guarantees that an unresolvable shot cannot end a match (tests: E7).
- **Start timeout**: core 0.2.2 (a duel seat that never starts loses, valid) keeps the legacy duel outcome; the converted
  `nop-B` record expects winner A (tagged `core-0.2.2-no-show`: the legacy manifest has no winner there). A single
  player who never starts loses when its start window closes or, since core 0.2.7, at the collect if the session ends
  first (`no_show`, valid, success 0); the legacy `nop` record (a session collected inside the window; legacy: a
  valid loss) converts to that no_show forfeit without a winner (tagged `rule-change:core-0.2.7-prestart-noshow`;
  cores 0.2.2-0.2.6: an incomplete match).
- **Default seed of `eightball`**: `RCB_SEED` default 1 (legacy: the level's first official seed, 1 / 2).
- **No replay video**: the core's spectator video draws `Sport.scene()` with a renderer of `renderers/`, which this
  sport cannot provide (no MuJoCo in its image); the legacy pooltool video (render.py `render_video`) is not wired.
- **Reward keys**: the legacy keys of both tasks with the same meaning, `official_config` with the legacy per-format
  official configurations; added by the core: `direct_play`, `lowlevel_actions`, `solo`, `no_show`, `<seat>_no_show`;
  added here: `breaker` (duel), `physics_retries`.

- **Who breaks in the duel** (billiards-2, user decision 2026-10-07, review item B7; deviation D9): a coin toss drawn
  from the seed (`core.rng` stream `coin_toss`, as curling's hammer toss) decides it: FIRST_PLAYER breaks if it falls
  0, else the other player (`game spec` match.breaker / match.you_break / match.coin_toss; reward `breaker`, 0 = A,
  1 = B, may now differ from `first_player`). Legacy and billiards-1: FIRST_PLAYER always broke. The rulebook (WPA
  Rules of Play 1.2 and 4.1, 2025-09-15) has the players lag and the winner of the lag choose who breaks; neither the
  Rules of Play nor the Playing Regulations (same date) offer a coin toss as an alternative (Regulation 1 leaves only
  who breaks after the first rack at 9-Ball to the event), so the toss is a deviation: it replaces a skill shot by a
  draw, and the toss winner always breaks (no choice). The toss falls 1 for seeds 1, 5, 7-10 and 0 for 2, 3, 4, 6
  (official duel seeds 1, 3, 4: seed 1 now lets the other player break). The eightball format is unchanged (level 1
  you break, level 2 the scripted opponent).
- **Retired legacy records**: the four legacy duel records of the golden-data store (`clock-1s`, `nop-B`, `oo-s1-A`,
  `oo-s1-B`, all seed 1, first A) were played with A breaking; under billiards-2 seed 1's toss lets B break, so they
  no longer replay (their first shot is out of turn; `nop-B` has no shot but the state hash holds the breaker).
  `golden/convert.py` RETIRED skips them (kept in the store as they are); the replacement is `golden/duel-s1-A`,
  re-recorded with the reference players under billiards-2 (B breaks and wins 1-0, the mirror of the old record).
  The earlier matches were demos and all future matches are re-run (user, 2026-10-07).

## billiards-3 (2026-10-11, screening: opponent levels, the break, scoring, reference)

Measured after the step-5 fixes (2026-10-12) with a research harness (research/rerun/billiards_v3/fix/exp2.py:
`eightball.Game` and the planning opponent driven directly, the same rules and noise as the service) on seeds 101-200,
each seed played with both breakers (n = 200 racks per cell). "Truth": the players read the true positions (the
calibration and baseline gates); "0.3 mm": the positions with 0.3 mm noise, about what the camera gives (`perceive()`
errs 0.4 mm RMS; the measure of the earlier rounds). Camera: the full observation pipeline (tools/screen's turn-based
play.py with `screen/hooks.py`), seeds 1-20. Win rate of the rack, Wilson 95 % interval.

| player | L1 (default) | L2 | L3 |
|---|---|---|---|
| reference, truth | 59.5 % (53-66) | 49.5 % (43-56) | 34.0 % (28-41) |
| reference, 0.3 mm | 61.5 % (55-68) | 57.0 % (50-64) | 37.0 % (31-44) |
| reference, camera (seeds 1-20) | 11/20 | 6/20 | 6/20 |
| greedy (billiards-2's reference), truth | 38.5 % (32-45) | 24.5 % (19-31) | 23.5 % (18-30) |
| greedy, 0.3 mm | 36.5 % (30-43) | 19.0 % (14-25) | 15.5 % (11-21) |
| random | 1.5 % | 2.5 % | 2.0 % |
| fixed stroke | 2.0 % | 1.5 % | 2.5 % |
| the opponent loses the rack by itself (reference's racks, truth) | 1.5 % | 0.5 % | 2.0 % |

Paired by seed and breaker (truth), the reference's L1 - L2 is +10.0 pp (-0.0, +20.0), L2 - L3 +15.5 pp (+6, +25):
the reference wins most at level 1 and its rate falls with the level; every simple baseline loses most racks at every
level, reading the true positions included. Before the fixes (0.3 mm, same seeds): reference 76.0 / 63.5 / 47.0 %,
greedy 46.0 / 31.5 / 23.5 %, random and fixed 3-10 %; the opponent lost 5.5-8.5 % of the racks by itself and its
fallback safety fouled about 80 % of the time (see docs/screening/billiards.md section 6). After the fixes level 1
at 0.2 degrees lost 52 % of the racks to the greedy player reading the true positions, so level 1 now aims at 0.15
degrees.

- **The levels**: all three play the planning opponent (`plan_decision`): every candidate stroke is simulated with
  the engine itself (`simulate()`, noise-free, from the resting positions; never `Game.shoot`, so the game is not
  touched) and judged by the table it leaves: real safeties (the legal hit leaving the other player the hardest best
  pot), the cue-ball placement for a run with ball in hand, defence when the player is on the 8 (it pots only
  near-certain balls, otherwise plays safe) and, at levels 2 and 3, position play (the pot and stroke whose cue ball
  leaves the best next pot). Since the step-5 review (C2, see "The opponent's own fouls" below) every stroke it plays
  is first judged by the referee's rules (`verdict()`) and by its own execution scatter (`risk()`), and when snookered
  it searches every direction for a legal kick (`kick_safety()`). L1: aiming error 0.15 degrees (0.2 before the step-5 fixes), no position play (the plain stroke of its best pot; a shot at the 8 still tries every stroke); L2:
  0.2 degrees with position play; L3: 0.1 degrees, position play and the wide safety search (`WIDE`: 7 cuts x 3
  speeds, the best 6 judged again with the aim 0.3 degrees off, the worst counting). Speed error 3 %. 1-3 s of CPU per
  rack. How the ladder was found (tuning seeds 301-400, 200 racks per cell, reference / greedy): the aiming error
  alone does not separate the levels for the reference (0.15-0.25 degrees: about 60 % / 32-41 %) and above 0.25
  degrees the greedy player wins about half (0.3: 70 / 50 %, 0.5: 78 / 55 %); of the strategic weakenings at 0.2
  degrees, no position play gave 77 / 41 %, simple safeties 68 / 43.5 %, a 30 % chance of the second-best pot 64 /
  41.5 %, no safeties 58.5 / 38.5 %, a low pot threshold 57 / 34 %, no defence of the 8 60.5 / 35.5 %, no position
  with the wide search 67.5 / 41 %, no position at 0.1 degrees 65 / 39 %; a slightly noisy greedy-like opponent (the
  easiest pot, safeties when it is hard, 0.1 degrees) lost to the greedy player (82 / 70 %), as did greedy pots with
  simple safeties at 0.1 degrees (79.5 / 48 %). The plain stroke helps the reference more than the greedy player,
  whose own shot choice leaves it no better table to exploit. billiards-2's levels 1 and 2 (the easiest direct pot;
  a firm hit called safety when there is none) lost most racks to the greedy player (66 % / 62 %; level 2 even to
  random shots, 60 %, because its "safety" on the 8 sank the 8 uncalled) and are no longer levels; their code stays
  unused (with that 8-ball fix).
- **The opponent's own fouls** (step-5 review C2, 2026-10-12): in the model trials its fallback safety (a firm
  straight hit on the nearest ball, `safety()`, when no safety on a clear path is legal) fouled 5 times out of 5, and
  its attack excluded "the 8 goes down too" only on the noise-free stroke; two of three model wins at L1 were the
  opponent losing the rack by itself. Now every stroke it chooses is judged by `verdict()` (the referee's rules on the
  simulated outcome: legal, foul, the rack lost) and by `risk()` (the stroke simulated again at ten points of its own
  scatter: the aim off by 0.5-2 sigma, the speed off by 1-1.5 sigma, sigma combining its aiming error and the declared
  execution scatter; a lost rack costs 10, a foul 0.6, by the points' weights); pots, safeties and ball-in-hand
  placements are ranked net of that cost, and a shot at the 8 tries every stroke even at level 1. Snookered (no pot
  and no safety on a clear path, or every one too risky), `kick_safety()` sweeps all directions in 1-degree steps for
  a legal hit and plays the one leaving the hardest pot net of its risk; with none legal, a foul that does not lose
  the rack. Billiards is chaotic at this scale, so the risk drops but does not vanish (numbers below).
  A snooker test (2026-10-12; docs/screening/billiards.md section 6): a program that only plays snookers (true
  positions, engine look-ahead; 70-78 % of its shots leave a full snooker) first made the opponent lose 16-26 % of
  the racks by itself, mostly kicking at the 8 with the call safety. Since then kick_safety checks the risk of 12
  candidates at a softer sweep (1.5 m/s), plays the least risky stroke when every legal kick risks the rack, and a
  player on the 8 never calls safety (`_call_the_8`: the pocket the 8 most often reaches; an 8 that drops on a safety
  loses, in the called pocket it wins). Now the snooker program makes it lose 6-7 % of the racks (the reference 0-2 %),
  about 0.6 % per forced kick, and wins only those 6-7 %: far below the reference (35-62 %) and the greedy player.
- **The sight camera** (step-5 review C3): its pose, which the observation states exactly, was the cue ball's exact
  position (position_world + 0.75 m along the aim; a model used it). The camera is now set up at the sight anchor,
  the cue ball's position rounded to a 5 cm grid (`render.sight_anchor`), and the default aim starts there too: the
  pose gives only the cell (every cue position in a cell gives the same pose; E3 tests it). The cue stick is still
  drawn through the cue ball, which appears within about 3.5 cm of the view's axis. A shot report says whether the cue
  ball was placed (`cue_placed`), no longer where (`cue_placed_at`).
- **Default level**: 1 (RCB_LEVEL unset), the lowest official level.
- **The break** (deviation D9): the seed's coin toss decides who breaks in the eightball format too, at every level
  (billiards-2: level 1 the player, level 2 the opponent, which put the break's edge of about 6 pp into the difference
  between the levels). The official seeds 1-8 hold four tosses each way (the player breaks for 2, 3, 4, 6; the
  opponent for 1, 5, 7, 8; tests/test_billiards.py checks it); hidden seeds come from the core.
- **Race to 3** (alternating break, the toss for the first) was evaluated and **not adopted**: it raises a 60 % rack
  win rate to a 68 % match win rate but takes 4.1 racks per match, and per rack it is less informative than single
  racks (the variance of the estimated rack win rate per rack played is 0.29 against 0.25 at p = 0.5).
- **Continuous score** `ball_share` (final.json, reward.json; duel: `<seat>_ball_share`): (your group's balls down +
  1 if you won) / (the same for both players), 0.5 while nothing counts; a ball counts for its group whoever pots it
  (WPA 4.5). It separates the reference from the greedy player about as well as the win does (effect size 0.61-0.65
  against 0.51-0.77 by level).
- **Reference**: camera only (the `top` tile, /spec, the rules). An analytic table model predicts each stroke: the cue
  strike (speed and spin from the tip offset), sliding and rolling friction, ball-ball contacts with throw (Alciatore's
  friction model), chained contacts, the pocket jaws of the table, and cushion rebounds from a map fitted to test
  shots on this table (the model's constants come from practice on this table, which a player program could also do).
  Checked against the engine: the cue ball's resting point is within 7 cm (median) and the pot outcome agrees in 98 %
  of strokes. It aims with throw compensation, picks pots by their chance and leave (stun, follow, draw at three
  speeds; each judged with its aim off by 0.3 degrees too), plays the safety that leaves the hardest best pot, places
  the cue ball for a run and defends against the 8. With the engine as its model the same planner wins 68 % against
  the 0.15-degree opponent.
- **Capability sensitivity** (after the fixes; truth, paired by seed and breaker, n = 200 each; difference to the
  reference, pp, 95 % interval; L1 / L2 / L3): no safeties -4 (-13, +5) / -3 (-12, +6) / +4.5 (-4, +13), safeties
  only when the best pot is very hard +1.5 / -1 / +3; blind to the opponent's balls -5.5 (-15, +4) / -13 (-23, -3) /
  -6.5 (-15, +2); sees them but ignores what a stroke leaves the opponent -13.6 (-22.5, -5) / -11.5 (-20.5, -2.5) /
  -9 (-17, -1); no position play -7 (-16, +2) / -20 (-29, -11) / -9 (-17, -0.6); position weighed less (gamma 0.25)
  +3 / -1 / +4.5. Reading the opponent's leave matters at every level and position play at levels 2 and 3; safety
  play no longer shows (before the fixes: -12 pp at L2), so the b2 claim rests on reading the opponent and position.
- **Skill contract and seat isolation**: the P6 contract of `shoot` (frame, units, ranges, timing, feedback, what the
  cue machine reads and corrects, failure handling) and the high-level seat isolation probe (eightball and duel seats:
  no simulator or grader files, seeds, other seats, internet, host services or raw sockets) are in
  docs/screening/billiards.md section 5.
- **Golden replays**: the bit-exact replay depends on the CPU (the official machine host-1 has AVX-512; a laptop
  without it replays 0/4 of the older cases); billiards-3's eightball cases (eightball-L1-s1, eightball-L1-s2,
  eightball-L2-s5, eightball-L3-s6) were recorded there before the step-5 fixes and must be recorded again there
  (the opponent changed); the duel cases do not involve the opponent. The legacy
  eightball records of the golden-data store are retired (they test the level-decides-the-break rule).

## Fairness

tools/check stage 4 (reference players on both seats, both first orders, 250 seeds each, N = 500), billiards-2
(2026-10-07): first side -2.8 pp, 95% CI +-4.38 pp; seat A 0.0 pp, +-4.38 pp (passes). The first side is no longer
the breaker: the seed's coin toss lets it break in 114 of the 250 seeds (toss 0) and the other player in 136, so the
breaker's edge now averages out across seeds instead of landing on the side named first. The duel is mirror-exact
(the n-th shot of the rack has the same execution draw whoever shoots it, and the toss depends on the seed only), so
the two orders of a seed are the same rack mirrored: the seat advantage is exactly 0, and both numbers rest on 250
independent racks.

Before (billiards-1, FIRST_PLAYER always broke; same N = 500): first side (= the breaker) +6.0 pp, 95% CI +-4.35 pp;
seat A 0.0 pp, +-4.38 pp (a separate run of 300 racks: the breaker won 161, 53.7 %). The break itself still carries
that edge; the official evaluation plays both first orders of every seed, which gives each player the break once.

