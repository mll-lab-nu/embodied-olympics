# curling_g1

Curling with a Unitree G1 delivering the stones. For now a faithful clone of `sports/curling` (origin/main
73180bab0; same rules, simulator, scripted team, built-in players and tests); the delivery is replaced in later
revisions. Not published (`publish = false`); `golden/` and the hidden seeds are not copied (to be recorded and
registered for this sport); the sections below describe the original and its history.

Curling on the v0.2 framework (docs/framework_zh.md §4.2, §10 stage 1), migrated from the legacy tree
(`scripts/olympiad/curling/`, `scripts/olympiad/shared/curling/`). Two tasks (the original's names are `curling-*`):
`curling_g1-match-program-standard` (format `match`: seat A against the scripted red team, levels 1-3, official 2-3) and
`curling_g1-duel-program-standard` (format `duel`: seat A yellow against seat B red). Rules: World Curling, The Rules of
Curling (July 2025) with the deviations of `sport.toml` (4 ends of 5 stones, at most 3 extra ends, no sweeping, ...).

**The thrower is a declared delivery machine** (deviation D7, 2026-10-09; no change of play, no new revision): like
Sone and Kawamura's pneumatic stone delivery robot ([J. Robot. Mechatron. 36(4) 2024](https://doi.org/10.20965/jrm.2024.p0864),
2.0-4.0 m/s) and Curly ([Science Robotics 2020](https://doi.org/10.1126/scirobotics.abb9764)). The release speed
0.5-4.0 m/s tops out at the Sone machine's 4.0 m/s; below about 2.2 m/s a stone stops short of the far hog line and
is removed from play, so every throw that stays in play is within the machine's range. The spin and the execution
scatter have no robot source (estimates). B9 (real-machine feasibility, research branch b9-release): draws into the
house 200/200 and takeouts of guarded stones 200/200; every successful throw used 2.38-3.61 m/s (2.35-3.64 m/s over
the hidden ice's range, curling-3).

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rulebook and deviations D1-D8, formats, modes, timing, observation whitelist, rule constants, tiebreaks, exploits E1-E8, players, fairness, official configurations, tasks, capabilities |
| `plugin.py` | world, actions, referee, observation | `CurlingMatch` (MatchBase) around the legacy `curling.Match` / `duel_core.Duel`; `ice_kd()` (the hidden ice of the seed); `ThrowLayer` (the one action level); `Curling.scene()` (render.py's MuJoCo sheet) |
| `curling.py` | world (legacy; the noise streams since curling-2; the ice scale kd and level 3 since curling-3) | FCV1 ice model times kd, impulse collisions, rules (in play, free guard zone, scoring, hammer), the scripted team (levels 1-3), `Match` |
| `duel_core.py` | world (legacy; the noise streams since curling-2; kd since curling-3) | `Duel(curling.Match)`: two seats, each player's own execution-noise stream (the first player's 1, the other's 2) |
| `render.py` | scene (legacy, unchanged) | the MJCF sheet and stones (mocap bodies) and the two camera poses; its own `Renderer` / video code is no longer used (the core's renderer and spectator video draw from `scene()`) |
| `builtin_players.py` | built-in players | `Reference` (the Season-1 scripted player; perception rewritten without SciPy, which the sim image lacks; since curling-3 it learns the ice online, `IceFit`), `Random` |
| `grade.py` | reward fields | the legacy reward keys of both tasks |
| `refcheck.py` | reference check | `reference_match()`: the built-in reference against the scripted team with camera or true perception, as the live turn service plays it (reviews with the reply image); `tools/check` stage 5 (`[reference] match`) |
| `screen/` | screening hooks (not in the sim) | `hooks.py`: the variants of `tools/screen` (turn protocol): the reference, the simple baselines (fixed, one rule, takeout-only, curling-2's greedy plan), the sensitivity impairments; `fastsim.c`, the bit-identical C stepping loop of `speedup()` |
| `tests/test_curling_g1.py` | exploit list | one test per `[[exploits]]` entry, and the reference learning the ice from the reply image |
| `golden/` | golden replays | not yet recorded for this sport (the original has recorded v0.2 matches + `convert.py`); `[golden]` in `sport.toml` is kept |

Run: `PYTHON=python3.12 tools/check curling_g1` (all stages; stage 3 needs `golden/` first). Generate:
`python3 tools/generate.py curling_g1` (publish = false: no `tasks/curling_g1-*` yet).

## What changed from the legacy tasks

- **Level 2 rebuilt, level 1 a warm-up level, the reference's guard check** (revision curling-4, 2026-10-12; step-5
  review finding C4, `docs/screening/curling.md` section 7):
  - *The finding*: a ten-line takeout-only program (their stone nearest the tee within the house + 0.6 m hit at
    2.0 m/s, else a draw to the button; documented ice, ccw) beat curling-3's level 2 in 16 of 20 matches (true
    stones, seeds 1-20, D6 coin toss), more than the reference (11 of 20): level 2 chose the shot that would score
    best if the end ended now, so it drew into the house while the program hit and stayed, and it hardly played a
    guard (8 of 410 stones against the program, 2 of 420 against the reference).
  - *Level 2* is now level 3's planner (`plan_l3`: positional value with the hammer, guards, peels and throw-aways,
    one reply of the player looked ahead) with a larger execution error, 0.010 m/s and 0.05 degrees (level 3: 0.006,
    0.035; level 1: 0.020, 0.08). The guard candidates are there, but against these players it seldom guards: the
    value of a draw into the house beats a guard nearly always (forcing a lead centre guard without the hammer held
    every program to 2.5-30% and the reference to 27.5-42.5%; research numbers in the report).
  - *Level 1 is a warm-up level* (`[official] levels = [2, 3]`): the takeout-only program and curling-2's reference
    plan (`screen/hooks.py` `legacy_basic`) win 75% and 62.5% of it (seeds 1-40), as many as the reference (62.5%);
    it stays playable (`RCB_LEVEL=1`) and is not scheduled or calibrated.
  - *The reference never takes out through a protected guard*: the takeout path check stopped where the stone was
    0.15 m/s faster than at its target, 3-5 m short of it, so a guard in front of the house was not seen and a firm
    hit through it was a free guard zone violation (30 of 111 "keep it clean" takeouts against a guarding level); the
    path is now checked against the guards the free guard zone protects all the way to the target (the Season-1
    check is kept for the other stones: a double through stones near the target stays allowed). With the hammer and
    no stone of its own in the house it comes around an opposition centre guard instead of playing a corner guard.
  - *Calibration* (true stones, seeds 1-40, one match per seed with the D6 coin toss, research code with the C
    stepping loop on cluster A; in brackets seeds 1-80): the reference 62.5% / 57.5% (52.5%) / 45% (46.2%) against levels
    1 / 2 / 3; takeout-only 75% / 40% (45%) / 37.5% (32.5%); curling-2's plan 62.5% / 45% (47.5%) / 32.5% (37.5%);
    takeout-only on the learnt ice 75% / 37.5% / 42.5%; one rule 45% / 5% / 5%; fixed draw 17.5% / 2.5% / 2.5%; the
    reference's throws of another seed 2.5% / 0% / 0%. Every simple baseline loses the majority at levels 2 and 3;
    the reference wins the majority of level 2 and its wins fall with the level. The margin at level 2 is small:
    over seeds 1-80 the reference is 7.5 points better than the takeout-only program, and on seeds 41-80 alone
    they are level (the reference is not much stronger than the simple programs at any level tried).
  - *Fairness* (duel, the reference on both seats; the stage-4 matches in 16 seed shards on cluster A, the C stepping
    loop): N = 1600, first player -2.0 +- 2.45 pp, seat A 0.0 +- 2.45 pp: pass. Seeds 1-400 alone give -6.25 pp (the
    coin toss of those seeds), so `[fairness] matches_per_order` is 800.
  - *Golden cases* (recorded on host-1, commit 7b5cd6d1): new `match-L2-s7212`; `duel-s1-A`, `duel-s5-B`,
    `match-L1-s1`, `match-L3-s7303` re-recorded under curling-4; the laptop replays all six identically.
  - *Model trials* (step 5 on curling-4, 2026-10-13, all eight official seeds of levels 2 and 3, both hammer orders):
    GPT-6 Luna 0/8, GPT-6.1 SOL 7/8, GPT-6 Astra 8/8; SOL's and Astra's camera-only wins are registered in
    `[[reference.camera_wins]]`. The scripted team's two free guard zone violations in those matches (about 480 of
    its throws) come from its execution scatter on a nominally clear takeout, not from a blind spot of its planner,
    which simulates every candidate with the free guard zone rule.
- **Hidden ice and scripted level 3** (revision curling-3, 2026-10-11; screening report `docs/screening/curling.md`):
  - *The ice*: the deceleration law is multiplied by the ice's scale kd, one number per match for both teams, drawn
    from the seed's own named stream (`core.rng` stream `ice`, `plugin.ice_kd`) uniformly in 0.97-1.03 (the range of
    the validity pilot's hidden-ice condition: about +-1.1 m on a draw to the tee, ten times the length scatter of
    the execution noise). `[spec] ice` gives the law with kd and the range, not kd; the numbers worked out on the
    documented ice (a draw to the tee "about 2.39 m/s, aim about 3.1 degrees") are gone from the spec and the
    prompt. Neither the observation nor the replies hold kd or a quantity it can be read off (no coordinates, no
    throw durations, no actual release): exploit E7, `test_exploit_hidden_ice`. kd is in final.json (`ice_kd`, after
    the match) and in the state hash. kd = 1 replays curling-2 exactly (checked on whole matches of levels 1 and 2).
  - *The scripted team plays on the true ice* (deviation D8, its privilege, like a home team on its own ice): its
    aim and its planning copies use kd. Reasons: it is part of the environment, so its strength does not depend on
    how fast it would learn the ice (the levels stay comparable across seeds and the A2 measurement is the
    player's alone); a learning scripted team would be a second hidden quantity to calibrate. The master paths
    (`curling.master`) are cached per (spin, kd).
  - *Reply image* (`CurlingMatch.reply_views`, `[observation] reply_images`): the reply to each throw shows the
    house camera right after that stone (and every stone it moved) came to rest, before any other stone. In the
    match format the scripted team's reply runs inside the same action, so without it a player whose stone the
    reply moves never sees where it stopped and cannot learn the ice (the legacy service let the player look before
    the scripted team threw). Exploit E8, `test_reply_image_is_own_throw_at_rest`.
  - *The reference player learns kd* (`builtin_players.IceFit`, the validity pilot's method on camera data): after
    each of its throws that touched nothing it finds, in the reply image, the kd under which that release stops at
    the distance it sees (without a reply image: the next observation, if no later stone touched anything), and
    plays with the mean of these fits and one prior fit at kd = 1. A path for any kd is the documented path
    transformed (`Path.scaled`: distance and turned heading between two speeds scale by 1/kd).
  - *The reference player plays the hammer and the guards* (`builtin_players.tactics`, from the observation's score,
    end, hammer and stones left; the basic Season-1 plan is the fallback): last stone: a draw for one more point
    inside their best stone, else throw it away and keep the points; an empty house is blanked when keeping the
    hammer is worth more than a point (`wp`, the match's win chance under the match format's tie rule); when they
    sit shot, hit and stay. With the hammer: keep the end clean (their stones in the house hit, their centre guards
    peeled once the free guard zone allows, corner guards while it holds and the house is empty). Without it and
    trailing: centre guards in the free guard zone, then draws behind them. Guards also when level or ahead cost
    the reference about 15-35 points of win rate (research/rerun/curling_v3, 80 matches per level), so it guards
    only when trailing.
  - *Level 3* (`LEVELS[3]`, `curling.plan_l3`, the execution noise of level 2): its candidates are level 2's plus
    more draws, centre and corner guards, peels of the player's guards once the free guard zone allows, and, with
    the hammer at the last stone, throw-aways to blank the end. It values a finished end by its chance to win the
    match (`wp_scripted`: score, ends left, hammer, the match format's tie rule) and a position mid-end by the score
    if the end ended now and its closest stones, discounted early in the end (phi0 = 0.3 after the first stone, 1 at
    the last), plus the hammer's tactics (without the hammer its centre guards count; with it the player's centre
    guards and stones in the house count against it). It looks one reply ahead: its three best distinct shots,
    each against the player's greedy reply (the best end score for the player if the end ended then) among draws
    around the button, takeouts and peels. Its planning copies use a fast free flight (`Sheet.throw(fast=True)`:
    the stone follows the master path up to 0.1 m before any possible contact, then the 1 ms steps); real throws
    are always stepped in full. It decides in about 0.6 s per stone (official Python code, max 1.1 s).
  - *Continuous score*: the stone share, points for / (points for + points against), 0.5 when nobody scored
    (`plugin.stone_share`; final.json `stone_share`, reward.json `stone_share` / `<seat>_stone_share`).
  - *Calibration* (research/rerun/curling_v3, 2026-10-11; match format, both hammer orders per seed; "official
    order" = the scripted team has the hammer in end 1, D6): the reference plan() on the true stones (with IceFit
    and the tactics; seeds 1-40, 80 matches per level) wins 65% / 61% / 45% against levels 1 / 2 / 3 (official
    order 60% / 52.5% / 22.5%; stone share 0.60 / 0.52 / 0.43); the camera-only reference (seeds 1-10, 20 per
    level) 75% / 55% / 40%. Simple baselines (seeds 1-20, 40 per level): the fixed draw 17.5% / 0% / 0%, the
    one-rule player 37.5% / 2.5% / 0%, the reference's throws replayed on another seed 0% / 2.5% / 0%. Level 3's
    weights were tuned against the basic plan: with centre-guard weight >= 0.5 it guards about twice a match and
    the basic plan wins ~12%; with the minimax reply and five lines ~26%; the setting kept ~51%.
  - *B9 at the ends of the range* (kd = 0.97 and 1.03, 200 situations each, the C stepping loop that replays the
    Python loop bit for bit; kd = 1 reproduces the curling-2 B9 file exactly): draws into the house 200/200,
    takeouts 200/200 (guarded 175/175), with noise >= 50% 200/200 and 199-200/200; every successful release
    2.35-3.64 m/s (within the Sone machine's 2-4 m/s).
  - *The noise draw* is written out in `[spec] execution_noise_1sigma.draw`. `duel_core.Duel._noise` now honours
    the `noiseless` flag of planning copies like `curling.Match._noise` (it ignored it).
  - *The hammer in end 1 of the match format* (deviation D6, user decision of 2026-10-12): a coin toss drawn from the
    seed (`plugin.match_hammer`, core.rng stream `coin_toss` as in the duel) gives it to the player or to the scripted
    team; until then the scripted team always had it, which with level 3's hammer play made the official order much
    harder than the other (the reference: 22.5% against 67.5% with the hammer). The official match seeds are four per
    level, balanced (the player has the hammer for 7131, 7151, 7212, 7232, 7303, 7323). `game spec` says who has it
    (`match.hammer_end_1`), final.json too.
  - *The throw's contract* (P6) is written out in `[spec] throw`: frame, units and ranges, rounding, no interruption
    after the release (the stones run to rest inside the action), the delivery machine's scatter and nothing else,
    and the refusals (400 / 409 / 429); the full table is section 5 of `docs/screening/curling.md`.
  - *Official configurations* (curling-3; curling-4: levels 2 and 3): level 3 with seeds 7303, 7313, 7323, 7343. The golden cases were recorded on the
    official machine (host-1, 2026-10-12) and replay identically on the laptop; `match-L3-s7303` (the reference
    against level 3) was recorded with the research helper `research/rerun/curling_v3/code/golden_level.py`, since
    `tools/golden.py record` cannot set the scripted level. The golden cases were re-recorded (every
    match now has kd != 1).
- **Independent noise streams** (revision curling-2, user decision of 2026-10-08): the n-th stone of a team in an
  end draws its execution noise from the team's own stream, `default_rng([seed, end, stream, n])` (match: the player
  1, the scripted team 2; duel: the player who throws the first stone of end 1 1, the other 2). Legacy (and
  curling-1): both teams' n-th stones drew the same numbers (`default_rng([seed, end, n])`), so the team throwing
  later could read its coming error off the other team's stone and aim against it (the loophole the models used in
  darts). The duel is a pair of matches on the same seed with the first player swapped: the coin toss's result swaps
  with it, so the two players swap the streams and meet the same draws over the pair. The legacy records with throws
  no longer replay and are retired; the golden cases were re-recorded. Exploit probe and fairness:
  `docs/benchmarks/rng-duels-20261008.md` (a scripted team that aims against the other team's n-th error won 69 of
  100 matches under curling-1, 46 under curling-2). Fairness under curling-2 (the reference on both seats, seeds
  1-400 x both first orders, N = 800, the stage-4 computation in shards): first player +0.5 pp (95% CI +-3.46), seat
  A 0.0 pp (+-3.46): pass; the two orders of every seed are exact mirror images (the streams follow the role).

- **Duel, hammer in end 1**: a seeded coin toss (WCF R5(a); `core.rng` stream `coin_toss`) decides who throws the
  first stone of end 1: FIRST_PLAYER if it falls 0, else the other seat. Legacy: FIRST_PLAYER always threw first. The
  hammer is worth about 14 pp of win rate between the reference players, which failed the first-order fairness
  check; the toss falls 0 for the official seeds 1-3, so those configurations (and the golden records) are unchanged.
- **Match, the scripted team's reply**: it throws inside the player's action (the reply to `act` already holds its
  stones); legacy: after the review. A match that ended during a review (clock) would differ; none of the records does.
- **Observation**: the throws since your last one (`throws_since_your_last`, pure) instead of the legacy
  "since your last call" news queue; one PNG of two tiles (`house`, `hack`) instead of two PNGs.
- **Action**: `{"type": "throw", "speed", "angle", "spin"}` checked by the core's schema (numbers rounded to 6
  digits; `spin` exactly `ccw` / `cw`); the chess clocks ride along in the logged command (`clock_left_s`) for the tie
  rule. There is no `game throw` shortcut (core/game.py shortcuts take numbers only): `game act JSON`.
- **Start timeout**: in core 0.2.1 an incomplete match (no winner); legacy: a start forfeit, the present seat won.
  Core 0.2.2 (a duel seat that never starts loses) brings the legacy outcome back: the converted `nop-B` record
  then expects winner A (an intended rule change of the core, not of this sport).
- **Default seed of `match`**: `RCB_SEED` default 1 (legacy: the level's first official seed, 7101 / 7202).

## Pattern for duel_core sports

Curling and billiards share the legacy duel design: a pure simulator module (`curling.py`, `eightball.py`), a
`duel_core.py` with a `Duel` class (the match as a pure function of the seed, the first player and the commands, with
`play(seat, dec)`, `turn`, `done`, `winner`, `state_sha()`), and the generic `server_duel.py` + `sport.py` adapter
(validate, observation, spec, shot texts). To migrate such a sport:

1. `git mv` the simulator files and `duel_core.py` (and the single-player `Match` if the sport has one) into
   `sports/<sport>/`, **unchanged**. `server_duel.py`, `sport.py`, `replay.py`, `launch.py`, the metering copies, the
   prompts and the task sources are replaced by the core and are deleted (each sport had its own copies).
2. `plugin.py`: a `MatchBase` subclass that holds the `Duel` (or the single-player `Match`): `state_digest()` =
   `state_sha()` (this is what makes the legacy records replay bit-exactly), `apply()` = `play()`, `to_move()` =
   `turn`, `phase()` from `done`, `scores()` by side, `tiebreaks()` = the legacy winner rule split into named steps.
   Port `sport.py`'s validate into a `schema()` + a `SchemaLayer` (copy the clocks with `ctx_keys=("clock_left_s",)`
   if a legacy rule reads them, and apply that rule inside `apply()` so the state hash holds it as before), its
   observation into a pure `observe()` (no news queue: compute "since your last action" from the log) and its
   cameras into `cameras()` + `render_state()` + `Sport.scene()` (the legacy render.py's scene XML and camera poses).
   Clock and start forfeits are core decisions (`forfeit` rows): leave `forfeit()` at the default when the legacy
   server did not change the world on a forfeit, so the hash stays the legacy one.
3. Keep the legacy RNG draws where they are fair (moving them to `core.rng` changes every match); new randomness (here
   the coin toss) comes from `core.rng.stream`. But an execution draw shared by both players (the n-th stone of each
   team, the n-th shot of each player) is not fair: a player who acts later reads its own coming error off the
   opponent's. Give each player its own stream, keyed by its role in the pair of matches (curling-2, billiards keeps
   one draw per shot of the game, which only one player ever uses).
4. `golden/convert.py`: map each legacy command to the new command format, add the forfeit row from the raw
   episode's end row (the commands file has no forfeits), expected = manifest `final_sha`, scores (renamed to the new
   sides), the live winner, the number of commands. Check per-command hashes against `trace.json` too.
5. The reference player runs in the sim image for the checks (no SciPy there): numpy + Pillow only, and it reads its
   camera from the observation's tiles.
6. Fairness: a structural first-mover advantage (the hammer here, the break in 8-ball) fails the check; find what the
   rulebook says about who starts (a toss, a lag) and draw it from the seed, keeping the official seeds' order.
