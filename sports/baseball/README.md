# baseball: robot baseball by Unitree G1 humanoids

Five a side of the robot library's Unitree G1 (`bodies/unitree_g1`: real joint, speed and motor limits through the
library's servo, self-collision on; the players' robots walk on FALCON, the scripted team's on the platform's
runner) play baseball on Little League's diamond (bases 18.29 m, the fence 61 m; the
pitcher 6.5 m, by the pitch's flight time): the fielding side's pitcher, catcher, first baseman, shortstop and centre fielder (youth
gloves, a Dex3-1 throwing hand) against the batting side's lineup b1-b5 (the batter with a youth bat; the runners on
the bases are robots). Little League Majors rules over MLB's Official Baseball Rules 2026 (`rules.py`), the deviations
D1-D12 of `sport.toml`: two innings, a half-inning over at 3 outs, 5 runs, 32 pitches or 745 s of match time, up to 2 extra
innings each half begun with a runner on 2nd (Little League), then hits, then a lot. Revision `baseball-g1-4` (2026-10-22): the players' gains within the caps and feed-forward
torques, FALCON the players' walker, the batter, the pitcher and the catcher placed with their legs held, the catcher
crouched and forward, the support-based fall, the half-inning's time limit, slowdown 5, a power meter; `baseball-g1-3`
is the 5-a-side game (nine robot slots: five defence robots, four offence slots, the slots
not in the game parked); `baseball-g1-2` made the low level (the Engineer track) open robot control (a player's robots
on the library's OpenArbiter, AGILE an optional walking service, no skill); `baseball-g1-1` replaced the kinematic
swing rig.

| File | Part | What it is |
|---|---|---|
| `sport.toml` | declarations | rules and deviations, formats, modes, timing, observation, spec, tiebreaks, exploits, players |
| `plugin.py` | contract | `SPORT`: the action layers (high: `skills.py`; low: `lowcmd.py`, open robot control), the scene, the players |
| `match.py` | world, referee | the stages of a pitch, the robots' slots and placing, the rules engine's decisions acted on, the reviews between half-innings, observation, cameras, `apply` |
| `field.py` | world | the field's geometry (scaled diamond, plate, zone, boxes, fence, backstop, the infield, the play area; where fielders may stand: D11) |
| `robots.py`, `scene.py`, `scenery.py` | world | the nine G1 slots with the bat, gloves and hands; the MJCF and its contact bits; the park's looks (visual only) |
| `world.py`, `g1team.py` | world | MuJoCo stepping (2 ms physics, 20 ms control), the arbiters (a low-level player's: OpenArbiter), parked slots, the bat's slot, falls |
| `ball.py`, `hands.py` | world | the ball's flight and the bat's impulse; the gloves' catches and holds, the transfer to the throwing hand, its releases |
| `walkplan.py`, `navigate.py`, `waiting.py` | world | walk_plan, goal navigation and k0 queueing (the same in every G1 sport) |
| `referee.py`, `rules.py` | referee | the umpire: the world's physics as the rules engine's events (the pitch, the batted ball, the runners' bases, force, tag, contact, out of play, time); the rules engine (pure Python): counts, outs, runners, runs, the game |
| `skills.py`, `lowcmd.py`, `avoid.py` | actions | the high level's skills and their lowering; the low level's commands; walking around the other robots |
| `batting.py`, `throwing.py`, `fielding.py` | actions | the platform's swing, throws (the pitcher's and a fielder's, from the set position; the quick throw after fielding, `throwing.quick_throw`: the glove quick sling, aimed closed-loop, in the air or on one hop) and fielding moves (reach, crouch and scoop; calibrated tables) |
| `calibrate.py`, `poses.py` | developer tools | the CMA-ES calibrations in the world (`swings.json`, `throws.json`, `throws_fielder.json`; the quick throw's releases and the turf's hop, `throws_quick.json`; the open reference's tables, `lowlevel/reference/tables.json.gz`); the ready, set and crouch poses |
| `scripted.py`, `tactics.py` | official opponent | the match format's opponent (`scripted.make`): levels 1-2 peers (`PeerTeam`: the camera reference's sight, your interface; D13), level 3 the top level (`Privileged`: privileged; D14); their tactics; `screen/opponents.py` (strength, integrity, power, videos), `screen/ladder.py` (the levels' ladder), `screen/fit_sight.py` (the sight's fit) |
| `b9.py` | B9 | the upper-bound pitcher and batter (robot and mode rule 2); the match's pitch scatter (D9) |
| `skill_api.py` | contracts | the skills' contracts (`[modes.high]`; the low level implements `pitch` and `swing`) |
| `builtin_players.py`, `reference_check.py` | players | the camera-only reference (and the low level's oracle, `OpenReference`: its decisions as raw commands) and a random check player; tools/check stage 5's reference check (the reference with the cameras or the ball's true position) |
| `lowlevel/`, `seat/` | low level | the skill evaluator (an optional diagnostic) and its world (`practice_world.py`, simulator side), the reference and boundary skills, the hidden and public cases; the low seat's toolkit: the role models, robot-only physics (`seat/lib/robot_sim.py`), the manifest |
| `screen/` | step 4 | the model-free screening: the variants (`hooks.py`), their matches, results for `tools/screen/gates.py`, skill necessity |
| `grade.py` | reward fields | `evaluate(final)` |
| `tests/` | tests | the exploits, B9, the scatter, the glove (D7), stations and contact (D11, D12), the umpire's events, the slots; `rules.py` |

Known limitations (the internal screening notes): fielding does not pass
the skill-necessity gate (fielders at their stations catch line drives passively), and capabilities a2, a4 and b2 are
not kept (0/3, 1/3, 0/3 levels).
Stage 5's camera evidence is a registered model win (GPT-6.1 Sol, L1 3:1); the camera reference itself wins L1 2/5.

## The official levels and their ladder (baseball-g1-15, the unified level rule of 11-06)

Every sport with a platform opponent has exactly three official levels L1 < L2 < L3, no warm-up level, the hardest kept
as L3 and never the practice player (which stays a separate, non-official tier). Baseball had four (g1-14: L1-L3 the
peers, L4 privileged). g1-15 keeps the programs and renumbers them; nothing a level does changed:

| g1-15 | g1-14 | program (scripted.py) |
|---|---|---|
| L1 | L1 | PeerTeam, the lowest level (sight 3.0, 5 looks, 1.0 m/s) |
| L2 | L3 | PeerTeam (the camera reference's sight, 3 looks, 2.0 m/s) |
| L3 | L4 | Privileged: the true state and your commands (D14) |
| (dropped) | L2 | PeerTeam (sight 1.8, 4 looks, 1.5 m/s) |

Why g1-14's L2 went: the reference with the ball's true state won 24/40 against L1 and 0/40 against each of L2, L3
and L4 (precheck 11-06, seeds 1-40, g1-13 code, the same programs: the golden case replays identically), its share of
the runs 0.57, 0.42, 0.37 and 0.00; L2 and L3 were the two levels it could not tell apart (0.42 against 0.37, no
interval). The model evidence sits at g1-14's L3: Opus 5.5 lost 0:5, 11:12 and 5:6 to it (one match each at 1, 2 and 4
hours of preparation, 11-05), and GPT-6.1 Sol beat L1 3:1 (an earlier revision). Keeping L1 (a level a strong
program wins about half the time), g1-14's L3 (where the models now lose by a run or two) and the privileged top
level as the ceiling spreads the current models over the three; dropping L2 removes the one pair the reference could
not separate.

The truth reference against the new levels (precheck 11-06, seeds 1-40, reference bats first; g1-13 code, the same
programs): L1 24/40 (Wilson 95 % [0.45, 0.74], run share 0.57), L2 0/40 ([0, 0.09], 0.37), L3 0/40 ([0, 0.09], 0.00):
its wins fall with the level (L1 > L2 by wins, L2 > L3 by the share of runs). The practice player (mode strong) against
L3 (g1-14's L4): 76/80 (11-04, seeds 1-40, both batting orders; README "The practice player").

The ladder (screen/ladder.py; in process, the official opponent as the platform seat, a peer level on seat A at the
low level, seeds 9001-9024 fresh, seats and batting order alternated; old numbering in the run, renumbered here):

LADDER_TABLE

## Not in the seats' files: the official opponent and the practice player (BLACKBOX, 11-04)

`sport.toml` is in every seat's practice tree, so it says only what the platform's players see, how they act and their level (D13, D14, `[spec] opponent`). How they decide is here (README.md is never in the sim, the seat image or the practice tree: tools/sportlib.py NOT_IN_SIM).

### The levels' parameters (scripted.py SIGHT, NEED, LEVELS, RUNNER; `tests/test_opponents.py` checks them)

```toml
[formats.match.level_params]         # the parameter table (scripted.py SIGHT, NEED, LEVELS, run_speed_m_s: RUNNER's forward speed, the speed of its moves; every level's legs the same runner)
L1 = { sight_noise_px = 1.8, pitch_looks = 5, pitch_delay_s = 2.0, pitch_speeds_m_s = [8.0, 9.0], spots = "quadrants", chase = 0.0, aim_spread_m = 0.12, release_scatter = "D9", swing_time_err_s = 0.06, swing_height_err_m = 0.06, swings_at = [0.6, 0.4], learns = false, extra_bases = false, run_speed_m_s = 1.0, throw = "table" }
L2 = { sight_noise_px = 0.6, pitch_looks = 3, pitch_delay_s = 1.0, pitch_speeds_m_s = [8.5, 9.5, 10.5], spots = "edges", chase = 0.5, aim_spread_m = 0.04, release_scatter = "D9", swing_time_err_s = 0.003, swing_height_err_m = 0.006, swings_at = [0.95, 0.05], learns = true, extra_bases = true, run_speed_m_s = 2.0, throw = "quick" }
L3 = { sight = "truth", pitch_delay_s = 1.0, pitch_speeds_m_s = [8.5, 9.5, 10.5], spots = "edges", chase = 0.6, aim_spread_m = 0.0, release_scatter = "cancelled", swing_time_err_s = 0.0, swing_height_err_m = 0.0, swings_at = [1.0, 0.0], learns = true, extra_bases = true, run_speed_m_s = 2.5, reads_commands = true , throw = "quick" }
```

### Before 11-04: the seat-visible texts that described decisions

- D13: levels 1-3 of the official opponent are peers of a player (scripted.py PeerTeam), played as a platform seat ([platform_seat]: a program in a process of its own, sent the world after every step): they see what the camera reference sees and act through your interface. Sight: no image is drawn (the frame budget); a look every 50 ms at the ball as it was 20 ms before (as old as your images: 2 control steps, the camera latency; BP1): the ball's centre projected into the broadcast and centre-field cameras (their /spec poses and intrinsics), each image point moved by Gaussian noise of s x 0.6 px (s = 3.0, 1.8, 1.0 for levels 1, 2, 3), lost outside the image, when the ball is under 1.6 px across, or by chance (12 % per camera), then triangulated as the camera reference does (two rays that pass within 5 cm of each other in a pitch's flight, 15 cm after it; else, after the pitch, the broadcast ray's point on the ground), 1.3 cm high (the spot is the ball's lit top), 1 % of the looks off by N(0, 0.5 m) per axis; fitted to the camera reference's looks at pitches (6 matches, 1655 looks: seen 77 %, median error 1.0 / 0.3 / 1.5 cm; the model 78 %, 1.1 / 0.5 / 1.3 cm; screen/fit_sight.py); each level fits the ball's flight from its own looks. It reads the referee's information and its own robots' state, never your robots: a runner is where the referee's bases put it, the batter-runner assumed at 0.8 m/s along the line from the contact. Interface: every command through the players' low-level interface (the same schema and checks, taking effect at the next control step: D = 0), its robots on the players' open-control arbiter (gains within the caps, feed-forward torques); its glove's reach by its own inverse kinematics, sent as plans; its pitches, swings, catches and throws are the platform's calibrated motions computed in its own program (a player can compute its own with the toolkit's robot model and simulator). Its legs go to its walker by the open-control arbiter's walk, your path (at once: no blend, no stability gate), once the robot is steady: its pelvis tilted under 0.30 rad and turning slower than 1.0 rad/s for 3 control steps running (at most 1 s after it asked), bounds just above the runner's own standing posture (12 matches' 40 000 steps: tilt 0.21 rad median, 0.27 p95; turning 0.04 rad/s median, 0.79 p99; screen/handoff.py: the hand-offs waited 0.15 s median, 0.4 s p90). Exceptions (the user's decisions of 2026-10-22): its legs walk on the platform's runner (D6, the same for every level; the players have FALCON only), the runner's pelvis lowered to 0.55 m before a scoop's crouch (the runner's height input), and its batter, pitcher and catcher are placed with their legs held at their angles at the caps (no static torques fed forward: the stance its motions were calibrated in). The levels differ in sight (s), in the looks of a pitch they wait for before a swing or a catch (5, 4, 3, fewer when the pitch is near), in pitching (speeds, spots, aim spread), batting (timing and height errors, the share of strikes and of balls they swing at), base running, the fielders' throw (level 1 the calibrated side-arm throw; levels 2 and 3 the quick throw: a glove sling whose release and waist aim are chosen for a catch in the air or on one hop, the aim closed at the drive) and the speed their program moves its robots at ([formats.match] level_params; the legs are the same runner at every level)
- D14: level 4, the BOSS, is the strongest level and privileged, not a peer (scripted.py Boss), played as a platform seat as the levels are ([platform_seat]): it knows the ball's true state (position, velocity, spin) and every robot's, yours too, 2 control steps old as your images are (the camera latency); it reads your commands 2 control steps after they take effect: when your batter's latest joint rows, sent before its pitch, run on past it and turn the waist by 0.5 rad or more (a committed swing), it throws its chase pitch (low and away, under the zone), except at three balls, and after 2 such reads your batter did not swing at it no longer believes the read; its release scatter (D9) is drawn from its stream and cancelled, so its pitches and throws leave as aimed; its batter has no timing or height error and swings at every strike it reads and at no ball; it throws the quick throw; its legs walk on the platform's runner at 2.5 m/s forwards, 1.0 m/s sideways and 1.57 rad/s turning; it uses the platform's skills (its glove's reach by the platform's inverse kinematics, the runner's pelvis lowered before a scoop) unchecked by your interface, on the same open-control arbiter as yours (its legs handed to the runner as the levels' are, D13). Its physics are the levels': the same G1 model, limits and servo, the same power audit; no GPU-trained part in this release
- `[spec] opponent`: format match: the official opponent, a five-G1 team played by a platform seat (its program in a process of its own) at one of the levels 1-4 (each match's is in game spec): levels 1-3 are peers (D13): they see the ball as the camera reference sees it through the broadcast and centre-field cameras (L3 with the reference's measured error, L2 1.8 times and L1 3 times as much), read the referee's information and their own robots, never yours, and send every command through your low-level interface onto the same open-control arbiter; their legs are the platform's runner, which they move at L1 1.0, L2 1.5, L3 2.0 m/s; from level to level they pitch faster, nearer the zone's edges and more precisely, time and place their swings better and choose them better, and run the bases harder; level 4, the BOSS (D14), is privileged: the true state and your commands, 2 control steps old as your images are, no release scatter of its own, a batter without error, the runner at 2.5 m/s
- `[[exploits]] E6`: turning the batter's waist before the pitch and never swinging does not fool the BOSS for long: after 2 such reads whose pitch was not swung at it no longer believes them, and at three balls it throws a strike (D14)
- `[formats.match] boss_privileges`: the ball's true state and every robot's (yours too), 2 control steps old; your commands 2 control steps after they take effect: a committed swing before its pitch gets its chase pitch (not at three balls nor after 2 false reads); its release scatter (D9) cancelled: its pitches and throws leave as aimed; a batter without timing or height error that swings at every strike and at no ball; the platform's runner at 2.5 / 1.0 m/s, 1.57 rad/s; the platform's skills unchecked by your interface (its reach by the platform's inverse kinematics)

### The practice player: what it reads and how it plays

What it reads: mode strong its own side's ground truth of the ball (game.practice_truth: position, velocity, holder; truth_state) and the whitelisted state, no camera images: the pitch's flight from the true states (their fitted lift too) for its swings, its catcher's glove and its pitcher's aim correction, the batted ball for its runners; mode l1 the cameras (the two fixed ones for the pitch, the head cameras for a batted ball) and the whitelisted state. Both: pitches from a fitted table (strong: four spots along the zone's away edge, 51 % strikes to the reference, 49 % to the BOSS; l1: the zone's middle), swings from a recorded table (strong: refitted at 20 ms control steps from the ready pose, 41 of its 74 with the arms down early for low pitches, a contact of at least 8 m/s, at pitches up to 0.15 m outside the zone), its runners on its own leg policy at 50 Hz (strong: a runner advances only when forced and keeps off the free batted ball's way; l1: also when the batted ball is 0.6 base paths from the next base); it never fields a batted ball (its fielders keep off the base paths). Mode strong's act: 1.7 ms on average, at most 68 ms of one core (against the BOSS); 0 refused in the 80 matches, 0 faults.
