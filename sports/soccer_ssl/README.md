# soccer_ssl: wheeled robot soccer 11 v 11 (RoboCup SSL Division A)

Twenty-two SSL robots after TIGERs Mannheim's v2020 design (`bodies/ssl_robot`) and an orange golf ball on the 12 x 9 m
Division A field. The game follows the Rules of the RoboCup Small Size League (Division A, rulebook of 2026-09-19,
github.com/RoboCup-SSL/ssl-rules commit 2ff4be0c) with the deviations S1-S21 declared in `sport.toml [[deviations]]`.
Two formats, `match` (one team against the scripted team) and `duel` (one program per team, as in real SSL), each on
the Athlete and the Engineer track, fresh and persistent. Players see what a real SSL team receives: SSL-Vision's
detection packets, the automatic referee's tracker frame and the game controller's message.

| task | format | seats |
|---|---|---|
| `soccer_ssl-match-athlete-standard` | `match` | A (the blue team's coach) against the scripted yellow team (official levels 1-3, L1 < L2 < L3, default 2); Athlete track, written on demand into `build/tasks/` (`python3 tools/generate.py ensure <task key>`), unranked |
| `soccer_ssl-duel-athlete-standard` | `duel` | A (blue) against B (yellow), one program per team; Athlete track, written on demand into `build/tasks/` (`python3 tools/generate.py ensure <task key>`), unranked |
| `soccer_ssl-{match,duel}-athlete-persistent-standard` | `match`, `duel` | the persistent releases (the seat's workspace carries over from match to match); Athlete track, written on demand into `build/tasks/` (`python3 tools/generate.py ensure <task key>`), unranked |
| `soccer_ssl-{match,duel}-engineer[-persistent]-standard` | `match`, `duel` | the Engineer track (action level `low`, `lowlevel_api.py`): the robots' radio in the SSL simulation protocol (`RobotControl`), no move skill; fresh and persistent |

## Tasks

The committed Tasks of this sport, all on the Engineer track, and the board each one is ranked on (README,
"The 18 sports"). An unranked variant plays the same way, but no board ranks it.

| Task (directory under `tasks/`) | Task key | Board |
|---|---|---|
| `soccer_ssl-duel-engineer-persistent-standard` | `soccer-ssl-duel-engineer-persistent` | Continual board |
| `soccer_ssl-duel-engineer-standard` | `soccer-ssl-duel-engineer` | Episodic board |
| `soccer_ssl-match-engineer-persistent-standard` | `soccer-ssl-match-engineer-persistent` | unranked variant |
| `soccer_ssl-match-engineer-standard` | `soccer-ssl-match-engineer` | unranked variant |

One match with the built-in reference player in every seat (Docker; machine and images: docs/QUICKSTART.md):

```bash
./eo run --task soccer-ssl-duel-engineer --entry oracle
```

A Continual series on a persistent Task: `./eo series` (tools/continual/README.md). Athlete-track Tasks
(the skill layer, unranked) are not committed; `python3 tools/generate.py ensure <task key>` writes one into
`build/tasks/` on demand.

## Rules and formats

- **Game.** Two halves of 300 s of playing time, a penalty shoot-out when level (its sudden death runs until one team
  leads after the same number of attempts; a fixture that allows a draw ends level at full time as a draw). An
  automatic referee and game controller run the game; after every stoppage the robots place the ball themselves
  (Division A, §5.2), with a 30 s limit.
- **Speed and contact.** Play has no speed limit. The referee calls a robot faster than 1.5 m/s in the STOP state
  (§8.4.3.2, after a 2 s grace) and a collision closing faster than 1.5 m/s (a crash, §8.4.2.3: the faster robot).
  Each is a foul; every third foul of a team is a yellow card (one robot fewer for 120 s of playing time); a third
  card while two yellow cards are active is red (one robot fewer for the rest of the match). When a yellow card has
  expired the platform brings the robot back for both teams alike, as the league's simulation controller does (S11):
  after the team has been short for 3 s, in a stop at once, otherwise once the ball is at least 2 m from the halfway
  line, on a free spot of the team's substitution area, one robot at a time. A red card's robot never returns.
- **Pushing** (§8.4.1.2) is not called by default, as in the league's automatic refereeing (the TIGERs AutoReferee
  ships its PushingDetector switched off, ER-Force's autoref has no pushing rule, and the game controller accepts an
  automatic call only when both propose it). Contact between robots falls under the crash rule. A match configuration
  can switch pushing calls on (`RCB_SSL_REFEREE_RULES=pushing=autoref`).
- **Ball placement** (§5.2) counts once SSL-Vision shows the ball at the position: a ball detection within 0.15 m of
  it in every frame delivered to the players for 0.2 s (at most one frame missed in a row), as the TIGERs AutoReferee
  judges it on its camera-tracked ball.
- **Own defense area** (§8.4.1). A field robot touching the ball while entirely inside its own defense area gives the
  other team a penalty kick (not while robots of both teams touch the ball or an opponent touches the defender, the
  TIGERs AutoReferee's exemptions); a robot whose centre is inside its own goal counts as inside. A field robot more
  than 20 mm inside (or inside its own goal) for more than 3 s of running play is called once per stay: the team's
  first call is a warning, every later one a yellow card (no foul, play goes on). Time while an opponent touches the
  robot does not count; stops, ball placement, free kicks and kick-offs before the ball is in play, penalties and the
  shoot-out are not judged. `RCB_SSL_REFEREE_RULES=defenders=touch` judges the touch only.
- **Penalty kick.** After the normal start the keeper's save (the ball turned by at least 90 degrees after its
  touch), the 10 s limit, a goal, the ball leaving the field and crashes end the kick. Ball moving backwards,
  excessive dribbling and ball speed are not called during a penalty, as no auto-referee proposes them in the PENALTY
  state. Positions (keeper on its goal line, the others 1 m behind the ball) are checked before the normal start only.
- **Ball holding** (§8.4.1.3; S1). Two robots of a team within 0.15 m of the ball for 1 s are called, except while an
  opponent touches the ball or has its centre within 0.30 m of it; the keeper with any part inside its own defense
  area is never one of the holders.
- **Possession.** Dribbling ends after 1 m (§8.4.1.8; only the carrier's own dribbling counts, the distance it is
  pushed by an opponent does not); a ball that moves less than 0.1 m for 5 s stops the game for no progress (force
  start, §8.1); in a stop every robot keeps 0.5 m from the ball, and robots still closer when the stop ends are moved
  away with one foul for their team (S1); the same team on the ball at two no-progress stops in a row gives the other
  team a free kick (S21). A held ball stays visible to SSL-Vision from the cameras in front of the holder (at most
  19.8 % of it inside the robot seen from above, §3.2.4). Tests: `tests/test_holding.py`.
- **Game controller message.** `gc` is what ssl-game-controller v3.20.2 sends: `next_command` only while a command is
  pending (stop, ball placement, kick-off or penalty preparation; in the shoot-out the next team's penalty);
  `current_action_time_remaining` (the free kick's 5 s, the kick-off's or penalty's 10 s, counting down and below 0
  while the game runs on under the same command; 10 s in a preparation; the placement's time left; 0 in a stop);
  `designated_position` only while a command is pending; `game_events` since the last running command (type,
  created_timestamp, the event's message with by_team, by_bot, location). Checked against the real game controller
  (`gc_v3_20_2_reference.json` in the tests' data directory).
- **Timing.** Real time (x1). Preparation 30 min on the Athlete track, 1 h on the Engineer track. Reviews of 300 s
  after goals (at most 8 reviewed) and 600 s at half time. Worst case 3600 s of game time (S18); a typical match runs
  1600-2200 s of game time (27-37 min).

All rule constants are in `sport.toml [spec]` (Engineer: `[spec_low]`); the tiebreaks in `[tiebreaks]`; the exploits
E1-E15 in `[[exploits]]`.

## Interface

- **Frames.** Commands and the observation are in your team's frame (you attack +x); `observation.frame.attack_sign`
  maps to the world frame. The ends change at half time.
- **Observation** (`sport.toml [observation]`, `[own_state]`). SSL-Vision's detection packets (`sim/vision.py`: per
  camera and frame, 66.7 Hz, 40 ms late, with the ER-Force simulator's RC2021 realism: noise, missed and false ball
  detections, occlusion, camera overlap; S2, `tests/test_vision.py`), the automatic referee's tracker, the game
  controller's message, the referee's information and the unit's events. Of your own robots only their radio feedback
  (dribbler, capacitor, armed kick, break beam, the command in force): their pose and velocity come from the
  detections like everything else (S14). No player images; the renderer draws the replay video only.
- **Athlete track** (`skill_api.py`, the single source of ranges, timing, feedback and failure handling). One command
  per robot (`entity` "0"-"10", "0" is the keeper): `move` (pose; optional arrival game time `t`, arrival velocity
  `v_end`, cruise limit `max_speed` 0.1-3 m/s, `avoid` circles `[x, y(, r)]` passed along their tangents), `kick`
  (speed, flat or chip, now or armed for a time: it fires when the ball blocks the break beam), `dribble` (bar speed),
  `substitute` (off: the robot handler; on is answered `automatic`), `batch` (up to 11 commands at one boundary). A
  command takes effect at the next 10 ms control step; the reply carries its status (`ok`, `late` with `eta`,
  `clipped`, `kicker_not_ready` with `wait_s`, ...). The platform does not slow robots down or steer them around
  others; `max_speed` and `avoid` are the move's options for that.
- **Engineer track** (`lowlevel_api.py`, deviation S19). An act is one `RobotControl` of the SSL simulation protocol
  (github.com/RoboCup-SSL/ssl-simulation-protocol) in protobuf JSON: per robot a `RobotCommand` with
  `move_command.local_velocity` (forward, left, angular), `kick_speed` / `kick_angle` (0 flat, > 0 chip at 45 deg) and
  `dribbler_speed` (rpm). As in the ER-Force simulator a RobotCommand is the robot's whole command (a field left out is
  off), `kick_speed > 0` keeps the kicker armed while the command is current, and a robot drops its command 0.1 s
  after the last one (it brakes to rest, event `base_timeout`). The base follows at the real limits (3 m/s,
  4.7 m/s^2, braking 5.9 m/s^2, jerk 235 m/s^3; 20 rad/s, 50 rad/s^2); larger values are held at them. The toolkit
  (`seat/toolkit.toml`) holds the batched training twin `seat/ssltwin` (torch, GPU or CPU; its `README.md`).
- **Scripted team** (format `match`): `opponents.ScriptedTeam(level, "yellow", rng)` plays as a player seat (its own
  process, its commands through the same `check_act` and `World.execute` as a player's, at the player's latency). It
  plays through the skills at both tracks.
- **Practice world** (`[devworld]`, `core/practice.py`): the match's world with public opponents only: `none` (the
  other team is off the field; place your robots and the ball with /set), `self` in the duel, and `practice_player`.

## Practice player and champion software

The practice player is TIGERs Mannheim's Sumatra (the AI of the RoboCup SSL Division A champions), run unmodified as a
black box (`practice_player/champion.py`, `[devworld.practice_player]`). It commands the other team of the practice
world from a player's observation (SSL-Vision, the game controller) at the Engineer level, ball placement and stop rules
included, at no more than real time on the seat's vCPU (up to 8; about 2.3 on average under full load). Sumatra plans
its own robots with TIGERs' entry for the v2020 robot and predicts the other team with this robot's limits (3.0 m/s,
4.7 m/s^2, braking 5.9 m/s^2). It runs from the image `ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra:0.1.0`
(recipe `tools/images/olympiad-ssl-sumatra/`: Sumatra's LICENSE, a NOTICE crediting TIGERs Mannheim and
THIRD_PARTY.md inside).

The same Sumatra is the held-out champion software of the match format (platform level 4, `opponents/sumatra.py`,
8 vCPU): never a task level and never offered to a seat. Matches against it run in
`ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra-native:0.1.0` (the same image plus the native layer);
`tools/continual/champion_task.py` writes its task (`tools/continual/README.md`, "Against the champion software").
The scripted coach `practice_player/coach.py` is a screening baseline only.

## Levels

The `match` format's scripted team plays at level 1, 2 or 3 (`RCB_LEVEL`, default 2); all three are official. They
differ only in their play (`opponents/__init__.py`): L1 reacts 0.4 s late, drives at most 1.5 m/s, sends its two
robots nearest the ball after it and never passes; L2 reacts 0.2 s late at 2.5 m/s, marks man to man with a double
press, passes and defends shots (planning keeper, wall); L3 adds no reaction delay, 3 m/s, tight marking and a blocker.

Ladder on fresh seeds 61101-61120 (`screen/ownstate_run.py`: whole matches through the plugin's match format,
SSL-Vision, own robots from vision, 2 x 300 s, the 10-goal end, no shoot-out so a level score is a draw; each pair in
both colours, the kick-off alternating with the seed). Share = (wins + draws / 2) / games, Wilson 95 %; margin = goals
per match of the first-named team, bootstrap 95 %:

| pair | games | W-D-L | share [95 %] | margin [95 %] |
|---|---|---|---|---|
| L2 vs L1 | 40 | 25-12-3 | 0.78 [0.62, 0.88] | +1.45 [+0.88, +2.05] |
| L3 vs L2 | 40 | 32-5-3 | 0.86 [0.72, 0.94] | +2.62 [+1.82, +3.45] |
| L3 vs L1 | 16 | 16-0-0 | 1.00 [0.81, 1.00] | +8.31 [+7.44, +9.19] |
| Engineer reference vs L1 | 20 | 20-0-0 | 1.00 [0.84, 1.00] | +9.95 [+9.85, +10.00] |
| Engineer reference vs L2 | 20 | 20-0-0 | 1.00 [0.84, 1.00] | +9.30 [+8.75, +9.75] |
| Engineer reference vs L3 | 20 | 20-0-0 | 1.00 [0.84, 1.00] | +3.85 [+3.20, +4.50] |

L2 beats L1 and L3 beats L2 with both intervals above an even share and a zero margin. The Engineer reference
(`builtin_players`, the Engineer oracle) wins every match at every level; its margin falls with the level (the 10-goal
end in 20, 14, 0 of 20) and the goals it concedes rise (0.05, 0.05, 1.05 a match).

The practice player in seat A on the served real-time path (`tools/ssl_tigers/run_game.py`, 12 vCPU; seeds
61101-61110, kick-off alternating, shoot-out played): vs L1 9-1-0 in regular time (58:7), vs L2 10-0-0 (35:2), vs L3
3-4-3 (16:17; 4 won and 6 lost with the shoot-outs). L3 and the practice player are about level.

## Files

| File | What it is |
|---|---|
| `sport.toml` | rulebook and deviations (S1-S21), `[body]` ssl_robot, formats, platform seat, `[devworld]` / `[package]` (the practice world), modes, timing, observation and `[own_state]`, rule constants (`[spec]`, `[spec_low]`), tiebreaks, exploits E1-E15, players, fairness, official and hidden seeds, tasks, capabilities, machine sizes |
| `plugin.py` | `SSLMatch` around `sim/world.py`: the skill layer (`SkillLayer`, schema from the contract), units (goal, half time, full time, each shoot-out kick), tiebreaks, observation, the practice hooks, the platform seat |
| `skill_api.py` | the Athlete track's skill contract: `move`, `kick`, `dribble`, `substitute`, `batch` (ranges, timing, feedback, control authority, failure handling) |
| `lowlevel_api.py` | the Engineer track's contract: one `RobotControl` per act, its parser, the robot handler's `substitute`, the robot's semantics and limits, the silence rule |
| `sim/` | the world: `division.py` (Division A and B parameters), `field.py`, `ball.py`, `world.py` (`World.execute`, own-state, truth and referee views, robot handler), `referee.py`, `vision.py` / `vision_proc.py` (SSL-Vision), `camera.py`, `frames.py`, `goal_chain.py` (each goal's touch chain), `stub_robot.py` |
| `opponents/` | the scripted levels (`__init__.py`: `ScriptedTeam`) and the champion software (`sumatra.py`, level 4) |
| `builtin_players.py` | the reference players (`ReferencePlayer`, the Engineer oracle via `BaseDriver`, `OwnTracker`) and the levels' shared behaviour |
| `practice_player/` | `champion.py` (TIGERs Sumatra behind its own bridge; never in the simulator or the seat), `coach.py` (screening baseline) |
| `grade.py` | reward fields: goals for and against, goal margin, fouls, cards per seat, the shoot-out, how the match ended |
| `seat/` | the Engineer toolkit: `toolkit.toml`, `ssltwin/` (the batched training twin and its parity check) |
| `golden/` | golden replays: `match-L2-s1-reference`, `duel-s1-A-reference` |
| `screen/` | screening scripts (ladder `ownstate_run.py`, `worldrun.py`, `champion_practice.py`, `practice_player_run.py`, drills, batch and diagnostic runners) |
| `diagnose.py` | capability diagnostics from a recorded match (analysis only, never in the match path) |
| `spectator_view.py` | the replay video's scene with robot numbers (spectators only) |
| `series_stats.py`, `retest.toml`, `retest_metrics.py` | the persistent series feed and the growth re-test |
| `seed_commitments.json`, `fullload.json` | public commitments of the hidden seeds; the full-load test rows |
| `tests/` | `test_plugin.py` (exploits, contract, B9 probe), `test_engineer.py` (the low level), `test_division_a.py` (Division A rules), `test_rules.py` / `test_field_ball.py` / `test_smoke.py` (shared referee logic on Division B's 9 x 6 m field, `sim/division.py`), `test_vision.py`, `test_holding.py`, `test_ownstate.py`, `test_champion.py`, `test_sumatra_level.py`, `test_practice_player.py`, `test_gpu_twin.py`, `test_native_*.py`, `test_platform_seat.py`, `test_specleak.py`, `test_wire_identity.py`, `test_players.py`, `test_diagnose.py` |

## Running the checks

```bash
python3 sports/soccer_ssl/tests/test_division_a.py        # in the sim image (mujoco, numpy): Division A's rules
python3 sports/soccer_ssl/tests/test_plugin.py            # the plugin (exploit tests)
python3 sports/soccer_ssl/tests/test_engineer.py          # the Engineer track's low level
PYTHON=python3.12 tools/check soccer_ssl --stages 1,2,3
python3 tools/golden.py replay soccer_ssl
MUJOCO_GL=egl python3 tools/play_local.py soccer_ssl --format match --level low --opponent-level 1 --out runs/ssl-match
```

An in-process match takes about 4 CPU minutes of world and draws about 14000 observations per seat, so stage 2 of
`tools/check` runs for hours. The `play_local.py` game (Engineer reference against L1) takes a few minutes. Matches
at x1 ran stably with 4 world vCPU, the fewest tested (`[machine]`).

## Revision history

- soccer_ssl-19a (2026-11-23): the practice player predicts the other team's robots with this robot's limits (3.0 m/s,
  4.7 m/s^2, braking 5.9 m/s^2); rules, world, observation and actions unchanged.
- soccer_ssl-19 (2026-11-21): the game controller's message follows ssl-game-controller v3.20.2; robots may not stay
  in their own defense area; penalty kicks judged as the league's auto-referees judge them; no ball holding while an
  opponent contests the ball or by the keeper in its own area; the shoot-out's sudden death runs until decided; the
  practice player's vision filter runs threaded.
- soccer_ssl-18 (2026-11-20): pushing is not called by default; ball placement counts once the cameras see the ball.
- soccer_ssl-17 (2026-11-20): a ball can no longer lodge inside a robot (ssl_robot ssl-5); robots come back after a
  card for every team alike (S11); a pushed carrier's travel does not count as dribbling.
- soccer_ssl-14 (2026-11-06): all three scripted levels official, L1 < L2 < L3; the practice player stays off the
  ladder.
- soccer_ssl-13 (2026-11-05): before the restart the referee checks a ball the robots left as it checks one it placed.
- soccer_ssl-12 (2026-11-04): own robots only through SSL-Vision (S14, `[own_state] default = "vision"`); seat
  toolkit 1.4.0.
- soccer_ssl-11d (2026-11-02): `[capabilities]` follows the release card's capability contract (declaration only).
- soccer_ssl-11c (2026-11-03): every goal's touch chain recorded (`sim/goal_chain.py`; data only).
- soccer_ssl-11b (2026-11-03): the seat's twin defaults to the match's 11 v 11 (toolkit 1.3.0).
- soccer_ssl-11a (2026-11-03): the Engineer tasks prepare 1 h.
- soccer_ssl-11 (2026-11-01): built-in teams' free kicks near the goal line play the ball back into the field; faster
  Engineer reference; placement interference timed over the whole team; keeper and short-handed play of L2 / L3.
- soccer_ssl-10a (2026-11-01): crashes and pushing judged as real matches judge them (both auto-referees).
- soccer_ssl-10 (2026-11-01): the Engineer command is the SSL simulation protocol's `RobotControl`; referee measures
  follow the TIGERs AutoReferee.
- soccer_ssl-9a (2026-10-28): a fixture that allows a draw ends a level match as a draw (S5); half-time review 600 s.
- soccer_ssl-9 (2026-10-28): no indefinite possession (a held ball stays visible; stop distance; repeated no-progress
  stops give a free kick, S21).
- soccer_ssl-8 (2026-10-26): robots accelerate at 4.7 and brake at 5.9 m/s^2 (ssl_robot ssl-3); L2 / L3 shot defence.
- soccer_ssl-7 (2026-10-26): the L2 / L3 keeper plans its save.
- soccer_ssl-6 (2026-10-25): command delay of one 10 ms step for every seat and the scripted team.
- soccer_ssl-5 (2026-10-25): `move` takes optional `max_speed` and `avoid`; the two 1.5 m/s rules stated in the contract.
- soccer_ssl-4 (2026-10-24): the scripted team under the player's timing.
- soccer_ssl-3 (2026-10-22): SSL-Vision detections, the tracker and the game controller message as the perception.
- soccer_ssl-2: Division A 11 v 11 the main configuration (robot ball placement).
