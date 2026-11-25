# soccer_ssl: wheeled robot soccer 11 v 11 (RoboCup SSL Division A)

Twenty-two SSL robots after TIGERs Mannheim's v2020 (`bodies/ssl_robot`) and an orange golf ball on the 12 x 9 m
Division A field, under the SSL rulebook of 2026-09-19 with the deviations S1-S21 of `sport.toml`. Two halves of 300 s
of playing time, a shoot-out when level, an automatic referee, and the robots' own ball placement after every stoppage
(Division A, §5.2). Two formats, `match` and `duel` (Division A 11 v 11, SSL-Vision, Athlete and Engineer tracks;
10-29).

**Archived preview formats.** The seven preview formats (`match_cam`, `duel_cam`: the overhead camera images;
`match_b`, `duel_b`, `team_b`: Division B 5 v 5, the last one a seat per robot with the team channel; `match_onboard`,
`duel_onboard`: each robot's own front camera with wheel odometry) were removed on 10-29. They live on the branch and
tag `archive/soccer_ssl-preview-formats` (main 984d5b065, the last commit with them); what they were and how to bring
them back: internal design notes. `sim/division.py` still holds Division B's numbers: the
rule tests (`tests/test_rules.py` and others) are written on its 9 x 6 m field.

| task | format | seats |
|---|---|---|
| `soccer_ssl-match-athlete-standard` | `match` (A) | A (the blue team's coach) against the scripted yellow team (official levels 1-3, L1 < L2 < L3) |
| `soccer_ssl-duel-athlete-standard` | `duel` (A) | A (blue) against B (yellow), one program per team as in real SSL |
| `soccer_ssl-{match,duel}-athlete-persistent-standard` | `match`, `duel` (A) | the Series releases (the seat carries over) |
| `soccer_ssl-{match,duel}-engineer[-persistent]-standard` | `match`, `duel` (A) | the Engineer track (action level `low`, `lowlevel_api.py`): the robots' radio in the SSL simulation protocol (RobotControl), no move skill; fresh and persistent |

Perception (soccer_ssl-3, 10-22): Division A's main formats (match, duel; Athlete and Engineer) give the players
what real SSL teams receive: SSL-Vision's detection packets (`sim/vision.py`: per camera and frame, ~66.7 Hz, 40 ms late,
with the ER-Force simulator's RC2021 realism: noise, missed and false ball detections, occlusion, camera overlap), the
automatic referee's tracker frame and the game controller's Referee message (deviation S2; `tests/test_vision.py`).
No player images (the renderer draws the replay video only).

Practice world (`[devworld]`, core/practice.py): the match's world with public opponents only: `none` (the other
team is off the field: its robots are not built; place your robots and the ball with /set), in the duels `self`, and `practice_player`: the black-box
practice player (`[devworld.practice_player]`, since 11-03 the default and only one): TIGERs Mannheim's Sumatra run unmodified as
a black box (`practice_player/champion.py`, its own container on the image ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra (tools/images/olympiad-ssl-sumatra: Sumatra's LICENSE, a NOTICE crediting TIGERs Mannheim and THIRD_PARTY.md inside), core/practice_player.py),
commanding the other team of the duel's world from a player's observation (SSL-Vision, the game controller) at the Engineer level,
ball placement and stop rules included; it runs no faster than real time and on the seat's vCPU (up to 8, about 2.3 on average
under full load). Sumatra plans its own robots with TIGERs' entry for the v2020 robot our body copies and, since
soccer_ssl-19a, predicts the other team's robots with our robot's limits (3.0 m/s, 4.7 m/s^2, braking 5.9 m/s^2), as
TIGERs select the opponent's own entry in real matches; before, it kept the shipped selection (3.5 m/s^2) and took
the other team's keeper for slower than it is. The scripted coach (`practice_player/coach.py`) is a screening baseline only. The scripted levels are
official and never offered. Package 1 (open): the import boundary holds (`[package]`).

| File | Part of contract ② | What it is |
|---|---|---|
| `sport.toml` | declarations | rulebook and deviations (S1-S21; S3, S6, S17 archived with the previews), `[body]` ssl_robot, formats match and duel, `[devworld]` / `[package]` (the practice world), modes (`[modes.high]`: the skill API), timing (x10, reviews of 600 s), observation whitelist, rule constants (`[spec]`, `[spec_low]`), tiebreaks, exploits (E1-E15; E11 archived), players, fairness, official seeds, tasks, capabilities |
| `lowlevel_api.py` | actions of the low level (single source) | the Engineer track's contract: one `RobotControl` of the SSL simulation protocol per act (protobuf JSON; each robot's `RobotCommand`: `move_command.local_velocity` forward / left / angular, `kick_speed`, `kick_angle`, `dribbler_speed`), the parser (`parse`), the robot handler's `substitute`; the semantics of the ER-Force simulator's robot, the limits, the silence rule (= `[timing] failure_rule`), the feedback; `/spec control_contract` |
| `skill_api.py` | actions (single source) | the skill contract: `move(x, y, theta, t, v_end, max_speed, avoid)`, `kick(speed, mode, armed_for)`, `dribble(rpm)` as `SkillContract`s, the robot handler's `substitute(to)` and the `batch` envelope; ranges, timing, feedback, control authority, failure handling (P1-P6); the scripted team's interface |
| `plugin.py` | world, actions, referee, observation | `SSLMatch` around `sim/world.py` `World`; `SkillLayer` (schema generated from the contract; `check_act` for players and the scripted team alike); units (goal, half time, full time before a shoot-out, each shoot-out kick); tiebreaks; observation; the four overhead cameras (`sim/camera.py camera_defs()`) drawn from `scene()` and `render_state()` (the world 4 control steps ago) |
| `sim/` | world | division (the A / B parameters), field (even venue lighting), ball, world (`World.execute`, vision frames, own-state, truth and referee views, the robot handler), referee, frames, cameras, the stand-in robot |
| `grade.py` | reward fields | goals for and against, goal margin, fouls, cards per seat; the shoot-out; how the match ended |
| `tests/test_plugin.py` | exploit list | one test per `[[exploits]]` entry, the contract against the robot and the field, the B9 probe (`[modes] b9_test`) |
| `tests/test_engineer.py` | exploit list (E13, E14) | the low level: the contract against the robot and the plugin, the protocol message in both JSON namings and its refusals, the whole-command and armed-kick semantics, the real limits under random commands, a base controller blind to the ball and the others, the silence rule, the Engineer oracle |
| `tests/test_division_a.py` | world | Division A's rules: field, 11 robots, timings, no aimless kick, robot ball placement, goal substitution area |
| `tests/test_rules.py`, `test_field_ball.py`, `test_smoke.py` | world | line B's rule tests and smoke matches (Division B positions; the shared referee logic) |
| `builtin_players.py`, `opponents/` | built-in players | line D: the camera-only reference player; the scripted team `ScriptedTeam(level, team, rng)` |
| `practice_player/champion.py` | practice player | the practice opponent `practice_player`: TIGERs Sumatra behind its own bridge (no official code), never in the sim or the seat; `screen/champion_practice.py`, `tests/test_champion.py` |
| `practice_player/coach.py` | screening baseline | a camera-only coach of its own (no official code), never offered since 11-03; `screen/practice_player_run.py` measures it, `tests/test_practice_player.py` |

## Levels

The `match` format's scripted yellow team plays at level 1, 2 or 3 (`RCB_LEVEL`); all three are official since
soccer_ssl-14 (11-06; L1 was a warm-up level before). They differ only in their play (`opponents/__init__.py`):
L1 reacts 0.4 s late, drives at most 1.5 m/s, sends its two robots nearest the ball after it and never passes; L2 reacts
0.2 s late at 2.5 m/s, marks man to man with a double press, passes and defends shots (planning keeper, wall); L3 adds
no reaction delay, 3 m/s, tight marking and a blocker. The practice player (TIGERs Sumatra) is no level a seat meets.

Ladder (11-06; fresh seeds 61101-61120; `screen/ownstate_run.py`: whole matches through the plugin's match format,
SSL-Vision, own robots from vision as in the release, 2 x 300 s, the 10-goal end, no shoot-out so a level score is a
draw; each pair in both colours, the kick-off alternating with the seed). Share = (wins + draws / 2) / games, Wilson
95 %; margin = goals per match of the first-named team, bootstrap 95 %:

| pair | games | W-D-L | share [95 %] | margin [95 %] |
|---|---|---|---|---|
| L2 vs L1 | 40 | 25-12-3 | 0.78 [0.62, 0.88] | +1.45 [+0.88, +2.05] |
| L3 vs L2 | 40 | 32-5-3 | 0.86 [0.72, 0.94] | +2.62 [+1.82, +3.45] |
| L3 vs L1 | 16 | 16-0-0 | 1.00 [0.81, 1.00] | +8.31 [+7.44, +9.19] |
| Engineer reference vs L1 | 20 | 20-0-0 | 1.00 [0.84, 1.00] | +9.95 [+9.85, +10.00] |
| Engineer reference vs L2 | 20 | 20-0-0 | 1.00 [0.84, 1.00] | +9.30 [+8.75, +9.75] |
| Engineer reference vs L3 | 20 | 20-0-0 | 1.00 [0.84, 1.00] | +3.85 [+3.20, +4.50] |

L2 beats L1 and L3 beats L2 with both intervals above an even share and above a zero margin; L1 is the weakest level
but plays real matches (it drew 12 and won 3 of its 40 against L2). The Engineer reference (`builtin_players`,
the Engineer track's oracle, `ref_low`) wins every match at every level, so its win rate cannot fall; its margin does
(+9.95, +9.30, +3.85 goals a match; the 10-goal end in 20, 14, 0 of 20) and the goals it
concedes rise (0.05, 0.05, 1.05).
The practice player (TIGERs Sumatra, `[devworld.practice_player]`; here in seat A on the served real-time path, `tools/ssl_tigers/run_game.py`, 12 vCPU; seeds 61101-61110, kick-off alternating, the shoot-out played): vs L1 9-1-0 in regular time (58:7, the draw won on penalties), vs L2 10-0-0 (35:2), vs L3 3-4-3 (16:17; 4 won and 6 lost with the shoot-outs). L3 and the practice player are about level (as in the 11-01 measurement on soccer_ssl-10: 8-4-4); the practice player is no official level and never meets a seat officially.

## The interface in short

- **Frames.** Commands and the observation are in your team's frame (you attack +x); the camera images are in the
  world frame; `observation.frame.attack_sign` maps them (team = attack_sign x world for x, y). The ends change at half
  time.
- **Commands** (one per robot; `entity` = the robot's number, "0"-"10" in Division A, "0" is the keeper): `move` (pose; optional arrival game
  time `t` and arrival velocity `v_end`; optional cruise speed limit `max_speed`, 0.1-3 m/s, omitted: the robot's full
  3 m/s; optional `avoid`, circles `[x, y(, r)]` the robot goes around along their tangents: the player's own
  positions, the controller still reads no ball and no other robot), `kick` (speed, flat or chip, now or armed for a time: it fires when the ball
  blocks the robot's break beam), `dribble` (bar speed), `substitute` (off: the robot handler; on is answered `automatic`: robots come back by the platform, below), `batch` (several
  robots at one boundary, up to 11 commands). A command takes effect at the next 10 ms control step; the reply carries its status
  (`ok`, `late` with the planned `eta`, `clipped`, `kicker_not_ready` with `wait_s` ...).
- **Speed and contact.** Play has no speed limit. The referee calls two speed rules, as the SSL automatic referee
  does: a robot faster than 1.5 m/s in the STOP state (§8.4.3.2, after a 2 s grace) and a collision closing faster
  than 1.5 m/s (a crash, §8.4.2.3: the faster robot). Each is a foul; every third foul of a team is a yellow card (one
  robot fewer for 120 s of playing time), a third card while two yellow cards are active is red (one robot fewer for
  the rest of the match). When a yellow card has expired the platform brings the team's robot back, for both teams
  alike, as the league's simulation controller does (soccer_ssl-17, S11): after the team has been short for 3 s, in a
  stop at once, otherwise once the ball is at least 2 m from the halfway line, on a free spot of the team's
  substitution area by the halfway line, one robot at a time; a red card's robot never returns. Before, only the
  robot handler's `substitute` (on) brought a robot back, at once, so the scripted levels and the practice player
  (no robot handler) lost a robot for the rest of the match with every card the referee served. The platform does
  not slow robots down or steer them around other robots; `max_speed` and `avoid` are the move's options for that.
- **Pushing (soccer_ssl-18).** Pushing an opponent (§8.4.1.2) is not called, as in the league's automatic
  refereeing: the TIGERs AutoReferee ships its PushingDetector switched off, ER-Force's autoref has no pushing rule,
  and the game controller accepts an automatic call only when both propose it (human referees called 0-2 pushes per
  RoboCup in 2022-2025). Contact between robots is governed by the crash rule above. Distance a ball carrier is pushed
  by an opponent does not count towards its excessive dribbling (§8.4.1.8): only the carrier's own dribbling does
  (S1, since soccer_ssl-17; up to soccer_ssl-14 a carrier pushed 1 m from behind was called for dribbling). A match
  configuration can switch pushing calls on (`RCB_SSL_REFEREE_RULES=pushing=autoref`: the PushingDetector, the
  robot whose opponent it moved more than 0.2 m away from itself, or into its own defense area; a stopping foul);
  soccer_ssl-17 did so by default.
- **Ball placement on the cameras' ball (soccer_ssl-18).** A robot ball placement (§5.2) counts only once SSL-Vision
  shows the ball at the position: a ball detection within 0.15 m of it in every frame delivered to the players for
  0.2 s (at most one frame missed in a row), as the TIGERs AutoReferee judges the placement on its camera-tracked
  ball. A ball hidden under the placer's body does not count; the placement goes on, with the 30 s limit unchanged.
  Before, the true ball decided, and a free kick could begin before any team saw the ball at the kick point.
- **Own defense area (soccer_ssl-19).** Robots other than the keeper must stay out of their own defense area (§8.4.1
  Multiple Defenders: "best-effort to fully stay outside"; an infraction is unsporting behaviour, §8.3). Touching the
  ball while entirely inside gives the other team a penalty kick, as both auto-referees judge it (not while robots of
  both teams touch the ball or an opponent touches the defender: the TIGERs AutoReferee's exemptions); a robot whose
  centre is inside its own goal counts as inside. The scripted levels and the reference team drive a field robot
  out after 1 s in their own area. Staying is judged too: a field robot more than 20 mm inside (or inside its
  own goal) for more than 3 s of running play is called, the team's first call a warning, every later one a yellow
  card (no foul, the game goes on), each robot once per stay: it is called again only after it has left the area and
  come back and stayed 3 s again; time while an opponent touches the robot does not count, and stops, ball
  placement, free kicks and kick-offs before the ball is in play, penalties and the shoot-out are not judged (robots
  reposition then: TIGERs Sumatra crosses its own area in stops for up to 4.6 s; its longest stay in running play in
  15 recorded games was 2.1 s, so it is never called). Up to soccer_ssl-18 only the touch was called, and a program
  kept six robots on its own goal line for whole matches. `RCB_SSL_REFEREE_RULES=defenders=touch` keeps the old judgement.
- **Penalty kick (soccer_ssl-19).** After the normal start a penalty kick is judged as the league's automatic
  refereeing judges it: the keeper's save (the ball turned by at least 90 degrees after the keeper's touch), the 10 s
  limit, a goal, the ball leaving the field and crashes end it. The ball moving backwards, excessive dribbling and the
  ball speed are not called during a penalty: no auto-referee proposes them in the PENALTY state (the TIGERs
  AutoReferee runs its dribbling and ball-speed detectors in RUNNING only, and its game state stays PENALTY for the
  whole kick). The positions (keeper on its goal line, the others 1 m behind the ball) are checked before the normal
  start only, as the game controller does. Up to soccer_ssl-18 the ball moving back more than 5 cm, a dribble over
  1 m and a kick over 6.5 m/s each ended the kick; in the 2023-26 Division A logs the kickers that scored dribbled
  2.4-5.3 m first.
- **Ball holding (soccer_ssl-19).** Two robots of a team within 0.15 m of the ball for 1 s are called for ball
  holding (§8.4.1.3 "Robots must not surround the ball to prevent access by others"; S1), but not while an opponent
  touches the ball or has its centre within 0.30 m of it (it is contesting the ball), and the keeper with any part of
  it inside its own defense area is never one of the holders. The league's automatic refereeing does not call ball
  holding (it is the human referee's call), and real TIGERs Mannheim drew none in 23 team-games in 2023-26. Up to
  soccer_ssl-18 an attacker pressing the ball between two defenders side by side earned a foul against them.
- **The game controller's message (soccer_ssl-19).** `gc` is what ssl-game-controller v3.20.2 sends: `next_command`
  only while a command is pending (stop, ball placement, kick-off or penalty preparation; in the shoot-out the next
  team's penalty), `current_action_time_remaining` the free kick's 5 s, the kick-off's or penalty's 10 s, counting
  down (and below 0 while the game runs on under the same command), 10 s in a preparation, the placement's time left,
  0 in a stop; `designated_position` only while a command is pending; `game_events` the game controller's game
  events since the last running command (type,
  created_timestamp, the event's own message with by_team, by_bot, location). Up to soccer_ssl-18 the last free kick
  stayed the next command through the shoot-out, the action time was 0 and the Sumatra bridges dropped the game
  events, so the practice player (TIGERs Sumatra) never took its shoot-out kicks, never delayed a free kick and never
  held a goal shot after its own non-stopping foul (§7).
- **Possession (soccer_ssl-9).** Nobody may sit on the ball. Dribbling ends after 1 m (§8.4.1.8); a ball that moves
  less than 0.1 m for 5 s stops the game for no progress (force start, §8.1); in the stop every robot keeps 0.5 m
  from the ball, and robots still closer when the stop ends are moved away by the robot handler with one foul for
  their team (S1); the same team on the ball at two no-progress stops in a row gives the other team a free kick
  (S21). A held ball stays visible to SSL-Vision from the cameras in front of the holder (at most 19.8 % of it inside
  the robot seen from above, §3.2.4). Tests: `tests/test_holding.py`.
- **Observation.** SSL-Vision's detection packets (66.7 Hz, 40 ms late, RC2021 noise), the automatic referee's
  tracker, the game controller's message; your robots' radio feedback only (dribbler, capacitor, armed kick, break
  beam, the command in force; since soccer_ssl-12 NO pose and NO velocity: your robots are in the detections as
  everything else, S14, `sport.toml [own_state]`; the built-in teams track them with `builtin_players.OwnTracker`);
  the referee's information; the unit's events. No ball, robot or opponent coordinates outside the detections and the
  tracker.
- **The Engineer track** (action level `low`, `lowlevel_api.py`, deviation S19, soccer_ssl-10): no `move`. An act is
  one `RobotControl` of the SSL simulation protocol (github.com/RoboCup-SSL/ssl-simulation-protocol) in protobuf JSON,
  as a team's software sends it to the league's simulators: per robot a `RobotCommand` with
  `move_command.local_velocity` (forward, left, angular in its own frame), `kick_speed` / `kick_angle` (0 flat, > 0
  chip at 45 deg) and `dribbler_speed` (rpm). As in the ER-Force simulator's robot a RobotCommand is the robot's whole
  command (a field left out is off), `kick_speed > 0` keeps the kicker armed while the command is current, and a robot
  drops its command 0.1 s after the last one (it brakes to rest, `base_timeout`; dribbler off, kicker disarmed). The
  base follows at the real limits (3 m/s, 4.7 m/s^2, braking 5.9 m/s^2, jerk 235 m/s^3; 20 rad/s, 50 rad/s^2); values
  beyond them are held at them. The robot handler's `substitute` stays its own request. The scripted levels still play
  through the skills inside the world. The oracle is the reference's decisions as RobotCommands, its moves lowered by
  `builtin_players.BaseDriver` (`LowLevel`; worldrun variant `reference_low`).
- **The scripted team** (match format) is line D's `opponents.ScriptedTeam(level, "yellow", rng)`, called every
  control step with `World.truth_view("yellow")`; its act bodies pass the same `check_act` and `World.execute` as a
  player's. Without `opponents/` the plugin falls back to `Placeholder` (a keeper and a ball chaser; not a level).

## Run

```bash
python3 sports/soccer_ssl/tests/test_division_a.py        # in the sim image (mujoco, numpy): Division A's rules
python3 sports/soccer_ssl/tests/test_plugin.py            # the plugin (exploit tests)
python3 sports/soccer_ssl/tests/test_engineer.py          # the Engineer track's low level
PYTHON=python3.12 tools/check soccer_ssl --stages 1,2,3
MUJOCO_GL=osmesa python3 tools/play_local.py soccer_ssl --format match --level low --opponent-level 1 --out runs/ssl-match   # Engineer reference v level 1, in process (minutes)
python3 tools/generate.py soccer_ssl && (cd tasks && harbor add --scan .)
```

Known gaps: `tools/check` stage 1 looks `[body]` up in `bodies/__init__.py BODIES`
only (ssl_robot is in `PLANAR`: a shared PR); a full
in-process match draws about 14000 observations per seat, so stage 2 runs for hours; the two teams' identical images
are drawn twice (a shared core PR could draw them once per step).
