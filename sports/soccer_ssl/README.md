# soccer_ssl: wheeled robot soccer 11 v 11 (RoboCup SSL Division A)

Twenty-two SSL robots after TIGERs Mannheim's v2020 (`bodies/ssl_robot`) and an orange golf ball on the 12 x 9 m
Division A field, under the SSL rulebook of 2026-09-19 with the deviations S1-S21 of `sport.toml`. Two halves of 300 s
of playing time, a shoot-out when level, an automatic referee, and the robots' own ball placement after every stoppage
(Division A, §5.2). Two formats, `match` and `duel` (Division A 11 v 11, SSL-Vision, Athlete and Engineer tracks;
Chi 10-29).

**Archived preview formats.** The seven preview formats (`match_cam`, `duel_cam`: the overhead camera images;
`match_b`, `duel_b`, `team_b`: Division B 5 v 5, the last one a seat per robot with the team channel; `match_onboard`,
`duel_onboard`: each robot's own front camera with wheel odometry) were removed on 10-29. They live on the branch and
tag `archive/soccer_ssl-preview-formats` (main 984d5b065, the last commit with them); what they were and how to bring
them back: `review-notes/handoff/ssl_preview_archive.md`. `sim/division.py` still holds Division B's numbers: the
rule tests (`tests/test_rules.py` and others) are written on its 9 x 6 m field.

| task | format | seats |
|---|---|---|
| `soccer_ssl-match-wallclock-program-standard` | `match` (A) | A (the blue team's coach) against the scripted yellow team (levels 1-3: 1 warm-up, 2 and 3 official) |
| `soccer_ssl-duel-wallclock-program-standard` | `duel` (A) | A (blue) against B (yellow), one program per team as in real SSL |
| `soccer_ssl-{match,duel}-wallclock-program-persistent-standard` | `match`, `duel` (A) | the Series releases (the seat carries over) |
| `soccer_ssl-{match,duel}-wallclock-program-lowlevel[-persistent]-standard` | `match`, `duel` (A) | the Engineer track (action level `low`, `lowlevel_api.py`): the robots' radio in the SSL simulation protocol (RobotControl), no move skill; fresh and persistent |

Perception (soccer_ssl-3, Chi 10-22): Division A's main formats (match, duel; Athlete and Engineer) give the players
what real SSL teams receive: SSL-Vision's detection packets (`sim/vision.py`: per camera and frame, ~66.7 Hz, 40 ms late,
with the ER-Force simulator's RC2021 realism: noise, missed and false ball detections, occlusion, camera overlap), the
automatic referee's tracker frame and the game controller's Referee message (deviation S2; `tests/test_vision.py`).
No player images (the renderer draws the replay video only).

Practice world (`[devworld]`, core/practice.py): the match's world with public opponents only: `none` (the other
team is off the field: its robots are not built; place your robots and the ball with /set), in the duels `self`, and `practice_player`: the black-box
practice player (`[devworld.practice_player]`, since Chi 11-03 the default and only one): TIGERs Mannheim's Sumatra run unmodified as
a black box (`practice_player/champion.py`, its own container on the image ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra (tools/images/olympiad-ssl-sumatra: Sumatra's LICENSE, a NOTICE crediting TIGERs Mannheim and THIRD_PARTY.md inside), core/practice_player.py),
commanding the other team of the duel's world from a player's observation (SSL-Vision, the game controller) at the Engineer level,
ball placement and stop rules included; it runs no faster than real time and on the seat's vCPU (up to 8, about 2.3 on average
under full load, SSLCHAMP 11-03). The scripted coach (`practice_player/coach.py`) is a screening baseline only. The scripted levels are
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
| `practice_player/coach.py` | screening baseline | a camera-only coach of its own (no official code), never offered since Chi 11-03; `screen/practice_player_run.py` measures it, `tests/test_practice_player.py` |

## The interface in short

- **Frames.** Commands and the observation are in your team's frame (you attack +x); the camera images are in the
  world frame; `observation.frame.attack_sign` maps them (team = attack_sign x world for x, y). The ends change at half
  time.
- **Commands** (one per robot; `entity` = the robot's number, "0"-"10" in Division A, "0" is the keeper): `move` (pose; optional arrival game
  time `t` and arrival velocity `v_end`; optional cruise speed limit `max_speed`, 0.1-3 m/s, omitted: the robot's full
  3 m/s; optional `avoid`, circles `[x, y(, r)]` the robot goes around along their tangents: the player's own
  positions, the controller still reads no ball and no other robot), `kick` (speed, flat or chip, now or armed for a time: it fires when the ball
  blocks the robot's break beam), `dribble` (bar speed), `substitute` (off / on: the robot handler), `batch` (several
  robots at one boundary, up to 11 commands). A command takes effect at the next 10 ms control step; the reply carries its status
  (`ok`, `late` with the planned `eta`, `clipped`, `kicker_not_ready` with `wait_s` ...).
- **Speed and contact.** Play has no speed limit. The referee calls two speed rules, as the SSL automatic referee
  does: a robot faster than 1.5 m/s in the STOP state (§8.4.3.2, after a 2 s grace) and a collision closing faster
  than 1.5 m/s (a crash, §8.4.2.3: the faster robot). Each is a foul; every third foul of a team is a yellow card (one
  robot fewer for 120 s of playing time), a third card while two yellow cards are active is red (one robot fewer for
  the rest of the match). The platform does not slow robots down or steer them around other robots; `max_speed` and
  `avoid` are the move's options for that.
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
python3 tools/generate.py soccer_ssl && (cd tasks && harbor add --scan .)
```

Known gaps (report `soccer_ssl_plugin_zh.md`): `tools/check` stage 1 looks `[body]` up in `bodies/__init__.py BODIES`
only (ssl_robot is in `PLANAR`: a shared PR); a full
in-process match draws about 14000 observations per seat, so stage 2 runs for hours; the two teams' identical images
are drawn twice (a shared core PR could draw them once per step).
