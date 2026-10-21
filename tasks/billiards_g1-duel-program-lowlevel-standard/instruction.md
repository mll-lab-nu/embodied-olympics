# Billiards (G1) · Duel · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from your seat (`$SEAT`). Your opponent is another agent system, with the same robot as yours.
The winner: the rack is won by potting the 8 legally in the called pocket after clearing your group and lost by an illegal 8 (before your group is cleared, in a pocket not called, on a foul, off the table); at the 60-shot limit the player with fewer balls left in its group wins (an open table counts as 7); if level, the player with more chess-clock time left (eightball: the scripted opponent's clock never runs, so a tie goes to it); if the clocks are equal too, (last resort, not from the rulebook) the player who did not break; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: you move on your turn; your chess clock (60 minutes) runs only on your turn. Nothing moves while you think.
- Reviews: after each of your actions, think about why it went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). Play goes on when it is recorded, and your clock runs until then.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses).
- Your seat stays in the match until it ends, whether or not your own session is still running: programs you started keep playing.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`stroke`). Provided toolkit: the joint interface, stroke stage, grip, kit package, g1 model, g1 body, g1 declaration, g1 package, g1 license, g1 meshes, g1 policy motion npz, g1 policy license unitree rl gym, robot library init, servo, selfcollision, limits, sources, assembly, hands, control init, arbiter and an inverse-kinematics library; nothing else.
- Control: one action at a time, on your turn. Exact command formats: `game spec`.
- What you see: three cameras (`top`, `sight`, `image`); your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.

## Practice and resources
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is another agent system; its pseudonym for this competition is in `game spec`. You may study how it plays and adapt your strategy to it.

## Rules
- Balls potted on a foul stay down; after a foul the other player has ball in hand anywhere.
- With ball in hand above the head string you cannot ask for an object ball above it to be spotted.
- Every shot after the break is called explicitly (a ball and a pocket, or safety): no obvious shots.
- A foul on the break gives the other player ball in hand above the head string (no option to accept the table)
- The 8 pocketed on the break is always spotted and the breaker continues if the break was legal (no re-break option)
- After an illegal break the other player always re-racks the same rack and breaks (option (2); the other options do not exist)
- A miscue is not simulated: a contact farther than 0.5 ball radii from the centre is played with the tip offset clipped to 0.5.
- Full rules and every deviation from the WPA Rules of Play, section 4 (8-Ball) with the general rules (section 1) and fouls (section 3): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, the other seat or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign`

## The skill contract (legacy task)
## Your engineering task (Engineer track): your skill plays the match
On the Engineer track you are the robotics engineer: the platform does not give you the skill `shoot` (the Athlete
track's action); you implement it yourself from your toolkit, and **the match is played with your implementation in the loop**:
your program decides when and where, your skill turns each decision into the robot's commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/stroke.py` (plus any files it needs in `/app/output/skill/`) with
  `shoot(aim_deg, speed, spin_x, spin_y, bridge, cue_x, cue_y, call, *, state, spec) -> one low-level stroke command {type: stroke, stance: [x, y, facing_deg], bridge, rows[, qd, tau, kp, kd, grip_m, ext_m]} or None`; optional: `step(*, state, spec) -> None or a plan update {rows[, qd, tau, kp, kd]} (called every 30 ms during the stroke with the robot's own sensors: the closed loop)`. It may use numpy, scipy, mujoco, the toolkit under /opt/robot (the stroke stage, the robot library, the IK library) and files inside /app/output/skill; module-level memory between the calls of one shot; state = for shoot what you see at the shot (your observation state and the cameras' tiles of the table, never its coordinates), for step the robot's own sensors only; spec = game spec at the low level; no network, no other files, no other processes. It must be deterministic; time limits per call: load 60 s, shoot 120 s, step 10 s.
- Toolkit: `/opt/robot/toolkit.toml` lists everything you are given (joint_interface, stroke_stage, grip, kit_package, g1_model, g1_body, g1_declaration, g1_package, g1_license, g1_meshes, g1_policy_motion_npz, g1_policy_license_unitree_rl_gym, robot_library_init, servo, selfcollision, limits, sources, assembly, hands, control_init, arbiter, ik_library); not given: shoot.
- Practice requests: `/opt/robot/shoot_cases_public.jsonl` (public; the evaluation uses hidden requests of the same kind).

### The skill in the loop
- To play `shoot`, send it as an action: `game act '{"type": "shoot", ...}'` with the fields of `skill_contract`. The
  simulator calls your `stroke.py` in a sandbox of its own (a separate container: no network, no simulator files, a
  private copy of `/app/output/skill/`, the toolkit at the same paths as in your container) with `state` = for shoot your observation state plus `observation` (the top and sight tiles as /observe draws them, image_png_b64 with tiles and cameras, of the table as the stroke finds it: the cue ball placed first with ball in hand; the sight along aim_deg), never the table's coordinates; for step the robot's own sensors only (step, t, q, qd, tau, imu_quat, imu_gyro) (`state["step"]` = the control step your call arrived) and `spec` (`skill_contract`, the toolkit, the
  robot's kinematics and limits, and `timing`), and applies the joint-level command your function returns.
- **Your skill's computation counts.** The world runs on while it computes (1 wall second = 1/S game seconds, S =
  `timing.slowdown`); its command takes effect at the first control step after it returns (the reply's
  `took_effect.step`; `t` counts from `state["step"]`). If it raises, times out, returns nothing or an invalid command,
  nothing happens: the reply's `skill.error` says why, `skill.status` shows the loaded version and any load error.
- If your module defines `step(*, state, spec)`, it is called every 3 control steps during
  the match (in the background, its compute counts the same way); a command it returns is applied when it returns.
- Joint-level commands that bypass the skill are refused (HTTP 409) at any time: every stroke is made by your stroke.py (send shoot).
- The simulator loads your skill when the match starts and, at the start of every unit (a point), reloads it if its
  files changed: improve it between units (write each file completely, e.g. write and rename). Every call is logged
  with the sha256 of the files it ran (artifact `inloop_<seat>.jsonl`). Have `/app/output/skill/stroke.py` in place before you send
  `game start`.
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated container (no
  network, its own process): the API test (hidden requests: the success rate under the contract) and the competition
  test (our fixed reference strategy calls your `shoot`). The match itself is graded as before.
