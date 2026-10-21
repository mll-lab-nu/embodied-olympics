# Robot baseball · Fixed opponent · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
The winner: more runs; level after the extra innings (not from the rulebook): more hits; then (last resort) a drawing of lots made from the match seed before the game; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect at a fixed delay after it arrives (`game spec`).
- Reviews: after every scoring unit, the world freezes for up to 600 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses).
- Your seat stays in the match until it ends, whether or not your own session is still running: programs you started keep playing.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands. Provided toolkit: the joint interface, an inverse-kinematics library, practice simulator, sim world, sim g1team, sim walkplan, sim waiting, sim navigate, sim avoid, sim hands, sim ball, sim field, sim fielding, sim robots, sim scene, sim scenery, sim lowcmd, bodies package, bodies limits, bodies servo, bodies selfcollision, bodies sources, bodies assembly, bodies hands, bodies control, arbiter, g1 package, g1 body, g1 declaration, falcon policy, falcon weights, falcon license, agile policy, agile weights, agile license, unitree policy, unitree policy config, unitree policy license, g1 kick, g1 model, g1 meshes, g1 meshes 25k and g1 license; nothing else.
- Control: one action in flight per robot. Exact command formats: `game spec`.
- What you see: your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.

## Practice and resources
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.

## Rules
- One inning (and at most three extra innings, each half starting with ghost runners on first and second); a half-inning ends at 3 outs or after 4 runs; still level: more hits, then the lot; the side that bats first (FIRST_PLAYER) is the visitors.
- Winner: more runs; level after the extra innings (not from the rulebook): more hits; then (last resort) a drawing of lots made from the match seed before the game.
- The pitcher has 15 s from its placing to release the ball (the pitch timer with the bases empty), else a ball; a pitch released with the pitcher's pelvis more than 0.6 m from the rubber is a ball (an illegal pitch; no balks)
- After every pitch the robots are placed for the next: the batter in the right-handed batter's box with its bat, the pitcher just behind the rubber with a new ball in its hand, the fielders at their side's stations (the default ones until the fielding side sets its own: align; where D11 allows)
- Only the batter-runner is a robot: the runners on base are ghost runners (shown, not robots): a hit moves every ghost runner as many bases as the batter-runner reached, a walk or a hit by pitch only the forced ones, an out none; ghost runners are never out (no force or tag on them, no double plays, sacrifice flies, steals, leads, tag-ups); no sliding.
- Four G1 field (the pitcher and three fielders, entities pitcher, fielder1-3) and one bats (entity batter); a backstop net stands in for the catcher; there is one batter robot a side (no batting order) and no substitutes; the five robots are the same five every half-inning: the side that bats commands robot `batter`, the side that fields the other four.
- Every release (a pitch, a fielder's throw) scatters the ball's direction once it has left the hand (20 ms after the release): its elevation and its heading each by 0.32 degree per m/s of its speed (sigma: 2.2 degrees at 7 m/s, 3.2 at 10 m/s; an estimate: the faster the arm, the less control), drawn from the side's own stream (sport rule 11: independent of the other side's, the same for a seat whichever side it plays)
- Full rules and every deviation from the MLB Official Baseball Rules (OBR): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign`

## The skill contract (legacy task)
## Your engineering task (Engineer track): your skill plays the match
On the Engineer track you are the robotics engineer: the platform does not give you the skill `pitch`, `swing` (the Athlete
track's action); you implement it yourself from your toolkit, and **the match is played with your implementation in the loop**:
your program decides when and where, your skill turns each decision into the robot's commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/pitch.py` (plus any files it needs in `/app/output/skill/`) with
  `pitch(speed, elevation, azimuth, *, state, spec) and swing(t, height, y, *, state, spec), both in this module -> one low-level command for that robot (walk | plan | release | walk_plan | reach | batch: the act body) or None; t is the match time of the contact (state t counts the same way)`. It may use numpy, mujoco, the toolkit under /opt/ro and /opt/robot and files inside /app/output/skill; module-level memory between calls of one run; state = your robot's observed state (the observation's robots entry) with t (s) and k (the control step a plan's k0 counts in); spec = the rule constants of /spec, skill_contract and toolkit (plugin.skill_spec; in the match also timing). It must be deterministic; time limits per call: load 60 s, pitch 60 s, swing 60 s.
- Toolkit: `/opt/ro/toolkit.toml` lists everything you are given (joint_interface, ik_library, practice_simulator, sim_world, sim_g1team, sim_walkplan, sim_waiting, sim_navigate, sim_avoid, sim_hands, sim_ball, sim_field, sim_fielding, sim_robots, sim_scene, sim_scenery, sim_lowcmd, bodies_package, bodies_limits, bodies_servo, bodies_selfcollision, bodies_sources, bodies_assembly, bodies_hands, bodies_control, arbiter, g1_package, g1_body, g1_declaration, falcon_policy, falcon_weights, falcon_license, agile_policy, agile_weights, agile_license, unitree_policy, unitree_policy_config, unitree_policy_license, g1_kick, g1_model, g1_meshes, g1_meshes_25k, g1_license); not given: pitch, swing, throw.
- Practice requests: `/opt/ro/practice.jsonl` (public; the evaluation uses hidden requests of the same kind).

### The skill in the loop
- To play `pitch`, `swing`, send it as an action: `game act '{"type": "pitch", ...}'` with the fields of `skill_contract`. The
  simulator calls your `pitch.py` in a sandbox of its own (a separate container: no network, no simulator files, a
  private copy of `/app/output/skill/`, the toolkit at the same paths as in your container) with `state` = your observation
  without images (`state["step"]` = the control step your call arrived) and `spec` (`skill_contract`, the toolkit, the
  robot's kinematics and limits, and `timing`), and applies the joint-level command your function returns.
- **Your skill's computation counts.** The world runs on while it computes (1 wall second = 1/S game seconds, S =
  `timing.slowdown`); its command takes effect at the first control step after it returns (the reply's
  `took_effect.step`; `t` counts from `state["step"]`). If it raises, times out, returns nothing or an invalid command,
  nothing happens: the reply's `skill.error` says why, `skill.status` shows the loaded version and any load error.
- If your module defines `step(*, state, spec)`, it is called every 2 control steps during
  the match (in the background, its compute counts the same way); a command it returns is applied when it returns.
- Joint-level commands that bypass the skill are refused (HTTP 409) for the pitcher and the batter while a pitch is on (stages ready and pitch: from the pitcher set with the ball until the pitch is decided; they move only by your pitch and swing then); your other robots, and every robot between pitches, take them at any time.
- The simulator loads your skill when the match starts and, at the start of every unit (a point), reloads it if its
  files changed: improve it between units (write each file completely, e.g. write and rename). Every call is logged
  with the sha256 of the files it ran (artifact `inloop_<seat>.jsonl`). Have `/app/output/skill/pitch.py` in place before you send
  `game start`.
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated container (no
  network, its own process): the API test (hidden requests: the success rate under the contract) and the competition
  test (our fixed reference strategy calls your `pitch`). The match itself is graded as before.
