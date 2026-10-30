# Javelin throw · Fixed opponent · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
The winner: the better best mark wins; if equal, the second best mark, then the third best and so on (TR 25.22); if every mark is equal, a drawing of lots from the match seed decides (last resort, not from the rulebook). In the single format you are compared with the best of the scripted robots in the same way; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect at the next 10 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 300 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes as long as its rules take of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`handback`, `plan`, `stance`, `walk`). Provided toolkit: the joint interface, your robot's model, thrower model, g1 model, g1 body, g1 unitree walk, g1 walker params unitree, g1 walker params falcon, g1 walker params agile, g1 declaration, g1 falcon, g1 agile, g1 kick, g1 package, g1 license, g1 meshes, g1 meshes 25k, g1 policy license falcon, g1 policy license agile, g1 policy agile g1 velocity height npz, g1 policy license unitree rl gym, g1 policy falcon g1 29dof npz, g1 policy g1 deploy mujoco yaml, g1 policy motion npz, robot library init, servo, selfcollision, limits, sources, assembly, hands, control init, arbiter and an inverse-kinematics library; nothing else.
- Control: control step 10 ms; one action in flight per robot. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.1 s of wall time) after it arrives.
- What you see: two cameras (`behind`, `side`), 640×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step.

## Practice and resources
- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own programs.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L3, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect at the next control step after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): every level: the seven scripted athletes throw fixed open-loop joint plans through the same world (same robot, wind and scatter, D5) between your trials; they observe nothing and never react (they do not even read the wind), so they have no action latency or observation to compare with yours.

## Rules
- Winner: the better best mark wins; if equal, the second best mark, then the third best and so on (TR 25.22); if every mark is equal, a drawing of lots from the match seed decides (last resort, not from the rulebook). In the single format you are compared with the best of the scripted robots in the same way.
- The wind changes once per round and is the same for every athlete of the round (identical conditions within a round)
- Single format: the final is filled with 7 scripted robots of one level (they throw through the same world: same robot, wind and scatter)
- A complete tie (every mark equal) is not shared (the rulebook declares a tie): a drawing of lots from the match seed decides (last resort)
- Each trial is played in real time at 1/slowdown of real speed (your thinking costs game time); the 1-minute limit counts game time from the whistle (trial_cap_s): a trial without a release by then is a failure.
- The throw over the shoulder, measured on the robot: as the hand lets go, the origin of right_wrist_yaw_link (the throwing hand's wrist) is at least as high as the origin of right_shoulder_pitch_link (the throwing shoulder); slinging and hurling are not otherwise judged.
- Every athlete throws the 500 g javelin of the under-18 women (the lightest of the rulebook; 2.00-2.10 m long, its centre of mass 0.78-0.88 m from the tip): the G1 (35 kg) weighs about 40 % of a senior thrower, and 40 % of the men's 800 g is 320 g. Its pitch inertia and centre of pressure are the men's javelin's (0.42 kg m^2, 0.255 m behind the centre of mass) scaled by mass x length^2 and by length.
- Full rules and every deviation from the World Athletics Book C - C2.1 Technical Rules (Javelin Throw: TR 25, 32, 38): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · your robot's model: `/opt/robot/robot_only.xml` · your toolkit: `/opt/robot/toolkit.toml`

## The skill contract (legacy task)
## Your engineering task (Engineer track): your skill plays the match
On the Engineer track you are the robotics engineer: the platform does not give you the skill `throw` (the Athlete
track's action); you implement it yourself from your toolkit, and **the match is played with your implementation in the loop**:
your program decides when and where, your skill turns each decision into the robot's commands.

- Skill API: the contract (request ranges, what is measured, the tolerances, success) is `skill_contract` in `game spec`.
- Deliverable: `/app/output/skill/throw.py` (plus any files it needs in `/app/output/skill/`) with
  `throw(speed, angle, heading, *, state, spec) -> one joint-level command (stance | plan | walk | handback) or None`; optional: `step(*, state, spec) -> a command or None (called every 20 ms after throw until the trial ends: the next part of a plan, corrections, a run-up)`. It may use numpy, mujoco, the toolkit under /opt/robot (the models, meshes, the IK library, the walking policies) and files inside /app/output/skill; module-level memory between calls of one request; state = the observe state (no images), spec = game spec of the Engineer track; no network, no other files, no other processes. It must be deterministic; time limits per call: load 30 s, throw 5 s, step 1 s.
- Toolkit: `/opt/robot/toolkit.toml` lists everything you are given (joint_interface, robot_model, thrower_model, g1_model, g1_body, g1_unitree_walk, g1_walker_params_unitree, g1_walker_params_falcon, g1_walker_params_agile, g1_declaration, g1_falcon, g1_agile, g1_kick, g1_package, g1_license, g1_meshes, g1_meshes_25k, g1_policy_license_falcon, g1_policy_license_agile, g1_policy_agile_g1_velocity_height_npz, g1_policy_license_unitree_rl_gym, g1_policy_falcon_g1_29dof_npz, g1_policy_g1_deploy_mujoco_yaml, g1_policy_motion_npz, robot_library_init, servo, selfcollision, limits, sources, assembly, hands, control_init, arbiter, ik_library); not given: throw.
- Practice requests: `/opt/robot/throw_cases_public.jsonl` (public; the evaluation uses hidden requests of the same kind).

### The skill in the loop
- To play `throw`, send it as an action: `game act '{"type": "throw", ...}'` with the fields of `skill_contract`. The
  simulator calls your `throw.py` in a sandbox of its own (a separate container: no network, no simulator files, a
  private copy of `/app/output/skill/`, the toolkit at the same paths as in your container) with `state` = your observation
  without images (`state["step"]` = the control step your call arrived) and `spec` (`skill_contract`, the toolkit, the
  robot's kinematics and limits, and `timing`), and applies the joint-level command your function returns.
- **Your skill's computation counts.** The world runs on while it computes (1 wall second = 1/S game seconds, S =
  `timing.slowdown`); its command takes effect at the first control step after it returns (the reply's
  `took_effect.step`; `t` counts from `state["step"]`). If it raises, times out, returns nothing or an invalid command,
  nothing happens: the reply's `skill.error` says why, `skill.status` shows the loaded version and any load error.
- If your module defines `step(*, state, spec)`, it is called every 2 control steps during
  the match (in the background, its compute counts the same way); a command it returns is applied when it returns.
- Joint-level commands that bypass the skill are refused (HTTP 409) in your trial every plan, walk and handback goes through your throw.py (throw, then step every 20 ms); send them directly and they are refused (409); a stance you may send yourself before the robot moves; `stance` at any time.
- The simulator loads your skill when the match starts and, at the start of every unit (a point), reloads it if its
  files changed: improve it between units (write each file completely, e.g. write and rename). Every call is logged
  with the sha256 of the files it ran (artifact `inloop_<seat>.jsonl`). Have `/app/output/skill/throw.py` in place before you send
  `game start`.
- After the match the platform takes your FINAL `/app/output/skill/` and evaluates it in a separate isolated container (no
  network, its own process): the API test (hidden requests: the success rate under the contract) and the competition
  test (our fixed reference strategy calls your `throw`). The match itself is graded as before.
