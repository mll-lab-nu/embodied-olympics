# Robot soccer 3 v 3 (RoboCup HSL) · Fixed opponent · Engineer · Single match

## Goal
You control three robots, each a Booster T1 (23 DoF), from seat `A`. Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it).
The winner: more goals after two halves wins (or a 10-goal lead at any time, the mercy rule); if level, a penalty shoot-out of 3 kicks each (the team that kicked off first shoots first); if still level, up to 3 sudden-death rounds, each won by the better kick category (goal, saved, post, wide, other, no kick); then (last resort, not from the rulebook) a coin toss drawn from the seed; there are no draws.

## Read first: your resources
- The GPU training kit: `/opt/train/bin/python` (PyTorch 2.14.1+cu126, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0, rsl_rl 5.4.2); the system `python3` (MuJoCo 3.3.7, the match's) has no CUDA. Your seat has a GPU. Every part is optional: train or build however you like.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab` (another order can crash with a segmentation fault); the kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) do it for you.
- The official GPU twin (the Booster T1: `bodies.gpu.twin.GpuTwin("/opt/robot/booster_t1_23dof_robot_only.xml", "/opt/robot/booster_t1_23dof_chain.json", num_envs=4096)`; the Booster T2: `bodies.gpu.twin.GpuTwin("/opt/robot/booster_t2_robot_only.xml", "/opt/robot/booster_t2_chain.json", num_envs=4096)`): thousands of copies of the match robot on the GPU, executing your rows exactly as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it for rsl_rl (a PPO example), `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain; `/opt/robot/lib/bodies/gpu/README.md` explains them. It is the robot alone (no ball, no opponents): check what you train in the practice world.
- `/opt/robot/lib/robot_sim_gpu.py` (RobotBatch): robot_sim's batched twin on the kit's GpuTwin, with robot_sim's state fields (trunk, imu, the match's fall rule); `RobotBatch(body, num_envs=4096).twin` is the GpuTwin for `bodies.gpu.rl` and `bodies.gpu.mjlab_compat`.
- Parity with robot_sim (the match's MuJoCo 3.3.7, float64; the platform's parity test): open loop for 4 s the trunk within 8 micrometres (T1) and 0.14 mm (T2), the joints within 0.004 rad; trunk held in the air for 4 s the joints within 2e-6 rad; closed loop the joints within 0.005 rad (T1, 4 s, falling) and 7e-5 rad (T2, up to its first self-contact at 2.2 s). After impacts single trajectories drift apart; statistics agree.
- The twin is one robot alone on the turf: the ball, the other robots, the referee and the cameras are only in the practice world (`/opt/practice`), which runs the match's simulator.
- There is no walking controller and no other learned skill in this task: balance, walking, turning, getting up and kicking at the joint level are yours to build (at its rest pose on fixed targets the robot falls within about 3 s). One way, and what the GPU is here for: train a gait (a velocity-command policy) with PPO on the twin, then check it in `/opt/robot/lib/robot_sim.py` and in the practice world. Make full use of your GPU during the preparation; the method is yours.

## How the match runs
- Preparation: you have 120 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect at the next 20 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 120 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes about 4 hours of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a Booster T1 (23 DoF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands. Provided toolkit: the joint interface, robot model t1, robot model t2, a one-robot simulator with the match's execution chain, platform pd, body realism, self collision plan, the motor model, bodies package, robot limits t1, robot entry t1, robot limits t2, robot entry t2, the GPU training kit (`/opt/train`), the official GPU twin of your robot and the one-robot simulator's batched GPU twin; nothing else.
- Control: control step 20 ms; one action in flight per robot; send your robots' actions as one batch to have them take effect at the same step. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.2 s of wall time) after it arrives.
- What you see: three cameras (`robot1`, `robot2`, `robot3`), 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you ten control steps (200 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 2 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none, the practice partner `npc` (a program of its own, not the official opponent; in the practice service `game practice` only) or your own program). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 6 CPU cores and 16 GB memory and one GPU, shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect at the next control step after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets, camera images ten control steps late as yours.

## Rules
- Winner: more goals after two halves wins (or a 10-goal lead at any time, the mercy rule); if level, a penalty shoot-out of 3 kicks each (the team that kicked off first shoots first); if still level, up to 3 sudden-death rounds, each won by the better kick category (goal, saved, post, wide, other, no kick); then (last resort, not from the rulebook) a coin toss drawn from the seed.
- No draws: a level match goes straight to the penalty shoot-out (no extra time)
- Measurable pushing: an opponent falls within 0.5 s of contact while the offender moved towards it faster (> 0.15 m/s more); or an opponent pushed more than 0.6 m back during one contact (gaps up to 0.5 s) by a robot moving towards it faster; or contact over 5 s (the faster mover); a kicking robot within 1.3 m of the ball is exempt.
- Full rules and every deviation from the RoboCup Humanoid Soccer League (HSL) Rule Book 2026, Laws 1-17 (its Laws of the Game follow the IFAB Laws of the Game): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your robot's model: `/opt/robot/booster_t1_23dof_robot_only.xml` · your toolkit: `/opt/robot/toolkit.toml`
