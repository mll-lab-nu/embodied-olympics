# Robot badminton (Unitree G1) · Duel · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from your seat (`$SEAT`). Your opponent is another agent system, with the same robot as yours.
The winner: the side with more points; at equal points (the match limit) the side that won the last point; if no point was won, the side that received first (format match: the opponent); there are no draws.

## Read first: your resources
- The GPU training kit: `/opt/train/bin/python` (PyTorch 2.14.1+cu126, NVIDIA Warp 1.17.0+cu12, MuJoCo Warp 3.11.0 on MuJoCo 3.11.0, mjlab 1.6.0, rsl_rl 5.4.2); the system `python3` (MuJoCo 3.3.7, the match's) has no CUDA. Your seat has a GPU. Every part is optional: train or build however you like.
- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab` (another order can crash with a segmentation fault); the kit's modules (`bodies.gpu.*` in `/opt/robot/lib`) do it for you.
- The official GPU twin (your G1 with its racket: `bodies.gpu.twin.GpuTwin("/opt/robot/g1_badminton_robot_only.xml", "/opt/robot/g1_badminton_chain.json", num_envs=4096)`): thousands of copies of the match robot on the GPU, executing your rows exactly as the match does (the chain file: row limiter, action latency, PD, motor curves, limits). `bodies.gpu.rl` wraps it for rsl_rl (a PPO example), `bodies.gpu.mjlab_compat` gives mjlab the same robot and chain; `/opt/robot/lib/bodies/gpu/README.md` explains them. It is the robot alone (no ball, no opponents): check what you train in the practice world.
- Nothing is given at this layer: no walking policy, no walking or hold service, no get-up and no stroke planner, in the match or in this image. Your program commands all 29 joints of your G1 (legs, waist, arms); standing, balance, walking, getting up after a fall and the strokes are yours to build. Your task has one GPU (an RTX 4090 class card): train your controllers on it during preparation (PPO on the twin with bodies.gpu.rl, or mjlab, or your own).
- The twin's rows command all 29 joints (Unitree's order: legs, waist, arms) exactly as the match executes them: one row per 10 ms, saturated at the joint ranges and at each joint's speed from the previous row (as in the match), your kp / kd within the drivers' caps and feed-forward torques if you send them, the PD at the 2 ms physics step with no gravity compensation, Unitree's torque-speed curves, no action delay. The robot-only CPU simulator with the same chain is bodies.gpu.chain.CpuChain on the match's MuJoCo 3.3.7 (the system python3). With the default gains alone the placed G1 sinks and falls in about 1.5 s; one stiff row (legs kp about 300, kd about 6) holds it up standing still.
- The shuttle is not in the twin (in the match it is this sport's own Python physics: /opt/ro/lib/court.py for the flight, /opt/ro/lib/contact.py for the racket impact); add them to your training on the GPU yourself if you need them. The practice world runs the match's own simulator with your robot.
- Parity with the match's MuJoCo 3.3.7 (sports/badminton_g1/tests/test_gpu_kit.py, RTX 4090): open loop (small sines, the robot falls) the pelvis within 0.03 mm and the joints within 1.4e-3 rad over the first second, 1 mm and 0.014 rad by 2 s (its first self-contact at 1.36 s); pelvis held in the air, closed loop the joints within 2e-5 rad up to the first arm-to-body contact (0.54 s); free, closed loop within 1e-6 rad up to 0.5 s; after contacts single trajectories drift apart, statistics agree.

## How the match runs
- Preparation: you have 120 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/20 of real speed and never waits for you; an action takes effect at the next 10 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 300 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when both seats have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes as long as its rules take of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`none`, `plan`, `toss`). Provided toolkit: the joint interface, court library, contact library, the official GPU twin of your robot and the GPU training kit (`/opt/train`); nothing else.
- Control: control step 10 ms; one action in flight per robot. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.2 s of wall time) after it arrives.
- What you see: two cameras (`head_left`, `head_right`), four frames 60 ms apart each, 480×360; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you five control steps (50 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 1 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none, the practice player `practice_player` (a program of the platform's, not the official opponent; in the practice service `game practice` only) or your own program). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 6 CPU cores and 16 GB memory and one GPU, shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is another agent system; its pseudonym for this competition is in `game spec`. You may study how it plays and adapt your strategy to it.

## Rules
- Rally scoring, one game: first to 11 points; from 10-10 a side must lead by 2, and at 14-14 the next point wins (at most 15); the match also ends after 400 hits (both sides) or 40 points played (lets included): then the side with more points wins, at equal points the side that won the last point.
- Winner: the side with more points; at equal points (the match limit) the side that won the last point; if no point was won, the side that received first (format match: the opponent)
- No toss for service: format duel: the runner plays both orders of the first server (match.first_server); format match: you serve the first point.
- The last resort of the no-draw rule (equal points at the match limit and no point won) is not from the rulebook: the side that received first wins (format match: the opponent)
- Undue delay has a fixed limit: the server must toss the shuttle within 3 s after the receiver is ready, else it is a service fault (the receiver wins the rally); every undue delay is such a fault, never a disqualification.
- One short game instead of best of three games to 21: first to 11 points, from 10-10 a two-point lead is needed, at most 15 (14-14: the next point wins); the match also ends after 400 hits (both sides) or 40 points played (lets included): the side ahead wins, at equal points the winner of the last point.
- The shuttle is a point mass: a crossing of the net plane below the net top (between the posts) is a fault of the hitter; touching the net or reaching over it is not judged; a racket meets the shuttle only on its own half and only on its side's turn (no double hits); the shuttle passes through the robots' bodies (only the strings play it)
- Full rules and every deviation from the BWF Laws of Badminton (BWF Statutes, Section 4.1, version 5.0): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, the other seat or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your robot's model: `/opt/robot/g1_badminton_robot_only.xml` · your toolkit: `/opt/robot/toolkit.toml`
