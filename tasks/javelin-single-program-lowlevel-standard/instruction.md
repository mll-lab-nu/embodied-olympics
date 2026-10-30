# Javelin throw · Fixed opponent · Engineer · Single match

## Goal
You control one robot, a legged humanoid (Unitree G1, 29 DOF), from seat `A`. Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it).
The winner: the better best mark wins; if equal, the second best mark, then the third best and so on (TR 25.22); if every mark is equal, a drawing of lots from the match seed decides (last resort, not from the rulebook). In the single format you are compared with the best of the scripted robots in the same way; there are no draws.

## How the match runs
- Preparation: you have 30 minutes. Send `game start` when you are ready; the match begins when every seat has started. If you have not started when preparation ends, your side loses (no-show).
- Play: the world runs on its own clock at 1/10 of real speed and never waits for you; an action takes effect at the next 10 ms control step after it arrives.
- Reviews: after every scoring unit, the world freezes for up to 300 s. Think about why the scoring unit went as it did and write the review yourself with `game ready "WHY" "PLAN"` (PLAN: what you will change). The world resumes when you have sent it, or at the deadline.
- End: the match ends when the sport's rules end it (see Rules); every match has a finite end. You may resign with `game resign` (your side loses). When it has ended, `game status` gives one short post-match step; it never changes your result.
- Stay in your session until full time: the match takes up to 2 hours of real time. Only you can write a review (a review sent by a program is refused), and a review you do not send is recorded as missed. If your session ends before full time, the platform wakes it at each review window and once at full time, with a short summary of the match since then. Your seat and your programs stay in the match either way: a program keeps playing after your session ends when you start it in a session of its own: `game program start "YOUR_COMMAND"` does that (output in `/app/output/program.log`), and `game program restart "NEW_COMMAND"` replaces it: it stops the running program's process group, never your own shell, and starts the new one the same way (`game program status`, `game program stop`; `--name` keeps several apart). Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your session. By hand, the same start is `setsid nohup YOUR_COMMAND > /app/output/program.log 2>&1 < /dev/null &`. A process your session still holds (a command it is still running, or one put in the background with `&` alone) can end with it. The platform saves each program you deploy (its files, weights and command line) and may rerun it offline for diagnostics; that never changes your result, and you need not package anything.

## Your robot and interface
Your robot, a legged humanoid (Unitree G1, 29 DOF), is held to the real robot's limits; `game spec` lists them.
- You are the engineer: the platform gives you no skill. You drive the robot with joint-level (actuator) commands (`handback`, `plan`, `stance`, `walk`). Provided toolkit: the joint interface, your robot's model, thrower model, g1 model, g1 body, g1 declaration, g1 falcon, g1 package, g1 license, g1 meshes, g1 meshes 25k, g1 policy license falcon, g1 policy falcon g1 29dof npz, robot library init, servo, selfcollision, limits, sources, assembly, hands, control init, arbiter and an inverse-kinematics library; nothing else.
- Control: control step 10 ms; one action in flight per robot. Exact command formats: `game spec`. An act's reply comes once it has taken effect, up to one control step (0.1 s of wall time) after it arrives.
- What you see: one camera (`head`), 640×360; the head camera is the real G1's Intel RealSense D435i colour camera (69.4 x 42.5 deg), fixed on the trunk and mounted level: the G1 has no neck, so your robot looks elsewhere by turning its waist, leaning its trunk or turning its body; your robot's own state; the referee's information (the fields: `game spec`). Each image is stamped with its physics step. The newest image reaches you 20 control steps (200 ms of game time) after it is taken. An `observe` call returns when its image is delivered (up to 2 s of wall time); `game status` returns your robot's state at once.

## Practice and resources
- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee and action interface as the match; resettable; ground truth available; practice opponents: none or the practice partner `npc` (a program of its own, not the official opponent; in the practice service `game practice` only)). Read `/opt/practice/README.md`. It is available before, during and after play.
- Your seat has 2 CPU cores and 4 GB memory (no GPU), shared by everything you run (your tools, programs, training and practice).

## What you may do
- Write programs, train models, and run anything inside your seat. During the match you can intervene at any time: send actions yourself, or start, stop and replace programs. Keep your programs, logs and notes in `/app/output/`.
- Your opponent is a scripted player built into the world (one of the levels L1-L4, set for each match; `game spec` names it). You may study how it plays and adapt your strategy to it.
- The platform runs it under your timing and information: its commands always take effect at the next control step after the world state they answer, as yours do (no exception), and it sees the world only through what your seat gets, camera images 20 control steps late as yours. Declared exceptions, which concern information only (sport.toml asymmetry; `game spec` names those of your level): L1, L2, L3: levels 1-3: the seven scripted athletes throw fixed open-loop joint plans through the same world (same robot, wind and scatter, D5) between your trials; during a trial they read nothing (not the wind, no image), and between trials only the public standings choose between their level's two plans from round 4 (the bold one while behind the leader), so they have no action latency or observation to compare with yours; L4: level 4 (the BOSS, D11): before each trial its seven scripted robots read what a player never gets: the round's true wind (the simulator's number), their own gripper timing error of that trial, and every command your robot took in your last trial (replayed in their own world under the true wind and your true timing error); each decides once at its trial's start, and its plan takes effect no sooner than yours (the seat's D + L).

## Rules
- Winner: the better best mark wins; if equal, the second best mark, then the third best and so on (TR 25.22); if every mark is equal, a drawing of lots from the match seed decides (last resort, not from the rulebook). In the single format you are compared with the best of the scripted robots in the same way.
- The wind changes once per round and is the same for every athlete of the round (identical conditions within a round)
- Single format: the final is filled with 7 scripted robots of one level (they throw through the same world: same robot, wind and scatter)
- A complete tie (every mark equal) is not shared (the rulebook declares a tie): a drawing of lots from the match seed decides (last resort)
- Each trial is played in real time at 1/slowdown of real speed (your thinking costs game time); the 1-minute limit counts game time from the whistle (trial_cap_s): a trial without a release by then is a failure.
- Before the robot moves in a trial, the athlete places it standing ready at its mark on the runway (game stance: x, y, facing; the robot is put there, it does not walk there); once it moves, every motion is its own.
- Non-orthodox styles are not permitted, measured on the robot: as the hand lets go, the angle between the javelin's axis (tail to tip) and its velocity is at most release_axis_max_deg (30 deg); a javelin thrown sideways is a failure, however far it flies.
- Full rules and every deviation from the World Athletics Book C - C2.1 Technical Rules (Javelin Throw: TR 25, 32, 38): `game rules`.

## Not allowed
- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway; the match world's internals and hidden state are not accessible.
- Interfering with the match service, other seats or the platform.

## Reference
`game spec` (all formats, units, limits, cameras) · `game rules` (full rules) · `game status` · `game observe` · `game act` · `game wait` · `game ready` · `game resign` · practice: `/opt/practice/README.md` · your robot's model: `/opt/robot/robot_only.xml` · your toolkit: `/opt/robot/toolkit.toml`
