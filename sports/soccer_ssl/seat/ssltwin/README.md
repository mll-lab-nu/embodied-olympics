# ssltwin: a batched GPU training twin of the soccer_ssl world (Engineer track toolkit)

`ssltwin` runs thousands of independent SSL games at once in torch (GPU, or CPU threads): Division A field and goals,
omni robots with the official firmware's limits, the ball with sliding, rolling, chips and bounces, the dribbler's
capped grip, the kicker, robot contacts and a minimal referee. It speaks the Engineer track's command
(the SSL simulation protocol's RobotControl: `local_velocity`, `kick_speed` / `kick_angle`, `dribbler_speed`, the
0.1 s command timeout) and gives the observation a seat gets (own robots exactly, the ball and the other robots
through SSL-Vision 40 ms late with noise and the tracker). It exists so that an Engineer with a GPU can train
policies within the preparation time; the match itself always runs in the official world.

Run it with the GPU kit's Python: `/opt/train/bin/python` (torch). The parity and transfer tools that drive the
official world run with the match's `python3` (MuJoCo 3.3.7, no torch).

```python
import sys; sys.path.insert(0, "/opt/robot/lib")          # where the seat has this package
from ssltwin.env import SSLTwinEnv
env = SSLTwinEnv(num_envs=16384, n_blue=1, n_yellow=1, drill="score", opponent="keeper", obs_mode="vision",
                 device="cuda", seed=0)
obs = env.reset()                                          # (B, n_blue, env.obs_dim)
obs, rew, done, info = env.step(act)                       # act (B, n_blue, 5) in [-1, 1], or a RobotCommand dict
```

`/opt/train/bin/python -m ssltwin.ppo_example --minutes 20` trains one robot to score (a 50-line PPO; an example, not a
recipe) and writes `policy.npz`; `python3 -m ssltwin.policy policy.npz --episodes 100` plays it in the official world.

## Files

| file | what |
|---|---|
| `params.py` | every physical number, read from the official world's configuration (`bodies/ssl_robot/body.toml`, `sim/ball.py`, `sim/field.py`, `sim/division.py`, `sim/vision.py`, `sim/camera.py`, `sim/referee.py`); `calib.json`: the contact numbers measured in the official world and the base's mass properties and hull contact read from the official model (`python3 -m ssltwin.official model`) |
| `world.py` | `TwinWorld`: the batched physics; `capture(n)` / `replay(**cmd)` run one command + n control steps as one CUDA graph |
| `env.py` | `SSLTwinEnv`: drills, opponents, observations, rewards, auto-reset |
| `vision.py` | batched SSL-Vision (frame times, delay, noise, missed balls, the ground projection of a lifted ball) and the official tracker (alpha-beta) |
| `scripted.py` | simple practice players for training (keeper, chaser) |
| `official.py` | the official world behind the same interface (parity, transfer; numpy + MuJoCo) |
| `scenarios.py`, `parity.py`, `calib.py` | the same RobotCommand sequences in both worlds, the comparison table, the calibration |
| `policy.py` | a trained MLP in numpy; evaluation in the official world and in the twin |
| `ppo_example.py` | the PPO example |

## The world

One `step()` is one 10 ms control step of the official world:

1. **Commands.** `command(send, forward, left, angular, kick_speed, kick_angle, dribbler_speed)` takes (B, R) tensors
   in the protocol's units (m/s, m/s, rad/s, m/s, deg, rpm). A robot's RobotCommand replaces its previous one; values
   beyond the limits are held at them (`clipped`); a command lapses after `command_timeout_s` (0.1 s): the base
   brakes to rest, the dribbler stops, the kicker is disarmed. `kick_speed > 0` arms the kicker for the command's
   life if the capacitor holds enough at that moment (as `Kicker.command`), one kick per command; `kick_angle > 0` is
   the chip at the fixed 45 deg.
2. **The base.** The setpoint generator of the firmware (`bodies/servo.py` PlanarBase, velocity mode as
   `RatePlanarBase.step_vel`), ported line by line: the speed on the norm, acceleration 4.7, braking 5.9 within one
   grip, jerk 235; yaw rate 20, acceleration 50, jerk 2500. Its top speed is 2.93 m/s (the velocity guard). The body
   follows the setpoint through the firmware's PD at 1 ms (cubic Hermite between the 10 ms knots, acceleration
   feed-forward, each axis capped at drive_force_n / drive_torque_nm); a body pushed more than resync_m (or 0.2 rad)
   off its setpoint restarts the generator from its measured state (Rig._step_begin). Turning while driving fast
   asks for more centripetal acceleration than the drive has: the body lags, as the official robot does.
3. **Contacts.** Robots are 0.089 m discs; robot-robot contact is inelastic along the normal with equal masses;
   walls and the goals' walls block robots (a robot may enter the goal mouth).
4. **The ball** (`ball_substeps` = 5 sub-steps of 2 ms). Sliding (3.43 m/s^2) until it rolls without slip (a solid
   sphere: 5/7 of a kicked ball's speed), then rolling (0.45 m/s^2), tracked with an explicit rolling velocity;
   flight under gravity and bounces on the carpet; ball-robot contact on the hull (a disc cut by the front chord) as
   the official soft contact itself (the hull geoms' direct solref and solimp: a spring-damper on the penetration that
   lasts ~20 ms, so its normal follows a moving, turning robot) with Coulomb friction at the contact point (the
   hull's friction, the ball's spin about the vertical tracked),
   and at the dribbler opening (its side walls and corners with the hull's contact, the kicker face with the part's solref); walls and goals (foam inside). The dribbler's grip:
   `assist.py`'s rules (engaged when the ball reaches the beam at a relative speed <= 5 m/s, released beyond the
   back / side / turn limits, out of its zone, at a kick; a spring-damper capped at 0.5 N). The kicker fires when an
   armed robot's beam sees the ball; the part reaches the ball after the solenoid's soft range (10 ms flat, 8 ms
   chip, derived from `[kicker_model]`); along the part's motion the ball leaves at the set speed, across it only the
   face's friction acts (a ball sliding sideways keeps most of that motion), a ball beyond the plunger's width meets
   its edge and turns outwards; the speed scatter 3 % and the direction scatter 1 deg as declared (1 deg measured with the
   robot moving as well).
5. **Referee.** Goal (fully in, below the goal height; a chip higher than 0.15 m since the last touch does not score),
   ball out (the restart position of the game controller, `restart_position()`), counters for crashes (> 1.5 m/s)
   and kicks over 6.5 m/s. No stop phase, no ball placement by robots, no fouls with free kicks, no cards, no
   defense-area rules: those belong to the match (and its practice copy).

## Environment

`SSLTwinEnv(num_envs, n_blue, n_yellow, drill, opponent, obs_mode, decimation=5, episode_s=8, ...)`

- **Team sizes** 1..11 each (1v1, 3v3, 6v6, 11v11).
- **Drills**: `"score"` (random starts, an episode ends at a goal, the ball out, or `episode_s`; reward +10 goal,
  -10 conceded, -1 out, shaping on the robot's progress to the ball and the ball's progress to the goal), `"match"` (kick-off formation of the official world, restarts, goals for minus against).
- **Opponents** (the yellow team): `none`, `idle`, `keeper`, `chaser`, `keeper+chaser`, `self` (your own commands:
  `step(act, yellow=...)`, `obs_yellow()` is the mirrored view).
- **Observations**: `"vision"` (what a seat can know) or `"truth"` (**training only**: no seat gets the truth in a
  match; use it for a curriculum, then fine-tune on `"vision"`). Per robot, its team's frame: own pose / velocity /
  dribbler contact / kicker charge (exact, its own sensors), the ball (robot frame and field, velocity, seen), the
  goal it attacks, every other robot (robot frame, velocity, seen).
- **Actions**: (B, n, 5) in [-1, 1] (forward, left, angular scaled to the limits; kick > 0; dribbler > 0), or a
  RobotCommand dict of (B, n) tensors.
- **Deterministic**: the same seed and the same actions give the same states on the same device.

## Parity with the official world and what the twin simplifies

`python3 -m ssltwin.parity official REF.json` then `/opt/train/bin/python -m ssltwin.parity twin OUT.json REF.json`
prints the table (38 scenarios: runs, braking, turns, timeout, rolling, walls, drops, kicks, chips, dribbling,
receiving, oblique hull contacts, a moving or turning robot batting the ball, kicks off the opening's centre line, sliding across the plunger or turning, collisions, passes, pushes). The screening report `ssltwin_1101_zh.md` has the measured table.

| the official world | the twin |
|---|---|
| MuJoCo rigid bodies, 1 ms, a 1 kHz PD on the setpoint | the same generator, the same PD (force caps, re-sync) at 1 ms on a point body; the ball in 2 ms sub-steps |
| soft contacts (restitution 0.53-0.60, friction on spin) | the hull: the same spring-damper and friction (official model); carpet, walls, goals: impulses with the restitution and spin friction measured in the official world (`calib.json`) |
| the base: a rigid body (centre of mass 4.8 mm ahead of the yaw axis) under the PD | the same planar rigid body (mass, centre of mass, inertia from the official model) under the same PD |
| robots turn when pushed off-centre | robots never turn from contacts (pushing differs most) |
| plunger and chip shovel push the ball through contact | an impulse after the derived soft-range delay along the part's motion, the face's friction across it, the plunger's edge beyond its width; a calibrated backspin for chips; no hop after a flat kick |
| the dribbler opening: side walls, corners, kicker face | the same geometry and contact parameters in the ball's plane; the bar's height left out |
| the bar's contact plus the capped grip | the capped grip only (same rules and cap) |
| SSL-Vision: 4 cameras, occlusion, false balls | one noisy detection per frame, no occlusion, no false balls |
| the full referee (stop, placement, fouls, cards) | goals, outs, restart positions, crash / overspeed counters |

Recalibrate (`python3 -m ssltwin.official model > MODEL.json`, then `python -m ssltwin.calib REF.json --model MODEL.json --write`) after a change of the official world's robot, ball or contacts.

Transfer check: the same trained policy on the same starts in the official world and in the twin (the report's table,
`ssltwin.policy` for the official world, `ssltwin.policy --twin` for the twin). The target is within about 5 points in
goals and in outs on both drills; check your own policy in practice all the same, one that leans on a contact the twin
simplifies may differ more.

## Throughput and resources (measured; the report has the table)

Env steps/s (one decision = 5 control steps, CUDA graph), A100 40 GB alone: 1v1 1.8x10^6 (batch 16 384) / 4.0x10^6
(65 536), 11v11 1.3x10^6 / 1.5x10^6. Small batches are launch-bound (about 6 ms a step): use 16 k envs or more. On 16 CPU
threads (no GPU): 1v1 about 0.9x10^5, 11v11 about 4x10^4 at batch 4 096. Memory: a 1v1 batch of 65 536 holds about
0.16 GB of GPU memory, 11v11 at 65 536 about 2.4 GB; the PPO example about 2 GB.

The SSL Engineer seat has **no GPU by default** (Chi 11-01; 32 GiB and 8192 pids as every Engineer seat, #533): the
twin then runs on the seat's CPU threads. The GPU-probe test cells give the seat half an RTX PRO 6000 (MIG 2g.48gb) per
run: set `pool = { gpus = 1 }` on the cell's task (a `[[tasks]]` entry of a test branch's sport.toml, as soccer_hsl's
Engineer tasks do, then `tools/generate.py soccer_ssl`), never on the default tasks.
