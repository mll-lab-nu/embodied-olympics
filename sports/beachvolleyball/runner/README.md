# runner: the platform's legs-only running policy for the beach volleyball G1 (v2, with a height command)

`runner.py` drives the G1's 12 leg joints from a velocity command (vx, vy, wz) and a pelvis height command, while the
player controller owns the waist and the arms. It is pure numpy at run time and has the API of
`bodies/unitree_g1/falcon.py` (`reset`, `step`, `default`, `kp`, `kd`, `targets`, `state`). The weights are in
`runner_g1.npz`.

**Status (2026-10-23): candidate.** `runner_g1.npz` is v2 at iteration 4000. The choice between v1 and v2 comes from
the feasibility test (b9 on the main serve distribution). Iteration 5000 (faster starts, over the 1 s power limit) and
v1 (the practice NPC's legs) are kept outside the repository, in `/data/user/home/work/roboolympics/runner/` (`v2/`,
`v1/`).

## Result

v2 adds a crouch (pelvis 0.55-0.80 m), sideways 1.1 m/s and backward 1.2 m/s, and keeps forward 2.9 m/s. Its legs do
not touch each other, it stays inside the power limits, and it does not fall in 80 random-command episodes with the
arms moving. It misses two targets: the start acceleration (3.5 m/s^2) and 1 m sideways "well under 1 s".

All numbers come from `validate.py` in the match's stack (details below). Speeds are steady speeds (mean of the last
3 s of 8 s) in the heading frame; steps start from standing (t90: time to 90 % of the steady speed).

| Metric | v1 | v2, iteration 4000 (this file) | v2, iteration 5000 (in /data) |
|---|---|---|---|
| forward 3.0 m/s, steady | 2.91 | 2.86 | 2.84 |
| 0 -> 2 m/s: t90 / distance in 1 s | 0.51 s / 1.38 m | 1.09 s / 0.96 m | 0.72 s / 1.05 m |
| stop from 2 m/s: distance | 0.46 m | 0.80 m | 0.68 m |
| sideways 1.0 m/s: steady; step t90 / distance in 1 s (left, right) | 0.93; 0.45 / 0.74, 0.81 / 0.68 | 1.11; 0.42 / 0.79, 0.61 / 0.75 | 1.09; 0.67 / 0.75, 0.65 / 0.71 |
| backward 1.2 m/s: steady; step t90 / distance in 1 s | 1.11; 0.89 s / 0.72 m | 1.23; 1.81 s / 0.55 m | 1.20; 1.44 s / 0.62 m |
| turn on the spot 2.3 rad/s, steady | 2.09 | 1.76 | 1.89 |
| dash to 20 cm, 1 / 2 / 4 m forward (s) | 1.04 / 1.70 / 2.86 | 1.04 / 1.71 / 2.89 | 1.11 / 1.63 / 2.75 |
| same, sideways | 1.19 / 2.21 / 4.25 | 1.15 / 2.10 / 4.06 | 1.29 / 2.27 / 4.29 |
| same, backward | 1.24 / 1.96 / 3.43 | 1.24 / 2.00 / 4.02 | 1.21 / 2.04 / 3.52 |
| pelvis at a height command 0.55 / 0.60 / 0.70 m, standing | - (0.77 fixed) | 0.54 / 0.59 / 0.71 | 0.55 / 0.61 / 0.70 |
| falls, 20 s random commands with arms random and 5 N s palm impulses | 0 / 40 | 0 / 80 | 0 / 80 |
| leg-leg contacts (all validation runs) | 0 | 0 | 0 |
| legs' positive mechanical power, peak of the 10 ms mean / of the 1 s mean | 2.47 / 0.68 kW | 2.58 / 0.56 kW | 2.78 / 1.08 kW |

- Turning dropped: 1.76 rad/s at a 2.3 command (v1: 2.09).
- The first second backward is shorter than v1's: 0.55 m against 0.72 m (v2 reaches a higher backward speed, later).
- Power. The limits are 2.7 kW (10 ms mean) and 1.0 kW (1 s mean). Iteration 4000 stays under both on the legs (95th
  percentile over the 80 random episodes: 2.14 / 0.48 kW). The whole robot's 10 ms peak is 6.0 kW (1 s: 0.98 kW). The
  validation's random arm motions at the joints' speed limits make that peak, not the legs.
- Height: the pelvis reaches the command within 3 cm in 0.1-0.2 s and holds it while walking. Measured: 0.605 m at
  0.60 with vx 0.5 (0.41 m/s reached), 0.603 m with vy 0.5, 0.646 m at 0.65 with vx 1.0, 0.743 m at 0.75 with vx 2.5.
- In the match's world (`navcal.py`, the settings below), the time to 20 cm is 1.21 / 2.21 / 4.14 s for 1 / 2 / 4 m
  (median over six directions; v1 1.19 / 2.02 / 3.52 s). No falls, overshoot up to 0.19 m.
- Leg-contact study (`validate.py --legs 60`): 0 events in 60 min of the v2 command mix and none in normal running in
  60 min of the CONTROL mix. That mix had one fall, with 3 contacts in it (peak 3.0 kN).

## Height command

```python
pol = arb.rig.policy                         # the runner on a robot's legs (World.give / install)
pol.set_height(0.60)                         # pelvis target (m), 0.55-0.80, held until changed; returns the value
from runner.runner import height_floor, HEIGHT_RANGE, HEIGHT_NOMINAL
height_floor(1.5)                            # 0.655: the lowest height it trained with at 1.5 m/s
```

The policy trained with heights down to 0.55 m up to 0.8 m/s, then 0.15 m higher per m/s, and only the nominal 0.78 m
above 2 m/s. Keep the command at or above `height_floor(speed)`. A 4th command value works too
(`step(..., (vx, vy, wz, h))`).

## Use

In the match the world gives the runner to a robot of the platform's (`world.py` `World.give(i, "runner")`: the
scripted pair with `scripted.py` `RUNNER` or `Team(..., runner=True)`; the upper-bound receivers of `b9.py`). It is
never given to a player's robot (refused): this directory is private (`sport.toml [package] private_official`,
imported only by `World.give`). `World.give` calls `install()` with `runner.py`'s `CAP` and `ACCEL`, and the navigator
(`navigate.py`) then walks that robot by `WALKING` and `LAG`.

```python
from runner.runner import Runner, install   # the sport's directory on sys.path (runner/ is a package)
rig = RB.B.rig(m, RB.prefix(i), hand=None, walker="falcon_legs")
arb = Arbiter(rig)                           # or OpenArbiter
install(arb, Runner(), cap=(3.0, 1.2, 1.0, 1.57), accel=(5.0, 5.0, 10.0))   # cap: fwd, back, side m/s, turn rad/s
arb.walk(d, (vx, vy, wz))                    # as with FALCON
```

| Item | Value | Why |
|---|---|---|
| `CAP` (fwd, back, side, turn) | 3.0, 1.2, 1.0 m/s, 1.57 rad/s | validate.py's v2 envelope (no fall in 80 x 20 s of random commands inside it, arms random, impulses) |
| `ACCEL` | 5, 5, 10 per s | as v1 |
| `LAG` (up, down or back, side) | 0.2, 0.3, 0.25 s | v1's. `navcal.py fit` on v2 gives 0.45, 0.65, 0.3 (RMS 0.20 m forwards, 0.11 m sideways); with those the navigator brakes earlier: 1.49 / 2.55 / 4.48 s to 20 cm, overshoot 7 cm |
| `WALKING` | vx_max 3.0, vx_back_max 1.2, vy_max 1.0, wz_max 1.57, accel 5.0, vy_gain 0.93 (fitted again on v2), min_speed 0.3, min_turn 0.9, heading_gain 3.0, stand_trunk 0.78 | the cap and v1's dead zones |

```bash
cd sports/beachvolleyball; export PYTHONPATH=../..:../../framework
python3 runner/navcal.py dash --cap 3.0,1.2,1.0,1.57 --accel 5 --jobs 8 --out /tmp/nav.json
python3 runner/navcal.py fit /tmp/nav.json                         # the lags that predict the dashes best
```

## Validation (validate.py)

```bash
/data/user/envs/ro337/bin/python sports/beachvolleyball/runner/validate.py --jobs 32 --out /tmp/v.json     # all
/data/user/envs/ro337/bin/python sports/beachvolleyball/runner/validate.py --legs 60 --mixes v2,control --jobs 32
python -m pytest sports/beachvolleyball/runner/test_runner.py -q
```

The script uses the match's own stack: `robot.py` mount (palms, 535 self-collision pairs, contact bits), MuJoCo 3.3.7,
1 ms implicitfast steps, `Arbiter` (leg PD at 1 kHz, every motor through Unitree's torque-speed curve and the URDF
effort; waist and arms on the servo and arm plans). "Disturbed" runs move the waist and both arms to random poses (up
to 0.95 x the joint speed limits) and hit a palm with 5 N s every 1-3 s. Measured: steady speeds, steps from standing
per direction (t10, t90, distance in 1 s, stop distance), dashes with the navigator, heights standing and moving, 80
random-command episodes (v2 mix: fwd 3.0, back 1.2, side 1.0, turn 1.57, 40 % with a crouch), positive mechanical power
(legs, whole robot: peaks of the 10 ms and 1 s means), torque cuts, foot slip, leg-leg contacts.

## Training recipe (train/)

| Item | Value |
|---|---|
| Stack | mjlab 1.6.0 (MuJoCo Warp 3.11, rsl_rl 5.4.2 PPO), torch 2.14; 1 x RTX 4090 (shared), about 7 h |
| Model | `train/g1_runner_train.xml` = the match's robot without meshes (`prep_model.py`), with a capsule around each thigh, shin and ankle hull; left leg vs right leg (capsules, foot spheres) in contact from the start |
| Physics | 2 ms, implicitfast, Newton 10 / 20 iterations, pyramidal cones; flat plane; 4096 envs; 20 s episodes |
| Motors | explicit PD every physics step through Unitree's torque-speed curves and the URDF effort (`UnitreeMotor`) |
| Legs | targets = stance + 0.25 x action, 50 Hz, kp 100/100/100/150/40/40, kd 2/2/2/4/2/2 (body.toml `[walk]`) |
| Upper body | waist and arms on the servo gains, random goals every 0.25-2 s at 1-37 rad/s (30 % at the speed limits), 25 % rest |
| Actor input | gyro, gravity, command (vx, vy, wz, height), q - default (29), dq (29), last action (12); 5 frames (400) |
| Commands | modes stand / forward / back / side / turn / mixed / diagonal; steps or ramps; height: 50 % at 0.78, else in [floor(v), 0.80] (0.78 above 2 m/s), stepped or ramped at 0.5-3 m/s |
| Rewards | v1's (speed and yaw tracking with coarse terms, stand still, upright, sideways-joint pose, foot terms, leg crossing, torque, termination) + height tracking exp (std 0.05 + 0.06 per m/s above 0.5, w 2; coarse 0.15, w 0.5) + leg contact (-1) + power: legs' 10 ms mean above 2.3 kW (-6 per kW), 1 s mean above 0.9 kW (-5 per kW), 1 s mean (-0.1 per kW) |
| Randomisation | as v1: foot friction 0.4-1.0, torso CoM, encoder bias, leg gains, 0-6 ms delay, pushes, palm impulses, noise |
| Curriculum | forward 1.5 -> 2.2 -> 2.8 -> 3.3 m/s, back 0.8 -> 1.6, side 0.6 -> 1.4, height floor 0.70 -> 0.63 -> 0.55; long commands, then (stage 3) starts and stops from standing; arm amplitude 0.3 -> 1.0 |
| Schedule | seed 2026 from scratch to iteration 2500 (restarted once at iteration 200 under the project's run name: the curriculum's stages then came 200 iterations later). The run went on, but at stage 4 it stopped running forward: its height floor was then above a running pelvis (0.80 at 3.3 m/s), so it stood still. Fixed (the floor above, a looser height term at speed), it was fine-tuned from iteration 2500 with all curricula at the last stage, seed 2027, iterations 2500-5500. Chosen: iteration 4000 |

```bash
python sports/beachvolleyball/runner/train/prep_model.py                          # mujoco 3.3.7 env, repo root
cd sports/beachvolleyball/runner/train                                            # mjlab 1.6.0, CUDA GPU
python train.py --iters 2500 --seed 2026 --run-name roboolympics-bv-runner-v2 --log-root logs
python train.py --iters 3000 --seed 2027 --run-name roboolympics-bv-runner-v2b --log-root logs \
    --resume <v2 run dir> --ckpt model_2500.pt --final-stage
python export.py logs/bv_runner_g1/<run>/model_4000.pt --out ../runner_g1.npz     # weights + parity fixture
python parity.py logs/bv_runner_g1/<run>/model_4000.pt ../runner_g1.npz          # env obs vs runner.py
```

## License and provenance

- Trained from scratch by us (no motion data, no pretrained weights): the weights are part of this repository (MIT,
  `LICENSE`). v2 is a separate training from v1 (other seeds, other task).
- The model is the library's G1 (`bodies/unitree_g1/model.xml`: MuJoCo Menagerie, BSD-3-Clause).
- mjlab (Apache-2.0) and rsl_rl (BSD-3-Clause) are training tools only; nothing of them ships in `runner.py`.
