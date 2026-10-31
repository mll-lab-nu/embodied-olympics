# runner: the platform's legs-only running policy for the beach volleyball G1

`runner.py` drives the G1's 12 leg joints from a velocity command (vx, vy, wz) while the player controller owns the
waist and the arms. It is pure numpy at run time and has the API of `bodies/unitree_g1/falcon.py` (`reset`, `step`,
`default`, `kp`, `kd`, `targets`, `state`). The weights are in `runner_g1.npz`.

**Status (2026-10-23).** `runner_g1.npz` is v1 after the range-stop fine-tune (phase 5, iteration 8699): the official
robots' legs (the feasibility test chose v1: 73 % against v2's 50 % on the main serve set). v1 before the fix, v2 and
its fix are kept outside the repository (the training host's runner directory); v2-fixed goes to the
practice player with the practice player's own loader.

## Result: v1 before and after the range-stop fine-tune

v1 had leaned on its right ankle-pitch stop: 270 hits per minute, 21 % of the time at the stop, stop torques up to
258 N m against a 50 N m motor. Phase 5 penalises the legs' joints within 0.05 rad of a hard stop and foot forces
above 3 body weights. Now the stop is hit 0.3 times per minute (peak 57 N m). The cost: starts from rest are 0.03 s
slower to 2 m/s, and the dashes take 0.1-0.2 s longer.

| Metric (validate.py; steps from standing; t90: time to 90 % of the steady speed) | v1 before (7500) | v1 fixed (8699, this file) |
|---|---|---|
| forward 2.0 m/s: t90 / distance in 1 s / stop distance | 0.51 s / 1.38 m / 0.46 m | 0.54 s / 1.32 m / 0.62 m |
| forward 3.0 m/s: steady / t90 | 2.91 / 0.85 s | 2.92 / 1.08 s |
| sideways 1.0 m/s: steady / t90 / distance in 1 s | 0.93 / 0.45 s / 0.74 m | 0.91 / 0.65 s / 0.63 m |
| sideways 0.75 left, right: distance in 1 s | 0.61, 0.58 m | 0.46, 0.51 m |
| backward 1.2 m/s: steady / t90 / distance in 1 s | 1.11 / 0.89 s / 0.72 m | 1.03 / 0.55 s / 0.79 m |
| turn on the spot 2.3 rad/s | 2.09 | 2.39 |
| dash to 20 cm, 1 / 2 / 4 m forward (s) | 1.04 / 1.70 / 2.86 | 1.19 / 1.84 / 3.07 |
| same, sideways | 1.19 / 2.21 / 4.25 | 1.24 / 2.34 / 4.51 |
| same, backward | 1.24 / 1.96 / 3.43 | 1.19 / 2.06 / 3.73 |
| right ankle pitch at its stop: hits per min / time / peak torque / hits above 50 N m (per 30 min) | 270-276 / 21 % / 258 N m / 1030-1279 | 0.3-0.4 / 0.0 % / 57 N m / 1 |
| ankle roll at its stops: hits per min (left, right) | 97-101, 74-91 | 0, 0 |
| foot force, body weights: 99.9th percentile / peak (30 min) | 4.4-5.0 / 6.7-7.6 | 3.9-4.3 / 8.7-10.4 |
| leg-leg contacts (60 min of the SAFE and CONTROL mixes) | 0 | 0 |
| legs' positive mechanical power, peak 10 ms / 1 s mean | 2.47 / 0.68 kW | 2.67 / 0.64 kW |
| falls (20 s random commands, arms random, 5 N s palm impulses) | 0 / 40 | 1 / 40 (0 / 360 in the stop and contact studies) |

- The range-stop study is `validate.py --stops 30` (SAFE and CONTROL mixes, 30 min each, arms random and impulses).
  The torque is the solver's stop torque, not a motor's.
- Foot forces: the rare peaks stay high (single 10 ms windows, landings on rigid ground); the 3 BW term lowered the
  99.9th percentile only a little.
- The arms' and wrists' stop torques in these runs (up to 370 N m on a 5 N m wrist) come from the validation's random
  arm motions and palm impulses, not from the runner.
- Alternative: iteration 8400 has 0 falls in 400 episodes and no stop hit above 50 N m. It is slower from rest (t90
  0.60 s, 1 m dash 1.24 s) but its 4 m forward dash is 2.86 s (in `/data/.../runner/v1/`).
- The navigator's settings below were calibrated on v1 before the fix; the fixed policy starts a little slower
  (re-run `navcal.py` if the receive planning depends on it).

## Use

In the match the world gives the runner to a robot of the platform's (`world.py` `World.give(i, "runner")`: the
scripted pair with `scripted.py` `RUNNER` or `Team(..., runner=True)`, off until the levels are set again with it; the
upper-bound receivers of `b9.py` are that pair). Never to a player's robot (refused): this directory is private
(`sport.toml [package] private_official`, imported only by `World.give`). `World.give` calls `install()` with
`runner.py`'s `CAP` and `ACCEL`, and the navigator (`navigate.py`) then walks that robot by `WALKING` and `LAG`.

```python
from runner.runner import Runner, install   # the sport's directory on sys.path (runner/ is a package)
rig = RB.B.rig(m, RB.prefix(i), hand=None, walker="falcon_legs")
arb = Arbiter(rig)                           # or OpenArbiter
install(arb, Runner(), cap=(3.0, 1.0, 1.0, 1.57), accel=(5.0, 5.0, 10.0))   # cap: fwd, back, side m/s, turn rad/s
arb.walk(d, (vx, vy, wz))                    # as with FALCON
```

The platform's settings (`runner.py`; calibrated 2026-10-22 by `navcal.py` in the match's world: one robot walking to
a goal 1, 2 or 4 m away, facing +x all the way, in six directions, from standing):

| Item | Value | Why |
|---|---|---|
| `CAP` (fwd, back, side, turn) | 3.0, 1.0, 1.0 m/s, 2.5 rad/s | the turn: the training range's (`yaw_ff` on top of the heading's 1.57); validate.py's CONTROL envelope (no fall in 80 x 20 s of random commands inside it, arms random, 5 N s palm impulses); the navigator caps forward and backward apart (`vx_back_max_m_s`, 2026-10-22); a dash to a far goal covers 2.70 m in 1.5 s forward (1.71 m at the old 1.5 cap) |
| `ACCEL` | 5, 5, 10 per s | 4-6 m/s^2 tried: 5 the best with overshoot <= 6 cm |
| `LAG` (up, down or back, side) | 0.3, 0.35, 0.2 s | the fixed v1 (iteration 8699) as B9 ran it at the 1.56 m net (113/300; 94/300 with the old 0.2, 0.3, 0.25, vy_gain 0.93, no `yaw_ff`): `navcal.py fit` on dev/pingyue-bv-rx2 36134d81f. Before (2026-10-22): the lags that predict the robot best 1 s ahead (`navcal.py fit`): 0.2, 0.45, 0.25 (RMS 0.13 m forwards, 0.07 m sideways); a down lag of 0.45 brakes 0.4 s early, so 0.3 (RMS 0.14 m; 0.25 overshoots 9 cm) |
| `WALKING` | vx_max 3.0, vx_back_max 1.0, vy_max 1.0, wz_max 1.57, accel 5.0, vy_gain 0.85, min_speed 0.3, min_turn 0.9, heading_gain 3.0, yaw_ff -0.3 rad/s at 1 m/s to -1.7 at 3 | the cap; vy_gain fitted; yaw_ff: the runner turns left as it runs (+0.17 rad/s at 1 m/s to +0.41 at 3, at wz 0, open loop in the match's world), the navigator adds this turn to cancel it; the dead zones (no walk below 0.25 m/s, no turn below 0.8 rad/s); the lags and the time-to-goal table below were fitted at the 1.5 cap |

Time to a goal (s; median over six directions, worst in brackets; within 20 cm / there: within 5 cm and stopped):

| Distance | Runner, within 20 cm | Runner, there | FALCON, within 20 cm | FALCON, there |
|---|---|---|---|---|
| 1 m | 1.19 (1.47) | 1.61 (1.89) | 2.40 (2.73) | 3.15 (3.30) |
| 2 m | 2.02 (2.40) | 2.54 (2.80) | 4.42 (6.89) | 5.29 (7.65) |
| 4 m | 3.52 (4.58) | 4.07 (5.00) | 8.88 (10.81) | 9.68 (11.86) |

Forwards is fastest (4 m: 2.99 s to 20 cm), sideways to the left slowest (4.58 s; to the right 3.92 s); overshoot at
most 6 cm, no fall. FALCON: the scripted pair's walker (its table `[walking.falcon]`, `navigate.LAG`).

```bash
cd sports/beachvolleyball; export PYTHONPATH=../..:../../framework
python3 runner/navcal.py dash --jobs 8 --out /tmp/nav.json        # the settings in runner.py (--lag, --accel, --cap)
python3 runner/navcal.py dash --walker falcon --jobs 8             # FALCON
python3 runner/navcal.py fit /tmp/nav.json                         # the lags that predict the dashes best
```

- `cap` is a parameter. The training range is forward 3.5, back 1.5, side 1.2 m/s, turn 2.5 rad/s.
- `install()` puts the runner on an arbiter's legs (a stand-in: the library's walker list, `bodies/unitree_g1/body.py`
  `G1Body.walkers`, does not know the runner).

## Validation (validate.py)

```bash
python sports/beachvolleyball/runner/validate.py --jobs 8 --out /tmp/runner_val.json
python sports/beachvolleyball/runner/validate.py --walker falcon_legs   # baseline
python sports/beachvolleyball/runner/validate.py --stops 30 --jobs 32   # range stops, foot forces
python sports/beachvolleyball/runner/validate.py --legs 150 --jobs 32      # leg contacts
python -m pytest sports/beachvolleyball/runner/test_runner.py -q
```

The script uses the match's own stack: `robot.py` mount (palms, 535 self-collision pairs, contact bits), MuJoCo
3.3.7, 1 ms implicitfast steps, `Arbiter` (leg PD at 1 kHz, every motor through Unitree's torque-speed curve and the
URDF effort; waist and arms on the servo and arm plans). "Disturbed" runs move the waist and both arms to random poses
(up to 0.95 x the joint speed limits; arm plans through the arbiter) and hit a palm with 5 N s every 1-3 s.

## Training recipe (train/)

| Item | Value |
|---|---|
| Stack | mjlab 1.6.0 (MuJoCo Warp 3.11, rsl_rl 5.4.2 PPO), torch 2.14 (2.11 on host-2); 1 x A100 40 GB (cluster A), phases 3-5 on 1 x RTX 4090 |
| Model | `train/g1_runner_train.xml` = the match's robot without meshes (`prep_model.py`; 33.34 kg, armature 0.01, frictionloss 0.3, foot spheres friction 0.6); phases 3-4: a capsule around each thigh, shin and ankle hull (fitted to the match's collision meshes), left leg vs right leg (capsules and foot spheres) in contact, as the match's self-collision pairs |
| Physics | 2 ms, implicitfast, Newton 10 / 20 iterations, pyramidal cones; flat plane; 4096 envs; 20 s episodes |
| Motors | explicit PD every physics step, clipped by Unitree's torque-speed curves (body.toml `[motors]`) and the URDF effort (`UnitreeMotor`) |
| Legs | targets = stance + 0.25 x action, 50 Hz, kp 100/100/100/150/40/40, kd 2/2/2/4/2/2 (body.toml `[walk]`: Unitree's deployment gains) |
| Upper body | waist and arms on the servo gains (body.toml `[controller]`), random goals every 0.25-2 s, reached at 1-37 rad/s (30 %: at the joint speed limits), 25 % rest pose |
| Actor input | gyro, gravity, command, q - default (29), dq (29), last action (12); 5 frames; running normaliser |
| Network | MLP 512-256-128 ELU (actor and critic); critic also gets base velocity, foot heights, contacts, forces |
| Commands | (vx, vy, wz) in modes: stand, forward, back, side, turn, mixed, diagonal; steps (50 %) or ramps at 2.5-10 m/s^2 |
| Rewards | speed tracking exp (std 0.4 + 0.1 v, w 3) and coarse (std 1.0 + 0.2 v, w 1); yaw rate exp (std 0.5, w 3; coarse 1.5, w 1); pelvis upright 0.5; leg pose 0.5; stand still -0.5; pelvis roll/pitch rate -0.05; leg joint limits -1; action rate -0.05; leg torque^2 -2e-5; leg crossing (feet, knees < 0.12 m apart) -20; foot clearance -1; swing height -0.25; foot slip -0.2; landing force -1e-5; termination -50; phases 3-5: leg contact (peak force / 100 N, capped at 20, + 0.5 per 1 ms step in contact) -1; phase 5: the legs' joints within 0.05 rad of a hard stop, sum of (1 - d / 0.05)^2, -10; each foot's ground force above 3 body weights (in BW) -1 |
| Randomisation | foot friction 0.4-1.0; torso CoM +-3 cm; encoder bias +-0.01 rad; leg kp x0.9-1.1, kd x0.85-1.15; leg command delay 0-6 ms; pushes (velocity +-0.5 m/s, every 1.5-4 s); palm impulses (+-200 N per axis for 10-30 ms, every 0.5-3 s); observation noise |
| Curriculum | phase 1: forward 1.5 -> 2.2 -> 2.8 -> 3.5 m/s at iterations 0/1000/2000/3000 (back, side, turn grow with it); upper-body amplitude 0.3 -> 0.6 -> 1.0 at 0/800/1600 |
| Schedule | phase 1 from scratch, iterations 0-3800 (`--phase 1`); phase 2a 3800-4400 (as phase 2 but commands 12/33/12/15/10/6/12 %, yaw w 2.0, coarse yaw 0.5, no turns on the spot, hip yaw std 0.15 / 0.2); phase 2 4400-5600 (`--phase 2 --final-stage`); phase 3 5600-7100 (`--phase 3`: the legs' self-collision and its penalty); phase 4 7100-8000 (`--phase 4`: turns 25 % of commands, 60 % of them on the spot, yaw w 4); phase 5 from iteration 7500, 7500-8700 (`--phase 5 --final-stage`: no leaning on the range stops; host-3 to 7600, then host-2). `runner_g1.npz` = iteration 8699. About 7 GPU hours in all |

Commands (the training machine needs mjlab; the first two lines once):

```bash
python sports/beachvolleyball/runner/train/prep_model.py                          # mujoco 3.3.7 env, repo root
pip install mjlab==1.6.0 tensorboard                                              # python 3.12, CUDA GPU
cd sports/beachvolleyball/runner/train
python train.py --phase 1 --iters 3800 --run-name q1 --log-root logs              # from scratch
python train.py --phase 2 --iters 2000 --run-name q5 --log-root logs --resume <run> --ckpt model_<N>.pt --final-stage
python train.py --phase 3 --iters 1500 --run-name q7 --log-root logs --resume <q5 run> --ckpt model_5600.pt --final-stage
python train.py --phase 4 --iters 900 --run-name q8 --log-root logs --resume <q7 run> --ckpt model_7099.pt --final-stage
python train.py --phase 5 --iters 1200 --run-name v1b --log-root logs --resume <q8 run> --ckpt model_7500.pt --final-stage
python export.py logs/bv_runner_g1/<run>/model_<N>.pt --out ../runner_g1.npz      # weights + parity fixture
python parity.py logs/bv_runner_g1/<run>/model_<N>.pt ../runner_g1.npz          # env obs vs runner.py: 4.6e-6
python tb.py logs/bv_runner_g1/<run>                                              # training scalars
```

## License and provenance

- Trained from scratch by us (no motion data, no pretrained weights): the weights are part of this repository (MIT,
  `LICENSE`).
- The model is the library's G1 (`bodies/unitree_g1/model.xml`: MuJoCo Menagerie, BSD-3-Clause, `bodies/unitree_g1/LICENSE`).
- mjlab (Apache-2.0) and rsl_rl (BSD-3-Clause) are training tools only; nothing of them ships in `runner.py`.
- Compared but not used: robot_rl (Ames lab, arXiv 2603.25902; no license), AMP_Running_baseline (Apache-2.0 code,
  but its policy learnt from LAFAN1/AMASS-style clips, licences unclear; it needs its own arm swing), AGILE and FALCON
  (in the library, walking speeds only).
