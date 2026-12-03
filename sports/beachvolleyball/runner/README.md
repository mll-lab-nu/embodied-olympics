# runner: the platform's legs-only running policy for the beach volleyball G1

`runner.py` drives the G1's 12 leg joints from a velocity command (vx, vy, wz) while another controller owns the
waist and the arms. It is pure numpy at run time and has the API of `bodies/unitree_g1/falcon.py` (`reset`, `step`,
`default`, `kp`, `kd`, `targets`, `state`). The weights are in `runner_g1.npz`: iteration 10000 of the training below
(phase 6, faster backwards). The world gives the runner only to the platform's robots (the scripted pairs); this
directory is private (`sport.toml [package] private_official`).

## Measured performance

`validate.py`, the same code for both columns: iteration 8699 (phase 5) at its training range, iteration 10000 with
`--back 2.5`. Steps from standing; t90 = time to 90 % of the steady speed; dashes: the mean of arms at rest and
disturbed.

| Metric | 8699 | 10000 (`runner_g1.npz`) |
|---|---|---|
| backward 2.5 m/s: steady / t90 / distance in 1 s | 1.20 / 0.58 s / 0.91 m | 2.20 / 0.87 s / 1.20 m |
| backward 2.0, 1.2 m/s: steady | 1.20, 1.02 | 1.79, 1.17 |
| dash to 20 cm, 1 / 2 / 4 m backward (s) | 1.13 / 2.02 / 3.73 | 1.11 / 1.67 / 2.72 |
| same, back 45 deg (135) | 1.24 / 2.34 / 3.83 | 1.30 / 2.20 / 3.82 |
| forward 2.0 m/s: t90 / distance in 1 s / stop distance | 0.54 s / 1.32 m / 0.62 m | 0.57 s / 1.28 m / 0.61 m |
| forward 3.0 m/s: steady / t90 | 2.92 / 1.08 s | 2.93 / 1.20 s |
| dash 1 / 2 / 4 m forward (s) | 1.21 / 1.77 / 2.85 | 1.23 / 1.79 / 2.94 |
| sideways 1.0 m/s: steady / t90 / distance in 1 s | 0.93 / 0.65 s / 0.63 m | 0.87 / 0.37 s / 0.71 m |
| dash 1 / 4 m sideways, left and right (s) | 1.24, 1.28 / 4.57, 4.60 | 1.35, 1.35 / 4.45, 4.46 |
| turn on the spot 2.3 rad/s | 2.39 | 2.56 |
| falls (20 s random commands, arms random, 5 N s palm impulses) | 1 / 40 | 0 / 60 (SAFE, CONTROL, BACK) |
| falls in the stop and contact studies | 0 / 90 (stops) | 0 / 270 (stops), 2 / 540 (contacts) |
| legs' positive mechanical power, peak 10 ms / 1 s mean | 2.46 / 0.64 kW | 2.59 / 0.74 kW |
| leg joints at a range stop: per min / peak torque (SAFE, CONTROL) | 0.30-0.37 / 57 N m | 0.10-0.13 / 43 N m (BACK: 0.23, 67 N m) |
| foot force 99.9th percentile (SAFE, CONTROL; BACK) | 3.95, 4.27 BW | 4.12, 4.36; 5.17 BW |
| leg-leg contacts outside falls (60 min each mix) | 0 | 0 |

- Of the phase-6 checkpoints (9200-10698), all run backwards at 2.2-2.3 m/s; iteration 10000 is the only one within
  the power limits (the others 2.72-4.08 kW peak).
- The back cap is 2.5 m/s: at a 2.0 command it runs only 1.79 m/s.
- It turns less by itself as it runs forwards (wz 0: 0.04-0.12 rad/s at 1-3 m/s; 8699: 0.16-0.26). The navigator's
  `yaw_ff` was fitted on 8699 in the match's world and is kept.
- Phase 5 removed the leaning on the right ankle-pitch stop: before it, 270 stop hits per minute, 21 % of the time at
  the stop, stop torques up to 258 N m against a 50 N m motor; after it 0.3 per minute, peak 57 N m. The cost: starts
  from rest 0.03 s slower to 2 m/s, dashes 0.1-0.2 s longer.
- The stop torques are the solver's, not a motor's. The arms' and wrists' stop torques in these runs come from the
  validation's random arm motions and palm impulses.

## Use

The world gives the runner to a platform robot (`world.py` `World.give(i, "runner")`: the scripted pair with
`scripted.py` `RUNNER` or `Team(..., runner=True)`; the upper-bound receivers of `b9.py` are that pair) and refuses it
for a player's robot. `World.give` calls `install()` with `runner.py`'s `CAP` and `ACCEL`, and the navigator
(`navigate.py`) then walks that robot by `WALKING` and `LAG`.

```python
from runner.runner import Runner, install   # the sport's directory on sys.path (runner/ is a package)
rig = RB.B.rig(m, RB.prefix(i), hand=None, walker="falcon_legs")
arb = Arbiter(rig)                           # or OpenArbiter
install(arb, Runner(), cap=(3.0, 1.0, 1.0, 1.57), accel=(5.0, 5.0, 10.0))   # cap: fwd, back, side m/s, turn rad/s
arb.walk(d, (vx, vy, wz))                    # as with FALCON
```

The platform's settings (`runner.py`, calibrated by `navcal.py` in the match's world: one robot walking to a goal 1, 2
or 4 m away, facing +x, in six directions, from standing):

| Item | Value | Why |
|---|---|---|
| `CAP` (fwd, back, side, turn) | 3.0, 2.5, 1.0 m/s, 2.5 rad/s | back: the phase-6 range (no fall in 60 x 20 s of random commands); turn: the training range; validate.py's CONTROL envelope (no fall in 80 x 20 s of random commands inside it); the navigator caps forward and backward apart (`vx_back_max_m_s`) |
| `ACCEL` | 5, 5, 10 per s | 4-6 m/s^2 tried: 5 the best with overshoot <= 6 cm |
| `LAG` (up, down or back, side) | 0.3, 0.35, 0.2 s | `navcal.py fit` on iteration 8699 as B9 ran it at the 1.56 m net (113/300 received; 94/300 with the earlier 0.2, 0.3, 0.25) |
| `WALKING` | vx_max 3.0, vx_back_max 2.5, vy_max 1.0, wz_max 1.57, accel 5.0, vy_gain 0.85, min_speed 0.3, min_turn 0.9, heading_gain 3.0, yaw_ff -0.3 rad/s at 1 m/s to -1.7 at 3 | vy_gain fitted; yaw_ff cancels the runner's own left turn (+0.17 rad/s at 1 m/s to +0.41 at 3, at wz 0); dead zones: no walk below 0.25 m/s, no turn below 0.8 rad/s |

Time to a goal (s; median over six directions, worst in brackets; "within 20 cm", or "there": within 5 cm and
stopped; `navcal.py dash` at the settings above; 8699 at back 1.0 for comparison):

| Distance | Runner, within 20 cm | Runner, there | 8699, within 20 cm | FALCON, within 20 cm | FALCON, there |
|---|---|---|---|---|---|
| 1 m | 1.23 (1.30) | 1.76 (1.93) | 1.18 (1.32) | 2.40 (2.73) | 3.15 (3.30) |
| 2 m | 2.07 (2.43) | 2.65 (2.96) | 2.21 (2.49) | 4.42 (6.89) | 5.29 (7.65) |
| 4 m | 3.75 (4.73) | 4.30 (5.21) | 4.21 (4.86) | 8.88 (10.81) | 9.68 (11.86) |

Forwards and backwards are fastest (4 m: 2.70 s to 20 cm each), sideways to the left slowest (4.73 s; to the right
4.48 s); overshoot at most 6 cm, no fall. FALCON is the walker of `sport.toml [walking.falcon]` (`navigate.LAG`).

```bash
cd sports/beachvolleyball; export PYTHONPATH=../..:../../framework
python3 runner/navcal.py dash --jobs 8 --out /tmp/nav.json        # the settings in runner.py (--lag, --accel, --cap)
python3 runner/navcal.py dash --walker falcon --jobs 8             # FALCON
python3 runner/navcal.py fit /tmp/nav.json                         # the lags that predict the dashes best
```

- `cap` is a parameter. The training range is forward 3.5, back 2.5, side 1.2 m/s, turn 2.5 rad/s.
- `install()` puts the runner on an arbiter's legs (the library's walker list, `bodies/unitree_g1/body.py`
  `G1Body.walkers`, does not know the runner).

## Validation (validate.py)

```bash
python sports/beachvolleyball/runner/validate.py --jobs 8 --out /tmp/runner_val.json
python sports/beachvolleyball/runner/validate.py --walker falcon_legs      # baseline
python sports/beachvolleyball/runner/validate.py --back 2.5 --jobs 8       # the phase-6 range (+ the BACK mix)
python sports/beachvolleyball/runner/validate.py --stops 30 --jobs 32      # range stops, foot forces (--mixes safe,control,back)
python sports/beachvolleyball/runner/validate.py --legs 150 --jobs 32      # leg contacts
python -m pytest sports/beachvolleyball/runner/test_runner.py -q
```

The script uses the match's own stack: `robot.py` mount (palms, 535 self-collision pairs, contact bits), MuJoCo 3.3.7,
1 ms implicitfast steps, `Arbiter` (leg PD at 1 kHz, every motor through Unitree's torque-speed curve and the URDF
effort; waist and arms on the servo and arm plans). "Disturbed" runs move the waist and both arms to random poses (up
to 0.95 x the joint speed limits) and hit a palm with 5 N s every 1-3 s.

## Training recipe (train/)

| Item | Value |
|---|---|
| Stack | mjlab 1.6.0 (MuJoCo Warp 3.11, rsl_rl 5.4.2 PPO), torch 2.14; 1 x A100 40 GB, phases 3-6 on 1 x RTX 4090 |
| Model | `train/g1_runner_train.xml` = the match's robot without meshes (`prep_model.py`; 33.34 kg, armature 0.01, frictionloss 0.3, foot spheres friction 0.6); from phase 3 a capsule around each thigh, shin and ankle hull, left leg vs right leg in contact, as the match's self-collision pairs |
| Physics | 2 ms, implicitfast, Newton 10 / 20 iterations, pyramidal cones; flat plane; 4096 envs; 20 s episodes |
| Motors | explicit PD every physics step, clipped by Unitree's torque-speed curves (body.toml `[motors]`) and the URDF effort |
| Legs | targets = stance + 0.25 x action, 50 Hz, kp 100/100/100/150/40/40, kd 2/2/2/4/2/2 (body.toml `[walk]`: Unitree's deployment gains) |
| Upper body | waist and arms on the servo gains (body.toml `[controller]`), random goals every 0.25-2 s, reached at 1-37 rad/s (30 %: at the joint speed limits), 25 % rest pose |
| Actor input | gyro, gravity, command, q - default (29), dq (29), last action (12); 5 frames; running normaliser |
| Network | MLP 512-256-128 ELU (actor and critic); the critic also gets base velocity, foot heights, contacts, forces |
| Commands | (vx, vy, wz) in modes: stand, forward, back, side, turn, mixed, diagonal; steps (50 %) or ramps at 2.5-10 m/s^2; phase 6: the back mode to 2.5 m/s (speeds biased up), 16 % of commands (forward and turn 22 % each); mixed and diagonal to 1.5 back |
| Rewards | speed tracking exp (std 0.4 + 0.1 v, w 3) and coarse (std 1.0 + 0.2 v, w 1); yaw rate exp (std 0.5, w 3; coarse 1.5, w 1); pelvis upright 0.5; leg pose 0.5; stand still -0.5; pelvis roll/pitch rate -0.05; leg joint limits -1; action rate -0.05; leg torque^2 -2e-5; leg crossing (feet, knees < 0.12 m apart) -20; foot clearance -1; swing height -0.25; foot slip -0.2; landing force -1e-5; termination -50; phases 3-5: leg contact (peak force / 100 N, capped at 20, + 0.5 per 1 ms step in contact) -1; phase 5: the legs' joints within 0.05 rad of a hard stop, sum of (1 - d / 0.05)^2, -10; each foot's ground force above 3 body weights (in BW) -1 |
| Randomisation | foot friction 0.4-1.0; torso CoM +-3 cm; encoder bias +-0.01 rad; leg kp x0.9-1.1, kd x0.85-1.15; leg command delay 0-6 ms; pushes (velocity +-0.5 m/s, every 1.5-4 s); palm impulses (+-200 N per axis for 10-30 ms, every 0.5-3 s); observation noise |
| Curriculum | phase 1: forward 1.5 -> 2.2 -> 2.8 -> 3.5 m/s at iterations 0/1000/2000/3000 (back, side, turn grow with it); upper-body amplitude 0.3 -> 0.6 -> 1.0 at 0/800/1600 |
| Schedule | phase 1 from scratch, iterations 0-3800; phase 2a 3800-4400 (commands 12/33/12/15/10/6/12 %, yaw w 2.0, coarse yaw 0.5, no turns on the spot, hip yaw std 0.15 / 0.2); phase 2 4400-5600; phase 3 5600-7100 (the legs' self-collision and its penalty); phase 4 7100-8000 (turns 25 % of commands, 60 % of them on the spot, yaw w 4); phase 5 7500-8700 (no leaning on the range stops); phase 6 8699-10699 (faster backwards; 1.3 s per iteration on an RTX 4090). `runner_g1.npz` = iteration 10000. About 8 GPU hours in all |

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
python train.py --phase 6 --iters 2000 --run-name back6 --log-root logs --resume <v1b run> --ckpt model_8699.pt --final-stage
python export.py logs/bv_runner_g1/<run>/model_<N>.pt --back 2.5 --out ../runner_g1.npz   # weights + parity fixture
python parity.py logs/bv_runner_g1/<run>/model_<N>.pt ../runner_g1.npz          # env obs vs runner.py: 4.6e-6
python tb.py logs/bv_runner_g1/<run>                                              # training scalars
```

## License and provenance

- Trained from scratch (no motion data, no pretrained weights): the weights are part of this repository (MIT, the
  repository's `LICENSE`).
- The model is the library's G1 (`bodies/unitree_g1/model.xml`: MuJoCo Menagerie, BSD-3-Clause,
  `bodies/unitree_g1/LICENSE`).
- mjlab (Apache-2.0) and rsl_rl (BSD-3-Clause) are training tools only; nothing of them ships in `runner.py`.
- Compared and not used: robot_rl (arXiv 2603.25902; no license), AMP_Running_baseline (Apache-2.0 code; its policy
  learnt from LAFAN1/AMASS-style clips with unclear licences; it needs its own arm swing), AGILE and FALCON (in the
  library, walking speeds only).
