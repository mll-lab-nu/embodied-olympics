# GPU training kit

The official GPU training setup of the Engineer track. Every sport may adopt it; every part of it is optional for
the agent in the seat. The resource tiers restrict resources, not methods, so the kit is in the seat image of both
tiers. On a CPU-only seat the same code runs on the CPU.

```
          tools/images/train-kit                       bodies/gpu (robot library)                 a sport
   ┌────────────────────────────────┐      ┌───────────────────────────────────────┐   ┌──────────────────────────┐
   │ /opt/train (pinned venv)        │      │ chain.py   the match's execution chain │   │ seat/<robot>_robot_only  │
   │  torch 2.14.1+cu130             │      │            read from JointPD/Arbiter   │◄──│ seat/<robot>_chain.json  │
   │  warp-lang 1.17.0+cu12          │─────►│ twin.py    GpuTwin: MuJoCo Warp batch  │   │ sport.toml               │
   │  mujoco 3.11 / mujoco-warp 3.11 │      │ rl.py      rsl_rl VecEnv + runner      │   │  [seat.low.train_kit]    │
   │  mjlab 1.6.0, rsl_rl 5.4.2      │      │ mjlab_compat.py  actuator + entity     │   │ tests/test_gpu_kit.py    │
   └────────────────────────────────┘      │ parity.py  twin vs the CPU match world │   │  (parity, mandatory)     │
          COPY --from (generator)           └───────────────────────────────────────┘   └──────────────────────────┘
```

## The official seat GPU

A seat that gets a GPU (its Task's `taskspec.json` `seat_resources.gpus`, from `sport.toml [pool] gpus = 1`; in this
release the Tasks of the sport directories `amfootball`, `athletics`, `badminton_g1`, `baseball`, `basketball3x3`,
`beachvolleyball`, `javelin`, `soccer_hsl`, `tabletennis_g1`, `tennis_g1`; the Tasks of `billiards_g1`, `curling_g1`,
`drone`, `racing_full`, `soccer_ssl`, `stuntcar` run on CPUs only) gets **half an NVIDIA RTX PRO 6000 Blackwell: one
MIG 2g.48gb+gfx instance with 48 GB of GPU memory**. Equivalence: about 1.1 × an RTX 4090 (the earlier class was one
whole RTX 4090 with 24 GB per seat). One place holds it: `framework/task/defaults.toml [seat.gpu]`; the TaskSpec
writes `seat_resources.gpu_class = "rtxpro6000/mig-2g.48gb+gfx"` and `seat_resources.gpu_slice` (model, MIG profile,
memory, equivalence), and chapter 5 of the instruction states it. The pre-start check (`framework/backends/base.py
gpu_class_matches`) accepts only an instance of that profile: a whole card or another slice is not of the class (a dev
Run waives the row). The allocator (`tools/pool_alloc.py gpus`) hands each GPU seat its own MIG instance by its MIG
UUID (the compose `device_ids` and apptainer's `CUDA_VISIBLE_DEVICES` take it as they take an index). `nvidia-smi -L`
names an instance by its base profile (`MIG 2g.48gb` on the test VM), so the check compares the base; that the
instance is the `+gfx` variant is not visible there. The `+gfx` profile is the MIG profile with graphics support (EGL
rendering in the slice). The kit's torch build has sm_120 kernels (below), so the same image runs there. The
throughput numbers in section 5 were measured on A100, A40 and RTX 4090 cards, not yet on the official slice.

### Allocating the halves

A host whose RTX PRO 6000 is in MIG mode lists each instance under its GPU (`nvidia-smi -L` on the test VM, 10-31):

```
GPU 0: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: GPU-343b8ac5-...)
  MIG 2g.48gb     Device  0: (UUID: MIG-d795bb51-...)
  MIG 2g.48gb     Device  1: (UUID: MIG-3bb4d2a1-...)
```

- `tools/pool_alloc.py gpus()` turns that into one allocatable unit per instance (a GPU without MIG stays one unit);
  the Runner's ledger holds a unit per GPU seat, so the two seats of a duel get the two halves and a third GPU seat
  finds no room.
- A seat's unit is `RCB_POOL_GPU_<seat>` = the instance's MIG UUID: the compose `device_ids` (docker's NVIDIA
  runtime) and apptainer's `NVIDIA_VISIBLE_DEVICES` (`--nvccli`, `[gpu] isolation = "nvccli"`) take it as they take
  an index. Either way nvidia-container-cli puts only that instance's device and MIG capability nodes into the
  container: the other half (in a duel, the opponent's) cannot be reached, whatever the seat sets
  `CUDA_VISIBLE_DEVICES` to (with apptainer `--nv` it could: every capability node is in the container). The
  seat's GPU probe records every device it can create a CUDA context on (`platform/gpu.json` `usable`)
  and fails the Run when that is more than the seat was given. The seat's player and practice containers share
  the unit; the world's container (physics, referee, rendering) never gets a GPU.
- The pre-start check counts instances (`max_per_match`) and names each one "<GPU name> MIG <profile>". The listing
  gives the base profile only (`2g.48gb`), so whether an instance is the `+gfx` variant is not checked there.
- The seat's GPU usage meter (`framework/ckpt/gpu.py`) reads the parent GPU: a MIG instance's own utilisation is not
  separated yet.

## 1. What is pinned

| Package | Version | License |
|---|---|---|
| Python | 3.12.14 (the seat images' base, `python:3.12.14-slim` by digest) | PSF |
| PyTorch | 2.14.1+cu130 (CUDA 13.0 build) | BSD-3-Clause style, bundled third-party licenses |
| NVIDIA Warp | 1.17.0+cu12 (NVIDIA's release wheel, sha256 in the lock) | Apache-2.0 |
| MuJoCo | 3.11.0 | Apache-2.0 |
| MuJoCo Warp | 3.11.0 | Apache-2.0 |
| mjlab | 1.6.0 | Apache-2.0 |
| rsl_rl (rsl-rl-lib) | 5.4.2 | BSD-3-Clause |

The full lock (144 distributions) is `tools/images/train-kit/requirements.txt`. The image writes a license inventory
of every distribution to `/opt/train/LICENSES.md`. The nvidia-* CUDA libraries are NVIDIA's and come as PyPI wheels
with PyTorch. Image: `ghcr.io/mll-lab-nu/embodied-olympics:train-kit-1.0.1` (pinned in `tools/images/digests.json`; build with
`tools/build_images.sh train-kit`); the seat images start from `ghcr.io/mll-lab-nu/embodied-olympics:train-base-1.0.1`
(`./eo images pull train-base`, which also tags it under the name the seat Dockerfiles use).

Why these versions:

- **The match runs MuJoCo 3.3.7 (C, float64). The kit runs MuJoCo 3.11.** The only MuJoCo Warp release for 3.3.7 is
  0.0.2. It works, but the only mjlab that accepts it is 0.1.0, which predates mjlab's 1.x API. mjlab 1.0 and later
  need MuJoCo ≥ 3.4. Parity is the same on both stacks: open loop over 2 s, the T1's trunk was within 7.5 µm on
  3.11 and 6.2 µm on 3.3.7 + 0.0.2. So the kit pins the current, tested set, and every adopting sport's parity test
  is the compatibility gate.
- **NVIDIA Warp 1.17.0, not 1.18.0.** The CUDA 12 build of 1.18.0 cannot link MuJoCo Warp's blocked Cholesky
  kernels, which are used when a model has more than 32 degrees of freedom (e.g. the Booster T2). It fails with
  "nvvmAddNVVMContainerToProgram, may need newer version of nvJitLink" against nvJitLink 12.9. 1.16 and 1.17 work.
- **PyTorch's CUDA 13.0 build.** It has kernels for sm_75 through sm_120, so one image runs on the RTX 4090
  (sm_89, through the sm_86 kernels), the A100 / A40 and Blackwell (RTX PRO 6000, sm_120). The CUDA 12.6 build has
  no sm_120 kernels ("no kernel image is available" on Blackwell), and PyTorch 2.14.1 has no CUDA 12.8 build. The
  cost: **NVIDIA driver ≥ 580** (CUDA 13). A host with an older driver (570) cannot run the kit's torch on the GPU.
- **Warp stays on its CUDA 12 build.** Warp compiles its own kernels with its bundled NVRTC (targets up to sm_120)
  and does not use torch's CUDA libraries; 1.17.0+cu12 next to torch's CUDA 13 libraries passes the parity test on
  both the T1 and the T2 (the blocked Cholesky path).

## 2. The import-order rule

Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`. Another order can kill the process with
a segmentation fault (seen in a GPU-tier seat, 10-23). `bodies/gpu/_imports.py` does this, and every kit module
imports it first. It warns if warp was imported before torch.

```python
import sys; sys.path.insert(0, "/opt/robot/lib")      # in a seat; a repository checkout works too
from bodies.gpu import twin as T                       # torch, torch._dynamo, warp, mujoco, mujoco_warp
```

## 3. The official twin

`GpuTwin(model, chain, num_envs)` holds `num_envs` copies of the match robot, alone in the sport's robot-only model
(the match robot with the match's contact parameters, nothing else of the world). It drives them through the
match's **execution chain**. The chain is data (`<robot>_chain.json`, schema `eo-gpu-chain/1`), read from the robot
library's own controller objects:

| Step | What the twin does | Read from |
|---|---|---|
| 1. Row limiter | a non-finite value keeps the previous row's; then the joint ranges; then the body's rate limit (saturated and counted) | the model's ranges; the arbiter's speed limits |
| 2. Latency | the row acts `latency_physics_steps` later (a queue) | JointPD's delay; the sport's D |
| 3. PD | `tau = kp (q_t - q) + kd (qd_t - qd) + tau_ff` every physics step, on the sensed state if the body declares sensing | JointPD / Arbiter gains (an agent kp clipped only at the simulator's stability bound, bodies/gainbound.py; kd unbounded), feed-forward |
| 4. Motors | torque-rate limit, the vendor's torque-speed envelope, the torque limit | `servo.Actuators` |
| 5. Damping | `damping = "implicit"` (every legged body since g1-7 / h1-7 / t1f-3 / t2-3): the actuator carries `-kd qd` as its velocity bias, per world (`actuator_biasprm` batched), so MuJoCo Warp's implicitfast integrates it implicitly, as the match's MuJoCo C does; a clipped motor gets its clipped torque, except one braking its joint to a stop within the step | `servo.Actuators` (`implicit`, `inertia`) |

Joints the rows do not command are held at `hold_q` with their gains, e.g. a walking policy's stance. The twin also
supports the referee's hold of the free root (`reset(..., hold_root_s=...)`), batched resets, sensors and sites.

`chain.CpuChain` runs the same chain on MuJoCo C for one robot. Its equality with the library is tested bit for bit:
`bodies/gpu/tests/test_chain.py` covers the G1 and H1-2 arbiter; each sport's own test covers its controller.

```python
import torch
from bodies.gpu import twin as T
tw = T.GpuTwin("/opt/robot/booster_t1_23dof_robot_only.xml", "/opt/robot/booster_t1_23dof_chain.json",
               num_envs=4096)
st = tw.reset()                        # rest pose, stand height
for k in range(100):
    st = tw.step(tw.row + 0.05 * torch.randn_like(tw.row))   # rows (num_envs, n_joints): one control step
print(st["root_pos"][:4], T.throughput(tw))
```

## 4. mjlab + rsl_rl quickstart

**rsl_rl directly on the twin** (`bodies/gpu/rl.py`). `TwinEnv` is rsl_rl's `VecEnv`: one step is one control step
and actions become rows. It holds no task: a subclass defines `observations()`, `rewards()`, `terminated()` and
`reset_envs(ids)`. `runner(env, log_dir, iters)` is rsl_rl's `OnPolicyRunner` (mjlab's subclass) with mjlab's default
PPO configuration; `export(run, env, path)` writes the actor as numpy arrays for a match program without torch.

Seat kits ship environments and general libraries only: no task, reward function, curriculum, drill
preset, training example or trained example policy (DEVELOPING.md, standard C4).

**mjlab** (`bodies/gpu/mjlab_compat.py`). Use it to build your own `ManagerBasedRlEnv` (terrain, commands,
curriculum, domain randomization) with the match robot and chain:

```python
from bodies.gpu import mjlab_compat as MC
robot = MC.entity_cfg(model, chain)             # EntityCfg: the robot, rest pose, ChainActuatorCfg on every joint
sim = MC.sim_cfg(model)                         # SimulationCfg with the match model's <option>
floor = MC.floor_spec_fn(model)                 # SceneCfg.spec_fn: the match floor (friction, solref)
decimation = MC.decimation(chain)               # one action = one row = one control step
```

`ChainActuator` runs the same chain as the twin. Driven open loop with the same rows, an mjlab scene and the twin
agree to 1e-6 rad over 2 s (T1).

## 5. The parity test (mandatory for every adopter)

`bodies/gpu/parity.py` runs the twin (MuJoCo Warp, float32) against the CPU match world (MuJoCo 3.3.7, float64, in a
subprocess with the match's Python). It has three trials:

| Trial | What | Tolerance |
|---|---|---|
| open | the same rows on both sides (rest + 0.05 rad sines), root free | 2 s: root ≤ 1 cm, joints ≤ 0.05 rad |
| held | closed loop (`row = q_ref + 0.5 (q_ref - q)`), root held 0.5 m above the floor: the chain alone | 4 s: joints ≤ 0.002 rad, tracking error within 5 % |
| closed | the same controller, root free | 1 s: root ≤ 1 cm, joints ≤ 0.05 rad |

Each trial compares strictly only until the first impact the CPU side sees: the first landing (a robot–floor contact
pair back after 0.1 s without it, e.g. a foot set down again) in the open and closed trials, the first self-contact in
the held and closed trials. One MuJoCo Warp step agrees with one MuJoCo C step to float32 rounding (about 1e-6 rad/s on
the G1, damping implicit or explicit) in free motion and in resting contact, but the two contact solvers resolve an
impact differently (1e-2 rad/s in one step), so single trajectories diverge after it. MuJoCo Warp is also not
bit-reproducible: with the feet on the floor, two GPU runs of the same trial differed by up to 0.02 rad.

The strict trials run with the chain's joint sensing off on both sides. The twin draws its noise from torch's
generator and the CPU from numpy's, so with sensing on they would compare two noise samples: two seeds of the same CPU
chain on a G1 standing on its legs differ by 0.02–0.05 rad within 2 s. A chain with sensing gets a fourth check,
`sensing`, on the twin alone: its measured-minus-true joint angles and speeds (256 worlds, 0.5 s of physics steps, at
rest and at 2 rad/s) have the chain's standard deviations within 10 %.

```
/opt/train/bin/python -m bodies.gpu.parity --model M.xml --chain C.json [--cpu module:factory] --out report.json
```

`--cpu` defaults to `chain` (CpuChain). A sport may pass its own CPU robot simulator (`module:factory`, a
`parity_reference(model_path, chain)` in the sport's seat library).

Results on a Slurm cluster (an A40 and an A100-SXM4-40GB, driver 595, the kit image plus the match's MuJoCo under
apptainer; largest deviation within the strict window, the window in brackets; the A40's numbers, the A100's where
they differ):

| Robot (sport) | open: joints / root | held: joints | closed: joints / root |
|---|---|---|---|
| Booster T1 (soccer_hsl), vs robot_sim | 7e-6 rad / 8 µm (1.74 s, to the first landing) | < 1e-6 rad (4 s) | 1.0e-4 rad / 0.10 mm (2.24 s; A100 1.9e-5 rad) |
| Booster T2 (soccer_hsl), vs robot_sim | 5e-6 rad / 27 µm (2.0 s) | 1.3e-4 rad (4 s) | 1.1e-4 rad / 22 µm (2.0 s) |
| Unitree G1 + racket (badminton_g1), vs CpuChain | 1.7e-4 rad / 5 µm (0.96 s; A100 1.5e-3 rad / 64 µm) | < 1e-6 rad (0.47 s, to the first arm–body contact) | < 1e-6 rad (0.27 s) |
| Unitree G1 + paddle (`tests/test_twin_gpu.py`), vs CpuChain | 1e-6 rad / 15 µm (3 s) | 6.8e-4 rad (0.47 s) | 3.3e-4 rad / 4 µm (0.34 s) |

The badminton chain commands all 29 joints: its open-loop rows set the standing G1 rocking, and a foot lands again
at about 1 s. Compared over the whole 2 s with sensing on, as before the strict windows above, the same twin and
chain gave 0.014 rad (RTX 4090) and 0.022 rad (A100) with the damping explicit, and 0.093 rad with it implicit. That
comparison measured the two noise samples and the landing, not the twin. The same chain with the damping explicit
passes the strict windows by the same margins (open 4e-4 rad).

### Throughput

`twin.throughput`: robot control steps per second (one robot advanced one control step, through the whole chain).

| Robot (control step, physics steps per control step) | GPU | 1024 worlds | 4096 | 8192 | simulated s / wall s at 8192 |
|---|---|---|---|---|---|
| Booster T1 (20 ms, 4) | A100 | 185 k | 339 k | 389 k | 7 800 |
| | A40 | 181 k | 298 k | 321 k | 6 400 |
| Booster T2 (20 ms, 4) | A100 | 146 k | 263 k | 304 k | 6 100 |
| | A40 | 139 k | 203 k | 207 k | 4 100 |
| G1 + racket (10 ms, 10) | A100 | 60 k | 111 k | 131 k | 1 300 |
| | A40 | 56 k | 87 k | 103 k | 1 000 |


## 6. Adopting the kit in a sport

1. Ship the robot-only model of the match robot as one self-contained file: `model.self_contained(xml)` inlines the
   collision meshes and drops visual ones, and `model.same_physics` checks the result. Add a script that writes
   `seat/<robot>_chain.json` from the library's controller with `chain.from_joint_pd` or `chain.from_arbiter`. Examples: `soccer_hsl/seat/
   make_robot_only.py`, `badminton_g1/seat/make_twin.py`.
2. In `sport.toml`, list the two files in `[seat.low] files`. Add `[seat.low.train_kit]` with `twins = [{ name,
   model, chain }]` and `notes = [...]` (the sport's notes and its parity numbers; `read_first` is the old name).
   A sport with its own twin of the match world (`soccer_hsl` SoccerTwin, `badminton_g1` ShuttleTwin) lists its
   bullets under `world = [...]`: they come before the robot-only twin's, and that twin's own default is the match
   (everything that physically exists in it: field, ball or shuttle, both teams' robots; DEVELOPING.md, standard C4).
   `tools/generate.py` then does three things:
   - starts the seat image `FROM` the kit's seat base (`train-base-1.0.1`; the seat's python base with the kit's `/opt/train` as one shared
     layer: `tools/build_images.sh train-kit train-base`) and copies the kit's code into `/opt/robot/lib/bodies/gpu`;
   - checks the import in the image build;
   - writes the kit's facts into the instruction's chapter 5 (Resources & Practice), subsection "GPU training kit":
     the kit's Python and pinned versions, the CPU fallback when the seat has no GPU, the import order, the twins,
     the parity test's tolerances (`parity.TOLERANCES`), the README path and the sport's notes
     (`framework/task/instruction.py` `kit_lines`, from `generate.py` `kit_facts`).
3. Add the toolkit manifest entries with sha256 (`python3 -m skilleval.toolkit check seat/toolkit.toml --fix`):
   `gpu_training_env`, `gpu_twin`, `execution_chain`, and so on.
4. Add `tests/test_gpu_kit.py`:
   - the shipped chain equals the library's;
   - CpuChain equals the sport's controller bit for bit;
   - `parity.run(...)` has no failures on a GPU.

Adopted: soccer_hsl (Booster T1 / T2) and badminton_g1 (G1 + racket).

A sport may add its own objects to the twin in its seat library. badminton_g1 does it for the shuttle
(`sports/badminton_g1/seat/shuttle_gpu.py`, in the seat `/opt/ro/lib/shuttle_gpu.py`): `ShuttleTwin` subclasses
`GpuTwin` and runs the match's shuttle after every physics step (the flight, net, floor and court lines of `court.py`,
the racket contact of `contact.py` with the racket's velocity and effective mass from the twin's own kinematics and mass
matrix, the shuttle touching the robot's body by MuJoCo Warp's ray cast). Its parity test runs the match's own shuttle
code (`rally.py`, `world.py`) from the same initial conditions (`seat/shuttle_parity.py`). One robot per world; cross-world
state transfer: a hit's shot (launch state and time) can be mirrored and launched as another world's incoming shuttle
at a chosen control step.

## 7. MuJoCo Warp feature audit of the 16 core sports

Each world's MJCF was compiled with MuJoCo 3.11 and put on MuJoCo Warp (`put_model`, `put_data`, 4 worlds). It was
then stepped 100–200 times from its placed state and compared roughly with MuJoCo C (no NaN, similar contact
counts). The MJCF had no blocker in any sport. What remains is the Python physics each world applies between steps.
The audit was made while Season 1's sports were built; a sport's own GPU twin may have closed a gap since
(the badminton, humanoid soccer, wheeled soccer and tennis twins: DEVELOPING.md, standard C4-twin).

| Sport | MJCF under MuJoCo Warp | Verdict | What needs work |
|---|---|---|---|
| Table tennis G1 | runs; the ball's fluid drag and Magnus match C (bounce 0.2466 m both) | needs work | the G1 chain (kit), referee contact scans, serve writes |
| Badminton G1 | runs | **works** (with the kit's G1 chain and `seat/shuttle_gpu.py`) | the shuttle's flight, net, floor, body touch and the racket impact (`J qvel`, `solve_m`) are batched; no referee or opponent robot |
| Tennis (audited on an earlier H1-2 world; `sports/tennis_g1` has its own twin) | runs | needs work | build the G1 world; the ball is all Python (drag, Magnus, bounce, racket test) |
| RoboCup HSL 3v3 T1/T2 | runs from the reset state | needs work (adopted for the robot) | ball rolling resistance (`xfrc_applied`), referee writes |
| Beach volleyball G1 | runs | needs work (largest) | the ball is a mocap body with Python flight; ball–robot impulses in Python; FALCON |
| Basketball 3x3 G1 | runs, qpos within 7e-6 of C | needs work | ball aero via `xfrc_applied`; `eq_data` must be batched; runtime contype/conaffinity changes are not honoured by MuJoCo Warp |
| Baseball G1 | runs; NaN-risk warning on condim-6 pairs with zero rolling friction | needs work | ball aero; Python bat–ball impulse; batched `eq_data`; MJCF fix (rolling friction ≥ 1e-5) |
| Wheeled soccer SSL 11v11 | runs with nconmax ≥ 128 (at 64 the CUDA context crashed) | needs work | 1 kHz base PD, dribbler, kicker state machine, grip via `qfrc_applied` |
| Drone 5-inch | runs (a free body, RK4) | needs work | the whole vehicle is Python (`xfrc_applied`: rotors, drag, battery); the match observes an FPV image |
| Full-size racing car | runs | needs work | the whole car is Python (`mj_ray` suspension, tyres, drivetrain, aero); camera images |
| Stunt car | runs | needs work | jet thrusters and gas model via `xfrc_applied`; mass and inertia change at run time (batched model fields) |
| Curling G1 | runs (the delivery only) | needs work | ice friction computed in Python from contact forces; the stone's travel is an analytic model |
| Billiards G1 | runs (the stroke stage); from an unsettled state MuJoCo Warp went NaN where C auto-resets | needs work, table not supported | the table is pooltool (event-based, CPU): stop the twin at cue–ball contact; batched `eq_data` |
| Sprint 100 m G1 | runs, qpos within 8e-7 of C | **works** (with the kit's G1 chain) | optional running policy; disqualification contact changes at run time |
| Hurdles 110 m G1 | runs | **works** (with the kit's G1 chain) | hurdle resets are qpos writes |
| Javelin G1 | runs | needs work (small) | javelin aero via `xfrc_applied` while it flies |

Cross-cutting:

- 15 of 16 worlds trigger MuJoCo Warp's "at most 1 contact" warning for some CCD pairs (cylinders, capsule–mesh).
  The robots' feet are spheres, so ground support is unaffected.
- MuJoCo Warp precomputes the contact filter, so `geom_contype` / `conaffinity` changed at run time are ignored.
  `eq_data`, masses and friction need batched model fields.
- MuJoCo Warp has no auto-reset on bad accelerations. Training loops must detect NaN per world and reset.
- Undersized contact buffers can crash the CUDA context instead of reporting an overflow, so size `nconmax`
  generously (the twin's defaults are generous).

## 8. Known gaps

- The twin is the robot alone. Balls, shuttles and opponents are the sport's to add (badminton_g1 has its shuttle: section 6). Where a sport's physics lives
  in Python between `mj_step` calls (drag, impacts, vehicle models), it must be ported to batched torch before it
  can run on the GPU (section 7).
- The legs of a robot walked by a policy (e.g. FALCON in badminton) are held in the twin. The policy is not ported.
- float32 and a newer MuJoCo: statistics agree, single trajectories after impacts do not.
- Sensing noise is drawn from torch's generator: the match's distribution, not its numbers.
- Warp compiles its kernels into `WARP_CACHE_PATH` (the seat sets `/tmp/warp-cache`). Under apptainer with
  `--containall`, `/tmp` is a 64 MB tmpfs and the kernel cache does not fit: the process dies with a bus error (seen
  on a Slurm cluster). Bind a disk directory to `/tmp`, or point `WARP_CACHE_PATH` at one.
- MuJoCo Warp gives at most one contact for some CCD pairs (cylinder–cylinder, cylinder–box, capsule–mesh). It warns
  about this.
