# bodies/ — the robot resource library

The Embodied Olympics framework still has four parts: **players / sports / core / tools**. `bodies/` is not a fifth
part: it is the **robot resource library** the sports share (architecture decision "BPKG", 2026-10-08): robot models,
attachments mounted on the wrist, the one trusted limit / servo path, optional control libraries, and the conformance
tests for admission. The core does not import it and does not change because of it; sports take their robots from here,
and the generator copies the part a sport uses into the task's simulator directory.

## 1. What is in it

| Path | Content |
|---|---|
| `__init__.py` | The registry: `BODIES` (robots with a model), `ARMS` (arm entries with limits only), `CONTROLLERS`; `load_body(name)`, `assemble(...)`, `planner(name)` |
| `limits.py` | Arm-limit primitives (S-curves, `JerkLimiter`, `TorqueRateLimiter`, `check_rows`, measurement statistics). Used by fencing, **behaviour unchanged** |
| `servo.py` | **The one trusted limit / servo path**: `SetpointGenerator` (joint setpoints, limited in velocity, acceleration and jerk), `PlanarBase` (planar base, limited per axis in the robot's own frame or by the resultant vector), `Actuators` (the output stage: torque rate, the motor torque-speed curve, the torque limit; the only place that writes `d.ctrl`), `WalkCommand` (walking command: the real robot's joystick range; rate-limited only when the body declares it), `Servo` (combines the above), `check_row` (the check of a 10 ms target row) |
| `sources.py` | Declaration rules (stdlib only): every limit must have a source; shared by servo, the conformance tests and CI |
| `selfcollision.py` | **Self-collision** (§4.1): generates MuJoCo contact pairs from `body.toml [self_collision]`, records self-collisions during a match (`Monitor`), checks that the declaration matches the model |
| `contacts.py` | **Contacts between robots** (§4.2): `between(model, ["A_", "B_"])` lets several robots hit each other and each other's implements (sword, racket), but not themselves |
| `assembly.py` | Assembled configuration: robot + attachment + control libraries -> a configuration with a version hash |
| `conformance.py` | Admission conformance tests (the same checks for every robot, see §6) |
| `lod.py` | The generation tool for the mesh level of the players' images (`meshes_25k/`) (a developer step, never run in a match) |
| `control/` | Optional control libraries: `wholebody.py` (whole-body planner), `arbiter.py` (joint-group arbitration for legged robots + the joint-target plan interface), `kinematics.py` (FK / IK library for low-level players, a standalone file; when the model has self-collision pairs, IK avoids self-collision by default, §4.1), `opencontrol.py` (open whole-body joint control of the G1 / H1-2, the walking policy becomes an optional service, §5 item 7) |
| `hands/` | Attachments: `hands.toml` + one MJCF fragment per attachment (`paddle` in use; `racket`, `board`, `suction`, `epee`, `gripper` are drafts with geometry only; `epee` also has a sourced mass distribution: 0.455 kg, a standard epee) |
| `wheeled_humanoid/` | Rainbow Robotics **RB-Y1 M** (wheeled humanoid; MuJoCo Menagerie, Apache-2.0) |
| `unitree_g1/` | **Unitree G1** 29 DOF (legged; Menagerie, BSD-3-Clause). `body.py` has only the body (model, limits, actuation, rig), no policy code; the walking policies are separate modules, imported by name only when the rig uses them: the Unitree walking policy `unitree_walk.py`, the optional FALCON / AGILE (`falcon.py`, MIT; `agile.py`, Apache-2.0; see §5 item 6), the kick `kick.py`. Sports declare them in `[package] skill_code`; an Engineer seat gets only those listed in `sport.toml [seat.low] policies` (§5.1, `policies.toml`) |
| `unitree_h1/` | **Unitree H1-2** (legged; unitree_rl_gym, BSD-3-Clause), with the Unitree H1-2 walking policy |
| `galaxea_r1pro/` | **Galaxea R1 Pro** (wheeled humanoid; GalaxeaManipSim, Apache-2.0) |
| `tianji_marvin_pro/` | **Tianji Marvin Pro** (fixed-base dual arm) — **test use only**, see §8 |
| `abb_irb1100/` | **ABB IRB 1100-4/0.58 + a two-axis gantry** (the configuration of DeepMind's table-tennis robot); there is no cleanly licensed upstream model, so it is **an approximate model built from ABB's published dimensions** (exact kinematics, simple geometry, estimated masses), see `abb_irb1100/README.md` |
| `franka_panda/`, `franka_fr3/`, `kuka_iiwa14/` | Arm entries with limits only (`body.toml`): each sport's scene brings its own model (fencing uses the Panda) |
| `policies.toml`, `policies.py` | **The catalogue of preset policies** (§5.1): the platform policies an Engineer seat can get, the bodies they fit, the one line for the prompt, the commands, the source, the files that go into the seat and their sha256 |
| `realism.py` | **The body-realism rule A + B + C** (§3.1): each body declares its part and sources in `body.toml [realism]`, `problems()` checks it (CI L6), `set_armature()` writes the vendor armature into the model |
| `vendor_body.py` | Shared code of the **complete vendor model entries** (`MODELS`): the vendor's official MJCF, each joint's vendor limits / armature / motor curve, self-collision, the platform PD (with a default action latency; a sport may enable bounded gains and feed-forward, and joint-measurement noise); `mount`, `robot_only_xml`, `pd` |
| `gainbound.py` | **Simulation gain stability bound** (#417 option 4′, not a realism value): the stability condition of explicit PD h² kp + 2 h kd < 4 I, with I the smallest effective inertia of each joint 1 / (M⁻¹)ⱼⱼ (armature included, the rest pose + 200 seeded random poses); `python -m bodies.gainbound <body>` prints it, `--check` compares with `body.toml [lowlevel.stability]` |
| `sensing.py` | **Joint-measurement model** (realism layer B, #416): encoder quantization, position noise, velocity-estimate noise; values and sources in `body.toml [sensing]`; seeded, the same for both sides |
| `booster_t1_23dof/`, `booster_t2/` | **Booster T1 (23 DOF, with arms and head)**, **Booster T2 (31 DOF)**: Booster's official booster_assets MJCF (BSD-3-Clause), booster_train's motor model (peak torque, knee point, no-load speed, armature, parallel ankle / waist conversion), PD gains and control rate; registered in `MODELS`, no walking policy yet, for training (next step) |
| `booster_t1/` | **Booster T1** legged entry with limits only (`body.toml`, registered in `LEGS`): the soccer scene brings its own model (the sai-mujoco lower body) and walking policy; a sport writes `[legs] body = "booster_t1"` in `sport.toml`, and the legs run through `servo.Actuators` (`[motors]` motor curve + torque limit) and `servo.WalkCommand` |

Each robot directory with a model: `body.toml` (degrees of freedom, limits and their sources, servo gains, rest pose,
mount points), `body.py` (`mount` into a scene, `rig` actuation, `robot_only_xml` exports the robot alone), `model.xml`
(generated, do not edit by hand), `meshes/` (simulation meshes, in git), `LICENSE`, `tools/make_model.py` (the source
and change record; also generates `meshes_fine/`). Meshes come in three levels: `meshes/` (simulation, in git),
**`meshes_25k/` (the ~25k-face level for the players' images, in git**, decision D1 of 2026-10-08; `python -m bodies.lod
build <robot>` decimates it from the fine meshes, `lod.json` records the tool version, face counts and every file's
sha256, reproducible; `mount(..., lod="25k")`), `meshes_fine/` (the upstream original meshes, **not in git**,
`.gitignore`; without them `lod="fine"` falls back to `meshes/`).

## 2. Three concepts (plus an "assembled configuration")

1. **The robot body** (in the library): model, joints, actuators, **real limits**. The real limits are the values the
   vendor's controller enforces (SDK before URDF), never "unlimited"; an unpublished value is written as a labelled
   estimate.
2. **Control capabilities** (optional shared code; a sport decides whether to import it): walking policies (shipped
   with the robot, part of the body because the real robot ships with them), IK, the whole-body planner, control
   arbitration. They live in `control/` (and in the robot's own skills, such as the G1's `kick.py`). There is no
   mandatory lifecycle interface.
3. **Modes** (declared by the sport, not by the robot): high level / low level, program / direct and so on are declared
   in the sport's toolkit manifest and `sport.toml`; the robot only provides capabilities and does not prescribe how to
   play.

**Assembled configuration** = robot + attachment (hand or tool) + the control libraries the sport declares. It has its
own version hash (`assembly.py`): it changes when any of these changes: the robot's `body.toml`, `model.xml`, code,
simulation meshes, policy weights, the attachment's declaration and model, the control libraries, and the limit / servo
path (`limits.py`, `servo.py`). The task's `task.toml` records `robot_configuration = "<id>"`, the simulator directory
holds `bodies/configuration.json`; a sport can put it into its own `/spec` and results with
`bodies.assembly.recorded(sim_dir)`.

```python
from bodies import assemble
cfg = assemble("unitree_g1", "paddle", controllers=["wholebody"])
cfg.id      # "unitree_g1@g1-2+paddle+wholebody#<12-character hash>"
```

## 3. Real limits (the 2026-10-08 audit, approved values)

The sources are in each `body.toml` under `[limits.<group>.source]` (`S<k>` = an entry of `[sources]`; `ESTIMATE:` =
an estimate with its method; `DERIVED:` = derived from public data; `NOT PUBLISHED:` = nobody published it, not
limited, with the reason).

| Robot (revision) | Joints | Base / walking | Output stage |
|---|---|---|---|
| RB-Y1 (wh-3) | arm velocity URDF; **acceleration 15 rad/s²** (URDF 10 × the controller's maximum factor 1.5); torso, lift: URDF 5 × 1.5; jerk = 50 × acceleration (est.) | resultant velocity 1.5 m/s (product page), 2.0 m/s² (derived); **yaw acceleration 1.0 rad/s²** (SDK default); jerk 25 × (est.) | URDF torque |
| Galaxea R1 Pro (r1p-2) | **arm SDK {3,3,3,3,5,5,5} rad/s, acceleration / jerk = 1.5 × velocity**; **torso 1.5 rad/s**, acceleration / jerk 2.25 | **per axis** (robot frame): 1.5 / 1.5 m/s, **x 2.5, y 1.0 m/s²**, yaw 3 rad/s, 1.0 rad/s² (the documents contradict each other; the smaller value is taken) | datasheet / URDF torque |
| Unitree G1 (g1-6) | URDF velocity; acceleration, jerk: NOT PUBLISHED (the Unitree SDK does not limit them, the motor curve constrains them); **Unitree armature** | **walking command clipped to the Unitree joystick limits [0.8, 0.5, 1.57]**, no rate limit (Unitree's deployment `deploy_real.py` writes the joystick value directly every control cycle) | **motor torque-speed curve** (unitree_rl_lab) + URDF torque, all 29 joints |
| Unitree H1-2 (h1-6) | as G1; armature 0.01 from the official MJCF (Unitree did not publish it) | **[0.8, 0.5, 1.57]** | URDF torque + velocity limit (Unitree did not publish the H1-2's motor curve; under the realism rule we no longer estimate our own) |
| Marvin Pro (mp-2) | 180°/s; **acceleration 450 / 900 °/s² (SDK, enforced)**; jerk 50 × (est.); torque URDF | no base (any base motion is rejected) | URDF torque |
| Franka Panda / FR3 | the vendor's full set (velocity, acceleration, jerk, torque, torque rate) | — | fencing's servo |
| ABB IRB 1100 + gantry (abb-1) | velocity ABB (460/360/280/560/420/750 °/s); **acceleration: axes 1–3 derived from ABB's stop-category-0 data (30.9 / 20.3 / 22.2 rad/s²), axes 4–6 estimated**; jerk 50 × (est.); torque from DeepMind's simulation | **gantry per axis**: 2 m/s (DeepMind), 8 m/s², 200 m/s³ (est., as the table-tennis Franka's rail), drive force 4102 / 1499 N (DeepMind's simulation) | torque / drive-force limit |
| Booster T1 legacy entry (t1-2, limits only, used by the soccer world, `realism.LEGACY`) | legs: URDF velocity and torque (45 / 30 / 30 / 60 / 24 / 15 N·m); acceleration, jerk: NOT PUBLISHED | walking command [1, 1, 1] (the policy's training range), rate [2, 2, 4] /s (est.) | **motor torque-speed curve (est.)**: full torque up to 80% of the URDF velocity, down to 0 at the URDF velocity; URDF torque |
| Booster T1 23 DOF (t1f-1) / T2 (t2-1), complete models | velocity = booster_train's no-load speed, torque = the motor peak (T1 legs 98.8 / 68 / 68 / 130.5 / 73.1 / 17.2, T2 legs 135 / 132 / 72); armature booster_train; acceleration, jerk: NOT PUBLISHED | no walking policy (for training) | **booster_train motor curve** (full torque before the knee point, linear down to 0 at the no-load speed; the braking side keeps the peak), all joints |
| KUKA iiwa 14 (iiwa14-limits-3) | velocity KUKA; **acceleration = 10 × velocity (Air Hockey Challenge)**; jerk 50 × (est.); torque rate (est.) = torque × 1000/87, 1000/12 per second of the corresponding Franka joint | — | — |

### 3.1 The realism rule: A + B + C

Every legged / humanoid body in the library is modelled by the same rule (`realism.py`, sources in `body.toml
[realism]`, checked by CI L6):

| Layer | Content | Where |
|---|---|---|
| A body (every mainstream sim-to-real framework has it) | official URDF / MJCF; joint position ranges; the vendor's torque limits; the vendor's armature (rotor inertia × gear ratio²); the vendor's joint velocity limits; the platform's PD formula and default gains at the vendor's control rate; self-collision | the sections of `body.toml`, `[motors] armature`, `[controller]`, `[self_collision]` |
| B actuation (common, affects match results) | action latency as in the vendor's own code (`[realism] action_latency_ms` + source `action_latency`; Booster T1 / T2 20 ms, booster_train trains with 10–40 ms; Unitree G1 / H1-2 0, neither unitree_rl_lab nor unitree_rl_gym adds latency, low-level loop 500 Hz), a property of the body, applied by the body's PD, `vendor_body.JointPD`; since core 0.5.0 the sport side has no reaction delay D, an action takes effect at e = r + L); torque–speed curves only as the vendor published them (G1: Unitree; T1 / T2: booster_train); a body without a vendor curve has only the torque limit + velocity limit; on bodies whose real low-level interface accepts gains and torque (`[lowlevel] interface = "gains+torque"`: Unitree LowCmd, Booster LowCmd), the Engineer track may send any non-negative kp / kd and feed-forward torque per joint, as with the real LowCmd (#417 option 4′); without gains, the vendor's real-robot deployment values apply (legs `[walk]`, waist and arms `[lowlevel.default]`, T1 / T2 `[controller]`); every torque passes the vendor curve and the torque limit, so however high the gains, the torque never exceeds the motor limit; the PD's damping term is integrated implicitly (`[controller] pd_damping`, stable for any kd), and the gains have only a numerical simulation-stability bound (`[lowlevel.stability]`, `gainbound.py`: the stiffness term is computed explicitly over the physics step h, kp_max = 4 I / h², kd has no bound), unrelated to realism; gains above it are clipped to it and recorded; joint measurements carry real-robot-level noise (`[sensing]`, `sensing.py`: encoder quantization, position noise, velocity-estimate noise), the PD and the seat see the same reading, seeded, the same for both sides (#416) | `[realism]`, `[motors]`, `[lowlevel]`, `[sensing]` |
| C objects and contacts (sport side, our evidence) | ① general calibration (every sport): balls, implements, playing surfaces and contacts between objects (friction, restitution) calibrated to real measurements with sources; ② random execution error (per sport): actions that scatter on the real robot get a seeded random error | each sport's `sport.toml` and world code |
| Dropped | heating (I²t), bus power, torque rate / acceleration / jerk of legged joints, back-EMF braking, motor curves we estimated ourselves | — |
| Kept | what real arm vendor controllers enforce (libfranka velocity limits, jerk, torque rate and reflexes; KUKA); the vendor's walking interface (`WalkCommand`'s command range and rate) | `limits.py`, `servo.py` |

State of each body: G1 (g1-6) Unitree armature (7520-14 0.0102, 7520-22 0.0251, 5020 0.0036, 2 × 5020 0.0072, 4010 0.0043), written into every joint by `mount()`; action latency 0 (Unitree's code); default gains are Unitree's real-robot walking deployment values; hip roll 139 N·m per the rev_1_0 URDF (Unitree's files disagree, 88 / 139, see body.toml); H1-2 (h1-6) drops the estimated curve and keeps only the torque limit + velocity limit, armature stays at the official MJCF's 0.01 (Unitree did not publish it); Booster T1 (23 DOF) and T2 are new complete model entries, with booster_train's values for all joints.
**Legacy entry**: `booster_t1` (lower body only, 45 / 60 N·m, an estimated curve, heating, a 1 kW bus) is kept as it is for the 2 v 2 soccer world (`sports/soccer`), registered in `realism.LEGACY`; `sports/soccer_hsl` uses the complete `booster_t1_23dof` / `booster_t2` since world revision soccer-rc-9 (`[models] bodies`). Once `sports/soccer` has switched too, it and the heating / power stages of `servo.Actuators` are removed.
Open: whether C ② random execution error extends to every sport; which T1 torque limit counts (booster_train / the 23-DOF URDF 98.8 / 130.5, or the booster_gym URDF and the paper 45 / 60).

#### How a sport uses this

1. **A and B's curves / armature take effect automatically with a library body**: `sport.toml` names the library body
   (`[body] name = "unitree_g1"` etc.), mounts it into the scene with `load_body(...).mount()` (the vendor armature is
   written into every joint in `mount()`), and the torques go through the library's one path (`control.Arbiter`,
   `servo.legged_layout`, or `vendor_body.pd`) into `servo.Actuators` (vendor curve + torque limit).
   The sport declares nothing more; a sport that bypasses this path and writes `d.ctrl` directly gets no curve.
2. **Action latency**: `[realism] action_latency_ms` is applied by the PD of the complete vendor model entries
   (`vendor_body.pd`, T1 23 DOF / T2: 20 ms); G1 / H1-2 have 0 per Unitree's code, go through `Arbiter`, and the
   command timing follows only the core's e = r + L.
3. **C is done by the sport itself, in its own `sport.toml` and world code**: ① ball, implement, field and contact
   parameters calibrated to real values with sources; ② actions that scatter on the real robot get a random execution
   error, generated from the match seed, with an independent random stream per player
   (`docs/conventions/racket_serve_zh.md` §6). C has no common `sport.toml` section and CI does not check it; the sport
   lists it in its README's realism table.
4. **Gains have no source-based bound, only the simulation stability bound** (#417 option 4′): a `control.Arbiter` plan
   may carry any non-negative kp / kd; a kp above the numerical simulation-stability bound (`arb.kp_max`, computed from
   `[lowlevel.stability]` and the physics step) is clipped to the bound and a `gain_clipped` event is recorded
   (`gain_clipping()` counts per joint); negative values are rejected; kd has no bound (the PD's damping term is
   integrated implicitly, see below); the sport's own plans (the reference player, platform skills) are treated the
   same.
   A plan without gains: the legs use the walking policy's gains, the waist and arms `[lowlevel.default]` (Unitree's
   real-robot walking deployment values). To let Engineer-track players set their own gains and feed-forward torque, a
   sport uses `OpenArbiter(rig, gains="capped", feedforward=True)` (only on bodies with `[lowlevel] interface =
   "gains+torque"`), and for the complete vendor model entries `vendor_body.pd(..., gains="capped", feedforward=True)`.
   **PD integration** (G1 g1-7, H1-2 h1-7, T1 t1f-3, T2 t2-3, `[controller] pd_damping = "implicit"`): the PD's damping
   term is integrated implicitly, as Isaac Lab's ImplicitActuator and mjlab's MuJoCo position actuators do.
   `servo.Actuators.write(d, tau, kd)` puts -kd·qd into the actuator's velocity bias (`biasprm[2] = -kd`, `ctrl = tau +
   kd·qd`) on motors the output stage did not clip; the force at the start of the step is still tau, and MuJoCo's
   implicitfast integrator treats the damping implicitly, stable for any kd; a clipped motor (torque curve, torque
   limit) is already saturated and gets the clipped torque explicitly, consistent with MuJoCo ≥ 3.4 and MuJoCo Warp
   skipping the velocity derivative of clipped actuators; the exception is a clipped torque that brakes and would stop
   the joint within the step (|qd|·I < h·|tau|): there the implicit damping is kept, otherwise a full step at full torque
   reverses the joint, and on weak motors (the G1 wrist, 5 N·m, kd 20) that becomes a flip every step.
   The stiffness term is still explicit, so kp keeps the stability bound 4 I / h² (G1 knee 216800, never reached in
   practice). With explicit PD at 1 ms the kd bound of the G1's shoulder yaw and wrist is 7.88–9.96, below Unitree's
   deployed kd 10: that is why it became implicit; the former `kd_floor` was removed. The GPU twin (`bodies/gpu`)
   writes the actuator bias per world by the same rule. `bodies/tests/test_gain_bounds.py` tests that the G1's
   shoulder yaw and wrist do not chatter at kd 8 / 10 / 20.
5. **Joint-measurement noise is off by default**; a sport turns it on: `Arbiter(rig, sensing=seed)`,
   `vendor_body.pd(..., sensing=seed)`; `OpenArbiter` turns it on by default with `gains="capped"` or
   `feedforward=True` (seed 0); the sport should pass the match seed. Corresponding robots on the two sides use the same
   seed and the same stream number (numbered by role, not by side), so their noise sequences are the same. When a seat
   toolkit has to reproduce the match locally, ship `bodies/sensing.py` with it.
   The HSL world keeps it off until the T1 gait v2 (10-28).
6. After a body revision changes (e.g. the G1's armature in g1-5, the default gains and the stability bound in g1-6,
   the implicit damping in g1-7), the sport re-records its goldens, re-runs the feasibility gates, and
   `tools/generate.py` regenerates the tasks.

## 4. Limits and servo: one path, no bypass

Each robot's `body.py` builds its own servo in `servo.py` (`wheeled_layout` / `legged_layout`); a sport drives it
through the robot's rig (`rig.begin_step`, `rig.apply`), or (arms with limits only) with `limits.JerkLimiter` +
`limits.TorqueRateLimiter` / `servo.Servo`. Three layers:

1. **Command layer** `rig.check(u, u_prev, u_prev2)`: range, per-step velocity; given `u_prev2` it also checks the
   acceleration (the base per axis or by the resultant vector, by its mode). The walking command is clipped to the real
   joystick range and rate-limited.
2. **Setpoint layer**: every 1 ms physics step, the reference interpolated from the 10 ms target goes into
   `SetpointGenerator` / `PlanarBase`; the setpoint's velocity, acceleration and jerk never exceed the declared values
   (with a margin for the overshoot of discrete steps). On top of the cascade of `limits.JerkLimiter` it adds a position
   loop that "brakes by acceleration and jerk together": with SDK values of very small jerk such as the R1 Pro's (1 s to
   reach full acceleration), the former square-root law overshoots and oscillates.
3. **Output stage** `Actuators.write`: torque rate (where a value is published) -> motor torque-speed curve (where
   published) -> torque limit -> `d.ctrl`. This is the only place in the library that writes actuators.

Not changed: real motion caused by collisions and external forces (audit D9: recorded, not prevented); the MJCF's
joint ranges.

### 4.1 Self-collision (part of B0, 2026-10-09)

A real arm cannot pass through its own body, and neither can it in simulation. The cause: in the promo video the G1's
arm went into its torso while playing table tennis (up to about 12 cm deep), because all of the library robots' geoms
were contype 4 / conaffinity 0 (they hit nothing of each other, themselves included). Now each robot's `body.toml
[self_collision]` declares which parts hit each other, and `selfcollision.py` turns that into explicit MuJoCo `<pair>`s
in `mount()` (named `<prefix>selfcol_<i>`) without changing contype / conaffinity, so contacts between two robots and
between a robot and the venue are unchanged.

- **Parts**: by body name (prefix removed), regexes split the robot into `left_arm` / `right_arm` (single arm: `arm`)
  and `body` (torso, waist, head, pelvis, legs, base and wheels, pedestal); an unmatched body follows its parent body,
  and one hanging under an arm is that arm's **tool** (paddle, sword, racket, board); what a fixed-base arm stands on
  (pedestal, gantry carriage, rail cart) counts as `body`.
- **Rules**: arm × body (legs included), left arm × right arm (tools included), tool × the links of its own arm; a
  single arm such as the Franka also enables `same_arm` (links two or more joints apart hit each other, consistent with
  MuJoCo's own parent-child filter); a legged robot's legs (`left_leg` / `right_leg`) enable `leg_leg` (left leg ×
  right leg) and `same_leg` (the same leg more than one joint apart, e.g. shin × foot; the 2026-10-10 audit: the legs
  passed through each other when the walking policy stepped sideways). `ignore_geoms` excludes sensor bodies (the
  strike boxes of the G1 and H1-2 for kicking).
- **Exclusions**: two automatic classes are not listed — the same rigid group (a link, its mount, its tool) and two
  rigid groups only one joint apart (the joint housings overlap by design; MuJoCo's own parent-child filter does the
  same); every other exclusion is written in `[[self_collision.exclude]]`, two body regexes + a reason each. The
  current list:

  | Robot | Enabled pairs (with a paddle) | Declared exclusions | Reason |
  |---|---|---|---|
  | G1 (g1-4) | 544 (leg × leg 125) | none | the meshes do not overlap structurally in the standing pose or random poses; torso × shoulder pitch is parent-child (automatic) |
  | H1-2 (h1-4) | 349 (leg × leg 56) | torso × shoulder roll | the shoulder's second link: at the zero pose (the arm pose the walking policy was trained with) its mesh touches the torso exactly (0.0 mm), otherwise standing alone would record a permanent self-collision; from the upper arm (shoulder yaw) on, contacts as usual |
  | RB-Y1 (wh-4) | 223 | chest (torso_5) × shoulder arm_1 | the shoulder housing: the chest's fitted capsule (radius 0.149 m) covers the shoulder socket and overlaps by up to 3 cm in 29% of legal poses (the render meshes also overlap 1.8 cm at the mount, a model issue); from the upper arm arm_2 on, contacts as usual |
  | R1 Pro (r1p-3) | 189 | chest (torso_link4) × shoulder link2; shoulder bracket × the same side's link2 | the shoulder housing: link2 turns inside the bracket, and the fitted boxes / capsules overlap by up to 1.9 cm in 52–66% of legal poses; from the upper arm link3 on, contacts as usual |
  | Marvin Pro (mp-3, test only) | 121 | bracket (base) × shoulder arm_1 | the bracket's chest box covers both shoulders and already overlaps 0.6 / 1.3 cm in the standing pose, in 80% of legal poses |
  | Franka Panda (panda-limits-2) | each sport's scene | none | only the automatic ones (parent-child, flange × tool, link0 × pedestal) |
  | ABB IRB 1100 + gantry (abb-1) | 74 | none (`same_arm` off) | arm links 1–6 and the paddle against the gantry (frame, beam, carriage) and the arm's base, the paddle against the arm; link against link is not checked: ABB's axis ranges are the mechanical design, and the approximate geometry is coarser than the real robot at the elbow and wrist and would block poses the real robot reaches |

  The RB-Y1's other arm (`[rest] other_arm`) shoulder roll 0.30 -> 0.40: before, the upper arm's collision capsule was
  0.4 cm inside the chest in the standing pose; now it is 1.2 cm away.
- **Consequence**: physically blocked (contact parameters: MuJoCo's default condim 3, friction 1, solref 0.005 1 — the
  shells are hard; the default 0.02 lets a servo pushing at its torque limit press the arm 2 cm into the body). The
  servo does not know (neither does the real controller): the arm presses against the robot itself and the PD torque
  rises to the limit.
- **Record**: each rig's `apply` calls `Monitor.update` once per physics step; `rig.self_collisions()` gives the event
  count (a pair of geoms starting to touch; repeated contacts within 20 ms count once), contact time, peak normal force
  and **the peak of the 10 ms mean force**, impulse, deepest penetration, and the worst pairs. A 10 ms mean force above
  `warn_force_n` (20 N: the default threshold of the Franka collision reflex, libfranka; the other robots have no
  public value, so the same number is used, labelled an estimate) counts as one **warning**. **Recorded only, not
  penalized**: how to judge it is the user's decision (proposal in the PR). The sport puts this record into the match
  record.
- **Checks**: `python -m bodies.selfcollision check` (each robot, each hand: no enabled pair intersects in the standing
  pose; no pair intersects in more than 95% of 200 random legal poses — that is a structural overlap at the mount and
  must be written as an exclusion; no unused exclusion); conformance item 9 also verifies "it blocks": the arm drives at
  its velocity limit towards a target 8–11 cm inside the body; with self-collision on the penetration stays < 1.5 cm
  (measured 0.1–0.6 cm), with it off ≥ 3 cm; `tools/ci/check-robot-limits.py` L4 (the declaration, stdlib), L5
  (geometry, CI installs mujoco), S4 (the generated block in the sport's own scene matches the declaration).
- **Arms in a sport's own scene** (Franka): `sport.toml [self_collision]` names the `body` and each scene's name
  mapping (prefix, suffix, the world geoms that belong to the pedestal); `python -m bodies.selfcollision scene
  sports/<sport>` writes the contact pairs into the scene file's generated block; CI's S4 checks it.
- **IK that avoids self-collision**: `solve()` of `bodies/control/kinematics.py`, when the model has self-collision
  pairs, by default keeps every pair moved by the solved joints at least `self_min_dist` (2 cm) apart: a pair within
  5 cm gets one row of distance constraint (closest points, separation normal, the `mj_jac` point Jacobian), the step is
  projected onto the constraints with the smallest change, and a line search on the true distances follows (no pair
  closer than 5 mm, so a long step cannot pass through a thin link); an unreachable target leaves a position error
  instead of putting the arm through the chest. `avoid_self_collision=False` is the former solver (bit-identical). Test:
  `python -m bodies.control.test_selfcollision_ik` (G1, H1-2).
- Off: `mount(..., self_collision=False)`, `robot_only_xml(..., self_collision=False)` (for comparison experiments; not
  allowed in official matches).


CI (`tools/ci/check-robot-limits.py`, stdlib only) checks: every robot's limits have sources; every robot's servo is
built in `servo.py` and nothing else in the library writes `.ctrl`; every sport that references a library robot
(`[arm] body`, `[legs] body` or `[body] name`; `[legs]` must use `servo.Actuators` and `servo.WalkCommand`) imports and
uses this path, defines no limiter of the same name, does not patch the `limits` / `servo` modules or the rig's servo,
and does not loosen limits with `scaled(k>1)`. A sport whose scene has a library robot without referencing the library
gets only a warning (currently: table tennis, tennis, badminton, basketball, air hockey — audit G1, left to each sport's
PR).

### 4.2 Contacts between robots (2026-10-11)

By default the library's robots do not hit each other (§4.1: contype 4 / conaffinity 0): two robots pass through each
other, and a sword tip passes through the opponent's body. A sport that needs robots to touch (fencing, basketball,
soccer) calls `contacts.between(model, prefix list)` after compiling: the collision geoms of robot k get its "body bit",
the contact geoms on its hand also an "implement bit" (from bit 16 on, two bits per robot, clear of the low bits the
sports and the library use); each robot hits the others' bodies and implements, and does not hit itself through these
bits (self-collision still goes through the contact pairs of §4.1); everything that could touch before still can (bits
are only added, never removed); visual geoms and sensor boxes (the G1's kicking `*_strike`) are left alone.

**Trap**: MuJoCo's broad phase first filters body pairs by `body_contype` / `body_conaffinity` (the bitwise OR of the
bits of the geoms on the body, computed at compile time); changing only the geoms' bits after compiling is not enough
and the robots still pass through each other; `between()` recomputes both (fencing and basketball both ran into this
during screening). Checks: conformance item 2 "robots touch each other" (two robots placed overlapping: 0 contacts with
the library default, > 0 after the call, self-contacts unchanged), `python bodies/tests/test_contacts.py`.

## 5. How a sport uses a robot + an attachment

1. `sports/<sport>/sport.toml`:

   ```toml
   [body]
   name = "wheeled_humanoid"
   hand = "board"                 # bodies/hands/hands.toml
   arm = "right"
   controllers = ["wholebody"]    # optional: the bodies/control/ libraries used
   ```

   `tools/generate.py` copies the robot (without `meshes_fine/` and `tools/`), `hands/`, `limits.py`, `servo.py`,
   `sources.py`, `assembly.py` and the declared control libraries into the task's `environment/sim/bodies/`, writes
   `configuration.json`, and `task.toml` records `robot_configuration`. Stage 1 of `tools/check` checks that the robot,
   the attachment and the control libraries exist, and that a robot with `status = "test-use"` is not used in a
   sport with `publish = true`.

2. Build the scene: start from your own world MJCF and mount one robot per player:

   ```python
   import sys; from pathlib import Path
   ROOT = Path(__file__).resolve().parents[1]             # sim/ in a task, sports/ in the repository
   sys.path.insert(0, str(ROOT if (ROOT / "bodies").exists() else ROOT.parent))
   from bodies import load_body
   import xml.etree.ElementTree as ET, math, mujoco
   B = load_body("wheeled_humanoid")
   world = ET.parse("scene/my_world.xml").getroot()
   for seat, (pos, yaw) in {"A": ((0, -3, 0), math.pi / 2), "B": ((0, 3, 0), -math.pi / 2)}.items():
       info = B.mount(world, f"{seat}_", pos, yaw, hand="board", accent=(0.1, 0.3, 0.9, 1))
   model = mujoco.MjModel.from_xml_string(ET.tostring(world, encoding="unicode"))
   ```

   Robot geoms are contype 4 / conaffinity 0 (they do not hit each other); world geoms the robots should touch get
   conaffinity bit 4; the attachment's contact geoms are contype 1 / conaffinity 1 (the sport adds its own `<pair>`s).
   The scene of a legged robot must declare `<compiler angle="radian">` and give the ground conaffinity 4.

3. Actuation: `rig = B.rig(model, "A_", hand="board")`; `rig.place(data, u)` sets the initial pose (the servo setpoints
   synchronized); every 10 ms control step compute the next target `u` (`rig.check(u, u_prev, u_prev2)` says what
   exceeds a limit), call `rig.begin_step(data, u)`, then for each of the 10 physics steps `rig.apply(data, u_prev, u,
   j)` followed by `mujoco.mj_step`. Do not write this robot's `data.ctrl` yourself.
   The controlled vector `u`: wheeled = `[base_x, base_y, base_yaw, lift, waist, arm_0..6]`; legged = `[walk_vx,
   walk_vy, walk_wz, waist_pitch, waist_yaw, arm_0..6]` (the legs belong to the walking policy).

4. High level: `WholeBodyPlanner(B, hand).plan(...)` of `bodies/control/wholebody.py`: given "the tool at a pose and
   velocity after n steps", it outputs rows of `u` at 100 Hz. It plans by the velocity limits; the servo guarantees
   acceleration and jerk during execution; rehearsal uses the same servo. A legged robot is planned on its planar copy.

5. Low level: `B.robot_only_xml(hand=...)` is the robot model alone (for the low-level seat); the joint-group
   arbitration and the "joint-target plan" interface of legged robots are in `bodies/control/arbiter.py` (usable on the
   G1 and H1-2; the kick skill only on the G1), the IK library is `bodies/control/kinematics.py`.
   The arbiter's parameters (decisions D3 / D4 of 2026-10-08, `body.toml [lowlevel]`): at most one plan per 20 ms, each
   row held 10 ms (zero-order hold), at most 300 rows, the gain limit is the highest value on record for the real robot
   (`[lowlevel.source]`, #416); after the kick skill the legs go back to the walking policy without a ramp, after a plan
   with a 0.3 s ramp; if stability is not confirmed within 2 s, the player's walking command is let through (recorded,
   not rejected). Groups combine freely, e.g. G1 table tennis: the legs to the walking policy (`walk`), the player
   plans the waist and arms (`plan(d, ["waist", "arms"], Q)`). All legged robots share this code, the joystick limits
   and the motor curves; it is shared code a sport's action layer may choose, not a lifecycle a robot must implement.

6. The G1's walking policy can be swapped: the default is Unitree's policy (legs only); optionally **FALCON**
   (LeCAR-Lab, MIT, arXiv:2505.06776: trained in IsaacGym on the whole 29-DOF G1, with the arms moving and external
   forces on the hands during training; `falcon.py`, weights `policy/falcon_g1_29dof.npz`, source, gains and parameters
   in `body.toml [walk.falcon]`) or **AGILE** (NVIDIA WBC-AGILE, Apache-2.0, arXiv:2603.20147: trained in Isaac Lab, legs
   only, with the arms and waist yaw of the standing robot moving randomly during training; `agile.py`, weights
   `policy/agile_g1_velocity_height.npz`, source, gains and parameters in `body.toml [walk.agile]`). The sport chooses:
   `rig = B.rig(model, "A_", hand="paddle", walker="falcon")` (or `walker="agile"`). `u`, `begin_step` / `apply` /
   `check` / `kick` are unchanged, and every torque still passes the servo's output stage (motor curve, torque limit).
   How FALCON differs:
   - The legs use FALCON's PD gains; the waist and arms still belong to the sport (`u`); FALCON takes the arm targets
     and the waist yaw as commands (in training the waist roll / pitch commands are always 0; here they are 0 too); the
     two wrists' PD targets get FALCON's balance residual added (at most 0.05 rad, updated every 20 ms, bypassing the
     setpoint generator; without it a standing robot slides away within seconds).
   - The walking command is clipped first to the joystick limits, then to FALCON's training range ±1 (yaw at most
     1 rad/s); a speed below 0.2 m/s counts as 0, and with no turn either (< 0.2 rad/s) the robot stands without
     stepping.
   - With the arms flailing over the whole joint range at the velocity limit, FALCON falls more easily than Unitree's
     policy (neither falls with swings within ±0.6 rad).
   - The arbiter (`control/arbiter.py`) supports it too: `Arbiter(B.rig(..., walker="falcon"))`, the legs to FALCON
     (`walk`), the waist and arms `plan` / hold as usual, FALCON sees the step's arm targets and waist yaw; the wrist
     residual is added as before (planned wrists too); handing the legs back ramps to FALCON's standing pose and resets
     its observation history.
   - AGILE: the legs use its PD gains (the same as FALCON's); the waist and arms still belong to the sport (`u`); AGILE
     reads only the 29 joints' measured positions and velocities, not the arm targets, and has no residual (none needed:
     standing 60 s drifts 4.5 cm, nearly all in the first 5 s); the command is clipped first to the joystick limits,
     then to the training range (vx −0.5…1.5, vy ±0.5, yaw ±1 rad/s), a norm below 0.1 counts as 0, height command
     0.72 m (the training walking height); after a reset the first frame fills the observation history (as in
     training). In training the arms and waist are at zero while walking, so walking with other arm poses (the
     library's rest pose included) is outside training (measured: it still walks steadily). In the arbiter it takes the
     same code path as FALCON.
   - Conformance test 3b checks each optional policy: output matches the ONNX, stands, walks as commanded,
     deterministic; and under the arbiter: stands, walks as commanded, swings both arms fast while walking, hands back
     after a leg plan, deterministic.
   - Comparison of the two (under the arbiter, G1 without hands; in brackets: a 0.5 kg stick in the left hand, the arm
     in a holding pose): drift standing 60 s FALCON 2.2 cm (27 cm, yaw 1.7 rad), AGILE 4.5 cm (3.8 cm); vx 0.8 -> 0.77
     (0.79, with 0.08 m/s sideways and 0.22 rad/s yaw) vs 0.79 (0.81); vy ±0.3 -> 0.23 / −0.25 (0.15 / −0.34) vs
     ±0.31 (0.31 / −0.27); yaw ±1 -> 1.00 / −0.94 (0.60 / −1.01) vs ±0.97 (0.95 / −0.96); after a fast swing of both
     arms (both shoulders ±1.4 rad, 0.25 s) and a hold, drift over the next 3 s at most 0.02 (0.42) vs 0.01 (0.006)
     m/s; arms flailing over the whole joint range at the velocity limit (20 standing + 20 walking) fell 8/40 (15/40)
     vs 0/40 (2/40). AGILE's weaknesses: turning in place below about 0.7 rad/s barely turns (at 0.35 rad/s only
     0.03–0.05 rad/s remain after the first second; turning while walking at 0.2 m/s or more is normal), and standing
     its pelvis is at 0.67–0.70 m, about 5 cm lower than FALCON's (0.74 m) (Unitree's policy 0.78 m). The default is
     still Unitree's policy; behaviour on main is unchanged.
   A sport that switches to FALCON / AGILE re-records its goldens in its own PR.

7. **Open whole-body joint control** (`control/opencontrol.py`, the user's decision of 2026-10-18: in engineer mode
   every joint of the G1 / H1-2 is given directly by the agent, the legs too; the pretrained walking policy becomes an
   optional service). A sport writes `["arbiter", "opencontrol"]` in `sport.toml [body] controllers` (it is built on
   the arbiter, both files must be copied) and constructs `OpenArbiter(rig, gains="fixed", feedforward=False)` instead
   of `Arbiter(rig)`; a sport that does not construct it is not changed at all (a new file, no existing file changed,
   goldens bit-identical).
   - **Command** `arb.command(d, q=..., walk=..., qd=..., tau=..., kp=..., kd=...)`: `q` are joint position targets in
     the arbiter's order (legs left 6 right 6, waist / torso, left arm 7, right arm 7; G1 29, H1-2 27): one row of all
     joints, or one row of the waist and arms only (n − 12, the legs keep their owner), or up to 300 rows (one per 10 ms
     control step; after the last row it stays the target, like Unitree's LowCmd). A command stays in force until the
     next one; the sport calls it at its own control rate.
   - **Ownership** (every control step, recorded in `owner_log`): the legs belong to the walking service (`walk`) or the
     agent (`plan`), decided by the latest command concerning the legs: a command with `walk` hands the legs to the
     walking service from the next step on (no ramp, no wait for a stability confirmation; the agent chooses the
     moment); a command with all n targets and without `walk` hands the legs to the agent from the next step on. Waist
     and arms: once the agent has given a target they are the agent's; before that (and after `release`) the body holds
     them (the arbiter's hold, as now). The walking service never drives the waist and arms; the only exception is the
     G1's `walker="falcon"` (FALCON with arm actuators), which adds the wrist residual (≤ 0.05 rad × kp) while it owns
     the legs; for arms fully owned by the agent use `falcon_legs` / `agile` / the Unitree policy. No skills: `kick()`
     is rejected.
   - **Walking service**: the robot's walking policy runs every 20 ms as usual, whoever owns the legs; while the agent
     owns the legs it runs "in the shadow" (reads the true state, keeps its memory current, its output is not
     executed), so `walk` takes over at once, and `observe()["walker"]["targets"]` gives its latest leg targets (to
     copy, blend or ignore). The walking command is clipped to the real joystick range and rate-limited as before; it is
     zeroed when the agent takes the legs.
   - **Limits** (B0): targets are **saturated, not rejected** — each row is clipped to the joint range first, then by the
     velocity limit to ≤ velocity × 10 ms from the previous step's target (the first row after taking the legs from the
     walking service counts from the measured position, as `arbiter.plan` does); `qd` is clipped to the velocity limit,
     `tau` to the URDF torque; each joint's saturation count can be queried (`saturation()`), and a group starting to
     saturate records an event. A malformed command (shape, non-finite numbers, fields the sport did not enable) is
     rejected and nothing changes. Every torque still passes `servo.Actuators` (motor curve, torque limit).
   - **The PD is fixed by the platform** (default `gains="fixed"`): Unitree's real-robot walking deployment gains, the
     legs `body.toml [walk] kp / kd`, the waist and arms `[lowlevel.default]` (the same deploy_real configuration); the
     joints the agent owns get no gravity compensation. A sport may choose `gains="capped"` (the agent gives any
     non-negative gains, as with the real LowCmd; only the numerical simulation-stability bound applies, values above
     it are clipped and recorded) and `feedforward=True` (feed-forward torque allowed, e.g. the gravity compensation
     `kinematics.py bias()` computes). The default is not torque control.
   - **Joint measurement** (`sensing.py`, `[sensing]`): the PD, the walking policy and `observe()` read the encoder
     reading (quantization + position noise + velocity noise), not the simulation's exact state; on by default with
     capped gains or feed-forward (`sensing="auto"`, seed 0; the sport should pass the match seed, the same seed and
     stream number on both sides), otherwise on only when the sport passes a seed.
   - **Observation** `arb.observe(d)`: joint positions, velocities, motor torques, the current targets, each group's
     owner, the walking service (whether it owns the legs, the command, its latest leg targets), the pelvis IMU
     (quaternion, angular velocity, gravity in the body frame), this step's saturation; `base` (the pelvis's world
     position and velocity) is not a real sensor, and the sport decides whether to give it. `arb.spec()`: the numbers
     for `/spec` (joints, groups, ranges, velocities, torques, platform gains, motor curves, walking service).
   - **Toolkit** (generic, no skills): `kinematics.py` (whole-body FK / IK / Jacobians / centre of mass / `bias()`) and
     the robot-only model (`kinematics.export_robot_only`, floating base, with legs).
   - Tests and feasibility: `python bodies/tests/test_opencontrol.py` (with walking commands only, bit-identical to
     `Arbiter`; ownership; limits; agent standing + squatting; the agent copying the shadow walker does not blow up;
     walk -> agent -> walk switching does not fall; determinism), `--report` gives the numbers.

### 5.1 Preset policies of the Engineer seat: one list (10-31)

Which platform preset policies (walking, kicking, learned skills) an Engineer-track seat gets is declared by the sport
as one list in `sport.toml`:

```toml
[seat.low]
policies = []          # default: empty = nothing is given
```

It is only a setting of the Engineer track: no new mode, track or separate leaderboard. The selectable entries are in
the library's catalogue `bodies/policies.toml` (reader: `bodies/policies.py`, `python3 -m bodies.policies check |
table`). Each entry states: id, the bodies it fits, the one line for the prompt (what it is and how to use it), the
commands and fields it provides, the source (repository + commit + licence, or "platform-trained" + the training
record, or model-based code the platform wrote), the files that go into the seat with their sha256, and the world-side
services it needs.

The generator (`tools/generate.py` `policy_problems` / `policy_context`) enforces the list:

- Every id must be in the catalogue and fit the sport's body; its `requires` must be listed too.
- The seat holds exactly the listed policies' files: if a file of a listed policy is missing, or the seat holds a file
  of an unlisted policy (compared by content, licence texts excepted), generation stops; the release check
  (`framework/task/practice.py`, kind `policies`) checks the whole seat image again.
- If any command the Engineer action layer provides is provided only by an unlisted policy (e.g. `walk`), generation
  stops: either list the policy, or reject the command in the action layer (as soccer_hsl does today: forbidden on
  this track).
- Chapter 5 of the prompt: with an empty list no policy is mentioned; otherwise one line per policy (`- Platform
  policy: ` + the catalogue's line). Only what is there is written, never what is not. `prompt_lint` checks that these
  lines match the list one to one.
- The task records the list: `taskspec.json` `tools.policies`, `environment/sim/taskspec.json` `policies`,
  `manifest.json` `sources.policies` (each policy's source and file sha256), and every match's verdict `verdict.json`
  `diagnostics.policies`; an empty list is recorded as `[]`.
- Experiment arms (`--variant controller=NAME` of #474, `sports/<sport>/variants/NAME/arm.toml [decl]` laid over
  sport.toml) may swap in another list with `[decl.seat.low] policies = [...]`, through the same checks.

The selectable policies (generated from the catalogue; after changing the catalogue regenerate with `python3 -m
bodies.policies table`):

<!-- policies table: python3 -m bodies.policies table -->
| id | policy | bodies | commands | source | files in the seat |
|---|---|---|---|---|---|
| `falcon` | FALCON (G1 walking and balance) | unitree_g1 | `walk` | LeCAR-Lab/FALCON @ `a967a6d84`, MIT | LICENSE.falcon, falcon.py, falcon.toml, falcon_g1_29dof.npz |
| `falcon_lowerbody` | FALCON lower-body actor (basketball3x3's port) | unitree_g1 | `walk` | LeCAR-Lab/FALCON @ `a967a6d84`, MIT | LICENSE.FALCON, falcon_g1_29dof.npz, falcon_policy.py |
| `agile` | AGILE (G1 velocity-height walking) | unitree_g1 | `walk` | nvidia-isaac/WBC-AGILE @ `6830cf995`, Apache-2.0 | LICENSE.agile, agile.py, agile.toml, agile_g1_velocity_height.npz |
| `unitree_walk` | Unitree RL walking (unitree_rl_gym) | unitree_g1, unitree_h1 | `walk` | unitreerobotics/unitree_rl_gym @ `276801e46`, BSD-3-Clause | LICENSE.unitree_rl_gym, g1_deploy_mujoco.yaml, h1_2_deploy_mujoco.yaml, motion.npz, unitree_walk.py, unitree_walk.toml |
| `g1_kick` | G1 model-based kick | unitree_g1 | `kick` | platform code: model-based | kick.py |
| `sai_t1_walk` | T1 lower-body walking (booster_soccer_models) | booster_t1 | `walk`, `stand` | SaiResearch/booster_soccer_models @ `c742ca866`, MIT | NOTICE.md, lower_t1.yaml, lower_t1_control.pt |
| `hsl_loco` | T1 / T2 learned walking (RLSKILL loco) | booster_t1_23dof, booster_t2 | `walk`, `stand` | platform-trained: RLSKILL (handoff rlskill_1027.md) | loco.npz, skills.py |
| `hsl_getup` | T1 / T2 learned get-up (RLSKILL getup) | booster_t1_23dof, booster_t2 | none | platform-trained: RLSKILL (handoff rlskill_1027.md) | getup.npz, skills.py |
| `hsl_kick` | T1 / T2 learned kick (RLSKILL kick) | booster_t1_23dof, booster_t2 | `kick` | platform-trained: RLSKILL (handoff rlskill_1027.md) | kick.npz, skills.py |
| `hsl_receive` | T1 / T2 learned receive (RLSKILL receive) | booster_t1_23dof, booster_t2 | `receive` | platform-trained: RLSKILL (handoff rlskill_1027.md) | receive.npz, skills.py |
| `hsl_dribble` | T1 / T2 learned dribble (RLSKILL dribble) | booster_t1_23dof, booster_t2 | `dribble` | platform-trained: RLSKILL (handoff rlskill_1027.md) | dribble.npz, skills.py |
<!-- /policies table -->

## 6. How to add a robot (admission)

1. **Source and licence**: the model and meshes must be redistributable (the licence file goes into the robot's
   directory, with an entry in `NOTICE`); `tools/make_model.py` records the repository and commit it came from and what
   was changed; the fine meshes are not in git and are generated by it. A robot with an unclear licence can only be
   marked `status = "test-use"`, stated at the top of its README.
2. **Limits and sources**: every limit group of `body.toml` (joint groups, base, walking) needs velocity, acceleration,
   jerk and torque (base: velocity, acceleration, jerk and the three yaw counterparts; walking: command range, rate),
   each with its source in `[limits.<group>.source]`; an unpublished value is written as `ESTIMATE:` (with the method)
   or `NOT PUBLISHED:` (with why it is not limited). Values the SDK / controller enforces come before the URDF.
3. **Servo**: `body.py` builds the servo with `servo.wheeled_layout` / `servo.legged_layout` (or `servo.Servo` +
   `servo.Actuators` directly), and `rig.apply` writes the actuators only through it; the API matches the existing
   robots (`mount`, `rig`, `robot_only_xml`, `place`, `sync`, `begin_step`, `apply`, `check`, `tool`). Register it in
   `BODIES` in `__init__.py`.
4. **Conformance tests**: `python -m bodies.conformance <name>` passes everything (run in a sport image; needs mujoco):
   1 limits with sources, licence, source tool; 2 two robots compile in one scene, the exported model and the mounted
   kinematics agree; 3 the servo reaches its targets (legged: walks without falling within the real command limits);
   4 under an aggressive reference the setpoints and torques stay within the limits and `check()` rejects rows over
   the limits; 5 the players' image level `meshes_25k/` is committed and agrees with `lod.json`, and it and the fine
   meshes agree with the simulation kinematics (with the fine meshes missing, only the 25k level is compared);
   6 deterministic replay; 7 the assembly hash is stable; 8 the optional control libraries run on it (report).
5. **Self-collision**: `body.toml [self_collision]` (§4.1): parts, rules, `warn_force_n` and its source, the exclusion
   list (a reason for each); `python -m bodies.selfcollision check <name>` passes.
6. `tools/ci/run_all.sh` passes (including `check-robot-limits.py`).

Results of 2026-10-08: the five robots and the three arm entries all PASS. Recorded differences (WARN, kinematics not
affected): several robots' fine meshes and decimated meshes (simulation level, 25k level) differ in shape (e.g. the
RB-Y1's `LINK_2_0`, `LINK_3_0`, `m_base_5` differ by 15–18 cm: the upstream OBJ has a few isolated large triangles that
decimation removes; the rest are small features merged); under the KUKA's new acceleration the velocity of
`limits.JerkLimiter` (the primitive fencing uses) exceeds by 0.7%, `SetpointGenerator` does not.

## 7. Maintainers

The library is maintained by the project maintainers (see `CONTRIBUTING.md` and `NOTICE`). Each robot's maintainer is
whoever brought it into the library; a change to the values of `body.toml` bumps its `revision` and re-runs the
conformance tests. A sport that upgrades a robot it uses re-records its goldens in its own PR.

## 8. Tianji Marvin Pro: test use only

The `body.toml` of `tianji_marvin_pro` has `status = "test-use"`. The model comes from a vendor-related RoboTwin fork
(KLMmotion/marvin_pro_robotwin, MIT); **a public release needs Tianji's written confirmation**. Until then it can only
be used in sports with `publish = false` (`tools/check` refuses otherwise).

## 9. Known gaps

- Only fencing enforces arm limits through this path; table tennis, tennis, badminton, basketball and air hockey are not
  connected yet (audit G1–G5, each sport's PR).
- The whole-body planner plans by velocity limits only; at the R1 Pro's SDK acceleration (4.5 rad/s²) a swing is slowed
  down visibly by the servo, and fast events are basically not playable (audit D5: a body for slow events). The RB-Y1
  table tennis has to be re-measured at 15 rad/s² (audit §7.3 #10).
- The H1-2 has no motor curve (Unitree did not publish one); only the torque limit + velocity limit. The braking side of
  the motor curve keeps Y2 constant with speed, per the diagram in unitree_actuators.py (its code also lets the braking
  torque decay, which would leave a joint pushed past X2 without braking).
- No attachment has actuator limits (audit G10): the first sport that really drives a gripper / suction cup adds a real
  gripper's values.
- A joint's actual velocity (physics, not the setpoint) may exceed the limit under impacts and PD tracking; per audit
  D9 it is only recorded.
- Self-collision (§4.1): the KUKA iiwa 14 (air hockey) has no `[self_collision]` yet; the sports using the Franka
  (table tennis, tennis, badminton, fencing, basketball) connect it in their own `sport.toml [self_collision]`; until
  then CI only warns. The collision geometry is the upstream fitted capsules / boxes / convex hulls, coarser than the
  real shells, which is where the shoulder-housing exclusions come from; a finer convex decomposition comes later.
