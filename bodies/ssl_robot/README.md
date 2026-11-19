# bodies/ssl_robot

A **RoboCup Small Size League robot** after TIGERs Mannheim's v2020 generation, for the wheeled 5v5 soccer sport
(`sports/soccer_ssl`). Interface: internal design notes (plus
`substep` and `step_world`, below). Report: internal design notes.

> **The model is our own approximation from published dimensions.** No SSL team publishes a URDF or MJCF; TIGERs'
> CAD has a non-commercial licence and ER-Force's none, so none is used. `body.py` builds simple solids from
> `body.toml [geometry]` (each value with its source); `tools/make_model.py` writes `model.xml` (one robot alone).
> **The dribbler is a contact model plus a capped grip** (declared deviation, "Dribbler" below). **The kicker pushes
> the ball through contact**: a solenoid-driven plunger (flat) or chip shovel (45 deg) on a slide joint hits the ball;
> no ball velocity is ever written ("Kicker" below).

## Use

```python
import mujoco
from bodies.ssl_robot import body as SSL
h = SSL.mount(spec, "blue_1", "blue", 1, pose=(-1.0, 0.5, 0.0))   # into a mujoco.MjSpec (world-frame pose)
model = spec.compile(); data = mujoco.MjData(model)
rig = SSL.rig(model, data, h, limits=None)        # None = body.toml; a dict may only TIGHTEN (ValueError otherwise)
rig.set_base_target(x, y, yaw, t=None, v_end=(0, 0))   # world frame -> {"status": ok|late|clipped, "eta"}
rig.set_base_velocity(vx, vy, w, hold_s=None)          # the velocity mode (the firmware's interface): body frame
                                                       # (x forward, y left), no position goal -> {"status", "until"}
rig.set_wheel_speeds([w_fr, w_fl, w_bl, w_br], hold_s=None)   # the same through body.toml [drive] (least squares)
rig.kick(speed, mode="flat" | "chip", armed_for=0.0)   # -> "ok" | "clipped" | "kicker_not_ready" | "disarmed"
rig.dribble(rpm)                                       # -> "ok" | "clipped"
SSL.step_world(model, data, rigs)    # ONE 10 ms control step of all robots (the fast path, use this): every rig's
                                     # step, then 10 x (one vectorised PD for all + each rig's 1 kHz parts; mj_step)
rig.state()                          # own state only: pose, vel, vel_body, dribbler rpm / deflection / engaged,
                                     # kicker charge / armed, ball_in_beam (the break beam), target, eta
rig.take_events()                    # [{"event": "kicked" | "kick_expired" | "kicker_not_ready" | "kick_clipped" |
                                     #   "base_resync" | "base_timeout", "t": ..., ...}]
```

* The velocity mode (sports/soccer_ssl's Engineer track): `set_base_velocity` drives the base's setpoint generator
  by velocity (`RatePlanarBase.step_vel`: the library's PlanarBase step with the reference moving at the commanded
  velocity, placed where the cascade's position term vanishes, so the same speed, acceleration = braking, jerk and
  yaw limits and the same velocity -> acceleration -> jerk laws as the position mode, no position goal). The
  command holds for `hold_s` (default body.toml [drive] `command_timeout_s`, 0.1 s); not renewed by then the
  setpoint brakes to rest at the limits (event `base_timeout`) and the robot holds that pose (the position loop).
  `set_base_target` ends the velocity mode and a velocity command ends a pose target. The model has no wheels:
  `set_wheel_speeds` maps four wheel speeds onto the body velocity that fits them best (body.toml [drive],
  ESTIMATES after TIGERs' drive train) and reports the misfit as slip. `state()["base_cmd"]` is the velocity
  command in force.
* The per-robot path `rig.step(m, d)` once per control step and `rig.substep(m, d)` before every `mj_step` gives
  bit-identical results (test) but is slower.
* `qpos` of the joints `<name>_x`, `<name>_y`, `<name>_yaw` is the robot's world pose; `qpos0` is the mount pose.
  The scene's `compiler.degree` is respected (MjSpec defaults to degrees).
* Contacts: the ball (sports/soccer_ssl/sim/ball.py) has priority 1; the chassis pieces and the kicker's two faces
  have priority 2 (restitution about 0.6 with the ball, ER-Force; the kicker faces damped), the dribbling bar
  priority 3 (TPU). Robot against robot: the convex outline `<name>_hull_outer` on collision bit 2 (group 3,
  invisible); the thin pieces around the dribbler opening would let two fast robots slide into each other.  A ball-only box `<name>_hull_core` (collision bit 4, group 3; ssl-5) sits behind the front half of the dribbler
  cover: the 22 mm cover let a fast rising ball pass its middle and lodge inside the chassis. A world's ball must
  accept bit 4 (conaffinity 1 | 4). The
  kicker's parts `<name>_plunger`, `<name>_chip` (geom group 2, which the break beam does not see) touch balls and
  other robots, not the robot itself, its dribbler or the world body's geoms (carpet, walls).
* Each robot has two more joints, `<name>_plunger` and `<name>_chip` (slides, 0 at rest) with the motor actuators
  `<name>_m_plunger`, `<name>_m_chip` (the coils, written only by the kicker).
* The grip writes `data.qfrc_applied` (changes of its own contribution only). A world may clear `xfrc_applied`,
  never `qfrc_applied`.

## Specification (body.toml has every source)

| | value | source |
|---|---|---|
| Size, mass | 178 x 148 mm, 2.62 kg | TIGERs 2020 ETDP Table 1 |
| Front | flat chord 71.5 mm from the centre | Sumatra `center2DribblerDist` [config] |
| Base | 3 m/s, 4.7 m/s^2, braking 5.9 m/s^2 (the whole acceleration while braking, ssl-4), jerk 235 m/s^3 (est.), 20 rad/s, 50 rad/s^2 | speed: TIGERs 2026 ETDP 3.2; acceleration: ssl-simulation-setup TIGERs spec (ssl-3; the 2025 logs: keepers 3.1-4.7) |
| Drive force cap | 15.7 N per axis (2.62 kg x 6 m/s^2), yaw 1.26 N m | derived |
| Flat kick | max 8.5 m/s, sigma 3 % of the speed, direction 1 deg (est.); a plunger pushes the ball | TIGERs 2020; ZJUNlict 2024 |
| Chip kick | max 5.5 m/s at 45 deg (apex 0.79 m, first landing 3.2 m measured); a 45 deg shovel pushes the ball | Sumatra [config] |
| Capacitor | full in 2 s; a kick at v needs (v/vmax)^2 stored and uses 25 % x (v/vmax)^2 (a max kick: 0.5 s) | TIGERs 2020 3.2 |
| Dribbler | 14 mm TPU 60A bar on a damped hinge (8 deg swing), 17000 rpm, 0.031 N m, axis 36 mm high | TIGERs 2024, 2022, 2020; KIKS 2023 |
| Ball coverage | <= 19.8 % (the kicker plunger's face at rest stops the ball) | TIGERs 2020; rules 3.2.4 (20 %) |
| Break beam | across the opening 70 mm ahead of the centre at the ball's centre height (est.) | TIGERs 2020 2.3 |
| Vision pattern | centre 50 mm (blue / yellow), four 40 mm dots (pink / green) by id | rules 3.2.5, figures 5-6 |
| Side colour | a 40 mm band (0.085-0.125 m) all round but a +-15 deg camera window in front: 25 % of the side area; blue team dark navy, yellow team pale cream (one dark, one bright, not the pattern's saturated colours); visual only | rules 3.2.3 (>= 20 %, visible from all sides) |

## Dribbler

**Contact model** (always on): the bar spun by its motor through a P speed loop saturated at the torque limit
(TIGERs 2024 2.2), backspin pulls the ball against the bar; the carrier swings back on its damped hinge.
Measured with `tools/dribble_lab.py` (ZJUNlict's TestDribble replayed: hold the ball, accelerate at 3 m/s^2,
speed when the ball is 3 cm off; sport ball and carpet): forwards carried to 3 m/s; backwards lost at 0.93 m/s
(3000 rpm) / 2.73 m/s (8000 rpm); **sideways lost at 0.54-0.57 m/s and turning at 2.9-3.1 rad/s whatever the bar
friction (1.0-2.0), speed (300-15000 rpm), torque (0.005-0.06 N m), softness or the ball's floor contact**. A
spinning bar slides on the ball, so its kinetic friction points along the spin; the real soft bar's contact patch
cannot be had from a rigid contact. Receiving: 1 m/s caught, 2-5 m/s mostly not (3000 rpm).

**Capped grip** (`assist.py`, `body.toml [dribbler_assist]`, on by default): a horizontal spring-damper on the ball
towards its held point, force capped at 0.5 N (a push of about 0.75 N takes the ball; a robot pushes with up to
15.7 N), engaged when the ball reaches the beam at <= 5 m/s, released beyond the measured dribbling limits of real
robots, at a kick, or when the dribbler is off. The release speeds are set so that the same test loses the ball
at ZJUNlict's measured values:

| with the ball (3 m/s^2) | lost at (measured here, 3000 rpm) | published | grip releases at |
|---|---|---|---|
| backwards | 2.28 m/s | 2.3 m/s (ZJUNlict v2023; v2019 3.9) | 1.9 m/s |
| sideways | 2.61 m/s | 2.6 m/s (v2023; v2019 3.9) | 2.3 m/s |
| turning on the spot | 9.32 rad/s | 9.3 rad/s (v2023; v2019 12.9; KIKS 3.5) | 9.1 rad/s |
| forwards | carried to 3 m/s (the base's limit) | not published | none |
| stop from 1.5 m/s at 3 m/s^2 | held | not published | - |
| receiving 1-4 m/s (+-15 mm, +-10 deg) | 100 % caught, rebound <= 2 cm | TIGERs about 5 m/s | catch <= 5 m/s |
| receiving 5 m/s | 60 % (3000 rpm), 100 % (8000 rpm) | | |
| receiving 6-7 m/s | 0 % | | |

At 8000 rpm and above the contact alone holds the ball backwards beyond 2.3 m/s (2.8 m/s; at 10000 rpm to the
base's 3 m/s): within ZJUNlict's v2019 robot (3.9 m/s) but beyond v2023 (README of the report: a user decision).

## Kicker

**The ball is pushed by the kicker's parts through MuJoCo contact; nothing writes its velocity.** `kicker.py`,
`body.toml [kicker_model]` (every value with its source; most are ESTIMATES: no team publishes its kicker's
mechanics):

* **Parts.** The flat kick's plunger (0.06 kg) slides along the heading; at rest on its rear end stop its face is
  the face that stops the ball at 19.8 % coverage, 6.9 mm behind a ball held at the bar, spanning the ball's centre
  height up behind the bar. The chip shovel (0.04 kg), a wedge under the ball's lower back, slides at 45 deg with its
  face square to the slide, so it pushes the ball up and away from the dribbling bar (which it never jams on). Each
  has a 30 mm stroke, a weak return spring (100 N/m) and critically damped end stops; the face contact is critically
  damped with a 4 ms time constant (the old fixed face's: the same ball reception), the end stops 2 ms. The coil is
  a motor actuator on the part's joint, so the robot feels the reaction (an 8.5 m/s kick of a held ball: the robot
  recoils at about -0.3 m/s until the plunger's end stop and the base's servo take it back).
* **The coil's force.** At most 10 N while the part travels its first 8.5 mm (a solenoid pulls weakly while its
  plunger is outside the coil), so the face meets the ball at about 1.5 m/s; then the force F with a quadratic rise
  over 1 ms, until the impulse F x 3 ms is delivered. A ball held at the bar is first touched 10 ms after the
  discharge (the chip 8 ms) and leaves 16-20 ms after it.
* **Why the soft start.** MuJoCo's soft contact turns a fast impact on a ball resting on the carpet into a hop
  (friction at the carpet and the normal force are solved together; a ball that goes from rest to v within one 1 ms
  step leaves with about 0.25 v upwards): with the full force from the discharge, flat kicks hopped 3-40 cm at
  2.5-9 m/s. With the soft start a flat kick hops 1-3 mm (the old velocity-setting model: about 1 mm).
* **Calibration.** F for a commanded speed comes from the table `calib_<mode>_v` / `calib_<mode>_f`, measured by
  `tools/kick_calib.py` (`--write`): a robot at rest, the ball resting at its bar, dribbler off. The exit speed is
  almost linear in F (36.6 N per m/s flat, 29.0 N per m/s chip above 1.5-2 m/s: the impulse). `--check` replays
  commanded kicks: the speed error is below 0.1 % in that case at 2-8.5 m/s (+1.2 % at 1 m/s), +0.5 to +1.9 % with
  the dribbler at 1000 rpm (2-8.5 m/s), +0.4 to +2.6 % at 3000 rpm; the chip within 0.5 % (resting ball, 1-5.5 m/s)
  and 2 % with the dribbler on (2-5.5 m/s).
* **Scatter.** The coil acts for the commanded speed times (1 + 0.03 N(0, 1)) (S6). The part's line of motion and
  face yaw by 3.4 deg N(0, 1) per shot (play in its guide); the bar and the carpet hold the ball, which follows 0.30
  of it: direction sigma 1.1 deg measured (`--scatter`, 40 seeds; `dir_err_deg` in the event is the part's yaw).
* **Events.** `kicked` comes when the discharge is over (coil off, part on its way back, no ball on the face): `t` is
  the last physics step of the contact (the fire time if nothing was touched), `t_fire`, `ball` (the break beam at
  the discharge), `touched`, `speed_cmd`, `speed_set` (the scattered speed), `speed` and `v_ball` (the ball's
  velocity measured as it leaves), `drive_n`, `dir_err_deg`. One discharge at a time: a kick commanded meanwhile
  fires when the part is back. The capacitor, `kicker_not_ready`, `kick_clipped`, `kick_expired` are unchanged.

What changes in play (the physics now decides):

| case | result |
|---|---|
| flat kick, ball resting / held (1000 rpm), 1-8.5 m/s | on target (above); hop 1-4 mm |
| flat kick, ball held at 3000 rpm | +0.4 to +2.6 %; hop about 14 mm (the face's friction turns the ball's backspin into lift) |
| chip 5.5 m/s, ball resting / held at 1000 / 3000 rpm | 44.6 / 46.2 / 49.7 deg; apex 0.79 / 0.83 / 0.91 m; first landing 3.22 / 3.25 / 3.11 m |
| robot moving at 0.5 / 1.5 / 2.5 m/s, held ball, 4 m/s kick | 4.55 / 5.54 / 6.54 m/s (the robot's speed adds, as before) |
| armed kick of a ball rolling in at 2 / 3 / 4 / 5 m/s (4 m/s kick) | 4.10 / 4.21 / 4.28 / 4.39 m/s; the plunger meets the ball 22-28 ms after the beam, after it bounced at the bar: hop 3 / 11 / 35 / 54 mm |

## Speed

`tools/bench.py`: 10 robots, all driving to new random targets every second, dribblers on, one ball, this host
at load about 50: **3.1-3.5 x real time** (before: 0.41 x, the setpoint generator at 1 kHz per robot). The setpoint
generator (`RatePlanarBase`: bodies/servo.py PlanarBase with its tracking gains KP/KV 10/50 for a 10 ms step;
the library's 60/300 chatter at 10 ms) runs once per control step; the 1 kHz PD follows its knots by cubic Hermite
interpolation; `step_world` does one vectorised PD for all robots. `tools/planarbase_rate.py` compares the three:
the same peaks (speed <= 0.995, acceleration and jerk 1.000 of the limits), the same arrival times (+0.01-0.04 s
at 100 Hz), no overshoot; the library's gains at 100 Hz: 72 sign flips of the yaw acceleration, 2.4 cm overshoot.

## Admission

`python bodies/tests/test_ssl_robot.py` (23 tests). `bodies/conformance.py` is written for the arm robots'
interface (an XML mount with a hand, the 12-coordinate `u`, `robot_only_xml`, joint targets, self-collision of
arms) and does not apply to a planar robot; its items map to: 1 declared -> `test_limits_declared_with_sources`;
2 scene -> `test_ten_robots_one_scene_poses_and_patterns`; 3 servo + 4 limits -> `test_base_reaches_goals_within_limits`
(knots and interpolated setpoints within speed / acceleration / jerk, goals within 1 cm), `test_sport_may_only_tighten`;
5 appearance: one level of simple solids (n/a); 6 replay -> `test_deterministic_replay`, `test_group_path_equals_rig_path`;
7 assembly: `bodies.assemble("ssl_robot")` hashes body.toml, model.xml and the code as for every robot;
9 self-collision: one rigid chassis with a hinged dribbler (excluded pairs), no arms (n/a). The robot is
registered in `bodies.PLANAR` (not `BODIES`, whose library-wide checks call the arm interface).

## Known gaps

* PlanarBase keeps the base's velocity in the robot's frame, so turning while translating turns the world-frame
  velocity with the robot: an extra v x w (up to 1.5 x the acceleration limit in the tests) that it does not
  limit. A shared fix (bodies/servo.py), not done here.
* Braking: 5.9 m/s^2 (PlanarBase brake, above the 4.7 m/s^2 acceleration; S19).
* No tipping, no wheels (the base is a planar joint set; the drive force caps stand for the wheels' grip).
* The kicker's first 8.5 mm are a soft start (above): a real kicker hits the ball within about a millisecond; here
  the ball leaves 16-20 ms after the discharge, and a ball rolling in has bounced at the bar before the plunger
  meets it. The dribbler's grip is a capped force, not the TPU's deformation.
