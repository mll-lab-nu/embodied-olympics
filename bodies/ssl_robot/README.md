# bodies/ssl_robot

A **RoboCup Small Size League robot** after TIGERs Mannheim's v2020 generation, for the wheeled 5v5 soccer sport
(`sports/soccer_ssl`). Interface: `review-notes/screening/soccer_ssl_interfaces_zh.md` section 3.

> **The model is our own approximation from published dimensions.** No SSL team publishes a URDF or MJCF; TIGERs'
> CAD has a non-commercial licence and ER-Force's none, so none is used. `body.py` builds simple solids from
> `body.toml [geometry]` (each value with its source); `tools/make_model.py` writes `model.xml` (one robot alone).

**Status: intermediate (base + kicker usable; dribbler calibration in progress).**

## Use

```python
import mujoco
from bodies.ssl_robot import body as SSL
h = SSL.mount(spec, "blue_1", "blue", 1, pose=(-1.0, 0.5, 0.0))   # into a mujoco.MjSpec (world frame pose)
model = spec.compile(); data = mujoco.MjData(model)
rig = SSL.rig(model, data, h, limits=None)        # None = body.toml; a dict may only TIGHTEN (ValueError otherwise)
rig.set_base_target(x, y, yaw, t=None, v_end=(0, 0))   # world frame -> {"status", "eta"}
rig.kick(speed, mode="flat" | "chip", armed_for=0.0)   # -> "ok" | "clipped" | "kicker_not_ready" | "disarmed"
rig.dribble(rpm)                                       # -> "ok" | "clipped"
SSL.step_world(model, data, rigs)    # per 10 ms control step: rig.step(m, d) for all; then 10 x (rig.substep(m, d)
                                     # for all; mujoco.mj_step) -- substep is REQUIRED every 1 ms physics step
rig.state()                          # own state only: pose, vel, vel_body, dribbler rpm / deflection, kicker
                                     # charge / armed, ball_in_beam (the break beam), target, eta
rig.take_events()                    # [{"event": "kicked" | "kick_expired" | "kicker_not_ready" | "kick_clipped" |
                                     #   "base_resync", "t": ..., ...}]
```

* `qpos` of the joints `<name>_x`, `<name>_y`, `<name>_yaw` is the robot's world pose; `qpos0` is the mount pose.
* Collision bits: the chassis pieces, shovel and bar use contype/conaffinity 1 (ball, walls, goals: the defaults);
  robot-against-robot uses the convex outline `<name>_hull_outer` on bit 2 (group 3, invisible).
* The scene's `compiler.degree` is respected (MjSpec defaults to degrees).

## Specification (body.toml has every source)

| | value | source |
|---|---|---|
| Size, mass | 178 x 148 mm, 2.62 kg | TIGERs 2020 ETDP Table 1 |
| Front | flat chord 71.5 mm from the centre | Sumatra `center2DribblerDist` [config] |
| Base | 3 m/s, 3 m/s^2 (also braking: real 6, stricter), jerk 150 m/s^3 (est.), 20 rad/s, 50 rad/s^2 | TIGERs 2026 ETDP 3.2; Sumatra [config] |
| Drive force cap | 15.7 N per axis (2.62 kg x 6 m/s^2), yaw 1.26 N m | derived |
| Flat kick | max 8.5 m/s, sigma 3 % of the speed, direction 1 deg (est.) | TIGERs 2020; ZJUNlict 2024 |
| Chip kick | max 5.5 m/s at 45 deg | Sumatra [config] |
| Capacitor | full in 2 s; a max kick uses 25 % (0.5 s refill); a kick at v needs (v/vmax)^2 stored | TIGERs 2020 3.2 |
| Dribbler | 14 mm TPU 60A bar, 17000 rpm, torque 0.031 N m (rated 55 W), bar axis 36 mm high | TIGERs 2024, 2020; KIKS 2023 |
| Ball coverage | <= 19.8 % (the chip shovel stops the ball) | TIGERs 2020; rules 3.2.4 (20 %) |
| Vision pattern | centre 50 mm (blue / yellow), four 40 mm dots (pink / green) by id | rules 3.2.5, figures 5-6 |
