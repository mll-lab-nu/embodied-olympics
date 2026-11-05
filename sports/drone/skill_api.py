"""The drone's skill API (docs/ARCHITECTURE.md §7 step 3; framework/skilleval/README.md): one skill, `fly`, the same in both
modes.

  high  Agent as Athlete: the act {type: fly, vx, vy, vz, yaw_rate, duration} IS the skill; the platform implements
        it (flyskill.FlyController: a velocity controller on the acro flight controller, plugin.FlyLayer)
  low   Agent as Robotics Engineer: the player implements fly(vx, vy, vz, yaw_rate, duration, *, state, spec) (and
        step(*, state, spec), every 20 ms) itself from the toolkit (seat/toolkit.toml: the vehicle's own model, the
        acro interface with the flight controller's limits), at /app/output/skill/fly.py. Since 2026-10-18 (open
        robot control, sport.toml [modes.low] official = "open") this is optional: the player's program flies the
        drone with acro commands; a fly.py is an on-board controller (its step() next to the simulator, a fly action
        lowered by its fly()) and its post-match evaluation (lowlevel/evaluator.py) an optional diagnostic

This file is the contract's single source (P6). Standard library only."""

from skilleval.contract import SkillContract, Tolerance

DT = 0.01        # control step (s)
STEP_EVERY = 2   # step() every 2 control steps (20 ms)


def _num(lo, hi, unit, doc):
    return {"type": "number", "min": lo, "max": hi, "unit": unit, "doc": doc}


FLY = SkillContract(
    name="fly",
    call="fly(vx, vy, vz, yaw_rate, duration)",
    args={
        "vx": _num(-25.0, 25.0, "m/s", "world-frame target velocity x (the vehicle's top speed is about 26 m/s "
                   "horizontally: a faster request is flown as fast as the vehicle goes)"),
        "vy": _num(-25.0, 25.0, "m/s", "world-frame target velocity y (left)"),
        "vz": _num(-5.0, 5.0, "m/s", "world-frame target velocity z (up)"),
        "yaw_rate": _num(-6.9, 6.9, "rad/s", "heading rate (+ = to the left; the flight controller's 400 deg/s)"),
        "duration": _num(0.05, 1.0, "s", "game seconds the target holds; then zero velocity, heading held"),
    },
    returns="one low-level command of this level ({'type': 'acro', 'throttle': 0-1, 'rates': [roll, pitch, yaw] "
    "rad/s, 'duration': s} or {'type': 'noop'}) or None, taking effect at control step state['step']; step() returns "
    "the next one every 20 ms (the high level's implementation does the same: flyskill.py)",
    measured="from the exact state of one of our reference player's matches (the drone in flight, the wind and gusts "
    "of that round), the call's command takes effect at k_eff = state['step'] and step() is called every 2 control "
    "steps until the duration ends at k_end = k_eff + ceil(duration / 0.01); vel_err = |v(k_end) - (vx, vy, vz)| "
    "(m/s), dv_req = |(vx, vy, vz) - v(k_eff)| (the change asked for); yaw_err_deg = |heading(k_end) - heading(k_eff) "
    "- yaw_rate * duration| (degrees, wrapped); crashed = the drone touched anything or left the arena",
    tolerances=(
        Tolerance("vel_err", 0.4, rel=0.25, rel_to="dv_req",
                  text="velocity at the end of the duration within 0.4 m/s + 25 % of the change asked for"),
        Tolerance("yaw_err_deg", 8.0, text="heading change within 8 degrees of yaw_rate x duration"),
    ),
    must_be_zero=("refused", "crashed"),
    metrics=("dv_req", "tilt_max_deg", "throttle_mean"),
    feasible="every API-test request comes from our reference player's own matches on this revision (levels 1-3, the "
    "high level) and is met by the platform's implementation (flyskill.py) from the case's start state within the "
    "tolerances, without a contact",
    replaces="a new fly replaces the one under way (its target, its duration, the heading's rate)",
    notes={
        "frame": "world: x along the hall, y left, z up; the heading is the body x axis' yaw",
        "inputs": "vx, vy, vz, yaw_rate, duration as above; the implementation also gets state (the low level's "
        "observe state: robot position, quaternion_wxyz, velocity, angular_velocity_body, battery_v, current_a, "
        "used_mah, rotor_speed_rad_s, the command in force, step; no images, nothing of the course) and spec "
        "(vehicle with flight_controller, race_timing, action, skill_contract, timing)",
        "timing": "the command fly returns takes effect at control step state['step']; step() is called every 2 "
        "control steps (20 ms) and its command takes effect at the first step after it returns; after the duration "
        "the skill brakes to zero velocity and holds the heading. In the match (the skill in the loop) the call's "
        "compute counts: the world runs on while fly or step computes",
        "feedback": "high level: the act reply (fly_until_step); low level: the drone's own telemetry after every step",
        "authority": "the implementation reads only the drone's own state and its commands, never the course: it "
        "flies the velocity it is asked for and neither finds gates nor avoids obstacles (P2)",
        "failure": "a request outside the ranges: refused (400, nothing changes); a command the low level refuses "
        "(throttle outside 0-1, rates beyond the flight controller's max rates): the previous command goes on and "
        "the request fails the API test; the skill raising or overrunning its time limit: no command (counted)",
    },
)
CONTRACTS = {"fly": FLY}
