"""soccer_ssl's low-level contract: the action level `low`, which serves the Engineer track (Agent as Robotics
Engineer; sport.toml [tracks] engineer = "low"; decided 10-21: Engineer first). The single source of the request
ranges, the limits, the timing, the silence rule and the feedback of the low level: plugin.LOW_SCHEMA is built from it,
/spec shows describe() as `control_contract`, the tests check it against bodies/ssl_robot/body.toml. Standard library
only (the plugin, the checks, the built-in players and a player's own program can all import it).

The Engineer drives each robot as an SSL team's software drives its robots over the radio (ssl-simulation-protocol
RobotMoveCommand: MoveLocalVelocity / MoveWheelVelocity, KickSpeed / KickAngle, DribblerSpeed):

  vel        (entity, vx, vy, omega[, hold_s]) the robot's body velocity in ITS OWN frame (vx forward = the kicker's
             direction, vy to its left, m/s; omega counter-clockwise, rad/s). The robot's base controller (its
             firmware: bodies/ssl_robot Rig.set_base_velocity, the velocity mode of the base's setpoint generator,
             RatePlanarBase.step_vel = the library's PlanarBase step) follows the setpoint at the real limits: speed
             3 m/s, acceleration 4.7 m/s^2, braking 5.9 m/s^2, jerk 235 m/s^3 (on the norm, in the robot's frame); yaw rate
             20 rad/s, yaw acceleration 50 rad/s^2, yaw jerk 2500 rad/s^3. It reads only its own robot's state (no
             ball, no other robot, no wall, no referee) and plans nothing: no pose, no trajectory, no arrival time.
             Going somewhere, stopping on a spot, turning to a heading are the player's.
  wheels     (entity, rad_s = [4 wheel speeds][, hold_s]) the same through the four omni wheels' geometry
             (WHEEL_*): the base follows the body velocity that fits the four speeds best (least squares); the part
             that does not fit is lost to slip (the reply's slip_rad_s). The model's base is driven as a whole (no
             wheels, sport.toml deviation S13), so `wheels` is a re-parametrisation of `vel`, offered because it is a
             real SSL radio command.
  kick       (entity, speed, mode, armed_for) the kicker (the same command as the Athlete level: skill_api.KICK)
  dribble    (entity, rpm) the dribbler's bar speed (skill_api.DRIBBLE)
  substitute (entity, to) the robot handler (skill_api.SUBSTITUTE)
  batch      (commands) up to 11 robots' commands at one boundary, each robot at most one command per channel (base =
             vel or wheels; kick; dribble; substitute)

Silence (SILENCE, sport.toml [timing] failure_rule): a base command holds for hold_s (default 0.1 s = the firmware's
command timeout, body.toml [drive] command_timeout_s; up to 1 s); a base command not renewed by then lapses and the
robot brakes to rest at its limits (event base_timeout) and stands there, as SSL firmwares stop a robot whose commands
stop arriving. The dribbler keeps its last speed, an armed kick its armed_for.
"""

from __future__ import annotations

import math

import skill_api as K

# ------------------------------------------------------------------------------------- limits (single source)
# bodies/ssl_robot/body.toml [limits.base] (tests/test_engineer.py checks they are equal); the speed, acceleration and
# yaw rate are skill_api's (the same robot)
VEL_MAX, ACCEL_MAX, YAW_RATE_MAX = K.BASE_SPEED, K.BASE_ACCEL, K.YAW_RATE
JERK_MAX, YAW_ACCEL_MAX, YAW_JERK_MAX = 235.0, 50.0, 2500.0
BRAKE_MAX = 5.9              # body.toml [limits.base] brake_m_s2 (ssl-3): the braking deceleration, the whole grip
# bodies/ssl_robot/body.toml [drive]: the firmware's command timeout and the omni wheels' geometry (ESTIMATES)
HOLD_DEFAULT, HOLD_MIN, HOLD_MAX = 0.1, 0.01, 1.0
WHEEL_ORDER = ("front_right", "front_left", "back_left", "back_right")
WHEEL_ANGLES_DEG = (-60.0, 60.0, 135.0, -135.0)
WHEEL_DISTANCE, WHEEL_RADIUS = 0.08, 0.031
# a wheel speed request range that reaches every body velocity within the limits ((3 + 0.08 x 20) / 0.031 = 148)
WHEEL_MAX = 150.0
CHANNEL = {"vel": "base", "wheels": "base", "kick": "kick", "dribble": "dribble", "substitute": "substitute"}
CHANNELS = ("base", "kick", "dribble", "substitute")

SILENCE = (
    "Engineer (low level): a vel or wheels command holds for its hold_s (default 0.1 s, the robot firmware's command "
    "timeout; at most 1 s); if your program sends no new base command by then, the robot brakes to rest at its limits "
    "(5.9 m/s^2; event base_timeout) and stands there; the dribbler keeps its last speed and an armed kick stays armed "
    "for its armed_for. Athlete (skill level): each robot keeps its last move target (it arrives and stands there), its "
    "dribbler speed and its armed kick. Either level: the match goes on; the referee's rules (the 1.5 m/s stop speed, "
    "keeping the distance at the other team's restarts, ball placement within 30 s) apply to robots you leave alone "
    "too."
)


def wheel_matrix() -> list:
    """rows: per wheel (WHEEL_ORDER) the coefficients of (vx, vy, omega) in its speed (rad/s): a wheel at position
    angle a rolls along the tangent (-sin a, cos a); speed = (-sin a vx + cos a vy + WHEEL_DISTANCE omega) / r."""
    out = []
    for a in WHEEL_ANGLES_DEG:
        r = math.radians(a)
        out.append([-math.sin(r) / WHEEL_RADIUS, math.cos(r) / WHEEL_RADIUS, WHEEL_DISTANCE / WHEEL_RADIUS])
    return out


def wheel_speeds(vx: float, vy: float, omega: float) -> list:
    """the four wheel speeds (rad/s, WHEEL_ORDER) of a body velocity (robot frame)."""
    return [row[0] * vx + row[1] * vy + row[2] * omega for row in wheel_matrix()]


def body_velocity(speeds) -> tuple:
    """the body velocity (vx, vy, omega) that fits four wheel speeds best (least squares: what the robot follows for a
    `wheels` command), by the 3 x 3 normal equations."""
    W = wheel_matrix()
    A = [[sum(W[k][i] * W[k][j] for k in range(4)) for j in range(3)] for i in range(3)]
    b = [sum(W[k][i] * float(speeds[k]) for k in range(4)) for i in range(3)]
    # Gaussian elimination with partial pivoting (A is symmetric positive definite)
    M = [A[i] + [b[i]] for i in range(3)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(c + 1, 3):
            f = M[r][c] / M[c][c]
            M[r] = [M[r][k] - f * M[c][k] for k in range(4)]
    x = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        x[r] = (M[r][3] - sum(M[r][k] * x[k] for k in range(r + 1, 3))) / M[r][r]
    return tuple(x)


def _build():
    """the schemas and the descriptions for the division in use (skill_api.configure sets the team size)."""
    global VEL, WHEELS, BATCH, SCHEMA, BATCH_MAX
    hold = {
        "type": "number",
        "min": HOLD_MIN,
        "max": HOLD_MAX,
        "unit": "s",
        "default": HOLD_DEFAULT,
        "doc": f"how long the command holds (game time); not renewed by then, the robot brakes to rest (default "
        f"{HOLD_DEFAULT:g} s: the firmware's command timeout)",
    }
    VEL = {
        "vx": {"type": "number", "min": -VEL_MAX, "max": VEL_MAX, "unit": "m/s",
               "doc": "forward velocity in the robot's own frame (the kicker's direction)"},
        "vy": {"type": "number", "min": -VEL_MAX, "max": VEL_MAX, "unit": "m/s",
               "doc": f"leftward velocity in the robot's own frame; |(vx, vy)| > {VEL_MAX:g} is held at "
               f"{VEL_MAX:g} (status clipped)"},
        "omega": {"type": "number", "min": -YAW_RATE_MAX, "max": YAW_RATE_MAX, "unit": "rad/s",
                  "doc": "yaw rate, counter-clockwise"},
        "hold_s": dict(hold),
    }
    WHEELS = {
        "rad_s": {"type": "vector", "len": 4, "min": -WHEEL_MAX, "max": WHEEL_MAX, "unit": "rad/s",
                  "doc": f"the four wheel speeds in the order {list(WHEEL_ORDER)}; positive = the wheel drives the "
                  "robot counter-clockwise around its centre"},
        "hold_s": dict(hold),
    }
    BATCH_MAX = len(CHANNELS) * K.ROBOTS_PER_TEAM
    BATCH = {
        "call": "batch(commands)",
        "args": {
            "commands": {
                "type": "list",
                "max_items": BATCH_MAX,
                "doc": f"up to {K.ROBOTS_PER_TEAM} robots' commands (vel / wheels / kick / dribble / substitute), each "
                "with its own entity; every robot at most one command per channel (base = vel or wheels; kick; "
                f"dribble; substitute): at most {BATCH_MAX} commands",
            }
        },
        "rules": "every command is checked as if sent alone; one bad command refuses the whole batch (HTTP 400 / 409); "
        "all take effect at the same boundary; the reply lists each command's status in order",
    }
    SCHEMA = {
        "vel": VEL,
        "wheels": WHEELS,
        "kick": K.KICK.request_schema()["kick"],
        "dribble": K.DRIBBLE.request_schema()["dribble"],
        "substitute": {"to": dict(K.SUBSTITUTE["args"]["to"])},
        "batch": {"commands": dict(BATCH["args"]["commands"])},
    }


_build()


def configure():
    """rebuild after skill_api.configure(division) (the batch size follows the team size)."""
    _build()


def describe() -> dict:
    """The low level as data (/spec control_contract at the action level low)."""
    return {
        "vel": {
            "call": "vel(vx, vy, omega, hold_s=0.1)",
            "args": {k: dict(v) for k, v in VEL.items()},
            "returns": "the base's velocity setpoint (bodies/ssl_robot Rig.set_base_velocity): the robot's firmware "
            "follows it at the limits (limits); a new base command replaces it at the boundary, starting from the "
            "setpoint generator's current velocity and acceleration (no jump)",
            "control_authority": "reads its own robot's velocity only; no ball, no other robot, no walls, no obstacle "
            "avoidance, no position goal (going to a pose, stopping on a spot and turning to a heading are yours)",
        },
        "wheels": {
            "call": "wheels(rad_s, hold_s=0.1)",
            "args": {k: dict(v) for k, v in WHEELS.items()},
            "geometry": {
                "order": list(WHEEL_ORDER),
                "angles_deg": list(WHEEL_ANGLES_DEG),
                "distance_m": WHEEL_DISTANCE,
                "radius_m": WHEEL_RADIUS,
                "map": "speed_i = (-sin(a_i) vx + cos(a_i) vy + distance omega) / radius (a_i: the wheel's position "
                "angle from the robot's x axis, counter-clockwise)",
                "source": "ESTIMATES after TIGERs' drive train (bodies/ssl_robot/body.toml [drive])",
            },
            "returns": "the body velocity that fits the four speeds best (least squares), followed as vel; the reply "
            "gives it (vel_body) and the part of each wheel speed that does not fit (slip_rad_s: lost to slip)",
        },
        "kick": K.KICK.describe(),
        "dribble": K.DRIBBLE.describe(),
        "substitute": dict(K.SUBSTITUTE),
        "batch": dict(BATCH),
        "limits": {
            "speed_m_s": VEL_MAX,
            "accel_m_s2": ACCEL_MAX,
            "braking_m_s2": BRAKE_MAX,
            "jerk_m_s3": JERK_MAX,
            "yaw_rate_rad_s": YAW_RATE_MAX,
            "yaw_accel_rad_s2": YAW_ACCEL_MAX,
            "yaw_jerk_rad_s3": YAW_JERK_MAX,
            "frame": "speed, acceleration and jerk on the norm of the translation in the robot's own frame; the yaw "
            "as one axis; no coupling between turning and translation",
            "source": "bodies/ssl_robot/body.toml [limits.base] (TIGERs 2026 ETDP 3.2; Sumatra [config])",
        },
        "silence": SILENCE,
        "feedback": "reply: status ok | clipped and until (the game time the base command lapses); wheels also "
        "vel_body and slip_rad_s; state.robots[N]: pose, vel (your frame), vel_body (the robot's frame), base_cmd "
        "(vel_body, until, lapsed), the kicker and dribbler fields; events base_timeout (a base command lapsed while "
        "the robot moved), base_resync (a push moved the robot off its setpoint), the kicker's events",
        "entity": f"the robot's number as a string, '0'-'{K.ROBOTS_PER_TEAM - 1}' (0 = keeper)",
        "frame": "vel and wheels: the robot's own frame (x forward, y left); the observation: your team's frame",
        "time": "a command takes effect at the next 10 ms control step boundary after it arrives; "
        "hold_s is game time",
        "not_provided": "no move to a pose, no trajectory, no timed arrival, no obstacle avoidance (the Athlete "
        "track's move skill): the controller that brings a robot where you want it is yours",
    }
