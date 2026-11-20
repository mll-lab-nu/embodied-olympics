"""soccer_ssl's low-level contract: the action level `low`, which serves the Engineer track (Agent as Robotics
Engineer; sport.toml [tracks] engineer = "low"; decided 10-21: Engineer first). The single source of the request
format, the limits, the timing, the silence rule and the feedback of the low level: plugin.LOW_SCHEMA is built from it,
/spec shows describe() as `control_contract`, the tests check it against bodies/ssl_robot/body.toml. Standard library
only (the plugin, the checks, the built-in players and a player's own program can all import it).

THE RADIO COMMAND IS THE SSL SIMULATION PROTOCOL (11-01; soccer_ssl-10): an act is one `RobotControl` message of
github.com/RoboCup-SSL/ssl-simulation-protocol (proto/ssl_simulation_robot_control.proto, last changed in commit
40a5648, the same on master 65ad614), the message the league's simulators (ER-Force, grSim) take from a team's
software and TIGERs' Sumatra sends, in its protobuf JSON mapping (google.protobuf.json_format: MessageToDict /
MessageToJson give the lowerCamelCase names, with preserving_proto_field_name=True the .proto names; json_format.Parse
takes both, so do we):

  {"robot_commands": [                                  # RobotControl.robot_commands (or "robotCommands")
     {"id": 3,                                          # RobotCommand.id: the robot's number (uint32)
      "move_command": {"local_velocity":                # RobotMoveCommand.local_velocity (MoveLocalVelocity)
                         {"forward": 1.2, "left": 0.0, "angular": 2.0}},   # m/s, m/s, rad/s in the robot's frame
      "kick_speed": 4.0,                                # m/s, absolute (3-D) ball speed; 0 or absent: no kick
      "kick_angle": 0,                                  # deg; 0 = flat (straight) kick, > 0 = chip
      "dribbler_speed": 3000},                          # rpm; 0 or absent: off
     ...]}

What the robot does with it (the firmware; the ER-Force simulator's robot, robotics-erlangen/framework
src/amun/simulator/simrobot.cpp SimRobot::setCommand / SimRobot::begin, is the reference; Sumatra's
SimulationControlModule.sendBotCommands sends every robot's full command every frame this way):
  * a RobotCommand is the robot's WHOLE command: it replaces the robot's previous one at the next control step
    boundary (setCommand: m_sslCommand = command). A field it leaves out is off: no move_command = no drive (the
    base brakes to rest at its limits), no dribbler_speed = the dribbler off, no kick_speed = the kicker disarmed.
  * move_command.local_velocity: the base follows (forward, left, angular) in its own frame (forward = the
    dribbler's direction) through its setpoint generator at the real limits (bodies/ssl_robot Rig.set_base_velocity,
    RatePlanarBase.step_vel = the library's PlanarBase step): speed 3 m/s, acceleration 4.7 m/s^2, braking 5.9 m/s^2,
    jerk 235 m/s^3 (on the norm, in the robot's frame); yaw rate 20 rad/s, yaw acceleration 50 rad/s^2, yaw jerk
    2500 rad/s^3. A value beyond the speed or yaw rate limit is held at it (status clipped; ER-Force boundSpeed). The
    controller reads only its own robot (no ball, no other robot, no wall, no referee) and plans nothing: going
    somewhere, stopping on a spot, turning to a heading are the player's. wheel_velocity and global_velocity
    (the protocol's other two move kinds) are not offered: 400.
  * kick_speed > 0: the kicker is ARMED while this command is the robot's current one: it fires along the robot's
    heading the moment the ball is in the break beam and the capacitor holds enough (simrobot.cpp: kick_speed > 0,
    charged, canKickBall; a ball already in the beam is kicked at once). kick_angle 0 is the flat kicker; any
    kick_angle > 0 is the chip kicker, whose shovel has the robot's one fixed angle (45 deg; the reply says
    kick_angle_used). Above the kicker's maximum (flat 8.5, chip 5.5 m/s) the speed is held at it (status clipped).
    0 or absent: disarmed. The protocol has no "fire without a ball" mode.
  * dribbler_speed (rpm, the .proto's unit; Sumatra sends its dribbler rpm): the bar's speed setpoint, at most 17000
    rpm (held at it: status clipped); 0 or absent: off.
  * SILENCE: a robot whose command is not renewed within COMMAND_TIMEOUT (0.1 s of game time; simrobot.cpp
    SimRobot::begin: "after 0.1s without new command reset to stop", m_sslCommand.Clear(); body.toml [drive]
    command_timeout_s) drops it: the base brakes to rest at its limits (event base_timeout) and stands there, the
    dribbler stops, the kicker is disarmed.
  * an id that is not one of your robots on the field (a robot off the field after a card or a substitution, or an
    SSL id 11-15 your team does not have) is skipped and named in the reply's `errors`, as the simulators skip a
    robot they do not have (simulator.cpp: map.contains(id)); the rest of the message takes effect.

The reply mirrors RobotControlResponse (proto/ssl_simulation_robot_feedback.proto): `errors` [{code, message}],
`feedback` [{id, dribbler_ball_contact}] (the break beam at the boundary), plus `results` per robot (status, until,
kick, dribbler).

The robot handler's substitution is no radio command (in SSL a team asks the game controller, ssl-game-controller
TeamToController.substitute_bot, and a human handler lifts the robot): it stays its own request
{"type": "substitute", "entity": "N", "to": "off" | "on"} (skill_api.SUBSTITUTE). The rules need it: after a yellow
or red card the team takes a robot off (rulebook §5.5.1, §9.2, S11). Robots come back by the platform's robot handler
for both teams alike (S11, soccer_ssl-16), as the league's simulation controller does; `on` is answered automatic.
"""

from __future__ import annotations

import math
import numbers

import skill_api as K

# ------------------------------------------------------------------------------------- limits (single source)
# bodies/ssl_robot/body.toml [limits.base] (tests/test_engineer.py checks they are equal); the speed, acceleration and
# yaw rate are skill_api's (the same robot)
VEL_MAX, ACCEL_MAX, YAW_RATE_MAX = K.BASE_SPEED, K.BASE_ACCEL, K.YAW_RATE
JERK_MAX, YAW_ACCEL_MAX, YAW_JERK_MAX = 235.0, 50.0, 2500.0
BRAKE_MAX = 5.9              # body.toml [limits.base] brake_m_s2 (ssl-3): the braking deceleration, the whole grip
FLAT_MAX, CHIP_MAX, CHIP_ANGLE_DEG = K.FLAT_MAX, K.CHIP_MAX, K.CHIP_ANGLE_DEG   # body.toml [limits.kicker]
RPM_MAX = K.RPM_MAX                                                               # body.toml [limits.dribbler]
# the firmware's command timeout: body.toml [drive] command_timeout_s = the ER-Force simulator's 0.1 s
COMMAND_TIMEOUT = 0.1
ANGLE_MAX = 90.0             # kick_angle in [0, 90): 0 flat, > 0 chip
SSL_IDS = 16                 # SSL robot ids 0-15 (the pattern table, rulebook §3.2.5): a RobotControl names at most 16
TYPE = "robot_control"       # the command's name in the low level's schema (an act may say "type": "robot_control")
PROTOCOL = {
    "name": "SSL simulation protocol, RobotControl (the radio command of the league's simulators)",
    "repo": "github.com/RoboCup-SSL/ssl-simulation-protocol",
    "file": "proto/ssl_simulation_robot_control.proto",
    "commit": "40a5648f297476fea55944f9fbd109aea4b896fa",
    "messages": "RobotControl, RobotCommand, RobotMoveCommand (local_velocity only), MoveLocalVelocity",
    "encoding": "protobuf JSON mapping (json_format), the .proto or the lowerCamelCase field names",
}

# the protobuf JSON names: the .proto field name and its lowerCamelCase json_name (json_format accepts both)
_NAMES = {
    "robot_commands": "robotCommands", "id": "id", "move_command": "moveCommand", "kick_speed": "kickSpeed",
    "kick_angle": "kickAngle", "dribbler_speed": "dribblerSpeed", "local_velocity": "localVelocity",
    "wheel_velocity": "wheelVelocity", "global_velocity": "globalVelocity", "forward": "forward", "left": "left",
    "angular": "angular",
}
ROBOT_COMMAND_FIELDS = ("id", "move_command", "kick_speed", "kick_angle", "dribbler_speed")

SILENCE = (
    "Engineer (low level): each robot's RobotCommand holds for 0.1 s of game time (the robot firmware's command "
    "timeout, as in the ER-Force simulator); if your program sends that robot no new command by then, the robot drops "
    "it: it brakes to rest at its limits (5.9 m/s^2; event base_timeout) and stands there, its dribbler stops and its "
    "kicker is disarmed. Athlete (skill level): each robot keeps its last move target (it arrives and stands there), "
    "its dribbler speed and its armed kick. Either level: the match goes on; the referee's rules (the 1.5 m/s stop "
    "speed, keeping the distance at the other team's restarts, ball placement within 30 s) apply to robots you leave "
    "alone too."
)


class BadCommand(ValueError):
    """a RobotControl that is not one (the plugin answers 400)."""


def _field(obj: dict, name: str, where: str):
    """obj's field `name` under its .proto name or its JSON name (both given: an error, as json_format)."""
    a, b = name, _NAMES[name]
    if a != b and a in obj and b in obj:
        raise BadCommand(f"{where}: {a} given twice ({a} and {b})")
    return obj.get(a, obj.get(b))


def _keys(obj: dict, allowed, where: str):
    names = set(allowed) | {_NAMES[n] for n in allowed}
    extra = sorted(set(obj) - names)
    if extra:
        raise BadCommand(f"{where}: unknown field(s) {extra}; the fields are {list(allowed)}")


def _num(v, where: str, required: bool = False):
    if v is None:
        if required:
            raise BadCommand(f"{where} is required")
        return None
    if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)):
        raise BadCommand(f"{where} must be a finite number")
    return float(v)


def is_robot_control(body) -> bool:
    """an act body that is a RobotControl (the low level's default command: no `type`, or type robot_control)."""
    return isinstance(body, dict) and (body.get("type") == TYPE or (
        "type" not in body and ("robot_commands" in body or "robotCommands" in body)))


def parse(body: dict, robots, on_field) -> dict:
    """A RobotControl (protobuf JSON) -> the clean command {"type": "robot_control", "commands": [{"entity": "N",
    "move": [forward, left, angular] | None, "kick_speed", "kick_angle", "dribbler_speed"}, ...], "errors": [...]}.
    `robots`: the numbers the seat commands; on_field(number) -> bool. Raises BadCommand (400) for a message that is
    not a RobotControl, a value that is not finite or out of the request range, an unsupported move kind, an id twice;
    an id the seat does not command on the field is skipped and named in errors (code UNKNOWN_ROBOT / ROBOT_OFF_FIELD)."""
    if not isinstance(body, dict):
        raise BadCommand("the action must be a JSON object (a RobotControl)")
    if body.get("type", TYPE) != TYPE:
        raise BadCommand(f"type must be {TYPE!r} (or left out) for a RobotControl")
    top = {k: v for k, v in body.items() if k != "type"}
    _keys(top, ("robot_commands",), "RobotControl")
    cmds = _field(top, "robot_commands", "RobotControl")
    if cmds is None:
        cmds = []
    if not isinstance(cmds, list) or len(cmds) > SSL_IDS:
        raise BadCommand(f"robot_commands must be a list of at most {SSL_IDS} RobotCommand objects")
    mine = {int(r) for r in robots}
    out, errors, seen = [], [], set()
    for i, c in enumerate(cmds):
        where = f"robot_commands[{i}]"
        if not isinstance(c, dict):
            raise BadCommand(f"{where} must be a RobotCommand object")
        _keys(c, ROBOT_COMMAND_FIELDS, where)
        rid = c.get("id")
        if isinstance(rid, bool) or not isinstance(rid, numbers.Real) or not math.isfinite(float(rid)) \
                or float(rid) != int(rid) or not 0 <= int(rid) < SSL_IDS:
            raise BadCommand(f"{where}.id must be an integer 0-{SSL_IDS - 1} (the robot's number)")
        rid = int(rid)
        if rid in seen:
            raise BadCommand(f"{where}: robot {rid} has two RobotCommands in one RobotControl")
        seen.add(rid)
        move = None
        mc = _field(c, "move_command", where)
        if mc is not None:
            w = f"{where}.move_command"
            if not isinstance(mc, dict):
                raise BadCommand(f"{w} must be a RobotMoveCommand object")
            _keys(mc, ("local_velocity", "wheel_velocity", "global_velocity"), w)
            for kind in ("wheel_velocity", "global_velocity"):
                if _field(mc, kind, w) is not None:
                    raise BadCommand(f"{w}: {kind} is not supported; send local_velocity (forward, left, angular in "
                                     "the robot's own frame)")
            lv = _field(mc, "local_velocity", w)
            if lv is not None:
                w += ".local_velocity"
                if not isinstance(lv, dict):
                    raise BadCommand(f"{w} must be a MoveLocalVelocity object")
                _keys(lv, ("forward", "left", "angular"), w)
                move = [_num(lv.get(k), f"{w}.{k}", required=True) for k in ("forward", "left", "angular")]
        ks = _num(_field(c, "kick_speed", where), f"{where}.kick_speed")
        ka = _num(_field(c, "kick_angle", where), f"{where}.kick_angle")
        dr = _num(_field(c, "dribbler_speed", where), f"{where}.dribbler_speed")
        if ks is not None and ks < 0:
            raise BadCommand(f"{where}.kick_speed must be >= 0 (m/s; 0 = no kick)")
        if ka is not None and not 0.0 <= ka < ANGLE_MAX:
            raise BadCommand(f"{where}.kick_angle must be in [0, {ANGLE_MAX:g}) deg (0 = flat, > 0 = chip)")
        if dr is not None and dr < 0:
            raise BadCommand(f"{where}.dribbler_speed must be >= 0 (rpm; 0 = off)")
        if rid not in mine:
            errors.append({"id": rid, "code": "UNKNOWN_ROBOT",
                           "message": f"robot {rid} is not one of your robots {sorted(mine)}: skipped"})
            continue
        if not on_field(rid):
            errors.append({"id": rid, "code": "ROBOT_OFF_FIELD",
                           "message": f"robot {rid} is off the field (`substitute` with to = on brings it back): "
                           "skipped"})
            continue
        out.append({"entity": str(rid), "move": move, "kick_speed": ks or 0.0, "kick_angle": ka or 0.0,
                    "dribbler_speed": dr or 0.0})
    return {"type": TYPE, "commands": out, "errors": errors}


def robot_command(rid, forward=None, left=0.0, angular=0.0, kick_speed=0.0, kick_angle=0.0, dribbler_speed=0.0):
    """one RobotCommand as protobuf JSON (the .proto field names): move_command only when forward is given; kick and
    dribbler only when > 0 (absent = off)."""
    c = {"id": int(rid)}
    if forward is not None:
        c["move_command"] = {"local_velocity": {"forward": float(forward), "left": float(left),
                                                "angular": float(angular)}}
    if kick_speed and kick_speed > 0:
        c["kick_speed"] = float(kick_speed)
        c["kick_angle"] = float(kick_angle)
    if dribbler_speed and dribbler_speed > 0:
        c["dribbler_speed"] = float(dribbler_speed)
    return c


def _build():
    """the schemas and the descriptions for the division in use (skill_api.configure sets the team size)."""
    global ROBOT_CONTROL, ROBOT_COMMAND, SCHEMA
    ROBOT_COMMAND = {
        "id": {"type": "integer", "min": 0, "max": SSL_IDS - 1,
               "doc": f"the robot's number (yours: 0-{K.ROBOTS_PER_TEAM - 1}, 0 = keeper); a number you do not "
               "command on the field is skipped (errors)"},
        "move_command": {
            "type": "object", "optional": True,
            "doc": "RobotMoveCommand: {\"local_velocity\": {\"forward\": m/s, \"left\": m/s, \"angular\": rad/s}} in "
            f"the robot's own frame (forward = the dribbler's direction, left, counter-clockwise); |(forward, left)| > "
            f"{VEL_MAX:g} or |angular| > {YAW_RATE_MAX:g} is held at the limit (status clipped); absent: no drive "
            "(the robot brakes to rest); wheel_velocity / global_velocity: not supported (400)",
        },
        "kick_speed": {"type": "number", "min": 0.0, "unit": "m/s", "optional": True,
                       "doc": f"absolute (3-D) ball speed; > 0 arms the kicker while this command is current (it "
                       f"fires when the ball is in the break beam); flat <= {FLAT_MAX:g}, chip <= {CHIP_MAX:g} "
                       "(beyond: held at the maximum, status clipped); 0 or absent: disarmed"},
        "kick_angle": {"type": "number", "min": 0.0, "max": ANGLE_MAX, "unit": "deg", "optional": True,
                       "default": 0.0, "doc": f"0 = flat kick; > 0 = chip, at the chip kicker's fixed "
                       f"{CHIP_ANGLE_DEG:g} deg"},
        "dribbler_speed": {"type": "number", "min": 0.0, "unit": "rpm", "optional": True,
                           "doc": f"the dribbling bar's speed setpoint, at most {RPM_MAX:g} rpm (beyond: held, status "
                           "clipped); 0 or absent: off"},
    }
    ROBOT_CONTROL = {
        "robot_commands": {
            "type": "list", "max_items": SSL_IDS,
            "doc": "RobotControl.robot_commands (protobuf JSON; the lowerCamelCase names robotCommands, moveCommand, "
            "localVelocity, kickSpeed, kickAngle, dribblerSpeed are accepted too): one RobotCommand per robot "
            f"(fields: {list(ROBOT_COMMAND)}), each robot at most once",
        },
    }
    SCHEMA = {
        TYPE: {k: dict(v) for k, v in ROBOT_CONTROL.items()},
        "substitute": {"to": dict(K.SUBSTITUTE["args"]["to"])},
    }


_build()


def configure():
    """rebuild after skill_api.configure(division) (the team size)."""
    _build()


def describe() -> dict:
    """The low level as data (/spec control_contract at the action level low)."""
    return {
        "protocol": dict(PROTOCOL),
        "robot_control": {
            "call": "an act whose body is one RobotControl message in protobuf JSON: {\"robot_commands\": "
            "[RobotCommand, ...]} (no `type` needed; \"type\": \"robot_control\" is accepted)",
            "args": {k: dict(v) for k, v in ROBOT_CONTROL.items()},
            "robot_command": {k: dict(v) for k, v in ROBOT_COMMAND.items()},
            "example": {"robot_commands": [robot_command(1, 1.0, 0.0, 0.5, kick_speed=4.0, dribbler_speed=3000.0),
                                           robot_command(2, 0.0, -0.5, 0.0)]},
            "json_names": "the .proto names (robot_commands, move_command, local_velocity, kick_speed, kick_angle, "
            "dribbler_speed: json_format.MessageToDict(msg, preserving_proto_field_name=True)) or their "
            "lowerCamelCase JSON names (MessageToDict's default); either per field, never both",
            "semantics": "a RobotCommand is the robot's whole command: it replaces the robot's previous one at the "
            "next 10 ms control step boundary; a field left out is off (no move_command: the base brakes to rest; no "
            "kick_speed: disarmed; no dribbler_speed: dribbler off); kick_speed > 0 keeps the kicker armed while the "
            "command is current: it fires along the robot's heading when the ball is in the break beam and the "
            "capacitor holds enough (send it in every command for as long as you want the kick; 0 disarms)",
            "returns": "the base's velocity setpoint (bodies/ssl_robot Rig.set_base_velocity): the robot's firmware "
            "follows it at the limits (limits), starting from the setpoint generator's current velocity and "
            "acceleration (no jump); the kicker's and the dribbler's setpoints",
            "control_authority": "reads its own robot only (velocity, break beam, capacitor); no ball, no other robot, "
            "no walls, no obstacle avoidance, no position goal (going to a pose, stopping on a spot and turning to a "
            "heading are yours)",
            "rules": "a message that is not a RobotControl, a non-finite or negative value, a kick_angle outside "
            "[0, 90), wheel_velocity / global_velocity, an id twice: the whole act is refused (HTTP 400); an id you do "
            "not command on the field: that RobotCommand is skipped (errors), the rest takes effect",
            "reply": "results [{robot, status ok | clipped, until (the game time the command lapses), kick (ok | "
            "clipped | kicker_not_ready | disarmed | off), kick_angle_used, dribbler (ok | clipped | off)}], errors "
            "[{id, code, message}], feedback [{id, dribbler_ball_contact}] (as RobotControlResponse)",
        },
        "substitute": {**dict(K.SUBSTITUTE), "call": "{\"type\": \"substitute\", \"entity\": \"N\", \"to\": "
                       "\"off\" | \"on\"}: the robot handler (no radio command; in SSL the game controller's "
                       "TeamToController.substitute_bot)"},
        "kicker": {
            "flat_speed_max_m_s": FLAT_MAX,
            "chip_speed_max_m_s": CHIP_MAX,
            "chip_angle_deg": CHIP_ANGLE_DEG,
            "limits": K.KICK.describe().get("notes", {}).get("limits"),
            "failures": "the capacitor holds too little for the speed: not armed, kick kicker_not_ready (wait_s; the "
            "next command arms it once charged); a kick at v needs (v / v_max)^2 of the full charge and uses 25 % x "
            "(v / v_max)^2; full in 2 s",
            "rules": "the ball must not leave a robot faster than 6.5 m/s (3-D): a non-stopping foul, and a goal "
            "within 2 s after it does not count; a chipped ball that was higher than 0.15 m after your last touch "
            "does not score (rulebook §7, §8.4.2)",
        },
        "dribbler": {"speed_max_rpm": RPM_MAX, "limits": K.DRIBBLE.describe().get("notes", {}).get("limits")},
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
        "command_timeout_s": COMMAND_TIMEOUT,
        "silence": SILENCE,
        "feedback": "the reply (above); state.robots[N] (own_state = vision): no pose and no velocity (your robots are in SSL-"
        "Vision's detections), base_cmd (vel_body, until, lapsed: the command you sent), the kicker and dribbler "
        "fields, ball_in_beam; events base_timeout (a command lapsed while the robot moved), base_resync (a push "
        "moved the robot off its setpoint), the kicker's events, and a command event when a robot's command result "
        "changes (clipped, kicker_not_ready, ...)",   # soccer_ssl-12: own_state "vision" (sport.toml [own_state])
        "entity": f"RobotCommand.id: the robot's number, 0-{K.ROBOTS_PER_TEAM - 1} (0 = keeper); substitute: entity "
        "'N' (a string)",
        "frame": "move_command.local_velocity: the robot's own frame (forward, left); the observation: your team's "
        "frame",
        "time": "a command takes effect at the next 10 ms control step boundary after it arrives; the timeout is game "
        "time",
        "not_provided": "no move to a pose, no trajectory, no timed arrival, no obstacle avoidance (the Athlete "
        "track's move skill), no wheel or global velocities: the controller that brings a robot where you want it is "
        "yours",
    }
