"""soccer_ssl's skill API (docs/ARCHITECTURE.md §4; docs/ARCHITECTURE.md §7 step 3, P1-P6; framework/skilleval/contract.py):
the high level's three skills `move`, `kick` and `dribble` as SkillContracts, the robot handler's `substitute`
command and the `batch` envelope. Proposal: internal design notes

  high  Agent as Athlete: each command IS the skill; the platform executes it on the robot (sim/world.py
        World.execute -> bodies/ssl_robot Rig: set_base_target / kick / dribble, the shared servo path
        bodies/servo.py PlanarBase). The engineer mode (Agent as Robotics Engineer) is not set this round (proposal
        §5.4): no [modes.low]; the action level `low` is the robot's servo interface only (plugin.LOW_SCHEMA), it has
        no tasks.

This file is the contract's single source (P6): the request ranges (plugin.SCHEMA is built from them; the tests check
them against bodies/ssl_robot/body.toml and sim/field.py), the timing, the feedback, what each controller reads and
may correct, the failure handling. Standard library only: the simulator, the plugin, the checks, the generator and the
built-in players all read it.

Who is commanded (one command = one robot; the `entity` field is the robot's number as a string, "0" .. "10";
robot 0 is the keeper). A team seat (formats `match`, `duel`) commands its eleven robots.

Frames (sim/frames.py): every command and every coordinate of the observation is in YOUR TEAM'S FRAME: metres,
seconds, radians; origin at the field centre; you attack +x (the goal at x = +6 / +4.5) in both halves; y to the left when
facing +x; theta counter-clockwise from +x. The camera images are in the WORLD frame (image right = world +x, image up
= world +y); the observation's `frame.attack_sign` s (+1 / -1) maps them: team (x, y) = s (x, y) world, team theta =
world theta (+ pi when s = -1). The teams change ends at half time, so s flips then.

Time: the world runs in control steps of 10 ms (1 ms physics steps). A command takes effect at the first control step
boundary after it arrives (the core applies every ready act at the boundary, then the step runs: "the next 10 ms
control step") and replaces the same robot's earlier command of the same skill (move replaces the robot's move, kick
its armed or pending kick, dribble its bar speed); the three skills are independent channels. One act per (seat,
robot) may be in flight (HTTP 429 otherwise); `batch` sends several robots' commands as one act, all taking effect at
the same boundary (the SSL team AI's per-frame packet; ssl-simulation-protocol RobotControl). `t` (move) is GAME TIME:
the world's clock in seconds (`t_sim` of the state; it runs during stops and freezes only during reviews), not
playing time.

Control authority (P2), in one place:
  * move: the base's controller (bodies/ssl_robot Rig: a bang-bang reference for a timed or moving arrival, the
    library's PlanarBase setpoint generator at the robot's real speed / acceleration / jerk limits, a 1 kHz PD) reads
    its OWN robot only: pose and velocity (odometry), its own previous target. It never reads the ball, another robot,
    a wall or the referee; it re-plans every control step from the measured state (it corrects tracking errors, wheel
    slip and a push); it never chooses where, when or how fast to arrive: those are the player's.
    Speed (soccer_ssl-5): a move runs at the robot's full limits (3 m/s) unless the command names a lower
    `max_speed` (0.1-3 m/s; acceleration, braking and jerk stay the robot's). As in the rulebook, play has no speed
    limit. Two rules concern speed, and the referee calls both as an SSL automatic referee does: a robot faster than
    1.5 m/s in the STOP state (rulebook §8.4.3.2, after a 2 s grace) and a collision whose closing speed exceeds
    1.5 m/s (a crash, §8.4.2.3, sim/referee.py CRASH_DV: the faster robot is called). Each is a foul; every third
    foul of a team is a yellow card (one robot fewer for 120 s of playing time), a third card while two yellow cards
    are active is red (one robot fewer for the rest of the match). The platform does not slow the robots down in a
    stop or near other robots, and the controller does not avoid other robots by itself.
    Obstacles (soccer_ssl-5): `avoid` names circles [x, y(, r)] in your frame (the robots, the ball, a zone you
    want to keep out of: what YOUR perception saw); while the straight line to the target crosses one of them the
    robot follows the circle's tangent on the shorter side and goes straight once the way is clear. The obstacles
    are the player's: the controller still reads no ball and no other robot (P2), so a circle stays where it was
    named until the next move; send the move again as your view changes. A simple tangent-following detour around
    one circle at a time, not a planner: a target inside a circle, or a robot already inside one, ignores that
    circle; a crowd can still block the way (contact stays physical, the referee judges it).
  * kick: the kicker reads its OWN break beam (the infrared beam across the dribbler opening, as on the real robot:
    TIGERs 2020 ETDP 2.3) and its capacitor; it fires along the robot's current heading (no direction argument: aim
    by turning the robot), at the commanded speed with the real speed and direction scatter (seeded), only when the
    ball blocks the beam. It never aims, never predicts the ball and never chooses the speed.
  * dribble: the bar's motor runs a speed loop on its own bar speed, saturated at the motor's torque. The grip on the
    ball (contact plus a capped hold force, bodies/ssl_robot README "Dribbler") is part of the robot's physics model,
    not a controller: it acts only on a ball in the robot's own dribbler opening, below the measured release limits.
  * substitute: the robot handler's command (rulebook §5.5.1, §9.2). Not a skill.
  * The stop state's 1.5 m/s limit (rulebook §5.1.1) and the 6.5 m/s ball speed limit (§8.4.2) are the player's
    business: the platform does not limit the robots or the kicks in a stop (it does not look at the game state);
    the referee judges (proposal §10.6).

Feedback (P6): the act's reply (`took_effect`) carries the robot's number, the skill and its immediate status (below);
later results arrive as the robot's own events in the observation (`events`: kicked, kick_expired, kicker_not_ready,
kick_clipped, base_resync, substituted ...), and its state (`robots`) shows the current target, the planned arrival
(eta), the capacitor, the armed kick, the break beam and the bar speed.

Not provided (and why, proposal §5.1): pass(teammate) / shoot(): results, not actions (P1); receive(ball) /
intercept(): the controller would read and predict the ball (P2); move_to_ball, or obstacle avoidance from the
world's own positions: the controller would read the world (P2; `avoid` takes the player's positions instead).

The scripted opponents and the built-in players use the SAME commands (internal design notes
internal design notes): a scripted team is an object with act(truth) -> [command, ...] (the act bodies below,
with `entity`), called by the plugin every control step while the world runs, its commands checked against the same
schema (plugin.check_act) and executed through the same World.execute at the same boundary as a player's; it reads
the truth of World.truth_view(team) (team frame, no images) and draws random numbers only from the generator it is
given (core.rng stream "opponent:<team>").
"""

from __future__ import annotations

import math

from skilleval.contract import SkillContract, Tolerance

# ------------------------------------------------------------------------------------- ranges (single source)
# bodies/ssl_robot/body.toml [limits.*] (tests/test_plugin.py checks they are equal)
BASE_SPEED, BASE_ACCEL, YAW_RATE = 3.0, 4.7, 20.0
FLAT_MAX, CHIP_MAX, CHIP_ANGLE_DEG = 8.5, 5.5, 45.0
RPM_MAX = 17000.0
# sim/field.py: the walls' inner faces at |x| = 6.6, |y| = 4.8 (Division A; B: 4.8, 3.3); a robot's centre stays
# 0.09 m inside them. configure() sets them for a division (the plugin calls it with sim/division.py's parameters).
ROBOT_R = 0.09
THETA_MAX = round(2 * math.pi, 6)
T_MAX = 10000.0  # game seconds (a match lasts about 1500-2500 s of game time)
ARMED_MAX = 10.0
# move's speed (soccer_ssl-5): an optional lower cruise speed limit (the module text, "Speed"); omitted: BASE_SPEED
SPEED_MIN = 0.1
# move's obstacles (soccer_ssl-5): circles [x, y] or [x, y, r] (team frame); r = the closest the robot's centre may
# come to the point: by default two robots' radii and 4 cm (a robot passes a robot without touching it)
AVOID_R = 0.22
AVOID_R_MAX = 2.0


def _ranges(wall_x, wall_y, robots, division):
    global WALL_X, WALL_Y, REACH_X, REACH_Y, X_MAX, Y_MAX, ROBOTS_PER_TEAM, BATCH_MAX, DIVISION, AVOID_MAX
    WALL_X, WALL_Y = wall_x, wall_y
    REACH_X, REACH_Y = round(WALL_X - ROBOT_R, 4), round(WALL_Y - ROBOT_R, 4)  # where a move target is clipped to
    X_MAX, Y_MAX = round(WALL_X + 0.2, 4), round(WALL_Y + 0.2, 4)  # the request ranges (beyond: refused; between
    # REACH and them: clipped)
    ROBOTS_PER_TEAM = int(robots)
    BATCH_MAX = ROBOTS_PER_TEAM
    AVOID_MAX = 2 * ROBOTS_PER_TEAM + 1  # every other robot and the ball
    DIVISION = division


_ranges(6.6, 4.8, 11, "A")


def configure(d: dict):
    """The ranges of one division (sim/division.py DIVISIONS[...]): the walls, the team size; rebuilds the contracts."""
    _ranges(d["field_length"] / 2 + d["margin_goal"], d["field_width"] / 2 + d["margin_touch"], d["robots"], d["name"])
    _build()

def _build():
    """the contracts from the current ranges (configure() rebuilds them for a division)."""
    global MOVE_FAILURES, KICK_FAILURES, MOVE, KICK, DRIBBLE, CONTRACTS, SUBSTITUTE, BATCH
    MOVE_FAILURES = {
        "out of range, non-finite, malformed, a robot you do not command": "refused (HTTP 400); nothing changes",
        "the robot is off the field (a card, a substitution)": "refused (HTTP 409); `substitute` with to = on brings it "
        "back",
        f"the target is beyond the walls (|x| > {REACH_X:g} or |y| > {REACH_Y:g})": "clipped to them; status "
        "'clipped'",
        "t is earlier than the limits allow (or already past)": "executed as fast as the limits allow; status 'late' and "
        "eta = the planned arrival",
        "|v_end| > max_speed": "scaled to max_speed; status 'clipped'",
        "avoid: more than the allowed circles, a circle that is not [x, y] or [x, y, r] with finite numbers, r outside "
        f"[0, {AVOID_R_MAX:g}]": "refused (HTTP 400)",
        "the robot is pushed or blocked": "it re-plans from where it is every control step (event base_resync when the "
        "setpoint restarts from the measured state); nothing is retried beyond the target",
    }
    KICK_FAILURES = {
        "out of range, non-finite, malformed": "refused (HTTP 400)",
        "the capacitor holds too little for the speed": "not armed; status 'kicker_not_ready' with wait_s (also an event)",
        "speed above the machine's maximum (chip 5.5 m/s)": "clipped to it; status 'clipped' (event kick_clipped)",
        "armed_for = 0 and no ball in the beam": "the kicker discharges at the next physics step anyway (the energy is "
        "used, as on the real robot); the event kicked says ball = false",
        "armed_for > 0 and no ball arrives in time": "disarmed; event kick_expired",
        "speed = 0": "cancels an armed kick; status 'disarmed'",
        "the kick sends the ball faster than 6.5 m/s (3-D)": "executed: the referee calls the foul (rulebook §8.4.2)",
    "the ball rolls in or the robot moves at the kick": "the contact decides: the ball's speed is the plunger's push "
    "plus the robot's own velocity (a rolling ball bounces at the bar first: about +2-10 %)",
    }

    MOVE = SkillContract(
        name="move",
        call=f"move(x, y, theta, t=None, v_end=None, max_speed={BASE_SPEED:g}, avoid=None)",
        args={
            "x": {
                "type": "number",
                "min": -X_MAX,
                "max": X_MAX,
                "unit": "m",
                "doc": f"target x of the robot's centre (your frame; clipped to |x| <= {REACH_X:g})",
            },
            "y": {
                "type": "number",
                "min": -Y_MAX,
                "max": Y_MAX,
                "unit": "m",
                "doc": f"target y of the robot's centre (your frame; clipped to |y| <= {REACH_Y:g})",
            },
            "theta": {
                "type": "number",
                "min": -THETA_MAX,
                "max": THETA_MAX,
                "unit": "rad",
                "doc": "target heading (your frame, counter-clockwise from +x; the kicker points along it)",
            },
            "t": {
                "type": "number",
                "min": 0.0,
                "max": T_MAX,
                "unit": "s",
                "default": None,
                "optional": True,
                "doc": "arrival time in GAME time (state.t_sim); omit it: as fast as the limits allow",
            },
            "v_end": {
                "type": "vector",
                "len": 2,
                "min": -BASE_SPEED,
                "max": BASE_SPEED,
                "max_norm": BASE_SPEED,
                "unit": "m/s",
                "default": None,
                "optional": True,
                "doc": "velocity at arrival (your frame; omit it: [0, 0], at rest); after arriving the robot moves "
                "on at it until the next move",
            },
            "max_speed": {
                "type": "number",
                "min": SPEED_MIN,
                "max": BASE_SPEED,
                "unit": "m/s",
                "default": BASE_SPEED,
                "doc": f"the move's cruise speed limit; omit it: {BASE_SPEED:g} m/s, the robot's full speed; a lower "
                "value caps this move only",
            },
            "avoid": {
                "type": "rows",
                "len": "2 or 3",
                "max_rows": AVOID_MAX,
                "unit": "m",
                "default": None,
                "optional": True,
                "doc": f"circles to go around, each [x, y] or [x, y, r] in your frame (r: the closest the robot's "
                f"centre may come, default {AVOID_R:g} m = two robots' radii + 4 cm, at most {AVOID_R_MAX:g}); at "
                f"most {AVOID_MAX}; the positions are yours (the controller reads no ball and no other robot) and "
                "hold until the next move; omit it: straight to the target",
            },
        },
        returns="the robot's base target in the world frame (Rig.set_base_target(x, y, theta, t, v_end)): a time-optimal "
        "bang-bang reference (timed or moving arrival) or the PlanarBase setpoint generator straight to the pose (at "
        "rest, untimed), at the real acceleration and jerk limits and at most max_speed; with avoid, a detour along "
        "the tangent of the first named circle on the way while the straight line crosses one",
        measured="the robot's centre and heading at the planned arrival (the reply's eta) and its velocity there, robot "
        "alone on the field (bodies/tests/test_ssl_robot.py test_base_reaches_goals_within_limits)",
        tolerances=(
            Tolerance("pos_err_m", 0.01, text="the centre within 1 cm of (x, y) once arrived at rest"),
            Tolerance("yaw_err_rad", 0.01, text="the heading within 0.01 rad of theta"),
            Tolerance("arrival_late_s", 0.05, text="a feasible t is met within 50 ms"),
            Tolerance("v_end_err_mps", 0.15, text="the velocity at arrival within 0.15 m/s of v_end"),
        ),
        must_be_zero=("refused",),
        feasible="every target inside the walls is reached; a t at or after the eta of an untimed move to the same "
        "target is met; a v_end is met when the distance allows the speed change at 0.8 x the acceleration limit",
        replaces="a new move replaces the robot's move under way at the boundary: the new plan starts from the setpoint "
        "generator's current state (no jump in velocity)",
        notes={
            "limits": {
                "speed_m_s": BASE_SPEED,
                "accel_m_s2": BASE_ACCEL,
                "braking_m_s2": BASE_ACCEL,
                "jerk_m_s3": 235.0,
                "yaw_rate_rad_s": YAW_RATE,
                "yaw_accel_rad_s2": 50.0,
                "source": "bodies/ssl_robot/body.toml [limits.base] (TIGERs 2026 ETDP 3.2; Sumatra [config])",
            },
            "speed": f"a move runs at the robot's full {BASE_SPEED:g} m/s unless you name a lower max_speed; play has "
            "no speed limit; the referee calls a robot faster than 1.5 m/s in the STOP state (§8.4.3.2, 2 s grace) and a "
            "collision closing faster than 1.5 m/s (a crash, §8.4.2.3: the faster robot); each is a foul, every third "
            "foul of a team is a yellow card (one robot fewer for 120 s), a third card while two yellow cards are "
            "active is red; the platform does not slow your robots down or avoid other robots for them",
            "control_authority": "reads its own robot's pose and velocity only; no ball, no other robot, no walls; "
            "avoid goes around the circles YOU name (your positions, held until the next move); re-plans every control "
            "step from the measured state",
            "feedback": "reply: status ok | late | clipped, eta (game time of the planned arrival; with avoid: of the "
            "straight move, a detour arrives later), target (your frame, after clipping), max_speed, avoiding (circles "
            "kept); state.robots[N].target / eta; events base_resync",
            "failures": MOVE_FAILURES,
            "stop_state": "the platform does not slow the robots in a stop: keep them below 1.5 m/s yourself (the "
            "referee counts a foul after a 2 s grace, rulebook §8.4.3)",
        },
    )

    KICK = SkillContract(
        name="kick",
        call="kick(speed, mode='flat', armed_for=0)",
        args={
            "speed": {
                "type": "number",
                "min": 0.0,
                "max": FLAT_MAX,
                "unit": "m/s",
                "doc": f"ball speed relative to the robot: flat = horizontal (<= {FLAT_MAX:g}), chip = 3-D at "
                f"{CHIP_ANGLE_DEG:g} deg (<= {CHIP_MAX:g}); 0 cancels an armed kick",
            },
            "mode": {"type": "enum", "values": ["flat", "chip"], "default": "flat", "doc": "flat or chip kick"},
            "armed_for": {
                "type": "number",
                "min": 0.0,
                "max": ARMED_MAX,
                "unit": "s",
                "default": 0.0,
                "doc": "0: discharge now (effective only with the ball in the beam); > 0: armed, fires the "
                "moment the ball blocks the break beam within this many seconds",
            },
        },
        returns="the kicker's command (Rig.kick(speed, mode, armed_for)): when the break beam is blocked the coil drives "
        "the plunger (flat) or the 45 deg chip shovel (chip) along the robot's heading and it pushes the ball through "
        "contact (the ball leaves 16-20 ms after the discharge; a ball rolling in or a moving robot changes the result)",
        measured="the ball's velocity when it leaves the kicker face, relative to the robot, for a ball resting at the bar",
        tolerances=(
            Tolerance(
                "speed_err_rel",
                0.09,
                text="within 3 sigma of the speed scatter (sigma = 3.0 % of the speed, " "ZJUNlict 2024)",
            ),
            Tolerance("dir_err_deg", 3.0, text="within 3 sigma of the direction scatter (sigma = 1 deg, ESTIMATE)"),
        ),
        must_be_zero=("refused",),
        feasible="every kick with the ball in the beam and a charged capacitor (a kick at v needs (v / v_max)^2 of the "
        "full charge and uses 25 % x (v / v_max)^2; full in 2 s, refilled 0.5 s after a maximum kick)",
        replaces="a new kick replaces an armed or pending one",
        notes={
            "limits": {
                "flat_speed_max_m_s": FLAT_MAX,
                "chip_speed_max_m_s": CHIP_MAX,
                "chip_angle_deg": CHIP_ANGLE_DEG,
                "speed_sigma_rel": 0.03,
                "direction_sigma_deg": 1.0,
                "charge_full_s": 2.0,
                "recharge_after_max_s": 0.5,
                "source": "bodies/ssl_robot/body.toml [limits.kicker] (TIGERs 2020 ETDP; ZJUNlict 2024 TDP)",
            },
            "control_authority": "reads its own break beam and capacitor only; fires along the robot's heading; no "
            "aiming, no ball prediction",
            "feedback": "reply: status ok | clipped | kicker_not_ready (wait_s) | disarmed; events kicked (t, mode, "
            "speed_cmd, ball: whether the ball was in the beam), kick_expired, kicker_not_ready, kick_clipped; "
            "state.robots[N]: kicker_charge, kicker_wait_max_s, kicker_armed, ball_in_beam",
            "failures": KICK_FAILURES,
            "rules": "the ball must not leave a robot faster than 6.5 m/s (3-D): a non-stopping foul, and a goal within "
            "2 s after it does not count; a chipped ball that was higher than 0.15 m after your last touch does not "
            "score (rulebook §7, §8.4.2)",
        },
    )

    DRIBBLE = SkillContract(
        name="dribble",
        call="dribble(rpm)",
        args={
            "rpm": {
                "type": "number",
                "min": 0.0,
                "max": RPM_MAX,
                "unit": "rpm",
                "doc": "the dribbling bar's speed setpoint (backspin on the ball); 0 = off",
            }
        },
        returns="the bar motor's speed setpoint (Rig.dribble(rpm))",
        measured="the bar's speed (state.robots[N].dribbler_rpm) after the motor's spin-up (about 0.04 s to 17000 rpm "
        "unloaded; a held ball slows it: the loop is saturated at the motor's torque)",
        tolerances=(Tolerance("rpm_err_rel", 0.05, text="unloaded, within 5 % of rpm after the spin-up"),),
        must_be_zero=("refused",),
        feasible="every setpoint in range (17000 rpm is the motor's rated speed, gear 1:1)",
        replaces="a new speed replaces the previous one",
        notes={
            "limits": {
                "speed_max_rpm": RPM_MAX,
                "torque_max_nm": 0.031,
                "spinup_s": 0.04,
                "with_ball": "accelerating at 3 m/s^2 with the ball, a robot loses it at about 2.3 m/s backwards (up "
                "to about 2.8 m/s with the bar above 8000 rpm), 2.6 m/s sideways and 9.3 rad/s turning (ZJUNlict's "
                "v2023 robot, 2024 TDP table 1; deviation S16: contact + adhesion capped at 0.5 N); receives balls up "
                "to about 4-5 m/s; a push of about 0.75 N takes the held ball",
                "source": "bodies/ssl_robot/body.toml [limits.dribbler], [dribbler_assist] and README",
            },
            "control_authority": "the bar's speed loop reads its own bar speed only; receiving, dribbling and turning "
            "with the ball are move + dribble, composed by the player",
            "feedback": "reply: status ok | clipped; state.robots[N]: dribbler_rpm, dribbler_target_rpm, ball_in_beam",
            "rules": "dribbling: the ball may not be carried more than 1 m from where the contact began (rulebook "
            "§8.4.1.8); two robots of a team within 0.15 m of the ball for 1 s is ball holding (S1), not while an "
            "opponent touches the ball or is within 0.30 m of it, and the keeper in its own defense area never counts",
        },
    )

    CONTRACTS = {"move": MOVE, "kick": KICK, "dribble": DRIBBLE}

    # ------------------------------------------------------------------------------------- the robot handler (no skill)
    SUBSTITUTE = {
        "call": "substitute(to)",
        "args": {
            "to": {
                "type": "enum",
                "values": ["off", "on"],
                "doc": "off: take the robot off the field; on: answered automatic, nothing happens (the platform "
                "brings robots back, below)",
            }
        },
        "rules": "rulebook §5.5.1, §9.2, deviation S11. OFF: while your team has more robots on the field than it is "
        "allowed (within 10 s after a yellow or red card) any of your robots may be named and is taken off at the next "
        "control step; otherwise only a robot in your substitution area (at least partly in the field margin within 1 m "
        "of the halfway line"
        + (
            "; in Division A also the goal substitution area behind your own goal line: the robot's centre within "
            "0.21 m of the wall there, where it does not count towards your robots on the field"
            if DIVISION == "A"
            else ""
        )
        + ") with the ball at least 0.5 m away. If you name none within 10 s of a card, the referee "
        "takes one off (the card's last offender, else your highest-numbered field robot) and play goes on with a force "
        "start. ON: robots come back by the platform's robot handler, for both teams alike, as the league's simulation "
        "controller does (deviation S11): once your team has had fewer robots present than allowed (a card expired) for "
        "3 s, in a stop at once, otherwise when the ball is at least 2 m from the halfway line, your lowest-numbered "
        "robot off the field enters at rest in your substitution area (the field margin of your own half within 1 m of "
        "the halfway line, a spot with no robot within 0.2 m and the ball 0.5 m away), one robot at a time; a red "
        "card's robot never comes back. `on` itself is answered automatic and changes nothing.",
        "feedback": "reply: status ok | not_in_substitution_area | already_off_field (off); automatic | "
        "already_on_field (on); event ROBOT_SUBSTITUTED_OUT / ROBOT_SUBSTITUTED_IN (by = platform for a return)",
    }

    BATCH = {
        "call": "batch(commands)",
        "args": {
            "commands": {
                "type": "list",
                "max_items": BATCH_MAX,
                "doc": f"up to {BATCH_MAX} commands (move / kick / dribble / substitute), each with its own entity; "
                "every robot at most once per skill",
            }
        },
        "rules": "every command is checked as if sent alone; one bad command refuses the whole batch (HTTP 400 / 409); "
        "all take effect at the same boundary; the reply lists each command's status in order",
    }


_build()
# the skills by name as a literal (framework/skilleval/declare.py reads CONTRACTS statically; _build() rebinds it to
# the same three contracts for a division)
CONTRACTS = {"move": MOVE, "kick": KICK, "dribble": DRIBBLE}


def describe() -> dict:
    """The skill API as data (/spec skill_contract)."""
    out = {name: c.describe() for name, c in CONTRACTS.items()}
    out["substitute"] = dict(SUBSTITUTE)
    out["batch"] = dict(BATCH)
    out["entity"] = (
        f"the robot's number as a string, '0'-'{ROBOTS_PER_TEAM - 1}' (0 = keeper); one act per robot in flight"
    )
    out["frame"] = (
        "your team's frame (you attack +x); the images are world-frame: team (x, y) = attack_sign (x, y) " "world"
    )
    out["time"] = "a command takes effect at the next 10 ms control step boundary; t is game time (state.t_sim)"
    return out
