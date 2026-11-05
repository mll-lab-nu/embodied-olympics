"""billiards_g1's skill API (docs/framework_zh.md §6.3; framework/skilleval/README.md): one skill, `shoot`.

  high  the act {type: shoot, aim_deg, speed, spin_x, spin_y, bridge[, cue_x, cue_y][, call]} IS the skill; the platform
        plays it with its stroke skill (skill.plan and its closed loop; plugin.ShootLayer). No task uses it: it serves
        the platform's own players (the scripted opponent, the reference) and checks
  low   the official engineer task is open robot control (sport.toml [modes.low] official = "open": the player's
        program sends whole strokes, plugin.StrokeLayer); this contract is its OPTIONAL post-match diagnostic, not
        scored: a stroke.py at /app/output/skill with shoot(aim_deg, speed, spin_x, spin_y, bridge, cue_x, cue_y, call,
        *, state, spec) -> a low-level stroke command, and step(*, state, spec) every 30 ms during the stroke with the
        robot's own sensors -> plan updates (lowlevel/evaluator.py)

This file is the contract's single source: the shot's fields (the high level's act schema is FIELDS: plugin.SCHEMA),
what is measured, the tolerances and what counts as success (framework/skilleval/contract.py). The ranges come from the sport's
own modules and the platform skill's public facts (robot_facts.json: the bridges, their speed caps and the break's
cap: the cloth up to 1.75 m/s on a full rack; skill.py is private, lowlevel/evaluator.py make-facts writes them)."""

from __future__ import annotations

import json
from pathlib import Path

import eightball as E8
from skilleval.contract import SkillContract, Tolerance

FACTS = json.loads((Path(__file__).resolve().parent / "robot_facts.json").read_text())   # the platform skill's public facts
BRIDGES = tuple(FACTS["bridges"])

NUM = {"type": "number"}
CALLS = sorted(f"{b}:{p}" for b in E8.OBJ_IDS for p in E8.POCKET_IDS) + ["safety"]
V_RANGE = (E8.V_RANGE[0], max([FACTS["speed_cap_m_s"][b] for b in BRIDGES] + [FACTS.get("break", {}).get("speed_cap_m_s", 0.0)]))   # plugin.py sets E8.V_RANGE to it
STEP_EVERY = 3                                   # control steps (30 ms) between step() calls in the stroke
FIELDS = {                                       # the high level's act schema (plugin.SCHEMA["shoot"]), in its order
    "aim_deg": {**NUM, "min": -360.0, "max": 360.0, "unit": "deg",
                "doc": "cue direction in the table plane, counter-clockwise from +x (taken modulo 360)"},
    "speed": {**NUM, "min": V_RANGE[0], "max": V_RANGE[1], "unit": "m/s", "doc": "cue stick speed at impact"},
    "spin_x": {**NUM, "min": -E8.SPIN_MAX, "max": E8.SPIN_MAX, "default": 0.0, "unit": "ball radii",
               "doc": f"tip offset to the right; sqrt(spin_x^2 + spin_y^2) <= {E8.SPIN_MAX}"},
    "spin_y": {**NUM, "min": -E8.SPIN_MAX, "max": E8.SPIN_MAX, "default": 0.0, "unit": "ball radii",
               "doc": "tip offset upwards (+ = follow, - = draw)"},
    "cue_x": {**NUM, "min": round(E8.R, 6), "max": round(E8.W - E8.R, 6), "default": None, "unit": "m",
              "doc": "ball in hand only: where to place the cue ball first (with cue_y)"},
    "cue_y": {**NUM, "min": round(E8.R, 6), "max": round(E8.L - E8.R, 6), "default": None, "unit": "m",
              "doc": "ball in hand only (with cue_x); above the head string (break, scratch on the break): y < L/4"},
    "call": {"type": "enum", "values": CALLS, "default": None,
             "doc": "every shot after the break (not the break): BALL:POCKET (a ball you may hit first, a pocket of "
                    f"{list(E8.POCKET_IDS)}), e.g. 3:rc or 8:lt; or safety"},
    "bridge": {"type": "enum", "values": list(BRIDGES), "default": "hand",
               "doc": "the bridge that guides the cue: cloth (the robot's left hand on the cloth, a player's stance), "
                      "hand (the left hand on the rail top) or rest (a mechanical bridge, WPA 1.4(c)); /spec "
                      "robot.bridges says where each reaches"},
}
ORDER = ("aim_deg", "speed", "spin_x", "spin_y", "bridge", "cue_x", "cue_y", "call")   # the call's arguments

SHOOT = SkillContract(
    name="shoot",
    call="shoot(aim_deg, speed, spin_x, spin_y, bridge, cue_x, cue_y, call)",
    args={k: FIELDS[k] for k in ORDER},
    returns="one low-level command {type: stroke, stance: [x, y, facing_deg], bridge, rows[, qd, tau, kp, kd, "
    "grip_m, ext_m]} (game spec: the low level; the platform keeps the request's bridge, call and cue placement) or "
    f"None (nothing happens: the shot is not played); the optional step(*, state, spec) is called every {STEP_EVERY} "
    "control steps (30 ms) from the stroke's first row until it ends and returns None or a plan update {rows[, qd, "
    "tau, kp, kd]}: the plan from that step on (it replaces the rest of the plan; a column left out keeps the plan in "
    "force's own values), as the platform's own closed loop does",
    measured="the cue's state where its tip meets the cue ball (the stroke stage's measurement: pooltool's V0, phi, "
    "a, b, before the execution scatter), the request played as a ball-in-hand shot (the cue ball at cue_x, cue_y, "
    "the other balls as the case's table; the skill sees them only in the head camera's looks) with the robot standing "
    "ready at the command's stance: "
    "speed_err_rel = |V0 - speed| / speed, phi_err_deg (the cue's azimuth against aim_deg, the smaller way round), "
    "spin_x_err = |a - spin_x|, spin_y_err = |b - spin_y|; fouls = no contact within the stroke's time, any ball "
    "touched by the robot, its cue or its bridge (the tip on the cue ball excepted), a fall; refused = the command or "
    "a plan update refused (its shape, the stance, the arbiter's checks)",
    tolerances=(Tolerance("speed_err_rel", 0.05, text="the cue's speed at contact within 5 % of the request"),
                Tolerance("phi_err_deg", 0.5, text="the cue's direction within 0.5 deg"),
                Tolerance("spin_x_err", 0.15, text="the tip's offset to the right within 0.15 ball radii"),
                Tolerance("spin_y_err", 0.15, text="the tip's offset upwards within 0.15 ball radii")),
    must_be_zero=("refused", "fouls"),
    metrics=("t_contact_s",),
    feasible="every API-test request is drawn as the matches draw shots (the cue ball and the direction uniform on "
    "the table, 15 other balls scattered, a bridge that reaches it, the speed up to that bridge's cap for the shot, "
    "spins up to 0.4) and kept only if the platform's skill delivers it within the tolerances (the B9 test re-runs "
    "every hidden one)",
    replaces="one stroke per shot: shoot() once, then step() until the stroke ends",
    notes={"state": "shoot's state: what you see at the shot, never the table's coordinates: your observation "
                    "state (balls_on_table, ball_in_hand, ...; the API test: balls_on_table, cue_ball_on_table, "
                    "ball_in_hand), step, and looks = four observations {image_png_b64, tiles, cameras, look}: "
                    "the head camera's images of the table as the stroke finds it (the cue ball placed first with "
                    "ball in hand), standing at the middle of each side and each end facing the table's centre, as "
                    "/observe draws them for those looks (the public requests leave them out: rehearse on their "
                    "reference.table, or look in the practice world); the cue ball's position is cue_x, cue_y when "
                    "given, else yours to perceive. step's state: the robot's own sensors only, "
                    "{step: control steps since the stroke's first row, t, q, qd, tau (joints in /spec robot.joints "
                    "order), imu_quat (w x y z, world), imu_gyro (pelvis frame)}: never the cue's, the base's or the "
                    "balls' true pose (keep what shoot saw)",
           "frame": "the table's: x, y on the playing surface (0..W, 0..L), the floor at z = 0 (/spec robot.frame)",
           "stroke": "the robot is teleported in its carry posture (/spec robot.carry) to the stance, its rows run "
                     "from there through the robot library's joint arbiter (100 Hz); the stroke ends at the tip-ball "
                     "contact, a fall, a refused plan or 10 s"},
)
CONTRACTS = {"shoot": SHOOT}
