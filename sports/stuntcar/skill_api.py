"""stuntcar's skill API (docs/framework_zh.md §6.3; framework/skilleval/README.md): the platform's eight car skills, the same in
both modes.

  high  Agent as Athlete: the acts drive / boost / attitude / roll / land / line / main / cut ARE the skills; the
        platform implements them (skills.Platform, run by plugin.SkillLayer every control step)
  low   Agent as Robotics Engineer: the player implements the same calls itself, from the toolkit only
        (seat/toolkit.toml: the thrust command, the nozzle and tank model, the course geometry), as one controller
        /app/output/skill/land.py (named after its core skill): each call sets that skill's target and returns the thrust command for now;
        step(*, state, spec) returns the thrust command every 3 control steps (the evaluation's act latency D)

This file is the contract's single source: the request fields (plugin.HIGH_SCHEMA is built from them), what is
measured, the tolerances and what counts as success (framework/skilleval/contract.py). Standard library only.

The API test (lowlevel/evaluator.py): one case = one run of our reference player's own matches, replayed from rest with
its skill calls at the same control steps, every call and step() answered by the implementation under test. A case
tests the skill named in it: `land` (a straight jump: the landing law alone brings the car down) or `roll` (a jump
with a roll: the roll profile, then the landing). The other calls of the run (drive, boost, line, ...) are part of the
case: the implementation has to fly the whole jump."""

from skilleval.contract import SkillContract, Tolerance

NUM = {"type": "number"}
AIR = {"throttle": {**NUM, "min": 0.0, "max": 1.0, "default": 1.0,
                    "doc": "the most the platform may open the nozzles for this skill (its authority)"},
       "air_kg": {**NUM, "min": 0.0, "max": 300.0, "default": 0.0,
                  "doc": "the air this skill may use, kg (0 = no budget); the skill stops when it has used it"}}
RETURNS = ("one low-level command: {type: thrust, nozzles[10] 0-1, wheels[4] N m, duration s, steer rad} (the thrust "
           "schema of the low level's game spec) or {type: noop}")
JUMP = ("the run replayed from rest with the case's skill calls at their control steps (an act latency D = 3 "
        "between the state a call or step() answers and its command), measured by the referee at the run's last jump")
LANDED = "failed = 1 when the referee fails the jump (collision, short or off the zone, tilted, peak load > 6 g)"

DRIVE = SkillContract(
    name="drive", call="drive(speed)",
    args={"speed": {**NUM, "min": 0.0, "max": 30.0, "unit": "m/s",
                    "doc": "wheel speed on the ground (0 = brake); in the air the wheels follow the car"}},
    returns=RETURNS, measured="part of every case (the run-up speed and the braking after the landing)",
    must_be_zero=("refused",))
BOOST = SkillContract(
    name="boost", call="boost(duration, throttle, air_kg)",
    args={"duration": {**NUM, "min": 0.01, "max": 2.0, "unit": "s"}, **AIR},
    returns=RETURNS, measured="part of every case (the lift at take-off: the row has to be cleared)",
    must_be_zero=("refused",))
ATTITUDE = SkillContract(
    name="attitude", call="attitude(roll_deg, pitch_deg, throttle, air_kg)",
    args={"roll_deg": {**NUM, "min": -45.0, "max": 45.0},
          "pitch_deg": {**NUM, "min": -40.0, "max": 40.0, "doc": "+ = nose up"}, **AIR},
    returns=RETURNS, measured="part of every case (the attitude held in the air when no roll is under way)",
    must_be_zero=("refused",))
ROLL = SkillContract(
    name="roll", call="roll(turns, duration, throttle, air_kg)",
    args={"turns": {**NUM, "min": -3.0, "max": 3.0, "doc": "full turns about the long axis, + = right side down first"},
          "duration": {**NUM, "min": 0.5, "max": 4.0, "unit": "s"}, **AIR},
    returns=RETURNS, measured=JUMP + "; turn_err_deg = |roll measured by the referee - 360 x turns|; " + LANDED,
    tolerances=(Tolerance("turn_err_deg", 30.0, text="the roll ends within 30 deg of the requested turns"),
                Tolerance("peak_g", 6.0, text="the touchdown's peak load stays within 6 g")),
    must_be_zero=("refused", "failed"), metrics=("sink_m_s", "air_used_kg"),
    feasible="every case comes from our reference player's matches and the platform's implementation lands it",
    replaces="a new roll replaces the one under way")
LAND = SkillContract(
    name="land", call="land(sink, decel, throttle, air_kg)",
    args={"sink": {**NUM, "min": -1.0, "max": 5.0, "unit": "m/s",
                   "doc": "the sink rate to reach the surface with; < 0 = off"},
          "decel": {**NUM, "min": 0.1, "max": 1.0, "default": 0.4,
                    "doc": "the share of the spare lift used to brake (lower = earlier, gentler)"}, **AIR},
    returns=RETURNS,
    measured=JUMP + "; sink_excess_m_s = the touchdown's sink rate (normal to the surface) beyond the requested sink; "
    "peak_g = the referee's peak load; " + LANDED,
    tolerances=(Tolerance("sink_excess_m_s", 1.0, text="the car reaches the surface at most 1 m/s faster than asked"),
                Tolerance("peak_g", 3.5, text="the touchdown's peak load stays within 3.5 g (no deduction)")),
    must_be_zero=("refused", "failed"), metrics=("sink_m_s", "air_used_kg"),
    feasible="every case comes from our reference player's matches and the platform's implementation lands it within "
    "the tolerances",
    replaces="a new land request replaces the old one")
LINE = SkillContract(
    name="line", call="line(y, on, throttle, air_kg)",
    args={"y": {**NUM, "min": -10.0, "max": 10.0, "unit": "m"},
          "on": {"type": "enum", "values": [True, False], "default": True,
                 "doc": "false = no lateral loop (no bank towards the line, the yaw nozzles idle, no steering on the ground)"}, **AIR},
    returns=RETURNS, measured="part of every case (wind, gusts and the hidden misalignment push the car off the line)",
    must_be_zero=("refused",))
MAIN = SkillContract(
    name="main", call="main(duration, throttle, air_kg)",
    args={"duration": {**NUM, "min": 0.01, "max": 2.0, "unit": "s"}, **AIR},
    returns=RETURNS, measured="the rear thruster; not used by our reference player's cases", must_be_zero=("refused",))
CUT = SkillContract(
    name="cut", call="cut()", args={},
    returns=RETURNS, measured="every nozzle off, every skill except drive cancelled", must_be_zero=("refused",))

CONTRACTS = {"drive": DRIVE, "boost": BOOST, "attitude": ATTITUDE, "roll": ROLL, "land": LAND, "line": LINE,
             "main": MAIN, "cut": CUT}
