"""athletics' skill API (docs/framework_zh.md §6.3; framework/skilleval/README.md): one skill, `run`, the same in both modes.

  high  Agent as Athlete: the act {type: run, vx, vy, wz} IS the skill; the platform implements it (run_policy.py: a
        G1 running policy stepped every 20 ms in the simulator, its targets through the arbiter's plans)
  low   Agent as Robotics Engineer: the player implements run(vx, vy, wz, *, state, spec) itself, from the toolkit only
        (seat/toolkit.toml: the robot model, the joint-plan interface), at /app/output/skill/run.py

This file is the contract's single source: the request ranges (the high level's act schema is built from them), what
is measured, the tolerances and what counts as success (framework/skilleval/contract.py). Standard library only."""

from skilleval.contract import SkillContract, Tolerance

CASE_S = 8.0                 # an API-test request is held this long from a standing start
SETTLE_S = 3.0               # measured from here to the end (the acceleration is not measured)

RUN = SkillContract(
    name="run",
    call="run(vx, vy, wz)",
    args={
        "vx": {"type": "number", "min": 0.0, "max": 5.0, "unit": "m/s", "digits": 4,
               "doc": "forward speed in the robot's frame"},
        "vy": {"type": "number", "min": -0.12, "max": 0.12, "unit": "m/s", "digits": 4, "default": 0.0,
               "doc": "sideways speed (left +)"},
        "wz": {"type": "number", "min": -0.5, "max": 0.5, "unit": "rad/s", "digits": 4, "default": 0.0,
               "doc": "turn rate (left +)"},
    },
    returns="one low-level command of this level ({type: plan, groups, q, ...} or None: keep the plan under way); "
    "called every 20 ms (2 control steps) with the command in force and an observation state one control step old",
    measured=f"from a standing start (the robot on the stand gains, as before the gun) the request is held for "
    f"{CASE_S:g} s, run(...) called every 20 ms with the real-time match's timing: each call gets the observation "
    "of the control step before its plan takes effect (the real-time server's next-step effect, slowdown 20), so a plan should "
    "continue from the last plan you sent, not from the observed q_target; "
    f"from {SETTLE_S:g} s to the end: the pelvis' mean forward and "
    "sideways speed in its own heading frame and its mean yaw rate (the simulator's state); vx_err, vy_err, wz_err = "
    "their distances from the request; fell = the pelvis below 0.45 m at any time; refused = plans refused or "
    "rejected (ranges, speed limits, continuity)",
    tolerances=(
        Tolerance("vx_err", 0.15, rel=0.15, rel_to="vx_req", text="mean forward speed within 0.15 m/s + 15 % of vx"),
        Tolerance("vy_err", 0.10, text="mean sideways speed within 0.10 m/s"),
        Tolerance("wz_err", 0.15, rel=0.30, rel_to="wz_abs", text="mean turn rate within 0.15 rad/s + 30 % of |wz|"),
    ),
    must_be_zero=("refused", "fell"),
    metrics=("speed_mean",),
    feasible="every API-test request comes from our reference player's own races and the platform's run delivers "
    "it within the tolerances without a fall or a refused plan",
    replaces="each call carries the command in force; a new command takes over at the next call (the high level: "
    "rate-limited as a joystick, 1.5 m/s per second forward)",
)
CONTRACTS = {"run": RUN}
