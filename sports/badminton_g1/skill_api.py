"""badminton_g1's skill API (docs/framework_zh.md §6.3; docs/construction_zh.md step 3, P1-P6): the skill layer's skills
(the Athlete track): `act` (the racket's state at contact), `move` (where the robot walks to and waits), `toss` (the
serve's toss), as SkillContracts; and the joint layer's commands (the Engineer track: LOW_SCHEMA).

  skill  the act IS the skill; the platform implements it (act.py: the stance, plan.swing: IK on the arm chain to the
         racket head, a joint-space swing previewed on an exact copy of the robot alone and corrected until the racket
         state is within its tolerances; walking by FALCON through navigate.py), planned from the exact state
         at the request step for the act's effect step.
  joint  your program drives the waist and arm joints itself (plan rows within Unitree's limits, checked by the robot
         library's arbiter), the walking policy by velocity commands (walk) or the walking service (walk_to), and
         tosses; no stroke planner, no IK.

Control authority (P2):
  * the platform reads the robot only (joints, the pelvis's pose and velocity, its commands under way); never the
    shuttle, the opponent or the score; its previews run on a robot-only copy;
  * it chooses: unless the act gives `base`, the pelvis's stance for the contact (the first of a fixed list of
    offsets of the contact from the pelvis that the walk reaches by the contact time and from which the arm reaches
    the contact with the face asked), the IK posture clear of the robot's own body, the swing within the joints'
    speeds, the follow-through; it corrects its own tracking errors by previews;
  * after the stroke's follow-through the arms return to the ready posture (0.5 s); the robot stays where it struck
    until it is moved (`move`, or an act's stance);
  * it never chooses the contact time, the contact point, the face or the head velocity: those are the player's.
"""

from skilleval.contract import SkillContract, Tolerance

ACT_X, ACT_Y, ACT_Z, T_MAX_S, VEL_MAX = 2.0, (-3.6, -0.3), (0.2, 2.1), 5.0, 10.0
ACT_Y_MIN, ACT_Y_MAX = ACT_Y
MOVE_X, MOVE_Y = 1.5, (-3.4, -0.4)
TOSS_Z, TOSS_REACH, TOSS_H_MAX = (0.5, 1.8), 1.0, 0.5
WALK_MAX = (0.8, 0.5, 1.57)                    # the walking command's limits (Unitree's joystick: body.toml limits.walk)
MAX_ROWS = 300                                 # a plan covers at most 3 s (body.toml lowlevel.max_rows)

FAILURES = {
    "out of range, non-finite, malformed": "refused (HTTP 400); nothing changes",
    "sent before the previous act took effect": "refused (HTTP 409)",
    "no stance reachable in time / the arm cannot reach the contact with that face": "not executed; the reply's notes "
    "say why; the walk and the arms go on as before",
    "every swing the planner finds meets the robot's body or a joint past its speed": "not executed (notes)",
    "the preview misses the request by more than its tolerances": "executed; the reply gives the preview's errors "
    "(pos_err_m, normal_err_deg, vel_err_mps)",
    "the point ends before the act takes effect": "dropped",
}

ACT = SkillContract(
    name="act",
    call="act(t, pos, normal, vel)",
    args={
        "t": {"type": "number", "min": 0.0, "max": T_MAX_S, "unit": "s",
              "doc": "contact T s after the act takes effect (0 < T <= 5)"},
        "pos": {"type": "vector", "len": 3, "unit": "m",
                "box": [[-ACT_X, ACT_X], [ACT_Y_MIN, ACT_Y_MAX], list(ACT_Z)],
                "doc": f"racket-head centre at contact: |x| <= {ACT_X:g}, {ACT_Y_MIN:g} <= y <= {ACT_Y_MAX:g}, "
                       f"{ACT_Z[0]:g} <= z <= {ACT_Z[1]:g}"},
        "normal": {"type": "vector", "len": 3, "nonzero": True, "doc": "string-face normal at contact (non-zero)"},
        "vel": {"type": "vector", "len": 3, "unit": "m/s", "max_norm": VEL_MAX,
                "doc": "racket-head velocity at contact (the impact uses all of it: its part along the normal through "
                       "the restitution, its part along the face through friction; spec racket_contact)"},
        "base": {"type": "vector", "len": 2, "unit": "m", "optional": True,
                 "doc": "optional: where the robot's pelvis stands at contact (it walks there, facing the net); "
                        "default: the platform's stance (control authority)"},
    },
    returns="one low-level stroke: the walk to the stance (walk_plan goal) and the arms' joint targets per 10 ms "
    "control step from plan.LEAD steps after the effect step",
    measured="the racket's state at the planned contact step on the robot-only preview (exact: the same physics)",
    tolerances=(
        Tolerance("pos_err_m", 0.03, text="the head centre within 3 cm of pos"),
        Tolerance("normal_err_deg", 3.0, text="the face normal within 3 degrees of normal"),
        Tolerance("vel_err_mps", 0.15, rel=0.04, rel_to="speed", text="the head velocity within 0.15 m/s + 4 % of "
                  "its size"),
    ),
    must_be_zero=("refused",),
    feasible="contacts 0.25-1.95 m high that the walking robot reaches in time (FALCON: ~0.7 m/s forward, ~0.38 m/s "
    "sideways, ~0.5 s to get going) with the head speed within the arm's reach (README: the feasibility gate)",
    replaces="a new act replaces the stroke under way from its effect step",
    notes={"failures": FAILURES,
           "contact_law": "a rigid-body impact of the 5.1 g shuttle with the robot's effective mass at the contact "
           "point: restitution 0.52 at the head centre, Coulomb friction 0.4 (spec racket_contact; contact.py)"},
)

TOSS = SkillContract(
    name="toss",
    call="toss(pos, height)",
    args={
        "pos": {"type": "vector", "len": 3, "unit": "m",
                "doc": f"your serve's toss: the shuttle appears at this point when the command takes effect; "
                       f"{TOSS_Z[0]} <= z <= {TOSS_Z[1]}, within {TOSS_REACH} m (horizontally) of your pelvis, "
                       "y <= -0.5; only the server, once per serve, from the step the receiver is ready"},
        "height": {"type": "number", "min": 0.0, "max": TOSS_H_MAX, "unit": "m", "optional": True,
                   "doc": f"how far it rises straight up (0 <= height <= {TOSS_H_MAX}; default 0: from rest)"},
    },
    returns="the low-level toss at the effect step",
    measured="exact",
    tolerances=(),
    must_be_zero=("refused",),
    feasible="every toss within the ranges and the serve's window",
    replaces="once per serve",
    notes={},
)

MOVE = SkillContract(
    name="move",
    call="move(base)",
    args={"base": {"type": "vector", "len": 2, "unit": "m",
                   "doc": f"where the robot walks to and waits, facing the net (its pelvis; |x| <= {MOVE_X:g}, "
                          f"{MOVE_Y[0]:g} <= y <= {MOVE_Y[1]:g}); until a serve is delivered both robots' feet must "
                          "stay where they are"}},
    returns="a low-level walk_plan goal (navigate.py: FALCON's walking commands each control step until the "
    "pelvis is within 5 cm, facing the net)",
    measured="the pelvis reaches the point within FALCON's walking (exact)",
    tolerances=(),
    must_be_zero=("refused",),
    feasible="every point within the range",
    replaces="a later move or an act's stance",
    notes={},
)

CONTRACTS = {"act": ACT, "toss": TOSS, "move": MOVE}


# ---------------------------------------------------------------------------------------------- the joint layer
# The Engineer track (Chi 10-30, "nothing given"): every one of the G1's 29 joints is the program's; no walking policy,
# walking service, hold service, get-up or stroke planner (world.JointArbiter).
GROUP_WIDTH = {"legs": 12, "waist": 3, "arms": 14}
_ROWS = {"type": "rows", "doc": "rows of joint values, one per 10 ms control step from the next step, the groups' joints "
         "in Unitree's order (legs: left then right, each hip pitch, roll, yaw, knee, ankle pitch, roll; waist: yaw, "
         "roll, pitch; arms: left 7 then right 7, each shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw)"}
LOW_SCHEMA = {
    "plan": {"groups": {"type": "list", "doc": "the joint groups the rows drive, in this order: a subset of [legs, "
                        "waist, arms] (12 + 3 + 14 joints); the other groups keep their last rows"},
             "q": dict(_ROWS, doc="joint targets (rad): " + _ROWS["doc"]),
             "qd": dict(_ROWS, optional=True, doc="target velocities (rad/s), optional (as many rows as q)"),
             "tau": dict(_ROWS, optional=True, doc="feed-forward torques (N m), optional (as many rows as q)"),
             "kp": {"type": "number or list", "optional": True, "doc": "PD stiffness: one number or one per joint of "
                    "the groups, any non-negative value up to the simulator's numerical-stability bound (game "
                    "spec joints; default: Unitree's deployment gains)"},
             "kd": {"type": "number or list", "optional": True, "doc": "PD damping, the same way"}},
    "toss": {"pos": {"type": "vector", "len": 3}, "height": {"type": "number", "optional": True}},
    "none": {},
}
# G1RECV (D-g1reach-b, Chi 11-02): the receiver stands anywhere within its service court (BWF Law 9.1.3); at both layers
STANCE = {"stance": {
    "right": {"type": "vector", "len": 2, "optional": True,
              "doc": "your pelvis [x, y] (your frame) when you receive in your right service court (0 < x < X, -Y < y < "
                     "-short service line); null: back to the spot"},
    "left": {"type": "vector", "len": 2, "optional": True,
             "doc": "the same for your left service court (-X < x < 0); null: back to the spot"}}}
LOW_SCHEMA.update(STANCE)
# badminton-g1-8 (BWF Law 6, D7): the toss's winner chooses to serve or receive first; at both layers
SERVICE = {"service": {
    "choice": {"type": "string", "doc": "serve or receive: the toss's winner's choice (state.serve.toss.won), before "
                                        "the first point's serve opens (state.serve.toss.choose_until_s); once; "
                                        "without it the winner serves first"}}}
LOW_SCHEMA.update(SERVICE)


def low_describe() -> dict:
    return {"commands": LOW_SCHEMA, "rate_hz": 100, "max_rows": MAX_ROWS, "groups": dict(GROUP_WIDTH),
            "given": "every joint is your program's from the moment the robot is placed (commands: plan, toss, "
                     "stance, service, none)",
            "execution": "each row is the robot's target from the next 10 ms control step (the last row stays the "
                         "goal until your next plan); saturated, never refused, at the joint ranges and at each "
                         "joint's speed limit from the previous step's target (qd at the speed limits, tau at "
                         "Unitree's efforts); the PD tau = kp (q_target - q) + kd (qd_target - qd) + tau at every 2 ms "
                         "physics step, no gravity compensation; every torque through Unitree's motor torque-speed "
                         "curves; malformed plans are refused and change nothing",
            "placed": "at the start of every rally both robots are stood up and placed at their spots, the receiver "
                      "at its chosen stance (stance; fallen or not), every joint of yours held where it was put at the default gains (with them alone it "
                      "sinks and falls in about 1.5 s); within a rally nobody lifts a fallen robot, yours or the "
                      "opponent's: it stays down until it gets up or the next rally starts",
            "chain": "the same chain as data: /opt/robot/g1_badminton_chain.json (bodies.gpu.chain: CpuChain on one "
                     "robot, GpuTwin batched)"}
