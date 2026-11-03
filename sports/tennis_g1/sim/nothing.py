"""tennis_g1-7 (the owner's release scope of 2026-11-01, B5): nothing is given for a seat's robot at the joint layer
(as badminton_g1 3a, #456; the GPU nothing-given tests of 10-30 / 11-02, tools/test_only/tennis_g1_nothing.py on the test
branches, folded into the sport). For each robot of a seat (an entrant; in a practice world the practising seat's, not
the practice player's; never the platform side's):

  - no walk: a {"type": "walk"} act and a joints act with a `walk` field are refused (HTTP 400, WHY); `game spec`
    offers no walk (plugin.JointLayer, TennisG1Sport.spec);
  - no walker and no stand: at every placement (deviation G3) the robot is put in the ready pose and every joint is
    held there by plain joint PD (tau = kp (q_target - q) - kd qd on the joint sensors' reading, no gravity
    compensation, no feed-forward, no balance term) at the interface's DEFAULT gains (game spec interface.pd, #417).
    With those gains alone the placed G1 sinks and falls (FALLS_IN); one stiff row (STIFF_TEXT) holds it up. FALCON
    never runs for it. After the program's first command its joints follow only its commands; the reflex and the fall
    hold the pose by plain PD as in every task; the safe action for a side that leaves holds the robot's last targets
    by plain PD at the gains in force (plugin.TennisG1.failsafe).
The opponent (the platform side, robot B) keeps its walker at its placement, as the practice player's robot does."""
from __future__ import annotations

import math

WHY = ("walk is not offered in this task (nothing is given: no walking, stand, balance or get-up service); drive "
       "every joint with joints commands (all 29 targets take the legs from their placement hold) and balance the "
       "robot yourself")
ACT_CALL = ("{'type':'joints','q':[29 targets] or [[29], ...] (rows, one per 10 ms step from the next) or 17 / rows of "
            "17 (waist and arms; the legs keep their placement hold or your last leg targets), optional 'kp', 'kd' "
            "(one number or one per column of q, any non-negative values; a kp above interface.pd.kp_max, the "
            "simulator's stability bound, is clipped), 'qd' (velocity targets, q's shape)} "
            "| {'type':'toss','pos':[x,y,z],'height':H} (your service). No walk act in this task")
GAINS_TEXT = ("the default gains of game spec interface.pd: legs kp 100 100 100 150 40 40 / kd 2 2 2 4 2 2 (hip "
              "pitch, roll, yaw, knee, ankle pitch, roll: Unitree's deployment PD), waist kp 300 / kd 3, arms kp 100 "
              "100 50 50 20 20 20 / kd 2 2 2 2 1 1 1 (shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw: the "
              "body's default gains, Unitree's walking deployment)")
# the same in the arbiter's joint order (legs left, right; waist; arms left, right): hold_gains checks the interface
DEFAULT_KP = (100.0, 100.0, 100.0, 150.0, 40.0, 40.0) * 2 + (300.0,) * 3 + (100.0, 100.0, 50.0, 50.0, 20.0, 20.0, 20.0) * 2
DEFAULT_KD = (2.0, 2.0, 2.0, 4.0, 2.0, 2.0) * 2 + (3.0,) * 3 + (2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0) * 2
FALLS_IN = 1.2          # s: the placed G1 under GAINS_TEXT alone (tests: test_tennis_g1_nothing.py; measured 1.15 s,
                        # round 1 and again on core 0.5.7 with #417's gains and the joint sensors, seeds 1-4)
STIFF_TEXT = ("one stiff row holds it up standing still: legs kp 400 / kd 8 (measured: kp 300 / kd 6 holds it only "
              "about 2.9 s), or the body's stand-hold gains (legs kp 700 700 500 900 300 300 / kd 12 12 8 15 6 6)")
HOLD = (f"at every placement your robot is put in the ready pose with every joint held there by plain joint PD "
        f"(tau = kp (q_target - q) - kd qd: no gravity compensation, no feed-forward, no balance term) at {GAINS_TEXT}, "
        f"until you command it; with these gains alone it sinks and falls in about {FALLS_IN:.1f} s; {STIFF_TEXT}. "
        "No walker, stand, balance, hold or get-up service ever drives it (FALCON does not run for it); your program "
        "must keep the robot up itself")
WALKER = ("none for your robot in this task: no walk act, no joints walk field, and no walker holds it; " + HOLD)
EACH_POINT = ("every point starts with both robots standing still in the ready pose at their spots (serve.spot); "
              + HOLD + "; the opponent's robot is held by its walker until its program commands it")

# the instruction's line under "Your robot and interface" (tools/generate.py task_records puts it after the track line)
INSTRUCTION = ("- Nothing is given for your robot: " + HOLD + ". A command without kp / kd uses those default "
               "gains: send your own.")


def hold_gains(arb):
    """The placement gains in the arbiter's joint order: (kp, kd) = the interface's default gains (OpenArbiter
    open_kp / open_kd: the legs at body.toml [walk] kp / kd, waist and arms at its [lowlevel.default] gains), checked
    against the texts (DEFAULT_KP / DEFAULT_KD) and the simulator's stability bound (kp_max; kd has none)."""
    import numpy as np
    kp, kd = np.asarray(arb.open_kp, float).copy(), np.asarray(arb.open_kd, float).copy()
    if kp.shape != (len(DEFAULT_KP),) or not np.array_equal(kp, DEFAULT_KP) or not np.array_equal(kd, DEFAULT_KD):
        raise ValueError("nothing: the interface's default gains changed: update GAINS_TEXT, DEFAULT_KP / DEFAULT_KD "
                         "and the measured facts")
    if (kp > np.asarray(arb.kp_max, float) + 1e-9).any() or (kd > np.asarray(arb.kd_max, float) + 1e-9).any():
        raise ValueError("nothing: the hold gains exceed the simulator's stability bound")
    return kp, kd


def plain_hold(R, d):
    """Robot R right after its placement: every joint on plain PD at where it is (the ready pose) at hold_gains, owned
    by the program's side ("plan": no hold with gravity compensation, no walker), and its walker switched off."""
    arb = R.arb
    kp, kd = hold_gains(arb)
    q0 = d.qpos[R.qadr].copy()
    arb.reset(d, legs="agent")
    for g in ("legs", "waist", "arms"):
        ix = arb.GROUPS[g]
        arb.plans[g] = dict(Q=q0[ix][None], QD=None, TAU=None, i=0, kp=kp[ix], kd=kd[ix], clip=True, take=False)
        arb._set_owner(g, "plan", "placement: plain joint PD at the default gains (nothing given)")
    arb.q_a[:] = arb.q_b[:] = q0
    arb.kp[:], arb.kd[:] = kp, kd                # in force from now (begin_step sets them from the plans too)
    arb.ff[:] = 0.0
    arb._walk_targets = lambda d: None          # FALCON never runs for this robot (its memory stays as reset)


def strict(R, d):
    """Robot R from now on: every placement by plain_hold (a subclass of its class: its own place, then the hold)."""
    if not getattr(R, "walk_off", False):
        R.__class__ = _strict_class(type(R))
    plain_hold(R, d)                            # the robot is placed already (the match's first point)


_STRICT: dict = {}


def _strict_class(base):
    if base not in _STRICT:
        class StrictRobot(base):
            walk_off = True

            def place(self, d, xy_own, yaw_own=math.pi / 2, q=None):
                super().place(d, xy_own, yaw_own, q)
                plain_hold(self, d)
        _STRICT[base] = StrictRobot
    return _STRICT[base]
