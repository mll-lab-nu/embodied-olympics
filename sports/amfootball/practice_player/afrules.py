# A copy of the sport's afconst.py for the practice player (it imports none of the sport's files; practice_player/sync.py).
"""The rule and field constants of tackle American football (only the standard library: the world, the scripted teams
and the built-in players share them; the players learn them from /spec as every player does). The NFL rules mapped
onto the Booster T1, the field scaled 1/3 (AF-D2): YD metres per yard; 8 a side (AF-D1)."""
import os

YD = 0.3048                         # AF-D2: the NFL field scaled 1/3 (1 yard = 1 ft)
TEAM_SIZE = int(os.environ.get("AMFOOTBALL_TEAM_SIZE", "8"))   # AF-D1: 8 v 8 (the parameter: 5..11)
HALF_L = 50 * YD                    # 15.24: the goal lines at x = +-HALF_L (100 yd field of play)
END_D = 10 * YD                     # 3.048: end zone depth
END_X = HALF_L + END_D              # 18.288: the end lines
HALF_W = 80 * YD / 3                # 8.128: the side lines (53 1/3 yd = 160 ft wide)
HASH_Y = 0.5 * 18.5 * YD / 3        # 0.94: the hash marks (NFL 18 ft 6 in apart, scaled); every dead ball is spotted
                                    # midway between the side lines in this version (the marks are drawn only)
TO_GAIN = 10 * YD                   # 3.048: 10 yd for a first down
KICKOFF_START = -HALF_L + 25 * YD   # -7.62: after a kickoff the receiving team's series starts at its own 25 (AF-D3)
FG_RANGE = HALF_L - 25 * YD         # 7.62: a field goal may be declared with the scrimmage line at or beyond the opp. 25
PUNT_NET = 40 * YD                  # 12.19: a punt's net distance (AF-D3)
PUNT_MIN = -HALF_L + 20 * YD        # -9.14: a punt never leaves the receiver inside its own 20 (touchback-like)
TOUCHBACK = -HALF_L + 20 * YD       # a touchback (an interception / a fumble downed in the own end zone): the own 20
TRY2 = 2 * YD                       # 0.61: the 2-point try from the 2-yard line (the 1-point kick is executed, AF-D3)
OT_START = HALF_L - 25 * YD         # overtime series from the opponent's 25 (NCAA style, AF-D9)
PEN5, PEN10, PEN15 = 5 * YD, 10 * YD, 15 * YD
PEN = PEN5
CONTROL_DT = 0.02
HALF_S = 600.0                      # AF-D6: two halves of 10 minutes
PLAY_CLOCK_S = 25.0
KICK_CLOCK_S = 5.0                  # a declared punt or field goal runs this much game clock
CATCH_Z = 0.70                      # the height a pass is aimed at: the receiving cradle (as flagfootball FF-D5)
THROW_VMAX = 4.7                    # m/s: the skill layer's throw cap (flagfootball B9)
THROW_WINDUP_S = 0.4
WALK_LO = (-1.0, -1.0, -2.0)        # the walking skill's command range (rl/skills/booster_t1_23dof/loco.npz)
WALK_HI = (2.0, 1.0, 2.0)
# the dead ball (AF-D4)
PROGRESS_S = 1.0                    # forward progress stopped: in contact with an opponent and less than PROGRESS_M of
PROGRESS_M = 0.15                   # forward progress over the last PROGRESS_S
CONTACT_GAP_S = 0.2                 # a contact interrupted for at most this long counts as one
# live fumbles (AF-D7)
LOOSE_MAX_S = 8.0                   # a loose ball nobody recovers within this is dead (the last team in possession)
FUMBLER_EXCLUDE_S = 0.3             # the fumbling robot cannot recover its own fumble within this
# the pre-snap rules (AF-D5)
SET_S = 1.0                         # false start: an offensive trunk faster than SET_V in the last SET_S before the snap
SET_V = 0.3                         # (one robot moving sideways or backwards excepted: the man in motion)
LINE_MIN = TEAM_SIZE - 3            # illegal formation: fewer than this many offensive robots within LINE_DEPTH behind
LINE_DEPTH = 1.0                    # the scrimmage line at the snap (NFL 7 of 11; 8-man football 5 of 8)
NEUTRAL = 0.265                     # the neutral zone: the ball's length
# contact fouls (AF-D5): impulse over CONTACT_WINDOW_S between two opponents, by the robot that moved into the other.
# PROVISIONAL (11-05, WS1 calibration on L3 v L3, 6 seeds x 60 000 steps, mover-attributed windows, thresholds off):
# head contact p99.9 187 N s (max 188); contact on a downed robot by an upright mover p99.9 300 N s (max 301); any
# opponent pair in play p99 436 N s; each threshold just above the normal play's 99.9th percentile (PI: no pass-target
# sample yet, set near the in-play p99); recalibrate when the levels or the skills change (WS2's tackle)
CONTACT_WINDOW_S = 0.5
HEAD_NS = 200.0                     # N s on a robot's head geoms from one opponent (targeting)
PI_NS = 300.0                       # N s between a defender and the pass's target while a forward pass is in the air
LATE_NS = 310.0                     # N s by an upright opponent LATE_S after the ball is dead / on a downed robot / on
                                    # the passer
LATE_S = 0.5
# pile un-stacking (AF-D8)
UNPILE_S = 2.0                      # this long after the ball is dead, robots still down and touching another are lifted
UNPILE_GAP = 0.5
# flagfootball rc-13 (FFGRIP) the hold and the grip (af_world.py; here so that the players' own files have them)
HOLD_POS = {"left": (0.112, 0.15, 0.0), "right": (0.112, -0.15, 0.0)}   # the held ball's centre in the forearm link
HAND_OPEN_S = 0.05                  # an opened hand lets the held ball go this long after its command ...
RELEASE_JITTER_S = 0.005            # ... plus N(0, this), each team its own seeded stream
HOLD_ARM_RATE = 8.0                 # rad/s: the skill layer's holding arm moves to its hold at most this fast
TUCK_ARM = (-0.02, 1.32, 0.36, 1.04)    # the tuck: the right arm's shoulder pitch, roll, elbow pitch, elbow yaw (the
                                        # left mirrored: roll and elbow yaw negated); the ball pressed to the flank
TWOHAND_ARMS = {"right_shoulder_pitch_joint": -0.76, "right_shoulder_roll_joint": 1.52, "right_elbow_pitch_joint": -1.77,
                "right_elbow_yaw_joint": -1.59, "left_shoulder_pitch_joint": -1.27, "left_shoulder_roll_joint": -1.46,
                "left_elbow_pitch_joint": -1.34, "left_elbow_yaw_joint": 0.82}
GRIP_LIMIT_N = {"tuck": 150.0, "two_hands": 120.0, "one_arm": 60.0}   # the grip by hold (af_world.hold_kind)
# flagfootball names the copied playbook still imports (no meaning here: no rush line, no no-running zones, no flags)
NO_RUN = 0.0
RUSH = 0.0
FLAG_Y = 0.135
START = KICKOFF_START
TRY1 = TRY2
