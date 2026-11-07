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
HASH_Y = 0.5 * 18.5 * YD / 3        # 0.94: the hash marks (the NFL's inbounds lines: 70 ft 9 in from each side line, 18 ft
                                    # 6 in apart, scaled 1/3; NFHS 53 ft 4 in from the side lines would put them at +-2.71
                                    # and the formation's wide robots on the side line). A dead ball between them is
                                    # spotted where it died, outside them (or out of bounds) on the nearer one; an
                                    # incomplete pass returns to the previous spot (AF-D4)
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
REFUSAL_DELAYS = 12                 # AF-D16: a team whose offence commits this many delays of game in a row without a
                                    # snap refuses to play (NFL 17-1): it forfeits, the match ends and it loses by
FORFEIT_MARGIN = 60                 # this many points (sport.toml [score] forfeit; the NFL records a forfeit 2-0)
KICK_CLOCK_S = 5.0                  # a declared punt or field goal runs this much game clock
CATCH_Z = 0.70                      # the height a pass is aimed at: the receiving cradle (as flagfootball FF-D5)
THROW_VMAX = 6.0                    # m/s: the skill layer's throw cap (amfootball-2; flagfootball B9's 4.7 was one fixed
                                    # joint-level swing): in this world a joint-level swing of the T1's right arm (the
                                    # shoulder pitch driven to -3.2, release 0.10-0.14 s into the swing) releases 6.0-6.4
                                    # m/s at 48-59 deg, no fumble, the thrower upright; the E4310 arm motors (17.59 rad/s)
                                    # allow ~6.8 m/s from the shoulder pitch alone; the one-arm grip (60 N) ~8.4 m/s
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
# contact fouls (AF-D5, amfootball-2): robots run no injury risk, so the safety fouls (head contact, roughing the
# passer, unnecessary roughness) are not called; the game-order fouls are: encroachment (af_referee.ENCROACH_NS), the
# late hit and pass interference, each against the robot that moved into the other (contact impulse between two
# opponents). Calibration (11-06, L3 v L3 on the camera model, 29 full games: 10 on amfootball-1, 19 on amfootball-2;
# scratch afr/calib.py): PI: from the release until the ball is touched, the window impulse of each pass target -
# opponent contact (per pass and opponent, n = 137 from 324 forward passes): p50 8 N s, p90 51, max 337; the contacts
# of at most 3 control steps (incidental brushes, n = 53) at most 17 N s but for one 188 N s hit: PI_NS 20 N s,
# PROVISIONAL (few coverage samples: the levels throw ~12 forward passes a match). Late hit (af_referee._late_hits): a NEW
# contact after the whistle that knocks the opponent down. Clean L3 v L3 (10 games, the late hit not called): 1.9 new
# contacts a match after LATE_S by a robot on its feet closing at 0.5 m/s or more (the levels walking back to the
# formation through opponents), their impulse over the first 0.5 s 2-110 N s, closing 0.2-1.6 m/s, approach 0-1.2 s:
# no different from a deliberate post-whistle tackle with the platform's tackle skill (ram2.py: 12-74 N s, closing
# 0.6-1.0 m/s); only the effect differs: 1 of the 19 clean contacts was followed by its victim's fall within 2 s, 3 of
# 5 deliberate tackles on a standing robot knocked it down (1.2-1.4 s after the contact began). Contact with a robot
# already down cannot be told from a pile squeeze (clean 13-43 N s, deliberate 13-65): not called
CONTACT_WINDOW_S = 0.5
PI_NS = 20.0                        # pass interference (NFL 8-5): N s between the pass's target (beyond the line) and an
                                    # opponent from the release of a forward pass until a robot touches the ball, by the
                                    # robot that moved into the other while not playing the ball; the defence's only if
                                    # the pass is not completed
PI_PLAY_V = 0.3                     # a robot plays the ball (af_referee._playing_ball) while it is no more than PI_SIDE_M
PI_PLAY_R = 0.6                     # farther than the other robot from the point P where the pass comes down to
PI_SIDE_M = 0.2                     # CATCH_Z and closes on P at PI_PLAY_V m/s or more or stands within PI_PLAY_R of it
                                    # (contact from farther away goes through the opponent: NFL 8-5-3)
LATE_S = 0.5                        # the late hit: a contact begun from LATE_S after the dead moment (to
                                    # af_referee.LATE_WIN_S) between opponents not in contact before, by a robot on its
LATE_NS = 10.0                      # feet closing at af_referee.LATE_V or more, LATE_NS or more over its first
LATE_FALL_S = 2.0                   # CONTACT_WINDOW_S (brushes 2-8 N s), the opponent (on its feet) down within
                                    # LATE_FALL_S of the contact's start
BALL_W_MAX = 70.0                   # rad/s, AF-D15: the ball's spin is held to this in every state (in flight, loose,
                                    # held, rolling dead): under the implicitfast integrator at 5 ms physics steps the
                                    # ellipsoid's end-over-end tumble grows without bound, the faster the sooner, and
                                    # MuJoCo then resets the whole world (probe 11-06, no gravity, unheld: 30 rad/s stays
                                    # over 8 s; 45 grows to 600 in 8 s; 63 diverges at 7.4 s; 120 within 2 s; an L3 v L3
                                    # game's 166 rad/s pass reset every robot to the origin; held, 166 stays at 70 with
                                    # no warning). A thrown spiral spins about 600 rpm = 63 rad/s (W. J. Rae, "Flight
                                    # dynamics of an American football in a forward pass", 2003): real throws stay below
DEAD_ROLL_S = 2.0                   # a dead ball keeps rolling this long, out of play (no robot touches it), then the
                                    # officials spot it (the next snap's timing counts from the dead moment as before)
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
