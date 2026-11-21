"""The automatic referee of wheeled robot soccer (RoboCup Small Size League, Division A 11 v 11; Division B 5 v 5 as a
preview).

Rules: "Rules of the RoboCup Small Size League", HTML edition of 2026-09-19 (github.com/RoboCup-SSL/ssl-rules, commit
2ff4be0c). Every check below names its section (§). Where the rulebook leaves a decision to the human referee, or to the
game controller operator, this referee uses a measurable definition; those places, and every other departure, are the
[[deviations]] of sport.toml (S1-S21). Game-controller behaviour (when the game continues after a stop, placement
positions) follows github.com/RoboCup-SSL/ssl-game-controller (commit 45e4b3d, 2026-10-05), cited as "GC <file>"; the
calls the official auto-referee makes with its own measures (stop speed, defender distance, dribbling, placement) follow
the TIGERs AutoReferee (Sumatra 496376d7) exactly since soccer_ssl-10; crash and pushing keep their S1 definitions by
default, with the AutoReferee's as referee options (parse_rules).

The referee is a pure function of what the world shows it (truth) once per 10 ms control step, with the 1 ms physics
sub-steps of that control step for the fast things (touches, ball speed, the ball crossing a line, collisions). It
never changes physics to make a result: its only actions are the ones a human referee or robot handler performs
(placing the ball, moving or removing a robot), returned to the world as `actions`.

Game states (rulebook appendix B "Game States"): STOP, BALL_PLACEMENT (Division A), PREPARE_KICKOFF, KICKOFF,
FREE_KICK, PREPARE_PENALTY, PENALTY, RUNNING; stages FIRST_HALF, SECOND_HALF, SHOOTOUT, POST_GAME. There is no HALT
(no humans enter the field) and no timeout (S4). The division (sim/division.py, configure()) sets the timings, the
aimless kick and who places the ball: in Division A the robots of a team (§5.2, BALL_PLACEMENT), in Division B the
referee (S3).
"""

from __future__ import annotations

import math

import numpy as np

from . import field as F
from .frames import TEAMS, attack_sign, other

# ------------------------------------------------------------------------------------------- rule constants
HALF_S = 300.0  # §4.4.1: two halves of 300 s of playing time
STOP_SPEED = 1.5  # §5.1.1, §8.4.3.2
STOP_BALL_DIST = 0.5  # §5.1.1: >= 0.5 m from the ball (robot's nearest side, §2.1.3)
STOP_DIST_TOL = 0.05  # GC engine/common.go distanceThreshold: ready to continue with the robots' centres 0.54 m out
DA_TOLERANCE = 0.015  # TIGERs AutoReferee AttackerToDefenseAreaDistanceDetector INACCURACY_TOLERANCE (15 mm)
NONSTOP_COOLDOWN_S = 2.0  # TIGERs AutoReferee detectors' cool-down per robot (see Referee.nonstop)
GRACE_S = 2.0  # §8.4.1.1, §8.4.3.2 grace periods; §8.4.2 / §8.4.3 re-trigger interval
DA_KEEPOUT = 0.2  # §8.4.1.1: 0.2 m from the opponent defense area in stop / free kick
# soccer_ssl-19, multiple defenders (§8.4.1 "Robots other than the keeper must maintain best-effort to fully stay outside
# the own defense area"; Referee._multiple_defenders): a field robot counts as in its own defense area when it is
# partially inside by more than the TIGERs AutoReferee's partial-violation margin (BotInDefenseAreaDetector
# partialTouchMargin, 20 mm: its centre closer than 0.09 - 0.02 m to the area) or its centre is inside its own goal;
# the time an opponent touches it (centres within 2 x 0.09 + 0.01 m, the detector's defenderIsPushed) does not count
DEF_PARTIAL_TOL = 0.02
DEF_PUSHED_D = 2 * 0.09 + 0.01
DEFENDER_STATES = ("RUNNING", "STOP", "FREE_KICK", "KICKOFF")  # not in ball placement (§5.2 lets robots enter), the
# kick-off and penalty preparations or a penalty (their own positioning rules)
DEFENDER_STAY_S = 2.0  # soccer_ssl-19: a field robot is called once it has stayed more than 2 s (once per stay)
IN_PLAY_MOVE = 0.05  # §5.4, §8.2: the ball is in play after moving 0.05 m
KICKOFF_TIMEOUT_S = 10.0  # §5.4: in play 10 s after a kick-off
FREE_KICK_TIMEOUT_S = 5.0  # §5.4: 5 s (Division A) / 10 s (B); configure()
PENALTY_TIMEOUT_S = 10.0  # §5.3.5
NO_PROGRESS_S = 5.0  # §8.1: 5 s (A) / 10 s (B); configure()
NO_PROGRESS_MOVE = 0.1  # GC engine/process_noprogress.go distanceTolerance
KEEPER_HELD_S = 5.0  # §8.4.1.7: 5 s (A) / 10 s (B); configure()
AIMLESS_KICK = False  # §6.2.3: Division B only; configure()
ROBOT_PLACEMENT = True  # §5.2: the robots place the ball (mandatory in Division A); B: the referee (S3); configure()
DRIBBLE_MAX = 1.0  # §8.4.1.8
BALL_SPEED_MAX = 6.5  # §8.4.2.2 (3D)
BALL_SPEED_TOL = 0.01  # TIGERs BallSpeedingDetector: a kick faster than 6.5 + 0.01 m/s
CRASH_DV = 1.5  # §8.4.2.3
CRASH_DRAWN = 0.3  # §8.4.2.3
GOAL_HEIGHT_MAX = 0.15  # §7
NONSTOP_GOAL_WINDOW = 2.0  # §7: no non-stopping foul in the last 2 s
EARLY_END_GOALS = 10  # §4.4.3
FOULS_PER_YELLOW = 3  # §8.4
YELLOW_S = 120.0  # §5.5.1 (playing time)
CARD_REMOVE_S = 10.0  # §5.5.1, appendix "Overview of Timings"
# the robot handler's return of a robot (soccer_ssl-17, S11): the platform brings a team's robot back for every team
# alike, as the league's simulation controller handles the robot count (ssl-simulation-controller handler_robot_count.go)
RETURN_WAIT_S = 3.0  # the team must have had fewer robots than allowed for 3 s
RETURN_GAP_S = 0.5  # at most one robot every 0.5 s
RETURN_BALL_X = 2.0  # outside STOP only with the ball at least 2 m from the halfway line
PENALTY_BEHIND = 1.0  # §5.3.5: other robots 1 m behind the ball
PENALTY_POS_GRACE_S = 0.1  # soccer_ssl-19 (_penalty_positions): a robot out of its penalty position for more than 0.1 s
SHOOTOUT_KICKS = 5  # §10
PREP_S = 2.0  # GC config PreparationTimeBeforeResume (2 s) and §5.2 "not earlier than 2 s"
BALL_STEADY = 0.2  # GC engine/common.go ballSteadyThreshold (m/s)
PLACEMENT_TOL = 0.15  # GC config BallPlacementTolerance / §5.2
# measurable definitions and platform timings (S1, S3, S11; ESTIMATE where marked)
PLACE_DELAY_S = 1.0  # S3: the referee places the ball 1 s after the stop (a boundary crossing shows by then)
STOP_MAX_S = 10.0  # S1: the game continues at the latest 10 s after the placement (GC waits for a human)
PREPARE_MAX_S = 10.0  # S1: GC config PrepareTimeout 10 s; then robots out of position are moved (one foul)
CRASH_REARM_S = 0.1  # S1: a new collision needs 0.1 s without contact between the pair (ESTIMATE)
PUSH_DIST = 0.3  # S1: proposal §2.3 S1, both robots travel > 0.3 m towards the pushed one (ESTIMATE)
PUSH_GAP_S = 0.1  # S1: contact gaps up to 0.1 s keep one pushing episode (ESTIMATE)
HOLD_DIST, HOLD_S = 0.25, 1.0  # S1: ball holding: >= 2 robots of a team within 0.25 m of the ball for 1 s, no opponent
# touching the ball (ESTIMATE; soccer_ssl-19: 0.25 m, was 0.15 m; _running_step)
STOP_MOVE_CLEAR = 0.1  # S1: a robot still too close to the ball when the stop ends is moved 0.1 m beyond the 0.5 m
NO_PROGRESS_REPEAT = 2  # S21: the same team holding the ball at 2 no-progress stops in a row: free kick to the other team
NO_PROGRESS_HOLD_DIST = F.ROBOT_R + F.BALL_R + 0.03  # S21: the holder's centre within 0.1415 m of the ball (ESTIMATE)
PENALTY_BACK_TOL = 0.05  # S1: "the ball has to only move towards the goal": 5 cm back is a violation (ESTIMATE)
HALF_GAME_LIMIT_S = 1500.0  # S18: half n ends at the latest at game time n x 1500 s (300 s playing + 1200 s of stops)
MATCH_GAME_LIMIT_S = 3600.0  # S18: the shoot-out ends by a seeded coin toss at game time 3600 s at the latest
SHOOTOUT_MAX_ROUNDS = 10  # S5: §10 note ("after 10 shoot-outs") -> then a seeded coin toss
KEEPER = 0  # interfaces v1 §3: robot 0 is the keeper (§4.3.6)

# §5.2 automatic ball placement (Division A; game controller config ball-placement-*, TIGERs AutoReferee
# BallPlacementSucceededDetector / BallPlacementInterferenceDetector, Sumatra 496376d7)
PLACEMENT_TIME_S = 30.0  # §5.2 / GC ball-placement-time
PLACEMENT_TOP_UP_S = 10.0  # §8.4.3.4 / GC ball-placement-time-top-up: each interference adds 10 s
PLACEMENT_MIN_S = 2.0  # §5.2: not earlier than 2 s after the placement command
PLACEMENT_REQUIRED_DIST = 1.0  # §5.2: no placement when the ball is closer than 1 m to the position ...
PLACEMENT_DA_DIST = 0.7  # ... and at least 0.7 m from any defense area (GC ball-placement-min-distance-to-defense-area)
PLACEMENT_OWN_FK_DIST = 0.05  # §5.2: no robot within 0.05 m of the ball if the next command is the placing team's
# free kick, else 0.5 m (AutoReferee: robot centre - bot radius to the ball centre)
PLACEMENT_FAILURES_MAX = 5  # §5.2 / GC multiple-placement-failures
INTERFERENCE_S = 2.0  # §8.4.3.4: a robot of the other team within 0.5 m of the ball-to-target line for > 2 s
INTERFERENCE_DIST = 0.5

# the official auto-referee's definitions (TIGERs AutoReferee, Sumatra 496376d7, modules/moduli-autoreferee
# engine/detector/*.java; the touch test: moduli-wp wp/util/BotLastTouchedBallCalculator.java), used where the
# rulebook names a judgement without a measure (soccer_ssl-10, 11-01: "follow RoboCup's rules exactly")
STOP_SPEED_MIN_S = 0.3  # BotStopSpeedDetector minViolationDuration: faster than 1.5 m/s for more than 0.3 s
DEF_KICK_MARGIN = 0.02  # DefenderToKickPointDistanceDetector margin (20 mm): centre within 0.5 + R - 0.02 m of the kick point
TOUCH_MARGIN = 0.01  # BotLastTouchedBallCalculator: a robot touches the ball within R + ball radius + 10 mm ...
TOUCH_FWD_MAX, TOUCH_BWD_MAX, TOUCH_VEL_S = 0.1, 0.01, 0.05  # ... of a segment 50 ms of ball travel long, at most
# 0.1 m ahead of the ball and 0.01 m behind it
MAX_ROBOT_HEIGHT = 0.15  # RuleConstraints maxRobotHeight: a ball higher than this touches no robot
PLACEMENT_EMA_ALPHA = 0.97  # BallPlacementSucceededDetector ballMovingFilterAlpha (one update per control step: ESTIMATE
PLACEMENT_STILL_DIST = 0.005  # of the AutoReferee's frame rate); the ball is still when its filtered position is < 5 mm away
# soccer_ssl-18: the AutoReferee judges the placement on its camera-tracked ball, so with SSL-Vision (Division A) a
# placement succeeds only once the cameras have seen the ball within PLACEMENT_TOL of the position, in frames already
# delivered to the players, for PLACEMENT_SEEN_S without a gap longer than PLACEMENT_SEEN_GAP_S (one missed 15 ms
# frame), the last of them within that gap of the newest delivered frame
PLACEMENT_SEEN_S = 0.2
PLACEMENT_SEEN_GAP_S = 0.03
# referee options (Referee.rules; plugin: RCB_SSL_REFEREE_RULES): the two judgements under study
CRASH_DIST_FACTOR = 1.1  # BotCollisionDetector minDistanceFactor: pairs with centres within 2 R x 1.1
CRASH_BRAKE_LOOKAHEAD_S = 0.1  # BotCollisionDetector botBrakeLookahead: each speed less accMax x 0.1 s ...
CRASH_ACC_MAX = 3.0  # ... accMax of the bot parameters (botParamsDatabase.json "Simulation" / "Unknown": 3 m/s^2; ESTIMATE)
PUSH_AR_MARGIN = 0.01  # PushingDetector botExtraMargin: opponents with centres within 2 R + 10 mm touch
PUSH_AR_DIST = 0.2  # PushingDetector maxAllowedPushDistance: the pushed robot moved more than 0.2 m ...
PUSH_AR_ANGLE = 0.7  # ... within 0.7 rad of the pusher-to-opponent direction (maxPushAngle) ...
PUSH_AR_COOLDOWN_S = 2.0  # ... or into its own defense area (+ R); the same pair not again within 2 s
# ER-Force's autoref (robotics-erlangen/autoref 308beea, rules/*.lua; definitions re-implemented, no code taken) on the
# tracked-world settings of real matches
EF_MAX_ROBOT_R = 0.09  # base/constants maxRobotRadius: a collision within 2 x 0.09 m (+ EF_TRUE_EXTRA)
# rules/collision on the TRUE world state (the referee judges the simulator's truth): ER-Force's own setting for it
# (Collision:init with a world injection): "colliding robots are closer together than physically possible" only in the
# tracked state, so on the truth the distance is 2 x 0.09 + 0.02 m and no speed is reduced (assumedBreakSpeedDiff 0;
# the tracked-world setting, 0.18 m and 0.3 m/s, missed a robot driven at full speed into a standing one: inelastic
# contact stops it before the centres come within 0.18 m; soccer_ssl-10a)
EF_TRUE_EXTRA = 0.02
EF_BRAKE = 0.0
EF_CRASH_IGNORE_S = 3.0  # rules/collision: a robot in a crash is ignored for 3 s
# the game controller's majority (ssl-game-controller 45e4b3d: engine/config.go, engine/process_proposals.go,
# statemachine/change_proposedgameevent.go)
GC_PROPOSAL_TIMEOUT_S = 1.0  # AutoRefProposalTimeout: a group takes proposals for 1 s
GC_SIMILAR_LOC = 0.5  # similarLocationTolerance
GC_AUTOREFS = 2  # TIGERs and ER-Force: a majority needs both
RULE_OPTIONS = {"crash": ("platform", "autoref", "gc"), "pushing": ("platform", "autoref", "off", "gc"),
                "ball_holding": ("on", "off"), "defenders": ("presence", "touch")}
RULE_DEFAULTS = {"crash": "gc", "pushing": "gc", "ball_holding": "on", "defenders": "presence"}   # soccer_ssl-10a: crash and
# pushing as real matches judge them (the game controller's majority of the two auto-referees; RoboCup 2025 Division A:
# 0 pushing and 0 drawn-crash calls in 17 matches); with the platform's own definitions (S1) TIGERs Sumatra against
# itself drew 12.7 crash calls per team and 10 min of play, with gc 4.2 (TIGERs in 2025: 1.7, the other teams 8.3).
# soccer_ssl-18: pushing is again not called by default (gc: the TIGERs AutoReferee ships its PushingDetector switched
# off, ER-Force's autoref has no pushing rule, and the game controller needs both; human referees called 0-2 pushes per
# RoboCup 2022-2025); contact is judged by the crash rule. soccer_ssl-17 called it with the PushingDetector (autoref):
# 11.5 calls a match on the practice player. pushing=autoref stays a match option (RCB_SSL_REFEREE_RULES).

RUNNING_STATES = ("RUNNING", "KICKOFF", "FREE_KICK", "PENALTY")  # §4.4.1: the clock runs
STOPPING = True


def configure(d: dict):
    """The rules of one division (sim/division.py): its timings, the aimless kick, who places the ball."""
    g = globals()
    g["FREE_KICK_TIMEOUT_S"] = float(d["free_kick_timeout_s"])
    g["NO_PROGRESS_S"] = float(d["no_progress_s"])
    g["KEEPER_HELD_S"] = float(d["keeper_held_s"])
    g["AIMLESS_KICK"] = bool(d["aimless_kick"])
    g["ROBOT_PLACEMENT"] = d["placement"] == "robots"


def _seg_dist(px, py, ax, ay, bx, by) -> float:
    """distance from (px, py) to the segment a-b (the placement 'stadium', §8.4.3.4)."""
    dx, dy = bx - ax, by - ay
    n2 = dx * dx + dy * dy
    u = 0.0 if n2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / n2))
    return math.hypot(px - ax - u * dx, py - ay - u * dy)


def parse_rules(spec) -> dict:
    """the referee options: a dict or a string "crash=autoref,pushing=off" (empty: the defaults). crash: platform (S1:
    at the physical contact, velocities just before it), autoref (TIGERs AutoReferee BotCollisionDetector alone) or gc
    (as real matches decide it: the TIGERs and the ER-Force auto-referee each propose, the game controller accepts a
    call only when both propose a similar one within 1 s, 1 s after the first proposal); pushing: platform (S1's
    measurable definition), autoref (TIGERs AutoReferee PushingDetector, off by default in the AutoReferee; this
    referee's default in soccer_ssl-17 only), off (not judged: the human referee's call, appendix "Game Events") or
    gc (the default: the game controller's majority; ER-Force's autoref has no pushing rule, so no push is ever
    called, as off). Dribbling is the straight distance from where it began under every option (soccer_ssl-19, as
    the TIGERs DribblingDetector); ball_holding: on (S1's measurable definition) or
    off (not judged: the human referee's call; no auto-referee has a detector); defenders: presence (the default since
    soccer_ssl-19: a field robot that stays in its own defense area is called, _multiple_defenders, besides the touch
    rule) or touch (the auto-referees' touch rule alone, as up to soccer_ssl-18)."""
    out = dict(RULE_DEFAULTS)
    if isinstance(spec, str):
        spec = dict(kv.split("=", 1) for kv in spec.replace(" ", "").split(",") if kv)
    for k, v in (spec or {}).items():
        if k not in RULE_OPTIONS or v not in RULE_OPTIONS[k]:
            raise ValueError(f"referee option {k}={v}: one of {RULE_OPTIONS}")
        out[k] = v
    return out


def touching(rx, ry, bx, by, bz, vx, vy) -> bool:
    """the official auto-referee's touch test (TIGERs BotLastTouchedBallCalculator.currentlyTouchingBots): the robot's
    centre within R + ball radius + 10 mm of a short segment along the ball's velocity (ahead min(0.1 m, 50 ms of
    travel), behind min(0.01 m, 50 ms)); a ball higher than a robot touches none. bz: the ball's centre height."""
    if bz - F.BALL_R > MAX_ROBOT_HEIGHT:
        return False
    s = math.hypot(vx, vy)
    if s > 1e-9:
        ux, uy = vx / s, vy / s
        fw, bw = min(TOUCH_FWD_MAX, s * TOUCH_VEL_S), min(TOUCH_BWD_MAX, s * TOUCH_VEL_S)
        d = _seg_dist(rx, ry, bx + ux * fw, by + uy * fw, bx - ux * bw, by - uy * bw)
    else:
        d = math.hypot(rx - bx, ry - by)
    return d < F.ROBOT_R + F.BALL_R + TOUCH_MARGIN


def ev_robot(g):
    """the first proposal's robot of a proposal group (for the record of a rejected proposal)."""
    return g["props"][0][2].get("a")


def _scale_to(vx, vy, length):
    """Sumatra Vector2.scaleToNew: the vector with the given length (a negative length flips it)."""
    n = math.hypot(vx, vy)
    return (0.0, 0.0) if n == 0.0 else (vx / n * length, vy / n * length)


def _rid(team, number):
    return (team, int(number))


class Referee:
    def __init__(
        self,
        n_per_team: int = 5,
        first_kickoff: str = "blue",
        seed: int = 0,
        half_s: float = HALF_S,
        max_robots: int | None = None,
        rng=None,
        shootout_kicker: int = 1,
        placement_rng=None,
        rules=None,
    ):
        self.n = n_per_team
        self.rules = parse_rules(rules)  # the referee options (parse_rules; the defaults: RULE_DEFAULTS)
        self.max_robots = max_robots if max_robots is not None else n_per_team  # A: 11 (§3.1); B: 5 (S9)
        # §5.2: the team drawn by chance to place the ball before a force start (its own stream: the coin toss of the
        # shoot-out keeps its draws)
        self.placement_rng = placement_rng if placement_rng is not None else np.random.default_rng(seed + 7)
        self.placement_failures = {t: 0 for t in TEAMS}  # §5.2: -1 per success, never below 0; 5 = no more placing
        self.placement_team = None  # the team placing now (state BALL_PLACEMENT)
        self.placement_failed: list = []  # the teams that failed in the current stop
        self.placement_deadline = 0.0
        self.placement_t0 = 0.0
        self.placement_counted = False  # §8.4.3.4: one interference foul per placement counts
        self.interference: dict = {}  # rid -> t when it entered the forbidden stadium
        self.interference_team_t0 = None  # soccer_ssl-11: since when any robot of the other team has been inside
        self.interference_punished: set = set()
        self.robot_placed = False  # the ball rests where the robots put it (or where it lay: no placement needed)
        self.placed_at = None  # soccer_ssl-13: where the robots left it (the check before the restart)
        self.replacements = 0  # soccer_ssl-13: placements again in this stop because the ball moved off its spot
        self.quick_continue = False  # GC: the placing team's own free kick continues at once after the placement
        self.ball_left = False  # the stop came from the ball leaving the field (Division A: PLACEMENT_FAILED rule)
        self.first_kickoff = first_kickoff
        self.half_s = half_s
        self.rng = rng if rng is not None else np.random.default_rng(seed)
        self.shootout_kicker = {t: shootout_kicker for t in TEAMS}
        self.stage, self.half = "FIRST_HALF", 1
        self.state, self.for_team = "PREPARE_KICKOFF", first_kickoff
        self.state_t0 = 0.0
        self.next_cmd = None  # (command, team) after a STOP: FREE_KICK / KICKOFF / PENALTY / FORCE_START
        self.placement = (0.0, 0.0)
        self.placed = True
        self.ready_since = None
        self.t = 0.0
        self.play_time = 0.0
        self.score = {t: 0 for t in TEAMS}
        self.fouls = {t: 0 for t in TEAMS}
        self.yellow = {t: [] for t in TEAMS}  # playing-time expiry of each active yellow card
        self.red = {t: 0 for t in TEAMS}
        self.cards_given = {t: {"yellow": 0, "red": 0} for t in TEAMS}
        self.remove_deadline = {t: None for t in TEAMS}
        self.card_t = {t: [] for t in TEAMS}  # the game time of each card (its robot may stay CARD_REMOVE_S)
        self.card_offender = {t: None for t in TEAMS}
        self.auto_return = True  # _auto_returns on (a match, a practice world); tests whose scenes take robots out of
        # play (tests/_util.py sideline) switch it off
        self.return_since = {t: None for t in TEAMS}  # _auto_returns: since when the team has had too few robots
        self.return_last = -1e9  # _auto_returns: the game time of the last return
        self.on_field: dict = {}
        self.events: list = []
        self.winner = None
        self.draws = False  # the fixture allows a draw (plugin: MatchConfig.draws): a level full time ends it
        # touches and the ball
        self.prev_touch: set = set()
        self.last_touch = None  # (rid, t, ball xy)
        self.team_touch_t = {t: -1e9 for t in TEAMS}
        self.max_z_since = {t: 0.0 for t in TEAMS}
        self.prev_speed = 0.0
        self.crossed_half_since_touch = False
        self.dribble = {}  # rid -> start ball xy
        # soccer_ssl-18, placement on the cameras' ball (_placement_seen): camera_ball is set by a world with SSL-Vision
        self.camera_ball = False
        self.ball_frames = None  # this control step's newly delivered frames: [(t_capture, [(x, y) per ball detection])]
        self.place_seen = None  # [t_first, t_last]: the current unbroken run of sightings at the placement position
        self.place_frame_t = None  # t_capture of the newest delivered frame during the placement
        self.kicker = None
        self.kicker_watch = False  # double touch watch (§8.2)
        self.restart_pos = None
        self.restart_t0 = 0.0
        self.nonstop_last = {}  # (type, key) -> t of the last trigger
        self.nonstop_active = set()
        self.nonstop_t = {t: [] for t in TEAMS}
        self.stop_speed_done = set()  # BotStopSpeedDetector: the robots called in this stop phase
        self.stop_fast = {}  # rid -> [t it got faster than 1.5 m/s, its top speed since]
        self.stop_speed_last = -1e9  # the last stop speed call (one per 2 s)
        self.stop_entry_t = 0.0  # when the state last became STOP (the detectors' 2 s grace runs from there)
        self.dtc_last = {}  # DefenderToKickPointDistanceDetector: rid -> t it was last seen too close (called)
        self.dtc_t_last = -1e9  # its last call
        self.place_ema = None  # BallPlacementSucceededDetector: the ball's filtered position
        self.crash_cool = {}  # BotCollisionDetector (crash=autoref, gc): rid -> t of its last crash
        self.ef_crash = {}  # ER-Force rules/collision (crash=gc): rid -> t of its last crash
        self.gc_groups = []  # the game controller's proposal groups (crash=gc)
        self.push_first = {}  # PushingDetector (pushing=autoref): (pusher, opponent) -> their positions at first contact
        self.push_recent = {}  # (pusher, opponent) -> t of its call
        self.da_grace_t0 = {t: 0.0 for t in TEAMS}
        self.progress_ref = None
        self.np_streak = None  # S21: (team, half, count) of consecutive no-progress stops with that team on the ball
        self.keeper_hold = {t: None for t in TEAMS}
        self.crash_last = {}  # pair -> last t in contact
        self.push = {}  # (a, b) -> dict(t0, last, pa0, pb0)
        self.push_last = {}  # pusher -> t of its last pushing foul
        self.holding = {t: None for t in TEAMS}
        self.penalty = None
        self.pen_def_viols = 0  # the defending team's position violations on the current penalty kick and its retakes
        self.shootout = None
        self.enforced_prepare = False
        self.ball = np.array([0.0, 0.0, F.BALL_R, 0.0, 0.0, 0.0])
        self.robots: dict = {}
        self._touching: set = set()
        self.da_fouls_in_stop = {t: 0 for t in TEAMS}
        self.da_last = {}
        self.def_in = {}  # soccer_ssl-19 _multiple_defenders: rid -> [s it has stayed in its own area, called this stay]
        self.def_warned = {t: False for t in TEAMS}  # the team has had its warning
        self.ctrl_dt = 0.01
        self.actions: list = []

    # ------------------------------------------------------------------------------------------------ helpers
    def sign(self, team):
        return attack_sign(team, min(self.half, 2))

    def own_da(self, team):
        return F.defense_area(-self.sign(team))

    def opp_da(self, team):
        return F.defense_area(self.sign(team))

    def allowed(self, team):
        """§5.5.1-5.5.2: robots allowed on the field (S9: at most n_per_team), never below 0: with more active cards
        than robots the team plays on with none (the rulebook's forced forfeit, §3.1 / "Forced Forfeit", is for a team
        that cannot provide a robot satisfying the rules and needs the technical and organizing committees, so it is
        not applied automatically; ssl-rules 2ff4be0c chapters/robots.adoc, refereecommands.adoc)."""
        return max(0, self.max_robots - len(self.yellow[team]) - self.red[team])

    def in_goal_sub_area(self, rid) -> bool:
        """§9.1.1 (Division A): the robot is in its team's goal substitution area (it does not count, §3.1)."""
        r = self.robots.get(rid)
        return r is not None and F.in_goal_substitution_area(r[0], r[1], -self.sign(rid[0]))

    def team_absent(self, team) -> bool:
        """The team has no robots in the world at all (none in the robot table, on or off the field): a practice world
        of opponent none builds one team only (sim/world.py World(teams=...)). Never true in a match."""
        return bool(self.robots) and not any(rid[0] == team for rid in self.robots)

    def count_on_field(self, team):
        """§3.1: the team's robots on the field; robots in the goal substitution area (Division A) do not count."""
        return sum(
            1 for rid, on in self.on_field.items() if rid[0] == team and on and not self.in_goal_sub_area(rid)
        )

    def event(self, kind, team=None, robot=None, **kw):
        e = dict(t=round(self.t, 4), stage=self.stage, half=self.half, play_time=round(self.play_time, 3), type=kind)
        if team is not None:
            e["team"] = team
        if robot is not None:
            e["robot"] = f"{robot[0]}{robot[1]}"
        e.update(kw)
        self.events.append(e)
        return e

    def set_state(self, state, team=None):
        if state == "STOP" and self.state != "STOP":  # the auto-referee's stop detectors start again (GameEventEngine)
            self.stop_entry_t = self.t
            self.stop_speed_done, self.stop_fast, self.stop_speed_last = set(), {}, -1e9
        if state in ("FREE_KICK", "KICKOFF", "PENALTY") or (state == "RUNNING" and self.state == "STOP"):
            self.gc_groups = []  # GC change_command.go: a running command (normal / force start, a free kick) resets them
        if state in ("STOP", "FREE_KICK") and self.state not in ("STOP", "FREE_KICK", "KICKOFF"):
            # AttackerToDefenseAreaDistanceDetector (active in stop, free kicks and kick-off) is reset when it becomes
            # active: its 2 s grace and its per-robot calls start again (soccer_ssl-10: also after a ball placement)
            self.da_grace_t0 = {t: self.t for t in TEAMS}
            self.da_last = {}
        self.state, self.for_team, self.state_t0 = state, team, self.t
        self.ready_since = None
        self.enforced_prepare = False

    def stop(self, next_cmd, placement=None, keep_streak=False):
        """§5.1.1: stop the game; the ball is placed for the next command (S3)."""
        if not keep_streak:
            self.np_streak = None  # S21: any other stoppage ends a run of no-progress stops
        self.next_cmd = next_cmd
        if placement is not None:
            self.placement = tuple(float(v) for v in placement)
        self.placed = False
        self.robot_placed = False
        self.placed_at = None
        self.replacements = 0
        self.quick_continue = False
        self.placement_team = None
        self.placement_failed = []
        self.ball_left = False
        self.random_placing_team = None
        self.da_grace_t0 = {t: self.t for t in TEAMS}
        self.da_fouls_in_stop = {t: 0 for t in TEAMS}
        self.set_state("STOP")
        self.dribble.clear()
        self.kicker_watch = False
        self.progress_ref = None
        self.keeper_hold = {t: None for t in TEAMS}
        self.holding = {t: None for t in TEAMS}
        self.boundary_watch = False

    # ------------------------------------------------------------------------------------------------ fouls / cards
    def foul(self, kind, team, robot=None, counts=True, **kw):
        """§8.4: every foul increments the team's counter; every third one is a yellow card."""
        e = self.event(kind, team, robot, foul=counts, **kw)
        if counts:
            self.fouls[team] += 1
            if self.fouls[team] % FOULS_PER_YELLOW == 0:
                self.card(team, "yellow", reason="MULTIPLE_FOULS", offender=robot)
        return e

    def card(self, team, color, reason, offender=None):
        """§5.5.1: two active yellow cards + another -> red; each card takes one robot off for its duration."""
        if color == "yellow" and len(self.yellow[team]) >= 2:
            color = "red"
            self.event("MULTIPLE_CARDS", team)
        if color == "yellow":
            self.yellow[team].append(self.play_time + YELLOW_S)
        else:
            self.red[team] += 1
        self.cards_given[team][color] += 1
        self.event(f"{color.upper()}_CARD", team, offender, reason=reason, allowed=self.allowed(team))
        self.card_offender[team] = offender
        self.card_t[team].append(self.t)

    def nonstop(self, kind, team, robot, key=None, **kw):
        """§8.4.2: a non-stopping foul. The same foul by the same robot (crash: the same pair) is not raised again
        within NONSTOP_COOLDOWN_S of the last call, whether or not the contact was broken in between: the auto-referees
        the game controller takes these events from do the same (TIGERs AutoReferee, commit c6254631,
        engine/detector/BotInDefenseAreaDetector.java coolDownTime = 2.0 s "before registering a ball touch with the same
        bot again"; BotCollisionDetector.java crashCoolDownTimeS = 2.0 s; the game controller itself counts every event
        it accepts, ssl-game-controller statemachine/change_gameevent.go). Before 2026-10-11 the cool-down only held
        while the contact lasted, so a robot jiggling the ball at the defense area's edge was called 13 times in 0.6 s
        (four cards)."""
        k = (kind, key if key is not None else robot)
        self.nonstop_active.add(k)
        last = self.nonstop_last.get(k)
        if last is not None and self.t - last < NONSTOP_COOLDOWN_S:
            return None
        self.nonstop_last[k] = self.t
        self.nonstop_t[team].append(self.t)
        return self.foul(kind, team, robot, **kw)

    def stopping_foul(self, kind, team, robot, ball_xy, counts=True, **kw):
        """§8.4.1: stop, then a free kick for the other team where the ball was when the foul began. A foul while the
        game is already stopped changes the next command and the placement position only: no new stop, no restart of
        the stop's timers (the game controller does the same: ssl-game-controller 45e4b3d statemachine/
        change_gameevent.go sets NextCommand and PlacementPos for every game event and resets an action timer only for
        DEFENDER_TOO_CLOSE_TO_KICK_POINT). Before 2026-10-11 a robot stuck in the zone around the opponent defense area
        restarted the stop every 2 s and the game never resumed."""
        self.foul(kind, team, robot, counts=counts, **kw)
        nxt = self.next_cmd if self.state in ("STOP", "PREPARE_KICKOFF", "PREPARE_PENALTY") else None
        if nxt is not None and nxt[0] in ("KICKOFF", "PENALTY"):
            return  # a kick-off or penalty that is already due stays
        if self.state in ("PREPARE_KICKOFF", "PREPARE_PENALTY"):
            return
        pos = F.valid_free_kick_pos(*ball_xy)
        if self.state == "STOP":
            self.next_cmd = ("FREE_KICK", other(team))
            self.placement = tuple(float(v) for v in pos)
            if self.placed and math.hypot(self.ball[0] - pos[0], self.ball[1] - pos[1]) > PLACEMENT_TOL:
                if ROBOT_PLACEMENT:  # §5.2: the ball is placed again for the new command (by the robots)
                    self.placed, self.robot_placed, self.quick_continue = False, False, False
                    self.placement_failed = []
                    self.state_t0 = self.t - PLACE_DELAY_S
                else:
                    self._place_ball(*pos)
            return
        self.stop(("FREE_KICK", other(team)), pos)

    # ------------------------------------------------------------------------------------------------ main step
    def update(self, snap: dict) -> list:
        """One control step. snap: t, robots {rid: (x, y, yaw, vx, vy, w)}, on_field {rid: bool}, sub_t (n,),
        ball (n, 6) = x, y, z, vx, vy, vz per physics sub-step, touches [set of rid per sub-step], kicks [(t, rid)],
        crashes [dict(t, a, b, pa, pb, va, vb)], pairs [set of robot pairs in contact per sub-step]; with SSL-Vision
        during a ball placement also ball_frames [(t_capture, [(x, y) per ball detection])], the frames delivered to
        the players at this step (soccer_ssl-18, _placement_seen).
        Returns the actions for the world: ("place_ball", x, y), ("move_robot", rid, pose), ("remove_robot", rid),
        ("return_robot", rid, pose)."""
        self.actions: list = []
        if self.stage == "POST_GAME":
            return self.actions
        self.robots = snap["robots"]
        self.on_field = dict(snap["on_field"])
        self.ball_frames = snap.get("ball_frames")
        self._nonstop_prev_active, self.nonstop_active = getattr(self, "nonstop_active", set()), set()
        sub_t, ball = snap["sub_t"], snap["ball"]
        touches = [set(s) for s in snap["touches"]]
        for tk, rid in snap.get("kicks", []):  # a kick touches the ball at its sub-step
            k = int(np.searchsorted(sub_t, tk - 1e-9, side="left")) if len(sub_t) else 0
            touches[min(max(k, 0), len(touches) - 1)].add(rid)
        dt = float(snap.get("dt", 0.01))
        self.ctrl_dt = dt
        if self.rules["crash"] == "platform":  # (crash=autoref: _crash_autoref once per control step)
            for c in snap.get("crashes", []):
                self.t = float(c["t"])
                self._crash(c)
        for k in range(len(sub_t)):
            self.t = float(sub_t[k])
            if self._substep(ball[k], touches[k], snap["pairs"][k] if snap.get("pairs") else set()):
                break
        self.t = float(snap["t"])
        bx, by, bz = (float(v) for v in ball[-1][:3])
        self.ball = np.array(ball[-1], float)
        if self.state in RUNNING_STATES:
            self.play_time += dt
        self._expire_cards()
        self._control_step(bx, by, bz)
        return self.actions

    # ---------------------------------------------------------------------------------- per physics sub-step
    def _substep(self, b, touch: set, pairs: set) -> bool:
        """touches, ball speed, line crossings. Returns True when the game stopped (later sub-steps are ignored)."""
        x, y, z = float(b[0]), float(b[1]), float(b[2])
        speed = float(math.sqrt(b[3] ** 2 + b[4] ** 2 + b[5] ** 2))
        for t in TEAMS:
            self.max_z_since[t] = max(self.max_z_since[t], z)
        in_play = self.state in RUNNING_STATES
        # touches
        self._touching = set(touch)
        for rid in sorted(touch):
            if not self.on_field.get(rid, True):
                continue
            new = rid not in self.prev_touch
            if self._touch(rid, x, y, z, new):
                self.prev_touch = touch
                return True
        self.prev_touch = touch
        # ball speed (§8.4.2.2): the robot that touched the ball within the last 50 ms accelerated it; above 6.5 m/s
        # + 10 mm/s (TIGERs BallSpeedingDetector: kickSpeed > maxBallSpeed + 0.01, below its 12 m/s false-positive
        # cap, which our kicker's 8.5 m/s never reaches)
        if (
            in_play
            and speed > BALL_SPEED_MAX + BALL_SPEED_TOL >= self.prev_speed
            and self.last_touch is not None
            and self.t - self.last_touch[1] <= 0.05
        ):
            rid = self.last_touch[0]
            self.nonstop("BOT_KICKED_BALL_TOO_FAST", rid[0], rid, speed=round(speed, 3))
            if self.penalty is not None:
                self._penalty_violation(rid[0], "BOT_KICKED_BALL_TOO_FAST")
        self.prev_speed = speed
        # the ball crossing the halfway line after the last touch (aimless kick, §6.2.3)
        if self.last_touch is not None and not self.crossed_half_since_touch:
            s = self.sign(self.last_touch[0][0])
            if self.last_touch[2][0] * s < 0 <= x * s:
                self.crossed_half_since_touch = True
        # §8.4.1.8: a dribbling spell lasts while the robot touches the ball as the TIGERs AutoReferee sees it
        # (DribblingDetector: the robot in BotLastTouchedBallCalculator's touching set, see touching(); before
        # soccer_ssl-10: until a 3 cm gap, S1)
        for rid in list(self.dribble):
            r = self.robots.get(rid)
            if r is None or (rid not in touch and not touching(r[0], r[1], x, y, z, float(b[3]), float(b[4]))):
                del self.dribble[rid]
        # pushing (S1 measurable, §8.4.1.2; pushing=autoref: _push_autoref per control step; off: not judged)
        if self.rules["pushing"] == "platform" and (pairs or self.push):
            if self._pushing(pairs, touch, x, y):
                return True
        # goal / out
        if in_play and (F.outside_field(x, y)):
            return self._ball_left(x, y, z)
        return False

    def _touch(self, rid, x, y, z, new) -> bool:
        team = rid[0]
        self.team_touch_t[team] = self.t
        if self.np_streak is not None and self.np_streak[0] != team:
            self.np_streak = None  # S21: the other team got to the ball
        self.max_z_since[team] = z
        self.last_touch = (rid, self.t, (x, y))  # the latest contact: where the ball was kicked from
        self.crossed_half_since_touch = False
        if rid not in self.dribble:
            self.dribble[rid] = (x, y)
        st = self.state
        r = self.robots[rid]
        if self.penalty is not None and st == "PENALTY":
            return self._penalty_touch(rid, x, y)
        if st in ("KICKOFF", "FREE_KICK"):
            if team == self.for_team and self.kicker is None:
                self.kicker = rid
            return False
        if st == "RUNNING":
            # double touch (§8.2): the kicker touches the ball again after it moved 0.05 m, before anyone else
            if self.kicker_watch:
                if rid != self.kicker:
                    self.kicker_watch = False
                elif (
                    self.restart_pos is not None
                    and math.hypot(x - self.restart_pos[0], y - self.restart_pos[1]) > IN_PLAY_MOVE
                ):
                    self._double_touch(rid)
                    return True
            # multiple defenders (§8.4.1.5): a field robot entirely inside its own defense area touches the ball (as both
            # auto-referees judge it: TIGERs BotInDefenseAreaDetector, ER-Force rules/multipledefender.lua; since
            # soccer_ssl-19 a robot whose centre is inside its own goal counts as inside too). soccer_ssl-19: not while
            # robots of both teams touch the ball or an opponent touches the defender (centres within 2 x 0.09 + 0.01
            # m): the TIGERs detector's exemptions ("two teams fighting for the ball", defenderIsPushed), which every
            # real call has, as the game controller takes DEFENDER_IN_DEFENSE_AREA only when both auto-referees propose
            # it (engine/config.go: BEHAVIOR_ACCEPT_MAJORITY); before, an attacker could win a penalty by pushing a
            # defender into its area
            if rid[1] != KEEPER and (F.robot_fully_inside(r[0], r[1], self.own_da(team))
                                     or F.in_own_goal(r[0], r[1], -self.sign(team))) \
                    and not (self._touching and {t for t, _ in self._touching} == set(TEAMS)) \
                    and not any(math.hypot(r[0] - q[0], r[1] - q[1]) <= DEF_PUSHED_D
                                for _, q in self._robots_on(other(team))):
                self.foul("DEFENDER_IN_DEFENSE_AREA", team, rid, counts=False)
                self.stop(("PENALTY", other(team)), F.penalty_mark(self.sign(other(team))))
                return True
            # attacker touched the ball in the opponent defense area (§8.4.2.1); not while robots of both teams touch
            # the ball (TIGERs AutoReferee BotInDefenseAreaDetector: "two teams fighting for the ball, most likely being
            # pushed by each other")
            if F.robot_touches_rect(r[0], r[1], self.opp_da(team)) and not (
                self._touching and {t for t, _ in self._touching} == set(TEAMS)
            ):
                self.nonstop("ATTACKER_TOUCHED_BALL_IN_DEFENSE_AREA", team, rid)
            # excessive dribbling (§8.4.1.8): the straight distance from the spell's start (_dribbled)
            sx, sy = self.dribble[rid]
            if self._dribbled(rid, x, y) > DRIBBLE_MAX:
                self.stopping_foul(
                    "BOT_DRIBBLED_BALL_TOO_FAR",
                    team,
                    rid,
                    (sx, sy),
                    start=[round(sx, 3), round(sy, 3)],
                    end=[round(x, 3), round(y, 3)],
                )
                return True
        return False

    def _dribbled(self, rid, x, y) -> float:
        """§8.4.1.8 ("measured linearly from the ball location where the dribbling started"): how far robot rid has
        dribbled the ball now at (x, y), the straight distance from where its spell began, as the TIGERs AutoReferee
        measures it (DribblingDetector.java:51 the ball position at the first contact, :80-83 dribbleDistance =
        startPos.distanceTo(ball), :60-61 a violation above maxDribblingLength 1000 mm). soccer_ssl-19 reverses
        soccer_ssl-17 (d): the ball's travel while an opponent touched the carrier no longer comes off the distance
        (the AutoReferee has no such exemption; a carrier with an opponent in contact behind it could dribble on
        without end)."""
        sx, sy = self.dribble[rid]
        return math.hypot(x - sx, y - sy)

    def _double_touch(self, rid):
        """§8.2: the kicker touched the ball again: stop, free kick for the other team where the kick was taken (TIGERs
        DoubleTouchDetector reports initialBallPos, the ball when the restart began; before soccer_ssl-10: where the
        second touch happened)."""
        self.event("ATTACKER_DOUBLE_TOUCHED_BALL", rid[0], rid, foul=False)
        px, py = self.restart_pos if self.restart_pos is not None else (float(self.ball[0]), float(self.ball[1]))
        self.stop(("FREE_KICK", other(rid[0])), F.valid_free_kick_pos(px, py))

    def _crash(self, c):
        """§8.4.2.3 at the moment two robots of different teams collide (velocities just before the contact)."""
        a, b = c["a"], c["b"]
        if a[0] == b[0]:
            return
        pa, pb = np.asarray(c["pa"][:2], float), np.asarray(c["pb"][:2], float)
        va, vb = np.asarray(c["va"][:2], float), np.asarray(c["vb"][:2], float)
        d = pb - pa
        n = float(np.linalg.norm(d))
        if n == 0.0:
            return
        proj = abs(float((va - vb) @ (d / n)))
        if proj <= CRASH_DV:
            return
        sa, sb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        detail = dict(crash_speed=round(proj, 3), speeds=[round(sa, 3), round(sb, 3)])
        if abs(sa - sb) < CRASH_DRAWN:
            self.nonstop("BOT_CRASH_DRAWN", a[0], a, key=(a, b), **detail)
            self.nonstop("BOT_CRASH_DRAWN", b[0], b, key=(b, a), **detail)
            offenders = [a, b]
        else:
            f = a if sa > sb else b
            self.nonstop(
                "BOT_CRASH_UNIQUE",
                f[0],
                f,
                key=(a, b),
                victim=f"{(b if f == a else a)[0]}{(b if f == a else a)[1]}",
                **detail,
            )
            offenders = [f]
        if self.penalty is not None and self.state == "PENALTY":
            for o in offenders:
                self._penalty_violation(o[0], "BOT_CRASH")

    def _crash_tigers(self):
        """§8.4.2.3 as the TIGERs AutoReferee judges it (BotCollisionDetector, Sumatra 496376d7), once per control step
        on the robots' states: a blue and a yellow robot with centres within 2 R x 1.1; each speed less accMax x 0.1 s
        (the brake look-ahead; a speed below it flips the vector, Vector2.scaleToNew); the crash speed is the
        difference of the two vectors projected onto the line between the centres; above 1.5 m/s the robot faster
        after the look-ahead fouls (BOT_CRASH_UNIQUE), or both when those speeds differ by less than 0.3 m/s
        (BOT_CRASH_DRAWN); a robot in a crash is not judged again for 2 s; one crash per step; active in every state
        of the game. Returns the detection (kind, violator, victim, location, detail) or None."""
        cool = lambda rid: self.t - self.crash_cool.get(rid, -1e9) < NONSTOP_COOLDOWN_S  # noqa: E731
        blues = sorted(rid for rid, _ in self._robots_on("blue"))
        yellows = sorted(rid for rid, _ in self._robots_on("yellow"))
        lim = 2 * F.ROBOT_R * CRASH_DIST_FACTOR
        brake = CRASH_ACC_MAX * CRASH_BRAKE_LOOKAHEAD_S
        for b in blues:
            if cool(b):
                continue
            for y in yellows:
                if cool(y):
                    continue
                rb, ry = self.robots[b], self.robots[y]
                dx, dy = ry[0] - rb[0], ry[1] - rb[1]
                d = math.hypot(dx, dy)
                if d > lim or d < 1e-9:
                    continue
                sb, sy = math.hypot(rb[3], rb[4]) - brake, math.hypot(ry[3], ry[4]) - brake
                vb, vy = _scale_to(rb[3], rb[4], sb), _scale_to(ry[3], ry[4], sy)
                crash = abs(((vb[0] - vy[0]) * dx + (vb[1] - vy[1]) * dy) / d)
                if crash <= CRASH_DV:
                    continue
                self.crash_cool[b] = self.crash_cool[y] = self.t
                diff = sb - sy
                loc = ((rb[0] + ry[0]) / 2, (rb[1] + ry[1]) / 2)
                detail = dict(crash_speed=round(crash, 3), speeds=[round(sb, 3), round(sy, 3)])
                if abs(diff) < CRASH_DRAWN:
                    return ("BOT_CRASH_DRAWN", b, y, loc, detail)
                f, v = (b, y) if diff > 0 else (y, b)
                return ("BOT_CRASH_UNIQUE", f, v, loc, detail)
        return None

    def _crash_erforce(self):
        """§8.4.2.3 as ER-Force's autoref judges it (robotics-erlangen/autoref 308beea, rules/collision; re-implemented
        from its definition), once per control step with its settings for the true world state (EF_TRUE_EXTRA, EF_BRAKE:
        the referee judges the simulator's truth): for each ordered pair (an offending robot of one team, a robot of
        the other; yellow offenders first), centres within 2 x 0.09 + 0.02 m, the relative velocity projected onto
        the line between them above 1.5 m/s, and the offender faster; unique when it is faster by more than 0.3 m/s,
        else both; a robot in a crash is not judged again for 3 s; one crash per step."""
        self.ef_crash = {rid: t0 for rid, t0 in self.ef_crash.items() if self.t - t0 <= EF_CRASH_IGNORE_S}
        lim = 2 * EF_MAX_ROBOT_R + EF_TRUE_EXTRA
        for off_t, def_t in (("yellow", "blue"), ("blue", "yellow")):
            for o in sorted(rid for rid, _ in self._robots_on(off_t)):
                for q in sorted(rid for rid, _ in self._robots_on(def_t)):
                    if o in self.ef_crash or q in self.ef_crash:
                        continue
                    ro, rq = self.robots[o], self.robots[q]
                    dx, dy = rq[0] - ro[0], rq[1] - ro[1]
                    d = math.hypot(dx, dy)
                    if d > lim or d < 1e-9:
                        continue
                    proj = abs(((ro[3] - rq[3]) * dx + (ro[4] - rq[4]) * dy) / d) - EF_BRAKE
                    so = max(0.0, math.hypot(ro[3], ro[4]) - EF_BRAKE)
                    sq = max(0.0, math.hypot(rq[3], rq[4]) - EF_BRAKE)
                    if not (proj > CRASH_DV and so > sq):
                        continue
                    self.ef_crash[o] = self.ef_crash[q] = self.t
                    loc = ((ro[0] + rq[0]) / 2, (ro[1] + rq[1]) / 2)
                    detail = dict(crash_speed=round(proj, 3), speeds=[round(so, 3), round(sq, 3)])
                    if so - sq > CRASH_DRAWN:
                        return ("BOT_CRASH_UNIQUE", o, q, loc, detail)
                    b, y = (o, q) if o[0] == "blue" else (q, o)
                    return ("BOT_CRASH_DRAWN", b, y, loc, detail)
        return None

    def _apply_crash(self, kind, a, v, judge, detail):
        """a crash call: BOT_CRASH_UNIQUE (a fouls, v the victim) or BOT_CRASH_DRAWN (a and v both foul); non-stopping
        (§8.4.2.3); during a penalty kick a rule violation (GC isRuleViolationDuringPenalty)."""
        if kind == "BOT_CRASH_DRAWN":
            for o in (a, v):
                self.nonstop_t[o[0]].append(self.t)
                self.foul(kind, o[0], o, judge=judge, **detail)
            offenders = [a, v]
        else:
            self.nonstop_t[a[0]].append(self.t)
            self.foul(kind, a[0], a, victim=f"{v[0]}{v[1]}", judge=judge, **detail)
            offenders = [a]
        if self.penalty is not None and self.state == "PENALTY":
            for o in offenders:
                self._penalty_violation(o[0], "BOT_CRASH")

    def _crash_autoref(self):
        """crash=autoref: the TIGERs AutoReferee alone decides (_crash_tigers)."""
        c = self._crash_tigers()
        if c is not None:
            self._apply_crash(c[0], c[1], c[2], "autoref", c[4])

    def _crash_gc(self):
        """crash=gc: both auto-referees propose, the game controller decides by majority (_propose)."""
        for origin, c in (("TIGERs", self._crash_tigers()), ("ER-Force", self._crash_erforce())):
            if c is not None:
                kind, a, v, loc, detail = c
                self._propose(origin, kind, dict(a=a, v=v, loc=loc, detail=detail))

    # -------------------------------------------------------------------------------- the game controller's majority
    @staticmethod
    def _similar(kind, e1, e2) -> bool:
        """ssl-game-controller statemachine/change_proposedgameevent.go gameEventsSimilar, for the events proposed
        here: a unique crash: the same violator (so the same team) and victim; a drawn crash: the same two robots
        (each autoref names them blue / yellow); both within 0.5 m of each other's location."""
        if kind == "BOT_CRASH_DRAWN":
            same = {e1["a"], e1["v"]} == {e2["a"], e2["v"]}
        else:
            same = e1["a"] == e2["a"] and e1["v"] == e2["v"]
        return same and math.hypot(e1["loc"][0] - e2["loc"][0], e1["loc"][1] - e2["loc"][1]) <= GC_SIMILAR_LOC

    def _propose(self, origin, kind, ev):
        """an auto-referee's proposal (GC handleGameEventBehavior: every auto-referee event is ACCEPT_MAJORITY by
        default, engine/config.go): it joins the group whose latest proposal is similar and less than 1 s older
        (findGroup), else opens a group."""
        for g in self.gc_groups:
            last = g["props"][-1]
            if g["kind"] == kind and self._similar(kind, ev, last[2]) and self.t - last[0] < GC_PROPOSAL_TIMEOUT_S:
                g["props"].append((self.t, origin, ev))
                return
        self.gc_groups.append(dict(kind=kind, t0=self.t, props=[(self.t, origin, ev)], accepted=False))

    def _proposals_step(self):
        """GC engine/process_proposals.go: a group closes 1 s after its first proposal; with two auto-referees the
        majority needs both (more than floor(2 / 2) distinct origins); an accepted group keeps absorbing similar
        proposals while they come less than 1 s apart, then it is dropped; so is a group without a majority."""
        keep = []
        for g in self.gc_groups:
            if not g["accepted"] and self.t - g["t0"] >= GC_PROPOSAL_TIMEOUT_S:
                if len({o for _, o, _ in g["props"]}) > GC_AUTOREFS // 2:
                    g["accepted"] = True
                    ev = g["props"][0][2]
                    if g["kind"] in ("BOT_CRASH_UNIQUE", "BOT_CRASH_DRAWN"):
                        self._apply_crash(g["kind"], ev["a"], ev["v"], "gc", ev["detail"])
                else:
                    self.event("PROPOSAL_REJECTED", None, ev_robot(g), proposed=g["kind"],
                               origins=sorted({o for _, o, _ in g["props"]}), foul=False)
                    continue
            if self.t - g["props"][-1][0] < GC_PROPOSAL_TIMEOUT_S or not g["accepted"]:
                keep.append(g)
        self.gc_groups = keep

    def _push_autoref(self, bx, by, bz):
        """pushing=autoref: §8.4.1.2 judged as the TIGERs AutoReferee's PushingDetector does (Sumatra 496376d7; the
        AutoReferee ships it switched off, EGameEventDetectorType PUSHING enabledByDefault false, so real matches
        leave pushing to the human referee), once per control step while the game runs: a robot and an opponent
        touch (centres within 2 R + 10 mm, or both touch the ball by the auto-referee's touch test); from their
        positions when the contact began, the opponent moved more than 0.2 m, within 0.7 rad of the direction from
        the robot to it, or from outside into its own defense area (+ R): the robot pushed it (stopping foul); the
        same pair not again within 2 s. (The detector also calls a contact whose opponent merely stands in its
        defense area, without travel; the rulebook's push needs travel, so that case is not called here,
        soccer_ssl-17.) (The detector also pairs two robots of one team that both touch the ball; only opponents
        are paired here: the rule is about an opponent robot.)"""
        self.push_recent = {k: t0 for k, t0 in self.push_recent.items() if self.t - t0 <= PUSH_AR_COOLDOWN_S}
        on = dict(self._robots_on())
        ids = sorted(on)
        lim = 2 * F.ROBOT_R + PUSH_AR_MARGIN
        latest = set()
        for a in ids:
            for c in ids:
                if a[0] != c[0] and math.hypot(on[a][0] - on[c][0], on[a][1] - on[c][1]) < lim:
                    latest.add((a, c))
        vx, vy = float(self.ball[3]), float(self.ball[4])
        tb = [rid for rid in ids if touching(on[rid][0], on[rid][1], bx, by, bz, vx, vy)]
        latest |= {(a, c) for a in tb for c in tb if a[0] != c[0]}
        latest -= set(self.push_recent)
        self.push_first = {k: v for k, v in self.push_first.items() if k in latest}
        for a, c in latest:
            self.push_first.setdefault((a, c), ((on[a][0], on[a][1]), (on[c][0], on[c][1])))
        for a, c in sorted(latest):
            (ax0, ay0), (cx0, cy0) = self.push_first[(a, c)]
            ex, ey = on[c][0], on[c][1]
            px, py = ex - cx0, ey - cy0
            mx, my = cx0 - ax0, cy0 - ay0
            dist = math.hypot(px, py)
            if dist > 0 and math.hypot(mx, my) > 0:
                ang = abs(math.atan2(px * my - py * mx, px * mx + py * my))
                if ang > PUSH_AR_ANGLE:
                    continue
            # into its own defense area: the PushingDetector calls a contact whose victim ends inside its defense area
            # (+ R) whatever it travelled, so merely touching a defender that stands there was a push (13 of 29 calls
            # in the two golden matches, all of 0 m); the rulebook's push needs both robots to travel (§8.4.1.2), so
            # here the victim must have been pushed in from outside (soccer_ssl-17)
            da = self.own_da(c[0])
            into_da = F.dist_to_rect(ex, ey, da) < F.ROBOT_R <= F.dist_to_rect(cx0, cy0, da)
            if dist > PUSH_AR_DIST or into_da:
                del self.push_first[(a, c)]
                self.push_recent[(a, c)] = self.t
                self.stopping_foul("BOT_PUSHED_BOT", a[0], a, (bx, by), victim=f"{c[0]}{c[1]}",
                                   distance=round(dist, 3), judge="autoref")
                return

    def _pushing(self, pairs, touch, bx, by) -> bool:
        """S1: rid a pushes rid b when, during one contact episode (directly or through the ball, gaps <= 0.1 s), both
        travel more than 0.3 m in the direction from a to b (§8.4.1.2: "both robots travel towards the opponent")."""
        live = set()
        for a, b in pairs:
            if a[0] != b[0]:
                live.add(tuple(sorted((a, b))))
        tl = sorted(touch)
        for i in range(len(tl)):
            for j in range(i + 1, len(tl)):
                if tl[i][0] != tl[j][0]:
                    live.add(tuple(sorted((tl[i], tl[j]))))
        for key in live:
            a, b = key
            if key not in self.push:
                ra, rb = self.robots[a], self.robots[b]
                self.push[key] = dict(t0=self.t, last=self.t, pa0=(ra[0], ra[1]), pb0=(rb[0], rb[1]))
            else:
                self.push[key]["last"] = self.t
        for key in list(self.push):
            p = self.push[key]
            if self.t - p["last"] > PUSH_GAP_S:
                del self.push[key]
                continue
            a, b = key
            ra, rb = self.robots[a], self.robots[b]
            u = np.array(p["pb0"]) - np.array(p["pa0"])
            n = float(np.linalg.norm(u))
            if n == 0.0:
                continue
            u /= n
            da = float((np.array(ra[:2]) - p["pa0"]) @ u)
            db = float((np.array(rb[:2]) - p["pb0"]) @ u)
            pusher = None
            if da > PUSH_DIST and db > PUSH_DIST:
                pusher, victim = a, b
            elif -da > PUSH_DIST and -db > PUSH_DIST:
                pusher, victim = b, a
            if pusher is not None and self.t - self.push_last.get(pusher, -1e9) < GRACE_S:
                pusher = None  # S1: the same robot is not called again within 2 s
            if pusher is not None:
                del self.push[key]
                self.push_last[pusher] = self.t
                if self.penalty is not None:
                    self._penalty_violation(pusher[0], "BOT_PUSHED_BOT")
                    return self.penalty is None
                self.stopping_foul("BOT_PUSHED_BOT", pusher[0], pusher, (bx, by), victim=f"{victim[0]}{victim[1]}")
                return self.state == "STOP"
        return False

    def _ball_left(self, x, y, z) -> bool:
        """§7 goals, §6 the ball leaving the field (fully crossing a field line)."""
        if self.penalty is not None:
            return self._penalty_ball_left(x, y, z)
        g = F.in_goal(x, y, z)
        lt = self.last_touch
        if g != 0:
            scorer = TEAMS[0] if self.sign(TEAMS[0]) == g else TEAMS[1]
            why = self._goal_invalid(scorer)
            if why is None:
                self.score[scorer] += 1
                self.event(
                    "GOAL",
                    scorer,
                    lt[0] if lt else None,
                    score=dict(self.score),
                    kicked_by=f"{lt[0][0]}{lt[0][1]}" if lt else None,
                )
                if max(self.score.values()) >= EARLY_END_GOALS and abs(self.score["blue"] - self.score["yellow"]) > 1:
                    self._end_match("EARLY_TERMINATION")  # §4.4.3
                    return True
                self.stop(("KICKOFF", other(scorer)), (0.0, 0.0))
                return True
            self.event("INVALID_GOAL", scorer, lt[0] if lt else None, reason=why)
            # §7: an invalid goal continues as if the ball crossed the goal line outside the goal
        if abs(x) > F.OUT_X:
            return self._goal_line(x, y)
        self.event(
            "BALL_LEFT_FIELD_TOUCH_LINE",
            lt[0][0] if lt else None,
            lt[0] if lt else None,
            location=[round(x, 3), round(y, 3)],
        )
        self._after_out(F.throw_in_pos(x, y))  # §6.1.1
        return True

    def _goal_invalid(self, scorer):
        if self.count_on_field(scorer) > self.allowed(scorer):
            return "TOO_MANY_ROBOTS"
        # the ball's height = its lowest point above the carpet (centre z - radius), as the real auto-referee measures
        # it: TIGERs AutoReferee (commit c6254631) GoalDetector.java keeps the maximum of TrackedBall.getHeight() =
        # pos.z since the team's last touch, and BallState.java treats pos.z = 0 as a ball on the ground (isChipped():
        # "pos.z() > 0"); the game controller rejects the goal when that maximum exceeds 0.15 m
        # (ssl-game-controller 45e4b3d, statemachine/change_gameevent.go: "MaxBallHeight > 0.15")
        if self.max_z_since[scorer] - F.BALL_R > GOAL_HEIGHT_MAX:
            return "BALL_TOO_HIGH"
        if any(self.t - t0 <= NONSTOP_GOAL_WINDOW for t0 in self.nonstop_t[scorer]):
            return "NON_STOPPING_FOUL"
        return None

    def _goal_line(self, x, y) -> bool:
        lt = self.last_touch
        if lt is None:  # nobody touched the ball since the restart: neutral restart
            self.event("BALL_LEFT_FIELD_GOAL_LINE", location=[round(x, 3), round(y, 3)])
            self._after_out(F.goal_kick_pos(x, y), team=None)
            return True
        toucher = lt[0][0]
        s = self.sign(toucher)
        own_line = (x * s) < 0  # the toucher's own goal line
        if AIMLESS_KICK and not own_line and self.crossed_half_since_touch and lt[2][0] * s < 0:
            # §6.2.3 aimless kick (Division B): touched, crossed the halfway line, out over the opponent goal line
            self.event("AIMLESS_KICK", toucher, lt[0], kick_location=[round(lt[2][0], 3), round(lt[2][1], 3)])
            self._after_out(F.valid_free_kick_pos(*lt[2]))
            return True
        self.event("BALL_LEFT_FIELD_GOAL_LINE", toucher, lt[0], location=[round(x, 3), round(y, 3)])
        if own_line:
            self._after_out(F.corner_kick_pos(x, y))  # §6.2.2
        else:
            self._after_out(F.goal_kick_pos(x, y))  # §6.2.1
        return True

    def _after_out(self, pos, team="last"):
        lt = self.last_touch
        if team == "last":
            team = other(lt[0][0]) if lt else None
        self.out_toucher = lt
        self.stop(("FREE_KICK", team) if team else ("FORCE_START", None), pos)
        self.boundary_watch = True
        self.ball_left = True

    # ------------------------------------------------------------------------------------- per control step
    def _control_step(self, bx, by, bz):
        if self.rules["crash"] == "autoref" and self.stage != "POST_GAME":
            self._crash_autoref()
        elif self.rules["crash"] == "gc" and self.stage != "POST_GAME":
            self._crash_gc()
        if self.gc_groups:
            self._proposals_step()
        if self.rules["pushing"] == "autoref" and self.state == "RUNNING":
            self._push_autoref(bx, by, bz)
        st = self.state
        self._card_removals()
        self._auto_returns(bx, by)
        if self.stage == "POST_GAME":
            return
        self._multiple_defenders(self.ctrl_dt)
        if st == "STOP":
            self._stop_step(bx, by, bz)
        elif st == "BALL_PLACEMENT":
            self._placement_step(bx, by)
        elif st == "PREPARE_KICKOFF":
            self._prepare_kickoff(bx, by)
        elif st == "PREPARE_PENALTY":
            self._prepare_penalty(bx, by)
        elif st in ("KICKOFF", "FREE_KICK"):
            self._restart_step(bx, by)
        elif st == "PENALTY":
            self._penalty_step(bx, by, bz)
        elif st == "RUNNING":
            if not self._double_touch_autoref(bx, by, bz):
                self._running_step(bx, by)
        if self.state in ("RUNNING", "KICKOFF", "FREE_KICK") and self.play_time >= self.half_s:
            self._end_half()
        elif self.stage in ("FIRST_HALF", "SECOND_HALF") and self.t >= HALF_GAME_LIMIT_S * self.half:
            # S18 (the platform's finite bound): a half whose stoppages ran past its game-time limit ends now
            self.event("HALF_GAME_TIME_LIMIT", half=self.half, play_time=round(self.play_time, 3))
            self.penalty = None
            self.pen_def_viols = 0
            self._end_half()
        elif self.stage == "SHOOTOUT" and self.t >= MATCH_GAME_LIMIT_S:
            so = self.shootout
            so["coin"] = TEAMS[int(self.rng.integers(2))]
            self.penalty = None
            self.pen_def_viols = 0
            self.event("MATCH_GAME_TIME_LIMIT")
            self.event("COIN_TOSS", so["coin"])
            self._end_match("SHOOTOUT")

    def _robots_on(self, team=None):
        for rid, r in self.robots.items():
            if self.on_field.get(rid, True) and (team is None or rid[0] == team):
                yield rid, r

    def _stop_step(self, bx, by, bz):
        # §8.4.1.6 boundary crossing: a ball kicked over the walls (seen before the placement)
        if getattr(self, "boundary_watch", False) and not self.placed and F.beyond_boundary(bx, by):
            lt = getattr(self, "out_toucher", None)
            self.boundary_watch = False
            if lt is not None:
                self.foul("BOUNDARY_CROSSING", lt[0][0], lt[0], location=[round(bx, 3), round(by, 3)])
                self.next_cmd = ("FREE_KICK", other(lt[0][0]))
                self.placement = F.valid_free_kick_pos(*lt[2])
        el = self.t - self.state_t0
        self._stop_speed()
        self._too_close_to_da()
        if self.state != "STOP":
            return
        if not self.placed:
            if el >= PLACE_DELAY_S:
                nxt = self.next_cmd[0] if self.next_cmd else None
                if ROBOT_PLACEMENT and nxt in ("FREE_KICK", "FORCE_START"):
                    self._start_robot_placement(bx, by)
                else:
                    self._referee_places()
            return
        cmd, team = self.next_cmd
        if cmd in ("KICKOFF", "PENALTY"):
            if self.t - self.placed_t >= PREP_S:
                self.set_state("PREPARE_KICKOFF" if cmd == "KICKOFF" else "PREPARE_PENALTY", team)
                if cmd == "PENALTY":
                    self.penalty = dict(team=team, shootout=False)
            return
        # GC readyToContinueFromStop: robots keep the stop distance (for a free kick, the defenders only), ball steady
        ready = math.hypot(self.ball[3], self.ball[4]) < BALL_STEADY
        close = [
            rid
            for rid, r in self._robots_on(other(team) if cmd == "FREE_KICK" else None)
            if math.hypot(r[0] - bx, r[1] - by) < STOP_BALL_DIST + F.ROBOT_R - STOP_DIST_TOL
        ]
        # GC readyToContinueFromStop also waits while a team has more robots on the field than it may (a card's robot
        # not yet taken off: _card_removals takes it off at the latest 10 s after the card); before soccer_ssl-10 the
        # game could continue and was stopped again for the removal
        too_many = any(self.count_on_field(t) > self.allowed(t) for t in TEAMS)
        ready = ready and not close and not too_many
        if ready:
            if self.ready_since is None:
                self.ready_since = self.t
        else:
            self.ready_since = None
        prep = 0.0 if self.quick_continue else PREP_S  # GC: the placing team's own free kick goes on at once
        go = (self.ready_since is not None and self.t - self.ready_since >= prep) or (
            self.t - self.placed_t >= STOP_MAX_S and not too_many
        )
        if go:
            if self.robot_placed and self._moved_off_spot(bx, by):
                # soccer_ssl-13 (GC: before continuing from STOP the engine asks ballPlacementRequired):
                # the ball the robots left (placed, or lying where no placement was needed) has moved off its spot by
                # more than the tolerance or left the field during the stop (seen in a match: a placing robot
                # carried it away while leaving, it rolled over the goal line, the free kick still started and the
                # ball was out at once). Once per stop the robots place it again (the same team first); after that
                # the referee puts it on the placement point by hand (below). Before: only a ball the referee had
                # placed was checked.
                self.event("BALL_MOVED_AFTER_PLACEMENT", location=[round(bx, 3), round(by, 3)],
                           placed_at=[round(v, 3) for v in self.placed_at])
                self.robot_placed = False
                if ROBOT_PLACEMENT and cmd in ("FREE_KICK", "FORCE_START") and self.replacements < 1:
                    self.replacements += 1
                    self.placed, self.ready_since = False, None
                    self._start_robot_placement(bx, by)
                    return
            if not self.robot_placed and math.hypot(bx - self.placement[0], by - self.placement[1]) > PLACEMENT_TOL:
                self._place_ball(*self.placement)
                bx, by = self.placement
                close = [
                    rid
                    for rid, r in self._robots_on(other(team) if cmd == "FREE_KICK" else None)
                    if math.hypot(r[0] - bx, r[1] - by) < STOP_BALL_DIST + F.ROBOT_R - STOP_DIST_TOL
                ]
            if close:
                self._enforce_stop_distance(close, bx, by)
            if cmd == "FREE_KICK":
                self._begin_restart("FREE_KICK", team)
            else:
                self.event("FORCE_START")
                self._begin_running()

    def _moved_off_spot(self, bx, by) -> bool:
        """soccer_ssl-13: the ball more than PLACEMENT_TOL from where the robots left it, or outside the field."""
        if abs(bx) > F.HALF_L or abs(by) > F.HALF_W:
            return True
        return self.placed_at is not None and math.hypot(bx - self.placed_at[0], by - self.placed_at[1]) > PLACEMENT_TOL

    def _stop_speed(self):
        """§8.4.3.2 robot stop speed, judged as the TIGERs AutoReferee does (BotStopSpeedDetector, Sumatra 496376d7):
        from 2 s after the state became STOP, a robot faster than 1.5 m/s for more than 0.3 s fouls, once per robot
        and stop phase, at most one call every 2 s (the next violator waits); before soccer_ssl-10: any instant over
        1.5 m/s after the grace, no minimum duration and no spacing."""
        if self.t - self.stop_entry_t < GRACE_S:
            return
        fast = {rid: math.hypot(r[3], r[4]) for rid, r in self._robots_on()
                if rid not in self.stop_speed_done and math.hypot(r[3], r[4]) > STOP_SPEED}
        for rid in [q for q in self.stop_fast if q not in fast]:
            del self.stop_fast[rid]
        for rid, v in fast.items():
            rec = self.stop_fast.setdefault(rid, [self.t, v])
            rec[1] = max(rec[1], v)
        if self.t - self.stop_speed_last < GRACE_S:
            return
        for rid in sorted(self.stop_fast):
            t0, vmax = self.stop_fast[rid]
            if self.t - t0 > STOP_SPEED_MIN_S:
                self.stop_speed_last = self.t
                self.stop_speed_done.add(rid)
                del self.stop_fast[rid]
                self.foul("BOT_TOO_FAST_IN_STOP", rid[0], rid, speed=round(vmax, 3))
                return

    def _enforce_stop_distance(self, close, bx, by):
        """S1 (§5.1.1 stop: every robot 0.5 m from the ball): robots still too close to the ball when the stop ends
        (STOP_MAX_S after the placement; the game controller would wait for the human referee, who may punish the
        team for unsporting behaviour, §8.4.3.1 note) are moved by the robot handler 0.6 m from the ball (nearest
        side), on their side of it, clear of the other robots and the defense areas, and each team counts one foul
        (as the out-of-position robots of a kick-off, _enforce_positions). Before soccer_ssl-9 the game continued
        with the robot on the ball: a robot holding the ball through the stop got it back at every force start."""
        d_to = STOP_BALL_DIST + F.ROBOT_R + STOP_MOVE_CLEAR
        moved = {rid for rid in close}
        occupied = [(r[0], r[1]) for rid, r in self._robots_on() if rid not in moved]
        for rid in close:
            r = self.robots[rid]
            a0 = math.atan2(r[1] - by, r[0] - bx) if math.hypot(r[0] - bx, r[1] - by) > 1e-3 else r[2] + math.pi
            spot = None
            for k in range(24):
                a = a0 + math.radians(15.0) * ((k + 1) // 2) * (1 if k % 2 else -1)
                x, y = bx + d_to * math.cos(a), by + d_to * math.sin(a)
                if abs(x) > F.HALF_L - 0.05 or abs(y) > F.HALF_W - 0.05:
                    continue
                if any(F.dist_to_rect(x, y, F.defense_area(sg)) < F.ROBOT_R + DA_KEEPOUT for sg in (1, -1)):
                    continue
                if all(math.hypot(x - ox, y - oy) > 2 * F.ROBOT_R + 0.05 for ox, oy in occupied):
                    spot = (x, y)
                    break
            if spot is None:
                spot = (bx + d_to * math.cos(a0), by + d_to * math.sin(a0))
            occupied.append(spot)
            self.actions.append(("move_robot", rid, (float(spot[0]), float(spot[1]), float(r[2]))))
            self.event("ROBOT_MOVED_BY_HANDLER", rid[0], rid, reason="STOP_BALL_DISTANCE")
        for team in sorted({rid[0] for rid in close}):
            self.foul("ROBOTS_OUT_OF_POSITION", team, None, procedure="stop",
                      robots=[f"{q[0]}{q[1]}" for q in close if q[0] == team])

    def _clear_spot(self, x, y):
        """move every robot whose body would hold a ball put down at (x, y) (centre within ROBOT_R + BALL_R + 1 cm,
        where the robots will be after the moves already decided this step) 0.2 m from the spot, on its side of it,
        clear of the other robots."""
        pos = {rid: (r[0], r[1], r[2]) for rid, r in self._robots_on()}
        for a in self.actions:
            if a[0] == "move_robot":
                pos[a[1]] = tuple(a[2])
        need = F.ROBOT_R + F.BALL_R + 0.01
        for rid, (rx, ry, ryaw) in sorted(pos.items()):
            d = math.hypot(rx - x, ry - y)
            if d >= need:
                continue
            a0 = math.atan2(ry - y, rx - x) if d > 1e-3 else ryaw + math.pi
            spot = None
            for k in range(24):
                a = a0 + math.radians(15.0) * ((k + 1) // 2) * (1 if k % 2 else -1)
                qx, qy = x + 0.2 * math.cos(a), y + 0.2 * math.sin(a)
                if abs(qx) > F.WALL_X - 0.1 or abs(qy) > F.WALL_Y - 0.1:
                    continue
                if all(math.hypot(qx - o[0], qy - o[1]) > 2 * F.ROBOT_R + 0.02 for q, o in pos.items() if q != rid):
                    spot = (qx, qy)
                    break
            if spot is None:
                spot = (x + 0.2 * math.cos(a0), y + 0.2 * math.sin(a0))
            pos[rid] = (spot[0], spot[1], ryaw)
            self.actions.append(("move_robot", rid, (float(spot[0]), float(spot[1]), float(ryaw))))
            self.event("ROBOT_MOVED_BY_HANDLER", rid[0], rid, reason="BALL_PLACED_BY_REFEREE")

    def _no_progress_holder(self, bx, by):
        """S21: the team on the ball at a no-progress stop: its robot nearest to the ball touches it (centre within
        NO_PROGRESS_HOLD_DIST), it touched the ball during the no-progress time and the other team did not."""
        t0 = self.progress_ref[2] if self.progress_ref is not None else self.t
        best = None
        for rid, r in self._robots_on():
            d = math.hypot(r[0] - bx, r[1] - by)
            if best is None or d < best[0]:
                best = (d, rid)
        if best is None or best[0] > NO_PROGRESS_HOLD_DIST:
            return None
        team = best[1][0]
        if self.team_touch_t[team] < t0 or self.team_touch_t[other(team)] >= t0:
            return None
        return team

    def _referee_places(self, reason=None):
        """the referee (or the assistant) places the ball by hand (Division B: S3; Division A: kick-offs, penalties,
        and when no team may place, §5.2)."""
        self._place_ball(*self.placement)
        self.placed = True
        self.boundary_watch = False
        self.placed_t = self.t
        if reason is not None:
            self.event("BALL_PLACED_BY_REFEREE", reason=reason, location=[round(v, 3) for v in self.placement])

    def _placement_needed(self, bx, by) -> bool:
        """§5.2 (GC engine ballPlacementRequired): no placement when the ball is stationary, closer than 1 m to the
        position, inside the field and at least 0.7 m from both defense areas."""
        if math.hypot(self.ball[3], self.ball[4]) >= BALL_STEADY:
            return True
        if math.hypot(bx - self.placement[0], by - self.placement[1]) > PLACEMENT_REQUIRED_DIST:
            return True
        if abs(bx) > F.HALF_L or abs(by) > F.HALF_W:
            return True
        return any(F.dist_to_rect(bx, by, F.defense_area(s)) < PLACEMENT_DA_DIST for s in (1, -1))

    @staticmethod
    def _ball_unreachable(bx, by) -> bool:
        """§5.2: 'the ball must not be inside a field corner, a goal corner or behind the goal' (nor beyond the
        walls) before the robots place it: the referee places it then."""
        if F.beyond_boundary(bx, by):
            return True
        if abs(bx) > F.HALF_L and abs(by) < F.GOAL_W / 2 + F.GOAL_T + F.BALL_R:  # in the goal or behind it
            return True
        if abs(bx) > F.WALL_X - 2 * F.ROBOT_R and abs(by) < F.GOAL_W / 2 + F.GOAL_T + 2 * F.ROBOT_R:
            # a goal corner: against the wall behind the goal line and beside the goal's side wall, where no robot
            # fits next to the ball (both walls within a robot's diameter)
            return True
        return abs(bx) > F.HALF_L and abs(by) > F.HALF_W  # a field corner (outside both lines)

    def _placing_team(self):
        """§5.2 (GC engine ballPlacementTeam): the team of the next command (a force start: one drawn by chance);
        after one failure the other team; never a team with 5 failures this half, nor a team that has no robots in
        the world (a practice world of opponent none: the other team is not built); None: the referee places."""
        ok = lambda t: self.placement_failures[t] < PLACEMENT_FAILURES_MAX and not self.team_absent(t)  # noqa: E731
        if len(self.placement_failed) > 1:
            return None
        if len(self.placement_failed) == 1:
            o = other(self.placement_failed[0])
            return o if ok(o) else None
        team = self.next_cmd[1] if self.next_cmd else None
        if team is None:
            if self.random_placing_team is None:
                self.random_placing_team = TEAMS[int(self.placement_rng.integers(2))]
            team = self.random_placing_team
        if ok(team):
            return team
        return other(team) if ok(other(team)) else None

    def _start_robot_placement(self, bx, by):
        """Division A (§5.2): after a stop the robots of a team place the ball (BALL_PLACEMENT), unless none is
        needed (then the game goes on from where the ball lies)."""
        self.boundary_watch = False
        if not self.placement_failed and not self._placement_needed(bx, by):
            self.placed, self.robot_placed, self.placed_t = True, True, self.t
            self.placed_at = (float(bx), float(by))
            self.event("BALL_PLACEMENT_NOT_NEEDED", location=[round(bx, 3), round(by, 3)])
            return
        if self._ball_unreachable(bx, by):
            self._referee_places("BALL_UNREACHABLE")
            return
        team = self._placing_team()
        if team is None:
            self._referee_places("NO_TEAM_CAN_PLACE")
            return
        self.set_state("BALL_PLACEMENT", team)
        self.placement_team = team
        self.placement_t0 = self.t
        self.placement_deadline = self.t + PLACEMENT_TIME_S
        self.placement_counted = False
        self.interference, self.interference_punished = {}, set()
        self.interference_team_t0 = None
        self.place_ema = (float(bx), float(by))
        self.place_seen, self.place_frame_t = None, None
        self.event("BALL_PLACEMENT", team, target=[round(v, 3) for v in self.placement],
                   location=[round(bx, 3), round(by, 3)])

    def _placement_step(self, bx, by):
        """BALL_PLACEMENT: the interference foul (§8.4.3.4), success and failure (§5.2)."""
        team = self.placement_team
        tx, ty = self.placement
        # soccer_ssl-11 (11-02; the rulebook's NOTE to §8.4.3.4, "the human referee may punish obvious
        # interference"): the 2 s run over the whole non-placing team, from when any of its robots entered the
        # stadium until none is left in it, so that robots cannot take turns inside it; every robot inside once the
        # team's time has run out is called (each once per placement). Before: each robot's own 2 s (TIGERs
        # BallPlacementInterferenceDetector).
        inside = []
        for rid, r in self._robots_on(other(team)):
            if _seg_dist(r[0], r[1], bx, by, tx, ty) < INTERFERENCE_DIST + F.ROBOT_R:
                self.interference.setdefault(rid, self.t)
                inside.append((rid, r))
            else:
                self.interference.pop(rid, None)
        if not inside:
            self.interference_team_t0 = None
        else:
            if self.interference_team_t0 is None:
                self.interference_team_t0 = self.t
            if self.t - self.interference_team_t0 > INTERFERENCE_S:
                for rid, r in inside:
                    if rid in self.interference_punished:
                        continue
                    self.interference_punished.add(rid)
                    self.placement_deadline += PLACEMENT_TOP_UP_S
                    self.foul("BOT_INTERFERED_PLACEMENT", rid[0], rid, counts=not self.placement_counted,
                              location=[round(r[0], 3), round(r[1], 3)])
                    self.placement_counted = True
                if self.interference_punished:
                    # the referee stops the placement at once and places the ball (no failure, _placement_done):
                    # waiting out 30 s + 10 s per interferer made a blocked placement the longest stop of a match
                    # (internal design notes 1: blocking and stalling drove matches to 1500-1800 s)
                    self._placement_done(team, False, math.hypot(bx - tx, by - ty))
                    return
        seen = self._placement_seen(tx, ty)
        rem = math.hypot(bx - tx, by - ty)
        # "the ball is stationary" as the TIGERs AutoReferee judges it (BallPlacementSucceededDetector): an exponential
        # moving average of the ball's position (alpha 0.97 per update) less than 5 mm from the ball (before
        # soccer_ssl-10: the ball slower than 0.02 m/s)
        ex, ey = self.place_ema if self.place_ema is not None else (bx, by)
        a = PLACEMENT_EMA_ALPHA
        self.place_ema = (a * ex + (1.0 - a) * bx, a * ey + (1.0 - a) * by)
        still = math.hypot(self.place_ema[0] - bx, self.place_ema[1] - by) < PLACEMENT_STILL_DIST
        if self.t - self.placement_t0 > PLACEMENT_MIN_S and rem <= PLACEMENT_TOL and still and seen:
            own_fk = tuple(self.next_cmd or ()) == ("FREE_KICK", team)
            dmin = F.ROBOT_R + (PLACEMENT_OWN_FK_DIST if own_fk else STOP_BALL_DIST)
            if all(math.hypot(r[0] - bx, r[1] - by) >= dmin for _, r in self._robots_on()):
                self._placement_done(team, True, rem)
                return
        if self.t >= self.placement_deadline:
            self._placement_done(team, False, rem)

    def _placement_seen(self, tx, ty) -> bool:
        """soccer_ssl-18 (§5.2 as the TIGERs AutoReferee's BallPlacementSucceededDetector judges it, on its
        camera-tracked ball): with SSL-Vision the placement counts only once the cameras show the ball at the
        position: in the frames delivered to the players, a ball detection within PLACEMENT_TOL of (tx, ty) in every
        frame for PLACEMENT_SEEN_S, with no gap longer than PLACEMENT_SEEN_GAP_S between two such frames and none
        since. Up to soccer_ssl-17 the true ball alone decided: a placer that hid the ball under its body from the
        overhead cameras got its success, and the free kick began before any team could see the ball there. Without
        SSL-Vision (camera_ball False) the true ball decides, as before."""
        if not getattr(self, "camera_ball", False):
            return True
        for tc, balls in self.ball_frames or ():
            self.place_frame_t = tc
            if any(math.hypot(x - tx, y - ty) <= PLACEMENT_TOL for x, y in balls):
                s = self.place_seen
                if s is None or tc - s[1] > PLACEMENT_SEEN_GAP_S + 1e-6:
                    self.place_seen = [tc, tc]
                else:
                    s[1] = tc
        s = self.place_seen
        return (s is not None and s[1] - s[0] >= PLACEMENT_SEEN_S - 1e-6
                and self.place_frame_t - s[1] <= PLACEMENT_SEEN_GAP_S + 1e-6)

    def _placement_done(self, team, success, rem):
        el = round(self.t - self.placement_t0, 2)
        self.placement_team = None
        if success:
            self.event("PLACEMENT_SUCCEEDED", team, time_s=el, remaining=round(rem, 3))
            self.placement_failures[team] = max(0, self.placement_failures[team] - 1)
            nxt = self.next_cmd
            if (
                self.ball_left
                and nxt is not None
                and nxt[0] == "FREE_KICK"
                and self.placement_failures[other(team)] >= PLACEMENT_FAILURES_MAX
            ):
                self.next_cmd = ("FREE_KICK", team)  # GC: the other team may not place any more: the kick is ours
            self.set_state("STOP")
            self.placed, self.robot_placed, self.placed_t = True, True, self.t
            self.placed_at = (float(self.ball[0]), float(self.ball[1]))
            self.quick_continue = self.next_cmd is not None and self.next_cmd[1] == team
            self.last_touch, self.prev_touch = None, set()
            self.dribble.clear()
            return
        if self.interference_punished:
            # soccer_ssl-11 (11-02; the rulebook's NOTE to §8.4.3.4, "if a robot keeps interfering, the human
            # referee may stop the placement and place the ball by hand"): once the other team is called for
            # interfering, the referee stops the placement and places the ball; it is no failure of the placing team
            # and the command that was to follow stays
            self.event("PLACEMENT_INTERFERED", team, time_s=el, remaining=round(rem, 3),
                       interferers=len(self.interference_punished))
            self.set_state("STOP")
            self._referee_places("PLACEMENT_INTERFERED")
            self.last_touch, self.prev_touch = None, set()
            self.dribble.clear()
            return
        self.event("PLACEMENT_FAILED", team, time_s=el, remaining=round(rem, 3))
        self.placement_failures[team] += 1
        self.placement_failed.append(team)
        if self.ball_left:  # appendix A: PLACEMENT_FAILED -> free kick for the other team (Division A)
            self.next_cmd = ("FREE_KICK", other(team))
        self.set_state("STOP")
        self.placed = False

    def _too_close_to_da(self):
        """§8.4.1.1: in stop and before a free kick is taken, robots keep 0.2 m from the opponent defense area. Judged
        as the TIGERs AutoReferee does (commit c6254631, AttackerToDefenseAreaDistanceDetector.java): a 2 s grace from
        the start of the stop or free kick; the robot's centre closer than 0.2 m + its radius - 15 mm (the detector's
        INACCURACY_TOLERANCE) to the area (rounded corners); not while a defender touching it pushes it towards the area;
        the same robot again only after 2 s."""
        if self.state not in ("STOP", "FREE_KICK"):
            return
        for team in TEAMS:
            if self.t - self.da_grace_t0[team] <= GRACE_S:
                continue
            for rid, r in self._robots_on(team):
                if F.dist_to_rect(r[0], r[1], self.opp_da(team)) >= DA_KEEPOUT + F.ROBOT_R - DA_TOLERANCE:
                    continue
                if self.t - self.da_last.get(rid, -1e9) <= GRACE_S or self._pushed_towards_da(team, r):
                    continue
                self.da_last[rid] = self.t
                self.stopping_foul(
                    "ATTACKER_TOO_CLOSE_TO_DEFENSE_AREA", team, rid, (float(self.ball[0]), float(self.ball[1]))
                )
                # the game controller halts the game after a team's second such foul for the robot handlers to
                # step in (change_gameevent.go: "Halt the game after the second attacker too close to defense
                # area foul by the same team"); here the referee moves the robot out of the zone (S1)
                self.da_fouls_in_stop[team] = self.da_fouls_in_stop.get(team, 0) + 1
                if self.da_fouls_in_stop[team] >= 2:
                    self._move_out_of_da_zone(team, rid, r)
                break

    def _multiple_defenders(self, dt):
        """soccer_ssl-19, §8.4.1 Multiple Defenders: "Robots other than the keeper must maintain best-effort to fully
        stay outside the own defense area. Infraction of this rule can be rated as unsporting behavior." The two
        auto-referees judge only the rule's second sentence, a touch while entirely inside (penalty kick; _touch); the
        staying is the human referee's call. Judged here: a field robot that has been in its own defense area (more
        than 20 mm inside, or its centre inside its own goal) for more than 2 s of a running game, stop, kick-off or
        free kick (the 2 s grace of Robot Too Close To Opponent Defense Area, §8.4.1); time while an opponent touches
        it does not count. Each robot is called once per stay: it is called again only after it has left the area
        (no longer more than 20 mm inside nor in its goal) and come back and stayed 2 s again. A team's first call is
        a warning (§4.1.1 Referee: "the usual procedure is to issue a warning on the first occurrence and an
        Unsporting Behavior on repetition"), every later one unsporting behaviour, minor (§8.3: "For minor
        infringements, a Yellow Card is adequate"; the game controller's UNSPORTING_BEHAVIOR_MINOR: a yellow card, the
        game goes on, no foul counted). In ball placement, the preparations, penalties and the shoot-out nobody is
        called and the clocks stand at 0, but a robot called and still inside is not called again for the same stay.
        Up to soccer_ssl-18 only the touch was judged, and a program could keep six robots on its own goal line all
        match; the first -19 build called a team at most once every 2 s and the same robot again every 2 s while it
        stayed."""
        if self.rules["defenders"] != "presence":
            self.def_in = {}
            return
        judged = self.state in DEFENDER_STATES and self.shootout is None
        prev, self.def_in = self.def_in, {}
        for team in TEAMS:
            da, own = self.own_da(team), -self.sign(team)
            opp = [q for _, q in self._robots_on(other(team))]
            for rid, r in self._robots_on(team):
                if rid[1] == KEEPER or self.in_goal_sub_area(rid):
                    continue
                if not (F.dist_to_rect(r[0], r[1], da) < F.ROBOT_R - DEF_PARTIAL_TOL or F.in_own_goal(r[0], r[1], own)):
                    continue                                    # outside: its stay (if any) has ended
                stay, called = prev.get(rid, (0.0, False))
                if not judged:
                    self.def_in[rid] = [0.0, called]
                    continue
                pushed = any(math.hypot(r[0] - q[0], r[1] - q[1]) <= DEF_PUSHED_D for q in opp)
                self.def_in[rid] = [stay + (0.0 if pushed else dt), called]
            due = sorted((rid for rid, (stay, called) in self.def_in.items()
                          if rid[0] == team and not called and stay > DEFENDER_STAY_S),
                         key=lambda q: (-self.def_in[q][0], q[1]))
            for rid in due:
                r = self.robots[rid]
                kw = dict(foul=False, rule="MULTIPLE_DEFENDERS", inside_s=round(self.def_in[rid][0], 2),
                          location=[round(float(r[0]), 3), round(float(r[1]), 3)],
                          depth=round(F.ROBOT_R - F.dist_to_rect(r[0], r[1], da), 3))
                self.def_in[rid][1] = True
                if not self.def_warned[team]:
                    self.def_warned[team] = True
                    self.event("MULTIPLE_DEFENDERS_WARNING", team, rid, **kw)
                else:
                    self.event("UNSPORTING_BEHAVIOR_MINOR", team, rid, **kw)
                    self.card(team, "yellow", reason="UNSPORTING_BEHAVIOR_MINOR", offender=rid)

    def _pushed_towards_da(self, team, r) -> bool:
        """a defender touching the robot (centres within two radii) with the line from it through the robot heading
        into the defense area (TIGERs AutoReferee notBeingPushed)."""
        da = self.opp_da(team)
        for _, q in self._robots_on(other(team)):
            dx, dy = r[0] - q[0], r[1] - q[1]
            d = math.hypot(dx, dy)
            if d > 2 * F.ROBOT_R or d < 1e-9:
                continue
            for k in range(1, 41):  # march along the half line from the defender through the robot, up to 2 m
                px, py = q[0] + dx / d * 0.05 * k, q[1] + dy / d * 0.05 * k
                if F.point_in_rect(px, py, da):
                    return True
        return False

    def _move_out_of_da_zone(self, team, rid, r):
        """the robot handler takes a robot that stays too close to the opponent defense area out of the zone: in front
        of the area, 0.15 m beyond the 0.2 m zone, at its own y (clipped), clear of the other robots."""
        s = self.sign(team)
        x = s * (F.HALF_L - F.DA_DEPTH - DA_KEEPOUT - F.ROBOT_R - 0.15)
        y0 = float(np.clip(r[1], -(F.HALF_W - 0.3), F.HALF_W - 0.3))
        others = [(q[0], q[1]) for o, q in self._robots_on() if o != rid]
        y = y0
        for k in range(25):
            y = float(np.clip(y0 + (0.25 * ((k + 1) // 2)) * (1 if k % 2 else -1), -(F.HALF_W - 0.3), F.HALF_W - 0.3))
            if all(math.hypot(x - ox, y - oy) > 2 * F.ROBOT_R + 0.05 for ox, oy in others):
                break
        self.actions.append(("move_robot", rid, (x, y, float(r[2]))))
        self.event("ROBOT_MOVED_BY_HANDLER", team, rid, reason="ATTACKER_TOO_CLOSE_TO_DEFENSE_AREA")
        self.da_fouls_in_stop[team] = 0

    def _place_ball(self, x, y):
        """the referee (or its assistant) puts the ball down at (x, y). A robot standing there is first moved aside
        by its robot handler (a person cannot put a ball inside a robot): up to soccer_ssl-8 the ball was put down
        inside it, and a kicker standing on the centre spot while the kick-off was prepared ended with the ball stuck
        inside its hull, hidden from the cameras and out of reach of its kicker, for most of a half (10-27, internal
        report)."""
        self._clear_spot(float(x), float(y))
        self.actions.append(("place_ball", float(x), float(y)))
        self.ball = np.array([x, y, F.BALL_R, 0, 0, 0], float)
        self.last_touch = None
        self.prev_touch = set()
        self.dribble.clear()

    def _begin_restart(self, cmd, team):
        self.set_state(cmd, team)
        self.kicker = None
        self.restart_pos = (float(self.ball[0]), float(self.ball[1]))
        self.restart_t0 = self.t
        self.dtc_last, self.dtc_t_last = {}, -1e9
        self.event(cmd, team)

    def _begin_running(self, hold_until=None):
        """RUNNING. hold_until: the end of the restart's action time (GC: a kick-off's 10 s prepare timeout, a free
        kick's 5 s / 10 s from the command, each reset by a defender too close); the game controller's no-progress
        detector waits for it (process_noprogress.go: no detection while CurrentActionTimeRemaining > 0)."""
        self.set_state("RUNNING")
        bx, by = float(self.ball[0]), float(self.ball[1])
        self.progress_ref = (bx, by, self.t)
        self.progress_hold_until = hold_until
        # the TIGERs AutoReferee's DribblingDetector starts with the running state (its contacts reset): a dribbling
        # spell begun during the kick-off or free kick counts from here
        self.dribble.clear()
        self.keeper_hold = {t: (self.t if F.point_in_rect(bx, by, self.own_da(t)) else None) for t in TEAMS}

    def _restart_step(self, bx, by):
        """KICKOFF / FREE_KICK until the ball is in play (§5.4)."""
        team = self.for_team
        self._defender_too_close(team)
        self._too_close_to_da()
        if self.state not in ("KICKOFF", "FREE_KICK"):
            return
        moved = math.hypot(bx - self.restart_pos[0], by - self.restart_pos[1]) >= IN_PLAY_MOVE
        timeout = KICKOFF_TIMEOUT_S if self.state == "KICKOFF" else FREE_KICK_TIMEOUT_S
        if moved or self.t - self.restart_t0 >= timeout:
            kicker = self.kicker
            self._begin_running(hold_until=self.restart_t0 + timeout)
            self.kicker = kicker
            self.kicker_watch = kicker is not None and moved
            self.event("BALL_IN_PLAY", team, kicker, by="moved" if moved else "timeout")

    def _defender_too_close(self, team):
        """§8.4.3.1 defender too close to the ball during a kick-off or free kick, judged as the TIGERs AutoReferee does
        (DefenderToKickPointDistanceDetector, Sumatra 496376d7): a defender's centre within 0.5 m + R - 20 mm of where
        the ball lay when the restart began; a robot is called when it comes too close, not again while it stays (only
        after 2 s outside), and at most one call every 2 s; each call resets the kicking team's timer (GC
        change_gameevent.go). Before soccer_ssl-10: the live ball, no margin, one call per team every 2 s for as long
        as the robot stayed."""
        kx, ky = self.restart_pos
        cur = {rid for rid, r in self._robots_on(other(team))
               if math.hypot(r[0] - kx, r[1] - ky) < STOP_BALL_DIST + F.ROBOT_R - DEF_KICK_MARGIN}
        for rid in cur & set(self.dtc_last):
            self.dtc_last[rid] = self.t
        for rid in [q for q, t0 in self.dtc_last.items() if self.t - t0 > GRACE_S]:
            del self.dtc_last[rid]
        new = sorted(cur - set(self.dtc_last))
        if new and self.t - self.dtc_t_last > GRACE_S:
            rid = new[0]
            self.dtc_last[rid] = self.dtc_t_last = self.t
            r = self.robots[rid]
            self.foul("DEFENDER_TOO_CLOSE_TO_KICK_POINT", rid[0], rid,
                      distance=round(math.hypot(r[0] - kx, r[1] - ky) - STOP_BALL_DIST - F.ROBOT_R, 3))
            self.restart_t0 = self.t

    def _double_touch_autoref(self, bx, by, bz) -> bool:
        """§8.2 as the TIGERs DoubleTouchDetector judges it, once per control step while the game runs: the kicker,
        still the last robot on the ball, touches it by the auto-referee's touch test (touching(): within 10 mm, so
        a kicker that follows its ball closely also double-touches; the physical second contact of _touch stays)."""
        if not self.kicker_watch or self.kicker is None:
            return False
        r = self.robots.get(self.kicker)
        if r is None or not touching(r[0], r[1], bx, by, bz, float(self.ball[3]), float(self.ball[4])):
            return False
        if math.hypot(bx - self.restart_pos[0], by - self.restart_pos[1]) <= IN_PLAY_MOVE:
            return False
        self._double_touch(self.kicker)
        return True

    def _running_step(self, bx, by):
        # §8.4.1.7 keeper held ball: the ball in a defense area for more than KEEPER_HELD_S (5 s A, 10 s B)
        for team in TEAMS:
            if F.point_in_rect(bx, by, self.own_da(team)):
                if self.keeper_hold[team] is None:
                    self.keeper_hold[team] = self.t
                elif self.t - self.keeper_hold[team] > KEEPER_HELD_S:
                    self.stopping_foul("KEEPER_HELD_BALL", team, None, (bx, by))
                    return
            else:
                self.keeper_hold[team] = None
        # §8.1 no progress in game (not before the restart's action time has run out: GC process_noprogress.go)
        if getattr(self, "progress_hold_until", None) is not None and self.t < self.progress_hold_until:
            self.progress_ref = (bx, by, self.t)
        elif (
            self.progress_ref is None
            or math.hypot(bx - self.progress_ref[0], by - self.progress_ref[1]) > NO_PROGRESS_MOVE
        ):
            self.progress_ref = (bx, by, self.t)
        elif self.t - self.progress_ref[2] > NO_PROGRESS_S:
            holder = self._no_progress_holder(bx, by)
            st = self.np_streak
            n = st[2] + 1 if st is not None and holder is not None and st[0] == holder and st[1] == self.half else 1
            self.event("NO_PROGRESS_IN_GAME", location=[round(bx, 3), round(by, 3)], holder=holder,
                       **({"in_a_row": n} if holder is not None else {}))
            if holder is not None and n >= NO_PROGRESS_REPEAT:
                # S21: the same team kept the ball without progress again right after the force start: the
                # other team gets a free kick where the ball is (a declared deviation: the rulebook restarts every
                # no-progress stop with a force start, §8.1)
                self.event("REPEATED_NO_PROGRESS", holder, None, foul=False, in_a_row=n)
                self.stop(("FREE_KICK", other(holder)), F.valid_free_kick_pos(bx, by))
                return
            self.stop(("FORCE_START", None), F.valid_free_kick_pos(bx, by), keep_streak=True)
            self.np_streak = (holder, self.half, n) if holder is not None else None
            return
        # S1 ball holding (§8.4.1.3 "Robots must not surround the ball to prevent access by others"): >= 2 robots of
        # one team within 0.25 m of the ball for 1 s while no opponent touches the ball (ball_holding=off: not judged,
        # the human referee's call). soccer_ssl-19: 0.25 m (was 0.15 m: two robots 0.16-0.25 m off the ball still
        # surround it), and an opponent touching the ball (the physical contact or the auto-referee's touch test,
        # touching()) has access to it, so the ball is not held: an attacker pressing the ball between two defenders
        # side by side no longer earns a foul against them
        vx, vy = float(self.ball[3]), float(self.ball[4])
        bz = float(self.ball[2])
        for team in TEAMS if self.rules["ball_holding"] == "on" else ():
            near = [rid for rid, r in self._robots_on(team) if math.hypot(r[0] - bx, r[1] - by) < HOLD_DIST]
            contested = any(rid in self._touching or touching(r[0], r[1], bx, by, bz, vx, vy)
                            for rid, r in self._robots_on(other(team)))
            if len(near) >= 2 and not contested:
                if self.holding[team] is None:
                    self.holding[team] = self.t
                elif self.t - self.holding[team] >= HOLD_S:
                    self.stopping_foul("BOT_HELD_BALL_DELIBERATELY", team, near[0], (bx, by))
                    return
            else:
                self.holding[team] = None

    # ------------------------------------------------------------------------------------------------ kick-off
    def kickoff_legal(self, rid, r, kicking_team, kicker_used):
        """§5.3.2: every robot in its own half outside the centre circle; one robot of the kicking team may be inside
        the whole centre circle. GC readyToContinueKickoff: 'own half' = the centre at least one robot radius in."""
        s = self.sign(rid[0])
        d = math.hypot(r[0], r[1])
        if rid[0] == kicking_team and not kicker_used and d <= F.CENTER_R:
            return True, True
        return (r[0] * s <= -F.ROBOT_R and d >= F.CENTER_R + F.ROBOT_R), False

    def _kickoff_check(self):
        bad, kicker_used = [], False
        for rid, r in sorted(self._robots_on()):
            ok, used = self.kickoff_legal(rid, r, self.for_team, kicker_used)
            kicker_used |= used
            if not ok:
                bad.append(rid)
        return bad

    def _prepare_kickoff(self, bx, by):
        if math.hypot(bx, by) > PLACEMENT_TOL:
            self._place_ball(0.0, 0.0)
        bad = self._kickoff_check()
        if not bad:
            if self.ready_since is None:
                self.ready_since = self.t
            if self.t - self.ready_since >= PREP_S:
                self._begin_restart("KICKOFF", self.for_team)  # NORMAL_START
            return
        self.ready_since = None
        if self.t - self.state_t0 >= PREPARE_MAX_S:
            self._enforce_positions(bad, "kickoff")
            self._begin_restart("KICKOFF", self.for_team)

    def _enforce_positions(self, bad, why):
        """S1: after PREPARE_MAX_S the referee moves robots that are still out of position to legal spots (the human
        referee's 'robots need to be moved or removed manually', §8.3.4) and counts one foul per team."""
        from .world import kickoff_formation, penalty_formation  # noqa: PLC0415

        teams = sorted({rid[0] for rid in bad})
        if why == "kickoff":
            spots = kickoff_formation(self.n, None, half=min(self.half, 2), kicking=self.for_team)
        else:
            spots = penalty_formation(
                self.n,
                half=min(self.half, 2),
                kicking=self.penalty["team"],
                ball=(float(self.ball[0]), float(self.ball[1])),
            )
        occupied = [(r[0], r[1]) for rid, r in self._robots_on() if rid not in bad]
        for rid in bad:
            x, y, yaw = spots[rid]
            for k in range(40):
                yy = y + (0.25 * ((k + 1) // 2) * (1 if k % 2 else -1) if k else 0.0)
                if abs(yy) < F.HALF_W - 0.1 and all(math.hypot(x - ox, yy - oy) > 0.2 for ox, oy in occupied):
                    y = yy
                    break
            occupied.append((x, y))
            self.actions.append(("move_robot", rid, (x, y, yaw)))
        for team in teams:
            self.foul(
                "ROBOTS_OUT_OF_POSITION",
                team,
                None,
                procedure=why,
                robots=[f"{r[0]}{r[1]}" for r in bad if r[0] == team],
            )

    # ------------------------------------------------------------------------------------------------ penalty
    def _penalty_check(self, bx, by):
        p = self.penalty
        kt, dt = p["team"], other(p["team"])
        s = self.sign(kt)
        gx = s * F.HALF_L
        bad, attacker_used = [], False
        for rid, r in sorted(self._robots_on()):
            if rid == (dt, KEEPER):
                # §5.3.5: the keeper on the goal line between the posts, touching it
                if not (abs(r[0] - gx) <= F.ROBOT_R and abs(r[1]) <= F.GOAL_W / 2):
                    bad.append(rid)
                continue
            behind = r[0] * s <= bx * s - PENALTY_BEHIND
            if behind:
                continue
            if rid[0] == kt and not attacker_used and math.hypot(r[0] - bx, r[1] - by) >= F.ROBOT_R + F.BALL_R:
                attacker_used = True
                p["kicker"] = rid
                continue
            bad.append(rid)
        return bad

    def _prepare_penalty(self, bx, by):
        p = self.penalty
        mark = F.penalty_mark(self.sign(p["team"]))
        if math.hypot(bx - mark[0], by - mark[1]) > PLACEMENT_TOL:
            self._place_ball(*mark)
            bx, by = mark
        bad = self._penalty_check(bx, by)
        if not bad:
            if self.ready_since is None:
                self.ready_since = self.t
            if self.t - self.ready_since >= PREP_S:
                self._start_penalty(bx, by)
            return
        self.ready_since = None
        if self.t - self.state_t0 >= PREPARE_MAX_S:
            self._enforce_positions(bad, "penalty")
            self._start_penalty(bx, by)

    def _start_penalty(self, bx, by):
        p = self.penalty
        p.update(
            t0=self.t,
            start=(bx, by),
            progress=bx * self.sign(p["team"]),
            keeper_touch=None,
            in_play=False,
            kicker=p.get("kicker"),
            out_since={},          # _penalty_positions: rid -> since when it has been out of its position
            attacker_out=None,     # the attacking team's robot found out of position: a goal from this kick won't count
        )
        self._begin_restart("PENALTY", p["team"])
        self.restart_t0 = self.t

    def _penalty_touch(self, rid, x, y) -> bool:
        p = self.penalty
        kt = p["team"]
        if rid[0] == kt:
            if p.get("kicker") is None:
                p["kicker"] = rid
            if rid != p["kicker"]:
                return self._penalty_result(False, "ATTACKER_INTERFERED")
            sx, sy = self.dribble[rid]  # §5.3.5: excessive dribbling still applies
            if self._dribbled(rid, x, y) > DRIBBLE_MAX:
                self.foul("BOT_DRIBBLED_BALL_TOO_FAR", kt, rid, start=[round(sx, 3), round(sy, 3)])
                return self._penalty_result(False, "BOT_DRIBBLED_BALL_TOO_FAR")
            return False
        if rid[1] == KEEPER:
            if p["keeper_touch"] is None:
                p["keeper_touch"] = np.array(self._prev_ball_v if hasattr(self, "_prev_ball_v") else self.ball[3:5])
            return False
        return self._penalty_result(True, "DEFENDER_INTERFERED")  # a defending field robot fouls: goal

    def _penalty_violation(self, team, why):
        if self.penalty is None or self.state != "PENALTY":
            return
        self._penalty_result(team != self.penalty["team"], why)

    def _penalty_ball_left(self, x, y, z) -> bool:
        g = F.in_goal(x, y, z)
        if g != 0 and g == self.sign(self.penalty["team"]):
            return self._penalty_result(True, "GOAL")  # §5.3.5: the height limit does not apply
        return self._penalty_result(False, "BALL_LEFT_FIELD")

    def _penalty_positions(self, bx, by):
        """soccer_ssl-19, §5.3.5 Penalty Kick (§10 Shoot-Out: each attempt is a penalty kick; "Other robots are not
        allowed to interfere"): from the normal start until the ball is in play (moved 0.05 m, §5.4) "The defending
        keeper has to move to the goal line between the goal posts and keep touching the goal line" ("When the ball is
        in play, the defending keeper may move freely again") and "Throughout the penalty kick procedure, all other
        robots have to be 1m behind the ball", the kicker excepted ("One attacking robot is allowed to approach the
        ball"). Judged with the preparation's test (_penalty_check: the keeper's centre within a robot radius of the
        goal line between the posts; the others' centres 1 m behind the ball along the kick direction); a robot is out
        of position once it has been out for more than 0.1 s in a row (event PENALTY_POSITIONS, once per robot and
        kick). The keeper off its line or another defending robot inside: play on, judged after the kick (as IFAB Law
        14 for goalkeeper offences): a goal stands; no goal, the kick is taken again (_penalty_result; in the shoot-out
        the same attempt again, not recorded); the defending team's second such violation on the same kick (its
        retakes counted) and every later one: a yellow card for the robot (unsporting behaviour, minor; IFAB Law 14:
        caution for a repeated offence), given when the kick is judged. Another attacking robot inside: the kick goes on,
        but a goal from it does not count (§5.3.5 "A goal is not awarded if: the attacking team violates any rule";
        consequence no_goal; no retake). The rulebook names no sanction for the defending team's positions (its "the
        defending team commits any foul" awards a goal for the fouls of §8.4); play on, retake and caution are the
        platform's, after IFAB Law 14 (S1). Up to soccer_ssl-18 positions were judged only before the normal start: a
        keeper could step forward at the normal start and field robots could creep up for the rebound."""
        p = self.penalty
        kt, dt = p["team"], other(p["team"])
        s = self.sign(kt)
        gx = s * F.HALF_L
        bad = []
        for rid, r in sorted(self._robots_on()):
            if rid == (dt, KEEPER):
                if not (abs(r[0] - gx) <= F.ROBOT_R and abs(r[1]) <= F.GOAL_W / 2):
                    bad.append((rid, "KEEPER_OFF_GOAL_LINE"))
                continue
            if r[0] * s <= bx * s - PENALTY_BEHIND:
                continue
            if rid[0] == kt and p.get("kicker") in (None, rid):
                p["kicker"] = rid
                continue
            bad.append((rid, "ATTACKER_TOO_CLOSE" if rid[0] == kt else "DEFENDER_TOO_CLOSE"))
        since = p.setdefault("out_since", {})
        now = {rid for rid, _ in bad}
        for rid in list(since):
            if rid not in now:
                del since[rid]
        for rid, why in bad:
            t0 = since.setdefault(rid, self.t)
            if self.t - t0 <= PENALTY_POS_GRACE_S:
                continue
            r = self.robots[rid]
            kw = dict(foul=False, why=why, location=[round(float(r[0]), 3), round(float(r[1]), 3)],
                      out_s=round(self.t - t0, 3), shootout=bool(p.get("shootout")))
            if rid[0] == dt:
                done = p.setdefault("def_out", [])
                if rid in done:
                    continue
                done.append(rid)
                self.pen_def_viols += 1
                card = self.pen_def_viols >= 2
                if card:
                    p.setdefault("card_due", []).append(rid)
                self.event("PENALTY_POSITIONS", dt, rid, consequence="retake_unless_goal",
                           violation=self.pen_def_viols, card=card, **kw)
                continue
            if p.get("attacker_out") is None:
                p["attacker_out"] = rid
                self.event("PENALTY_POSITIONS", kt, rid, consequence="no_goal", **kw)

    def _penalty_retake(self, p, why):
        """the same penalty kick again (_penalty_result: no goal after a defending position violation): a regular one
        through a stop with the ball on the mark (the human referee's stop and penalty command), a shoot-out attempt as
        the shoot-out sets up every attempt (_next_shootout_kick; the attempt is not recorded)."""
        kt = p["team"]
        self.penalty = None
        self.event("PENALTY_RETAKE", kt, p.get("kicker"), why=why, shootout=bool(p.get("shootout")),
                   violations=self.pen_def_viols)
        if p.get("shootout"):
            self._next_shootout_kick()
        else:
            self.stop(("PENALTY", kt), F.penalty_mark(self.sign(kt)))

    def _penalty_step(self, bx, by, bz):
        p = self.penalty
        s = self.sign(p["team"])
        if not p["in_play"]:
            sx, sy = p["start"]
            if math.hypot(bx - sx, by - sy) >= IN_PLAY_MOVE:
                p["in_play"] = True                            # §5.4: in play once it moved 0.05 m
            else:
                self._penalty_positions(bx, by)
        v = self.ball[3:5]
        if p["keeper_touch"] is not None:
            # §5.3.5: the keeper turned the ball by at least 90 degrees -> no goal
            v0 = p["keeper_touch"]
            if float(np.linalg.norm(v)) > 0.05 and float(v @ v0) <= 0.0:
                self._penalty_result(False, "KEEPER_SAVED")
                return
        elif bx * s < p["progress"] - PENALTY_BACK_TOL:
            self._penalty_result(False, "BALL_MOVED_BACKWARDS")  # §5.3.5 "only towards the opponent goal" (S1)
            return
        p["progress"] = max(p["progress"], bx * s)
        self._prev_ball_v = np.array(v)
        if self.t - p["t0"] >= PENALTY_TIMEOUT_S:
            self._penalty_result(False, "TIMEOUT")

    def _penalty_result(self, goal: bool, why: str) -> bool:
        p = self.penalty
        kt = p["team"]
        self.penalty = None
        if goal and p.get("attacker_out") is not None:
            # §5.3.5 "A goal is not awarded if: the attacking team violates any rule" (_penalty_positions)
            goal, why = False, f"ATTACKER_TOO_CLOSE ({why})"
        for rid in p.get("card_due", []):
            # a repeated defending position violation on this kick (_penalty_positions; IFAB Law 14: caution)
            self.event("UNSPORTING_BEHAVIOR_MINOR", rid[0], rid, foul=False, rule="PENALTY_POSITIONS")
            self.card(rid[0], "yellow", reason="UNSPORTING_BEHAVIOR_MINOR", offender=rid)
        if not goal and p.get("def_out"):
            # the defending team was out of position before the ball was in play and the kick did not score: taken
            # again (IFAB Law 14; _penalty_positions); the attacking team's own violation does not change that
            self._penalty_retake(p, why)
            return True
        self.pen_def_viols = 0
        if p.get("shootout"):
            self.event("SHOOTOUT_KICK", kt, p.get("kicker"), goal=goal, why=why)
            self._shootout_record(kt, goal)
            return True
        if goal:
            self.score[kt] += 1
            self.event("GOAL", kt, p.get("kicker"), score=dict(self.score), penalty=True, why=why)
            self.stop(("KICKOFF", other(kt)), (0.0, 0.0))
        else:
            self.event("PENALTY_KICK_FAILED", other(kt), p.get("kicker"), why=why)
            gx = self.sign(kt) * F.HALF_L
            self.stop(("FREE_KICK", other(kt)), F.goal_kick_pos(gx, float(self.ball[1]) or 1.0))
        if self.play_time >= self.half_s:
            self._end_half()
        return True

    # ------------------------------------------------------------------------------------------------ cards
    def _expire_cards(self):
        for team in TEAMS:
            for e in [e for e in self.yellow[team] if e <= self.play_time]:
                self.yellow[team].remove(e)
                self.event("YELLOW_CARD_EXPIRED", team, allowed=self.allowed(team))

    def _card_removals(self):
        """§5.5.1: a team with too many robots on the field takes one off within 10 s; else the game is stopped, the
        robot is taken off (S11: the offender, else the highest-numbered field robot) and the game continues with a
        force start."""
        for team in TEAMS:
            n, keep = self.count_on_field(team), self.allowed(team)
            if n <= keep:
                self.remove_deadline[team] = None
                continue
            if self.card_t[team]:
                # each card's robot may stay 10 s after its card (GC process_botremoved.go newActiveYellowCards: the
                # cards younger than the removal time raise the allowance); before soccer_ssl-10 every new card
                # restarted one 10 s clock, so a team carded every few seconds kept its robots
                young = sorted(tc for tc in self.card_t[team] if self.t - tc < CARD_REMOVE_S)
                keep += len(young)
                if n <= keep:  # the next removal is due when the oldest card that still covers a robot is 10 s old
                    self.remove_deadline[team] = young[len(young) - (n - self.allowed(team))] + CARD_REMOVE_S
                    continue
            else:  # too many without a card (not reached in a match): 10 s from when it began
                if self.remove_deadline[team] is None:
                    self.remove_deadline[team] = self.t + CARD_REMOVE_S
                if self.t < self.remove_deadline[team]:
                    continue
            stopping = self.state in RUNNING_STATES and self.penalty is None
            if stopping:  # GC process_botremoved.go: TOO_MANY_ROBOTS (no foul) stops the game, a force start follows
                self.event("TOO_MANY_ROBOTS", team, None, foul=False, on_field=self.count_on_field(team),
                           allowed=self.allowed(team))
            while self.count_on_field(team) > keep:
                cand = [rid for rid, _ in self._robots_on(team) if not self.in_goal_sub_area(rid)]
                if not cand:  # nothing left to take off (count_on_field and the robot table disagree): record it
                    self.event("NO_ROBOT_TO_REMOVE", team)
                    break
                off = self.card_offender[team]
                if off not in cand or off[1] == KEEPER:
                    field = [r for r in cand if r[1] != KEEPER] or cand
                    off = max(field, key=lambda r: r[1])
                self.on_field[off] = False
                self.actions.append(("remove_robot", off))
                self.event("ROBOT_REMOVED", team, off, reason="card")
                self.card_offender[team] = None
            self.remove_deadline[team] = None
            if stopping:  # §5.5.1: "stopped for manual substitution and continues with a Forced Start"
                self.stop(("FORCE_START", None), F.valid_free_kick_pos(float(self.ball[0]), float(self.ball[1])))

    def can_substitute_out(self, rid):
        """§9.2: a robot in its team's substitution area (§9.1.2: at least partly in the field margin, within 1 m of the
        halfway line; Division A also §9.1.1: the goal substitution area behind its own goal line) with the ball at
        least 0.5 m away."""
        r = self.robots.get(rid)
        if r is None or not self.on_field.get(rid, True):
            return False
        in_area = (abs(r[1]) + F.ROBOT_R > F.HALF_W and abs(r[0]) <= 1.0) or self.in_goal_sub_area(rid)
        return in_area and math.hypot(r[0] - self.ball[0], r[1] - self.ball[1]) >= 0.5

    def _auto_returns(self, bx, by):
        """§5.5.1: once a yellow card has expired the team may play with the robot again. The platform's robot handler
        brings it back for every team alike (soccer_ssl-17, S11), as the league's simulation controller does for the
        simulated teams of the league's own simulated competitions (handler_robot_count.go): once the team has had
        fewer robots present than allowed for RETURN_WAIT_S (present: on the field or in its goal substitution area;
        the controller counts every robot it sees, and a robot a team parked there drives back out itself), in STOP at
        once, in any other state only with the ball at least RETURN_BALL_X from the halfway line; one robot at a time,
        at least RETURN_GAP_S apart; the team's lowest-numbered robot off the field; on a free spot of its
        substitution area (world.entry_pose), else not yet. A red card lowers the allowance for good, so its robot
        never returns. Up to soccer_ssl-14 only the robot handler's substitute(to = on) brought a robot back, at any
        moment: the scripted levels and the practice player (TIGERs Sumatra), which have no robot handler, lost a
        robot for the rest of the match with every card the referee served."""
        if not self.auto_return or self.stage not in ("FIRST_HALF", "SECOND_HALF"):
            return
        from .world import entry_pose  # noqa: PLC0415

        for team in TEAMS:
            off = sorted(rid for rid, on in self.on_field.items() if rid[0] == team and not on)
            present = sum(1 for rid, on in self.on_field.items() if rid[0] == team and on)
            if not off or present >= self.allowed(team):
                self.return_since[team] = None
                continue
            if self.return_since[team] is None:
                self.return_since[team] = self.t
            if self.t - self.return_since[team] < RETURN_WAIT_S - 1e-9 or self.t - self.return_last < RETURN_GAP_S - 1e-9:
                continue
            if self.state != "STOP" and abs(bx) < RETURN_BALL_X:
                continue
            robots = [r[:2] for q, r in self.robots.items() if self.on_field.get(q, True)]
            pose = entry_pose(team, self.half, robots, (bx, by))
            if pose is None:  # no free spot: the league's controller adds no robot then; tried again next step
                continue
            rid = min(off, key=lambda r: r[1])
            self.actions.append(("return_robot", rid, pose))
            self.on_field[rid] = True
            self.robots[rid] = (float(pose[0]), float(pose[1]), float(pose[2]), 0.0, 0.0, 0.0)
            self.return_since[team] = None
            self.return_last = self.t
            self.event("ROBOT_SUBSTITUTED_IN", team, rid, by="platform", x=round(float(pose[0]), 3))

    # ------------------------------------------------------------------------------------------------ halves
    def _end_half(self):
        if self.stage == "FIRST_HALF":
            self.event("HALF_TIME", score=dict(self.score))
            self.stage, self.half, self.play_time = "SECOND_HALF", 2, 0.0
            self.placement_failures = {t: 0 for t in TEAMS}  # §5.2: "for the rest of the game half"
            self.yellow = {t: [e - self.half_s for e in v] for t, v in self.yellow.items()}  # playing time carries over
            from .world import kickoff_formation  # noqa: PLC0415

            kick = other(self.first_kickoff)
            for rid, pose in kickoff_formation(self.n, None, half=2, kicking=kick).items():
                if self.on_field.get(rid, True):
                    self.actions.append(("move_robot", rid, pose))
            self.stop(("KICKOFF", kick), (0.0, 0.0))
            self._place_ball(0.0, 0.0)
            self.placed, self.placed_t = True, self.t
            self.set_state("PREPARE_KICKOFF", kick)
        elif self.stage == "SECOND_HALF":
            self.event("FULL_TIME", score=dict(self.score))
            if self.score["blue"] != self.score["yellow"]:
                self._end_match("REGULAR_TIME")
            elif self.draws:                # the fixture allows a draw (a round robin): no shoot-out
                self._end_match("DRAW")
            else:
                self._start_shootout()

    def _end_match(self, how):
        self.stage = "POST_GAME"
        self.set_state("STOP")
        a, b = self.score["blue"], self.score["yellow"]
        so = self.shootout
        if a == b and so is not None:
            sa, sb = so["goals"]["blue"], so["goals"]["yellow"]
            self.winner = "blue" if sa > sb else "yellow" if sb > sa else so.get("coin")
        elif a == b and how == "DRAW":
            self.winner = None                  # a draw (the fixture allows one)
        else:
            self.winner = "blue" if a > b else "yellow"
        self.event(
            "MATCH_END",
            how=how,
            score=dict(self.score),
            winner=self.winner,
            shootout=None if so is None else dict(so["goals"]),
        )

    # ------------------------------------------------------------------------------------------------ shoot-out
    def _start_shootout(self):
        """§10 (S5: no overtime): alternate penalty kicks, 5 each, then sudden death; each team shoots at the goal it
        attacked in the second half; the team that kicked off first shoots first (the rulebook does not say)."""
        self.stage = "SHOOTOUT"
        self.shootout = dict(
            order=[self.first_kickoff, other(self.first_kickoff)],
            kicks={t: [] for t in TEAMS},
            goals={t: 0 for t in TEAMS},
            coin=None,
        )
        self.event("SHOOTOUT_START")
        self._next_shootout_kick()

    def _next_shootout_kick(self):
        so = self.shootout
        n0, n1 = (len(so["kicks"][t]) for t in so["order"])
        team = so["order"][0] if n0 == n1 else so["order"][1]
        from .world import shootout_formation  # noqa: PLC0415

        poses, parked = shootout_formation(self.n, team, self.shootout_kicker[team], half=2)
        for rid, pose in poses.items():
            if not self.on_field.get(rid, True):
                self.actions.append(("return_robot", rid, pose))
                self.on_field[rid] = True
            else:
                self.actions.append(("move_robot", rid, pose))
        for rid in parked:
            if self.on_field.get(rid, True):
                self.actions.append(("remove_robot", rid))
                self.on_field[rid] = False
        self.penalty = dict(team=team, shootout=True)
        self.next_cmd = ("PENALTY", team)  # GC change_command.go: in the shoot-out the next command is the next penalty
        mark = F.penalty_mark(self.sign(team))
        self._place_ball(*mark)
        self.set_state("PREPARE_PENALTY", team)

    def _shootout_record(self, team, goal):
        so = self.shootout
        so["kicks"][team].append(bool(goal))
        so["goals"][team] += int(goal)
        a, b = so["order"]
        na, nb = len(so["kicks"][a]), len(so["kicks"][b])
        ga, gb = so["goals"][a], so["goals"][b]
        done = False
        if na <= SHOOTOUT_KICKS and nb <= SHOOTOUT_KICKS:
            if ga > gb + (SHOOTOUT_KICKS - nb) or gb > ga + (SHOOTOUT_KICKS - na):
                done = True  # one team cannot catch up
            elif na == nb == SHOOTOUT_KICKS and ga != gb:
                done = True
        elif na == nb and ga != gb:
            done = True  # sudden death round decided
        if not done and na == nb and na >= SHOOTOUT_MAX_ROUNDS and ga == gb:
            so["coin"] = TEAMS[int(self.rng.integers(2))]
            self.event("COIN_TOSS", so["coin"])
            done = True
        if done:
            self._end_match("SHOOTOUT")
        else:
            self._next_shootout_kick()

    def force(self, state, team=None, ball=None):
        """tests and tools only: put the game into `state` now (RUNNING, STOP with next_cmd, ...)."""
        if ball is not None:
            self.ball = np.array(list(ball[:2]) + [F.BALL_R, 0.0, 0.0, 0.0], float)
        self.penalty = None
        self.pen_def_viols = 0
        if state == "RUNNING":
            self._begin_running()
            self.kicker, self.kicker_watch = None, False
        elif state in ("FREE_KICK", "KICKOFF"):
            self._begin_restart(state, team)
        else:
            self.set_state(state, team)
        self.dribble.clear()
        self.last_touch = None

    # ------------------------------------------------------------------------------------------------ status
    def status(self) -> dict:
        """the referee's information (what the SSL game controller sends to the teams, §2.3.2)."""
        return dict(
            stage=self.stage,
            half=self.half,
            command=self.state,
            for_team=self.for_team,
            next_command=list(self.next_cmd) if self.next_cmd else None,
            play_time=round(self.play_time, 3),
            time_left=round(max(0.0, self.half_s - self.play_time), 3),
            score=dict(self.score),
            fouls=dict(self.fouls),
            yellow_cards={t: [round(e - self.play_time, 2) for e in v] for t, v in self.yellow.items()},
            red_cards=dict(self.red),
            allowed_robots={t: self.allowed(t) for t in TEAMS},
            placement=list(self.placement),
            placement_team=self.placement_team,
            placement_time_left=(
                round(max(0.0, self.placement_deadline - self.t), 2) if self.state == "BALL_PLACEMENT" else None
            ),
            placement_failures=dict(self.placement_failures),
            robot_placement=ROBOT_PLACEMENT,
            keeper=KEEPER,
            attack_sign={t: self.sign(t) for t in TEAMS},
            shootout=None
            if self.shootout is None
            else dict(goals=self.shootout["goals"], kicks=self.shootout["kicks"]),
            winner=self.winner,
        )
