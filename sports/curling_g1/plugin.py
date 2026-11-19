"""curling_g1: the Embodied Olympics v0.2 sport (docs/ARCHITECTURE.md §2): curling with the stones delivered by a
Unitree G1 (the robot library's, bodies/unitree_g1) in MuJoCo.

Two formats on one plugin. `match`: one seat (A, yellow) against the scripted red team of curling.py (levels 1-3);
`duel`: seat A (yellow) against seat B (red). 4 ends of 5 stones per team, up to 3 extra ends while tied, the free
guard zone (five-rock rule), DigitalCurling's FCV1 ice model with impulse collisions (pure Python, 1 ms steps) from
the stone's release on.

The files: curling.py (ice, collisions, rules, scripted team, curling.Match), duel_core.py (duel_core.Duel =
curling.Match with two seats), render.py (the MuJoCo scene, the arena cameras' poses and the G1's head camera),
delivery.py (the G1's slide delivery: push-off out of the hack, locked legs, the plan's upper-body rows, the release at
the command's release_s, before the near hog line), skill.py (the platform's delivery skill: a throw at the release
line curling.RELEASE_Y -> a deliver command released there). The
ice's deceleration scale kd (ice_kd below) is drawn per seed and never shown; the scripted team plays on the true
ice (deviation D8).
The four groups of contract ②:
  world        CurlingMatch wraps curling.Match (match) or duel_core.Duel (duel); state_digest = their state_sha(). Every
               real throw of both teams is the G1's delivery (make_deliver: MuJoCo, one model per process); the
               scripted team's throws go through the platform's skill (the high level)
  actions      two levels (sport.toml [modes]). low (Agent as Robotics Engineer, DeliverLayer): {"type": "deliver",
               accel, angle, release_s, start_x, plan: {k0, rows, kp, kd, tau}}, the push out of the hack (one
               acceleration per 20 ms), the delivery angle, when the hand lets go, the start along the hack and the
               upper body's joint targets (17 per row, one row per 20 ms) with their gains and feed-forward torques
               (parse_deliver). high
               (Agent as Athlete, ThrowLayer): {"type": "throw", speed, angle, spin}, the stone's state at the release
               line, lowered by the platform's skill (skill.command) to a deliver command: the episode log keeps the
               deliver command (framework rule 3). Both copy the chess clocks at the throw into the command
               (clock_left_s), because a tie after the last extra end goes to the player with more clock left and the
               replay must see the same clocks. The low tasks are open robot control (sport.toml [modes.low] official =
               "open", curling_g1-5): the player's program sends its own deliver commands through /act on its turn; no
               skill runs next to the simulator
  referee     phase / scores / tiebreaks / to_move; in `match` the scripted team throws inside apply(), right after
               the player's throw, until it is the player's turn again (the legacy service did that after the review)
  observation  observe (score board, end, hammer, stones left, the throws since your last one: what a player on the
               ice hears, no coordinates; a summary of your last delivery) + cameras (house: top-down over the far
               house; head: the G1's own head camera as the real robot's, curling_g1-11), drawn by the task's
               renderer from scene() and render_state() (the G1 stands ready in the hack; the replay video adds
               every delivery: spectator_frames); the reply
               to a throw adds the robot's sensors of its delivery (robot_record: cut before the release, E7)
The execution noise (revision curling-2, 2026-10-08): each team its own stream, numpy default_rng([seed, end, stream,
n]) for its n-th stone of the end (match: the player 1, the scripted team 2; duel: the first player 1, the other 2, so
the two first orders of a seed swap them), on the push-off and the delivery angle (curling_g1). Until curling-1 both
teams' n-th stones drew the same numbers (default_rng([seed, end, n])), which a team throwing later could read off
the other's stone and pre-compensate.
"""
from __future__ import annotations

import dataclasses
import math
import os

import curling as C
import delivery as DV
import duel_core as D
import render
import skill_api
from core import platform_seat
from core import spec as spec_mod
from core.rng import stream
from core.sport import FINISHED, PLAYING, LowLayer, MatchBase, MatchConfig, Phase, Refused, check_command

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.join(HERE, "plugin.py")
RETEST_LEVELS = tuple(int(x) for x in ((spec_mod.load(HERE).get("devworld") or {}).get("practice_player") or {})
                      .get("platform_levels") or ())   # format match's retest-only levels (tools/sportlib.retest_levels;
                                        # as PR #665 does): never offered to a seat; the red team is then the
                                        # practice player (RetestMatch), except the scripted retest-only levels:
SCRIPTED_RETEST_LEVELS = {11: 1, 13: 3}  # curling_g1-18: retest level -> the level a seat is told (spec opponent_level);
                                        # 11 / 13 = level 1 / 3 as evaluated before revision 17 (README.md, "Retest-only
                                        # levels"): the scripted team (curling_opponent.LEVELS[11 | 13]), never a practice
                                        # or official opponent; the seat is told level 1 / 3, as in the matches they replay
REVISION = "curling_g1-18"              # v0.2 sport revision (18: retest-only levels 11 and 13; 17: the level ladder, one knob; 1: clone of curling-4; 2: the G1's delivery, two action
                                        # levels; 3: the held stone solid to the robot, toolkit 1.1.0; 4: the low tasks
                                        # with the skill in the loop, toolkit 1.1.1; 5: the low tasks are open robot
                                        # control, no skill in the loop; 6: the privileged level 4, the rules
                                        # review (D12); 7: Engineer-only, the duel clock 2400 s, level 3's execution error the
                                        # player's; 8: the G1's head camera in the observation, the robot waits in
                                        # the hack; 9: level 4 reads the player's issued commands (their spins);
                                        # 10: the thrower chooses the release (release_s), before the near hog line;
                                        # 11: open low-level control: the push rows (accel), the hand off the handle
                                        # the thrower's, the plan's gains and torques (OpenArbiter), toolkit 1.3.0;
                                        # 12 (v0.1 release): ice kd 0.80-1.10, a stone without spin curls a random
                                        # way, DigitalCurling3's execution error for everyone, levels 1-3 differ only
                                        # in their decisions, joint sensing (the sensor log's joints: its reading),
                                        # gains above the stability bound clipped, a release > 3.35 m/s a fault, the
                                        # seat's GPU training kit (seat/g1_twin.xml, g1_chain.json);
                                        # 13: level 3 plays level 4's search without its privileges;
                                        # 14: a CPU sport (gpus 0, the kit on the CPU), the duel persistent task added;
                                        # 15 (#772): the cameras declared per turn; 16: three official
                                        # levels 1-3 (the warm-up level 1 gone, levels 2-4 renumbered 1-3);
                                        # curling: 2 noise streams, 3 hidden ice kd, 4 the levels
                                        # revised; how the levels decide: README.md "Revision history")
STREAM_SPORT = "curling"                # core.rng hashes cfg.sport into every stream: the ice and the coin toss are drawn
                                        # under the original's name on purpose, so a seed has the same kd and hammer as in
                                        # sports/curling (the official seeds keep their hammer balance; the machine and the G1
                                        # can be compared seed by seed)
OPP = "opponent"                        # the scripted team's side in the `match` format
COLOUR = {0: "yellow", 1: "red"}        # team 0 = seat A, team 1 = seat B or the scripted team
NUM = {"type": "number"}
SCHEMA = skill_api.THROW.request_schema()  # the high level's act = the skill `throw`'s request: its contract
                                          # (skill_api.py, sport.toml [modes.high]) is the single source of the ranges
ROWS_DOC = (f"one row of {len(DV.ROW_JOINTS)} joint targets (rad, in the order of /spec delivery.row_joints: waist yaw, "
            "roll, pitch, left arm 7, right arm 7) per 20 ms: row i over [(k0 + i), (k0 + i + 1)] x 20 ms after the "
            "push's start, the targets half way from the row before (the first from the slide pose's targets, which "
            "the body holds until k0), then the row, 10 ms each, the rows' slope as the velocity target; the last row "
            "holds. Each row within the joints' ranges and speed limits (/spec delivery lo, hi, speed_rad_s)")
LOW_SCHEMA = {"deliver": {
    "accel": {"type": "list", "len": [1, DV.PUSH_ROWS], "min": 0.0, "max": DV.ACCEL_MAX, "unit": "m/s^2",
              "doc": f"the push out of the hack: one acceleration per 20 ms from t = 0, 1..{DV.PUSH_ROWS} rows, each "
                     f"0..{DV.ACCEL_MAX} m/s^2 (elite curlers' mean push-off acceleration, Bi et al. 2026), their "
                     f"speed sum(accel) x 0.02 s at most {DV.PUSH_OFF_MAX} m/s; robot and stone start at rest and are "
                     "pushed alike along the delivery angle (the leg drive is not simulated)"},
    "angle": {**NUM, "min": -DV.ANGLE_MAX_DEG, "max": DV.ANGLE_MAX_DEG, "unit": "deg",
              "doc": "the delivery angle from the centre line, + = to the right (+x): robot and stone start turned about "
                     "the hack point by it and slide along it"},
    "release_s": {**NUM, "min": 0.0, "max": DV.T_MAX, "unit": "s",
                  "doc": "when the hand lets go of the stone (s after the push's start; the first 1 ms step at or after it): "
                         "before the stone's front edge reaches the near hog line (WCF R5(e)), else the stone is "
                         "removed from play"},
    "start_x": {**NUM, "min": -DV.START_X_MAX, "max": DV.START_X_MAX, "default": 0.0, "unit": "m",
                "doc": "optional (0): robot and stone start this far to the right (+) or left along the hack"},
    "plan": {"type": "object", "keys": ["k0", "rows", "kp", "kd", "tau"], "optional": True,
             "doc": "optional (none: the body holds the slide pose, no handle turn, so no spin): the upper body's plan; "
                    "the legs stay locked; the plan goes on after the release (moving the hand off the handle is the "
                    "thrower's: a touch of the moving stone in the 1 s after the release removes it, R9(a)(I)). The "
                    "robot library's open control (OpenArbiter, gains capped, feed-forward on): tau = kp (q_target - "
                    "q) + kd (qd_target - qd) + tau_ff; no gravity compensation on the plan's joints",
             "fields": {"k0": {"type": "integer", "min": 0, "max": DV.MAX_K0, "default": 0,
                               "doc": "the 20 ms step after the push's start at which the rows start"},
                        "rows": {"type": "rows", "len": len(DV.ROW_JOINTS), "max_rows": DV.MAX_ROWS, "unit": "rad",
                                 "doc": ROWS_DOC},
                        "kp": {"type": "number or 17 numbers", "optional": True, "unit": "N m/rad",
                               "doc": "the plan's position gains, any non-negative values (above /spec delivery "
                                      "kp_stability_bound clipped to it); absent: kp_default"},
                        "kd": {"type": "number or 17 numbers", "optional": True, "unit": "N m s/rad",
                               "doc": "the plan's velocity gains, any non-negative values; absent: kd_default"},
                        "tau": {"type": "rows", "len": len(DV.ROW_JOINTS), "optional": True, "unit": "N m",
                                "doc": "feed-forward torques: one row of 17 for every row, or one per row; saturated at "
                                       "/spec delivery effort_nm (the gravity torques of a row: the rehearsal's "
                                       "gravity_tau)"}}}}}


def camera_defs() -> list[dict]:
    """The legacy cameras (render.CAMERAS) as renderer camera definitions (same pose, field of view and size)."""
    out = []
    for c in render.CAMERAS:
        ax = c["axes_world"]
        pos = c["pos"]
        fwd = ax["optical_axis_forward"]
        t = -pos[2] / fwd[2]                                  # where the optical axis meets the ice (z = 0)
        out.append({"name": c["name"], "pos": list(pos), "lookat": [round(pos[i] + t * fwd[i], 6) for i in range(3)],
                    "up": [0.0, 1.0, 0.0] if c["name"] == "house" else [0.0, 0.0, 1.0],
                    "fovy_deg": c["fovy_deg"], "width": c["width_px"], "height": c["height_px"]})
    return out


CAMERAS = camera_defs()


def _stream(cfg, name):
    return stream(dataclasses.replace(cfg, sport=STREAM_SPORT), name)


def stone_share(points_for, points_against) -> float:
    """The sport's continuous score (curling-3): the share of the match's points a side scored, points_for /
    (points_for + points_against); 0.5 when nobody scored."""
    tot = points_for + points_against
    return 0.5 if tot == 0 else round(points_for / tot, 6)


def ice_kd(cfg) -> float:
    """The ice's deceleration scale kd of the match (curling-3): uniform in curling.KD_RANGE, drawn from the seed's
    own named stream (core.rng stream "ice"), so it never depends on any other draw; the same for both seats and for
    both first orders of a duel seed. The players are told the law and the range ([spec] ice), never kd."""
    lo, hi = C.KD_RANGE
    return float(_stream(cfg, "ice").uniform(lo, hi))


def retest_spec(cfg, flip: bool = False) -> dict:
    """The practice player's /spec in a retest-level match (RetestMatch): the practice duel world's for seat B (red),
    as it gets it in a practice world with opponent practice_player. SEATVAR (11-11) flip (the seat plays red,
    seat_side B): the same spec with the colours swapped (the practice player is yellow; its role, seat letter and
    seed stay B's)."""
    from core import local
    duel = MatchConfig(sport=SPORT.name, format="duel", seats=("A", "B"), seed=int(cfg.seed), first="A",
                       action_level="low", level=None)
    sp = local.seat_spec(SPORT, duel, "B", plugin=PLUGIN)
    if flip:
        sp = dict(sp, match=dict(sp.get("match") or {}, your_colour=COLOUR[0], opponent_colour=COLOUR[1]))
    return sp


def make_deliver(cfg):
    """The delivery of every real throw of the match, both teams, both formats (curling.Match.deliver): the G1 in
    MuJoCo (delivery.shared(): one model per process; the same for every match, so cfg is not read). Planning copies
    (the scripted team's Sheet copies) keep the release model (curling.release_state); the skill releases on it."""
    return deliver


def _skill():
    """The platform's delivery skill (skill.py with calibration.json and slide_pose.json: private_official, sport.toml
    [package]), imported only where a throw is lowered (the high level, the scripted team): a practice tree (the
    Engineer tasks' only) has none of them."""
    import skill as SK  # noqa: PLC0415  (lazy_private plugin.py:skill)
    return SK


def deliver(team: int, cmd: dict, noise, key=None, frames_every=None) -> dict:
    """curling.Match.deliver: (team, command, (dv, da)) -> the release dict. A throw command (the scripted team's) is
    first lowered by the platform's skill (skill.command, the high level's lowering); the deliver command runs after
    the execution scatter (the push's speed + dv, angle + da: delivery.Delivery.deliver). Returns the stone's state at the
    release (x, y, vx, vy; w by the spin rule), spin, fault (a delivery fault removes the stone), the fall,
    touch and release times and the actual release (the match log only, never a player), the lowered command's
    scalars for a throw, and "robot": robot_record. key: the throw's sensor-noise stream (Match.sensor_key).
    frames_every (the replay videos only, render.Recorder): also "frames", the delivery's (delivery.Delivery.run)."""
    low = _skill().command(cmd["speed"], cmd["angle"], cmd["spin"]) if cmd["type"] == "throw" else cmd
    r = DV.shared().deliver(low, noise, sensor_key=key, frames_every=frames_every)
    out = {k: r[k] for k in ("x", "y", "vx", "vy", "w", "spin", "fault", "fell", "fell_t", "touched_stone",
                             "t_release", "speed", "direction_deg", "omega")}
    if cmd["type"] == "throw":
        out.update(push_off=round(DV.push_speed(low["accel"]), 6), delivery_angle=low["angle"], release_s=low["release_s"],
                   start_x=low["start_x"])
    out["robot"] = robot_record(low, r)
    if frames_every is not None:
        out["frames"] = r["frames"]
    return out


def robot_record(low: dict, r: dict) -> dict:
    """What the thrower may know of its robot in a delivery (the reply's your_delivery; observe's your_last_delivery
    without the samples): the sensors every 20 ms from the push-off to sensors_until_s = cut_s of the COMMANDED
    push-off, angle and release (delivery.Delivery.cut_s: the release, or before a hog-line fault whatever the
    scatter, so they never give the scatter's effect, E7), the self-collision record up to then, whether the robot fell before the release and the
    delivery fault (the stone left play: also in the throw as heard)."""
    return {"sensors_until_s": round(DV.shared().cut_s(low["accel"], low["angle"], low["release_s"]), 3),
            "sensors": r["log"],
            "self_collisions": r["log_self_collisions"], "fell": r["fault"] == DV.FAULT_FALL, "fault": r["fault"]}


def parse_deliver(body) -> dict:
    """A low-level act checked and normalized (raises Refused, HTTP 400): LOW_SCHEMA's fields and ranges; a plan of
    1..MAX_ROWS rows of 17 finite targets inside the joints' ranges and within their speed limits from the row before
    (delivery.check_plan), k0 an integer 20 ms step 0..MAX_K0; the numbers rounded to 6 decimals (as the core rounds
    acts). What an evaluator checks a skill's answer with too (core.sport.check_command has no rows or object type)."""
    if not isinstance(body, dict) or body.get("type") != "deliver":
        raise Refused("the action must be a JSON object of type 'deliver' (see /spec actions)")
    spec = LOW_SCHEMA["deliver"]
    extra = sorted(set(body) - set(spec) - {"type"})
    if extra:
        raise Refused(f"unknown field(s) {extra} for deliver")
    cmd = check_command({"deliver": {k: f for k, f in spec.items() if k not in ("plan", "accel")}},
                        {k: v for k, v in body.items() if k not in ("plan", "accel")})
    accel = body.get("accel")
    if not isinstance(accel, list) or not all(_finite(x) for x in accel):
        raise Refused("accel must be a list of finite numbers (m/s^2, one per 20 ms)")
    accel = [round(float(x), 6) for x in accel]
    why = DV.check_push(accel)
    if why:
        raise Refused(f"push refused: {why}")
    cmd["accel"] = accel
    if "plan" in body:
        cmd["plan"] = parse_plan(body["plan"])
    return cmd


def _finite(x) -> bool:
    """A finite number (not a bool; an integer too large for a float is not finite: math.isfinite raises on it)."""
    try:
        return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)
    except OverflowError:
        return False


def parse_plan(plan) -> dict:
    """The plan of a deliver act: {"k0": step (optional, 0), "rows": [[17 targets], ...], "kp", "kd": one number or
    17 (optional), "tau": [[17 torques], ...] (optional)} (raises Refused)."""
    if not isinstance(plan, dict) or "rows" not in plan or set(plan) - {"k0", "rows", "kp", "kd", "tau"}:
        raise Refused('plan must be an object {"k0": step, "rows": [[17 joint targets], ...], "kp", "kd", "tau"}')
    k0, rows = plan.get("k0", 0), plan["rows"]
    if isinstance(k0, float) and k0.is_integer():                  # 5.0 from a JSON client is step 5
        k0 = int(k0)
    rowlist = lambda x: isinstance(x, list) and all(isinstance(r, list) and all(_finite(v) for v in r) for r in x)  # noqa: E731
    if not rowlist(rows):
        raise Refused("plan rows must be a list of rows of finite numbers")
    out = {"k0": k0, "rows": [[round(float(x), 6) for x in r] for r in rows]}
    for g in ("kp", "kd"):
        if g in plan:
            v = plan[g]
            if not (_finite(v) or (isinstance(v, list) and all(_finite(x) for x in v))):
                raise Refused(f"plan {g} must be a number or a list of 17 numbers")
            out[g] = round(float(v), 6) if _finite(v) else [round(float(x), 6) for x in v]
    if "tau" in plan:
        if not rowlist(plan["tau"]):
            raise Refused("plan tau must be a list of rows of finite numbers")
        out["tau"] = [[round(float(x), 6) for x in r] for r in plan["tau"]]
    why = DV.shared().check_plan(out["rows"], k0, out.get("kp"), out.get("kd"), out.get("tau"))
    if why:
        raise Refused(f"plan refused: {why}")
    out["k0"] = int(k0)
    return out


def match_hammer(cfg, seat_named: bool = True) -> int:
    """match format (curling-3, deviation D6): the team with the hammer in end 1, by a coin toss drawn from the seed
    (core.rng stream "coin_toss", as the duel's): 0 -> the scripted team has it (1; seat A throws first, as the
    legacy match), 1 -> the player has it (0). The official match seeds are balanced: per level, as many seeds give the
    player the hammer as give it to the scripted team.
    SEATVAR (11-11): seat_named False (run parameter `first` names the scripted team's side, match_first): the toss
    names the scripted team instead, as the duel's FIRST_PLAYER rule (starter): 0 -> the scripted team throws first
    (the player has the hammer), 1 -> the player throws first."""
    toss = int(_stream(cfg, "coin_toss").integers(2))
    return (1 if toss == 0 else 0) if seat_named else (0 if toss == 0 else 1)


SIDES_AB = ("A", "B")


def seat_side(cfg) -> str:
    """Format match (SEATVAR 11-11): the duel side the seat plays, run parameter `seat_side` (RO_PARAMS {"seat_side":
    "A" | "B"}): A (the default, as before: the yellow stones, team 0 of the duel) or B (the red stones, as seat B of the
    duel); the scripted team (or the retest-only practice player) plays the other colour. Both teams throw from the same
    hack down the same sheet, so the side changes only the colours a player is told and sees: the world keeps the seat
    as its team 0 and the scripted team as its team 1 (their roles: execution-noise streams, planning, clocks), and every
    output to a player (/spec, observe, the cameras' stones, the practice player's truth) swaps yellow and red."""
    v = str((cfg.params or {}).get("seat_side") or "A").strip().upper()
    if v not in SIDES_AB:
        raise ValueError(f"seat_side must be A or B, not {v!r}")
    return v


def match_first(cfg, me: str) -> bool:
    """Format match (SEATVAR 11-11): run parameter `first` (RO_PARAMS {"first": "A" | "B"}), the side named for the
    coin toss of end 1, the duel's meaning of FIRST_PLAYER ([formats.duel] first, starter: the named side throws the
    first stone when the toss falls 0, the other side when it falls 1); none: the seat's own side, as before. Returns
    whether the seat's side is the named one (match_hammer's seat_named)."""
    v = (cfg.params or {}).get("first")
    if v in (None, ""):
        return True
    v = str(v).strip().upper()
    if v not in SIDES_AB:
        raise ValueError(f"first must be A or B, not {v!r}")
    return v == me


def starter(cfg) -> str:
    """duel: the seat that throws the first stone of end 1 (the other has the hammer). A coin toss decides it (WCF
    R5(a)), drawn from the seed (core.rng stream "coin_toss"): FIRST_PLAYER (cfg.first) throws first when it falls 0,
    the other seat when it falls 1. The two first orders of a seed still give each seat the hammer once, and over
    seeds the side named first throws first half the time: the hammer is worth about 14 pp of win rate between the
    reference players, so the legacy rule (FIRST_PLAYER always throws first) fails the fairness check. The toss falls
    0 for the official seeds 1-3, so there FIRST_PLAYER throws first exactly as in the legacy duel."""
    first = cfg.first if cfg.first in cfg.seats else cfg.seats[0]
    toss = int(_stream(cfg, "coin_toss").integers(2))
    return first if toss == 0 else D.OTHER[first]


class EmptySheet(C.Match):
    """The practice world without an opponent (practice opponent "none"): only your own stones are thrown; the other
    team's turns pass (heard as passes, as a forfeited stone is), so every act is one throw of yours, as in the match.
    It has no scripted team (level None): curling_opponent.py is never imported."""

    def opponent_throw(self):
        return self._pass(1, "no opponent (practice)")


class RetestMatch(C.Match):
    """Format match at a retest-only level (RETEST_LEVELS: 21), the growth re-test's strongest tier: the red team is
    the practice player (practice_player/ Player, mode strong, our strongest program) in the world's process, as it plays
    in a practice world: its view is its own observation (the plugin's observe for the red team) and its own true state
    (practice_player_truth: the ice, the stones, its own execution scatter's draw), its spec the practice duel world's
    for seat B; its deliver commands go through the same checks, G1 delivery and execution noise as a seat's."""

    def __init__(self, level: int, kd: float, view, spec: dict, seed: int):
        super().__init__(None, kd)
        self.level, self.view, self.pp_args, self.pp = int(level), view, (spec, "B", int(seed)), None

    def opponent_throw(self) -> dict:
        if self.pp is None:
            import sys
            d = os.path.join(HERE, "practice_player")    # in the simulator directory with platform_levels (sportlib)
            if d not in sys.path:
                sys.path.insert(0, d)
            import player as PP                         # noqa: PLC0415  (private: [package] private_official)
            self.pp = PP.Player(*self.pp_args)
        cmd = self.pp.act(self.view())
        if not isinstance(cmd, dict) or cmd.get("type") != "deliver":
            return self._pass(1, "the practice player gave no deliver command")
        try:
            cmd = parse_deliver(cmd)
        except Refused as e:
            return self._pass(1, f"the practice player's command was refused: {e}")
        return self._throw(1, cmd, {"plan": "practice_player"})

    def __deepcopy__(self, memo):                       # a match's clone (planning copies) plays without the program
        import copy
        twin = copy.copy(self)
        for k, v in self.__dict__.items():
            if k not in ("view", "pp"):
                setattr(twin, k, copy.deepcopy(v, memo))
        twin.pp = None
        return twin


class SeatTeam:
    """The scripted team of a match played as a platform seat (STANDARDS v0.1 1.4; core/platform_seat.py TurnSeat, our
    branch): curling.Match asks it plan(...) as it asks curling_opponent.ScriptedTeam, and it asks the program in the
    seat's own process (Curling.platform_program: the same ScriptedTeam, a pure function of the sheet and the context),
    which the world waits for. A copy (a match's clone) or a pickle is the in-process ScriptedTeam: the same plans."""

    def __init__(self, level: int, seat):
        import curling_opponent                     # private (sport.toml [package] private_official): the world's
        self.level, self.seat = int(level), seat
        self.params = dict(curling_opponent.LEVELS[self.level])

    def plan(self, sheet, is_last: bool, sid: int, fgz: bool = False, ctx: dict | None = None) -> dict:
        return self.seat.decide({"sheet": sheet, "is_last": bool(is_last), "sid": int(sid), "fgz": bool(fgz),
                                 "ctx": ctx})["plan"]

    def _local(self):
        import curling_opponent
        return curling_opponent.ScriptedTeam(self.level)

    def __deepcopy__(self, memo):
        return self._local()

    def __reduce__(self):
        import curling_opponent
        return (curling_opponent.ScriptedTeam, (self.level,))


class TeamProgram:
    """The scripted team's program in its platform seat's process (Curling.platform_program): decide(job) -> {"plan"}."""

    def __init__(self, level: int):
        import curling_opponent
        self.team = curling_opponent.ScriptedTeam(int(level))

    def decide(self, job):
        return {"plan": self.team.plan(job["sheet"], job["is_last"], job["sid"], fgz=job["fgz"], ctx=job["ctx"])}


class CurlingMatch(MatchBase):
    def __init__(self, cfg):
        self.cfg, self.k = cfg, 0
        self.single = len(cfg.side_list()) == 1
        practice = (cfg.params or {}).get("practice") or {}     # practice worlds only (practice_config); {} in a match
        # SEATVAR (11-11): the seat's duel side (seat_side: its colour) and the side named for the toss (match_first),
        # format match with an opponent (a level) only; the world's teams keep their roles (0 = the seat, 1 = the
        # scripted team), so only the colours a player is told and sees change (self.colour: team -> colour)
        self.side, self.seat_named = "A", True
        if self.single and not practice and cfg.level is not None:
            self.side = seat_side(cfg)
            self.seat_named = match_first(cfg, self.side)
        elif any((cfg.params or {}).get(k) not in (None, "", "A", "a") for k in ("seat_side", "first")):
            raise ValueError("seat_side / first B: format match with an opponent level only")
        self.flip = self.single and self.side == "B"
        self.colour = {0: COLOUR[1], 1: COLOUR[0]} if self.flip else dict(COLOUR)
        if self.single:
            if practice.get("opponent") == "none":
                self.g = EmptySheet(None, ice_kd(cfg))
            elif (not practice and cfg.level is not None and int(cfg.level) in RETEST_LEVELS
                  and int(cfg.level) not in SCRIPTED_RETEST_LEVELS):
                self.g = RetestMatch(int(cfg.level), ice_kd(cfg), lambda: self.retest_view(),
                                     retest_spec(cfg, self.flip), int(cfg.seed))
            else:                                            # the official scripted team (curling_opponent.py, private;
                level = int(cfg.level or 1)                  # a bad level: ValueError); a platform seat (core
                seat = platform_seat.turn_seat(PLUGIN, cfg, OPP, SPORT)   # TurnSeat: its own process) when the
                self.pseat = seat                            # match has one (cfg.platform_seat), else in this process
                self.g = C.Match(level, ice_kd(cfg), opponent=SeatTeam(level, seat) if seat is not None else None)
            self.g.deliver = make_deliver(cfg)
            self.g.L["seed"] = int(cfg.seed)                 # the execution noise of both teams
            hammer = practice.get("hammer_end_1")            # practice: who has the hammer, if the player chose
            self.g.hammer = self.hammer1 = (match_hammer(cfg, self.seat_named) if hammer is None   # D6: the coin
                                            else 0 if hammer == "you" else 1)                     # toss for end 1
            self.g.run_to_decision()                         # the scripted team's stones before the player's first
            self.team = {cfg.seats[0]: 0}
            self.sides = [cfg.side_of(cfg.seats[0]), OPP]
        else:
            first = practice.get("throws_first") or starter(cfg)   # practice ("self"): who throws first, if chosen
            if cfg.level is not None and int(cfg.level) in RETEST_LEVELS:
                raise ValueError(f"opponent level {cfg.level}: a retest-only level of format match")
            self.g = D.Duel(int(cfg.seed), first, ice_kd(cfg))
            self.g.deliver = make_deliver(cfg)
            self.team = {"A": 0, "B": 1}
            self.sides = ["A", "B"]

    def retest_view(self) -> dict:
        """The practice player's view of a retest-level match (RetestMatch), as a practice world gives it: its own
        observation and its own true state."""
        team = self.__dict__.setdefault("team", {self.cfg.seats[0]: 0})   # also before the player's first stone
        team.setdefault(OPP, 1)
        return {"state": {**self.observe(OPP), "your_turn": True,
                          "practice_player": {"mode": "strong",
                                              "truth": practice_player_truth(self.g, 1, self.colour)}}}

    def platform_turn_seats(self):
        """core/platform_seat.py TurnSeats: the scripted team's platform seat, when it has one."""
        seat = getattr(self, "pseat", None)
        return {OPP: seat} if seat is not None else {}

    # ---------------------------------------------------------------- world
    def state_digest(self):
        return self.g.state_sha()

    def schema(self, seat):
        return LOW_SCHEMA

    def apply(self, seat, cmd):
        """A low-level command (the deliver command; both layers lower to it) takes effect: the seat's stone is
        delivered by the G1 and run to rest (match: then the scripted team's stones up to the player's next one)."""
        g = self.g
        if g.done or self.to_move() != seat:
            raise Refused("it is not your turn", 409)
        throw = {k: v for k, v in cmd.items() if k != "clock_left_s"}
        if self.single:
            rec = g.player_throw(throw)
            after = self.at_rest()
            opp = g.run_to_decision()                        # the scripted team, up to the player's next stone
        else:
            rec = g.play(seat, throw)
            after = self.at_rest()
            opp = []
        self.settle_tie(cmd.get("clock_left_s"))
        self.k += 1
        return {"rec": rec, "opp": opp, "after": after}

    def at_rest(self):
        """The render state right after the throw just made came to rest (the end's last stones if it ended the end),
        before any other stone: the reply image (reply_views)."""
        g = self.g
        return self.render_state(g.sheet.stones if g.k > 0 else g.end_sheet.stones)

    def settle_tie(self, clocks):
        """A tie after the last extra end goes to the player with more chess-clock time left (the legacy services'
        rule, recorded in the state like there). match: the scripted team's clock never runs, so the tie goes to it;
        duel: equal clocks -> the player who did not throw first in end 1 (it had the hammer)."""
        g = self.g
        if not g.done or g.score[0] != g.score[1] or getattr(g, "tiebreak", None) is not None:
            return
        clocks = clocks or {}
        if self.single:
            mine = round(float(clocks.get(self.cfg.seats[0], 0.0)), 3)
            budget = float(os.environ.get("CLOCK_S", "3600"))
            g.resolve_tiebreak(0 if mine > budget else 1, [mine, budget])
        else:
            c = {s: round(float(clocks.get(s, 0.0)), 3) for s in D.SIDES}
            w = "A" if c["A"] > c["B"] else "B" if c["B"] > c["A"] else D.OTHER[g.first]
            g.resolve_tie(w, c)

    # ---------------------------------------------------------------- referee
    def to_move(self):
        if self.g.done:
            return None
        if self.single:
            return self.cfg.seats[0]
        return self.g.turn

    def phase(self):
        return Phase(FINISHED, reason="match_over") if self.g.done else Phase(PLAYING)

    def unit(self):
        return self.g.end

    def scores(self):
        return dict(zip(self.sides, self.g.score))

    def tiebreaks(self):
        a, b = self.sides

        def points(m):
            s = m.g.score
            return None if s[0] == s[1] else (a if s[0] > s[1] else b)

        def clock(m):
            tb = getattr(m.g, "tiebreak", None)
            if not tb or tb["clock_left_s"][0] == tb["clock_left_s"][1]:
                return None
            return a if tb["winner"] == 0 else b

        last = (lambda m: b) if self.single else (lambda m: D.OTHER[m.g.first])
        return [("points", points), ("chess_clock", clock), ("hammer_in_end_1", last)]

    # ---------------------------------------------------------------- observation
    def who(self, team, seat):
        return "you" if team == self.team[seat] else "opponent"

    def heard(self, r, seat):
        """What a player on the ice knows about a throw: who threw, the spin the stone was given (the robot's: "none"
        when the handle did not turn it), collisions heard, stones removed and why (a delivery fault among them; no
        coordinates); your own command; the end's result if the throw was the end's last stone."""
        if "pass" in r:
            return {"end": r["end"] + 1, "throw": r["k"] + 1, "by": self.who(r["team"], seat), "pass": r["pass"]}
        rem, why = {"you": 0, "opponent": 0}, []
        for sid, reason in r["removed"]:
            t = 0 if sid < C.N_STONES else 1
            rem[self.who(t, seat)] += 1
            why.append(f"{'your' if t == self.team[seat] else 'an opponent'} stone"
                       f"{' (the thrown one)' if sid == r.get('sid') else ''}: {reason}")
        h = {"end": r["end"] + 1, "throw": r["k"] + 1, "by": self.who(r["team"], seat), "spin": r["spin"] or "none",
             "collisions_heard": r["collisions"], "stones_removed": rem, "removed_why": why}
        if r.get("fgz_violation"):
            h["free_guard_zone_violation"] = ("the thrown stone moved an opposition guard out of play: it was removed "
                                              "and the stones were put back")
        if r["team"] == self.team[seat]:
            h["your_command"] = r["cmd"]                  # as the match took it (the plan as k0, rows, sha256)
        if r["k"] == 2 * C.N_STONES - 1:
            e = next((e for e in self.g.ends if e["end"] == r["end"]), None)
            if e is not None:
                h["end_finished"] = self.end_summary(e, seat)
        return h

    def end_summary(self, e, seat):
        t = self.team[seat]
        return {"end": e["end"] + 1, "scored_by": "blank" if e["team"] < 0 else self.who(e["team"], seat),
                "points": e["points"], "score_after": {"you": e["score"][t], "opponent": e["score"][1 - t]}}

    def observe(self, seat, query=None):
        g, t = self.g, self.team[seat]
        log = g.log
        mine = [i for i, r in enumerate(log) if r["team"] == t and "pass" not in r]
        since = log[mine[-1]:] if mine else log
        out = {"score": {"you": g.score[t], "opponent": g.score[1 - t]}, "your_colour": self.colour[t],
               "regulation_ends": C.N_ENDS, "ends_so_far": [self.end_summary(e, seat) for e in g.ends],
               "throws_since_your_last": [self.heard(r, seat) for r in since],
               "your_last_delivery": self.delivery_summary(t)}
        if not g.done:
            out.update({"end": g.end + 1, "extra_end": g.end >= C.N_ENDS, "throw_in_end": g.k + 1,
                        "your_stone": C.N_STONES - g.stones_left(t) + 1,
                        "hammer": "you" if g.hammer == t else "opponent",
                        "stones_left_to_throw": {"you": g.stones_left(t), "opponent": g.stones_left(1 - t)},
                        "stones_in_play": {"you": sum(1 for s in g.sheet.stones if s["team"] == t),
                                           "opponent": sum(1 for s in g.sheet.stones if s["team"] != t)}})
        pr = (self.cfg.params or {}).get("practice") or {}
        if pr.get("opponent") == "practice_player" and seat != pr.get("seat"):     # the practice player's own seat
            out["practice_player"] = {"mode": pr["mode"], **({"truth": practice_player_truth(g, t, self.colour)}
                                                             if pr["mode"] == "strong" else {})}
        return out

    def delivery_summary(self, team):
        """observe's your_last_delivery: the robot record of the team's last delivery (robot_record) without its
        sensor samples (those are in the throw's reply), None before its first throw."""
        rec = self.g.delivery_record.get(team)
        if rec is None:
            return None
        sc = rec["self_collisions"]
        return {"sensors_until_s": rec["sensors_until_s"], "sensor_samples": len(rec["sensors"]), "fell": rec["fell"],
                "fault": rec["fault"], "self_collisions": {k: sc[k] for k in ("events", "warnings", "peak_force_n")}}

    def throw_reply(self, seat, info, head: dict) -> dict:
        """The reply to a throw (both levels): `head` (what was accepted), the throw as heard, your robot's record of
        the delivery (robot_record: the sensors cut before the release) and, in the match format, the scripted team's
        throws that followed."""
        out = {**head, "your_throw": self.heard(info["rec"], seat),
               "your_delivery": self.g.delivery_record.get(self.team[seat])}
        if self.single:
            out["opponent_throws"] = [self.heard(r, seat) for r in info["opp"]]
        return out

    def cameras(self, seat, query=None):
        """The house camera and the robot's head camera (render.head_camera: the real G1's D435i where it stands
        ready in the hack; the user's decisions of 10-22, every sport gives the player the G1's head camera, and of
        10-29, the head camera as the real robot's and of the arena cameras only the house camera). The house camera
        stays: in curling the skip at the far end reads the house, and from the hack the head camera (the robot waits with its
        trunk leaned back, render.WAIT_WAIST_PITCH) shows it only as a thin band near the image's top, 38 m away.
        The hack camera draws only the replay videos."""
        return [c for c in CAMERAS if c["name"] == "house"] + [render.head_camera()]

    def render_state(self, stones=None):
        """The stones (unused ones wait off the sheet) and the robot ready in the hack (render.state). SEATVAR (seat_side
        B): every stone drawn in the other colour's slot (the seat's stones red, the scripted team's yellow)."""
        sid = (lambda i: (i + C.N_STONES) % (2 * C.N_STONES)) if self.flip else (lambda i: i)
        return render.state([(sid(s["id"]), s.get("team"), s["x"], s["y"], s["a"])
                             for s in (self.g.sheet.stones if stones is None else stones)])

    def _swap_slots(self, st):
        """SEATVAR (seat_side B): a render state with the yellow and red stone slots exchanged (the replay video's
        frames, render.Recorder's states, drawn as the players see the colours); unused slots stay where they wait."""
        if not self.flip or st is None:
            return st
        n, out = C.N_STONES, dict(st)
        pos, quat = list(st["mocap_pos"]), list(st["mocap_quat"])
        for i in range(2 * n):
            j = (i + n) % (2 * n)
            off = st["mocap_pos"][j] == render.OFF_SHEET(j)
            pos[i] = render.OFF_SHEET(i) if off else st["mocap_pos"][j]
            quat[i] = st["mocap_quat"][j]
        out["mocap_pos"], out["mocap_quat"] = pos, quat
        return out

    def spectator_frames(self):
        """Extra frames of the replay video (core 0.2.29; never the match): every throw since the last call, its
        delivery (the G1 sliding from the hack in its slide pose, the handle turn, the release, the hand lift: a frame
        every 0.1 s) and the stones' travel after it (a frame every 1 s): render.Recorder. The first call (the initial
        state) sets the recorder on the match; the throws made while it was built (match: the scripted team's first
        stone) are thrown again on a fresh copy for their frames, used only if that copy reaches the same state."""
        if not hasattr(self, "_rec"):
            g, out = self.g, []
            if self.single and g.log:
                twin = type(g)(g.level, g.kd)
                twin.L["seed"], twin.hammer = g.L["seed"], self.hammer1
                rec = render.Recorder(twin, make_deliver(self.cfg))
                twin.run_to_decision()
                if twin.state_sha() == g.state_sha():
                    out = rec.take()
            self._rec = render.Recorder(g, make_deliver(self.cfg))
            return [self._swap_slots(st) for _kind, st, _info in out if st is not None]
        return [self._swap_slots(st) for _kind, st, _info in self._rec.take() if st is not None]

    def reply_views(self, seat, cmd, info):
        """The house camera right after the throw came to rest, before the next stone (curling-3): in the match format
        the scripted team's reply follows inside the same action, so without it a player would never see where its
        own stone stopped whenever the reply moves it, and could not learn the hidden ice from its throws (the legacy
        service let the player look before the scripted team threw). Duel: the same image (the other player has not
        thrown yet)."""
        house = next(dict(c) for c in CAMERAS if c["name"] == "house")
        return {"frames": [{"cameras": [house], "state": info["after"], "label": "your throw at rest"}],
                "note": "the house camera right after your throw came to rest (and every stone it moved), before the "
                        "next stone"}

    def broadcast_frame(self):
        st = self.render_state()
        return {"q": [x for p in st["mocap_pos"] for x in p[:2]], "score": self.scores(), "end": self.g.end + 1}

    def final_fields(self):
        """The legacy final.json fields the Season-1 readers use (live_board, regrade_transient)."""
        g = self.g
        faults = [sum(1 for r in g.log if r["team"] == t and (r.get("release") or {}).get("fault")) for t in (0, 1)]
        out = {"ends": g.ends, "n_ends_played": len(g.ends), "throws": g.n_throws, "log": g.log,
               "decisions": g.decisions, "tiebreak": getattr(g, "tiebreak", None),
               "ice_kd": g.kd}                                 # after the match only (final.json), never to a player
        if self.single:
            out.update(level=g.level, points_for=g.score[0], points_against=g.score[1],
                       hammer_end_1="you" if self.hammer1 == 0 else "opponent",
                       stone_share=stone_share(g.score[0], g.score[1]),
                       delivery_faults={"you": faults[0], "opponent": faults[1]})
            if any(k in (self.cfg.params or {}) for k in ("seat_side", "first")):   # SEATVAR runs only
                out.update(seat_side=self.side, seat_colour=self.colour[0],
                           first_named=self.side if self.seat_named else D.OTHER[self.side])
        else:
            out.update(n_shots=len(g.decisions), first_player=self.cfg.first, threw_first_in_end_1=g.first,
                       stone_share={"A": stone_share(g.score[0], g.score[1]), "B": stone_share(g.score[1], g.score[0])},
                       delivery_faults={"A": faults[0], "B": faults[1]})
        return out


# ---------------------------------------------------------------------------------------------- the practice world
PRACTICE_SEED0 = 1_000_000              # practice seed S runs the world of seed 1 000 000 + S (official: < 1 000 000)
PRACTICE_OPPONENTS = ("none", "practice_player", "self")
PP_MODES = ("strong", "l1")             # the practice player's modes (/new scene {"practice_player": MODE}), the first the default


def practice_player_truth(g, team: int, colour: dict | None = None) -> dict:
    """The practice player's own true state (sport.toml [devworld.practice_player] truth_state, mode strong): the
    practice ice's deceleration scale, every stone in play and its own execution scatter's draw for its next throw
    (team: its team; (dv m/s, da deg), the match adds it to that throw's push and angle: Match._noise)."""
    colour = colour or COLOUR
    return {"kd": float(g.kd), "stones": [{"x": float(s["x"]), "y": float(s["y"]), "colour": colour[s["team"]]}
                                          for s in g.sheet.stones], "noise": [float(z) for z in g._noise(team)]}   # sport.toml [devworld] opponents: public content only
                                        # (decided 10-21): the empty sheet, the black-box practice player (its own
                                        # container: practice_player/, [devworld.practice_player]), self-play; never a
                                        # scripted level (L1-L3 are official opponents)
SET_KEYS = ("stones", "hammer", "throw_in_end")


def _num(v, what):
    if not _finite(v):
        raise Refused(f"{what} must be a finite number")
    return round(float(v), 6)


def place_stones(m, seat, body):
    """/set and the /new scene (sports/curling's, unchanged): the stones in play become exactly `stones` (at rest, no
    spin), and it is your throw. The placed stones count as stones already thrown in this end, so the throw in the end
    is the first one at which you throw and each team has thrown at least as many stones as it has placed (or the
    `throw_in_end` you name, if that holds too). Returns nothing derived from the sheet: the reply is {"ok": true}
    (look with /observe)."""
    if not m.single:
        raise Refused("stones can be placed only in a one-seat practice world (opponent none)")
    extra = sorted(set(body) - set(SET_KEYS) - {"id"})
    if extra:
        raise Refused(f"unknown field(s) {extra}; /set takes {list(SET_KEYS)}")
    g = m.g
    if g.done:
        raise Refused("this practice world's match is over: open a new one (/new)", 409)
    stones = body.get("stones")
    if not isinstance(stones, list) or len(stones) > 2 * C.N_STONES:
        raise Refused(f"stones must be a list of at most {2 * C.N_STONES} stones "
                      "[{\"team\": \"you\"|\"opponent\", \"x\": m, \"y\": m}, ...] ([] = an empty sheet)")
    hammer = body.get("hammer", "you" if g.hammer == 0 else "opponent")
    if hammer not in ("you", "opponent"):
        raise Refused("hammer must be you or opponent")
    placed, count = [], {0: 0, 1: 0}
    for i, st in enumerate(stones):
        if not isinstance(st, dict) or set(st) - {"team", "x", "y"} or st.get("team") not in ("you", "opponent"):
            raise Refused(f"stones[{i}] must be {{\"team\": \"you\"|\"opponent\", \"x\": m, \"y\": m}}")
        x, y = _num(st.get("x"), f"stones[{i}].x"), _num(st.get("y"), f"stones[{i}].y")
        if abs(x) + C.R >= C.HALF_W or y - C.R > C.BACK_Y or y < C.HOG_Y + C.R:
            raise Refused(f"stones[{i}] is not in play: it must lie completely beyond the far hog line "
                          f"(y >= {C.HOG_Y + C.R:.3f}), not completely beyond the back line (y <= {C.BACK_Y + C.R:.3f}) "
                          f"and clear of the side lines (|x| < {C.HALF_W - C.R:.3f})")
        for j, (_, _, x2, y2) in enumerate(placed):
            if math.hypot(x - x2, y - y2) < 2 * C.R:
                raise Refused(f"stones[{i}] overlaps stones[{j}] (centres closer than {2 * C.R:.2f} m)")
        t = 0 if st["team"] == "you" else 1
        count[t] += 1
        placed.append((t, count[t] - 1, x, y))
    if max(count.values()) > C.N_STONES or count[0] >= C.N_STONES:
        raise Refused(f"at most {C.N_STONES} stones per team, and at most {C.N_STONES - 1} of yours (you still throw)")
    h = 0 if hammer == "you" else 1
    first = 1 - h

    def fits(k):                                       # your throw at k, every placed stone already thrown by k
        thrown = {first: (k + 1) // 2, 1 - first: k // 2}
        return (k % 2 == 0) == (first == 0) and all(thrown[t] >= count[t] for t in (0, 1))

    want = body.get("throw_in_end")
    if want is not None:
        if isinstance(want, bool) or not isinstance(want, int) or not 1 <= want <= 2 * C.N_STONES:
            raise Refused(f"throw_in_end must be an integer 1-{2 * C.N_STONES}")
        if not fits(want - 1):
            raise Refused("throw_in_end does not fit: it must be one of your throws (teams alternate, the team without "
                          "the hammer first) and each team must have thrown at least the stones it has in play")
        k = want - 1
    else:
        k = next(k for k in range(2 * C.N_STONES) if fits(k))
    sheet = C.Sheet(g.kd)
    sheet.stones = [{"id": t * C.N_STONES + n, "team": t, "x": x, "y": y, "vx": 0.0, "vy": 0.0, "w": 0.0, "a": 0.0}
                    for t, n, x, y in placed]
    g.sheet, g.k, g.hammer = sheet, k, h
    return {"ok": True}


class ThrowLayer(LowLayer):
    """The high level (Agent as Athlete) and the platform's implementation of the skill `throw` (sport.toml
    [modes.high]): the throw as SCHEMA says, lowered by skill.command to the deliver command whose push-off, delivery
    angle and start put the release at the request (P(angle): the planners' release point) and whose rows turn the
    handle for the spin; the episode log keeps that deliver command. The chess clocks at the throw (ctx) ride along
    for the tie rule."""
    level = "high"

    def __init__(self):
        super().__init__(None)

    def schema(self, match, seat):
        return SCHEMA

    def parse(self, seat, body, match, ctx):
        cmd = check_command(SCHEMA, body)
        cmd["clock_left_s"] = ctx.get("clock_left_s")
        return cmd

    def lower(self, seat, cmd, prepared, match):
        low = _skill().command(cmd["speed"], cmd["angle"], cmd["spin"])   # every throw in SCHEMA's ranges (tests: b9)
        low["clock_left_s"] = cmd.get("clock_left_s")
        return low, {}

    def reply(self, seat, cmd, info, match):
        return match.throw_reply(seat, info, {"accepted": {k: cmd[k] for k in ("speed", "angle", "spin")}})


class DeliverLayer(LowLayer):
    """The low level (Agent as Robotics Engineer, open robot control): the deliver command as LOW_SCHEMA says
    (parse_deliver: the ranges, the plan against the body's limits), sent by the seat itself on its turn, plus the
    chess clocks at the throw (ctx) for the tie rule."""

    def __init__(self):
        super().__init__(None)

    def schema(self, match, seat):
        return LOW_SCHEMA

    def parse(self, seat, body, match, ctx):
        cmd = parse_deliver(body)
        cmd["clock_left_s"] = ctx.get("clock_left_s")
        return cmd

    def reply(self, seat, cmd, info, match):
        return match.throw_reply(seat, info, {"accepted": C.command_record(cmd)})


class Curling:
    name, protocol, revision, source_dirs, workers = "curling_g1", "turn", REVISION, [HERE], ()

    def __init__(self):
        self._cache: dict = {}                     # sport.toml ("decl")

    def decl(self) -> dict:
        if "decl" not in self._cache:
            from core.spec import load
            self._cache["decl"] = load(PLUGIN)
        return self._cache["decl"]

    def build(self, cfg):
        return CurlingMatch(cfg)

    def platform_program(self, side, cfg):
        """core/platform_seat.py: the scripted team's program in its own process (the `match` format's side OPP)."""
        return TeamProgram(int(cfg.level or 1))

    def action_layer(self, level):
        if level == "high":
            return ThrowLayer()
        if level == "low":
            return DeliverLayer()                   # open robot control: the seat's own deliver commands
        raise ValueError("curling_g1 has two action levels: high (the throw) and low (the deliver command)")

    def skill_spec(self) -> dict:
        """What a skill call gets as `spec` in the optional diagnostic's API test (lowlevel/evaluator.skill_spec): the
        low level's game spec, match format, seed 1."""
        from core import local
        from core.sport import MatchConfig
        cfg = MatchConfig(sport=self.name, format="match", seats=("A",), seed=1, first="A", action_level="low", level=2)
        return local.seat_spec(self, cfg, "A", plugin=PLUGIN)

    def scene(self, cfg):
        from renderers.base import Scene
        return Scene(xml=render.scene_xml())

    def spec(self, cfg, seat, m):
        single = len(cfg.side_list()) == 1
        t = 0 if single else D.TEAM[seat]
        colour = getattr(m, "colour", COLOUR)            # SEATVAR: the seat's colours (seat_side)
        match = {"format": cfg.format, "ends": C.N_ENDS, "max_extra_ends": C.MAX_EXTRA_ENDS,
                 "stones_per_team_per_end": C.N_STONES, "free_guard_zone_stones": C.FGZ_STONES,
                 "your_colour": colour[t], "opponent_colour": colour[1 - t]}
        if single:
            match.update(opponent=("the practice player (a retest-only level)" if isinstance(m.g, RetestMatch) else
                                   "scripted computer team" if m.g.opponent is not None else
                                   "none (a practice world: the other team's turns pass)"),
                         opponent_level=SCRIPTED_RETEST_LEVELS.get(m.g.level, m.g.level),
                         hammer_end_1="you" if m.hammer1 == 0 else "opponent",
                         throws_first_in_end_1="opponent" if m.hammer1 == 0 else "you",
                         coin_toss="the team with the hammer in end 1 is drawn from the seed (R5(a)); the other team "
                                   "throws the first stone")
        else:
            match.update(first_player=cfg.first, throws_first_in_end_1=m.g.first,
                         you_throw_first_in_end_1=seat == m.g.first, hammer_end_1=D.OTHER[m.g.first],
                         coin_toss="the seat that throws first in end 1 is drawn from the seed (R5(a)); the other "
                                   "seat has the hammer in end 1")
        return {"match": match,
                "world": {"origin": "the hack: the robot starts its slide there", "+y": "down the sheet towards the far "
                          "house", "+x": "right", "release_line_y": C.RELEASE_Y, "near_hog_line_y": C.NEAR_HOG_Y,
                          "tee": [0.0, C.TEE_Y], "far_hog_line_y": C.HOG_Y, "back_line_y": C.BACK_Y,
                          "house_radius": C.HOUSE_R, "sheet_half_width": C.HALF_W, "stone_radius": C.R,
                          "stone_top_z": 0.112, "handle_top_z": 0.146},
                "delivery": DV.shared().spec(),               # the robot's plan interface, sensors, declared slide
                "skill_contract": self.skill_contract(cfg.action_level == "low")}

    def skill_contract(self, low: bool) -> dict:
        """/spec skill_contract (the generated prompts point at it): the skill API `throw` (skill_api.THROW), at the
        low level with the deliverable and the practice requests, labelled an optional diagnostic (open control)."""
        lo = self.decl()["modes"]["low"]
        out = skill_api.THROW.describe(lo["deliverable"] if low else None)
        if low:
            out["practice_requests"] = lo["cases"]["practice_path"]
            if lo.get("official") == "open":           # open robot control (2026-10-18): the contract is a diagnostic
                out["status"] = ("optional diagnostic, not scored: the task is open robot control (your program "
                                 "sends its own deliver commands); a throw of this form is one optional way to "
                                 "structure it")
        return out

    # ------------------------------------------------------------ the practice hooks (core/practice.py)
    def practice_config(self, cfg, seat, opponent, seed, scene=None, first=None):
        """The practice world of `seat` on seed 1 000 000 + S (its ice kd drawn like a match's from that seed, never
        the match's; deviation D8), at the task's action level, every throw the G1's delivery as in the match.
        Opponents (public content only, decided 10-21; no scripted level ever): "none", a one-seat `match`
        world (you are yellow) whose other team never throws (its turns pass), so every act is one throw of yours;
        "self", a `duel` world of seats A (yellow) and B (red), both yours; "practice_player", that `duel` world with
        your seat yours (a match task's seat: A) and the other seat the practice player's (core/practice.py plays its
        turns). Who throws first in end 1: `first` (or scene.first): "you" / your seat, or "opponent" / any other
        seat; default the coin toss of the practice seed."""
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < PRACTICE_SEED0:
            raise Refused(f"seed must be an integer 0-{PRACTICE_SEED0 - 1}")
        if opponent not in PRACTICE_OPPONENTS:
            raise Refused(f"opponent must be one of {list(PRACTICE_OPPONENTS)} (the official scripted team, any of its "
                          "levels, is not available in practice)")
        first = first if first is not None else (scene or {}).get("first")
        mode = (scene or {}).get("practice_player")
        if mode is not None and (opponent != "practice_player" or mode not in PP_MODES):
            raise Refused(f"scene practice_player (opponent practice_player only) must be one of {list(PP_MODES)}")
        if first is not None and not isinstance(first, str):
            raise Refused("first must be you, opponent or a seat")
        practice = {"opponent": opponent}
        base = dict(sport=cfg.sport or self.name, seed=PRACTICE_SEED0 + seed, action_level=cfg.action_level,
                    play=cfg.play, renderer=cfg.renderer)
        if opponent in ("self", "practice_player"):
            me = seat if seat in D.SIDES else "A"
            if opponent == "practice_player":
                practice.update(seat=me, mode=mode or PP_MODES[0])
            if first is not None:
                practice["throws_first"] = {"you": me, "opponent": D.OTHER[me], **{x: x for x in D.SIDES}}.get(first)
                if practice["throws_first"] is None:
                    raise Refused("first must be you, opponent, A or B")
            return MatchConfig(format="duel", seats=D.SIDES, first=me, level=None, params={"practice": practice},
                               **base)
        if first is not None:
            practice["hammer_end_1"] = "opponent" if first in ("you", seat) else "you"
        return MatchConfig(format="match", seats=(seat,), level=None, params={"practice": practice}, **base)

    def practice_seats(self, cfg_practice, seat, opponent=None):
        """The seats you drive: yours ("none"; "practice_player": your seat of the duel world, cfg.first), both
        ("self")."""
        if cfg_practice.format != "duel":
            return (seat,)
        return (cfg_practice.first,) if opponent == "practice_player" else tuple(cfg_practice.seats)

    def practice_scene(self, match, seat, scene):
        """/new scene: {"first"?} (practice_config) plus the /set fields; with "stones" the stones are placed."""
        rest = {k: v for k, v in (scene or {}).items() if k not in ("first", "practice_player")}
        if rest:
            place_stones(match, seat, rest)

    def practice_set(self, match, seat, body):
        return place_stones(match, seat, body if isinstance(body, dict) else {})

    def practice_truth(self, match, seat):
        """The fully open practice (package 1): a practice world's ground truth, never in a match (the match's kd and
        release stay hidden): every stone (id, team 0 = yellow, position, velocity, angle, spin), the practice ice's
        deceleration scale kd, the end, the throw in the end, the score, the hammer and each team's last release (the
        stone's actual state at the release and the delivery's fault: what the sensors never show)."""
        g = match.g
        keys = ("id", "team", "x", "y", "vx", "vy", "a", "w")
        last = {}
        for r in g.log:
            if "release" in r:
                last[r["team"]] = r["release"]
        return {"stones": [{k: st.get(k) for k in keys if k in st} for st in g.sheet.stones],
                "kd": float(g.kd), "end": g.end, "throw_in_end": g.k, "score": list(g.score), "hammer": g.hammer,
                "last_release": {str(t): dict(v) for t, v in sorted(last.items())}}

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "random": bp.Random}


SPORT = Curling()
